import asyncio
from dataclasses import dataclass

from ..artifacts.task import AdStage
from ..gateway import Operation
from .snapshot import DatasetSnapshot, ObservationWindow, _fingerprint

_READS = frozenset(
    {Operation.METRIC_SLICES, Operation.LINK_TRACES, Operation.MODEL_BASELINE}
)
_STAGE_METRICS = {
    AdStage.RECALL: {"candidate_samples"},
    AdStage.COARSE_RANKING: {"candidate_samples", "prerank_neg", "coarse_neg"},
    AdStage.FINE_RANKING: {
        "candidate_samples",
        "rank_pos",
        "rank_neg",
        "effective_view_rate",
    },
    AdStage.MIXED_RANKING: {
        "rerank_pos",
        "rerank_neg",
        "realshow",
        "effective_view_rate",
    },
    AdStage.BIDDING: {"win_rate", "impressions", "spend", "cpm", "cpc", "ctr"},
    AdStage.CUSTOMER_STRATEGY: {"impressions", "win_rate", "spend"},
    AdStage.AUTOMATION: {"cvr", "cpa", "conversions", "spend"},
}
_RANKING = {
    AdStage.RECALL,
    AdStage.COARSE_RANKING,
    AdStage.FINE_RANKING,
    AdStage.MIXED_RANKING,
}


@dataclass(frozen=True)
class ObservationQuery:
    snapshot: DatasetSnapshot
    current: ObservationWindow
    baseline: ObservationWindow
    scope: str | None
    metrics: tuple[str, ...]
    dimension: str | None


class DatasetPlatformAdapter:
    def __init__(
        self, queries: dict[tuple[str, ...], ObservationQuery], operations: frozenset
    ):
        if not operations <= _READS:
            raise ValueError("Only diagnostic reads have an offline adapter")
        self._queries = queries
        self._operations = operations
        self._cache: dict[tuple[str, ...], asyncio.Task] = {}

    async def invoke(
        self, operation: Operation, payload: dict, *, operation_id: str | None
    ) -> dict:
        key = tuple(payload["scope"])
        if (
            operation_id is not None
            or operation not in self._operations
            or key not in self._queries
        ):
            raise PermissionError(
                "Operation or scope is outside the offline diagnostic task"
            )
        query = self._queries[key]
        plan = payload.get("plan", payload)
        if (
            ObservationWindow.model_validate(
                {"start": plan["start"], "end": plan["end"]}
            )
            != query.current
            or tuple(plan["metrics"]) != query.metrics
        ):
            raise PermissionError(
                "Query differs from the registered diagnostic window or metrics"
            )
        # Parallel stage activities operate on the same fixed dataset query.
        if key not in self._cache:
            if len(self._cache) >= 8:
                completed = next(
                    (item for item, job in self._cache.items() if job.done()), None
                )
                if completed is not None:
                    self._cache.pop(completed)
            self._cache[key] = asyncio.create_task(
                asyncio.to_thread(
                    query.snapshot.query,
                    query.current,
                    query.baseline,
                    scope=query.scope,
                    metrics=query.metrics,
                    dimension=query.dimension,
                    trace_limit=5,
                )
            )
        job = self._cache[key]
        try:
            observed = await asyncio.shield(job)
        except Exception:
            if self._cache.get(key) is job:
                self._cache.pop(key)
            raise
        provenance = {
            name: observed[name]
            for name in (
                "source",
                "source_version",
                "snapshot",
                "windows",
                "dimension",
                "scope",
                "basis",
                "group_coverage",
                "trace_coverage",
            )
        }
        labels = {
            "scope": payload["scope"],
            "snapshot": observed["snapshot"],
            "task_id": payload["task_id"],
        }
        stage = AdStage(payload["stage"]) if payload.get("stage") else None
        if operation == Operation.LINK_TRACES:
            records = observed["traces"]
            if (
                "link_traces" in query.snapshot.manifest["coverage"].get("masked", ())
                or (observed["source"] == "ipinyou" and stage in _RANKING)
                or (
                    observed["source"] == "recflow"
                    and stage
                    in {
                        AdStage.BIDDING,
                        AdStage.CUSTOMER_STRATEGY,
                        AdStage.AUTOMATION,
                    }
                )
            ):
                records = []
            return {
                "traces": [
                    {
                        **record,
                        "source": provenance,
                        "evidence_id": _fingerprint([labels, record]),
                    }
                    for record in records
                ],
                "gaps": [] if records else ["link_traces_unavailable"],
            }
        slices = []
        top_groups = tuple(
            dict.fromkeys(
                record["dimensions"][query.dimension]
                for record in observed["slices"]
                if query.dimension in record["dimensions"]
            )
        )[:8]
        for record in observed["slices"]:
            dimensions = record["dimensions"]
            if (
                stage in _STAGE_METRICS
                and record["metric"] not in _STAGE_METRICS[stage]
            ):
                continue
            if (
                stage is not None
                and len(dimensions) > 1
                and dimensions.get(query.dimension) not in top_groups
            ):
                continue
            observation = {
                **record,
                "window": observed["windows"][dimensions["window"]],
            }
            slices.append(
                {**observation, "evidence_id": _fingerprint([labels, observation])}
            )
        if operation == Operation.MODEL_BASELINE:
            totals = [record for record in slices if len(record["dimensions"]) == 1]
            return {
                "observations": [
                    record
                    for record in totals
                    if record["value"] is not None
                    and record["dimensions"]["window"] == "baseline"
                ],
                "window_totals": totals,
                "decomposition": observed["decomposition"],
                "statistics": observed["statistics"],
                "gaps": observed["gaps"],
                "provenance": provenance,
            }
        return {
            "slices": slices,
            "analysis": {
                "provenance": {
                    **provenance,
                    "group_coverage": {
                        **observed["group_coverage"],
                        "returned": len(top_groups)
                        if stage is not None
                        else observed["group_coverage"]["returned"],
                    },
                },
                "decomposition": observed["decomposition"]
                if stage in (None, AdStage.TRAFFIC_STRATEGY)
                else [],
                "statistics": observed["statistics"],
            },
            "gaps": observed["gaps"],
        }
