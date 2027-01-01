import asyncio
from dataclasses import dataclass

from ..gateway import Operation
from .snapshot import DatasetSnapshot, ObservationWindow, _fingerprint

_READS = frozenset(
    {Operation.METRIC_SLICES, Operation.LINK_TRACES, Operation.MODEL_BASELINE}
)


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
            )
        }
        labels = {
            "scope": payload["scope"],
            "snapshot": observed["snapshot"],
            "task_id": payload["task_id"],
            "stage": payload.get("stage"),
        }
        if operation == Operation.LINK_TRACES:
            records = observed["traces"]
            if "link_traces" in query.snapshot.manifest["coverage"].get("masked", ()):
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
        slices = [
            {
                **record,
                "evidence_id": _fingerprint([labels, record]),
            }
            for record in observed["slices"]
        ]
        if operation == Operation.MODEL_BASELINE:
            return {
                "observations": [
                    record
                    for record in slices
                    if record["value"] is not None
                    and record["dimensions"]["window"] == "baseline"
                ],
                "statistics": observed["statistics"],
                "gaps": observed["gaps"],
                "provenance": provenance,
            }
        return {
            "slices": slices,
            "analysis": {
                "provenance": provenance,
                "decomposition": observed["decomposition"],
                "statistics": observed["statistics"],
            },
            "gaps": observed["gaps"],
        }
