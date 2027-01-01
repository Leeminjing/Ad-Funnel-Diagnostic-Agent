import json
from datetime import datetime

from pydantic import Field, JsonValue

from ..artifacts.task import (
    AdStage,
    Evidence,
    MetricChange,
    Payload,
    StageAnalysis,
    StageHypothesis,
    Task,
    Text,
)
from ..gateway import Gateway, Operation
from ..knowledge import KnowledgeBase
from .model import DeepSeek
from .orchestrator import AnalysisPlan


class _StageDiagnosis(Payload):
    anomalies: tuple[Text, ...]
    gaps: tuple[Text, ...]
    hypotheses: tuple[StageHypothesis, ...] = Field(default=(), max_length=3)
    evidence_ids: tuple[Text, ...] = ()
    counterevidence_ids: tuple[Text, ...] = ()


class _MetricSlice(Payload):
    dimensions: dict[str, JsonValue]
    metric: Text
    value: float | None
    reason: Text | None = None
    evidence_id: Text | None = None
    numerator: float | None = None
    denominator: float | None = None
    unit: Text | None = None
    window: dict[str, Text] | None = None


class _Metrics(Payload):
    slices: tuple[_MetricSlice, ...]
    gaps: tuple[Text, ...] = ()
    analysis: dict[str, JsonValue] | None = None


class _Traces(Payload):
    traces: tuple[dict[str, JsonValue], ...]
    gaps: tuple[Text, ...] = ()


_FOCUS = {
    AdStage.RECALL: "candidate coverage, sources and concentration",
    AdStage.COARSE_RANKING: "sampled candidate elimination and quality",
    AdStage.FINE_RANKING: "rank outcomes, candidate strata and downstream quality",
    AdStage.MIXED_RANKING: "rerank outcomes, measured exposure and allocation",
    AdStage.TRAFFIC_STRATEGY: "traffic share versus within-group effect and entries/exits",
    AdStage.CUSTOMER_STRATEGY: "observable targeting or budget restrictions and their scope",
    AdStage.BIDDING: "auction denominator, win rate, prices and cost",
    AdStage.AUTOMATION: "observable automated decisions and feedback latency",
}


def _compare_slices(slices: tuple[_MetricSlice, ...]) -> tuple[MetricChange, ...]:
    pairs = {}
    for row in slices:
        dimensions = {
            key: value for key, value in row.dimensions.items() if key != "window"
        }
        window = row.dimensions.get("window")
        if window in ("current", "baseline"):
            pairs.setdefault((row.metric, json.dumps(dimensions, sort_keys=True)), {})[
                window
            ] = row
    changes = []
    for (metric, dimensions), pair in pairs.items():
        values = {name: row.value for name, row in pair.items()}
        current, baseline = values.get("current"), values.get("baseline")
        delta = (
            current - baseline if current is not None and baseline is not None else None
        )
        gaps = tuple(
            f"{window}: {pair[window].reason or 'value_unavailable'}"
            if window in pair
            else f"{window}: window_unavailable"
            for window in ("current", "baseline")
            if values.get(window) is None
        )
        if delta is not None and baseline == 0:
            gaps += ("relative_change_undefined_at_zero_baseline",)
        if all(name in pair and pair[name].window for name in ("current", "baseline")):
            lengths = [
                datetime.fromisoformat(row.window["end"])
                - datetime.fromisoformat(row.window["start"])
                for row in pair.values()
            ]
            if lengths[0] != lengths[1] and all(
                row.denominator is None for row in pair.values()
            ):
                gaps += ("unequal_window_duration_for_counts",)
        changes.append(
            MetricChange(
                metric=metric,
                dimensions=json.loads(dimensions),
                current=current,
                baseline=baseline,
                delta=delta,
                direction=None
                if delta is None
                else "up"
                if delta > 0
                else "down"
                if delta < 0
                else "flat",
                relative_delta=delta / abs(baseline)
                if delta is not None and baseline
                else None,
                evidence_ids=tuple(
                    row.evidence_id
                    for row in pair.values()
                    if row.evidence_id and row.value is not None
                ),
                gaps=gaps,
            )
        )
    return tuple(changes)


class ChainDiagnosis:
    def __init__(
        self,
        model: DeepSeek,
        gateway: Gateway,
        knowledge: KnowledgeBase,
        *,
        knowledge_version=None,
    ):
        self._model = model
        self._gateway = gateway
        self._knowledge = knowledge
        self._knowledge_version = knowledge_version

    async def diagnose(
        self, task: Task, plan: AnalysisPlan, stage: AdStage
    ) -> tuple[Evidence, ...]:
        args = {
            "stage": stage.value,
            "start": plan.start.isoformat(),
            "end": plan.end.isoformat(),
            "metrics": list(plan.metrics),
            "comparison": plan.comparison,
        }
        metrics = _Metrics.model_validate(
            await self._gateway.invoke(task, Operation.METRIC_SLICES, args)
        )
        traces = _Traces.model_validate(
            await self._gateway.invoke(task, Operation.LINK_TRACES, args)
        )
        options = (
            {"version": self._knowledge_version} if self._knowledge_version else {}
        )
        focus = _FOCUS[stage]
        changes = _compare_slices(metrics.slices)
        totals = tuple(row for row in changes if not row.dimensions)
        changed_metrics = list(dict.fromkeys(row.metric for row in totals if row.delta))
        observed = any(row.value is not None for row in metrics.slices) or bool(
            traces.traces
        )
        strategy_kind = {
            AdStage.CUSTOMER_STRATEGY: "customer",
            AdStage.AUTOMATION: "automation",
        }.get(stage)
        strategy_unobserved = (
            self._knowledge_version is not None and strategy_kind is not None
            and not any(row.get("strategy_kind") == strategy_kind for row in traces.traces)
        )
        citations = (
            await self._knowledge.search(
                f"{task.request.objective} {stage.value} {focus} {' '.join(changed_metrics)}",
                limit=3,
                **options,
            )
            if observed and not strategy_unobserved
            else ()
        )
        analysis = metrics.analysis or {}
        contributions = sorted(
            analysis.get("decomposition", []),
            key=lambda row: (
                -sum(
                    abs(row[key]) for key in ("structure", "within", "entered_or_left")
                )
            ),
        )

        async def metric_evidence() -> dict:
            groups = [row for window in ("baseline", "current")
                      for row in [record for record in slices if len(record["dimensions"]) > 1
                                  and record["dimensions"].get("window") == window][:24]]
            return {
                "groups": groups,
                "totals": [row for row in slices if len(row["dimensions"]) == 1],
            }

        async def trace_evidence() -> dict:
            return traces.model_dump(mode="json")

        async def knowledge_evidence() -> dict:
            return {"citations": [item.model_dump(mode="json") for item in citations]}

        slices = tuple(
            item.model_dump(mode="json", exclude_none=True) for item in metrics.slices
        )
        summary = {
            "window_changes": [row.model_dump(exclude_none=True) for row in totals],
            "highest_contributions": contributions[:8],
            "provenance": analysis.get("provenance"),
            "gaps": list(dict.fromkeys((*metrics.gaps, *traces.gaps))),
        }
        if self._knowledge_version is not None:
            relevant_groups = sorted(
                (row for row in changes if row.dimensions and row.delta is not None),
                key=lambda row: (-abs(row.relative_delta or 0), row.metric),
            )
            summary.update({
                "group_changes": [row.model_dump(exclude_none=True) for row in relevant_groups[:6]],
                "trace_sample": [{key: (value[:4] if key == "candidates" else value)
                                  for key, value in record.items() if key != "source"}
                                 for record in traces.traces[:2]],
                "knowledge": [item.model_dump(mode="json") for item in citations[:2]],
            })
        findings = (
            await self._model.ask(
                task,
                "chain_diagnosis",
                "Diagnose only the given stage. Check the supplied metrics and any read-only "
                "evidence tools for details. Cross-check actual anomalies; list missing data. "
                f"Focus on {focus}. Include plausible hypotheses and their supporting and conflicting IDs. "
                "Trace samples and modeled mechanisms cannot establish population counts or causality.",
                {
                    "task": task.request.model_dump(mode="json"),
                    "stage": stage.value,
                    "summary": summary,
                },
                _StageDiagnosis,
                None if self._knowledge_version is not None else {
                    "metrics": (
                        "Read the metric slices for this stage and requested window.",
                        metric_evidence,
                    ),
                    "traces": (
                        "Read the request traces for this stage and scope.",
                        trace_evidence,
                    ),
                    "knowledge": (
                        "Read cited references relevant to this stage.",
                        knowledge_evidence,
                    ),
                },
            )
            if observed and not strategy_unobserved
            else _StageDiagnosis(anomalies=(), gaps=("policy_decision: No source-specific strategy decision was observed",)
                                 if strategy_unobserved else ())
        )
        references = {
            row["evidence_id"]
            for row in (*slices, *traces.traces)
            if row.get("evidence_id")
        }
        support_ids = tuple(
            dict.fromkeys(
                (
                    *findings.evidence_ids,
                    *(
                        identifier
                        for item in findings.hypotheses
                        for identifier in item.evidence_ids
                    ),
                )
            )
        )
        counter_ids = tuple(
            dict.fromkeys(
                (
                    *findings.counterevidence_ids,
                    *(
                        identifier
                        for item in findings.hypotheses
                        for identifier in item.counterevidence_ids
                    ),
                )
            )
        )
        if not {*support_ids, *counter_ids} <= references:
            raise ValueError(f"Stage {stage} references an unavailable observation")
        evidence = [
            *(
                Evidence(
                    stage=stage,
                    metric_slices=(record,),
                    evidence_id=record.get("evidence_id"),
                )
                for record in slices
            ),
            *(
                Evidence(
                    stage=stage, traces=(trace,), evidence_id=trace.get("evidence_id")
                )
                for trace in traces.traces
            ),
            *(Evidence(stage=stage, citations=(citation,)) for citation in citations),
        ]
        if plan.offline_summary and stage == plan.stages[0]:
            evidence.extend(
                Evidence(
                    stage=stage,
                    metric_slices=({"metric_window": name, **record},),
                    evidence_id=record["evidence_id"],
                )
                for name, record in plan.offline_summary["totals"].items()
            )
        gaps = tuple(dict.fromkeys((*metrics.gaps, *traces.gaps, *findings.gaps)))
        if changes or findings.anomalies or gaps:
            evidence.append(
                Evidence(
                    stage=stage,
                    anomalies=findings.anomalies,
                    gaps=gaps,
                    analysis=StageAnalysis(
                        changes=changes,
                        contributions=tuple(contributions),
                        hypotheses=findings.hypotheses,
                        evidence_ids=support_ids,
                        counterevidence_ids=counter_ids,
                        scope=task.request.scope,
                    ),
                )
            )
        return tuple(evidence)
