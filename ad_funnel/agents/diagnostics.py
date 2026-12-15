import json

import pandas as pd
from pydantic import JsonValue

from ..artifacts.task import AdStage, Evidence, Payload, Task, Text
from ..gateway import Gateway, Operation
from ..knowledge import KnowledgeBase
from .model import DeepSeek
from .orchestrator import AnalysisPlan


class _StageDiagnosis(Payload):
    anomalies: tuple[Text, ...]
    gaps: tuple[Text, ...]


class _MetricSlice(Payload):
    dimensions: dict[str, JsonValue]
    metric: Text
    value: float


class _Metrics(Payload):
    slices: tuple[_MetricSlice, ...]


class _Traces(Payload):
    traces: tuple[dict[str, JsonValue], ...]


class ChainDiagnosis:
    def __init__(self, model: DeepSeek, gateway: Gateway, knowledge: KnowledgeBase):
        self._model = model
        self._gateway = gateway
        self._knowledge = knowledge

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
        citations = await self._knowledge.search(f"{stage.value} {task.request.objective}", limit=5)

        async def metric_evidence() -> dict:
            return metrics.model_dump(mode="json")

        async def trace_evidence() -> dict:
            return traces.model_dump(mode="json")

        async def knowledge_evidence() -> dict:
            return {"citations": [item.model_dump(mode="json") for item in citations]}

        slices = tuple(item.model_dump(mode="json") for item in metrics.slices)
        summary = []
        if slices:
            frame = pd.DataFrame(slices)
            values = frame.groupby("metric")["value"].agg(["count", "min", "max"])
            summary = json.loads(values.reset_index().to_json(orient="records"))
        findings = await self._model.ask(
            task,
            "chain_diagnosis",
            "Diagnose only the given stage. Use the read-only evidence tools for detailed "
            "metric slices, traces and citations. Cross-check actual anomalies; list missing data.",
            {
                "task": task.request.model_dump(mode="json"),
                "stage": stage.value,
                "summary": summary,
            },
            _StageDiagnosis,
            {
                "metrics": (
                    "Read the metric slices for this stage and requested window.",
                    metric_evidence,
                ),
                "traces": ("Read the request traces for this stage and scope.", trace_evidence),
                "knowledge": ("Read cited references relevant to this stage.", knowledge_evidence),
            },
        )
        evidence = [
            *(Evidence(stage=stage, metric_slices=(record,)) for record in slices),
            *(Evidence(stage=stage, traces=(trace,)) for trace in traces.traces),
            *(Evidence(stage=stage, citations=(citation,)) for citation in citations),
        ]
        if findings.anomalies or findings.gaps:
            evidence.append(
                Evidence(
                    stage=stage,
                    anomalies=findings.anomalies,
                    gaps=findings.gaps,
                )
            )
        return tuple(evidence)
