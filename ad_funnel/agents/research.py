import json
from typing import Literal

import pandas as pd
from pydantic import Field, JsonValue
from scipy.stats import ttest_ind_from_stats

from ..artifacts.task import (
    Evidence,
    ExperimentDesign,
    ExperimentOrder,
    Payload,
    Task,
    Text,
)
from ..gateway import Gateway, Operation
from ..knowledge import KnowledgeBase
from .model import DeepSeek
from .orchestrator import AnalysisPlan, Assessment


class _Baseline(Payload):
    observations: tuple[dict[str, JsonValue], ...]
    findings: tuple[Text, ...]
    gaps: tuple[Text, ...]


class _Samples(Payload):
    bucket: Text
    count: int = Field(ge=2)
    mean: float
    standard_deviation: float = Field(ge=0)


class _WelchComparison(Payload):
    metric: Text
    control: _Samples
    treatment: _Samples
    alternative: Literal["two-sided", "less", "greater"]


class ExperimentResults(Payload):
    allocation: dict[str, JsonValue] = Field(min_length=1)
    core_metrics: dict[str, JsonValue] = Field(min_length=1)
    guardrail_metrics: dict[str, JsonValue] = Field(min_length=1)
    stopped_by: Text
    platform_statistics: dict[str, JsonValue]
    welch_comparisons: tuple[_WelchComparison, ...] = ()


class ExperimentDesigns(Payload):
    designs: tuple[ExperimentDesign, ...] = Field(min_length=1)


class _Effects(Payload):
    effects: tuple[Text, ...]
    applicable_scope: tuple[Text, ...]
    limitations: tuple[Text, ...]


class AutoResearch:
    def __init__(self, model: DeepSeek, gateway: Gateway, knowledge: KnowledgeBase):
        self._model = model
        self._gateway = gateway
        self._knowledge = knowledge

    async def analyze_baseline(self, task: Task, plan: AnalysisPlan) -> dict:
        response = await self._gateway.invoke(
            task,
            Operation.MODEL_BASELINE,
            {"plan": plan.model_dump(mode="json")},
        )
        observations = response["observations"]
        frame = pd.DataFrame(observations)
        statistics = {}
        numeric = frame.select_dtypes(include="number")
        if not numeric.empty:
            statistics = json.loads(numeric.describe().to_json())
        result = await self._model.ask(
            task,
            "auto_research",
            "Analyze the model baseline against the requested comparison.",
            {
                "plan": plan.model_dump(mode="json"),
                "data": response,
                "statistics": statistics,
            },
            _Baseline,
        )
        findings = result.model_dump(mode="json")
        if "provenance" in response:
            findings["gaps"] = list(dict.fromkeys((*response["gaps"], *result.gaps)))
            findings["statistics"] = response["statistics"]
            findings["provenance"] = response["provenance"]
        return {**findings, "observations": observations}

    async def design(
        self,
        task: Task,
        assessment: Assessment,
        evidence: tuple[Evidence, ...],
        baseline: dict | None,
    ) -> ExperimentDesigns:
        historical = await self._gateway.invoke(
            task, Operation.HISTORICAL_EXPERIMENTS, {"objective": task.request.objective}
        )
        references = await self._knowledge.search(task.request.objective, limit=5)
        return await self._model.ask(
            task,
            "auto_research",
            "Analyze data and the references, formulate one or more falsifiable hypotheses "
            "as supported by the task, and design a controlled experiment for each. Include "
            "control and treatment buckets, core metrics, guardrail metrics and stop conditions.",
            {
                "assessment": assessment.model_dump(mode="json"),
                "evidence": [item.model_dump(mode="json") for item in evidence],
                "baseline": baseline,
                "historical_experiments": historical,
                "references": [item.model_dump(mode="json") for item in references],
            },
            ExperimentDesigns,
        )

    async def summarize(self, task: Task, order: ExperimentOrder, data: ExperimentResults) -> dict:
        for required, observed in (
            (order.design.buckets, data.allocation),
            (order.design.core_metrics, data.core_metrics),
            (order.design.guardrail_metrics, data.guardrail_metrics),
        ):
            missing = set(required).difference(
                key for key, value in observed.items() if value is not None
            )
            if missing:
                raise ValueError(f"Experiment result is missing observations for {sorted(missing)}")
        statistics = []
        for comparison in data.welch_comparisons:
            control, treatment = comparison.control, comparison.treatment
            if control.standard_deviation == treatment.standard_deviation == 0:
                statistics.append(
                    {
                        "metric": comparison.metric,
                        "unavailable": "Both platform cohorts have zero estimated variance",
                    }
                )
                continue
            estimate = ttest_ind_from_stats(
                treatment.mean,
                treatment.standard_deviation,
                treatment.count,
                control.mean,
                control.standard_deviation,
                control.count,
                equal_var=False,
                alternative=comparison.alternative,
            )
            statistics.append(
                {
                    "metric": comparison.metric,
                    "method": "welch",
                    "alternative": comparison.alternative,
                    "effect": treatment.mean - control.mean,
                    "p_value": float(estimate.pvalue),
                }
            )
        results = {**data.model_dump(mode="json"), "computed_statistics": statistics}
        effects = await self._model.ask(
            task,
            "auto_research",
            "Summarize measured effects and the applicable scope using the platform's declared "
            "statistical results and any computed comparisons. Include guardrail and stop outcomes.",
            {"design": order.design.model_dump(mode="json"), "results": results},
            _Effects,
        )
        return {
            "design": order.design.model_dump(mode="json"),
            "results": results,
            "summary": effects.model_dump(mode="json"),
        }
