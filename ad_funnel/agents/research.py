from math import isclose
from typing import Literal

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
    findings: tuple[Text, ...]
    gaps: tuple[Text, ...]
    observations: tuple[dict[str, JsonValue], ...] = ()
    supported: tuple[Text, ...] = ()
    excluded: tuple[Text, ...] = ()
    hypotheses: tuple[Text, ...] = ()
    evidence_ids: tuple[Text, ...] = ()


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
        totals = response.get("window_totals", observations)
        statistics = response.get("statistics", {})
        if "provenance" in response and not any(row.get("value") is not None for row in totals):
            return {"observations": [], "findings": [], "gaps": response.get("gaps", []),
                    "statistics": statistics, "provenance": response["provenance"]}
        checks = []
        for row in totals:
            value = row.get("value")
            numerator, denominator = row.get("numerator"), row.get("denominator")
            if numerator is not None and denominator and value is not None:
                if not isclose(
                    value, numerator / denominator, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"Baseline metric conflicts with its numerator and denominator: {row['metric']}"
                    )
                checks.append(row["evidence_id"])
        indexed = {
            (row.get("dimensions", {}).get("window"), row.get("metric")): row
            for row in totals
        }
        for window in ("current", "baseline"):
            cpa, cpc, cvr = (
                indexed.get((window, key), {}).get("value")
                for key in ("cpa", "cpc", "cvr")
            )
            if (
                cpa is not None
                and cpc is not None
                and cvr
                and not isclose(cpa * cvr, cpc, rel_tol=1e-9, abs_tol=1e-12)
            ):
                raise ValueError(
                    f"Baseline CPA, CPC and CVR fail reconciliation in {window}"
                )
        decomposition = response.get("decomposition", [])
        contributions = (
            {
                component: sum(row[component] for row in decomposition)
                for component in ("structure", "within", "entered_or_left")
            }
            if decomposition
            else {}
        )
        windows = response.get("provenance", {}).get("windows", {})
        result = await self._model.ask(
            task,
            "auto_research",
            "Analyze the model baseline against the requested comparison. Distinguish counts, "
            "rates, cost and model-quality metrics. Evaluate units, time and feedback cutoffs, "
            "sample comparability and selection bias. Cite only measured, nonnull values for your supported or "
            "excluded explanations. Do not infer significance from observational aggregates, "
            "or a change in conversion propensity without comparable mature feedback.",
            {
                "comparison": plan.comparison,
                "windows": windows,
                "observations": [row if row.get("value") is not None else {
                    key: value for key, value in row.items() if key != "evidence_id"
                } for row in totals],
                "statistics": statistics,
                "gaps": response.get("gaps", []),
                "ctr_contributions": contributions,
                "reconciled_evidence_ids": checks,
            },
            _Baseline,
        )
        available = {
            row["evidence_id"]
            for row in totals
            if row.get("evidence_id") and row.get("value") is not None
        }
        if not set(result.evidence_ids) <= available:
            raise ValueError("Baseline references an unavailable observation")
        findings = result.model_dump(mode="json", exclude={"observations"})
        if "provenance" in response:
            findings["gaps"] = list(dict.fromkeys((*response["gaps"], *result.gaps)))
            findings["statistics"] = statistics
            findings["provenance"] = response["provenance"]
        findings["ctr_contributions"] = contributions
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
