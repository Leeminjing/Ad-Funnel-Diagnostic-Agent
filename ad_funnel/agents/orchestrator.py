import json
from enum import StrEnum

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from ..artifacts.task import (
    AdStage,
    Evidence,
    EvidenceStrength,
    Payload,
    RemediationDesign,
    Report,
    Task,
    Text,
)
from .model import DeepSeek

DIAGNOSIS_INSTRUCTIONS = (
    "Give at most three diagnosis candidates in evidence order with contiguous ranks. Use "
    "cause codes candidate_coverage, coarse_ranking, fine_ranking, reranking, traffic_mix, "
    "bidding, customer_policy, automation, click_loss, or conversion_delay. Use only evidence IDs "
    "provided by this task. When the root cause cannot be determined, leave diagnosis empty and "
    "state the missing facts. Write observed_metrics using keys current.<metric> or "
    "baseline.<metric> for explicitly observed totals. Do not infer unobserved measurements."
)


def _prompt_evidence(evidence: tuple[Evidence, ...], offline: bool) -> list[dict]:
    if not offline:
        return [item.model_dump(mode="json") for item in evidence]
    # Every offline stage reads the same scoped observations. Keep one citable
    # copy per distinct observation and all stage-specific findings in the prompt.
    seen = set()
    result = []
    for item in evidence:
        if item.metric_slices or item.traces:
            for row in (*item.metric_slices, *item.traces):
                data = {k: v for k, v in row.items() if k != "evidence_id"}
                key = json.dumps(data, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    result.append(row)
        else:
            result.append(item.model_dump(mode="json", exclude_defaults=True))
    return result


class AnalysisPlan(Payload):
    start: AwareDatetime
    end: AwareDatetime
    metrics: tuple[Text, ...] = Field(min_length=1)
    comparison: Text
    stages: tuple[AdStage, ...]
    offline_summary: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def _check(self) -> "AnalysisPlan":
        if self.start >= self.end:
            raise ValueError("Analysis requires a nonempty time window")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("Each stage can be dispatched only once")
        return self


class DiagnosisContext(Payload):
    plan: AnalysisPlan
    initial_summary: dict[str, JsonValue]


class Branch(StrEnum):
    INSUFFICIENT = "insufficient"
    RECOMMENDATION = "recommendation"
    EXPERIMENT = "experiment"
    REMEDIATION = "remediation"


class Assessment(Payload):
    branch: Branch
    attribution: tuple[Text, ...]
    evidence_strength: EvidenceStrength
    recommendations: tuple[Text, ...]
    gaps: tuple[Text, ...]

    @model_validator(mode="after")
    def _needs_data(self) -> "Assessment":
        if self.branch == Branch.INSUFFICIENT and not self.gaps:
            raise ValueError("An insufficient assessment must identify missing data")
        if (self.evidence_strength == "insufficient") != (self.branch == Branch.INSUFFICIENT):
            raise ValueError("An insufficient assessment cannot select an action")
        return self


class Orchestrator:
    def __init__(self, model: DeepSeek, *, diagnosis_context=None):
        self._model = model
        self._diagnosis_context: dict[tuple[str, ...], DiagnosisContext] | None = (
            diagnosis_context
        )

    async def plan(self, task: Task) -> AnalysisPlan:
        if self._diagnosis_context is not None:
            context = self._diagnosis_context[task.request.scope]
            return context.plan.model_copy(
                update={"offline_summary": context.initial_summary}
            )
        plan = await self._model.ask(
            task,
            "orchestrator",
            "Identify the requested time window, metrics and comparison for the eight stages "
            "of funnel diagnosis within the supplied task scope.",
            task.request.model_dump(mode="json"),
            AnalysisPlan,
        )
        return plan.model_copy(update={"stages": tuple(AdStage)})

    async def assess(
        self,
        task: Task,
        plan: AnalysisPlan,
        evidence: tuple[Evidence, ...],
        baseline: dict[str, JsonValue] | None,
    ) -> Assessment:
        offline = self._diagnosis_context is not None
        observed = any(
            item.traces
            or any(record.get("value") is not None for record in item.metric_slices)
            for item in evidence
        )
        if not offline:
            observed = any(item.metric_slices or item.traces for item in evidence)
        if not observed and not (baseline and baseline.get("observations")):
            return Assessment(
                branch=Branch.INSUFFICIENT,
                attribution=(),
                evidence_strength="insufficient",
                recommendations=(),
                gaps=tuple(dict.fromkeys(gap for item in evidence for gap in item.gaps))
                or ("No observed metric slices, link traces, or model baseline",),
            )
        choices = (
            "Select insufficient when key facts cannot be established or recommendation for advice. "
            "The insufficient branch requires evidence_strength='insufficient' and at least "
            "one gap. The recommendation branch requires a non-insufficient evidence strength. "
            if offline
            else "Select insufficient when key facts cannot be established, recommendation when advice "
            "is enough, experiment for testable uncertainty requiring a controlled test, or "
            "remediation for a well-supported change within the task scope. "
        )
        assessment = await self._model.ask(
            task,
            "orchestrator",
            "Cross-check anomalies against metric slices, traces, knowledge citations and any "
            "model baseline. "
            + choices
            + "Tie each attribution to its evidence and record data gaps.",
            {
                "task": task.request.model_dump(mode="json"),
                "plan": plan.model_dump(mode="json"),
                "evidence": _prompt_evidence(evidence, offline),
                "baseline": baseline,
                **(
                    {
                        "initial_summary": self._diagnosis_context[
                            task.request.scope
                        ].initial_summary
                    }
                    if offline
                    else {}
                ),
            },
            Assessment,
        )
        if offline and assessment.branch in {Branch.EXPERIMENT, Branch.REMEDIATION}:
            assessment = assessment.model_copy(update={"branch": Branch.RECOMMENDATION})
        return assessment

    async def prepare_remediation(
        self, task: Task, assessment: Assessment, evidence: tuple[Evidence, ...]
    ) -> RemediationDesign:
        design = await self._model.ask(
            task,
            "orchestrator",
            "Propose the specific change, an explicit scope subset and observable rollback "
            "conditions. Use scope identifiers exactly as supplied.",
            {
                "task": task.request.model_dump(mode="json"),
                "assessment": assessment.model_dump(mode="json"),
                "evidence": [item.model_dump(mode="json") for item in evidence],
            },
            RemediationDesign,
        )
        if not set(design.scope).issubset(task.request.scope):
            raise ValueError("Remediation scope is outside the task request")
        return design

    async def report(
        self,
        task: Task,
        assessment: Assessment,
        evidence: tuple[Evidence, ...],
        experiment: dict | None,
        remediation: dict | None,
    ) -> Report:
        offline = self._diagnosis_context is not None
        report = await self._model.ask(
            task,
            "orchestrator",
            "Write the task report. Preserve the evidence strength, attribution basis and gaps. "
            "Include applicable experiment or remediation results as supplied. When a decision was "
            "declined preserve the recommendations. Never claim an operation without a result. "
            + (DIAGNOSIS_INSTRUCTIONS if offline else ""),
            {
                "task": task.request.model_dump(mode="json"),
                "assessment": assessment.model_dump(mode="json"),
                "evidence": _prompt_evidence(evidence, offline),
                "experiment": experiment,
                "remediation": remediation,
                **(
                    {
                        "initial_summary": self._diagnosis_context[
                            task.request.scope
                        ].initial_summary
                    }
                    if offline
                    else {}
                ),
            },
            Report,
        )
        known = {item.evidence_id for item in evidence if item.evidence_id}
        if report.diagnosis and any(
            not set(item.evidence_ids) <= known for item in report.diagnosis
        ):
            raise ValueError(
                "Report includes a diagnosis unsupported by task evidence IDs"
            )
        return Report.model_validate(
            {
                **report.model_dump(),
                "attribution": assessment.attribution,
                "evidence_strength": assessment.evidence_strength,
                "recommendations": tuple(
                    dict.fromkeys(
                        (*assessment.recommendations, *report.recommendations)
                    )
                ),
                "missing_data": tuple(
                    dict.fromkeys((
                        *assessment.gaps, *report.missing_data,
                        *(gap for item in evidence for gap in item.gaps if offline),
                    ))
                ),
                "experiment": experiment,
                "remediation": remediation,
                "diagnosis": ()
                if offline and assessment.branch == Branch.INSUFFICIENT
                else report.diagnosis,
            }
        )
