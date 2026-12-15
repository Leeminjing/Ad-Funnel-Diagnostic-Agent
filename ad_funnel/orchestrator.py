from enum import StrEnum

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from .model import DeepSeek
from .task import AdStage, Evidence, Payload, RemediationDesign, Report, Task, Text


class AnalysisPlan(Payload):
    start: AwareDatetime
    end: AwareDatetime
    metrics: tuple[Text, ...] = Field(min_length=1)
    comparison: Text
    stages: tuple[AdStage, ...]

    @model_validator(mode="after")
    def _check(self) -> "AnalysisPlan":
        if self.start >= self.end:
            raise ValueError("Analysis requires a nonempty time window")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("Each stage can be dispatched only once")
        return self


class Branch(StrEnum):
    INSUFFICIENT = "insufficient"
    RECOMMENDATION = "recommendation"
    EXPERIMENT = "experiment"
    REMEDIATION = "remediation"


class Assessment(Payload):
    branch: Branch
    attribution: tuple[Text, ...]
    evidence_strength: Text
    recommendations: tuple[Text, ...]
    gaps: tuple[Text, ...]

    @model_validator(mode="after")
    def _needs_data(self) -> "Assessment":
        if self.branch == Branch.INSUFFICIENT and not self.gaps:
            raise ValueError("An insufficient assessment must identify missing data")
        if self.evidence_strength not in {"insufficient", "weak", "moderate", "strong"}:
            raise ValueError("Evidence strength must be classified")
        if (self.evidence_strength == "insufficient") != (self.branch == Branch.INSUFFICIENT):
            raise ValueError("An insufficient assessment cannot select an action")
        return self


class Orchestrator:
    def __init__(self, model: DeepSeek):
        self._model = model

    async def plan(self, task: Task) -> AnalysisPlan:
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
        observed = any(item.metric_slices or item.traces for item in evidence)
        if not observed and not (baseline and baseline.get("observations")):
            return Assessment(
                branch=Branch.INSUFFICIENT,
                attribution=(),
                evidence_strength="insufficient",
                recommendations=(),
                gaps=("No observed metric slices, link traces, or model baseline",),
            )
        return await self._model.ask(
            task,
            "orchestrator",
            "Cross-check anomalies against metric slices, traces, knowledge citations and any "
            "model baseline. Select insufficient when key facts cannot be established, "
            "recommendation when advice is enough, experiment for testable uncertainty requiring "
            "a controlled test, or remediation for a well-supported change within the task scope. "
            "Tie each attribution to its evidence and record data gaps.",
            {
                "task": task.request.model_dump(mode="json"),
                "plan": plan.model_dump(mode="json"),
                "evidence": [item.model_dump(mode="json") for item in evidence],
                "baseline": baseline,
            },
            Assessment,
        )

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
        report = await self._model.ask(
            task,
            "orchestrator",
            "Write the task report. Preserve the evidence strength, attribution basis and gaps. "
            "Include applicable experiment or remediation results as supplied. When a decision was "
            "declined preserve the recommendations. Never claim an operation without a result.",
            {
                "task": task.request.model_dump(mode="json"),
                "assessment": assessment.model_dump(mode="json"),
                "evidence": [item.model_dump(mode="json") for item in evidence],
                "experiment": experiment,
                "remediation": remediation,
            },
            Report,
        )
        return Report.model_validate(
            {
                **report.model_dump(),
                "attribution": assessment.attribution,
                "evidence_strength": assessment.evidence_strength,
                "recommendations": tuple(
                    dict.fromkeys((*assessment.recommendations, *report.recommendations))
                ),
                "missing_data": tuple(dict.fromkeys((*assessment.gaps, *report.missing_data))),
                "experiment": experiment,
                "remediation": remediation,
            }
        )
