import json
from collections import defaultdict
from enum import StrEnum

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from ..artifacts.task import (
    AdStage,
    DiagnosisFinding,
    Evidence,
    EvidenceStrength,
    MetricObservation,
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
    raw = {}
    knowledge = {}
    analyses = []
    cited = set()
    gaps_seen = set()
    for item in evidence:
        for citation in item.citations:
            knowledge.setdefault(citation.fragment_id, citation.model_dump(mode="json"))
        for row in (*item.metric_slices, *item.traces):
            if key := item.evidence_id:
                raw[key] = {name: (value[:3] if name == "candidates" else value)
                            for name, value in row.items() if name not in {"window", "source"}}
        if item.analysis is not None:
            analysis = item.analysis
            cited.update((*analysis.evidence_ids, *analysis.counterevidence_ids))
            stage_gaps = [gap for gap in item.gaps if gap not in gaps_seen]
            gaps_seen.update(stage_gaps)
            analyses.append(
                {
                    "stage": item.stage,
                    "anomalies": [anomaly[:280] for anomaly in item.anomalies[:3]],
                    "hypotheses": [
                        {**hypothesis.model_dump(mode="json"), "finding": hypothesis.finding[:280]}
                        for hypothesis in analysis.hypotheses
                    ],
                    "evidence_ids": analysis.evidence_ids,
                    "counterevidence_ids": analysis.counterevidence_ids,
                    "contributions": analysis.contributions[:6],
                    "gaps": stage_gaps,
                }
            )
    relevant = []
    other = []
    for key, row in raw.items():
        # Keep window totals, source-limited traces and explicitly cited records first.
        destination = (
            relevant if key in cited or len(row.get("dimensions", {})) == 1 else other
        )
        destination.append(row)
    return [*analyses, *relevant, *other[:8], *list(knowledge.values())[:4]]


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
    diagnosis: tuple[DiagnosisFinding, ...] | None = Field(default=None, max_length=3)

    @model_validator(mode="after")
    def _needs_data(self) -> "Assessment":
        if self.branch == Branch.INSUFFICIENT and not self.gaps:
            raise ValueError("An insufficient assessment must identify missing data")
        if (self.evidence_strength == "insufficient") != (self.branch == Branch.INSUFFICIENT):
            raise ValueError("An insufficient assessment cannot select an action")
        if self.diagnosis:
            Report(
                attribution=self.attribution,
                evidence_strength=self.evidence_strength,
                recommendations=self.recommendations,
                missing_data=self.gaps,
                diagnosis=self.diagnosis,
            )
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
            return context.plan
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
        known = {item.evidence_id for item in evidence if item.evidence_id}
        measurements = {
            item.evidence_id: MetricObservation(
                evidence_id=item.evidence_id, metric=row["metric"],
                dimensions=row["dimensions"], value=row["value"],
            ) for item in evidence if item.evidence_id for row in item.metric_slices
            if row.get("value") is not None and "metric" in row and "dimensions" in row
        }
        if baseline and not set(baseline.get("evidence_ids", [])) <= known:
            raise ValueError(
                "Baseline verification references evidence not saved for this task"
            )
        assessment = await self._model.ask(
            task,
            "orchestrator",
            "Cross-check anomalies against metric slices, traces, knowledge citations and any "
            "model baseline. "
            + choices
            + "Distinguish verified observations, stage location and causal explanations. "
            "A missing model version does not invalidate verified traffic contributions. "
            "Never infer a lower win rate without comparable observed denominators. Generic policy "
            "signals cannot distinguish customer restrictions from automation. Statistically and "
            "observationally indistinguishable mechanisms require zero candidates for that question. "
            "Qualify auction performance deterioration as a weak bidding hypothesis when measured "
            "win rates fall across matched segments with comparable bid denominators. Cite both "
            "windows. Missing prices or experiments limit causal attribution, but do not erase "
            "an observed auction-stage problem. A zero clearing price for a lost bid is missing data. "
            "Normal comparisons can use recommendation and zero candidates. Use strong only for "
            "direct verification with alternatives ruled out, moderate for consistent independent "
            "support with alternatives remaining, and weak for a verifiable hypothesis. Count each "
            "observation once. Use the supplied identifiers; the report will attach actual values. "
            "Preserve independent counterevidence and the limits of each candidate. Keep each verified "
            "fact concise and refer to the associated evidence label. "
            + (
                DIAGNOSIS_INSTRUCTIONS.split("Write observed_metrics", 1)[0]
                if offline
                else ""
            ),
            {
                "task": task.request.model_dump(mode="json"),
                "plan": plan.model_dump(mode="json", exclude={"offline_summary"}),
                "evidence": _prompt_evidence(evidence, offline),
                "baseline": {
                    key: value
                    for key, value in baseline.items()
                    if key != "observations"
                }
                if baseline and "provenance" in baseline
                else baseline,
            },
            Assessment,
        )
        if offline and assessment.branch in {Branch.EXPERIMENT, Branch.REMEDIATION}:
            assessment = assessment.model_copy(update={"branch": Branch.RECOMMENDATION})
        candidates = []
        unsupported = []
        for finding in assessment.diagnosis or ():
            if not {*finding.evidence_ids, *finding.counterevidence_ids} <= known:
                raise ValueError(
                    f"Candidate {finding.cause_code} references evidence outside the task"
                )
            if any(measurements.get(row.evidence_id) != row for row in finding.observations):
                raise ValueError(f"Candidate {finding.cause_code} conflicts with a measured observation")
            support = tuple(measurements[key] for key in finding.evidence_ids if key in measurements)
            counter = tuple(measurements[key] for key in finding.counterevidence_ids if key in measurements)
            if offline and not support:
                raise ValueError(
                    f"Candidate {finding.cause_code} has no citable supporting metric"
                )
            if offline and finding.cause_code == "bidding":
                windows = defaultdict(set)
                for row in support:
                    if row.metric == "win_rate":
                        stratum = json.dumps({key: value for key, value in row.dimensions.items() if key != "window"}, sort_keys=True)
                        windows[stratum].add(row.dimensions.get("window"))
                if not any({"current", "baseline"} <= labels for labels in windows.values()):
                    unsupported.append(
                        "Comparable auction denominators are required for win-rate attribution"
                    )
                    continue
            if offline and finding.cause_code in {"customer_policy", "automation"}:
                kind = (
                    "customer"
                    if finding.cause_code == "customer_policy"
                    else "automation"
                )
                if not any(
                    trace.get("strategy_kind") == kind
                    for item in evidence
                    if item.evidence_id in finding.evidence_ids
                    for trace in item.traces
                ):
                    unsupported.append(
                        "policy_decision: A source-specific policy or automation decision record is needed"
                    )
                    continue
            candidates.append(finding.model_copy(update={"observations": (*support, *counter)}))
        if assessment.diagnosis is not None:
            strengths = {"strong": 0, "moderate": 1, "weak": 2, "insufficient": 3}
            candidates.sort(key=lambda finding: strengths[finding.evidence_strength])
            assessment = assessment.model_copy(
                update={
                    "diagnosis": tuple(finding.model_copy(update={"rank": rank})
                                       for rank, finding in enumerate(candidates, 1)),
                    "gaps": tuple(dict.fromkeys((*assessment.gaps, *unsupported))),
                    **(
                        {
                            "branch": Branch.INSUFFICIENT,
                            "evidence_strength": "insufficient",
                        }
                        if unsupported and not candidates
                        else {}
                    ),
                }
            )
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
        observed = {}
        if offline:
            for item in evidence:
                for record in item.metric_slices:
                    dimensions = record.get("dimensions", {})
                    if (
                        set(dimensions) == {"window"}
                        and record.get("value") is not None
                    ):
                        key = f"{dimensions['window']}.{record['metric']}"
                        number = record["value"]
                        if observed.setdefault(key, number) != number:
                            raise ValueError(f"Conflicting observations for {key}")
        return Report(
            attribution=assessment.attribution,
            evidence_strength=assessment.evidence_strength,
            recommendations=tuple(dict.fromkeys(assessment.recommendations)),
            missing_data=tuple(dict.fromkeys(assessment.gaps)),
            experiment=experiment,
            remediation=remediation,
            diagnosis=(assessment.diagnosis or ()) if offline else assessment.diagnosis,
            observed_metrics=observed if offline else None,
        )
