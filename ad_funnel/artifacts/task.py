from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EvidenceStrength = Literal["insufficient", "weak", "moderate", "strong"]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Source(StrEnum):
    ALERT = "monitoring_alert"
    QUESTION = "engineering_question"
    ITERATION = "model_iteration"


class Status(StrEnum):
    ACCEPTED = "accepted"
    ANALYZING = "analyzing"
    ARCHIVED = "archived"


class AdStage(StrEnum):
    RECALL = "recall"
    COARSE_RANKING = "coarse_ranking"
    FINE_RANKING = "fine_ranking"
    MIXED_RANKING = "mixed_ranking"
    TRAFFIC_STRATEGY = "traffic_strategy"
    CUSTOMER_STRATEGY = "customer_strategy"
    BIDDING = "bidding"
    AUTOMATION = "automation"


class TaskRequest(Payload):
    source: Source
    objective: Text
    scope: tuple[Text, ...] = Field(min_length=1)


class Task(Payload):
    task_id: UUID
    request: TaskRequest
    caller: Text
    status: Status = Status.ACCEPTED

    def advance(self, target: Status) -> "Task":
        transitions = {Status.ACCEPTED: Status.ANALYZING, Status.ANALYZING: Status.ARCHIVED}
        if transitions.get(self.status) != target:
            raise ValueError(f"Invalid task transition: {self.status} -> {target}")
        return self.model_copy(update={"status": target})


class KnowledgeCitation(Payload):
    source: Text
    version: Text
    fragment: Text
    fragment_id: Text
    corpus_version: Text | None = None


class MetricObservation(Payload):
    evidence_id: Text
    metric: Text
    dimensions: dict[str, JsonValue]
    value: float


class MetricChange(Payload):
    metric: Text
    dimensions: dict[str, JsonValue]
    current: float | None = None
    baseline: float | None = None
    delta: float | None = None
    direction: Literal["up", "down", "flat"] | None = None
    relative_delta: float | None = None
    evidence_ids: tuple[Text, ...] = ()
    gaps: tuple[Text, ...] = ()


class StageHypothesis(Payload):
    finding: Text
    evidence_ids: tuple[Text, ...] = Field(min_length=1)
    counterevidence_ids: tuple[Text, ...] = ()
    gaps: tuple[Text, ...] = ()


class StageAnalysis(Payload):
    changes: tuple[MetricChange, ...] = ()
    contributions: tuple[dict[str, JsonValue], ...] = ()
    hypotheses: tuple[StageHypothesis, ...] = ()
    evidence_ids: tuple[Text, ...] = ()
    counterevidence_ids: tuple[Text, ...] = ()
    scope: tuple[Text, ...] = ()


class Evidence(Payload):
    stage: AdStage
    metric_slices: tuple[dict[str, JsonValue], ...] = ()
    traces: tuple[dict[str, JsonValue], ...] = ()
    citations: tuple[KnowledgeCitation, ...] = ()
    anomalies: tuple[Text, ...] = ()
    gaps: tuple[Text, ...] = ()
    evidence_id: Text | None = None
    analysis: StageAnalysis | None = None


class DocumentKind(StrEnum):
    EXPERIMENT = "experiment"
    REMEDIATION = "remediation"


class DocumentStatus(StrEnum):
    PENDING = "pending_approval"
    RUNNING = "running"
    COMPLETED = "completed"
    EXECUTED = "executed"


class ApprovalTarget(Payload):
    task_id: UUID
    kind: DocumentKind
    document_id: UUID
    version: int = Field(ge=1)
    scope: tuple[Text, ...] = Field(min_length=1)


class Approval(Payload):
    target: ApprovalTarget
    approver: Text
    approved: bool


class ExperimentDesign(Payload):
    hypothesis: Text
    buckets: tuple[Text, ...] = Field(min_length=2)
    core_metrics: tuple[Text, ...] = Field(min_length=1)
    guardrail_metrics: tuple[Text, ...] = Field(min_length=1)
    stop_conditions: tuple[Text, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_buckets(self) -> "ExperimentDesign":
        if len(set(self.buckets)) != len(self.buckets):
            raise ValueError("Experiment buckets must be distinct")
        return self


class ExperimentOrder(Payload):
    target: ApprovalTarget
    design: ExperimentDesign
    status: Literal[
        DocumentStatus.PENDING, DocumentStatus.RUNNING, DocumentStatus.COMPLETED
    ] = DocumentStatus.PENDING

    def advance(self, target: DocumentStatus) -> "ExperimentOrder":
        transitions = {
            DocumentStatus.PENDING: DocumentStatus.RUNNING,
            DocumentStatus.RUNNING: DocumentStatus.COMPLETED,
        }
        if transitions.get(self.status) != target:
            raise ValueError(f"Invalid experiment transition: {self.status} -> {target}")
        return self.model_copy(update={"status": target})


class RemediationDesign(Payload):
    scope: tuple[Text, ...] = Field(min_length=1)
    change: dict[str, JsonValue] = Field(min_length=1)
    rollback_conditions: tuple[Text, ...] = Field(min_length=1)


class RemediationPlan(Payload):
    target: ApprovalTarget
    design: RemediationDesign
    status: Literal[DocumentStatus.PENDING, DocumentStatus.EXECUTED] = (
        DocumentStatus.PENDING
    )

    def advance(self) -> "RemediationPlan":
        if self.status != DocumentStatus.PENDING:
            raise ValueError(f"Invalid remediation transition from {self.status}")
        return self.model_copy(update={"status": DocumentStatus.EXECUTED})


class DiagnosisFinding(Payload):
    cause_code: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
    stage: AdStage
    rank: int = Field(ge=1, le=3)
    finding: Text
    evidence_ids: tuple[Text, ...] = Field(min_length=1)
    contribution: float | None = None
    evidence_strength: EvidenceStrength
    missing_data: tuple[Text, ...] = ()
    counterevidence_ids: tuple[Text, ...] = ()
    scope: tuple[Text, ...] = ()
    observations: tuple[MetricObservation, ...] = ()

    @model_validator(mode="after")
    def _consistent_references(self) -> "DiagnosisFinding":
        support, counter = set(self.evidence_ids), set(self.counterevidence_ids)
        if (
            len(support) != len(self.evidence_ids)
            or len(counter) != len(self.counterevidence_ids)
            or support & counter
        ):
            raise ValueError("Support and counterevidence must be distinct")
        if any(item.evidence_id not in support | counter for item in self.observations):
            raise ValueError("An observed metric must reference the finding's evidence")
        if self.observations and self.evidence_strength == "insufficient":
            raise ValueError("Insufficient evidence cannot support a candidate cause")
        return self


class Report(Payload):
    attribution: tuple[Text, ...]
    evidence_strength: EvidenceStrength
    recommendations: tuple[Text, ...]
    missing_data: tuple[Text, ...]
    experiment: dict[str, JsonValue] | None = None
    remediation: dict[str, JsonValue] | None = None
    diagnosis: tuple[DiagnosisFinding, ...] | None = Field(default=None, max_length=3)
    observed_metrics: dict[Text, float] | None = None

    @model_validator(mode="after")
    def _ordered_findings(self) -> "Report":
        items = self.diagnosis or ()
        if tuple(item.rank for item in items) != tuple(range(1, len(items) + 1)):
            raise ValueError("Diagnosis ranks must be contiguous and ordered")
        if len({item.cause_code for item in items}) != len(items):
            raise ValueError("Diagnosis causes must be distinct")
        if self.evidence_strength == "insufficient" and items:
            raise ValueError("Insufficient evidence cannot support a candidate cause")
        strengths = ("insufficient", "weak", "moderate", "strong")
        levels = tuple(strengths.index(item.evidence_strength) for item in items)
        if any(item.observations for item in items) and levels != tuple(
            sorted(levels, reverse=True)
        ):
            raise ValueError("Diagnosis must be ordered by evidence strength")
        return self
