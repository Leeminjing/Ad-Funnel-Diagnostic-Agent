from datetime import timedelta
from uuid import UUID

from pydantic import JsonValue
from temporalio import activity
from temporalio.exceptions import ApplicationError

from ..agents.diagnostics import ChainDiagnosis
from ..agents.orchestrator import AnalysisPlan, Assessment, Orchestrator
from ..agents.research import AutoResearch, ExperimentDesigns, ExperimentResults
from ..artifacts.storage import Store
from ..artifacts.task import (
    AdStage,
    Approval,
    ApprovalTarget,
    Evidence,
    ExperimentOrder,
    Payload,
    RemediationDesign,
    RemediationPlan,
    Report,
    Task,
    Text,
)
from ..gateway import Gateway, Operation


class _PlatformReference(Payload):
    reference: Text


class _ExperimentState(Payload):
    completed: bool
    results: ExperimentResults | None


class _RemediationState(Payload):
    completed: bool
    guardrail_triggered: bool
    observations: dict[str, JsonValue]


class _RollbackResult(Payload):
    reference: Text
    restored: bool
    details: dict[str, JsonValue]


class Activities:
    def __init__(
        self,
        store: Store,
        orchestrator: Orchestrator,
        diagnosis: ChainDiagnosis,
        research: AutoResearch,
        gateway: Gateway,
        observe,
    ):
        self._store = store
        self._orchestrator = orchestrator
        self._diagnosis = diagnosis
        self._research = research
        self._gateway = gateway
        self._observe = observe

    @activity.defn
    async def accept_task(self, task: Task) -> None:
        await self._store.accept(task)

    @activity.defn
    async def start_analysis(self, task_id: UUID) -> None:
        await self._store.start_analysis(task_id)

    @activity.defn
    async def plan_analysis(self, task: Task) -> AnalysisPlan:
        return await self._orchestrator.plan(task)

    @activity.defn
    async def diagnose_stage(
        self, task: Task, plan: AnalysisPlan, stage: AdStage
    ) -> tuple[Evidence, ...]:
        return await self._diagnosis.diagnose(task, plan, stage)

    @activity.defn
    async def model_baseline(self, task: Task, plan: AnalysisPlan) -> dict:
        return await self._research.analyze_baseline(task, plan)

    @activity.defn
    async def store_evidence(self, task_id: UUID, evidence: tuple[Evidence, ...]) -> None:
        await self._store.save_evidence(task_id, evidence)

    @activity.defn
    async def assess_evidence(
        self, task: Task, plan: AnalysisPlan, evidence: tuple[Evidence, ...], baseline: dict | None
    ) -> Assessment:
        return await self._orchestrator.assess(task, plan, evidence, baseline)

    @activity.defn
    async def design_experiment(
        self,
        task: Task,
        assessment: Assessment,
        evidence: tuple[Evidence, ...],
        baseline: dict | None,
    ) -> ExperimentDesigns:
        return await self._research.design(task, assessment, evidence, baseline)

    @activity.defn
    async def prepare_remediation(
        self, task: Task, assessment: Assessment, evidence: tuple[Evidence, ...]
    ) -> RemediationDesign:
        return await self._orchestrator.prepare_remediation(task, assessment, evidence)

    @activity.defn
    async def store_document(self, document: ExperimentOrder | RemediationPlan) -> None:
        await self._store.save_document(document)

    @activity.defn
    async def record_approval(self, approval: Approval) -> None:
        await self._gateway.verify_approver(approval)
        await self._store.record_approval(approval)

    @activity.defn
    async def start_experiment(self, task: Task, approval: Approval) -> str:
        return await self._start(task, approval, Operation.START_EXPERIMENT)

    @activity.defn
    async def start_remediation(self, task: Task, approval: Approval) -> str:
        return await self._start(task, approval, Operation.APPLY_REMEDIATION)

    async def _start(self, task: Task, approval: Approval, operation: Operation) -> str:
        try:
            response = await self._gateway.invoke(task, operation, {}, approval)
            return _PlatformReference.model_validate(response).reference
        except (ValueError, PermissionError) as error:
            raise ApplicationError(str(error), non_retryable=True) from error

    @activity.defn
    async def await_experiment(
        self, task: Task, approval: Approval, reference: str
    ) -> ExperimentResults:
        data = await self._read_execution(task, approval, reference, Operation.EXPERIMENT_STATE)
        try:
            state = _ExperimentState.model_validate(data)
            if state.completed:
                if state.results is None:
                    raise ValueError("Completed experiment did not include measured results")
                return state.results
        except ValueError as error:
            raise ApplicationError(str(error), non_retryable=True) from error
        raise ApplicationError("Experiment is running", next_retry_delay=timedelta(seconds=30))

    @activity.defn
    async def await_remediation(self, task: Task, approval: Approval, reference: str) -> dict:
        data = await self._read_execution(task, approval, reference, Operation.REMEDIATION_STATE)
        try:
            state = _RemediationState.model_validate(data)
        except ValueError as error:
            raise ApplicationError(str(error), non_retryable=True) from error
        if state.completed or state.guardrail_triggered:
            return {"reference": reference, **state.model_dump(mode="json")}
        raise ApplicationError("Monitoring approved change", next_retry_delay=timedelta(seconds=30))

    async def _read_execution(
        self, task: Task, approval: Approval, reference: str, operation: Operation
    ):
        try:
            return await self._gateway.invoke(task, operation, {"reference": reference}, approval)
        except (PermissionError, ValueError) as error:
            raise ApplicationError(
                "Platform execution state request was rejected", non_retryable=True
            ) from error

    @activity.defn
    async def rollback(self, task: Task, approval: Approval, reference: str) -> dict:
        try:
            result = _RollbackResult.model_validate(
                await self._gateway.invoke(
                    task, Operation.ROLLBACK_REMEDIATION, {"reference": reference}, approval
                )
            )
            return result.model_dump(mode="json")
        except (ValueError, PermissionError) as error:
            raise ApplicationError(str(error), non_retryable=True) from error

    @activity.defn
    async def summarize_experiment(
        self, task: Task, order: ExperimentOrder, results: ExperimentResults
    ) -> dict:
        return await self._research.summarize(task, order, results)

    @activity.defn
    async def generate_report(
        self,
        task: Task,
        assessment: Assessment,
        evidence: tuple[Evidence, ...],
        experiment: dict | None,
        remediation: dict | None,
    ) -> Report:
        return await self._orchestrator.report(task, assessment, evidence, experiment, remediation)

    @activity.defn
    async def store_report(self, task_id: UUID, report: Report) -> None:
        await self._store.save_report(task_id, report)

    @activity.defn
    async def archive_task(
        self, task_id: UUID, stages: tuple[AdStage, ...], targets: tuple[ApprovalTarget, ...]
    ) -> None:
        await self._store.archive(task_id, stages, targets)

    @activity.defn
    async def observe_task(self, outcome: str, quality: bool) -> None:
        self._observe("task", outcome)
        if outcome == "succeeded":
            self._observe("completion_quality", "complete" if quality else "evidence_incomplete")

    def registered(self) -> list:
        return [
            self.accept_task,
            self.start_analysis,
            self.plan_analysis,
            self.diagnose_stage,
            self.model_baseline,
            self.store_evidence,
            self.assess_evidence,
            self.design_experiment,
            self.prepare_remediation,
            self.store_document,
            self.record_approval,
            self.start_experiment,
            self.start_remediation,
            self.await_experiment,
            self.await_remediation,
            self.rollback,
            self.summarize_experiment,
            self.generate_report,
            self.store_report,
            self.archive_task,
            self.observe_task,
        ]
