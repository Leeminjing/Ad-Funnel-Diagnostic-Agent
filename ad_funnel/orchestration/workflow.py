import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from ..agents.orchestrator import AnalysisPlan, Assessment, Branch
    from ..agents.research import ExperimentDesigns, ExperimentResults
    from ..artifacts.task import (
        Approval,
        ApprovalTarget,
        DocumentKind,
        DocumentStatus,
        Evidence,
        ExperimentOrder,
        RemediationDesign,
        RemediationPlan,
        Report,
        Task,
    )


TASK_QUEUE = "ad-funnel-diagnosis"


async def _activity(name: str, *args, result=None, attempts=1):
    return await workflow.execute_activity(
        name,
        args=args,
        result_type=result,
        start_to_close_timeout=timedelta(minutes=5),
        retry_policy=RetryPolicy(maximum_attempts=attempts),
    )


@workflow.defn
class DiagnosisWorkflow:
    def __init__(self):
        self._pending: ExperimentOrder | RemediationPlan | None = None
        self._approval: Approval | None = None
        self._receiving_decision = False

    @workflow.query
    def pending(self) -> ExperimentOrder | RemediationPlan | None:
        if self._approval is None:
            return self._pending
        return None

    @workflow.update
    async def decide(self, approval: Approval) -> None:
        self._validate(approval)
        self._receiving_decision = True
        try:
            await _activity("record_approval", approval, attempts=3)
            self._approval = approval
        finally:
            self._receiving_decision = False

    @decide.validator
    def _validate(self, approval: Approval) -> None:
        if self._pending is None or self._receiving_decision or self._approval is not None:
            raise ApplicationError("No decision is currently pending", non_retryable=True)
        if approval.target != self._pending.target:
            raise ApplicationError(
                "Approval task, type, ID, version or scope differs", non_retryable=True
            )

    @workflow.run
    async def run(self, task: Task) -> Report:
        try:
            await _activity("accept_task", task, attempts=3)
            report = await self._run(task)
        except Exception:
            await _activity("observe_task", "failed", False, attempts=1)
            raise
        await _activity(
            "observe_task",
            "succeeded",
            report.evidence_strength != "insufficient" and not report.missing_data,
            attempts=1,
        )
        return report

    async def _run(self, task: Task) -> Report:
        plan = await _activity("plan_analysis", task, result=AnalysisPlan)
        await _activity("start_analysis", task.task_id, attempts=3)
        chain_work = [
            _activity("diagnose_stage", task, plan, stage, result=tuple[Evidence, ...])
            for stage in plan.stages
        ]
        chain, baseline = await asyncio.gather(
            asyncio.gather(*chain_work),
            _activity("model_baseline", task, plan, result=dict),
        )
        evidence = tuple(item for items in chain for item in items)
        await _activity("store_evidence", task.task_id, evidence, attempts=3)
        assessment = await _activity(
            "assess_evidence", task, plan, evidence, baseline, result=Assessment
        )
        targets = []
        experiment = None
        remediation = None
        if assessment.branch == Branch.EXPERIMENT:
            proposal = await _activity(
                "design_experiment", task, assessment, evidence, baseline, result=ExperimentDesigns
            )
            outcomes = []
            rejected = []
            for design in proposal.designs:
                target = self._target(task, DocumentKind.EXPERIMENT, task.request.scope)
                targets.append(target)
                order = ExperimentOrder(target=target, design=design)
                approval = await self._await_approval(order)
                outcome = {
                    "document_id": str(target.document_id),
                    "version": target.version,
                    "approved": approval.approved,
                }
                if approval.approved:
                    outcome["result"] = await self._run_experiment(task, order, approval)
                else:
                    outcome["design"] = design.model_dump(mode="json")
                    rejected.append(design.hypothesis)
                outcomes.append(outcome)
            experiment = outcomes[0].get("result") if len(outcomes) == 1 else {"orders": outcomes}
            assessment = assessment.model_copy(
                update={
                    "recommendations": (*assessment.recommendations, *rejected),
                }
            )
        elif assessment.branch == Branch.REMEDIATION:
            design = await _activity(
                "prepare_remediation", task, assessment, evidence, result=RemediationDesign
            )
            target = self._target(task, DocumentKind.REMEDIATION, design.scope)
            targets.append(target)
            remedy = RemediationPlan(target=target, design=design)
            approval = await self._await_approval(remedy)
            if approval.approved:
                remediation = await self._run_remediation(task, remedy, approval)
        report = await _activity(
            "generate_report", task, assessment, evidence, experiment, remediation, result=Report
        )
        await _activity("store_report", task.task_id, report, attempts=3)
        await _activity(
            "archive_task",
            task.task_id,
            tuple(item.stage for item in evidence),
            tuple(targets),
            attempts=3,
        )
        return report

    def _target(self, task: Task, kind: DocumentKind, scope: tuple[str, ...]) -> ApprovalTarget:
        return ApprovalTarget(
            task_id=task.task_id, kind=kind, document_id=workflow.uuid4(), version=1, scope=scope
        )

    async def _await_approval(self, document: ExperimentOrder | RemediationPlan) -> Approval:
        await _activity("store_document", document, attempts=3)
        self._pending = document
        self._approval = None
        await workflow.wait_condition(lambda: self._approval is not None)
        assert self._approval is not None
        return self._approval

    async def _run_experiment(self, task: Task, order: ExperimentOrder, approval: Approval) -> dict:
        reference = await _activity("start_experiment", task, approval, result=str, attempts=3)
        running = order.advance(DocumentStatus.RUNNING)
        await _activity("store_document", running, attempts=3)
        data = await _activity(
            "await_experiment", task, approval, reference, result=ExperimentResults, attempts=0
        )
        summary = await _activity("summarize_experiment", task, running, data, result=dict)
        await _activity("store_document", running.advance(DocumentStatus.COMPLETED), attempts=3)
        return summary

    async def _run_remediation(self, task: Task, plan: RemediationPlan, approval: Approval) -> dict:
        reference = await _activity("start_remediation", task, approval, result=str, attempts=3)
        await _activity("store_document", plan.advance(), attempts=3)
        outcome = await _activity(
            "await_remediation", task, approval, reference, result=dict, attempts=0
        )
        if outcome["guardrail_triggered"]:
            outcome["rollback"] = await _activity(
                "rollback", task, approval, reference, result=dict, attempts=3
            )
        return outcome
