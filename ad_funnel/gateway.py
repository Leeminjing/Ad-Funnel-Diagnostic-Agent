from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from .artifacts.storage import Store
from .artifacts.task import Approval, DocumentKind, Task


class Platform(StrEnum):
    RECOMMENDATION = "recommendation"
    EXPERIMENT = "experiment"
    ENGINEERING = "engineering"


class Operation(StrEnum):
    METRIC_SLICES = "metric_slices"
    LINK_TRACES = "link_traces"
    MODEL_BASELINE = "model_baseline"
    HISTORICAL_EXPERIMENTS = "historical_experiments"
    START_EXPERIMENT = "start_experiment"
    EXPERIMENT_STATE = "experiment_state"
    APPLY_REMEDIATION = "apply_remediation"
    REMEDIATION_STATE = "remediation_state"
    ROLLBACK_REMEDIATION = "rollback_remediation"


_PLATFORMS = {
    Operation.METRIC_SLICES: Platform.RECOMMENDATION,
    Operation.LINK_TRACES: Platform.ENGINEERING,
    Operation.MODEL_BASELINE: Platform.RECOMMENDATION,
    Operation.HISTORICAL_EXPERIMENTS: Platform.EXPERIMENT,
    Operation.START_EXPERIMENT: Platform.EXPERIMENT,
    Operation.EXPERIMENT_STATE: Platform.EXPERIMENT,
    Operation.APPLY_REMEDIATION: Platform.RECOMMENDATION,
    Operation.REMEDIATION_STATE: Platform.RECOMMENDATION,
    Operation.ROLLBACK_REMEDIATION: Platform.RECOMMENDATION,
}

_WRITES = {
    Operation.START_EXPERIMENT: DocumentKind.EXPERIMENT,
    Operation.APPLY_REMEDIATION: DocumentKind.REMEDIATION,
    Operation.ROLLBACK_REMEDIATION: DocumentKind.REMEDIATION,
}


class IdentityProvider(Protocol):
    async def authenticate(self, authorization: str) -> str: ...

    async def authorize(self, caller: str, capability: str, scope: tuple[str, ...]) -> None: ...


class PlatformAdapter(Protocol):
    async def invoke(
        self, operation: Operation, payload: dict, *, operation_id: str | None
    ) -> dict:
        """Execute in the supplied scope, reconciling writes by operation_id on retries."""
        ...


class Gateway:
    def __init__(
        self,
        store: Store,
        identity: IdentityProvider,
        adapters: Mapping[Platform, PlatformAdapter],
        observe,
    ):
        self._store = store
        self.identity = identity
        self._adapters = adapters
        self._observe = observe

    async def verify_approver(self, approval: Approval) -> None:
        await self.identity.authorize(
            approval.approver, f"approve:{approval.target.kind}", approval.target.scope
        )

    async def invoke(
        self,
        task: Task,
        operation: Operation,
        arguments: dict,
        approval: Approval | None = None,
    ) -> dict:
        platform = _PLATFORMS[operation]
        operation_id = None
        caller = task.caller if approval is None else approval.approver
        payload = {**arguments, "task_id": str(task.task_id), "scope": list(task.request.scope)}
        try:
            if operation in _WRITES:
                document = await self._approved_write(task.task_id, operation, approval)
                target = approval.target
                operation_id = f"{target.task_id}/{target.document_id}/{target.version}/{operation}"
                payload.update(
                    scope=list(target.scope),
                    design=document["design"],
                    target=target.model_dump(mode="json"),
                )
            elif approval is not None:
                target = approval.target
                if target.task_id != task.task_id:
                    raise PermissionError("Approval belongs to a different task")
                payload["scope"] = list(target.scope)
            await self.identity.authorize(caller, str(operation), tuple(payload["scope"]))
        except (PermissionError, ValueError):
            await self._audit(task, platform, operation, caller, operation_id, payload, "denied")
            raise
        await self._audit(task, platform, operation, caller, operation_id, payload, "started")
        try:
            result = await self._adapters[platform].invoke(
                operation, payload, operation_id=operation_id
            )
        except Exception as error:
            await self._audit(
                task,
                platform,
                operation,
                caller,
                operation_id,
                payload,
                "failed",
                {"error_type": type(error).__name__},
            )
            raise
        await self._audit(
            task, platform, operation, caller, operation_id, payload, "succeeded", result
        )
        return result

    async def _approved_write(
        self, task_id: UUID, operation: Operation, approval: Approval | None
    ) -> dict:
        if approval is None or approval.target.task_id != task_id:
            raise PermissionError("This operation requires approval for the current task")
        if approval.target.kind != _WRITES[operation]:
            raise PermissionError("Approval is for a different kind of document")
        await self.verify_approver(approval)
        return await self._store.approved_document(approval)

    async def _audit(
        self, task, platform, operation, caller, operation_id, payload, outcome, result=None
    ) -> None:
        await self._store.audit_tool(
            task.task_id, caller, platform, operation, operation_id, payload, outcome, result
        )
        if outcome != "started":
            self._observe("tool", outcome, operation=str(operation))
