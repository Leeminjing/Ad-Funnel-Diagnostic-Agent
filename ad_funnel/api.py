from hashlib import sha256
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import Field
from temporalio.client import RPCError, RPCStatusCode, WorkflowUpdateFailedError
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from .artifacts.task import (
    Approval,
    ApprovalTarget,
    Payload,
    Report,
    Source,
    Task,
    TaskRequest,
    Text,
)
from .evaluation import Review
from .knowledge import Document, LabeledQuery
from .orchestration.workflow import TASK_QUEUE, DiagnosisWorkflow

router = APIRouter()


async def _caller(request: Request, authorization: Annotated[str, Header()]) -> str:
    try:
        return await request.app.state.gateway.identity.authenticate(authorization)
    except PermissionError as error:
        raise HTTPException(401, "Authentication failed") from error


Caller = Annotated[str, Depends(_caller)]


class _Submission(Payload):
    objective: Text
    scope: tuple[Text, ...] = Field(min_length=1)


class _Decision(Payload):
    target: ApprovalTarget
    approved: bool


class _RetrievalCheck(Payload):
    queries: tuple[LabeledQuery, ...] = Field(min_length=1)
    limit: int = Field(gt=0)


@router.post("/tasks/{source}", status_code=202)
async def submit_task(
    source: Source,
    body: _Submission,
    request: Request,
    caller: Caller,
    idempotency_key: Annotated[UUID | None, Header(alias="Idempotency-Key")] = None,
):
    state = request.app.state
    await state.gateway.identity.authorize(caller, f"submit:{source}", body.scope)
    task_id = idempotency_key or uuid4()
    task = Task(
        task_id=task_id,
        caller=caller,
        request=TaskRequest(source=source, **body.model_dump()),
    )
    try:
        await state.temporal.start_workflow(
            DiagnosisWorkflow.run,
            task,
            id=str(task_id),
            task_queue=getattr(state, "task_queue", TASK_QUEUE),
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError as error:
        raise HTTPException(409, "Task ID already exists") from error
    return {"task_id": task_id, "status": "accepted"}


@router.get("/tasks/{task_id}/report")
async def task_report(task_id: UUID, request: Request, caller: Caller) -> Report:
    return await request.app.state.store.read_report(task_id, caller)


@router.get("/tasks/{task_id}/approval")
async def approval_document(task_id: UUID, request: Request, caller: Caller):
    state = request.app.state
    try:
        handle = state.temporal.get_workflow_handle(str(task_id))
        document = await handle.query(DiagnosisWorkflow.pending)
    except RPCError as error:
        if error.status == RPCStatusCode.NOT_FOUND:
            raise LookupError("Task does not exist") from error
        raise
    if document is None:
        raise LookupError("There is no pending approval")
    await state.gateway.identity.authorize(
        caller, f"approve:{document.target.kind}", document.target.scope
    )
    return document


@router.post("/tasks/{task_id}/approval", status_code=204)
async def decide(task_id: UUID, body: _Decision, request: Request, caller: Caller):
    if task_id != body.target.task_id:
        raise HTTPException(409, "Approval target task does not match the route")
    state = request.app.state
    approval = Approval(target=body.target, approver=caller, approved=body.approved)
    await state.gateway.verify_approver(approval)
    handle = state.temporal.get_workflow_handle(str(task_id))
    decision_id = sha256(approval.model_dump_json().encode()).hexdigest()
    try:
        await handle.execute_update(DiagnosisWorkflow.decide, approval, id=decision_id)
    except WorkflowUpdateFailedError as error:
        raise HTTPException(409, "Approval could not be recorded for this document") from error
    except RPCError as error:
        if error.status == RPCStatusCode.NOT_FOUND:
            raise LookupError("Task does not exist") from error
        raise


@router.post("/knowledge/versions")
async def ingest(documents: tuple[Document, ...], request: Request, caller: Caller):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "knowledge:ingest", ())
    return {"version": await state.knowledge.ingest(documents)}


@router.get("/knowledge/versions/{version}/search")
async def search_version(
    version: str,
    request: Request,
    caller: Caller,
    query: Annotated[str, Query(min_length=1)],
    limit: Annotated[int, Query(gt=0)],
):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "knowledge:evaluate", ())
    return await state.knowledge.search(query, limit=limit, version=version)


@router.post("/knowledge/versions/{version}/evaluation")
async def evaluate_version(version: str, check: _RetrievalCheck, request: Request, caller: Caller):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "knowledge:evaluate", ())
    return await state.knowledge.evaluate(version, check.queries, limit=check.limit)


@router.post("/knowledge/versions/{version}/publish", status_code=204)
async def publish_version(version: str, request: Request, caller: Caller):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "knowledge:publish", ())
    await state.knowledge.publish(version)


@router.get("/evaluation/cases")
async def sample_cases(
    request: Request,
    caller: Caller,
    limit: Annotated[int, Query(gt=0)],
    task_id: UUID | None = None,
):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "evaluation:sample", ())
    return await state.evaluation.sample(limit, task_id)


@router.post("/evaluation/cases/{task_id}/replay")
async def replay_case(task_id: UUID, request: Request, caller: Caller):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "evaluation:replay", ())
    return await state.evaluation.replay(task_id)


@router.post("/evaluation/cases/{task_id}/review")
async def review_case(task_id: UUID, review: Review, request: Request, caller: Caller):
    state = request.app.state
    await state.gateway.identity.authorize(caller, "evaluation:review", ())
    if review.approved_conclusion:
        await state.gateway.identity.authorize(caller, "knowledge:approve_review", ())
    return {"knowledge_version": await state.evaluation.review(task_id, caller, review)}


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request):
    return Response(request.app.state.observability.scrape(), media_type=CONTENT_TYPE_LATEST)
