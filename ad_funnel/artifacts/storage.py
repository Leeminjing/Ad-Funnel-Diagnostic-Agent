from collections import Counter
from pathlib import Path
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .task import (
    AdStage,
    Approval,
    ApprovalTarget,
    DocumentStatus,
    Evidence,
    ExperimentOrder,
    RemediationPlan,
    Report,
    Status,
    Task,
)


class Store:
    def __init__(self, dsn: str):
        self._dsn = dsn

    async def connect(self):
        return await AsyncConnection.connect(self._dsn, row_factory=dict_row)

    async def migrate(self) -> None:
        async with await self.connect() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(1937308417)")
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)"
            )
            for path in sorted(Path(__file__).with_name("migrations").glob("*.sql")):
                applied = await conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE name = %s", (path.name,)
                )
                if await applied.fetchone() is None:
                    await conn.execute(path.read_text(encoding="utf-8"), prepare=False)
                    await conn.execute(
                        "INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,)
                    )

    async def accept(self, task: Task) -> None:
        async with await self.connect() as conn:
            await conn.execute(
                """INSERT INTO tasks (task_id, request, caller, status) VALUES (%s, %s, %s, %s)
                ON CONFLICT (task_id) DO NOTHING""",
                (
                    task.task_id,
                    Jsonb(task.request.model_dump(mode="json")),
                    task.caller,
                    task.status,
                ),
            )
            stored = await self._task(conn, task.task_id)
            if stored.request != task.request or stored.caller != task.caller:
                raise ValueError("Task ID is already bound to a different request")

    async def _task(self, conn, task_id: UUID, *, lock: bool = False) -> Task:
        query = "SELECT task_id, request, caller, status FROM tasks WHERE task_id = %s"
        if lock:
            query += " FOR UPDATE"
        row = await (await conn.execute(query, (task_id,))).fetchone()
        if row is None:
            raise LookupError("Task does not exist")
        return Task.model_validate(row)

    async def start_analysis(self, task_id: UUID) -> None:
        async with await self.connect() as conn:
            task = await self._task(conn, task_id, lock=True)
            if task.status == Status.ACCEPTED:
                await self._set_status(conn, task.advance(Status.ANALYZING))

    async def _set_status(self, conn, task: Task) -> None:
        await conn.execute(
            "UPDATE tasks SET status = %s WHERE task_id = %s", (task.status, task.task_id)
        )

    async def save_evidence(self, task_id: UUID, items: tuple[Evidence, ...]) -> None:
        async with await self.connect() as conn:
            task = await self._task(conn, task_id, lock=True)
            rows = await (
                await conn.execute(
                    "SELECT stage, position, payload FROM evidence WHERE task_id = %s", (task_id,)
                )
            ).fetchall()
            stored = {(row["stage"], row["position"]): row["payload"] for row in rows}
            positions = Counter()
            additions = []
            for item in items:
                position = positions[item.stage]
                positions[item.stage] += 1
                value = item.model_dump(mode="json")
                previous = stored.get((item.stage, position))
                if previous is None and task.status != Status.ARCHIVED:
                    additions.append((task_id, item.stage, position, Jsonb(value)))
                elif previous is None or Evidence.model_validate(previous) != item:
                    raise ValueError("Different evidence is already bound at this position")
            if additions:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        "INSERT INTO evidence (task_id, stage, position, payload) VALUES (%s, %s, %s, %s)",
                        additions,
                    )

    async def save_document(self, document: ExperimentOrder | RemediationPlan) -> None:
        target = document.target
        keys = (target.task_id, target.document_id, target.version)
        design = document.design.model_dump(mode="json")
        async with await self.connect() as conn:
            task = await self._task(conn, target.task_id, lock=True)
            row = await self._document(conn, target)
            if row is None and document.status == DocumentStatus.PENDING:
                if task.status != Status.ANALYZING:
                    raise ValueError("A document requires a task under analysis")
                await conn.execute(
                    """INSERT INTO task_documents
                    (task_id, document_id, version, kind, scope, status, design)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (*keys, target.kind, Jsonb(list(target.scope)), document.status, Jsonb(design)),
                )
                return
            if row is None or row["design"] != design:
                raise ValueError("Document design does not match the persisted version")
            if row["status"] == document.status:
                return
            if task.status != Status.ANALYZING:
                raise ValueError("The task can no longer update documents")
            previous = document.model_copy(update={"status": DocumentStatus(row["status"])})
            if isinstance(previous, ExperimentOrder):
                previous.advance(document.status)
            else:
                if previous.advance().status != document.status:
                    raise ValueError("Invalid remediation transition")
            await conn.execute(
                """UPDATE task_documents SET status = %s
                WHERE task_id = %s AND document_id = %s AND version = %s""",
                (document.status, *keys),
            )

    async def _document(self, conn, target: ApprovalTarget):
        row = await (
            await conn.execute(
                """SELECT kind, scope, status, design FROM task_documents
            WHERE task_id = %s AND document_id = %s AND version = %s""",
                (target.task_id, target.document_id, target.version),
            )
        ).fetchone()
        if row and (row["kind"] != target.kind or row["scope"] != list(target.scope)):
            raise ValueError("Approval target differs from its persisted document")
        return row

    async def record_approval(self, approval: Approval) -> None:
        target = approval.target
        async with await self.connect() as conn:
            await self._task(conn, target.task_id, lock=True)
            document = await self._document(conn, target)
            if document is None or document["status"] != DocumentStatus.PENDING:
                raise ValueError("Document is not awaiting approval")
            await conn.execute(
                """INSERT INTO approvals (task_id, document_id, version, approver, approved)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (
                    target.task_id,
                    target.document_id,
                    target.version,
                    approval.approver,
                    approval.approved,
                ),
            )
            if not await self._same_approval(conn, approval):
                raise ValueError("A different decision already exists")

    async def _same_approval(self, conn, approval: Approval) -> bool:
        target = approval.target
        row = await (
            await conn.execute(
                """SELECT approver, approved FROM approvals
            WHERE task_id = %s AND document_id = %s AND version = %s""",
                (target.task_id, target.document_id, target.version),
            )
        ).fetchone()
        return row == {"approver": approval.approver, "approved": approval.approved}

    async def approved_document(self, approval: Approval) -> dict:
        async with await self.connect() as conn:
            document = await self._document(conn, approval.target)
            if (
                document is None
                or not approval.approved
                or not await self._same_approval(conn, approval)
            ):
                raise PermissionError("No matching approved decision")
            return document

    async def save_report(self, task_id: UUID, report: Report) -> None:
        value = report.model_dump(mode="json")
        async with await self.connect() as conn:
            task = await self._task(conn, task_id, lock=True)
            if task.status == Status.ANALYZING:
                if report.diagnosis or report.observed_metrics:
                    evidence = await (
                        await conn.execute(
                            "SELECT payload FROM evidence WHERE task_id = %s", (task_id,)
                        )
                    ).fetchall()
                    self._check_diagnosis_evidence(value, evidence, task.request.scope)
                await conn.execute(
                    """INSERT INTO reports (task_id, payload) VALUES (%s, %s)
                    ON CONFLICT (task_id) DO NOTHING""",
                    (task_id, Jsonb(value)),
                )
            stored = await self._report(conn, task_id)
            if stored is None or Report.model_validate(stored["payload"]) != report:
                raise ValueError("A different report is already bound to this task")

    @staticmethod
    def _check_diagnosis_evidence(report, evidence, scope):
        available = {}
        totals = {}
        for row in evidence:
            payload = row["payload"]
            identifier = payload.get("evidence_id")
            records = (*payload.get("metric_slices", ()), *payload.get("traces", ()))
            if identifier and available.setdefault(identifier, records) != records:
                raise ValueError(f"Conflicting records share evidence ID {identifier}")
            for observed in payload.get("metric_slices", ()):
                dimensions = observed.get("dimensions", {})
                if set(dimensions) == {"window"} and observed.get("value") is not None:
                    totals.setdefault(
                        f"{dimensions['window']}.{observed['metric']}", set()
                    ).add(observed["value"])
        for key, value in (report.get("observed_metrics") or {}).items():
            if totals.get(key) != {value}:
                raise ValueError(
                    f"Reported metric {key} conflicts with the task observations"
                )
        for finding in report.get("diagnosis") or ():
            if not set(finding.get("scope", ())) <= set(scope):
                raise ValueError("Diagnosis claims a scope outside the task")
            identifiers = (
                *finding["evidence_ids"],
                *finding.get("counterevidence_ids", ()),
            )
            if not set(identifiers) <= available.keys():
                raise ValueError("Diagnosis references evidence outside the task")
            for observed in finding.get("observations", ()):
                records = available[observed["evidence_id"]]
                if not any(
                    all(
                        record.get(key) == observed[key]
                        for key in ("metric", "dimensions", "value")
                    )
                    for record in records
                ):
                    raise ValueError(
                        f"Reported observation conflicts with evidence {observed['evidence_id']}"
                    )

    async def _report(self, conn, task_id: UUID):
        return await (
            await conn.execute("SELECT payload FROM reports WHERE task_id = %s", (task_id,))
        ).fetchone()

    async def archive(
        self,
        task_id: UUID,
        stages: tuple[AdStage, ...],
        targets: tuple[ApprovalTarget, ...] | ApprovalTarget | None,
    ) -> None:
        if isinstance(targets, ApprovalTarget):
            targets = (targets,)
        targets = targets or ()
        async with await self.connect() as conn:
            task = await self._task(conn, task_id, lock=True)
            if task.status == Status.ARCHIVED:
                return
            report = await self._report(conn, task_id)
            if report is None:
                raise ValueError("Cannot archive without a report")
            rows = await (
                await conn.execute(
                    "SELECT stage, payload FROM evidence WHERE task_id = %s", (task_id,)
                )
            ).fetchall()
            if Counter(row["stage"] for row in rows) != Counter(stages):
                raise ValueError("Cannot archive with incomplete evidence associations")
            self._check_diagnosis_evidence(report["payload"], rows, task.request.scope)
            documents = await (
                await conn.execute(
                    "SELECT document_id, version FROM task_documents WHERE task_id = %s",
                    (task_id,),
                )
            ).fetchall()
            expected = {(target.document_id, target.version) for target in targets}
            if expected != {(row["document_id"], row["version"]) for row in documents}:
                raise ValueError("Cannot archive with incomplete document associations")
            outcomes = None
            if len(targets) > 1:
                entries = (report["payload"]["experiment"] or {}).get("orders", [])
                outcomes = {
                    (item["document_id"], item["version"]): item for item in entries
                }
                if len(entries) != len(targets) or set(outcomes) != {
                    (str(document_id), version) for document_id, version in expected
                }:
                    raise ValueError(
                        "The report must account for every experiment order"
                    )
            for target in targets:
                if target.task_id != task_id:
                    raise ValueError("Approval target belongs to a different task")
                document = await self._document(conn, target)
                if document is None:
                    raise ValueError("Cannot archive without the decision document")
                result = report["payload"][target.kind]
                approval = await (
                    await conn.execute(
                        """SELECT approved FROM approvals
                    WHERE task_id = %s AND document_id = %s AND version = %s""",
                        (task_id, target.document_id, target.version),
                    )
                ).fetchone()
                if approval is None:
                    raise ValueError("Cannot archive before the recorded decision")
                if outcomes is not None:
                    outcome = outcomes[(str(target.document_id), target.version)]
                    if outcome["approved"] != approval["approved"]:
                        raise ValueError(
                            "The experiment outcome differs from its recorded decision"
                        )
                    result = outcome.get("result")
                if approval["approved"] and (
                    result is None
                    or document["status"]
                    not in (DocumentStatus.COMPLETED, DocumentStatus.EXECUTED)
                ):
                    raise ValueError(
                        "Cannot archive before the approved operation has finished"
                    )
            await self._set_status(conn, task.advance(Status.ARCHIVED))

    async def read_report(self, task_id: UUID, caller: str) -> Report:
        async with await self.connect() as conn:
            task = await self._task(conn, task_id)
            if task.caller != caller:
                raise PermissionError("Task is outside the caller's scope")
            row = await self._report(conn, task_id)
            if row is None:
                raise LookupError("Report is not available")
            return Report.model_validate(row["payload"])

    async def audit_tool(
        self,
        task_id: UUID,
        caller: str,
        platform: str,
        operation: str,
        operation_id: str | None,
        payload: dict,
        outcome: str,
        result: dict | None = None,
    ) -> None:
        async with await self.connect() as conn:
            await conn.execute(
                """INSERT INTO tool_audit
                (task_id, caller, platform, operation, operation_id, input, outcome, result)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    task_id,
                    caller,
                    platform,
                    operation,
                    operation_id,
                    Jsonb(payload),
                    outcome,
                    Jsonb(result) if result is not None else None,
                ),
            )

    async def record_model(
        self, task_id: UUID, agent: str, payload: dict, result: dict | None, elapsed: float
    ) -> None:
        async with await self.connect() as conn:
            await conn.execute(
                """INSERT INTO model_calls (task_id, agent, messages, result, elapsed_seconds)
                VALUES (%s, %s, %s, %s, %s)""",
                (
                    task_id,
                    agent,
                    Jsonb(payload),
                    Jsonb(result) if result is not None else None,
                    elapsed,
                ),
            )
