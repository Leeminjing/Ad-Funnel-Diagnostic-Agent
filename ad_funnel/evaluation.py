import asyncio
import json
from functools import partial
from types import SimpleNamespace
from uuid import UUID

from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.metrics import MeterProvider
from prometheus_client import CollectorRegistry, generate_latest
from psycopg.types.json import Jsonb

from .agents.diagnostics import ChainDiagnosis
from .agents.model import DeepSeek
from .agents.orchestrator import Orchestrator
from .agents.research import AutoResearch
from .artifacts.storage import Store
from .artifacts.task import Payload, Report, Task, Text
from .gateway import Operation
from .knowledge import CASE_REVIEW_SOURCE_PREFIX, Document, KnowledgeBase, SourceKind


class Observability:
    def __init__(self):
        self._registry = CollectorRegistry()
        self._provider = MeterProvider(
            metric_readers=[PrometheusMetricReader(registry=self._registry)]
        )
        meter = self._provider.get_meter("ad_funnel")
        self._counters = {
            name: meter.create_counter(f"ad_funnel.{name}.events")
            for name in ("model", "task", "tool", "completion_quality", "diagnosis_accuracy")
        }
        self._latency = meter.create_histogram("ad_funnel.model.duration", unit="s")

    def record(self, event: str, outcome: str, duration: float | None = None, **labels) -> None:
        dimensions = {"outcome": outcome, **labels}
        self._counters[event].add(1, dimensions)
        if duration is not None:
            self._latency.record(duration, dimensions)

    def scrape(self) -> bytes:
        return generate_latest(self._registry)

    def close(self) -> None:
        self._provider.shutdown()


class Review(Payload):
    attribution: tuple[Text, ...]
    approved_conclusion: Text | None = None


class Evaluation:
    def __init__(
        self,
        store: Store,
        model: DeepSeek,
        knowledge: KnowledgeBase,
        observe,
        *,
        diagnosis_context=None,
        knowledge_version=None,
    ):
        self._store = store
        self._model = model
        self._knowledge = knowledge
        self._observe = observe
        self._diagnosis_context = diagnosis_context
        self._knowledge_version = knowledge_version

    async def sample(self, limit: int, task_id: UUID | None = None) -> list[dict]:
        if limit <= 0:
            raise ValueError("Sample limit must be positive")
        async with await self._store.connect() as conn:
            rows = await (
                await conn.execute(
                    """SELECT t.task_id, t.request, t.caller, r.payload AS report,
                    CASE WHEN c.task_id IS NOT NULL THEN jsonb_build_object(
                        'attribution', c.attribution, 'finding', c.finding
                    ) END AS review
                FROM reports r JOIN tasks t USING (task_id)
                    LEFT JOIN case_reviews c USING (task_id)
                WHERE t.status = 'archived' AND (%s::uuid IS NULL OR t.task_id = %s)
                ORDER BY random() LIMIT %s""",
                    (task_id, task_id, limit),
                )
            ).fetchall()
            for row in rows:
                tools = await conn.execute(
                    """SELECT caller, platform, operation, operation_id, input, outcome, result
                    FROM tool_audit WHERE task_id = %s ORDER BY audit_id""",
                    (row["task_id"],),
                )
                models = await conn.execute(
                    """SELECT agent, messages, result, elapsed_seconds
                    FROM model_calls WHERE task_id = %s ORDER BY call_id""",
                    (row["task_id"],),
                )
                row["tools"] = await tools.fetchall()
                row["model_calls"] = await models.fetchall()
            return rows

    async def replay(self, task_id: UUID) -> dict:
        cases = await self.sample(1, task_id)
        if not cases:
            raise LookupError("There is no archived case for this task")
        case = cases[0]
        task = Task(task_id=task_id, caller=case["caller"], request=case["request"])

        def request_key(operation, payload):
            if operation == Operation.MODEL_BASELINE and "plan" in payload:
                payload = {
                    **payload,
                    "plan": {
                        key: value
                        for key, value in payload["plan"].items()
                        if key != "offline_summary"
                    },
                }
            return operation, json.dumps(payload, sort_keys=True)

        recorded = {
            request_key(call["operation"], call["input"]): call["result"]
            for call in case["tools"]
            if call["outcome"] == "succeeded"
        }
        metric_ids = {}
        for (operation, _), result in recorded.items():
            if operation == Operation.METRIC_SLICES:
                for row in result.get("slices", []):
                    if row.get("evidence_id"):
                        key = json.dumps(
                            {k: v for k, v in row.items() if k != "evidence_id"},
                            sort_keys=True,
                        )
                        metric_ids[key] = row["evidence_id"]
        empty_results = {
            Operation.METRIC_SLICES: {"slices": []},
            Operation.LINK_TRACES: {"traces": []},
            Operation.MODEL_BASELINE: {"observations": []},
        }
        missing = []

        async def read_recording(
            task: Task, operation: Operation, arguments: dict
        ) -> dict:
            if operation not in empty_results:
                raise ValueError("Case replay accepts only diagnostic reads")
            payload = {
                **arguments,
                "task_id": str(task.task_id),
                "scope": list(task.request.scope),
            }
            result = recorded.get(request_key(operation, payload))
            if result is None:
                missing.append({"operation": operation, "input": arguments})
                return empty_results[operation]
            if operation == Operation.MODEL_BASELINE and "window_totals" not in result:
                # The historical adapter gave baseline rows a different ID from the archived slices.
                rows = []
                for row in result.get("observations", []):
                    key = json.dumps(
                        {k: v for k, v in row.items() if k != "evidence_id"},
                        sort_keys=True,
                    )
                    if key in metric_ids:
                        rows.append({**row, "evidence_id": metric_ids[key]})
                    else:
                        rows.append(
                            {k: v for k, v in row.items() if k != "evidence_id"}
                        )
                return {**result, "observations": rows}
            return result

        model = SimpleNamespace(ask=partial(self._model.ask, record=False))
        gateway = SimpleNamespace(invoke=read_recording)
        orchestrator = Orchestrator(model, diagnosis_context=self._diagnosis_context)
        diagnosis = ChainDiagnosis(
            model, gateway, self._knowledge, knowledge_version=self._knowledge_version
        )
        research = AutoResearch(model, gateway, self._knowledge)
        plan = await orchestrator.plan(task)
        chain, baseline = await asyncio.gather(
            asyncio.gather(
                *(diagnosis.diagnose(task, plan, stage) for stage in plan.stages)
            ),
            research.analyze_baseline(task, plan),
        )
        evidence = tuple(item for items in chain for item in items)
        assessment = await orchestrator.assess(task, plan, evidence, baseline)
        previous = Report.model_validate(case["report"])
        result = await orchestrator.report(
            task, assessment, evidence, previous.experiment, previous.remediation
        )
        review = case.get("review")
        case["replay"] = {
            "report": result.model_dump(mode="json"),
            "missing_recordings": sorted(
                missing,
                key=lambda item: (item["operation"], item["input"].get("stage", "")),
            ),
            "matches_review": None
            if review is None
            else (
                {value.casefold() for value in result.attribution}
                == {value.casefold() for value in review["attribution"]}
            ),
        }
        return case

    async def review(self, task_id: UUID, reviewer: str, review: Review) -> str | None:
        finding = None
        if review.approved_conclusion:
            finding = Document(
                kind=SourceKind.CASE,
                source=f"{CASE_REVIEW_SOURCE_PREFIX}{task_id}",
                source_version="review",
                text=review.approved_conclusion,
            ).model_dump(mode="json")
        async with await self._store.connect() as conn:
            report_row = await (
                await conn.execute(
                    """SELECT payload FROM reports JOIN tasks USING (task_id)
                WHERE task_id = %s AND tasks.status = 'archived'""",
                    (task_id,),
                )
            ).fetchone()
            if report_row is None:
                raise LookupError("There is no archived case to review")
            inserted = await conn.execute(
                """INSERT INTO case_reviews (task_id, reviewer, attribution, finding)
                VALUES (%s, %s, %s, %s) ON CONFLICT (task_id) DO NOTHING""",
                (
                    task_id,
                    reviewer,
                    Jsonb(list(review.attribution)),
                    Jsonb(finding) if finding else None,
                ),
            )
            if not inserted.rowcount:
                previous = await (
                    await conn.execute(
                        "SELECT reviewer, attribution, finding FROM case_reviews WHERE task_id = %s",
                        (task_id,),
                    )
                ).fetchone()
                if previous != {
                    "reviewer": reviewer,
                    "attribution": list(review.attribution),
                    "finding": finding,
                }:
                    raise ValueError("A different review is recorded for this case")
            findings = ()
            if finding:
                rows = await (
                    await conn.execute(
                        "SELECT finding FROM case_reviews WHERE finding IS NOT NULL ORDER BY task_id"
                    )
                ).fetchall()
                findings = tuple(Document.model_validate(row["finding"]) for row in rows)
        if inserted.rowcount:
            observed = {value.casefold() for value in report_row["payload"]["attribution"]}
            actual = {value.casefold() for value in review.attribution}
            self._observe("diagnosis_accuracy", "matched" if observed == actual else "different")
        return await self._knowledge.incorporate_reviews(findings) if findings else None
