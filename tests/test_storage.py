import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from ad_funnel.artifacts import storage
from ad_funnel.artifacts.task import (
    AdStage,
    ApprovalTarget,
    DocumentKind,
    Evidence,
    ExperimentDesign,
    ExperimentOrder,
    Report,
    Source,
    Task,
    TaskRequest,
)


@pytest.mark.integration
async def test_existing_evidence_survives_upgrade_and_new_items_keep_the_same_stage(empty_store):
    task_id = uuid4()
    request = TaskRequest(source=Source.ALERT, objective="Diagnose ranking", scope=("campaign-1",))
    evidence = Evidence(stage=AdStage.BIDDING, metric_slices=({"metric": "ctr", "value": 0.1},))
    migration = Path(storage.__file__).with_name("migrations") / "001_initial.sql"
    async with await empty_store.connect() as conn:
        await conn.execute(migration.read_text(encoding="utf-8"), prepare=False)
        await conn.execute("CREATE TABLE schema_migrations (name text PRIMARY KEY)")
        await conn.execute("INSERT INTO schema_migrations VALUES (%s)", (migration.name,))
        await conn.execute(
            "INSERT INTO tasks (task_id, request, caller, status) VALUES (%s, %s, 'owner', 'analyzing')",
            (task_id, Jsonb(request.model_dump(mode="json"))),
        )
        await conn.execute(
            "INSERT INTO evidence VALUES (%s, %s, %s)",
            (task_id, evidence.stage, Jsonb(evidence.model_dump(mode="json"))),
        )
    await empty_store.migrate()
    await empty_store.migrate()
    trace = Evidence(stage=AdStage.BIDDING, traces=({"trace_id": "old-task-trace"},))
    await empty_store.save_evidence(task_id, (evidence, trace))
    await empty_store.save_evidence(task_id, (evidence, trace))
    async with await empty_store.connect() as conn:
        rows = await (
            await conn.execute(
                "SELECT position, payload FROM evidence WHERE task_id = %s ORDER BY position",
                (task_id,),
            )
        ).fetchall()
    assert [Evidence.model_validate(row["payload"]) for row in rows] == [evidence, trace]
    assert [row["position"] for row in rows] == [0, 1]
    report = Report(
        attribution=("Bidding",), evidence_strength="strong", recommendations=(), missing_data=()
    )
    await empty_store.save_report(task_id, report)
    with pytest.raises(ValueError, match="incomplete evidence"):
        await empty_store.archive(task_id, (AdStage.BIDDING,), None)
    await empty_store.archive(task_id, (AdStage.BIDDING, AdStage.BIDDING), None)
    assert await empty_store.read_report(task_id, "owner") == report


@pytest.mark.integration
async def test_archive_requires_a_report_and_preserves_original_on_retry(isolated_store):
    task_id = uuid4()
    task = Task(
        task_id=task_id,
        caller="owner",
        request=TaskRequest(
            source=Source.ALERT, objective="Investigate CTR", scope=("campaign-1",)
        ),
    )
    await isolated_store.accept(task)
    await isolated_store.start_analysis(task_id)
    evidence = Evidence(
        stage=AdStage.BIDDING,
        metric_slices=({"metric": "ctr", "value": 0.1},),
        traces=(),
        citations=(),
        anomalies=(),
        gaps=(),
    )
    await isolated_store.save_evidence(task_id, (evidence,))
    with pytest.raises(ValueError, match="without a report"):
        await isolated_store.archive(task_id, (AdStage.BIDDING,), None)
    report = Report(
        attribution=("Bidding",),
        evidence_strength="moderate",
        recommendations=("Review bids",),
        missing_data=(),
    )
    await asyncio.gather(*[isolated_store.save_report(task_id, report) for _ in range(2)])
    with pytest.raises(ValueError, match="incomplete evidence"):
        await isolated_store.archive(task_id, (), None)
    await isolated_store.archive(task_id, (AdStage.BIDDING,), None)
    await isolated_store.archive(task_id, (AdStage.BIDDING,), None)
    async with await isolated_store.connect() as conn:
        await conn.execute(
            "UPDATE reports SET payload = payload - 'diagnosis' - 'observed_metrics' WHERE task_id = %s",
            (task_id,),
        )
    await isolated_store.save_report(task_id, report)
    with pytest.raises(ValueError, match="different report"):
        await isolated_store.save_report(task_id, report.model_copy(update={"attribution": ()}))
    assert await isolated_store.read_report(task_id, "owner") == report


@pytest.mark.integration
async def test_foreign_evidence_is_rejected_before_report_write(isolated_store):
    task_id = uuid4()
    await isolated_store.accept(Task(
        task_id=task_id, caller="owner",
        request=TaskRequest(source=Source.ALERT, objective="Check auction", scope=("campaign",)),
    ))
    await isolated_store.start_analysis(task_id)
    await isolated_store.save_evidence(
        task_id,
        (
            Evidence(
                stage=AdStage.BIDDING,
                evidence_id="current",
                metric_slices=(
                    {
                        "metric": "win_rate",
                        "dimensions": {"window": "current"},
                        "value": 0.4,
                    },
                ),
            ),
        ),
    )
    data = {
        "attribution": ["Bid changes"], "evidence_strength": "moderate", "recommendations": [],
        "missing_data": [], "diagnosis": [
            {"rank": 1, "stage": "bidding", "cause_code": "bidding", "finding": "Bid changes",
             "evidence_strength": "moderate", "evidence_ids": ["foreign"]},
        ],
    }
    with pytest.raises(ValueError, match="outside the task"):
        await isolated_store.save_report(task_id, Report.model_validate(data))
    data["diagnosis"][0]["evidence_ids"] = ["current"]
    observed = {
        "evidence_id": "current",
        "metric": "win_rate",
        "value": 0.4,
        "dimensions": {"window": "baseline"},
    }
    data["diagnosis"][0]["observations"] = [observed]
    with pytest.raises(ValueError, match="conflicts with evidence"):
        await isolated_store.save_report(task_id, Report.model_validate(data))
    observed["dimensions"]["window"] = "current"
    data["observed_metrics"] = {"current.win_rate": 0.5}
    with pytest.raises(ValueError, match="conflicts with the task observations"):
        await isolated_store.save_report(task_id, Report.model_validate(data))
    with pytest.raises(LookupError, match="Report is not available"):
        await isolated_store.read_report(task_id, "owner")
    data["observed_metrics"]["current.win_rate"] = 0.4
    report = Report.model_validate(data)
    await isolated_store.save_report(task_id, report)
    await isolated_store.archive(task_id, (AdStage.BIDDING,), None)
    assert await isolated_store.read_report(task_id, "owner") == report


@pytest.mark.integration
async def test_task_retains_multiple_experiment_orders(isolated_store):
    task_id = uuid4()
    scope = ("campaign-1",)
    await isolated_store.accept(
        Task(
            task_id=task_id,
            caller="owner",
            request=TaskRequest(source=Source.ITERATION, objective="Evaluate ranking", scope=scope),
        )
    )
    await isolated_store.start_analysis(task_id)
    for hypothesis in ("CTR rises", "Latency decreases"):
        order = ExperimentOrder(
            target=ApprovalTarget(
                task_id=task_id,
                kind=DocumentKind.EXPERIMENT,
                document_id=uuid4(),
                version=1,
                scope=scope,
            ),
            design=ExperimentDesign(
                hypothesis=hypothesis,
                buckets=("control", "treatment"),
                core_metrics=("ctr",),
                guardrail_metrics=("latency",),
                stop_conditions=("planned_duration",),
            ),
        )
        await isolated_store.save_document(order)
        await isolated_store.save_document(order)
    async with await isolated_store.connect() as conn:
        rows = await (
            await conn.execute(
                "SELECT design FROM task_documents WHERE task_id = %s",
                (task_id,),
            )
        ).fetchall()
        assert {row["design"]["hypothesis"] for row in rows} == {"CTR rises", "Latency decreases"}
