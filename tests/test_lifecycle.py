import asyncio
import json
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest
from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment

from ad_funnel.composition import _services, app
from ad_funnel.gateway import Operation, Platform


class _Identity:
    async def authenticate(self, authorization):
        return authorization.removeprefix("Bearer ")

    async def authorize(self, caller, capability, scope):
        if capability.startswith("approve:") and caller != "approver":
            raise PermissionError("Role cannot approve")


class _Platform:
    def __init__(self, *, fail_after_effect=False, guardrail_triggered=False):
        self.calls = []
        self.effects = {}
        self.failed = False
        self.fail_after_effect = fail_after_effect
        self.guardrail_triggered = guardrail_triggered

    async def invoke(self, operation, payload, *, operation_id):
        self.calls.append((operation, payload, operation_id))
        if operation_id:
            reference = self.effects.setdefault(operation_id, str(uuid4()))
            if self.fail_after_effect and not self.failed:
                self.failed = True
                raise TimeoutError("Connection lost after platform committed the write")
            if operation == Operation.ROLLBACK_REMEDIATION:
                return {
                    "reference": reference,
                    "restored": True,
                    "details": {"metric_restored": True},
                }
            return {"reference": reference}
        match operation:
            case Operation.METRIC_SLICES:
                return {
                    "slices": [{"metric": "ctr", "dimensions": {"cohort": "test"}, "value": 0.12}]
                }
            case Operation.LINK_TRACES:
                return {"traces": [{"stage": payload["stage"], "trace_id": "trace"}]}
            case Operation.MODEL_BASELINE:
                return {"observations": [{"auc": 0.76}]}
            case Operation.HISTORICAL_EXPERIMENTS:
                return {"experiments": [{"id": "past"}]}
            case Operation.EXPERIMENT_STATE:
                reads = sum(call[0] == operation for call in self.calls)
                if reads == 1:
                    return {"completed": False, "results": None}
                return {
                    "completed": True,
                    "results": {
                        "allocation": {"control": 50, "test": 50},
                        "core_metrics": {"ctr": 0.12},
                        "guardrail_metrics": {"latency": 23},
                        "stopped_by": "planned_duration",
                        "platform_statistics": {"effect": 0.02},
                        "welch_comparisons": [
                            {
                                "metric": "ctr",
                                "alternative": "two-sided",
                                "control": {
                                    "bucket": "control",
                                    "count": 50,
                                    "mean": 0.10,
                                    "standard_deviation": 0.03,
                                },
                                "treatment": {
                                    "bucket": "test",
                                    "count": 50,
                                    "mean": 0.12,
                                    "standard_deviation": 0.03,
                                },
                            }
                        ],
                    },
                }
            case Operation.REMEDIATION_STATE:
                if sum(call[0] == operation for call in self.calls) == 1:
                    raise TimeoutError("Transient timeout after remediation was applied")
                return {
                    "completed": not self.guardrail_triggered,
                    "guardrail_triggered": self.guardrail_triggered,
                    "observations": {"latency": 80 if self.guardrail_triggered else 30},
                }
        raise AssertionError(f"Unexpected operation: {operation}")


def _model_handler(branch, multiple, plan_status):

    async def respond(request):
        payload = json.loads(request.content)
        instruction = payload["messages"][0]["content"]
        finish = "stop"
        message = {"role": "assistant"}
        if instruction.startswith("Identify the requested"):
            await plan_status()
            result = {
                "start": "2026-11-01T00:00:00Z",
                "end": "2026-11-02T00:00:00Z",
                "metrics": ["ctr"],
                "comparison": "prior day",
                "stages": [],
            }
        elif instruction.startswith("Diagnose only"):
            if "tools" not in payload and payload["messages"][-1]["role"] == "user":
                result = {"anomalies": ["CTR fell"], "gaps": []}
            elif payload["messages"][-1]["role"] == "user":
                assert {tool["function"]["name"] for tool in payload["tools"]} == {
                    "metrics",
                    "traces",
                    "knowledge",
                }
                finish = "tool_calls"
                message["reasoning_content"] = "Consult the observed data."
                message["tool_calls"] = [
                    {
                        "type": "function",
                        "id": "call_metrics",
                        "function": {"name": "metrics", "arguments": "{}"},
                    }
                ]
                result = None
            else:
                assert payload["messages"][-2]["reasoning_content"] == "Consult the observed data."
                result = {"anomalies": ["CTR fell"], "gaps": []}
        elif instruction.startswith("Analyze the model baseline"):
            result = {"observations": [{"auc": 0.76}], "findings": ["AUC 0.76"], "gaps": []}
        elif instruction.startswith("Cross-check anomalies"):
            result = {
                "branch": branch,
                "attribution": ["CTR fell"],
                "evidence_strength": "insufficient" if branch == "insufficient" else "moderate",
                "recommendations": ["Review change"],
                "gaps": ["Prior period sample"] if branch == "insufficient" else [],
            }
        elif instruction.startswith("Analyze data and the references"):
            design = {
                "hypothesis": "New routing improves CTR",
                "buckets": ["control", "test"],
                "core_metrics": ["ctr"],
                "guardrail_metrics": ["latency"],
                "stop_conditions": ["planned_duration"],
            }
            designs = [design]
            if multiple:
                designs.append({**design, "hypothesis": "Alternative routing reduces latency"})
            result = {"designs": designs}
        elif instruction.startswith("Propose the specific change"):
            result = {
                "scope": ["campaign-1"],
                "change": {"routing": "previous"},
                "rollback_conditions": ["latency > 50"],
            }
        elif instruction.startswith("Summarize measured effects"):
            result = {
                "effects": ["CTR +0.02"],
                "applicable_scope": ["campaign-1"],
                "limitations": [],
            }
        elif instruction.startswith("Write the task report"):
            result = {
                "attribution": ["Unverified report attribution"],
                "evidence_strength": "moderate",
                "recommendations": ["Review change"],
                "missing_data": [],
            }
        else:
            raise AssertionError(f"Unexpected model instruction: {instruction}")
        message["content"] = json.dumps(result) if result else None
        return httpx.Response(
            200, json={"choices": [{"finish_reason": finish, "message": message}]}
        )

    return respond


@pytest.mark.integration
async def test_offline_snapshot_diagnosis_archives_even_if_model_requests_remediation(
    isolated_store, ipinyou_snapshot,
):
    from types import SimpleNamespace

    from fastapi import FastAPI

    from ad_funnel.agents.orchestrator import AnalysisPlan, DiagnosisContext
    from ad_funnel.api import router
    from ad_funnel.artifacts.task import AdStage
    from ad_funnel.composition import _OfflineIdentity
    from ad_funnel.datasets.adapters import DatasetPlatformAdapter, ObservationQuery

    snapshot, current, baseline = ipinyou_snapshot
    scope = ("offline-case",)
    metrics = ("ctr",)
    query = ObservationQuery(snapshot, current, baseline, "3358", metrics, "region")
    context = DiagnosisContext(
        plan=AnalysisPlan(start=current.start, end=current.end, metrics=metrics,
                          comparison="comparison", stages=(AdStage.BIDDING,)),
        initial_summary={"totals": {}},
    )
    identity = _OfflineIdentity([scope])
    offline = FastAPI(exception_handlers=app.exception_handlers)
    offline.include_router(router)
    offline.state.task_queue = f"ad-funnel-offline-test-{uuid4().hex}"

    async def search(query_text, *, limit, version=None):
        assert version == "fixed-version"
        assert query_text and limit > 0
        return ()

    async def unused_plan():
        pytest.fail("Offline plan must be bound before dispatch")

    offline.state.knowledge = SimpleNamespace(search=search)
    if address := os.getenv("AD_FUNNEL_TEST_TEMPORAL_ADDRESS"):
        environment = WorkflowEnvironment.from_client(
            await Client.connect(address, data_converter=pydantic_data_converter)
        )
    else:
        environment = await WorkflowEnvironment.start_time_skipping(
            data_converter=pydantic_data_converter
        )
    adapter = DatasetPlatformAdapter(
        {scope: query},
        frozenset({Operation.METRIC_SLICES, Operation.LINK_TRACES, Operation.MODEL_BASELINE}),
    )
    async with (
        environment,
        httpx.AsyncClient(
            transport=httpx.MockTransport(_model_handler("remediation", False, unused_plan))
        ) as model,
        httpx.AsyncClient() as opensearch,
        _services(
            offline, isolated_store, environment.client, model, opensearch, "test", identity,
            {Platform.RECOMMENDATION: adapter, Platform.ENGINEERING: adapter},
            diagnosis_context={scope: context}, knowledge_version="fixed-version",
        ),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=offline), base_url="http://offline",
            headers={"Authorization": f"Bearer {identity.token}"},
        ) as client,
    ):
        submitted = await client.post(
            "/tasks/engineering_question", json={"objective": "Compare CTR", "scope": scope},
        )
        assert submitted.status_code == 202
        task_id = submitted.json()["task_id"]
        async with asyncio.timeout(45):
            await environment.client.get_workflow_handle(task_id).result()
        assert (await client.get(f"/tasks/{task_id}/approval")).status_code == 404
        report = (await client.get(f"/tasks/{task_id}/report")).json()
        assert report["remediation"] is None
        case, = await offline.state.evaluation.sample(1)
        assert {item["operation"] for item in case["tools"]} == {
            "metric_slices", "link_traces", "model_baseline",
        }
        assert any(
            slice_["value"] == 0.25 and slice_["evidence_id"]
            for call in case["tools"] if call["result"] and call["operation"] == "metric_slices"
            for slice_ in call["result"]["slices"]
        )
        replay = await offline.state.evaluation.replay(case["task_id"])
        assert replay["replay"]["missing_recordings"] == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("branch", "source", "decision", "guardrail_triggered", "multiple"),
    [
        ("insufficient", "monitoring_alert", None, False, False),
        ("recommendation", "engineering_question", None, False, False),
        ("experiment", "model_iteration", True, False, False),
        ("experiment", "engineering_question", False, False, False),
        ("experiment", "model_iteration", True, False, True),
        ("remediation", "monitoring_alert", True, False, False),
        ("remediation", "monitoring_alert", True, True, False),
    ],
)
async def test_lifecycle_from_http_to_archive(
    isolated_store, branch, source, decision, guardrail_triggered, multiple
):
    if address := os.getenv("AD_FUNNEL_TEST_TEMPORAL_ADDRESS"):
        environment = WorkflowEnvironment.from_client(
            await Client.connect(address, data_converter=pydantic_data_converter)
        )
    else:
        environment = await WorkflowEnvironment.start_time_skipping(
            data_converter=pydantic_data_converter
        )
    fake = _Platform(fail_after_effect=decision is True, guardrail_triggered=guardrail_triggered)
    task_id = str(uuid4())
    path = f"/tasks/{task_id}"
    caller, approver = {"Authorization": "Bearer submitter"}, {"Authorization": "Bearer approver"}
    plan_statuses = []

    async def plan_status():
        async with await isolated_store.connect() as conn:
            row = await (await conn.execute("SELECT status FROM tasks")).fetchone()
            plan_statuses.append(row["status"])

    @asynccontextmanager
    async def worker():
        await isolated_store.migrate()
        async with (
            httpx.AsyncClient(
                transport=httpx.MockTransport(_model_handler(branch, multiple, plan_status))
            ) as model,
            httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _: httpx.Response(404)),
                base_url="http://opensearch",
            ) as search,
            _services(
                app,
                isolated_store,
                environment.client,
                model,
                search,
                "test",
                _Identity(),
                {platform: fake for platform in Platform},
            ),
        ):
            yield

    async def wait_for_document(client):
        while True:
            response = await client.get(f"{path}/approval", headers=approver)
            if response.status_code == 200:
                return response.json()
            assert response.status_code == 404, response.text
            await asyncio.sleep(0.05)

    async with (
        environment,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        async with worker():
            headers = (
                caller if branch == "recommendation" else {**caller, "Idempotency-Key": task_id}
            )
            submission = await client.post(
                f"/tasks/{source}",
                json={"objective": "Diagnose CTR", "scope": ["campaign-1"]},
                headers=headers,
            )
            assert submission.status_code == 202, submission.text
            task_id = submission.json()["task_id"]
            path = f"/tasks/{task_id}"
            handle = environment.client.get_workflow_handle(task_id)
            if decision is None:
                await asyncio.wait_for(handle.result(), 60)
                expected_document = None
            else:
                expected_document = await asyncio.wait_for(wait_for_document(client), 30)
                assert not fake.effects
        async with worker():
            if expected_document is not None:
                assert (
                    await client.get(f"{path}/approval", headers=approver)
                ).json() == expected_document
                target = expected_document["target"]
                altered = {**target, "version": target["version"] + 1}
                mismatched = await client.post(
                    f"{path}/approval", json={"target": altered, "approved": True}, headers=approver
                )
                assert mismatched.status_code == 409, mismatched.text
                denied = await client.post(
                    f"{path}/approval", json={"target": target, "approved": True}, headers=caller
                )
                assert denied.status_code == 403, denied.text
                accepted = await client.post(
                    f"{path}/approval",
                    json={"target": target, "approved": decision},
                    headers=approver,
                )
                assert accepted.status_code == 204, accepted.text
                if multiple:
                    second = await asyncio.wait_for(wait_for_document(client), 75)
                    assert second["target"] != target
                    assert second["design"]["hypothesis"] == "Alternative routing reduces latency"
                    assert (await client.get(f"{path}/report", headers=caller)).status_code == 404
                    denied_second = await client.post(
                        f"{path}/approval",
                        json={"target": second["target"], "approved": False},
                        headers=approver,
                    )
                    assert denied_second.status_code == 204
                await asyncio.wait_for(handle.result(), 90)
            report_response = await client.get(f"{path}/report", headers=caller)
            assert report_response.status_code == 200, report_response.text
            assert (await client.get(f"{path}/report", headers=approver)).status_code == 403
            report = report_response.json()
            assert report["attribution"] == ["CTR fell"]
            assert plan_statuses == ["accepted"]
            if branch == "insufficient":
                assert report["missing_data"] == ["Prior period sample"] and not fake.effects
            if branch == "recommendation":
                assert report["recommendations"] == ["Review change"] and not fake.effects
            elif decision is False:
                assert report["recommendations"] == ["Review change", "New routing improves CTR"]
                assert not fake.effects
            if branch == "experiment" and decision:
                measured = report["experiment"]
                if multiple:
                    first, rejected = measured["orders"]
                    assert first["document_id"] == target["document_id"] and first["approved"]
                    assert rejected["document_id"] == second["target"]["document_id"]
                    assert not rejected["approved"]
                    assert "Alternative routing reduces latency" in report["recommendations"]
                    measured = first["result"]
                assert measured["summary"]["applicable_scope"] == ["campaign-1"]
                assert measured["results"]["computed_statistics"][0]["effect"] == pytest.approx(
                    0.02
                )
                assert len(fake.effects) == 1
            if guardrail_triggered:
                assert report["remediation"]["rollback"]["restored"] and len(fake.effects) == 2
            elif branch == "remediation":
                assert report["remediation"]["completed"]
                assert not report["remediation"].get("rollback")
                assert len(fake.effects) == 1
            calls = [call for call in fake.calls if call[0] == Operation.METRIC_SLICES]
            assert len({payload["stage"] for _, payload, _ in calls}) == 8
            assert sum(call[0] == Operation.MODEL_BASELINE for call in fake.calls) == 1
            if decision:
                write_ids = [key for _, _, key in fake.calls if key]
                assert write_ids.count(write_ids[0]) == 2
            review = await client.post(
                f"/evaluation/cases/{task_id}/review",
                headers=approver,
                json={"attribution": ["CTR fell"]},
            )
            assert review.status_code == 200, review.text
            reviewed_cases = await client.get(
                "/evaluation/cases", params={"task_id": task_id, "limit": 1}, headers=approver
            )
            assert reviewed_cases.status_code == 200, reviewed_cases.text
            assert reviewed_cases.json()[0]["review"]["attribution"] == ["CTR fell"]
            call_count = len(fake.calls)
            replay = await client.post(f"/evaluation/cases/{task_id}/replay", headers=approver)
            assert replay.status_code == 200, replay.text
            assert len(fake.calls) == call_count
            assert plan_statuses == ["accepted", "archived"]
            replayed = replay.json()
            assert replayed["report"] == report and replayed["tools"]
            assert replayed["replay"]["matches_review"]
            assert replayed["replay"]["report"]["attribution"] == ["CTR fell"]
            assert replayed["replay"]["missing_recordings"] == []
            assert replayed["replay"]["report"]["experiment"] == report["experiment"]
            assert replayed["model_calls"] == reviewed_cases.json()[0]["model_calls"]
            assert "ad_funnel_diagnosis_accuracy_events" in (await client.get("/metrics")).text
            async with await isolated_store.connect() as conn:
                counts = await (
                    await conn.execute(
                        """SELECT status, (SELECT count(*) FROM reports WHERE task_id = tasks.task_id)
                    AS report_count FROM tasks WHERE task_id = %s""",
                        (task_id,),
                    )
                ).fetchone()
                assert counts == {"status": "archived", "report_count": 1}
