import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from ad_funnel.agents.model import DeepSeek, TaskTokenBudget
from ad_funnel.artifacts.task import Payload, Source, Task, TaskRequest


class _Finding(Payload):
    conclusion: str


@pytest.mark.parametrize(
    ("invalid_outputs", "recovered"),
    [
        ((" \n    ",), True),
        (('{"conclusion":"CTR declined","_note":"unrequested"}',), True),
        (("   ", '{"conclusion":"CTR declined","_note":"unrequested"}'), True),
        (("   ", '{"conclusion":"CTR declined","_note":"unrequested"}', "   "), False),
    ],
)
async def test_invalid_completion_after_tool_output_is_retried_within_limit(
    invalid_outputs, recovered
):
    calls = []
    recorded = []
    lookups = []
    task = Task(
        task_id=uuid4(),
        caller="synthetic",
        request=TaskRequest(source=Source.QUESTION, objective="Diagnose CTR", scope=("test",)),
    )
    completions = (
        [*invalid_outputs, '{"conclusion":"CTR declined"}'] if recovered else invalid_outputs
    )
    responses = iter(
        [
            (
                "tool_calls",
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Read the metrics.",
                    "tool_calls": [
                        {
                            "id": "metric-1",
                            "type": "function",
                            "function": {"name": "metrics", "arguments": "{}"},
                        }
                    ],
                },
            ),
            *(("stop", {"role": "assistant", "content": content}) for content in completions),
        ]
    )

    def respond(request):
        calls.append(json.loads(request.content))
        finish_reason, message = next(responses)
        result = {"choices": [{"message": message, "finish_reason": finish_reason}]}
        if len(calls) == 1 or finish_reason == "stop" and len(calls) == len(completions) + 1:
            result["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        return httpx.Response(200, json=result)

    class Store:
        async def record_model(self, task_id, agent, payload, result, elapsed):
            recorded.append(result)

    async def metrics():
        lookups.append("metrics")
        return {"ctr": 0.021}

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = DeepSeek(client, "test-only", Store(), lambda *args, **kwargs: None)
        result = model.ask(
            task,
            "diagnosis",
            "Diagnose CTR.",
            {},
            _Finding,
            {"metrics": ("Read metrics.", metrics)},
        )
        if recovered:
            assert (await result).conclusion == "CTR declined"
        else:
            with pytest.raises(ValidationError):
                await result

    assert lookups == ["metrics"]
    assert len(calls) == 1 + len(completions)
    assert all(request["messages"][1:] == calls[1]["messages"][1:] for request in calls[2:])
    assert calls[-1]["messages"][-1]["tool_call_id"] == "metric-1"
    assert len(recorded) == len(calls)
    assert recorded[0]["_usage"]["total_tokens"] == 7
    if invalid_outputs:
        assert "_usage" not in recorded[1] or len(recorded) == 2
        for index, invalid in enumerate(invalid_outputs[:2], start=2):
            correction = calls[index]["messages"][0]["content"]
            assert ("extra_forbidden" if "_note" in invalid else "json_invalid") in correction


async def test_token_ceiling_applies_to_budgeted_requests_and_records_usage():
    from unittest.mock import AsyncMock

    calls = []
    task = Task(
        task_id=uuid4(),
        caller="benchmark",
        request=TaskRequest(
            source=Source.QUESTION,
            objective="Verify the diagnosis",
            scope=("case",),
        ),
    )

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"conclusion":"verified"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "total_tokens": 180,
                    "prompt_tokens": 160,
                    "completion_tokens": 20,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        store = AsyncMock()
        model = DeepSeek(client, "test-only", store, lambda *args, **kwargs: None)
        budget = TaskTokenBudget(2000)
        model.task_token_budgets[task.task_id] = budget
        await model.ask(task, "diagnosis", "Verify the diagnosis", {}, _Finding)
        assert calls[0]["max_tokens"] < budget.limit
        assert budget.allocated == 180
        assert store.record_model.await_args.args[3]["_usage"]["total_tokens"] == 180
        with pytest.raises(ValueError, match="budget exhausted"):
            await model.ask(
                task,
                "diagnosis",
                "Verify the diagnosis",
                {"evidence": "v" * 2600},
                _Finding,
            )
        assert len(calls) == 1


async def test_canonical_evidence_ids_are_restored_after_model_validation():
    class Answer(Payload):
        evidence_ids: tuple[str, ...]

    task = Task(task_id=uuid4(), caller="benchmark", request=TaskRequest(
        source=Source.QUESTION, objective="Cite the observation", scope=("case",),
    ))
    identifier = "97" * 32
    replies = iter(("invented-reference", "e1"))
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"evidence_ids": [next(replies)]}),
        }}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = DeepSeek(client, "test-only", None, lambda *args, **kwargs: None)
        result = await model.ask(task, "diagnosis", "Cite the observation", {
            "observed": [{"evidence_id": identifier, "value": 0.2}],
        }, Answer, record=False)
    assert result.evidence_ids == (identifier,)
    assert json.loads(seen[0]["messages"][1]["content"])["observed"][0]["evidence_id"] == "e1"
    assert "Use only evidence aliases" in seen[1]["messages"][0]["content"]


async def test_parallel_calls_wait_for_token_reservations_to_be_released():
    from unittest.mock import AsyncMock

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    allocations = []
    task = Task(task_id=uuid4(), caller="benchmark", request=TaskRequest(
        source=Source.QUESTION, objective="Compare a budgeted observation", scope=("case",),
    ))

    async def respond(request):
        allocations.append(json.loads(request.content)["max_tokens"])
        if len(allocations) == 1:
            first_started.set()
            await release_first.wait()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"conclusion":"verified"}'}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 180, "prompt_tokens": 160, "completion_tokens": 20},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = DeepSeek(client, "test-only", AsyncMock(), lambda *args, **kwargs: None)
        budget = TaskTokenBudget(22_000)
        model.task_token_budgets[task.task_id] = budget
        async with asyncio.timeout(5):
            async with asyncio.TaskGroup() as group:
                group.create_task(model.ask(task, "diagnosis", "Verify", {}, _Finding))
                await first_started.wait()
                group.create_task(model.ask(task, "baseline", "Verify", {}, _Finding))
                await asyncio.sleep(0)
                release_first.set()
    assert allocations == [16_384, 16_384]
    assert budget.allocated == 360
