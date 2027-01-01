import json
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from ad_funnel.agents.model import DeepSeek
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
