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
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": finish_reason}]}
        )

    async def metrics():
        lookups.append("metrics")
        return {"ctr": 0.021}

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = DeepSeek(client, "test-only", None, None)
        result = model.ask(
            task,
            "diagnosis",
            "Diagnose CTR.",
            {},
            _Finding,
            {"metrics": ("Read metrics.", metrics)},
            record=False,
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
