"""The OpenAI-compatible client, tested against a fake HTTP endpoint (no network)."""

import json

from openai import OpenAI

try:  # openai>=3 ships its HTTP layer as httpx2; earlier versions use httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

from agentkit import Agent, OpenAIChatClient, ToolRegistry


def fake_endpoint(requests: list[dict]):
    replies = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}],
        },
        {"role": "assistant", "content": "The sum is 5."},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        msg = replies[len(requests) - 1]
        return httpx.Response(
            200,
            json={
                "id": f"cmpl-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    return handler


def test_round_trip_through_an_openai_compatible_endpoint():
    requests: list[dict] = []
    http = httpx.Client(transport=httpx.MockTransport(fake_endpoint(requests)))
    client = OpenAI(api_key="test", base_url="http://fake.local/v1", http_client=http)
    llm = OpenAIChatClient(model="fake-model", client=client)

    reg = ToolRegistry()

    @reg.register
    def add(a: int, b: int) -> dict:
        """Add two integers."""
        return {"sum": a + b}

    result = Agent(llm, reg, "You add numbers.").run("What is 2 + 3?")

    assert result.answer == "The sum is 5."
    assert result.steps[0].output == {"sum": 5}
    assert result.usage == {"prompt_tokens": 22, "completion_tokens": 14}
    first, second = requests
    assert first["model"] == "fake-model"
    assert first["tools"][0]["function"]["name"] == "add"
    assert "temperature" not in first  # only sent when set
    # The second request carries the assistant's tool call and the tool result, in API order.
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second["messages"][3]["tool_call_id"] == "call_a"
    assert json.loads(second["messages"][3]["content"]) == {"ok": True, "output": {"sum": 5}}
