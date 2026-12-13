"""LLM clients.

Two clients share one tiny interface, ``complete(messages, tools) -> LLMResponse``:

* ``OpenAIChatClient`` talks to any OpenAI-compatible chat-completions endpoint
  (OpenAI itself, or a local server such as vLLM or Ollama via ``base_url``).
* ``ScriptedClient`` replays a fixed plan, so the whole pipeline (tools, tracing,
  evals, reports) runs offline, in tests and in demos, with no API key.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, Union


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class OpenAIChatClient:
    """Client for any OpenAI-compatible chat-completions endpoint.

    The model comes from ``model`` or the ``AGENTKIT_MODEL`` environment variable,
    the endpoint from ``base_url`` or ``AGENTKIT_BASE_URL`` (default: OpenAI), and
    the key from ``api_key`` or ``OPENAI_API_KEY``. ``temperature`` and ``seed`` are
    sent only when set, because some models reject them.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        max_retries: int = 2,
        client: Any = None,
    ) -> None:
        self.model = model or os.environ.get("AGENTKIT_MODEL") or ""
        if not self.model:
            raise ValueError("Choose a model with --model or the AGENTKIT_MODEL environment variable.")
        self.temperature = temperature
        self.seed = seed
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url or os.environ.get("AGENTKIT_BASE_URL") or None,
                api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                max_retries=max_retries,
            )
        self._client = client

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.seed is not None:
            kwargs["seed"] = self.seed
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__unparsed__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = {}
        if resp.usage is not None:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens or 0,
                "completion_tokens": resp.usage.completion_tokens or 0,
            }
        return LLMResponse(content=msg.content, tool_calls=calls, usage=usage)


ScriptStep = Union[LLMResponse, Callable[[list[dict]], LLMResponse]]

_ids = itertools.count(1)


def call(name: str, **arguments: Any) -> LLMResponse:
    """A scripted turn that calls one tool."""
    return LLMResponse(content=None, tool_calls=[ToolCall(id=f"call_{next(_ids)}", name=name, arguments=arguments)])


def say(text: str) -> LLMResponse:
    """A scripted turn that gives the final answer."""
    return LLMResponse(content=text)


class ScriptedClient:
    """Replays a fixed list of turns.

    A step is an ``LLMResponse`` or a function of the message history that returns
    one, so a scripted final answer can quote the numbers the tools really returned.
    """

    def __init__(self, steps: Sequence[ScriptStep], model: str = "scripted") -> None:
        self.model = model
        self._steps = list(steps)
        self._i = 0

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        if self._i >= len(self._steps):
            return LLMResponse(content="(The script ended without a final answer.)")
        step = self._steps[self._i]
        self._i += 1
        return step(messages) if callable(step) else step


def last_tool_output(messages: list[dict], tool_name: str) -> Any:
    """Return the parsed output of the most recent call to ``tool_name``, or None.

    Handy inside scripted steps that react to what a tool returned.
    """
    names_by_id: dict[str, str] = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            names_by_id[tc["id"]] = tc["function"]["name"]
    for m in reversed(messages):
        if m.get("role") == "tool" and names_by_id.get(m.get("tool_call_id")) == tool_name:
            try:
                payload = json.loads(m["content"])
            except (json.JSONDecodeError, TypeError):
                return None
            return payload.get("output") if isinstance(payload, dict) else payload
    return None
