"""The agent loop: ask the model, run the tools it calls, repeat until it answers."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ValidationError

from .llm import LLMClient, ToolCall
from .tools import ToolRegistry
from .trace import Tracer

OutputGuard = Callable[[str, Any], Any]
"""Called with (tool_name, output) after every tool run. Return the output (possibly
changed) or raise to block it; the error text goes back to the model instead."""

AnswerCheck = Callable[[str, list["ToolStep"]], "str | None"]
"""Called with (task, steps) when the model tries to give its final answer. Return None to
accept it, or a message saying what is still missing: the model gets that message and keeps
working. Each run allows at most max_checks such messages, so a stuck model still finishes."""


@dataclass
class ToolStep:
    step: int
    name: str
    arguments: dict[str, Any]
    ok: bool
    output: Any = None
    error: str | None = None
    seconds: float = 0.0
    blocked: bool = False


@dataclass
class AgentResult:
    answer: str
    steps: list[ToolStep]
    stopped_reason: str  # "answered" or "max_turns"
    usage: dict[str, int] = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def tool_names(self) -> list[str]:
        return [s.name for s in self.steps]

    @property
    def errors(self) -> list[ToolStep]:
        return [s for s in self.steps if not s.ok]


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        system_prompt: str,
        max_turns: int = 20,
        tracer: Tracer | None = None,
        output_guard: OutputGuard | None = None,
        max_output_chars: int = 6000,
        answer_check: AnswerCheck | None = None,
        max_checks: int = 2,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.tracer = tracer or Tracer()
        self.output_guard = output_guard
        self.max_output_chars = max_output_chars
        self.answer_check = answer_check
        self.max_checks = max_checks

    def run(self, task: str) -> AgentResult:
        t0 = time.time()
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        steps: list[ToolStep] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        checks = 0
        self.tracer.log("start", task=task, model=self.llm.model, tools=self.tools.names(), max_turns=self.max_turns)

        for turn in range(1, self.max_turns + 1):
            resp = self.llm.complete(messages, self.tools.schemas())
            for k in usage:
                usage[k] += int(resp.usage.get(k, 0))
            assistant: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.tool_calls:
                assistant["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in resp.tool_calls
                ]
            messages.append(assistant)
            self.tracer.log(
                "model",
                turn=turn,
                content=resp.content,
                tool_calls=[{"id": c.id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls],
                usage=resp.usage,
            )

            if not resp.tool_calls:
                missing = self.answer_check(task, steps) if self.answer_check and checks < self.max_checks else None
                if missing:  # not done yet: say what is missing and let the model continue
                    checks += 1
                    messages.append({"role": "user", "content": missing})
                    self.tracer.log("check", message=missing)
                    continue
                answer = resp.content or ""
                result = AgentResult(answer, steps, "answered", usage, messages, round(time.time() - t0, 3))
                self.tracer.log("finish", reason="answered", answer=answer, usage=usage, seconds=result.seconds, n_tool_steps=len(steps))
                return result

            for tc in resp.tool_calls:
                step = self._run_tool(tc, len(steps) + 1)
                steps.append(step)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": self._render(step)})

        answer = "Stopped: the turn limit was reached before a final answer."
        result = AgentResult(answer, steps, "max_turns", usage, messages, round(time.time() - t0, 3))
        self.tracer.log("finish", reason="max_turns", answer=answer, usage=usage, seconds=result.seconds, n_tool_steps=len(steps))
        return result

    def _run_tool(self, tc: ToolCall, n: int) -> ToolStep:
        t = time.time()
        tool = self.tools.get(tc.name)
        step = ToolStep(step=n, name=tc.name, arguments=tc.arguments, ok=False)
        if tool is None:
            step.error = f"Unknown tool '{tc.name}'. Available tools: {', '.join(self.tools.names())}."
        else:
            try:
                output = tool.run(tc.arguments)
            except ValidationError as e:
                problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}" for err in e.errors())
                step.error = f"Invalid arguments: {problems}"
            except Exception as e:  # tools fail; the model should hear why
                step.error = f"{type(e).__name__}: {e}"
            else:
                if self.output_guard is not None:
                    try:
                        output = self.output_guard(tc.name, output)
                    except Exception as e:
                        step.error = f"Blocked by output policy: {e}"
                        step.blocked = True
                if not step.blocked:
                    step.ok = True
                    step.output = output
        step.seconds = round(time.time() - t, 3)
        self.tracer.log(
            "tool",
            step=n,
            name=tc.name,
            arguments=tc.arguments,
            ok=step.ok,
            blocked=step.blocked,
            error=step.error,
            output=step.output,
            seconds=step.seconds,
        )
        return step

    def _render(self, step: ToolStep) -> str:
        payload = {"ok": True, "output": step.output} if step.ok else {"ok": False, "error": step.error}
        text = json.dumps(payload, default=str)
        if len(text) > self.max_output_chars:
            text = json.dumps({"ok": step.ok, "truncated": True, "preview": text[: self.max_output_chars]})
        return text
