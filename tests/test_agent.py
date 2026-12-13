from typing import Annotated

from pydantic import Field

from agentkit import Agent, ScriptedClient, ToolRegistry, Tracer, call, say
from agentkit.llm import last_tool_output


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.register
    def add(a: int, b: Annotated[int, Field(ge=0)] = 2) -> dict:
        """Add two integers."""
        return {"sum": a + b}

    @reg.register
    def boom() -> dict:
        """Always fails."""
        raise RuntimeError("kaboom")

    return reg


def test_schema_comes_from_signature_and_docstring():
    schema = make_registry().get("add").schema()["function"]
    assert schema["description"] == "Add two integers."
    props = schema["parameters"]["properties"]
    assert props["a"]["type"] == "integer"
    assert props["b"]["minimum"] == 0 and props["b"]["default"] == 2
    assert schema["parameters"]["required"] == ["a"]
    assert schema["parameters"]["additionalProperties"] is False


def test_loop_runs_tools_then_answers(tmp_path):
    llm = ScriptedClient([call("add", a=3), lambda m: say(f"sum is {last_tool_output(m, 'add')['sum']}")])
    tracer = Tracer(tmp_path / "t.jsonl")
    result = Agent(llm, make_registry(), "sys", tracer=tracer).run("add 3 and 2")
    tracer.close()
    assert result.stopped_reason == "answered"
    assert result.answer == "sum is 5"
    assert result.tool_names == ["add"]
    kinds = [e["kind"] for e in tracer.events]
    assert kinds == ["start", "model", "tool", "model", "finish"]
    assert (tmp_path / "t.jsonl").read_text().count("\n") == 5


def test_errors_go_back_to_the_model_instead_of_crashing():
    llm = ScriptedClient([call("add", a="x"), call("add", a=1, b=-1), call("boom"), call("nope"), say("done")])
    result = Agent(llm, make_registry(), "sys").run("go")
    errors = [s.error for s in result.steps]
    assert "Invalid arguments" in errors[0]
    assert "greater than or equal to 0" in errors[1]
    assert errors[2] == "RuntimeError: kaboom"
    assert "Unknown tool 'nope'" in errors[3]
    assert result.answer == "done"
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert all('"ok": false' in m["content"] for m in tool_msgs)


def test_turn_limit_stops_a_looping_model():
    llm = ScriptedClient([call("add", a=1)] * 10)
    result = Agent(llm, make_registry(), "sys", max_turns=3).run("loop")
    assert result.stopped_reason == "max_turns"
    assert len(result.steps) == 3


def test_output_guard_blocks_and_reports():
    def guard(name, output):
        if output["sum"] > 4:
            raise ValueError("too big")
        return output

    llm = ScriptedClient([call("add", a=1), call("add", a=9), say("ok")])
    result = Agent(llm, make_registry(), "sys", output_guard=guard).run("go")
    assert result.steps[0].ok and not result.steps[0].blocked
    assert result.steps[1].blocked and "too big" in result.steps[1].error
