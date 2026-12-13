import json

from agentkit import ScriptedClient, call, say
from agentkit.agent import Agent
from agentkit.evals import CaseResult, EvalCase, run_checks, write_report
from agentkit.tools import ToolRegistry
from demos.genomics import eval as genomics_eval


def test_builtin_checks_and_skips(tmp_path):
    reg = ToolRegistry()
    reg.register(lambda: {"v": 1}, name="ping", description="ping")
    result = Agent(ScriptedClient([call("ping"), say("pong, cluster 2")]), reg, "sys").run("q")
    checks = run_checks(
        result,
        [
            {"type": "tools_include", "tools": ["ping"]},
            {"type": "tools_exclude", "tools": ["other"]},
            {"type": "answer_matches", "pattern": r"cluster\s+\d+"},
            {"type": "answer_contains", "all": ["pong", "missing"]},
            {"type": "custom", "name": "skipper"},
        ],
        {},
        {"skipper": lambda r, c, p: (None, "skipped")},
    )
    assert [c.passed for c in checks] == [True, True, True, False, None]
    case = CaseResult(EvalCase("c", "q", []), result, checks[:3] + checks[4:])
    assert case.passed  # a skipped check doesn't fail the case
    paths = write_report([case], tmp_path, "t")
    assert json.loads(paths["json"].read_text())["passed"] == 1
    assert "PASS" in paths["html"].read_text()


def test_offline_genomics_suite_passes(tmp_path):
    code = genomics_eval.main(["--offline", "--out", str(tmp_path)])
    assert code == 0
    report = next(tmp_path.glob("*-eval/report.json"))
    data = json.loads(report.read_text())
    assert data["passed"] == data["total"] == 4
