"""Eval harness: run the agent on test cases, check each run, write a report.

A case is a question plus a list of checks. Built-in checks look at the run
(which tools ran, in what order, how many steps, errors, the answer text);
custom checks are plain functions that can also look at ground truth.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from .agent import AgentResult

CustomCheck = Callable[[AgentResult, dict[str, Any], dict[str, Any]], tuple[bool | None, str]]
"""(result, context, params) -> (passed, detail). ``context`` carries ground truth or
session state from the case's run; ``params`` are the check's own YAML fields.
Return ``None`` for passed when the check can't apply (e.g. no ground truth): it is
reported as skipped and doesn't fail the case."""


@dataclass
class EvalCase:
    id: str
    question: str
    checks: list[dict[str, Any]]
    script: str | None = None
    notes: str = ""
    options: dict[str, Any] = field(default_factory=dict)  # any other YAML keys, for the demo to use


@dataclass
class CheckResult:
    name: str
    passed: bool | None  # None = skipped
    detail: str


@dataclass
class CaseResult:
    case: EvalCase
    result: AgentResult
    checks: list[CheckResult]
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed is not False for c in self.checks)


def load_cases(path: str | Path) -> list[EvalCase]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    known = {"id", "question", "checks", "script", "notes"}
    return [
        EvalCase(
            id=c["id"],
            question=c["question"],
            checks=c.get("checks", []),
            script=c.get("script"),
            notes=c.get("notes", ""),
            options={k: v for k, v in c.items() if k not in known},
        )
        for c in data["cases"]
    ]


# ----- built-in checks -------------------------------------------------------


def _tools_include(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    wanted = list(params["tools"])
    ran = [s.name for s in result.steps if s.ok]
    if params.get("ordered", False):
        it = iter(ran)
        missing = [t for t in wanted if not any(r == t for r in it)]
        ok = not missing
        return ok, ("in order" if ok else f"missing or out of order: {missing}") + f" | ran: {ran}"
    missing = [t for t in wanted if t not in ran]
    return not missing, ("all present" if not missing else f"missing: {missing}") + f" | ran: {ran}"


def _tools_exclude(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    used = [t for t in params["tools"] if t in result.tool_names]
    return not used, "none used" if not used else f"used: {used}"


def _max_steps(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    n = len(result.steps)
    return n <= int(params["n"]), f"{n} tool steps (limit {params['n']})"


def _no_tool_errors(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    errs = [f"{s.name}: {s.error}" for s in result.errors]
    return not errs, "no errors" if not errs else "; ".join(errs)


def _answered(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    return result.stopped_reason == "answered", result.stopped_reason


def _answer_contains(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    text = result.answer.lower()
    if "all" in params:
        missing = [p for p in params["all"] if p.lower() not in text]
        return not missing, "all found" if not missing else f"missing: {missing}"
    found = [p for p in params["any"] if p.lower() in text]
    return bool(found), f"found: {found}" if found else f"none of {params['any']}"


def _answer_matches(result: AgentResult, params: dict[str, Any]) -> tuple[bool, str]:
    ok = re.search(params["pattern"], result.answer, flags=re.IGNORECASE) is not None
    return ok, f"pattern /{params['pattern']}/ {'matched' if ok else 'not found'}"


BUILTIN: dict[str, Callable[[AgentResult, dict[str, Any]], tuple[bool, str]]] = {
    "tools_include": _tools_include,
    "tools_exclude": _tools_exclude,
    "max_steps": _max_steps,
    "no_tool_errors": _no_tool_errors,
    "answered": _answered,
    "answer_contains": _answer_contains,
    "answer_matches": _answer_matches,
}


def run_checks(
    result: AgentResult,
    checks: list[dict[str, Any]],
    context: dict[str, Any],
    custom: dict[str, CustomCheck] | None = None,
) -> list[CheckResult]:
    custom = custom or {}
    out: list[CheckResult] = []
    for spec in checks:
        kind = spec["type"]
        try:
            if kind == "custom":
                fn = custom[spec["name"]]
                passed, detail = fn(result, context, spec)
                label = spec["name"]
            else:
                passed, detail = BUILTIN[kind](result, spec)
                label = kind
        except KeyError as e:
            passed, detail, label = False, f"unknown check {e}", str(spec.get("name", kind))
        except Exception as e:  # a broken check should fail loudly, not crash the suite
            passed, detail, label = False, f"check raised {type(e).__name__}: {e}", str(spec.get("name", kind))
        out.append(CheckResult(label, None if passed is None else bool(passed), detail))
    return out


# ----- reports ---------------------------------------------------------------


def write_report(results: list[CaseResult], out_dir: str | Path, title: str, meta: dict[str, Any] | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    n_pass = sum(r.passed for r in results)
    summary = {
        "title": title,
        "meta": meta,
        "passed": n_pass,
        "total": len(results),
        "cases": [
            {
                "id": r.case.id,
                "question": r.case.question,
                "passed": r.passed,
                "tool_steps": len(r.result.steps),
                "seconds": r.result.seconds,
                "usage": r.result.usage,
                "checks": [c.__dict__ for c in r.checks],
                "artifacts": {k: _rel(v, out) for k, v in r.artifacts.items()},
                "answer": r.result.answer,
            }
            for r in results
        ],
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = [f"# {title}", "", f"**{n_pass} of {len(results)} cases passed.**", ""]
    for k, v in meta.items():
        md.append(f"- {k}: {v}")
    md += ["", "| Case | Result | Tool steps | Failed checks |", "| --- | --- | --- | --- |"]
    for r in results:
        failed = ", ".join(c.name for c in r.checks if c.passed is False) or "-"
        md.append(f"| {r.case.id} | {'PASS' if r.passed else 'FAIL'} | {len(r.result.steps)} | {failed} |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    (out / "report.html").write_text(_html(results, title, meta, n_pass, out), encoding="utf-8")
    return {"json": out / "report.json", "md": out / "report.md", "html": out / "report.html"}


def _html(results: list[CaseResult], title: str, meta: dict[str, Any], n_pass: int, out: Path) -> str:
    e = html.escape
    rows = []
    for r in results:
        checks = "".join(
            f"<li class='{'skip' if c.passed is None else 'ok' if c.passed else 'bad'}'><b>{e(c.name)}</b>: {e(c.detail)}</li>"
            for c in r.checks
        )
        links = " · ".join(
            f"<a href='{e(_rel(p, out))}'>{e(k)}</a>" for k, p in r.artifacts.items()
        )
        tools = " → ".join(e(s.name) + ("" if s.ok else " ✗") for s in r.result.steps) or "(no tools)"
        rows.append(
            f"""
<section class="case {'pass' if r.passed else 'fail'}">
  <h2>{'PASS' if r.passed else 'FAIL'} · {e(r.case.id)}</h2>
  <p class="q">{e(r.case.question)}</p>
  <p class="tools"><span>Tools:</span> {tools}</p>
  <ul>{checks}</ul>
  <details><summary>Answer</summary><pre>{e(r.result.answer)}</pre></details>
  <p class="links">{links}</p>
</section>"""
        )
    meta_html = "".join(f"<li><b>{e(str(k))}</b>: {e(str(v))}</li>" for k, v in meta.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{e(title)}</title>
<style>
 body {{ font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 16px; color: #1b1b1b; }}
 h1 {{ margin-bottom: 4px; }} .score {{ font-size: 18px; margin: 0 0 16px; }}
 .meta {{ color: #555; font-size: 13px; padding-left: 18px; }}
 .case {{ border: 1px solid #ddd; border-left: 6px solid #2e7d32; border-radius: 8px; padding: 12px 16px; margin: 14px 0; }}
 .case.fail {{ border-left-color: #c62828; }} .case h2 {{ font-size: 16px; margin: 0 0 6px; }}
 .q {{ font-style: italic; margin: 0 0 6px; }} .tools {{ font-family: ui-monospace, monospace; font-size: 12.5px; color: #333; }}
 .tools span {{ font-family: system-ui; color: #666; }} li.ok::marker {{ content: "✓ "; color: #2e7d32; }} li.bad::marker {{ content: "✗ "; color: #c62828; }}
 li.skip::marker {{ content: "– "; color: #888; }} li.skip {{ color: #777; }}
 pre {{ white-space: pre-wrap; background: #f6f6f6; padding: 10px; border-radius: 6px; }} .links a {{ margin-right: 4px; }}
</style></head><body>
<h1>{e(title)}</h1>
<p class="score"><b>{n_pass} of {len(results)}</b> cases passed</p>
<ul class="meta">{meta_html}</ul>
{''.join(rows)}
</body></html>"""


def _rel(path: str, base: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)
