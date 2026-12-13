"""Run the genomics eval suite and write an HTML report.

    python -m demos.genomics.eval --offline                 # scripted plans, no API key
    python -m demos.genomics.eval --model <model>           # a live model plans every case
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agentkit.evals import CaseResult, load_cases, run_checks, write_report

from .checks import CUSTOM_CHECKS
from .common import add_model_args, build, run_dir

DEFAULT_CASES = Path(__file__).with_name("evals.yaml")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default=str(DEFAULT_CASES))
    p.add_argument("--only", nargs="*", help="run only these case ids")
    add_model_args(p)
    args = p.parse_args(argv)

    cases = load_cases(args.cases)
    if args.only:
        cases = [c for c in cases if c.id in set(args.only)]
    out = run_dir(args.out, "eval")
    results: list[CaseResult] = []
    for case in cases:
        case_dir = out / case.id
        session, agent, tracer = build(args, case_dir, case.script, debug_tools=bool(case.options.get("debug_tools")))
        try:
            result = agent.run(case.question)
        finally:
            tracer.close()
        session.recorder.export(case_dir / "workflow.py", case.question, agent.llm.model)
        (case_dir / "answer.md").write_text(result.answer + "\n", encoding="utf-8")
        checks = run_checks(result, case.checks, {"session": session}, CUSTOM_CHECKS)
        artifacts = {"trace": str(case_dir / "trace.jsonl"), "workflow": str(case_dir / "workflow.py"), "answer": str(case_dir / "answer.md")}
        for png in sorted(case_dir.glob("*.png")):
            artifacts[png.stem] = str(png)
        cr = CaseResult(case, result, checks, artifacts)
        results.append(cr)
        status = "PASS" if cr.passed else "FAIL"
        print(f"{status}  {case.id}  ({len(result.steps)} tool steps)")
        for c in checks:
            mark = "-" if c.passed is None else ("ok" if c.passed else "XX")
            print(f"   [{mark}] {c.name}: {c.detail}")

    model = "scripted plans (offline)" if args.offline else (args.model or os.environ.get("AGENTKIT_MODEL", "unknown"))
    paths = write_report(
        results,
        out,
        "Genomics agent eval",
        meta={"model": model, "data": args.data, "cases file": Path(args.cases).name},
    )
    n_pass = sum(r.passed for r in results)
    print(f"\n{n_pass}/{len(results)} cases passed. Report: {paths['html']}")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
