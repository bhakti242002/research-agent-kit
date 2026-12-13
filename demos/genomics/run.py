"""Ask the genomics agent one question.

    python -m demos.genomics.run "What cell types are in this sample?" --offline
    python -m demos.genomics.run "What cell types are in this sample?" --data pbmc3k --model <model>
"""

from __future__ import annotations

import argparse
import json

from .common import add_model_args, build, run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--plan", default="full_workflow", help="scripted plan for --offline runs")
    add_model_args(p)
    args = p.parse_args(argv)

    out = run_dir(args.out, "run")
    session, agent, tracer = build(args, out, args.plan)
    try:
        result = agent.run(args.question)
    finally:
        tracer.close()

    workflow = session.recorder.export(out / "workflow.py", args.question, agent.llm.model)
    (out / "answer.md").write_text(f"# Question\n\n{args.question}\n\n# Answer\n\n{result.answer}\n", encoding="utf-8")
    summary = {
        "question": args.question,
        "model": agent.llm.model,
        "data": args.data,
        "stopped_reason": result.stopped_reason,
        "tool_steps": [{"step": s.step, "name": s.name, "ok": s.ok, "blocked": s.blocked, "seconds": s.seconds} for s in result.steps],
        "usage": result.usage,
        "seconds": result.seconds,
        "privacy_guard": {"outputs_checked": session.guard.checked, "violations_blocked": session.guard.violations},
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(result.answer)
    print("\n---")
    print(f"tool steps: {' -> '.join(s.name + ('' if s.ok else ' (failed)') for s in result.steps)}")
    print(f"outputs in: {out}")
    print(f"  trace.jsonl  every model turn and tool call")
    print(f"  {workflow.name}  re-runs the analysis without the agent")
    for png in sorted(out.glob("*.png")):
        print(f"  {png.name}")
    return 0 if result.stopped_reason == "answered" else 1


if __name__ == "__main__":
    raise SystemExit(main())
