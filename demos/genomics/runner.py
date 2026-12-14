"""Shared by the web app and the online-demo builder: set up one agent run and save what it produced."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentkit import Agent, OpenAIChatClient, ScriptedClient, Tracer
from agentkit.evals import load_cases

from .prompts import SYSTEM_PROMPT
from .scripted import PLANS, plan
from .session import GenomicsSession

HERE = Path(__file__).parent
# The output files a page may fetch for a run. Nothing else in a run folder is served.
SERVABLE = {"workflow.py", "trace.jsonl", "answer.md", "run.json", "umap_cluster.png", "umap_cell_type.png"}


def make_agent(
    out: Path,
    tracer: Tracer,
    *,
    data: str = "synthetic",
    offline: bool = True,
    plan_name: str = "full_workflow",
    model: str | None = None,
    base_url: str | None = None,
    debug_tools: bool = False,
    llm: Any = None,
) -> tuple[GenomicsSession, Any, Agent]:
    """One analysis session, its model client (scripted for replays) and the agent that drives it."""
    session = GenomicsSession(data=data, out_dir=out, debug_tools=debug_tools)
    if llm is None:
        if offline:
            llm = ScriptedClient(plan(plan_name), model=f"scripted:{plan_name}")
        else:
            llm = OpenAIChatClient(model=model or None, base_url=base_url)
    agent = Agent(llm, session.registry(), SYSTEM_PROMPT, max_turns=24, tracer=tracer, output_guard=session.output_guard, answer_check=session.check_answer)
    return session, llm, agent


def save_outputs(session: GenomicsSession, result: Any, question: str, model: str, data: str, out: Path) -> dict[str, Any]:
    """Write workflow.py, answer.md and run.json for a finished run, and return the page's "done" event."""
    session.recorder.export(out / "workflow.py", question, model)
    (out / "answer.md").write_text(f"# Question\n\n{question}\n\n# Answer\n\n{result.answer}\n", encoding="utf-8")
    guard = {"checked": session.guard.checked, "blocked": len(session.guard.violations)}
    summary = {
        "question": question,
        "model": model,
        "data": data,
        "stopped_reason": result.stopped_reason,
        "tool_steps": len(result.steps),
        "usage": result.usage,
        "seconds": result.seconds,
        "privacy_guard": {"outputs_checked": guard["checked"], "violations_blocked": session.guard.violations},
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    files = sorted(p.name for p in out.iterdir() if p.name in SERVABLE)
    return {"kind": "done", "answer": result.answer, "files": files, "guard": guard, **summary}


def examples() -> list[dict[str, Any]]:
    """The eval questions double as the page's examples, so replays and evals use the same plans."""
    return [
        {"id": c.id, "question": " ".join(c.question.split()), "plan": c.script, "debug_tools": bool(c.options.get("debug_tools"))}
        for c in load_cases(HERE / "evals.yaml")
        if c.script in PLANS
    ]


def warm_up() -> None:
    """Run the analysis steps once on a small synthetic sample, without the agent.

    The first scanpy import and the numba compilation behind UMAP take several seconds;
    doing them at startup keeps those seconds out of the first run people watch."""
    import tempfile

    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            s = GenomicsSession(data="synthetic", out_dir=tmp)
            s.load_dataset()
            s.qc_summary()
            s.filter_cells_and_genes()
            s.normalize_and_log()
            s.select_variable_genes(n_top_genes=300)
            s.run_pca(n_comps=20)
            s.build_neighbors_and_umap()
            s.cluster_cells()
            s.find_marker_genes(n_genes=3)
        print(f"Warm-up finished in {time.time() - t0:.0f} s. Runs will start quickly now.")
    except Exception as e:  # never stop the server over this
        print(f"Warm-up skipped: {type(e).__name__}: {e}")
