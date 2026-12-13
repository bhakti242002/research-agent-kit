"""Build a static copy of the web app that plays back recorded runs, with no server.

    python -m demos.genomics.build_static            # writes site/
    python -m http.server -d site 8080               # preview it at http://localhost:8080

Each example question is run once here, offline: the scripted plan makes the decisions and
the real analysis tools do the work on the synthetic data. The page then replays those
events in the browser, with the same figure, answer and downloadable files. Any static host
can serve the folder: Vercel, GitHub Pages, Netlify.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from agentkit import Agent, ScriptedClient, Tracer

from .prompts import SYSTEM_PROMPT
from .scripted import plan
from .session import GenomicsSession
from .web import STATIC, examples, save_outputs


def record(example: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    """Run one example offline and save its events and files in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    session = GenomicsSession(data="synthetic", out_dir=out, debug_tools=example["debug_tools"])
    llm = ScriptedClient(plan(example["plan"]), model=f"scripted:{example['plan']}")
    tracer = Tracer(out / "trace.jsonl")
    agent = Agent(llm, session.registry(), SYSTEM_PROMPT, max_turns=24, tracer=tracer, output_guard=session.output_guard)
    try:
        result = agent.run(example["question"])
    finally:
        tracer.close()
    events = tracer.events + [save_outputs(session, result, example["question"], llm.model, "synthetic", out)]
    (out / "events.json").write_text(json.dumps(events, default=str), encoding="utf-8")
    return events


def build(out_dir: str | Path = "site", pace: float = 0.45) -> Path:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "static").mkdir(parents=True)
    shutil.copytree(STATIC / "fonts", out / "static" / "fonts")
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    marker = '<html lang="en">'
    if marker not in page:
        raise RuntimeError("index.html no longer starts with <html lang=\"en\">; update build_static.py")
    (out / "index.html").write_text(page.replace(marker, '<html lang="en" data-mode="static">', 1), encoding="utf-8")

    recorded = []
    for example in examples():
        events = record(example, out / "runs" / example["id"])
        recorded.append(example)
        print(f"  {example['id']}: {sum(e['kind'] == 'tool' for e in events)} steps recorded")
    config = {"static": True, "examples": recorded, "pace": pace, "model": None, "has_api_key": False, "base_url": None}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="site", help="output folder (replaced if it exists)")
    p.add_argument("--pace", type=float, default=0.45, help="seconds each step shows as running during playback")
    args = p.parse_args(argv)
    print(f"Recording example runs into {args.out}/ ...")
    out = build(args.out, args.pace)
    print(f"Done. Preview with: python -m http.server -d {out} 8080")


if __name__ == "__main__":
    main()
