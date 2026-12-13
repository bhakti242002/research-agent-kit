"""Build the online demo: a static copy of the web app that plays back recorded runs.

    # Record real runs: a model chooses every step and writes every answer (uses your API key once)
    export OPENAI_API_KEY=...
    python -m demos.genomics.build_site --model <model-name>

    # Or with a local open-source model through Ollama, no paid key needed
    OPENAI_API_KEY=ollama python -m demos.genomics.build_site --model llama3.1 --base-url http://localhost:11434/v1

    # Real data: the public 10x PBMC 3k dataset (scanpy downloads it once)
    python -m demos.genomics.build_site --model <model-name> --data pbmc3k

    # Without a model: the scripted plans stand in for it (what the tests use)
    python -m demos.genomics.build_site

Each example question is run once, here, with the real analysis tools on the synthetic data.
The page then replays the recorded events in the browser and says which model made them, so
the published demo needs no server and no key, and visitors can't spend yours. Output goes to
docs/, which GitHub Pages can serve; commit it after rebuilding.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

from agentkit import Tracer

from .runner import HERE, examples, make_agent, save_outputs, warm_up

STATIC = HERE / "static"
DATA_LABELS = {"synthetic": "synthetic PBMC data", "pbmc3k": "the public PBMC 3k dataset"}


def data_label(data: str) -> str:
    return DATA_LABELS.get(data, f"the dataset {Path(data).name}")


def build(
    out: str | Path = "docs",
    pace: float = 0.45,
    model: str | None = None,
    base_url: str | None = None,
    client_factory: Callable[[dict], Any] | None = None,
    data: str = "synthetic",
) -> list[dict]:
    """Record every example and write the site. With a model (or a client factory), the runs are live."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    live = bool(model or client_factory)
    staging = out / ".recordings-new"
    if staging.exists():
        shutil.rmtree(staging)
    warm_up()  # so the recorded timings reflect a warmed-up process, as on a running server

    built, models = [], set()
    try:
        for ex in examples():
            folder = staging / ex["id"]
            folder.mkdir(parents=True)
            tracer = Tracer(folder / "trace.jsonl")
            try:
                session, llm, agent = make_agent(
                    folder,
                    tracer,
                    data=data,
                    offline=not live,
                    plan_name=ex["plan"],
                    model=model,
                    base_url=base_url,
                    debug_tools=ex["debug_tools"],
                    llm=client_factory(ex) if client_factory else None,
                )
                result = agent.run(ex["question"])
                done = save_outputs(session, result, ex["question"], llm.model, data, folder)
            finally:
                tracer.close()
            (folder / "events.json").write_text(json.dumps(tracer.events + [done], default=str), encoding="utf-8")
            models.add(llm.model)
            built.append({"id": ex["id"], "steps": done["tool_steps"], "answered": done["stopped_reason"] == "answered"})
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)  # keep the previous site intact
        raise

    recordings = out / "recordings"
    if recordings.exists():
        shutil.rmtree(recordings)
    staging.rename(recordings)

    page = (STATIC / "index.html").read_text(encoding="utf-8")
    page = page.replace('<html lang="en">', '<html lang="en" data-mode="static">', 1)
    (out / "index.html").write_text(page, encoding="utf-8")
    fonts = out / "static" / "fonts"
    if fonts.exists():
        shutil.rmtree(fonts)
    shutil.copytree(STATIC / "fonts", fonts)
    config = {
        "static": True,
        "examples": examples(),
        "pace": pace,
        "built": dt.date.today().isoformat(),
        "recorded_with": "live model" if live else "scripted plans",
        "data": data if data in DATA_LABELS else Path(data).name,
        "data_label": data_label(data),
        "model": ", ".join(sorted(models)) if live else None,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")  # serve the files as they are
    return built


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="record real runs with this model (needs OPENAI_API_KEY); omit to use the scripted plans")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for Ollama")
    p.add_argument(
        "--data",
        default="synthetic",
        choices=["synthetic", "pbmc3k"],
        help="synthetic (default) or pbmc3k. The site is public, so it only records public data.",
    )
    p.add_argument("--out", default="docs", help="output folder (default: docs)")
    p.add_argument("--pace", type=float, default=0.45, help="seconds each replayed step shows as running")
    args = p.parse_args(argv)
    if args.model and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY first. For a local endpoint such as Ollama, any value works.")
    who = args.model if args.model else "the scripted plans (no model)"
    print(f"Recording with {who} on {data_label(args.data)} ...")
    for b in build(args.out, args.pace, args.model, args.base_url, data=args.data):
        print(f"  {b['id']}: {b['steps']} tool steps{'' if b['answered'] else ' (stopped before answering)'}")
    print(f"Site written to {Path(args.out).resolve()}")
    print(f"Preview it with: python -m http.server -d {args.out} 8001   then open http://localhost:8001")


if __name__ == "__main__":
    main()
