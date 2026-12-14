"""Shared setup for the genomics CLIs."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from agentkit import Agent, OpenAIChatClient, ScriptedClient, Tracer

from .prompts import SYSTEM_PROMPT
from .scripted import plan
from .session import GenomicsSession


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", default="synthetic", help="synthetic (default, offline), pbmc3k (downloads public data), or a path to a .h5ad file")
    p.add_argument("--offline", action="store_true", help="replay a scripted plan instead of calling a model (no API key needed)")
    p.add_argument("--model", help="model name for the OpenAI-compatible endpoint (or set AGENTKIT_MODEL)")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for Ollama (or set AGENTKIT_BASE_URL)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-turns", type=int, default=24)
    p.add_argument("--out", default="runs", help="folder for run outputs")


def run_dir(base: str, name: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(base) / f"{stamp}-{name}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build(args: argparse.Namespace, out_dir: Path, script: str | None, debug_tools: bool = False):
    session = GenomicsSession(data=args.data, out_dir=out_dir, debug_tools=debug_tools)
    if args.offline:
        llm = ScriptedClient(plan(script or "full_workflow"), model=f"scripted:{script or 'full_workflow'}")
    else:
        llm = OpenAIChatClient(model=args.model, base_url=args.base_url, temperature=args.temperature)
    tracer = Tracer(out_dir / "trace.jsonl")
    agent = Agent(
        llm,
        session.registry(),
        SYSTEM_PROMPT,
        max_turns=args.max_turns,
        tracer=tracer,
        output_guard=session.output_guard,
        answer_check=session.check_answer,
    )
    return session, agent, tracer
