"""Web app for the genomics agent: ask a question and watch each step as it happens.

    python -m demos.genomics.web                 # then open http://127.0.0.1:8000
    python -m demos.genomics.web --port 8080 --pace 0.6

Live runs read OPENAI_API_KEY, AGENTKIT_MODEL and AGENTKIT_BASE_URL from the server's
environment, so the API key never reaches the browser. Replays need no key: they play
back the scripted plan for one of the eval questions while the real analysis tools run.
--pace adds a short pause before each replayed step so the timeline is easy to follow.

The page only ever receives trace events, which hold exactly what the model saw: tool
outputs after the privacy guard. Blocked outputs are not recorded anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentkit import Tracer

from .common import run_dir
from .runner import HERE, SERVABLE, examples, make_agent, save_outputs, warm_up
from .scripted import PLANS

STATIC = HERE / "static"
KEEP_RUNS = 50


@dataclass
class Run:
    id: str
    dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)
    finished: bool = False

    def push(self, event: dict[str, Any]) -> None:
        with self.cond:
            self.events.append(event)
            if event["kind"] in ("done", "error"):
                self.finished = True
            self.cond.notify_all()


class StreamTracer(Tracer):
    """Writes the usual JSONL trace and also pushes each event to the run's live stream.

    With pace > 0 (replays only), it pauses after each model turn that calls tools, before
    the tools run, so every step is visibly "running" for a moment. Tool timings are
    measured separately and are not affected."""

    def __init__(self, path: Path, run: Run, pace: float = 0.0) -> None:
        super().__init__(path)
        self.run = run
        self.pace = pace

    def log(self, kind: str, **data: Any) -> dict[str, Any]:
        event = super().log(kind, **data)
        self.run.push(event)
        if self.pace and kind == "model" and data.get("tool_calls"):
            time.sleep(self.pace)
        return event


class RunRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    data: Literal["synthetic", "pbmc3k"] = "synthetic"
    offline: bool = True
    plan: str = "full_workflow"
    model: str | None = Field(default=None, max_length=200)
    debug_tools: bool = False


def create_app(out_base: str | Path = "runs", pace: float = 0.45) -> FastAPI:
    app = FastAPI(title="Single-cell research agent")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    runs: dict[str, Run] = {}
    busy = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "model": os.environ.get("AGENTKIT_MODEL"),
            "has_api_key": bool(os.environ.get("OPENAI_API_KEY")),
            "base_url": os.environ.get("AGENTKIT_BASE_URL"),
            "examples": examples(),
            "pace": pace,
        }

    @app.post("/api/runs")
    def start(req: RunRequest) -> dict[str, str]:
        if req.offline and req.plan not in PLANS:
            raise HTTPException(400, f"Unknown plan '{req.plan}'. Choose from: {', '.join(PLANS)}.")
        if not req.offline and not (req.model or os.environ.get("AGENTKIT_MODEL")):
            raise HTTPException(400, "Enter a model name, or start the server with AGENTKIT_MODEL set.")
        if not req.offline and not os.environ.get("OPENAI_API_KEY"):
            raise HTTPException(
                400, "Start the server with OPENAI_API_KEY set. For a local endpoint such as Ollama, any value works."
            )
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "A run is already in progress. Wait for it to finish, then try again.")
        try:
            rid = uuid.uuid4().hex[:10]
            out = run_dir(str(out_base), f"web-{rid}")
            run = Run(rid, out)
            tracer = StreamTracer(out / "trace.jsonl", run, pace if req.offline else 0.0)
            try:
                session, llm, agent = make_agent(
                    out, tracer, data=req.data, offline=req.offline, plan_name=req.plan, model=req.model, debug_tools=req.debug_tools
                )
            except Exception:
                tracer.close()
                raise
        except Exception as e:  # e.g. no model name or API key configured for a live run
            busy.release()
            raise HTTPException(400, str(e)) from e
        runs[rid] = run
        for old in list(runs)[:-KEEP_RUNS]:
            runs.pop(old, None)

        def work() -> None:
            try:
                result = agent.run(req.question)
                run.push(save_outputs(session, result, req.question, llm.model, req.data, out))
            except Exception as e:  # report it on the page instead of failing silently
                run.push({"kind": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                tracer.close()
                busy.release()

        threading.Thread(target=work, daemon=True).start()
        return {"run_id": rid}

    @app.get("/api/runs/{rid}/events")
    def events(rid: str) -> StreamingResponse:
        run = runs.get(rid)
        if run is None:
            raise HTTPException(404, "No such run.")

        def stream():
            sent = 0
            while True:
                with run.cond:
                    if sent >= len(run.events) and not run.finished:
                        run.cond.wait(timeout=15)
                    batch = run.events[sent:]
                    sent = len(run.events)
                    finished = run.finished
                if not batch and not finished:
                    yield ": keep-alive\n\n"
                for ev in batch:
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
                if finished and not batch:
                    break

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.get("/api/runs/{rid}/files/{name}")
    def files(rid: str, name: str) -> FileResponse:
        run = runs.get(rid)
        if run is None or name not in SERVABLE or not (run.dir / name).is_file():
            raise HTTPException(404, "No such file.")
        return FileResponse(run.dir / name, filename=None if name.endswith(".png") else name)

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to let other machines on your network connect")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--pace", type=float, default=0.45, help="seconds each replayed step shows as running (0 for none)")
    p.add_argument("--out", default="runs", help="folder for run outputs")
    p.add_argument("--no-warm-up", action="store_true", help="skip running the analysis once at startup")
    args = p.parse_args(argv)
    print(f"Single-cell research agent: open http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    if not args.no_warm_up:
        print("Warming up the analysis tools in the background...")
        threading.Thread(target=warm_up, daemon=True).start()
    uvicorn.run(create_app(args.out, args.pace), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
