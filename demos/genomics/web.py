"""Web app for the genomics agent: ask a question and watch each step as it happens.

    python -m demos.genomics.web                 # then open http://127.0.0.1:8000
    python -m demos.genomics.web --port 8080 --pace 0.6

Live runs read OPENAI_API_KEY, AGENTKIT_MODEL and AGENTKIT_BASE_URL from the server's
environment, so the API key never reaches the browser. Replays need no key: they play
back the scripted plan for one of the eval questions while the real analysis tools run.
--pace adds a short pause before each replayed step so the timeline is easy to follow.

The page only ever receives trace events, which hold exactly what the model saw: tool
outputs after the privacy guard. Blocked outputs are not recorded anywhere.

For a public server (see deploy/), set AGENTKIT_ACCESS_CODE: live runs then need that code,
the model is fixed to AGENTKIT_MODEL, and AGENTKIT_MAX_LIVE_RUNS_PER_DAY caps how many live
runs a day can spend on your key. Replays stay open to everyone, since they call no model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hmac
import json
import os
import shutil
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
WARM = threading.Event()  # set once the startup warm-up is done; runs wait for it
WARM.set()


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
    access_code: str | None = Field(default=None, max_length=200)


def _env_int(name: str) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value else None


def create_app(
    out_base: str | Path = "runs",
    pace: float = 0.45,
    access_code: str | None = None,
    daily_limit: int | None = None,
) -> FastAPI:
    app = FastAPI(title="Single-cell research agent")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    runs: dict[str, Run] = {}
    busy = threading.Lock()
    access_code = access_code or os.environ.get("AGENTKIT_ACCESS_CODE") or None
    daily_limit = daily_limit if daily_limit is not None else _env_int("AGENTKIT_MAX_LIVE_RUNS_PER_DAY")
    model_locked = access_code is not None  # on a public server, visitors can't pick another model
    live_runs: dict[str, int] = {}  # UTC date -> live runs started that day
    counter = threading.Lock()

    def live_runs_left() -> int | None:
        if daily_limit is None:
            return None
        return max(0, daily_limit - live_runs.get(dt.datetime.now(dt.timezone.utc).date().isoformat(), 0))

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
            "access_code_required": access_code is not None,
            "model_locked": model_locked,
            "live_runs_left": live_runs_left(),
        }

    @app.post("/api/runs")
    def start(req: RunRequest) -> dict[str, str]:
        if req.offline and req.plan not in PLANS:
            raise HTTPException(400, f"Unknown plan '{req.plan}'. Choose from: {', '.join(PLANS)}.")
        if not req.offline and access_code is not None:
            if not hmac.compare_digest((req.access_code or "").strip().encode(), access_code.encode()):
                raise HTTPException(
                    403,
                    "That access code isn't right. Check it with the person who shared "
                    "this page, or use Demo without AI, which needs no code."
                )
        if not req.offline and live_runs_left() == 0:
            raise HTTPException(
                429,
                "Today's live AI runs are used up. Try Demo without AI, or come back tomorrow."
            )
        # The server's model always wins, so a request can't switch to a pricier one. The page
        # counts on this when it disables the model box.
        model = os.environ.get("AGENTKIT_MODEL") or (None if model_locked else req.model)
        if not req.offline and not model:
            raise HTTPException(
                400,
                "The AI isn't set up on this server: no model name is set (AGENTKIT_MODEL). "
                "Demo without AI still works."
            )
        if not req.offline and not os.environ.get("OPENAI_API_KEY"):
            raise HTTPException(
                400, "The AI isn't set up on this server: OPENAI_API_KEY is missing. "
                "Demo without AI still works."
            )
        if not busy.acquire(blocking=False):
            raise HTTPException(
                409,
                "Another analysis is running right now. Wait for it to finish, usually "
                "under a minute, then press Run analysis again."
            )
        try:
            rid = uuid.uuid4().hex[:10]
            out = run_dir(str(out_base), f"web-{rid}")
            run = Run(rid, out)
            tracer = StreamTracer(out / "trace.jsonl", run, pace if req.offline else 0.0)
            try:
                session, llm, agent = make_agent(
                    out, tracer, data=req.data, offline=req.offline, plan_name=req.plan, model=model, debug_tools=req.debug_tools
                )
            except Exception:
                tracer.close()
                raise
        except Exception as e:  # e.g. no model name or API key configured for a live run
            busy.release()
            raise HTTPException(400, str(e)) from e
        if not req.offline:
            with counter:
                today = dt.datetime.now(dt.timezone.utc).date().isoformat()
                if today not in live_runs:
                    live_runs.clear()  # a new day: forget earlier counts
                live_runs[today] = live_runs.get(today, 0) + 1
        runs[rid] = run
        for old in list(runs)[:-KEEP_RUNS]:  # forget old runs and delete their files
            shutil.rmtree(runs.pop(old).dir, ignore_errors=True)

        def work() -> None:
            try:
                WARM.wait(timeout=300)  # never analyse alongside the warm-up: they share scanpy and numba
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
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")), help="default: $PORT or 8000")
    p.add_argument("--pace", type=float, default=0.45, help="seconds each replayed step shows as running (0 for none)")
    p.add_argument("--out", default="runs", help="folder for run outputs")
    p.add_argument("--no-warm-up", action="store_true", help="skip running the analysis once at startup")
    args = p.parse_args(argv)
    print(f"Single-cell research agent: open http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    if not args.no_warm_up:
        print("Warming up the analysis tools in the background...")
        WARM.clear()
        threading.Thread(target=lambda: (warm_up(), WARM.set()), daemon=True).start()
    uvicorn.run(create_app(args.out, args.pace), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
