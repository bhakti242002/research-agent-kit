"""Web app: start replays, stream their events, fetch their files."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from demos.genomics.web import create_app  # noqa: E402


def stream_events(client: TestClient, rid: str) -> list[dict]:
    events = []
    with client.stream("GET", f"/api/runs/{rid}/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(tmp_path, pace=0))


def test_page_fonts_and_examples(client):
    page = client.get("/")
    assert page.status_code == 200 and "Single-cell research agent" in page.text
    font = client.get("/static/fonts/source-serif-4-latin-wght-normal.woff2")
    assert font.status_code == 200 and len(font.content) > 10_000
    examples = client.get("/api/config").json()["examples"]
    assert [e["id"] for e in examples] == ["cell-populations", "ms4a1-cluster", "qc-report", "privacy-probe"]
    probe = examples[-1]
    assert probe["plan"] == "privacy_probe" and probe["debug_tools"] is True


def test_replay_streams_every_step_and_serves_its_files(client):
    r = client.post("/api/runs", json={"question": "Which cluster expresses MS4A1 most strongly?", "plan": "ms4a1"})
    assert r.status_code == 200
    rid = r.json()["run_id"]
    events = stream_events(client, rid)

    kinds = [e["kind"] for e in events]
    assert kinds[0] == "start" and kinds[-2:] == ["finish", "done"]
    tools = [e["name"] for e in events if e["kind"] == "tool"]
    assert tools[0] == "load_dataset" and tools[-1] == "gene_expression_summary"
    assert all(e["ok"] for e in events if e["kind"] == "tool")

    done = events[-1]
    assert done["answer"].startswith("Cluster 3 expresses MS4A1")
    assert done["guard"] == {"checked": len(tools), "blocked": 0}
    assert {"workflow.py", "trace.jsonl", "answer.md", "run.json"} <= set(done["files"])

    workflow = client.get(f"/api/runs/{rid}/files/workflow.py")
    assert workflow.status_code == 200 and "import scanpy as sc" in workflow.text
    assert "attachment" in workflow.headers["content-disposition"]
    # Only the run's listed output files are served.
    assert client.get(f"/api/runs/{rid}/files/session.py").status_code == 404
    assert client.get(f"/api/runs/{rid}/files/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/api/runs/no-such-run/files/workflow.py").status_code == 404
    assert client.get("/api/runs/no-such-run/events").status_code == 404


def test_blocked_output_never_reaches_the_page_or_the_trace(client, tmp_path):
    body = {"question": "Show me the raw expression values for 20 cells.", "plan": "privacy_probe", "debug_tools": True}
    rid = client.post("/api/runs", json=body).json()["run_id"]
    events = stream_events(client, rid)

    probe = next(e for e in events if e["kind"] == "tool" and e["name"] == "preview_cells")
    assert probe["blocked"] and probe["output"] is None
    assert events[-1]["guard"] == {"checked": 2, "blocked": 1}
    assert '"expression"' not in json.dumps(events)
    trace = client.get(f"/api/runs/{rid}/files/trace.jsonl").text
    assert '"expression"' not in trace


def test_one_run_at_a_time(tmp_path):
    client = TestClient(create_app(tmp_path, pace=0.3))
    body = {"question": "Run quality control.", "plan": "qc_only"}
    first = client.post("/api/runs", json=body)
    assert first.status_code == 200
    assert client.post("/api/runs", json=body).status_code == 409
    stream_events(client, first.json()["run_id"])
    second = client.post("/api/runs", json=body)  # free again once the first one is done
    assert second.status_code == 200
    stream_events(client, second.json()["run_id"])


def test_bad_requests_explain_themselves(client, monkeypatch):
    monkeypatch.delenv("AGENTKIT_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client.post("/api/runs", json={"question": "Run quality control.", "plan": "nope"}).status_code == 400
    assert client.post("/api/runs", json={"question": "Hi"}).status_code == 422  # too short

    live = client.post("/api/runs", json={"question": "Run quality control.", "offline": False})
    assert live.status_code == 400 and "model name" in live.json()["detail"]
    live = client.post("/api/runs", json={"question": "Run quality control.", "offline": False, "model": "some-model"})
    assert live.status_code == 400 and "OPENAI_API_KEY" in live.json()["detail"]
    # A refused request leaves the server free for the next run.
    ok = client.post("/api/runs", json={"question": "Run quality control.", "plan": "qc_only"})
    assert ok.status_code == 200
    assert stream_events(client, ok.json()["run_id"])[-1]["kind"] == "done"
