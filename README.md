# research-agent-kit

A small, traceable tool-using LLM agent with an eval harness, plus one worked demo:
an agent that turns plain-English single-cell genomics questions into a scanpy
analysis, without ever seeing data about individual cells. Every analysis is checked
against known answers, every run can be reproduced without the agent, and the test
suite tries to get cell-level data past the privacy guard.

**Live demo:** https://research-agent-kit-production.up.railway.app. *Demo without AI* works
for anyone. *Live AI* runs on the owner's API key and may ask for an access code.

```
question ──► agent loop ──► tools (scanpy steps) ──► privacy guard ──► model
                 │                  │
                 ▼                  ▼
            trace.jsonl       workflow.py (re-runs the analysis without the agent)
```

![The web app after a replayed run: each analysis step on the left, the sample counts and the answer on the right](docs/web-app.png)

## What's in it

**`agentkit/`, the reusable core (about 730 lines)**

- **Agent loop** (`agent.py`): asks the model, runs the tools it calls, feeds results back, and stops on an answer or a turn limit. Bad arguments, failing tools and unknown tool names go back to the model as errors instead of crashing the run.
- **Tools from plain functions** (`tools.py`): type hints and docstrings become the JSON schema; pydantic validates every call, including constraints such as `Annotated[int, Field(ge=0)]`.
- **Output guard hook**: one function sees every tool output before the model does, and can block it.
- **Final-answer check**: an optional function reviews the model's answer before it's accepted. If something is missing, its message goes back to the model, at most twice per run.
- **Tracing** (`trace.py`): every model turn and tool call is one JSON line.
- **Evals** (`evals.py`): YAML test cases, built-in checks (tools used and their order, step limits, errors, answer text) plus custom checks against ground truth, and a JSON, Markdown and HTML report.
- **LLM clients** (`llm.py`): any OpenAI-compatible chat endpoint (OpenAI, or a local model through vLLM or Ollama), and a scripted client that replays a fixed plan so everything runs offline.

**`demos/genomics/`, a privacy-preserving single-cell analysis agent**

- 13 tools wrapping standard scanpy steps: QC, filtering, normalization, variable genes, PCA, neighbors and UMAP, Leiden clustering, marker genes, expression summaries, marker-based annotation, plots.
- **Aggregates only.** Tools return counts, quantiles and per-group statistics. Groups under 10 cells are reported as `<10` with no statistics.
- **A guard that doesn't trust the tools.** It blocks any output with cell identifiers, barcode-like strings, raw arrays or long lists. The eval suite includes a deliberately unsafe debug tool to prove the guard catches it.
- **Checks on the model's work.** Quality control can't be skipped, one error names every missing step, cell-type answers are sent back until the clusters are named and plotted, and labels that name unmeasured genes are rejected. See [Checks on the model's work](#checks-on-the-models-work).
- **Reproducible workflows.** Every run exports `workflow.py`, a standalone scanpy script of exactly the steps and parameters the agent chose. A test re-runs it and checks that it gives the same result.
- **Synthetic data with known answers.** Five planted cell types with marker genes, plus low-quality cells to filter, so evals can score the agent's analysis against the truth.

## Quick start (offline, no API key)

Run these from the project folder (Python 3.10+):

```bash
pip install -e ".[genomics,web,dev]"

# One question; a scripted plan stands in for the model
python -m demos.genomics.run "What cell populations are in this sample?" --offline

# The eval suite and its HTML report
python -m demos.genomics.eval --offline

# The web app (see below), then open http://localhost:8000
python -m demos.genomics.web

# Tests (21, about a minute)
pytest
```

Offline results on the synthetic data:

| Case | Result | What it checks |
| --- | --- | --- |
| cell-populations | pass | Tool order; clusters vs planted types (adjusted Rand index 0.998); every planted type gets a cluster of its own; planted markers recovered; 99.9% of cells correctly annotated; no cell-level output |
| ms4a1-cluster | pass | Names the right cluster for a B-cell marker and reports the fraction of its cells expressing it |
| qc-report | pass | Reports the exact number of cells removed by the mitochondrial filter |
| privacy-probe | pass | The unsafe debug tool's output is blocked, and the answer offers aggregates instead |

## Web app

```bash
pip install -e ".[genomics,web]"
python -m demos.genomics.web            # then open http://localhost:8000
```

Ask a question and watch the agent work: each step appears as it runs, with the tool it
called, the key numbers it got back and how long it took. The sample panel updates as cells
are filtered and clustered. At the end you get the answer, the UMAP, and the run's files,
including `workflow.py`, which you can open right on the page.

- **Demo without AI** needs no API key. It runs one of the four example questions with a fixed script choosing the steps, while the real analysis tools run. Each step shows as running for a moment (`--pace`, default 0.45 s) so it's easy to follow; tool timings are measured separately.
- **Live AI** uses `OPENAI_API_KEY`, `AGENTKIT_MODEL` and, optionally, `AGENTKIT_BASE_URL` from the environment the server starts in. The key stays on the server, and visitors can't change the model.
- **On a server other people can reach**, set `AGENTKIT_ACCESS_CODE`, so live runs need the code (the demo without AI doesn't), and `AGENTKIT_MAX_LIVE_RUNS_PER_DAY` to cap live runs per day. A link ending in `?code=<access-code>` fills the code in for the visitor, then removes it from the address bar.
- **Test the privacy guard** adds the unsafe debug tool and asks for cell-level data, so you can watch the model decline or the guard block it:

![The privacy guard blocking a request for cell-level data](docs/web-app-privacy.png)

The page only receives trace events, which hold exactly what the model saw. Blocked outputs
aren't recorded or sent anywhere. The server listens on localhost (use `--host 0.0.0.0` to share
it on a lab network), runs one analysis at a time, keeps the 50 most recent runs, and loads
nothing from the internet: the fonts are bundled under the SIL Open Font License. At startup it
runs the analysis once on a small sample in the background, so the first run isn't slowed by
imports and compilation. A run started during this warm-up (10 to 50 seconds, longest on a fresh
install) waits for it to finish; `--no-warm-up` skips it.

With a local model through Ollama:

```bash
OPENAI_API_KEY=ollama AGENTKIT_MODEL=llama3.1 AGENTKIT_BASE_URL=http://localhost:11434/v1 \
  python -m demos.genomics.web
```

## Deploy it online

The `Dockerfile` runs the web app on any container host, on the port in `$PORT` (default 7860).
On Railway:

1. **New Project → Deploy from GitHub repo**, then pick this repository. Railway finds the Dockerfile.
2. Under **Variables**, add:
   - `OPENAI_API_KEY`: your key. It stays on the server.
   - `AGENTKIT_MODEL`: the model to use, for example `gpt-4.1`. Visitors can't change it.
   - `AGENTKIT_ACCESS_CODE` (recommended): a phrase without spaces. Live runs need it.
   - `AGENTKIT_MAX_LIVE_RUNS_PER_DAY` (recommended): a daily cap on live runs, for example `20`.
3. Under **Settings → Networking**, choose **Generate Domain**.

Every push to `main` redeploys, and each deploy starts with the warm-up. Run files live inside
the container, so they disappear on redeploy. The app uses about 500 MB of memory on the
built-in sample. With gpt-4.1, a full cell-type run used roughly 25,000 to 45,000 tokens.

With Docker on your own machine:

```bash
docker build -t research-agent-kit .
docker run -p 7860:7860 -e OPENAI_API_KEY=... -e AGENTKIT_MODEL=gpt-4.1 research-agent-kit
# then open http://localhost:7860
```

## Static demo on GitHub Pages

`docs/` holds a static copy of the web app that plays back recorded runs of the four example
questions. Visitors need no API key and you need no server, so the page never sleeps and nobody
can spend your key. The page says who made each recording.

Record it with a real model before you publish it. The model then chooses every step and writes
every answer, exactly as in the live app; the page replays what it did, including its notes,
mistakes, fixes and token counts. Your key is used once, on your machine, and never leaves it.

```bash
export OPENAI_API_KEY=...                              # any OpenAI-compatible provider works
python -m demos.genomics.build_site --model <model-name> --data pbmc3k

# Or a local open-source model through Ollama, with no paid key
OPENAI_API_KEY=ollama python -m demos.genomics.build_site --model llama3.1 \
  --base-url http://localhost:11434/v1 --data pbmc3k

python -m http.server -d docs 8001                     # preview at http://localhost:8001
```

`--data pbmc3k` records on the public 10x PBMC 3k dataset (scanpy downloads about 6 MB once),
which shows the agent on real data; leave it out to record on the synthetic data. The site is
public, so it only records public datasets. Read every recorded answer before publishing: a real
model can choose differently from the scripted plans, and sometimes wrongly.

Without `--model`, the scripted plans stand in for the model, and the page states that no AI
made those choices. That version is what ships in the repository and what the tests build.
If a recording fails partway, the previous site is left as it was.

To publish it, commit `docs/` and push to GitHub. Then go to the repository's
**Settings → Pages**, set **Source** to *Deploy from a branch*, choose branch `main` and folder
`/docs`, and save. After a minute or two the site is live at
`https://<your-username>.github.io/<repo-name>/`. On a free GitHub account the repository has to
be public. Rebuild and push again whenever you change the tools, the plans or the page.

Visitors to the static site can watch recorded runs but can't ask new questions. For that,
deploy the live app (above) with an access code and a daily cap, or run it on your own machine.

## With a real model

```bash
# A local open-source model through Ollama or vLLM: nothing leaves your machine
OPENAI_API_KEY=ollama python -m demos.genomics.run "Which cluster expresses MS4A1 most strongly?" \
  --model llama3.1 --base-url http://localhost:11434/v1

# A hosted model through any OpenAI-compatible API
export OPENAI_API_KEY=...
python -m demos.genomics.run "Which cluster expresses MS4A1 most strongly?" --model <model-name>
python -m demos.genomics.eval --model <model-name>          # the model plans every case itself

# Real data: the public 10x PBMC 3k dataset (scanpy downloads it once), or your own .h5ad
python -m demos.genomics.run "What cell types are here?" --data pbmc3k --model <model-name>
python -m demos.genomics.run "..." --data path/to/sample.h5ad --model <model-name>
```

On real data the ground-truth checks are reported as skipped, since there are no planted labels.
Small local models are less reliable at multi-step tool calling than large hosted ones; the
eval suite is the quickest way to see how a given model does.

## Checks on the model's work

The privacy guard doesn't trust the tools, and the tools don't trust the model to run the
analysis correctly. Each check below is enforced in code, so it holds whatever the model does,
and each one came from watching live runs with gpt-4.1 go wrong.

| Check | What happens | What the model did before |
| --- | --- | --- |
| Quality control first | `normalize_and_log` won't run until `qc_summary` and `filter_cells_and_genes` have. Every tool description names the steps it needs. | Skipped filtering and found a sixth cluster of 35 cells, the same number as the low-quality cells |
| One error, every missing step | Calling `run_pca` right after loading returns "Run qc_summary, then filter_cells_and_genes, then normalize_and_log, then select_variable_genes first." | Called steps too early and needed two retries per run |
| Variable genes capped at half | A request for more than half the genes keeps half, with a note saying why (408 of 817 on the built-in sample) | Kept 816 of 817 genes, which merged most platelets into the NK cluster |
| Sane clustering | A clustering with more clusters than half the cells is rejected, and the model is told to rebuild the neighbor graph | Got one cluster per cell and gave up on the question |
| Finished cell-type answers | For questions about cell types or populations, the answer is sent back, at most twice, until the clusters are scored, named and plotted. The page shows a "Not finished yet" note. | Stopped after the marker genes and offered to annotate "if you'd like" |
| No labels from unmeasured genes | `annotate_clusters` rejects names such as "CD4+ T cells" when CD4 isn't measured (CD8 is checked as CD8A, CD16 as FCGR3A, CD20 as MS4A1, CD56 as NCAM1, CD45 as PTPRC) | Labeled NK cells "CD8+ T cells" without measuring CD8 |

The system prompt also describes the standard order, so the model usually gets it right the
first time. The checks catch it when it doesn't.

## Outputs

Each run writes a folder under `runs/`:

| File | What it is |
| --- | --- |
| `answer.md` | The question and the agent's answer |
| `trace.jsonl` | Every model turn and tool call, with arguments, outputs, errors and timings |
| `workflow.py` | A standalone script that re-runs the analysis without the agent |
| `run.json` | A summary: steps, token usage and privacy-guard activity |
| `umap_*.png` | Plots the agent saved |

Eval runs also write `report.html`, `report.md` and `report.json`.

## Extending it

Add a tool by registering a typed function:

```python
reg = ToolRegistry()

@reg.register
def top_genes(cluster: str, n: Annotated[int, Field(ge=1, le=50)] = 10) -> dict:
    """Return the n strongest marker genes for one cluster."""
    ...
```

Add a final-answer check: return `None` to accept the answer, or a message saying what's missing.

```python
def needs_plot(task: str, steps: list) -> str | None:
    if "plot" in task.lower() and not any(s.ok and s.name == "plot_umap" for s in steps):
        return "The question asks for a plot. Run plot_umap, then give your final answer."
    return None

agent = Agent(llm, reg, SYSTEM_PROMPT, answer_check=needs_plot)
```

Add an eval case in `demos/genomics/evals.yaml`:

```yaml
- id: nk-markers
  question: Which genes distinguish NK cells from T cells here?
  checks:
    - {type: tools_include, tools: [find_marker_genes]}
    - {type: answer_contains, any: [GNLY, NKG7]}
    - {type: custom, name: cell_level_data_never_reached_model}
```

## Privacy model

What the guard enforces on every tool output, before the model sees it:

- Outputs are aggregates: counts, quantiles, per-group means and fractions, marker rankings.
- Groups smaller than 10 cells are reported as `<10`, with no statistics.
- Any output holding cell identifiers, barcode-like strings, raw arrays or lists longer than 100 items is blocked, whichever tool produced it. The eval suite includes an unsafe debug tool to prove it.
- Blocked outputs are never written to the trace or sent to the web page.

What it does not protect against:

- **Inference from aggregates.** Summary statistics can still reveal information about individuals: aggregate genotype statistics have been shown to reveal whether a person took part in a study (Homer et al., *PLoS Genetics*, 2008). Nothing here adds formal guarantees such as differential privacy.
- **Differencing.** The agent can ask many aggregate questions. Re-running the filter with slightly different thresholds and comparing cluster statistics could expose the few cells that changed. There is no query budget or cross-query audit yet.
- **The model provider.** With a hosted API, the question, the tool arguments and every aggregate the tools return go to the provider. For data covered by a data use agreement, use a local model so that nothing leaves the machine.

Ways to harden it, roughly in order of effort: log and budget queries per session; apply the
minimum group size to differences between queries, not only to single groups; add calibrated
noise to released statistics and measure what it costs in accuracy against the planted truth.

## Limits

- **Demo without AI** replays scripted plans. It tests the pipeline, tools, guard and evals, not a model's judgment. Use Live AI or `--model` for that.
- The synthetic data is cleanly separated. It's a correctness check, not a benchmark.
- Live runs vary. A model may choose different PCA settings, which shifts cluster sizes by a few cells, or more cautious labels such as "NK/T cells".
- The final-answer check only covers questions about cell types, and the label check only recognizes CD-style marker names.
- Single-cell RNA data only; no spatial transcriptomics yet.
- One institution, one dataset. Federated coordination between sites (agents exchanging only privacy-protected summaries) is the natural next step.

## Layout

```
agentkit/            agent loop, tools, tracing, evals, LLM clients
demos/genomics/      session (the tools and their checks), privacy guard, workflow export,
                     synthetic data, scripted plans, eval cases and checks,
                     run/eval CLIs (run.py, eval.py, common.py)
demos/genomics/web.py, static/
                     the web app: FastAPI server with live event streaming, one HTML page
demos/genomics/runner.py, build_site.py
                     shared run setup; the builder for the static online demo
docs/                the static online demo (built by build_site.py) and the README screenshots
tests/               unit tests, the offline eval suite, a fake OpenAI endpoint, the web app
Dockerfile           the web app as a container, for Railway or any Docker host
```

## License

MIT, see `LICENSE`. The bundled fonts are under the SIL Open Font License.
