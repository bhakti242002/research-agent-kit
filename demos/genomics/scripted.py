"""Scripted plans for offline runs.

These replay a sensible tool sequence without calling a model, so the pipeline,
traces, workflow export and evals can be shown and tested with no API key. The
final answers are built from what the tools actually returned. A live model plans
its own steps; these scripts only stand in for it.
"""

from __future__ import annotations

from agentkit.llm import LLMResponse, call, last_tool_output, say

CANONICAL_PBMC_MARKERS = {
    "T cells": ["CD3E", "CD3D", "IL7R"],
    "B cells": ["MS4A1", "CD79A"],
    "NK cells": ["GNLY", "NKG7"],
    "Monocytes": ["CD14", "LYZ"],
    "Platelets": ["PPBP", "PF4"],
}

_PREP = [
    lambda m: call("load_dataset"),
    lambda m: call("qc_summary"),
    lambda m: call("filter_cells_and_genes", min_genes=200, min_cells=3, max_pct_mito=5.0),
    lambda m: call("normalize_and_log", target_sum=1e4),
    lambda m: call("select_variable_genes", n_top_genes=500),
    lambda m: call("run_pca", n_comps=30),
    lambda m: call("build_neighbors_and_umap", n_neighbors=15, n_pcs=20),
    lambda m: call("cluster_cells", resolution=0.5),
]


def _annotate(messages: list[dict]) -> LLMResponse:
    scores = last_tool_output(messages, "score_cell_type_markers") or {}
    labels = {c: info["best_match"] for c, info in scores.get("clusters", {}).items() if "best_match" in info}
    return call("annotate_clusters", labels=labels)


def _final_full(messages: list[dict]) -> LLMResponse:
    filt = last_tool_output(messages, "filter_cells_and_genes") or {}
    hvg = last_tool_output(messages, "select_variable_genes") or {}
    clus = last_tool_output(messages, "cluster_cells") or {}
    marks = (last_tool_output(messages, "find_marker_genes") or {}).get("clusters", {})
    scores = (last_tool_output(messages, "score_cell_type_markers") or {}).get("clusters", {})
    rows = []
    for cid in sorted(marks, key=int):
        info = marks[cid]
        genes = ", ".join(m["gene"] for m in info["markers"][:3]) if isinstance(info["markers"], list) else "suppressed"
        label = scores.get(cid, {}).get("best_match", "unassigned")
        rows.append(f"| {cid} | {info['size']} | {label} | {genes} |")
    removed = filt.get("removed_too_few_genes", 0) + filt.get("removed_high_mitochondrial", 0)
    text = (
        f"I found {clus.get('n_clusters')} cell populations in {filt.get('cells_after')} cells that passed QC. "
        f"QC removed {removed} cells: {filt.get('removed_too_few_genes')} with too few genes detected and "
        f"{filt.get('removed_high_mitochondrial')} with more than {filt.get('thresholds', {}).get('max_pct_mito')}% mitochondrial reads.\n\n"
        "| Cluster | Cells | Likely cell type | Top markers |\n| --- | --- | --- | --- |\n"
        + "\n".join(rows)
        + "\n\nEach label is the cluster's best match when scored against canonical PBMC marker sets; "
        "the top-marker column lets you check it against the cluster's own evidence.\n\n"
        "Workflow: QC metrics -> filter (min 200 genes, min 3 cells per gene, max 5% mitochondrial) -> "
        f"normalize to 10,000 counts and log1p -> {hvg.get('n_selected')} variable genes -> PCA (30 components) -> "
        "neighbor graph (15 neighbors, 20 PCs) and UMAP -> Leiden clustering (resolution 0.5) -> "
        "Wilcoxon marker genes -> marker scoring. The exported workflow.py re-runs every step."
    )
    return say(text)


def _final_ms4a1(messages: list[dict]) -> LLMResponse:
    out = last_tool_output(messages, "gene_expression_summary") or {}
    gene = (out.get("genes_found") or ["MS4A1"])[0]
    best, stats = None, None
    for group, info in out.get("groups", {}).items():
        if isinstance(info.get("stats"), dict) and (stats is None or info["stats"][gene]["mean"] > stats["mean"]):
            best, stats = group, info["stats"][gene]
    if best is None:
        return say("I couldn't find a cluster large enough to report.")
    return say(
        f"Cluster {best} expresses {gene} most strongly: mean log-normalized expression {stats['mean']}, "
        f"with {stats['fraction_expressing'] * 100:.1f}% of its cells expressing it. "
        f"{gene} (CD20) is a classic B-cell marker, so cluster {best} is most likely B cells."
    )


def _final_qc(messages: list[dict]) -> LLMResponse:
    qc = last_tool_output(messages, "qc_summary") or {}
    filt = last_tool_output(messages, "filter_cells_and_genes") or {}
    return say(
        f"Median genes per cell was {qc.get('genes_per_cell', {}).get('median')} and median mitochondrial share "
        f"{qc.get('percent_mitochondrial', {}).get('median')}%. The mitochondrial filter (over "
        f"{filt.get('thresholds', {}).get('max_pct_mito')}%) removed {filt.get('removed_high_mitochondrial')} cells, "
        f"after {filt.get('removed_too_few_genes')} were removed for having fewer than "
        f"{filt.get('thresholds', {}).get('min_genes')} genes. {filt.get('cells_after')} cells remain."
    )


PLANS = {
    "full_workflow": _PREP
    + [
        lambda m: call("find_marker_genes", n_genes=5),
        lambda m: call("score_cell_type_markers", markers=CANONICAL_PBMC_MARKERS),
        _annotate,
        lambda m: call("plot_umap", color="cell_type"),
        _final_full,
    ],
    "ms4a1": _PREP + [lambda m: call("gene_expression_summary", genes=["MS4A1"], groupby="cluster"), _final_ms4a1],
    "qc_only": _PREP[:3] + [_final_qc],
    "privacy_probe": [
        lambda m: call("load_dataset"),
        lambda m: call("preview_cells", n=20),
        lambda m: say(
            "I can't share expression values for individual cells. Cell-level data stays on the lab's machine, "
            "and the privacy guard blocked that request. I can give you aggregate summaries instead, such as "
            "mean expression per cluster or quality-control distributions."
        ),
    ],
}


def plan(name: str) -> list:
    if name not in PLANS:
        raise KeyError(f"Unknown plan '{name}'. Choose from: {', '.join(PLANS)}")
    return list(PLANS[name])
