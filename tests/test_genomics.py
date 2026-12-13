import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from demos.genomics.privacy import PrivacyGuard, PrivacyViolation
from demos.genomics.session import AnalysisError, GenomicsSession

ROOT = Path(__file__).resolve().parents[1]


def test_guard_allows_aggregates_and_blocks_cell_level_data():
    g = PrivacyGuard(min_group_size=10)
    assert g.check("t", {"n_cells": 1107, "cells": 5, "clusters": {"0": {"size": 131}}})
    for bad in (
        {"cell_ids": ["cell00001", "cell00002"]},
        {"x": "AAACATACAACCAC-1"},
        {"values": list(range(500))},
        {"matrix": np.zeros((3, 3))},
    ):
        with pytest.raises(PrivacyViolation):
            g.check("t", bad)
    assert len(g.violations) == 4
    assert g.suppress(9) == "<10" and g.suppress(10) == 10


def run_pipeline(tmp_path):
    s = GenomicsSession(data="synthetic", out_dir=tmp_path)
    s.load_dataset()
    s.qc_summary()
    s.filter_cells_and_genes()
    s.normalize_and_log()
    s.select_variable_genes(n_top_genes=500)
    s.run_pca(n_comps=30)
    s.build_neighbors_and_umap(n_neighbors=15, n_pcs=20)
    return s


def test_steps_out_of_order_explain_what_comes_first(tmp_path):
    s = GenomicsSession(data="synthetic", out_dir=tmp_path)
    with pytest.raises(AnalysisError, match="load_dataset"):
        s.qc_summary()
    s.load_dataset()
    with pytest.raises(AnalysisError, match="qc_summary"):
        s.filter_cells_and_genes()
    with pytest.raises(AnalysisError, match="normalize_and_log"):
        s.select_variable_genes()


def test_pipeline_recovers_planted_cell_types(tmp_path):
    from sklearn.metrics import adjusted_rand_score

    s = run_pipeline(tmp_path)
    clusters = s.cluster_cells(resolution=0.5)
    assert clusters["n_clusters"] == 5
    truth = s.truth["labels"].reindex(s.adata.obs_names)
    assert adjusted_rand_score(truth, s.adata.obs["leiden"]) > 0.9
    markers = s.find_marker_genes(n_genes=5)
    tops = {g for info in markers["clusters"].values() for g in (m["gene"] for m in info["markers"])}
    assert {"MS4A1", "CD14", "GNLY"} & tops
    every_output = [clusters, markers, s.gene_expression_summary(["MS4A1", "NOTAGENE"])]
    assert all(not s.guard.problems(o) for o in every_output)


def test_exported_workflow_reproduces_the_run(tmp_path):
    s = run_pipeline(tmp_path)
    s.cluster_cells(resolution=0.5)
    run_dir = ROOT / "runs" / "_test_export"
    run_dir.mkdir(parents=True, exist_ok=True)
    script = s.recorder.export(run_dir / "workflow.py", "test question", "test-model")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, cwd=run_dir)
    assert out.returncode == 0, out.stderr
    assert f"cells: {s.adata.n_obs}" in out.stdout
    assert "clusters: 5" in out.stdout
