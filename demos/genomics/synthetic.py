"""Synthetic PBMC-like single-cell data with known answers.

Five cell types are planted, each with its own marker genes, plus two kinds of
low-quality cells (very few genes detected, or many mitochondrial reads). Because
the truth is known, evals can check whether the agent's workflow recovered it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

PLANTED_MARKERS: dict[str, list[str]] = {
    "T cells": ["CD3E", "CD3D", "IL7R"],
    "B cells": ["MS4A1", "CD79A", "CD79B"],
    "NK cells": ["GNLY", "NKG7", "GZMB"],
    "Monocytes": ["CD14", "LYZ", "S100A8"],
    "Platelets": ["PPBP", "PF4"],
}
TYPE_WEIGHTS = [0.45, 0.15, 0.12, 0.22, 0.06]
MITO_GENES = ["MT-CO1", "MT-CO2", "MT-ND1", "MT-ND4", "MT-ATP6"]


def make_synthetic_pbmc(n_cells: int = 1200, n_background_genes: int = 800, seed: int = 0):
    """Return ``(adata, truth)``.

    ``truth`` holds the planted label of every cell (indexed by cell name), the
    planted markers, and masks for the low-quality cells. The agent never sees it.
    """
    import anndata as ad

    rng = np.random.default_rng(seed)
    types = list(PLANTED_MARKERS)
    labels = rng.choice(types, size=n_cells, p=TYPE_WEIGHTS)
    markers = [g for t in types for g in PLANTED_MARKERS[t]]
    background = [f"GENE{i:04d}" for i in range(n_background_genes)]
    genes = markers + MITO_GENES + background

    base = np.concatenate(
        [
            np.full(len(markers), 0.05),  # markers are near-silent outside their cell type
            np.full(len(MITO_GENES), 3.0),
            rng.gamma(1.0, 1.0, len(background)),
        ]
    )
    library = rng.lognormal(0.0, 0.25, n_cells)
    low_quality = rng.random(n_cells) < 0.03
    library[low_quality] *= 0.12
    dying = (rng.random(n_cells) < 0.05) & ~low_quality

    means = np.outer(library, base)
    for cell_type, gene_list in PLANTED_MARKERS.items():
        in_type = labels == cell_type
        for g in gene_list:
            means[in_type, genes.index(g)] = library[in_type] * rng.uniform(4, 8)
    mito_idx = [genes.index(g) for g in MITO_GENES]
    means[np.ix_(dying, mito_idx)] *= 15

    counts = rng.poisson(means).astype(np.float32)
    names = [f"cell{i:05d}" for i in range(n_cells)]
    adata = ad.AnnData(X=sp.csr_matrix(counts), obs=pd.DataFrame(index=names), var=pd.DataFrame(index=genes))
    truth = {
        "labels": pd.Series(labels, index=names, name="planted_type"),
        "planted_markers": PLANTED_MARKERS,
        "low_quality": pd.Series(low_quality, index=names),
        "dying": pd.Series(dying, index=names),
    }
    return adata, truth
