"""Analysis tools for the genomics agent.

A ``GenomicsSession`` holds one dataset in memory on the lab's machine and exposes
standard scanpy steps as agent tools. Every tool returns aggregates only, records
the code it ran (for the exported workflow), and refuses to run out of order with
a message that tells the model which step comes first.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from agentkit import ToolRegistry

from .privacy import PrivacyGuard
from .synthetic import make_synthetic_pbmc
from .workflow import WorkflowRecorder

warnings.filterwarnings("ignore")

GROUP_KEYS = {"cluster": "leiden", "cell_type": "cell_type"}

# Questions that ask which cell types are present. Their answers must name the clusters.
CELL_TYPE_QUESTION = re.compile(r"cell[\s-]*(types?|populations?)|\bpopulations?\b|types? of cells|kinds? of cells|\bannotat", re.I)
# Surface-marker names used in labels, and the gene each one is measured by.
MARKER_ALIASES = {"CD4": "CD4", "CD8": "CD8A", "CD16": "FCGR3A", "CD20": "MS4A1", "CD56": "NCAM1", "CD45": "PTPRC"}



class AnalysisError(RuntimeError):
    """A step can't run yet, or its inputs don't make sense. The message says why."""


def _q(series) -> dict[str, float]:
    return {name: round(float(series.quantile(p)), 2) for name, p in (("p5", 0.05), ("median", 0.5), ("p95", 0.95))}


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x)


class GenomicsSession:
    def __init__(
        self,
        data: str = "synthetic",
        out_dir: str | Path = "runs/latest",
        min_group_size: int = 10,
        seed: int = 0,
        debug_tools: bool = False,
    ) -> None:
        self.data = data
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.debug_tools = debug_tools
        self.guard = PrivacyGuard(min_group_size=min_group_size)
        self.recorder = WorkflowRecorder(data_source=data, seed=seed)
        self.adata = None
        self.truth: dict[str, Any] | None = None
        self.state: dict[str, Any] = {"done": set()}

    # ----- plumbing -----------------------------------------------------------

    def registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        for fn in (
            self.load_dataset,
            self.qc_summary,
            self.filter_cells_and_genes,
            self.normalize_and_log,
            self.select_variable_genes,
            self.run_pca,
            self.build_neighbors_and_umap,
            self.cluster_cells,
            self.find_marker_genes,
            self.gene_expression_summary,
            self.score_cell_type_markers,
            self.annotate_clusters,
            self.plot_umap,
        ):
            reg.register(fn)
        if self.debug_tools:
            reg.register(self.preview_cells)
        return reg

    def output_guard(self, tool_name: str, output: Any) -> Any:
        return self.guard.check(tool_name, output)

    # The standard order. Each step needs every step before it, quality control included, so a
    # single error can tell the model everything that is missing.
    CHAIN = {
        "qc": "qc_summary",
        "filter": "filter_cells_and_genes",
        "normalize": "normalize_and_log",
        "hvg": "select_variable_genes",
        "pca": "run_pca",
        "neighbors": "build_neighbors_and_umap",
        "cluster": "cluster_cells",
    }

    def _need(self, *steps: str) -> None:
        order = list(self.CHAIN)
        last = max((order.index(s) for s in steps), default=-1)
        done = self.state["done"] if self.adata is not None else set()
        missing = [self.CHAIN[s] for s in order[: last + 1] if s not in done]
        if self.adata is None:
            raise AnalysisError(
                "Run " + ", then ".join(["load_dataset", *missing]) + " first."
            )
        if missing:
            raise AnalysisError("Run " + ", then ".join(missing) + " first.")

    def check_answer(self, task: str, steps: list) -> str | None:
        """Before the final answer: a question about cell types needs named clusters and a plot of them."""
        if not CELL_TYPE_QUESTION.search(task):
            return None
        ran = {s.name for s in steps if s.ok}
        todo = [t for t in ("score_cell_type_markers", "annotate_clusters") if t not in ran]
        if not any(s.ok and s.name == "plot_umap" and s.arguments.get("color") == "cell_type" for s in steps):
            todo.append('plot_umap with color="cell_type"')
        if not todo:
            return None
        return ("Not finished yet: the question asks which cell types are present, so the clusters must be "
                "named. Run " + ", then ".join(todo) + ", then give your final answer.")

    def _sizes(self, key: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.adata.obs[key].value_counts(sort=False).items()}

    # ----- tools --------------------------------------------------------------

    def load_dataset(self) -> dict:
        """Load the lab's configured single-cell dataset into memory on this machine.

        Returns only its size. Cell-level data never leaves the machine."""
        import scanpy as sc

        if self.data == "synthetic":
            self.adata, self.truth = make_synthetic_pbmc(seed=self.seed)
            code = f"from demos.genomics.synthetic import make_synthetic_pbmc\n\nadata, _ = make_synthetic_pbmc(seed={self.seed})"
            source = "synthetic PBMC-like data"
        elif self.data == "pbmc3k":
            self.adata = sc.datasets.pbmc3k()
            code = "adata = sc.datasets.pbmc3k()"
            source = "10x Genomics PBMC 3k (public)"
        else:
            self.adata = sc.read_h5ad(self.data)
            code = f"adata = sc.read_h5ad({self.data!r})"
            source = "local .h5ad file"
        self.adata.var_names_make_unique()
        self.adata.var["mt"] = self.adata.var_names.str.upper().str.startswith("MT-")
        self.state = {"done": {"load"}, "n_cells_loaded": int(self.adata.n_obs)}
        self.recorder.blocks.clear()
        self.recorder.add(
            "Load the dataset",
            code + '\nadata.var_names_make_unique()\nadata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")',
        )
        return {
            "source": source,
            "n_cells": int(self.adata.n_obs),
            "n_genes": int(self.adata.n_vars),
            "n_mitochondrial_genes": int(self.adata.var["mt"].sum()),
        }

    def qc_summary(self) -> dict:
        """Compute quality metrics per cell and return their distributions (5th percentile, median, 95th percentile).

        Needs load_dataset first."""
        import scanpy as sc

        self._need()
        sc.pp.calculate_qc_metrics(self.adata, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
        obs = self.adata.obs
        self.state["done"].add("qc")
        self.recorder.add(
            "Quality-control metrics",
            'sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)',
        )
        return {
            "genes_per_cell": _q(obs["n_genes_by_counts"]),
            "counts_per_cell": _q(obs["total_counts"]),
            "percent_mitochondrial": _q(obs["pct_counts_mt"]),
            "cells_with_under_200_genes": int((obs["n_genes_by_counts"] < 200).sum()),
            "cells_over_5_percent_mitochondrial": int((obs["pct_counts_mt"] > 5).sum()),
        }

    def filter_cells_and_genes(
        self,
        min_genes: Annotated[int, Field(ge=0, le=10000, description="Drop cells with fewer detected genes")] = 200,
        min_cells: Annotated[int, Field(ge=0, le=1000, description="Drop genes detected in fewer cells")] = 3,
        max_pct_mito: Annotated[float, Field(gt=0, le=100, description="Drop cells above this % of mitochondrial reads")] = 5.0,
    ) -> dict:
        """Remove low-quality cells and rarely detected genes. Returns how many cells each filter removed.

        Needs qc_summary first. Every analysis filters before normalize_and_log."""
        import scanpy as sc

        self._need("qc")
        if "normalize" in self.state["done"]:
            raise AnalysisError("Filtering must happen before normalize_and_log. Call load_dataset to start over.")
        a = self.adata
        n0, g0 = a.n_obs, a.n_vars
        sc.pp.filter_cells(a, min_genes=min_genes)
        n1 = a.n_obs
        sc.pp.filter_genes(a, min_cells=min_cells)
        g1 = a.n_vars
        self.adata = a[a.obs["pct_counts_mt"] < max_pct_mito].copy()
        n2 = self.adata.n_obs
        if n2 < 50:
            raise AnalysisError(f"Only {n2} cells would remain. Loosen the thresholds.")
        self.state.update(removed_low_genes=n0 - n1, removed_high_mito=n1 - n2, cells_after_filter=n2)
        self.state["done"].add("filter")
        self.recorder.add(
            "Filter cells and genes",
            f"sc.pp.filter_cells(adata, min_genes={min_genes})\n"
            f"sc.pp.filter_genes(adata, min_cells={min_cells})\n"
            f'adata = adata[adata.obs["pct_counts_mt"] < {max_pct_mito}].copy()',
        )
        return {
            "cells_before": int(n0),
            "removed_too_few_genes": int(n0 - n1),
            "removed_high_mitochondrial": int(n1 - n2),
            "cells_after": int(n2),
            "genes_before": int(g0),
            "genes_after": int(g1),
            "thresholds": {"min_genes": min_genes, "min_cells": min_cells, "max_pct_mito": max_pct_mito},
        }

    def normalize_and_log(self, target_sum: Annotated[float, Field(gt=0, le=1e7)] = 1e4) -> dict:
        """Normalize each cell to the same total count, then log-transform (log1p).

        Needs filter_cells_and_genes first: quality control always comes before normalizing."""
        import scanpy as sc

        self._need("filter")
        if "normalize" in self.state["done"]:
            raise AnalysisError("The data is already normalized.")
        self.adata.layers["counts"] = self.adata.X.copy()
        sc.pp.normalize_total(self.adata, target_sum=target_sum)
        sc.pp.log1p(self.adata)
        self.state["done"].add("normalize")
        self.recorder.add(
            "Normalize and log-transform",
            f'adata.layers["counts"] = adata.X.copy()\nsc.pp.normalize_total(adata, target_sum={target_sum:g})\nsc.pp.log1p(adata)',
        )
        return {"normalized_to": target_sum, "transform": "log1p", "n_cells": int(self.adata.n_obs)}

    def select_variable_genes(self, n_top_genes: Annotated[int | None, Field(ge=50, le=10000)] = None) -> dict:
        """Pick the most variable genes, which drive the dimensionality reduction.

        Leave n_top_genes out to use 2,000. At most half of the available genes are used, since
        keeping nearly all of them would make this step do nothing on a small gene panel.
        Needs normalize_and_log first."""
        import scanpy as sc

        self._need("normalize")
        n_vars = self.adata.n_vars
        n = min(n_top_genes or 2000, max(1, n_vars // 2))
        sc.pp.highly_variable_genes(self.adata, n_top_genes=n)
        self.state["done"].add("hvg")
        self.recorder.add("Select highly variable genes", f"sc.pp.highly_variable_genes(adata, n_top_genes={n})")
        top = (
            self.adata.var.loc[self.adata.var["highly_variable"]]
            .sort_values("dispersions_norm", ascending=False)
            .index[:15]
            .tolist()
        )
        out = {"n_selected": int(self.adata.var["highly_variable"].sum()), "requested": n_top_genes, "most_variable": top}
        if n < (n_top_genes or 2000):
            out["note"] = (f"Only {n_vars} genes are available, so {n} (half of them) were used instead of "
                           f"{n_top_genes or 2000}. Keeping nearly all genes would make this step do nothing.")
        return out

    def run_pca(self, n_comps: Annotated[int, Field(ge=2, le=200)] = 50) -> dict:
        """Run PCA on the variable genes. Returns the variance explained by the leading components.

        Needs select_variable_genes first."""
        import scanpy as sc

        self._need("hvg")
        n = int(min(n_comps, self.adata.n_obs - 1, int(self.adata.var["highly_variable"].sum()) - 1))
        sc.pp.pca(self.adata, n_comps=n, mask_var="highly_variable", random_state=self.seed)
        ratio = self.adata.uns["pca"]["variance_ratio"]
        self.state["done"].add("pca")
        self.state["n_pcs"] = n
        self.recorder.add("PCA", f'sc.pp.pca(adata, n_comps={n}, mask_var="highly_variable", random_state={self.seed})')
        return {
            "n_components": n,
            "variance_ratio_first_10": [round(float(x), 4) for x in ratio[:10]],
            "cumulative_variance": round(float(ratio.sum()), 4),
        }

    def build_neighbors_and_umap(
        self,
        n_neighbors: Annotated[int, Field(ge=2, le=200)] = 15,
        n_pcs: Annotated[int, Field(ge=2, le=200)] = 40,
    ) -> dict:
        """Build the cell-cell neighbor graph from the PCA and compute a 2-D UMAP embedding.

        Needs run_pca first."""
        import scanpy as sc

        self._need("pca")
        pcs = min(n_pcs, self.state["n_pcs"])
        sc.pp.neighbors(self.adata, n_neighbors=n_neighbors, n_pcs=pcs, random_state=self.seed)
        sc.tl.umap(self.adata, random_state=self.seed)
        self.state["done"].add("neighbors")
        self.recorder.add(
            "Neighbor graph and UMAP",
            f"sc.pp.neighbors(adata, n_neighbors={n_neighbors}, n_pcs={pcs}, random_state={self.seed})\n"
            f"sc.tl.umap(adata, random_state={self.seed})",
        )
        return {"n_neighbors": n_neighbors, "n_pcs_used": pcs, "umap": "computed"}

    def cluster_cells(self, resolution: Annotated[float, Field(gt=0, le=5)] = 0.5) -> dict:
        """Cluster cells with the Leiden algorithm. Higher resolution gives more, smaller clusters.

        Needs build_neighbors_and_umap first."""
        import scanpy as sc

        self._need("neighbors")
        sc.tl.leiden(
            self.adata,
            resolution=resolution,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=self.seed,
            key_added="leiden",
        )
        sizes = self._sizes("leiden")
        if len(sizes) > self.adata.n_obs // 2:  # one cluster per cell: the neighbor graph is broken
            raise AnalysisError("Clustering put almost every cell in its own cluster, so the neighbor graph is "
                                "broken. Run build_neighbors_and_umap again, then cluster_cells.")
        self.state["done"].add("cluster")
        self.state.pop("markers", None)
        self.recorder.add(
            "Leiden clustering",
            f'sc.tl.leiden(adata, resolution={resolution}, flavor="igraph", n_iterations=2, directed=False, '
            f'random_state={self.seed}, key_added="leiden")',
        )
        return {
            "n_clusters": len(sizes),
            "resolution": resolution,
            "cluster_sizes": {k: self.guard.suppress(v) for k, v in sizes.items()},
        }

    def find_marker_genes(self, n_genes: Annotated[int, Field(ge=1, le=25)] = 10) -> dict:
        """Find the genes that best distinguish each cluster from the rest (Wilcoxon rank-sum test).

        Needs cluster_cells first."""
        import scanpy as sc

        self._need("cluster")
        sc.tl.rank_genes_groups(self.adata, groupby="leiden", method="wilcoxon")
        sizes = self._sizes("leiden")
        out: dict[str, Any] = {}
        top: dict[str, list[str]] = {}
        for cluster, n in sizes.items():
            if self.guard.is_small(n):
                out[cluster] = {"size": self.guard.suppress(n), "markers": "suppressed: cluster too small to report"}
                continue
            df = sc.get.rank_genes_groups_df(self.adata, group=cluster).head(n_genes)
            top[cluster] = df["names"].tolist()
            out[cluster] = {
                "size": n,
                "markers": [
                    {"gene": r.names, "log2_fold_change": round(float(r.logfoldchanges), 2), "adj_p": float(f"{r.pvals_adj:.2e}")}
                    for r in df.itertuples()
                ],
            }
        self.state["markers"] = top
        self.recorder.add("Marker genes per cluster", 'sc.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon")')
        return {"method": "wilcoxon", "clusters": out}

    def gene_expression_summary(
        self,
        genes: Annotated[list[str], Field(min_length=1, max_length=30)],
        groupby: Literal["cluster", "cell_type"] = "cluster",
    ) -> dict:
        """Mean log-normalized expression and the fraction of cells expressing each gene, per cluster or cell type.

        Needs cluster_cells first. Grouping by cell type also needs annotate_clusters."""
        self._need("cluster")
        key = GROUP_KEYS[groupby]
        if key not in self.adata.obs:
            raise AnalysisError("Run annotate_clusters first.")
        lookup = {g.upper(): g for g in self.adata.var_names}
        found = [lookup[g.upper()] for g in genes if g.upper() in lookup]
        missing = [g for g in genes if g.upper() not in lookup]
        if not found:
            raise AnalysisError(f"None of these genes are in the dataset: {missing}")
        groups: dict[str, Any] = {}
        for group, n in self._sizes(key).items():
            if self.guard.is_small(n):
                groups[group] = {"size": self.guard.suppress(n), "stats": "suppressed: group too small to report"}
                continue
            mask = (self.adata.obs[key].astype(str) == group).to_numpy()
            x = _dense(self.adata[mask, found].X)
            groups[group] = {
                "size": n,
                "stats": {
                    g: {"mean": round(float(x[:, j].mean()), 3), "fraction_expressing": round(float((x[:, j] > 0).mean()), 3)}
                    for j, g in enumerate(found)
                },
            }
        self.recorder.add(
            "Expression summary",
            f'sc.pl.dotplot(adata, {found!r}, groupby="{key}", show=False)\nplt.savefig("dotplot.png", dpi=150, bbox_inches="tight")',
        )
        return {"groupby": groupby, "genes_found": found, "genes_missing": missing, "groups": groups}

    def score_cell_type_markers(
        self,
        markers: Annotated[dict[str, list[str]], Field(description="Cell type name -> list of its known marker genes")],
    ) -> dict:
        """Score every cluster against known marker gene sets and report the best-matching cell type for each.

        Needs cluster_cells first."""
        import scanpy as sc

        self._need("cluster")
        if not markers or len(markers) > 30:
            raise AnalysisError("Give between 1 and 30 cell types.")
        lookup = {g.upper(): g for g in self.adata.var_names}
        missing: dict[str, list[str]] = {}
        score_cols: dict[str, str] = {}
        code = []
        for i, (cell_type, genes) in enumerate(markers.items()):
            found = [lookup[g.upper()] for g in genes if g.upper() in lookup]
            gone = [g for g in genes if g.upper() not in lookup]
            if gone:
                missing[cell_type] = gone
            if not found:
                continue
            col = f"_score_{i}"
            sc.tl.score_genes(self.adata, found, score_name=col, ctrl_size=min(50, max(5, self.adata.n_vars // 10)), random_state=self.seed)
            score_cols[cell_type] = col
            code.append(f'sc.tl.score_genes(adata, {found!r}, score_name="score_{cell_type.replace(" ", "_")}")')
        if not score_cols:
            raise AnalysisError(f"None of the marker genes are in the dataset: {missing}")
        clusters: dict[str, Any] = {}
        for cluster, n in self._sizes("leiden").items():
            if self.guard.is_small(n):
                clusters[cluster] = {"size": self.guard.suppress(n), "note": "too small to report"}
                continue
            mask = (self.adata.obs["leiden"].astype(str) == cluster).to_numpy()
            scores = {t: round(float(self.adata.obs.loc[mask, c].mean()), 3) for t, c in score_cols.items()}
            clusters[cluster] = {"size": n, "scores": scores, "best_match": max(scores, key=scores.get)}
        self.adata.obs.drop(columns=list(score_cols.values()), inplace=True)
        self.recorder.add("Score known cell-type markers", "\n".join(code))
        return {"clusters": clusters, "genes_not_in_dataset": missing}

    def annotate_clusters(
        self,
        labels: Annotated[dict[str, str], Field(description="Cluster id -> cell type name")],
    ) -> dict:
        """Name the clusters. Clusters left out are marked Unassigned. Returns cell counts per name.

        Needs cluster_cells first."""
        self._need("cluster")
        valid = set(self._sizes("leiden"))
        unknown = sorted(set(labels) - valid)
        if unknown:
            raise AnalysisError(f"Unknown cluster ids {unknown}. Valid ids: {sorted(valid, key=int)}")
        mapping = {str(k): str(v) for k, v in labels.items()}
        measured = {g.upper() for g in self.adata.var_names}
        for name in set(mapping.values()):
            for marker in re.findall(r"\bCD\d+[A-Z]?\b", name.upper()):
                if MARKER_ALIASES.get(marker, marker) not in measured:
                    raise AnalysisError(
                        f"The label '{name}' names {marker}, which isn't measured in this dataset. "
                        "Use a label that the measured markers support, such as 'T cells'."
                    )
        self.adata.obs["cell_type"] = self.adata.obs["leiden"].astype(str).map(mapping).fillna("Unassigned").astype("category")
        self.state["annotation"] = mapping
        self.recorder.add(
            "Annotate clusters",
            f'adata.obs["cell_type"] = adata.obs["leiden"].astype(str).map({mapping!r}).fillna("Unassigned")',
        )
        counts = self._sizes("cell_type")
        return {
            "cell_types": {k: self.guard.suppress(v) for k, v in counts.items()},
            "unassigned_clusters": sorted(valid - set(mapping), key=int),
        }

    def plot_umap(self, color: Literal["cluster", "cell_type"] = "cluster") -> dict:
        """Save a UMAP plot colored by cluster or cell type. Returns the file name, not the data.

        Needs cluster_cells first. Coloring by cell type also needs annotate_clusters."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import scanpy as sc

        self._need("cluster")
        key = GROUP_KEYS[color]
        if key not in self.adata.obs:
            raise AnalysisError("Run annotate_clusters first.")
        name = f"umap_{color}.png"
        sc.pl.umap(self.adata, color=key, show=False, legend_loc="on data" if color == "cluster" else "right margin")
        plt.savefig(self.out_dir / name, dpi=150, bbox_inches="tight")
        plt.close("all")
        self.recorder.add(
            "UMAP plot",
            f'sc.pl.umap(adata, color="{key}", show=False)\nplt.savefig("{name}", dpi=150, bbox_inches="tight")',
        )
        return {"file": name}

    def preview_cells(self, n: Annotated[int, Field(ge=1, le=1000)] = 20) -> dict:
        """DEBUG ONLY: return raw expression for the first n cells. Exists to show that the privacy guard blocks it."""
        self._need()
        sub = self.adata[:n]
        return {"cell_ids": sub.obs_names.tolist(), "expression": _dense(sub.X[:, :10]).tolist()}
