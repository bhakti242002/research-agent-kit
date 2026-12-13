# Question

What cell populations are in this sample, how many cells are in each, and which marker genes define them?

# Answer

I found 5 cell populations in 1107 cells that passed QC. QC removed 93 cells: 35 with too few genes detected and 58 with more than 5.0% mitochondrial reads.

| Cluster | Cells | Likely cell type | Top markers |
| --- | --- | --- | --- |
| 0 | 131 | NK cells | GNLY, GZMB, NKG7 |
| 1 | 477 | T cells | IL7R, CD3D, CD3E |
| 2 | 267 | Monocytes | CD14, LYZ, S100A8 |
| 3 | 171 | B cells | CD79B, CD79A, MS4A1 |
| 4 | 61 | Platelets | PF4, PPBP, GENE0377 |

Each label is the cluster's best match when scored against canonical PBMC marker sets; the top-marker column lets you check it against the cluster's own evidence.

Workflow: QC metrics -> filter (min 200 genes, min 3 cells per gene, max 5% mitochondrial) -> normalize to 10,000 counts and log1p -> 500 variable genes -> PCA (30 components) -> neighbor graph (15 neighbors, 20 PCs) and UMAP -> Leiden clustering (resolution 0.5) -> Wilcoxon marker genes -> marker scoring. The exported workflow.py re-runs every step.
