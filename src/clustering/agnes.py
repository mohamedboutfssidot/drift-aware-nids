"""AGNES (agglomerative hierarchical clustering) on a representative sample.

Complexity is O(n^2) memory / O(n^2 log n) time, hence the sample (``clustering.agnes.sample_size``).
Linkages are compared with the cophenetic correlation (how faithfully the dendrogram preserves the
pairwise distances) and the silhouette score over a range of cluster counts.
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import silhouette_score


def compare_linkages(X: np.ndarray, linkages, k_range) -> tuple[pd.DataFrame, dict]:
    d = pdist(X)
    rows, Zs = [], {}
    for method in linkages:
        t0 = time.perf_counter()
        Z = linkage(X if method == "ward" else d, method=method)
        t_link = time.perf_counter() - t0
        Zs[method] = Z
        coph = float(cophenet(Z, d)[0])
        for k in range(int(k_range[0]), int(k_range[1]) + 1):
            lab = fcluster(Z, t=k, criterion="maxclust")
            sizes = np.bincount(lab)[1:]
            n_cl = int((sizes > 0).sum())
            sil = float(silhouette_score(X, lab)) if n_cl >= 2 else np.nan
            rows.append({"linkage": method, "k": k, "silhouette": sil, "cophenetic_corr": coph,
                         "largest_cluster_share": float(sizes.max() / len(lab)),
                         "smallest_cluster_share": float(sizes[sizes > 0].min() / len(lab)),
                         "linkage_seconds": t_link})
    return pd.DataFrame(rows), Zs


def choose(table: pd.DataFrame, max_largest_share: float = 0.95) -> pd.Series:
    """Predeclared rule: highest silhouette among solutions whose largest cluster is < 95% of the sample
    (rejects the 'one giant cluster + outliers' chaining artefact typical of single linkage)."""
    ok = table[table["largest_cluster_share"] < max_largest_share].dropna(subset=["silhouette"])
    pool = ok if len(ok) else table.dropna(subset=["silhouette"])
    return pool.sort_values("silhouette", ascending=False).iloc[0]


def plot_dendrogram(Z, path, p: int = 30, title: str = "AGNES dendrogram (truncated)"):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=p, ax=ax, show_leaf_counts=True, leaf_font_size=7)
    ax.set_title(title)
    ax.set_ylabel("merge distance")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
