"""DBSCAN with a k-distance diagnostic for eps and a documented parameter sensitivity grid."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


def default_min_samples(n_features: int, override: int | None = None) -> int:
    """Rule of thumb of Sander et al. (1998): min_samples >= 2 * dim."""
    return int(override) if override else max(4, 2 * int(n_features))


def k_distance_curve(X: np.ndarray, k: int, metric: str = "euclidean", n_jobs: int = -1) -> np.ndarray:
    """Distance of every point to its k-th nearest neighbour (itself excluded), sorted ascending."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=n_jobs).fit(X)
    d, _ = nn.kneighbors(X)
    return np.sort(d[:, k])


def knee_point(curve: np.ndarray) -> tuple[int, float]:
    """Index/value of the point farthest from the chord joining the curve's ends ("elbow")."""
    y = np.asarray(curve, dtype="float64")
    n = len(y)
    x = np.arange(n, dtype="float64")
    p1, p2 = np.array([0.0, y[0]]), np.array([n - 1.0, y[-1]])
    v = (p2 - p1) / np.linalg.norm(p2 - p1)
    pts = np.stack([x, y], axis=1) - p1
    dist = np.abs(pts[:, 0] * v[1] - pts[:, 1] * v[0])
    i = int(np.argmax(dist))
    return i, float(y[i])


def run_dbscan(X: np.ndarray, eps: float, min_samples: int, metric: str = "euclidean", n_jobs: int = -1) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=n_jobs).fit_predict(X)


def summarize(labels: np.ndarray) -> dict:
    noise = labels == -1
    ids = labels[~noise]
    sizes = pd.Series(ids).value_counts() if len(ids) else pd.Series(dtype=int)
    return {
        "n_clusters": int(sizes.size), "noise_share": float(noise.mean()),
        "largest_cluster_share": float(sizes.iloc[0] / len(labels)) if sizes.size else 0.0,
    }


def sensitivity_grid(X: np.ndarray, eps_values, min_samples_values, metric="euclidean", n_jobs=-1) -> pd.DataFrame:
    rows = []
    for ms in min_samples_values:
        for eps in eps_values:
            t0 = time.perf_counter()
            lab = run_dbscan(X, eps, ms, metric, n_jobs)
            rows.append({"eps": float(eps), "min_samples": int(ms), "metric": metric,
                         "seconds": time.perf_counter() - t0, **summarize(lab)})
    return pd.DataFrame(rows)
