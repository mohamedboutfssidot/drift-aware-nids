"""k-NN distance and Local Outlier Factor detectors with a common interface.

Both expose ``fit(X)`` and ``score_samples(X)`` where a HIGHER score = MORE anomalous.

* k-NN score  : distance to the k-th nearest reference neighbour (global notion of isolation).
* LOF score   : mean ratio between the local reachability density of the k neighbours and the
                local reachability density of the point (local notion: a point is anomalous
                relative to the density of ITS neighbourhood, ~1 means "as dense as neighbours").
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors


def _chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


class KNNAnomalyDetector:
    name = "knn"

    def __init__(self, k: int = 10, metric: str = "euclidean", n_jobs: int = -1, chunk: int = 20_000):
        self.k, self.metric, self.n_jobs, self.chunk = int(k), metric, n_jobs, chunk
        self.nn_: NearestNeighbors | None = None

    def fit(self, X) -> "KNNAnomalyDetector":
        X = np.ascontiguousarray(np.asarray(X, dtype="float32"))
        self.nn_ = NearestNeighbors(n_neighbors=self.k, metric=self.metric, n_jobs=self.n_jobs).fit(X)
        self.n_fit_ = len(X)
        return self

    def kdistances(self, X, kmax: int | None = None) -> np.ndarray:
        """Matrix (n, kmax) of sorted neighbour distances; column j-1 = distance to the j-th neighbour."""
        kmax = int(kmax or self.k)
        X = np.ascontiguousarray(np.asarray(X, dtype="float32"))
        out = np.empty((len(X), kmax), dtype="float32")
        for sl in _chunks(len(X), self.chunk):
            d, _ = self.nn_.kneighbors(X[sl], n_neighbors=kmax)
            out[sl] = d
        return out

    def score_samples(self, X) -> np.ndarray:
        return self.kdistances(X, self.k)[:, self.k - 1].astype("float64")

    def score_multi_k(self, X, ks) -> dict[int, np.ndarray]:
        """One neighbour search, scores for several k at once (used by the grid experiment)."""
        d = self.kdistances(X, max(ks))
        return {int(k): d[:, int(k) - 1].astype("float64") for k in ks}


class LOFAnomalyDetector:
    name = "lof"

    def __init__(self, k: int = 20, metric: str = "euclidean", n_jobs: int = -1, chunk: int = 20_000):
        self.k, self.metric, self.n_jobs, self.chunk = int(k), metric, n_jobs, chunk
        self.model_: LocalOutlierFactor | None = None

    def fit(self, X) -> "LOFAnomalyDetector":
        X = np.ascontiguousarray(np.asarray(X, dtype="float32"))
        self.model_ = LocalOutlierFactor(n_neighbors=self.k, metric=self.metric, novelty=True, n_jobs=self.n_jobs).fit(X)
        self.n_fit_ = len(X)
        return self

    def score_samples(self, X) -> np.ndarray:
        X = np.ascontiguousarray(np.asarray(X, dtype="float32"))
        out = np.empty(len(X), dtype="float64")
        for sl in _chunks(len(X), self.chunk):
            out[sl] = -self.model_.score_samples(X[sl])   # sklearn returns -LOF
        return out


def make_detector(kind: str, k: int, metric: str, n_jobs: int = -1):
    if kind == "knn":
        return KNNAnomalyDetector(k, metric, n_jobs)
    if kind == "lof":
        return LOFAnomalyDetector(k, metric, n_jobs)
    raise ValueError(f"unknown detector '{kind}'")
