"""Discretisation of continuous traffic features into items (low / mid / high ...).

Equal-frequency (quantile) bins are fitted on the REFERENCE window only and then applied
unchanged to every window, so "high Flow Packets/s" means the same thing over the whole week.
Zero-inflated features yield fewer bins (duplicated edges are merged); a feature that ends up
with a single bin carries no information and is dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_NAMES = {2: ["low", "high"], 3: ["low", "mid", "high"], 4: ["q1", "q2", "q3", "q4"], 5: ["vlow", "low", "mid", "high", "vhigh"]}


class QuantileDiscretizer:
    def __init__(self, n_bins: int = 3):
        self.n_bins = int(n_bins)
        self.edges_: dict[str, np.ndarray] = {}

    def fit(self, X_ref: pd.DataFrame) -> "QuantileDiscretizer":
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        for c in X_ref.columns:
            e = np.unique(np.quantile(X_ref[c].to_numpy(dtype="float64"), qs))
            if len(e) >= 1:
                self.edges_[c] = e
        return self

    def bin_names(self, col: str) -> list[str]:
        nb = len(self.edges_[col]) + 1
        return _NAMES.get(nb, [f"b{i}" for i in range(nb)])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c, e in self.edges_.items():
            idx = np.searchsorted(e, X[c].to_numpy(dtype="float64"), side="left")   # x == edge -> lower bin (keeps 0/1 flags apart)
            names = np.array(self.bin_names(c))
            out[c] = np.array([f"{c}={n}" for n in names])[idx]
        return pd.DataFrame(out, index=X.index)


def to_transactions(items: pd.DataFrame) -> pd.DataFrame:
    """Boolean one-hot matrix (rows = flows, columns = 'feature=bin' items) for FP-Growth / Apriori."""
    cols = sorted({v for c in items.columns for v in items[c].unique()})
    mat = np.zeros((len(items), len(cols)), dtype=bool)
    pos = {c: i for i, c in enumerate(cols)}
    for j, c in enumerate(items.columns):
        idx = items[c].map(pos).to_numpy()
        mat[np.arange(len(items)), idx] = True
    return pd.DataFrame(mat, columns=cols, index=items.index)
