"""Feature-distribution drift indicators (unlabeled): PSI, Kolmogorov-Smirnov, Jensen-Shannon.

Definitions
-----------
* Feature (covariate) drift  : P(X) changes. Measurable WITHOUT labels  -> main experiment here.
* Concept drift              : P(y | X) changes (the meaning of "attack" given the features).
  It cannot be confirmed directly without timely labels / analyst feedback. A feature-drift alarm is
  therefore only a *proxy*: it can be raised by a benign change (new service) or by an attack
  burst, and a real concept drift can occur with stable feature distributions.

PSI  = sum_i (p_i - q_i) * ln(p_i / q_i) over quantile bins of the reference (rule of thumb:
       <0.10 stable, 0.10-0.25 moderate, >0.25 major shift).
KS   = max |F_ref - F_cur| (effect size; p-values are meaningless at n ~ 10^4 because any
       tiny shift is "significant", so a minimum effect size is used instead).
JS   = Jensen-Shannon divergence (base 2, in [0, 1]) between the binned distributions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

EPS = 1e-4


def quantile_edges(ref: np.ndarray, n_bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.unique(np.quantile(np.asarray(ref, dtype="float64"), qs))


def bin_proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, np.asarray(x, dtype="float64"), side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype("float64")
    return counts / max(counts.sum(), 1.0)


def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, edges: np.ndarray | None = None) -> float:
    edges = quantile_edges(ref, n_bins) if edges is None else edges
    p = np.clip(bin_proportions(ref, edges), EPS, None)
    q = np.clip(bin_proportions(cur, edges), EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def js_divergence(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, edges: np.ndarray | None = None) -> float:
    edges = quantile_edges(ref, n_bins) if edges is None else edges
    p, q = bin_proportions(ref, edges), bin_proportions(cur, edges)
    return float(jensenshannon(p, q, base=2) ** 2)


def ks_statistic(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    r = ks_2samp(ref, cur)
    return float(r.statistic), float(r.pvalue)


def feature_drift_table(X_ref: pd.DataFrame, X_cur: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    rows = []
    for c in X_ref.columns:
        a, b = X_ref[c].to_numpy(), X_cur[c].to_numpy()
        e = quantile_edges(a, n_bins)
        d, p = ks_statistic(a, b)
        rows.append({"feature": c, "psi": psi(a, b, edges=e), "ks_stat": d, "ks_pvalue": p,
                     "js_divergence": js_divergence(a, b, edges=e)})
    return pd.DataFrame(rows)


def score_psi(ref_scores: np.ndarray, cur_scores: np.ndarray, n_bins: int = 10) -> float:
    """PSI on the detector's own anomaly-score distribution (label-free 'output drift')."""
    return psi(ref_scores, cur_scores, n_bins)
