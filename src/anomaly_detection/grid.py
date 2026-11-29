"""Label-free experiment grid for k (k-NN) / n_neighbors (LOF) and distance metric.

Only reference-window rows are used (``fit`` rows to build the detector, ``calib`` rows to
score). No attack label is read. Selection rule, declared beforehand:

    pick the smallest k whose score ranking is stable, i.e. whose Spearman correlation with
    the scores obtained for the next k of the grid is >= ``anomaly.stability_rho``;
    if no k qualifies, take the largest k of the grid.

Rationale: very small k gives noisy, duplicate-sensitive scores; large k blurs local
structure and costs more. The first k after which the ranking stops changing is a
defensible compromise. Metrics (Euclidean vs Manhattan) are *both* carried to the final
comparison - the choice between them is made after, and reported, not tuned on labels.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..common.config import rng_for
from .detectors import KNNAnomalyDetector, LOFAnomalyDetector


def reference_arrays(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame):
    """Deterministic fit / calibration arrays from the reference window rows."""
    a = cfg["anomaly"]
    fit_keys = meta.index[meta["role"] == "fit"]
    calib_keys = meta.index[meta["role"] == "calib"]
    rng = rng_for(cfg, "anomaly_fit_subsample")
    if len(fit_keys) > a["fit_size"]:
        fit_keys = fit_keys[np.sort(rng.choice(len(fit_keys), a["fit_size"], replace=False))]
    return fit_keys, calib_keys


def _stability(scores: dict[int, np.ndarray], ks: list[int]) -> dict[int, float]:
    out = {}
    for i, k in enumerate(ks):
        if i + 1 < len(ks):
            r = spearmanr(scores[k], scores[ks[i + 1]]).statistic
            out[k] = float(r) if np.isfinite(r) else 0.0
        else:
            out[k] = np.nan
    return out


def _select(stab: dict[int, float], ks: list[int], rho: float) -> int:
    for k in ks[:-1]:
        if stab[k] >= rho:
            return k
    return ks[-1]


def run_grid(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    a = cfg["anomaly"]
    fit_keys, calib_keys = reference_arrays(cfg, X, meta)
    rng = rng_for(cfg, "anomaly_grid_calib")
    if len(calib_keys) > a["grid_calib_size"]:
        calib_keys = calib_keys[np.sort(rng.choice(len(calib_keys), a["grid_calib_size"], replace=False))]
    Xf, Xc = X.loc[fit_keys].to_numpy(), X.loc[calib_keys].to_numpy()
    rows, selected = [], {}
    for metric in a["metrics"]:
        # ---- k-NN: one neighbour search serves the whole k grid
        ks = sorted(a["knn_k_grid"])
        det = KNNAnomalyDetector(max(ks), metric, a["n_jobs"])
        t0 = time.perf_counter(); det.fit(Xf); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); sc = det.score_multi_k(Xc, ks); t_q = time.perf_counter() - t0
        stab = _stability(sc, ks)
        sel = _select(stab, ks, a["stability_rho"])
        selected[("knn", metric)] = sel
        for k in ks:
            p50, p99 = np.percentile(sc[k], [50, 99])
            rows.append({"detector": "knn", "metric": metric, "k": k, "fit_seconds": t_fit,
                         "score_seconds_shared": t_q, "score_p50": p50, "score_p99": p99,
                         "p99_over_p50": p99 / p50 if p50 > 0 else np.nan,
                         "spearman_with_next_k": stab[k], "selected": k == sel})
        # ---- LOF: needs a refit for every n_neighbors
        ns = sorted(a["lof_n_grid"])
        sc, times = {}, {}
        for n in ns:
            t0 = time.perf_counter(); m = LOFAnomalyDetector(n, metric, a["n_jobs"]).fit(Xf); tf = time.perf_counter() - t0
            t0 = time.perf_counter(); sc[n] = m.score_samples(Xc); ts = time.perf_counter() - t0
            times[n] = (tf, ts)
        stab = _stability(sc, ns)
        sel = _select(stab, ns, a["stability_rho"])
        selected[("lof", metric)] = sel
        for n in ns:
            p50, p99 = np.percentile(sc[n], [50, 99])
            rows.append({"detector": "lof", "metric": metric, "k": n, "fit_seconds": times[n][0],
                         "score_seconds_shared": times[n][1], "score_p50": p50, "score_p99": p99,
                         "p99_over_p50": p99 / p50 if p50 > 0 else np.nan,
                         "spearman_with_next_k": stab[n], "selected": n == sel})
    return pd.DataFrame(rows), selected
