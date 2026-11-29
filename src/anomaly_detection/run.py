"""Stage 2 (Member 2): k-NN and LOF on chronological windows -> predictions -> (afterwards) metrics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..common import data_interface as di
from ..common import schemas
from ..common.config import get_logger, results_path, set_seed
from ..common.manifest import write_manifest
from ..evaluation.metrics import grouped_metrics, per_family_recall
from .detectors import make_detector
from .grid import reference_arrays, run_grid
from .thresholds import decide, percentile_threshold

log = get_logger("anomaly")


def method_name(kind: str, metric: str, k: int) -> str:
    return f"{kind}_{metric}_k{k}"


def detect(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame, selected: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on reference rows, threshold on reference-calibration rows, score all other rows.

    NO LABELS are touched here. Returns (predictions, runtime table).
    """
    a = cfg["anomaly"]
    q = float(a["threshold"]["percentile"])
    fit_keys, calib_keys = reference_arrays(cfg, X, meta)
    score_keys = meta.index[meta["role"].isin(["holdout", "test"])]
    Xf, Xc, Xs = X.loc[fit_keys].to_numpy(), X.loc[calib_keys].to_numpy(), X.loc[score_keys].to_numpy()
    base = meta.loc[score_keys, ["window_id", "window_name", "role"]].reset_index()
    preds, rt = [], []
    for (kind, metric), k in selected.items():
        name = method_name(kind, metric, k)
        det = make_detector(kind, k, metric, a["n_jobs"])
        t0 = time.perf_counter(); det.fit(Xf); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); sc_cal = det.score_samples(Xc); t_cal = time.perf_counter() - t0
        thr = percentile_threshold(sc_cal, q)
        t0 = time.perf_counter(); sc = det.score_samples(Xs); t_sc = time.perf_counter() - t0
        df = base.copy()
        df["method"], df["score"], df["threshold"] = name, sc, thr
        df["is_anomaly"] = decide(sc, thr)
        preds.append(df)
        rt.append({"method": name, "detector": kind, "metric": metric, "k": k, "n_fit": len(Xf), "n_scored": len(Xs),
                   "fit_seconds": t_fit, "calibration_seconds": t_cal, "score_seconds": t_sc,
                   "rows_per_second": len(Xs) / max(t_sc, 1e-9), "threshold": thr})
        log.info("%-28s thr=%.3f flagged=%.2f%% (fit %.1fs, score %.1fs)", name, thr, 100 * df["is_anomaly"].mean(), t_fit, t_sc)
    preds = pd.concat(preds, ignore_index=True)
    schemas.validate(preds, schemas.PREDICTIONS_SCHEMA, "anomaly_predictions")
    return preds, pd.DataFrame(rt)


def evaluate(cfg: dict, preds: pd.DataFrame, runtime: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrospective evaluation with held-out labels (predictions are already fixed on disk)."""
    lab = di.load_labels(cfg, row_keys=preds["row_key"].unique())
    df = preds.join(lab[["is_attack", "label_family"]], on="row_key")
    test = df[df["role"] == "test"]
    parts = []
    m = grouped_metrics(test, ["method"]); m.insert(1, "scope_type", "overall_later_windows"); m.insert(2, "scope", "all"); parts.append(m)
    m = grouped_metrics(test, ["method", "window_name"]).rename(columns={"window_name": "scope"})
    m.insert(1, "scope_type", "coarse_window"); parts.append(m)
    m = grouped_metrics(df, ["method", "window_id"]).rename(columns={"window_id": "scope"})
    m["scope"] = m["scope"].astype(str); m.insert(1, "scope_type", "window"); parts.append(m)
    m = grouped_metrics(df[df["role"] == "holdout"], ["method"]); m.insert(1, "scope_type", "reference_holdout"); m.insert(2, "scope", "all")
    parts.append(m)
    metrics = pd.concat(parts, ignore_index=True)
    if runtime is not None:
        metrics = metrics.merge(runtime[["method", "k", "fit_seconds", "score_seconds", "rows_per_second", "threshold"]], on="method", how="left")
    fam = per_family_recall(test, ["method"])
    return metrics, fam


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    X, meta = di.load_experiment_data(cfg)
    log.info("experiment sample: %d rows, %d features", *X.shape)
    grid, selected = run_grid(cfg, X, meta)
    grid.to_csv(results_path(cfg, "metrics", "knn_lof_grid.csv"), index=False)
    log.info("selected (label-free): %s", {f"{k[0]}-{k[1]}": v for k, v in selected.items()})
    preds, runtime = detect(cfg, X, meta, selected)
    # predictions are FIXED on disk before any label is read
    preds.to_csv(results_path(cfg, "tables", "anomaly_predictions.csv"), index=False)
    runtime.to_csv(results_path(cfg, "metrics", "anomaly_detection_runtime.csv"), index=False)
    metrics, fam = evaluate(cfg, preds, runtime)
    metrics.to_csv(results_path(cfg, "metrics", "anomaly_detection_metrics.csv"), index=False)
    fam.to_csv(results_path(cfg, "metrics", "anomaly_detection_family_recall.csv"), index=False)
    write_manifest(cfg, "anomaly_detection", {"selected": {f"{k[0]}_{k[1]}": v for k, v in selected.items()}, **cfg["anomaly"]})
    return {"grid": grid, "selected": selected, "predictions": preds, "runtime": runtime, "metrics": metrics, "family_recall": fam}
