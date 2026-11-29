"""Stage 4 (Member 4): drift monitoring, static vs adaptive pipelines, integrated evaluation."""
from __future__ import annotations

import pandas as pd

from ..anomaly_detection.grid import run_grid
from ..common import data_interface as di
from ..common import schemas
from ..common.config import get_logger, results_path, set_seed
from ..common.manifest import write_manifest
from ..evaluation import plots
from ..evaluation.metrics import grouped_metrics, per_family_recall
from .adaptive import VARIANTS, run_variant
from .monitor import monitor_windows

log = get_logger("drift")


def select_k(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame) -> int:
    ad = cfg["adaptive"]
    if ad["k"]:
        return int(ad["k"])
    grid_csv = results_path(cfg, "metrics", "knn_lof_grid.csv")
    if grid_csv.exists():
        g = pd.read_csv(grid_csv)
        r = g[(g["detector"] == ad["detector"]) & (g["metric"] == ad["metric"]) & (g["selected"])]
        if len(r):
            return int(r["k"].iloc[0])
    _, sel = run_grid(cfg, X, meta)
    return int(sel[(ad["detector"], ad["metric"])])


def evaluate_variants(cfg: dict, preds: pd.DataFrame):
    lab = di.load_labels(cfg, row_keys=preds["row_key"].unique())
    df = preds.join(lab[["is_attack", "label_family"]], on="row_key")
    df["variant"] = df["method"].str.split("__").str[0]
    by_window = grouped_metrics(df.assign(method=df["variant"]), ["method", "window_id"]).rename(columns={"method": "variant"})
    by_coarse = grouped_metrics(df.assign(method=df["variant"]), ["method", "window_name"]).rename(columns={"method": "variant"})
    overall = grouped_metrics(df.assign(method=df["variant"]), ["method"]).rename(columns={"method": "variant"})
    fam = per_family_recall(df.assign(method=df["variant"]), ["method"]).rename(columns={"method": "variant"})
    return df, overall, by_coarse, by_window, fam


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    X, meta = di.load_experiment_data(cfg)
    ad = cfg["adaptive"]

    # 1) pure monitoring against the reference window (label-free)
    feat_long, summary = monitor_windows(cfg, X, meta)
    feat_long.to_csv(results_path(cfg, "tables", "drift_feature_indicators.csv"), index=False)
    summary.to_csv(results_path(cfg, "metrics", "drift_window_summary.csv"), index=False)
    log.info("drift status per window: %s", dict(zip(summary["window_id"], summary["status"])))

    # 2) static vs adaptive pipelines
    k = select_k(cfg, X, meta)
    log.info("detector=%s metric=%s k=%d (label-free selection)", ad["detector"], ad["metric"], k)
    results = {v: run_variant(cfg, X, meta, v, k) for v in VARIANTS}
    preds = pd.concat([r.predictions for r in results.values()], ignore_index=True)
    logs = pd.concat([r.log for r in results.values()], ignore_index=True)
    schemas.validate(preds, schemas.PREDICTIONS_SCHEMA, "adaptive_predictions")
    preds.to_csv(results_path(cfg, "tables", "adaptive_predictions.csv"), index=False)      # FIXED before labels
    logs.to_csv(results_path(cfg, "tables", "adaptive_update_log.csv"), index=False)
    for v, r in results.items():
        log.info("%s: updates=%d rollbacks=%d", v, int((r.log["action"] == "update").sum()), int((r.log["action"] == "rollback").sum()))

    # 3) integrated evaluation with labels (retrospective)
    df, overall, by_coarse, by_window, fam = evaluate_variants(cfg, preds)
    overall.to_csv(results_path(cfg, "metrics", "static_vs_adaptive_overall.csv"), index=False)
    by_coarse.to_csv(results_path(cfg, "metrics", "static_vs_adaptive_coarse.csv"), index=False)
    by_window.to_csv(results_path(cfg, "metrics", "static_vs_adaptive_windows.csv"), index=False)
    fam.to_csv(results_path(cfg, "metrics", "static_vs_adaptive_family_recall.csv"), index=False)

    # drift vs attack prevalence (shows that a feature-drift alarm is not an attack alarm)
    lab = di.load_labels(cfg, row_keys=X.index)
    am = meta.join(lab["is_attack"])
    attack_share = am[am["role"] == "test"].groupby("window_id")["is_attack"].mean()
    dva = summary.merge(attack_share.rename("attack_share"), left_on="window_id", right_index=True)
    dva.to_csv(results_path(cfg, "metrics", "drift_vs_attack_share.csv"), index=False)

    # 4) figures
    d = cfg["drift"]
    plots.plot_drift_heatmap(feat_long, cfg, d["psi_major"])
    plots.plot_drift_vs_attack(summary, attack_share, cfg, d)
    plots.plot_metric_by_window(by_window, "f1", cfg, "adaptive_f1_by_window.png", logs)
    plots.plot_metric_by_window(by_window, "recall", cfg, "adaptive_recall_by_window.png", logs)
    plots.plot_metric_by_window(by_window, "fpr", cfg, "adaptive_fpr_by_window.png", logs)
    plots.plot_thresholds(logs, cfg)
    plots.plot_family_recall(fam, cfg)
    plots.plot_pr_overlay(df, cfg)

    write_manifest(cfg, "drift_adaptive", {"detector": ad["detector"], "metric": ad["metric"], "k": k, **cfg["drift"], "update": ad["update"]})
    return {"k": k, "monitor_summary": summary, "logs": logs, "predictions": preds, "overall": overall, "by_coarse": by_coarse,
            "by_window": by_window, "family_recall": fam, "drift_vs_attack": dva, "feature_drift": feat_long}
