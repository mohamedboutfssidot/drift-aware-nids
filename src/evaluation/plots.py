"""Figures for drift monitoring and static vs adaptive comparison."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.config import results_path

COL = {"static": "#6b7280", "adaptive_drift": "#1d6fa5", "adaptive_periodic": "#d97706"}


def _save(fig, cfg, name):
    p = results_path(cfg, "figures", name)
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_drift_heatmap(feat_long: pd.DataFrame, cfg: dict, psi_major: float, name="drift_psi_heatmap.png"):
    t = feat_long.pivot_table(index="feature", columns="window_id", values="psi")
    t = t.loc[t.max(axis=1).sort_values(ascending=False).index[:25]]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(t.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=max(0.5, psi_major * 2))
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels(t.columns)
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([f[:28] for f in t.index], fontsize=7)
    ax.set_xlabel("window id"); ax.set_title(f"PSI vs reference (major shift >= {psi_major})")
    fig.colorbar(im, ax=ax, label="PSI")
    return _save(fig, cfg, name)


def plot_drift_vs_attack(log: pd.DataFrame, attack_share: pd.Series, cfg: dict, d: dict, name="drift_vs_attack_share.png"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(log["window_id"], log["share_psi_major"], color="#1d6fa5", label="share of features with PSI >= major")
    ax.axhline(d["trigger_feature_share"], color="#1d6fa5", ls="--", lw=1)
    ax2 = ax.twinx()
    ax2.plot(attack_share.index, attack_share.values, "o-", color="#d1495b", label="attack share (post-hoc labels)")
    ax.set_xlabel("window id"); ax.set_ylabel("feature drift share"); ax2.set_ylabel("attack share")
    ax.set_title("Feature drift alarm vs attack prevalence (drift != attack)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    return _save(fig, cfg, name)


def plot_metric_by_window(metrics: pd.DataFrame, metric: str, cfg: dict, name: str, logs: pd.DataFrame | None = None):
    fig, ax = plt.subplots(figsize=(9, 4))
    for v, g in metrics.groupby("variant"):
        g = g.sort_values("window_id")
        ax.plot(g["window_id"], g[metric], "o-", color=COL.get(v), label=v)
    if logs is not None:
        for _, r in logs[logs["action"] == "update"].iterrows():
            ax.axvline(r["window_id"] + 0.5, color=COL.get(r["variant"]), ls=":", alpha=0.6)
    ax.set_xlabel("window id"); ax.set_ylabel(metric); ax.set_title(f"{metric} per window (dotted = model update)")
    ax.legend(fontsize=8)
    return _save(fig, cfg, name)


def plot_thresholds(logs: pd.DataFrame, cfg: dict, name="adaptive_thresholds.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for v, g in logs.groupby("variant"):
        axes[0].step(g["window_id"], g["threshold"], where="post", color=COL.get(v), label=v)
        axes[1].plot(g["window_id"], g["flag_rate"], "o-", color=COL.get(v), label=v)
    axes[0].set_title("Decision threshold"); axes[1].set_title("Flag rate (all rows)")
    for a in axes:
        a.set_xlabel("window id"); a.legend(fontsize=8)
    return _save(fig, cfg, name)


def plot_family_recall(fam: pd.DataFrame, cfg: dict, name="adaptive_family_recall.png"):
    t = fam.pivot_table(index="label_family", columns="variant", values="recall")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    t.plot.bar(ax=ax, color=[COL.get(c) for c in t.columns])
    ax.set_ylabel("recall"); ax.set_title("Recall by attack family (later windows)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, cfg, name)


def plot_pr_overlay(df: pd.DataFrame, cfg: dict, name="adaptive_pr_curves.png"):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(6, 5))
    for v, g in df.groupby("variant"):
        pr, rc, _ = precision_recall_curve(g["is_attack"], g["score"])
        ax.plot(rc, pr, color=COL.get(v), label=f"{v} (AP={average_precision_score(g['is_attack'], g['score']):.3f})")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(fontsize=8); ax.set_title("PR curves, later windows")
    return _save(fig, cfg, name)
