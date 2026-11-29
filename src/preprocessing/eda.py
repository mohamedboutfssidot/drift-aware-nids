"""Exploratory data analysis helpers (plots saved under results/figures)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.config import results_path


def _save(fig, cfg, name):
    path = results_path(cfg, "figures", name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


def plot_class_balance(labels: pd.Series, cfg: dict, name="eda_class_balance.png"):
    counts = labels.value_counts()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("flows (log scale)")
    ax.set_title("Class balance (log scale)")
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    return fig, _save(fig, cfg, name)


def plot_labels_by_day(day_label: pd.DataFrame, cfg: dict, name="eda_labels_by_day.png"):
    """``day_label``: DataFrame with columns day_index and label."""
    ct = pd.crosstab(day_label["day_index"], day_label["label"])
    ct_att = ct.drop(columns=[c for c in ct.columns if c == "BENIGN"], errors="ignore")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ct_att.plot.bar(stacked=True, ax=ax, colormap="tab20")
    ax.set_yscale("symlog")
    ax.set_ylabel("attack flows (symlog)")
    ax.set_xlabel("day index (0 = first capture day)")
    ax.set_title("Attack flows per capture day")
    ax.legend(fontsize=7, ncol=2)
    return fig, _save(fig, cfg, name)


def plot_timeline(meta: pd.DataFrame, is_attack: pd.Series, cfg: dict, name="eda_timeline.png"):
    ts = pd.to_datetime(meta["timestamp"])
    df = pd.DataFrame({"ts": ts.dt.floor("30min"), "attack": is_attack.to_numpy()})
    g = df.groupby(["ts", "attack"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(g.index, g.get(0, 0), width=0.015, color="#7aa6c2", label="benign")
    ax.bar(g.index, g.get(1, 0), width=0.015, bottom=g.get(0, 0), color="#d1495b", label="attack")
    ax.set_yscale("log")
    ax.set_title("Flows per 30 minutes (chronological view)")
    ax.legend()
    return fig, _save(fig, cfg, name)


def plot_feature_distributions(X: pd.DataFrame, cfg: dict, n=12, name="eda_feature_distributions.png"):
    cols = list(X.var().sort_values(ascending=False).index[:n])
    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(X[c].clip(-6, 12), bins=60, color="#3b6ea5")
        ax.set_title(c[:28], fontsize=8)
        ax.set_yscale("log")
    fig.suptitle("Scaled feature distributions (log y, clipped to [-6, 12])")
    return fig, _save(fig, cfg, name)


def plot_correlation(X: pd.DataFrame, cfg: dict, name="eda_correlation.png"):
    corr = X.corr().fillna(0)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels([c[:18] for c in corr.columns], rotation=90, fontsize=5)
    ax.set_yticklabels([c[:18] for c in corr.columns], fontsize=5)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Correlation of retained features")
    return fig, _save(fig, cfg, name)


def class_conditional_summary(X: pd.DataFrame, labels: pd.Series, top=10) -> pd.DataFrame:
    """EDA only: median z-score of each class on the most discriminative features."""
    med = X.groupby(labels.to_numpy()).median()
    spread = med.max() - med.min()
    return med[spread.sort_values(ascending=False).index[:top]].T
