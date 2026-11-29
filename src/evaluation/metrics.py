"""Evaluation metrics shared by all members. LABELS ARE USED HERE ONLY, after predictions are fixed."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    n, pos = len(y_true), int(y_true.sum())

    def div(a, b):
        return float(a / b) if b > 0 else np.nan

    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else np.nan
    out = {
        "n": n, "n_attack": pos, "prevalence": div(pos, n), "flagged_rate": div(tp + fp, n),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1, "fpr": div(fp, fp + tn),
        "pr_auc": np.nan, "roc_auc": np.nan,
    }
    if y_score is not None and 0 < pos < n:
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def grouped_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """``df`` needs is_attack, is_anomaly, score. Returns one metrics row per group."""
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        m = binary_metrics(g["is_attack"], g["is_anomaly"], g["score"])
        rows.append({**dict(zip(group_cols, key)), **m})
    return pd.DataFrame(rows)


def per_family_recall(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Recall by attack family (needs ``label_family``). Benign rows are ignored."""
    att = df[df["is_attack"] == 1]
    rows = []
    for key, g in att.groupby(group_cols + ["label_family"], sort=True):
        rows.append({**dict(zip(group_cols + ["label_family"], key)), "n_attack": len(g),
                     "recall": float(g["is_anomaly"].mean())})
    return pd.DataFrame(rows)
