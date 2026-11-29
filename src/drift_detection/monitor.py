"""Window-by-window feature drift monitoring against a fixed reference window (no labels)."""
from __future__ import annotations

import pandas as pd

from .indicators import feature_drift_table


def window_summary(table: pd.DataFrame, d: dict) -> dict:
    """Aggregate per-feature indicators of one window and assign a status.

    status = 'drift'   if share of features with PSI >= psi_major is >= trigger_feature_share
             'warning' if that share is >= warn_feature_share
             'stable'  otherwise
    """
    share_major = float((table["psi"] >= d["psi_major"]).mean())
    status = "drift" if share_major >= d["trigger_feature_share"] else "warning" if share_major >= d["warn_feature_share"] else "stable"
    top = table.sort_values("psi", ascending=False).head(3)
    return {
        "mean_psi": float(table["psi"].mean()), "max_psi": float(table["psi"].max()),
        "share_psi_warn": float((table["psi"] >= d["psi_warn"]).mean()), "share_psi_major": share_major,
        "share_ks_material": float((table["ks_stat"] >= d["ks_effect"]).mean()),
        "mean_js": float(table["js_divergence"].mean()), "share_js_major": float((table["js_divergence"] >= d["js_major"]).mean()),
        "status": status, "top_features": "; ".join(f"{f} ({v:.2f})" for f, v in zip(top["feature"], top["psi"])),
    }


def confirm(statuses: list[str], persistence: int) -> list[bool]:
    """Drift is confirmed when ``persistence`` consecutive windows are in 'drift' status."""
    out, run = [], 0
    for s in statuses:
        run = run + 1 if s == "drift" else 0
        out.append(run >= persistence)
    return out


def monitor_windows(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-feature long table, per-window summary) for all non-reference windows."""
    d = cfg["drift"]
    ref_ids = set(cfg["windows"]["reference_window_ids"])
    ref = X[meta["window_id"].isin(ref_ids)]
    longs, sums = [], []
    for wid, g in meta[~meta["window_id"].isin(ref_ids)].groupby("window_id", sort=True):
        t = feature_drift_table(ref, X.loc[g.index], d["n_bins"])
        t.insert(0, "window_id", int(wid)); t.insert(1, "window_name", g["window_name"].iloc[0])
        longs.append(t)
        sums.append({"window_id": int(wid), "window_name": g["window_name"].iloc[0], "n": len(g), **window_summary(t, d)})
    summary = pd.DataFrame(sums)
    summary["confirmed_drift"] = confirm(summary["status"].tolist(), d["persistence"])
    return pd.concat(longs, ignore_index=True), summary
