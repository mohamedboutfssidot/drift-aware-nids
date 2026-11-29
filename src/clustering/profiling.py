"""Cluster profiling from measured evidence (feature summaries) + post-hoc label comparison.

``profile_clusters`` is label-free. ``posthoc_label_comparison`` uses labels and must only be
called once cluster assignments are fixed and exported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def profile_clusters(X: pd.DataFrame, labels: np.ndarray, window_names: pd.Series, algorithm: str, top_n: int = 4) -> pd.DataFrame:
    """One row per cluster (noise = -1 reported separately): size, window mix, mean z-score per feature
    and the features that deviate most from the global mean."""
    glob_mean, glob_std = X.mean(), X.std().replace(0, 1.0)
    rows = []
    s_lab = pd.Series(labels, index=X.index)
    for cid in sorted(set(labels)):
        m = (s_lab == cid).to_numpy()
        Xi = X[m]
        z = (Xi.mean() - glob_mean) / glob_std
        top = z.reindex(z.abs().sort_values(ascending=False).index[:top_n])
        wmix = window_names[m].value_counts(normalize=True)
        row = {"algorithm": algorithm, "cluster_id": int(cid), "is_noise": int(cid == -1), "size": int(m.sum()),
               "share": float(m.mean()),
               "top_features": "; ".join(f"{f} ({v:+.2f})" for f, v in top.items())}
        for w in ["early", "middle", "later"]:
            row[f"share_in_{w}"] = float(wmix.get(w, 0.0))
        for f, v in z.items():
            row[f"z__{f}"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def posthoc_label_comparison(assign: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """POST-HOC ONLY. ``assign`` has row_key, cluster_id; ``labels`` is indexed by row_key with
    is_attack / label_family. Returns per-cluster attack composition and global agreement scores."""
    df = assign.join(labels[["is_attack", "label_family"]], on="row_key")
    rows = []
    for cid, g in df.groupby("cluster_id"):
        fam = g["label_family"].value_counts()
        rows.append({"cluster_id": int(cid), "size": len(g), "attack_share": float(g["is_attack"].mean()),
                     "dominant_family": fam.index[0], "dominant_family_share": float(fam.iloc[0] / len(g))})
    per_cluster = pd.DataFrame(rows)
    non_noise = df[df["cluster_id"] != -1]
    noise = df[df["cluster_id"] == -1]
    summary = {
        "attack_rate_overall": float(df["is_attack"].mean()),
        "attack_rate_in_noise": float(noise["is_attack"].mean()) if len(noise) else np.nan,
        "attack_rate_in_clusters": float(non_noise["is_attack"].mean()) if len(non_noise) else np.nan,
        "noise_share": float(len(noise) / len(df)),
        "recall_of_attacks_by_noise": float(noise["is_attack"].sum() / max(df["is_attack"].sum(), 1)),
        "weighted_purity": float((per_cluster["size"] * np.maximum(per_cluster["attack_share"], 1 - per_cluster["attack_share"])).sum() / len(df)),
        "nmi_family": float(normalized_mutual_info_score(df["label_family"], df["cluster_id"])),
        "ari_family": float(adjusted_rand_score(df["label_family"], df["cluster_id"])),
    }
    return per_cluster, summary
