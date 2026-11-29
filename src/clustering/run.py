"""Stage 3a (Member 3): feature subset, DBSCAN, AGNES, cluster profiles, post-hoc comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import data_interface as di
from ..common import schemas
from ..common.config import get_logger, results_path, rng_for, set_seed
from ..common.manifest import write_manifest
from .agnes import choose, compare_linkages, plot_dendrogram
from .dbscan import default_min_samples, k_distance_curve, knee_point, run_dbscan, sensitivity_grid, summarize
from .features import select_representative_features
from .profiling import posthoc_label_comparison, profile_clusters

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = get_logger("clustering")


def clustering_sample(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame, per_window: int, salt: str) -> pd.Index:
    """Window-stratified, seeded, label-free subsample of the experiment rows."""
    keys = []
    for wid, g in meta.groupby("window_id"):
        rng = rng_for(cfg, salt, int(wid))
        idx = g.index.to_numpy()
        keys.append(idx if len(idx) <= per_window else np.sort(rng.choice(idx, per_window, replace=False)))
    return pd.Index(np.concatenate(keys))


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    c = cfg["clustering"]
    X_all, meta = di.load_experiment_data(cfg)

    # 1) feature subset (reference window only)
    ref = X_all[meta["role"].isin(["fit", "calib"])]
    feats, groups = select_representative_features(ref, c["max_features"])
    groups.to_csv(results_path(cfg, "tables", "clustering_feature_groups.csv"), index=False)
    log.info("clustering features (%d): %s", len(feats), feats)

    # 2) DBSCAN on a window-stratified sample
    keys = clustering_sample(cfg, X_all, meta, c["sample_per_window"], "dbscan_sample")
    Xs = X_all.loc[keys, feats]
    A = Xs.to_numpy()
    db = c["dbscan"]
    ms = default_min_samples(len(feats), db["min_samples"])
    curve = k_distance_curve(A, ms, db["metric"])
    knee_i, eps = knee_point(curve)
    pd.DataFrame({"rank": np.arange(len(curve)), "k_distance": curve}).to_csv(results_path(cfg, "tables", "dbscan_kdistance.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve); ax.axhline(eps, color="r", ls="--", label=f"elbow eps={eps:.2f}")
    ax.set_xlabel("points sorted by k-distance"); ax.set_ylabel(f"distance to {ms}-th neighbour"); ax.legend(); ax.set_title("DBSCAN k-distance diagnostic")
    fig.tight_layout(); fig.savefig(results_path(cfg, "figures", "dbscan_kdistance.png"), dpi=130); plt.close(fig)

    n_sens = int(c.get("sensitivity_sample_size", 6000))
    A_sens = A if len(A) <= n_sens else A[np.sort(rng_for(cfg, "dbscan_sensitivity").choice(len(A), n_sens, replace=False))]
    sens = sensitivity_grid(A_sens, [eps * f for f in db["eps_grid_factors"]], sorted(set(db["min_samples_grid"] + [ms])), db["metric"])
    sens.to_csv(results_path(cfg, "metrics", "dbscan_sensitivity.csv"), index=False)
    lab_db = run_dbscan(A, eps, ms, db["metric"])
    sm = summarize(lab_db)
    log.info("DBSCAN eps=%.3f min_samples=%d -> %s", eps, ms, sm)
    assign_db = pd.DataFrame({"row_key": Xs.index.to_numpy(), "algorithm": "dbscan", "cluster_id": lab_db, "is_noise": (lab_db == -1).astype(int)})

    # 3) AGNES on a smaller sample
    ak = clustering_sample(cfg, X_all, meta, max(20, c["agnes"]["sample_size"] // meta["window_id"].nunique()), "agnes_sample")
    Xa = X_all.loc[ak, feats]
    table, Zs = compare_linkages(Xa.to_numpy(), c["agnes"]["linkages"], c["agnes"]["k_range"])
    table.to_csv(results_path(cfg, "metrics", "agnes_linkage_comparison.csv"), index=False)
    best = choose(table, c['agnes'].get('max_largest_cluster_share', 0.90))
    from scipy.cluster.hierarchy import fcluster
    lab_ag = fcluster(Zs[best["linkage"]], t=int(best["k"]), criterion="maxclust") - 1
    plot_dendrogram(Zs[best["linkage"]], results_path(cfg, "figures", "agnes_dendrogram.png"),
                    title=f"AGNES - {best['linkage']} linkage (truncated), k={int(best['k'])}")
    log.info("AGNES best: %s k=%d silhouette=%.3f", best["linkage"], best["k"], best["silhouette"])
    assign_ag = pd.DataFrame({"row_key": Xa.index.to_numpy(), "algorithm": "agnes", "cluster_id": lab_ag, "is_noise": 0})

    # 4) exports + profiles (label-free) -> assignments are FIXED here
    assign = pd.concat([assign_db, assign_ag], ignore_index=True)
    schemas.validate(assign, schemas.CLUSTER_ASSIGNMENT_SCHEMA, "cluster_assignments")
    assign.to_csv(results_path(cfg, "tables", "cluster_assignments.csv"), index=False)
    prof = pd.concat([
        profile_clusters(Xs, lab_db, meta.loc[Xs.index, "window_name"], "dbscan"),
        profile_clusters(Xa, lab_ag, meta.loc[Xa.index, "window_name"], "agnes"),
    ], ignore_index=True)
    prof.to_csv(results_path(cfg, "tables", "cluster_profiles.csv"), index=False)

    # 5) post-hoc label comparison (after outputs are fixed)
    lab = di.load_labels(cfg, row_keys=assign["row_key"].unique())
    post_rows, post_sum = [], []
    for algo, g in assign.groupby("algorithm"):
        pc, s = posthoc_label_comparison(g[["row_key", "cluster_id"]], lab)
        pc.insert(0, "algorithm", algo); post_rows.append(pc)
        post_sum.append({"algorithm": algo, **s})
    pd.concat(post_rows).to_csv(results_path(cfg, "tables", "cluster_posthoc_labels.csv"), index=False)
    pd.DataFrame(post_sum).to_csv(results_path(cfg, "metrics", "cluster_posthoc_summary.csv"), index=False)

    params = {"features": feats, "dbscan": {"eps": eps, "min_samples": ms, "metric": db["metric"], **sm},
              "agnes": {"linkage": best["linkage"], "k": int(best["k"]), "silhouette": float(best["silhouette"]), "n_sample": len(Xa)},
              "dbscan_sample_size": len(Xs)}
    write_manifest(cfg, "clustering", params)
    return {"features": feats, "eps": eps, "min_samples": ms, "dbscan_summary": sm, "sensitivity": sens, "agnes_table": table,
            "agnes_best": best, "assignments": assign, "profiles": prof, "posthoc_summary": pd.DataFrame(post_sum)}
