"""Algorithm and parameter comparison for the clustering part (Member 3).

Why this module exists: a choice of algorithm / parameter must be *justified*, not just stated.
We therefore run several algorithms on the SAME sample, with several parameter values each, and
select with a rule that is declared in advance and uses NO label:

  a configuration is *valid* if  n_clusters >= 2,  largest cluster < max_largest_cluster_share of the
  sample (no "one giant cluster" artefact) and noise share <= max_noise_share;
  among valid configurations the best one has the highest *covered silhouette* = silhouette x (1 - noise share).
  The silhouette alone is computed on non-noise points, so it can always be raised by declaring more points noise
  (smaller eps): the coverage factor removes that incentive.

Labels are used only AFTER the selection, to describe what each selected clustering found
(NMI / ARI against attack families, purity against its trivial baseline).

Algorithms: k-means, Gaussian mixture (diagonal), AGNES (ward / average / complete / single),
DBSCAN (eps x min_samples grid around the k-distance elbow) and HDBSCAN.
Everything is also repeated for several sizes of the representative feature subset.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture

from ..common import data_interface as di
from ..common.config import get_logger, results_path, rng_for, set_seed
from .dbscan import default_min_samples, k_distance_curve, knee_point
from .features import select_representative_features
from .run import clustering_sample

log = get_logger("clustering.compare")


def fit_predict(algo: str, p: dict, X: np.ndarray, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if algo == "kmeans":
            return KMeans(n_clusters=p["k"], n_init=10, random_state=seed).fit_predict(X)
        if algo == "gmm":
            return GaussianMixture(n_components=p["k"], covariance_type="diag", reg_covar=1e-3, random_state=seed).fit(X).predict(X)
        if algo == "agnes":
            return AgglomerativeClustering(n_clusters=p["k"], linkage=p["linkage"]).fit_predict(X)
        if algo == "dbscan":
            return DBSCAN(eps=p["eps"], min_samples=p["min_samples"]).fit_predict(X)
        if algo == "hdbscan":
            return HDBSCAN(min_cluster_size=p["min_cluster_size"]).fit_predict(X)
    raise ValueError(algo)


def internal_metrics(X: np.ndarray, lab: np.ndarray) -> dict:
    noise = lab == -1
    ok = ~noise
    ids = lab[ok]
    sizes = pd.Series(ids).value_counts() if len(ids) else pd.Series(dtype=int)
    out = {"n_clusters": int(sizes.size), "noise_share": float(noise.mean()),
           "largest_cluster_share": float(sizes.iloc[0] / len(lab)) if sizes.size else 0.0,
           "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    if sizes.size >= 2 and ok.sum() > sizes.size:
        Xo = X[ok]
        out["silhouette"] = float(silhouette_score(Xo, ids))
        out["davies_bouldin"] = float(davies_bouldin_score(Xo, ids))        # lower is better
        out["calinski_harabasz"] = float(calinski_harabasz_score(Xo, ids))  # higher is better
    return out


def candidate_grid(cfg: dict, X: np.ndarray, n_features: int) -> list[tuple[str, dict]]:
    c = cfg["clustering"]
    k_lo, k_hi = (int(v) for v in c["agnes"]["k_range"])
    ks = list(range(k_lo, k_hi + 1))
    ms0 = default_min_samples(n_features, c["dbscan"].get("min_samples"))
    _, eps0 = knee_point(k_distance_curve(X, ms0, c["dbscan"]["metric"]))
    grid: list[tuple[str, dict]] = []
    grid += [("kmeans", {"k": k}) for k in ks]
    grid += [("gmm", {"k": k}) for k in ks if k <= 12]
    grid += [("agnes", {"k": k, "linkage": lk}) for lk in c["agnes"]["linkages"] for k in ks]
    for ms in sorted(set(c["dbscan"]["min_samples_grid"] + [ms0])):
        for f in c["dbscan"]["eps_grid_factors"]:
            grid.append(("dbscan", {"eps": float(eps0 * f), "min_samples": int(ms), "eps_factor": float(f)}))
    grid += [("hdbscan", {"min_cluster_size": m}) for m in (20, 50, 100)]
    return grid


def _label(algo: str, p: dict) -> str:
    return ", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in p.items())


def stability(algo: str, p: dict, X: np.ndarray, seed: int, n_rep: int = 5, frac: float = 0.8) -> float:
    """Mean ARI between clusterings fitted on two different random 80% subsamples (compared on their overlap)."""
    rng = np.random.default_rng(seed)
    n, m = len(X), int(frac * len(X))
    scores = []
    for _ in range(n_rep):
        a, b = np.sort(rng.choice(n, m, replace=False)), np.sort(rng.choice(n, m, replace=False))
        try:
            la, lb = fit_predict(algo, p, X[a], seed), fit_predict(algo, p, X[b], seed)
        except (ValueError, np.linalg.LinAlgError):
            continue
        common, ia, ib = np.intersect1d(a, b, return_indices=True)
        scores.append(adjusted_rand_score(la[ia], lb[ib]))
    return float(np.mean(scores)) if scores else float("nan")


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    seed = int(cfg["project"]["seed"])
    c = cfg["clustering"]
    cc = cfg.get("compare", {})
    n_feat_grid = list(cc.get("n_features_grid", [10, 15, 20]))
    max_share = float(c["agnes"].get("max_largest_cluster_share", 0.90))
    max_noise = float(cc.get("max_noise_share", 0.30))

    X_all, meta = di.load_experiment_data(cfg)
    ref = X_all[meta["role"].isin(["fit", "calib"])]
    per_window = max(20, int(c["agnes"]["sample_size"]) // meta["window_id"].nunique())
    keys = clustering_sample(cfg, X_all, meta, per_window, "compare_sample")      # SAME sample for every algorithm
    log.info("comparison sample: %d flows", len(keys))

    rows, store = [], {}
    for nf in n_feat_grid:
        feats, _ = select_representative_features(ref, nf)
        X = X_all.loc[keys, feats].to_numpy()
        grid = candidate_grid(cfg, X, len(feats))
        log.info("n_features=%d: %d configurations", len(feats), len(grid))
        for algo, p in grid:
            t0 = time.perf_counter()
            try:
                lab = fit_predict(algo, p, X, seed)
            except (ValueError, np.linalg.LinAlgError) as exc:      # e.g. collapsed components on duplicated flows
                log.warning("%s %s failed: %s", algo, _label(algo, p), str(exc)[:80])
                continue
            rows.append({"n_features": len(feats), "algorithm": algo, "params": _label(algo, p),
                         "seconds": time.perf_counter() - t0, **internal_metrics(X, lab)})
            store[(len(feats), algo, _label(algo, p))] = (p, lab)
    grid_df = pd.DataFrame(rows)
    grid_df["valid"] = ((grid_df["n_clusters"] >= 2) & (grid_df["largest_cluster_share"] < max_share)
                        & (grid_df["noise_share"] <= max_noise) & grid_df["silhouette"].notna())
    grid_df["covered_silhouette"] = grid_df["silhouette"] * (1.0 - grid_df["noise_share"])
    grid_df.to_csv(results_path(cfg, "metrics", "clustering_algorithm_grid.csv"), index=False)

    # ---- selection: label-free, best valid configuration per (algorithm, n_features) -----------------------
    sel_rows = []
    for (nf, algo), g in grid_df.groupby(["n_features", "algorithm"]):
        ok = g[g["valid"]]
        if ok.empty:
            sel_rows.append({"n_features": nf, "algorithm": algo, "params": "(no valid configuration)", "n_valid": 0})
            continue
        best = ok.sort_values("covered_silhouette", ascending=False).iloc[0]
        feats, _ = select_representative_features(ref, nf)
        X = X_all.loc[keys, feats].to_numpy()
        p, lab = store[(nf, algo, best["params"])]
        sel_rows.append({**best.drop(labels=["valid"]).to_dict(), "n_valid": int(len(ok)), "n_tested": int(len(g)),
                         "stability_ari": stability(algo, p, X, seed)})
    sel = pd.DataFrame(sel_rows)

    # ---- post-hoc description with labels (never used to choose anything above) ----------------------------
    lab_df = di.load_labels(cfg, row_keys=keys)
    fam = lab_df.loc[keys, "label_family"].to_numpy()
    atk = lab_df.loc[keys, "is_attack"].to_numpy().astype(float)
    base = float(atk.mean())
    post = []
    for _, r in sel.iterrows():
        key = (int(r["n_features"]), r["algorithm"], r["params"])
        if key not in store:
            post.append({})
            continue
        lab = store[key][1]
        cl = pd.DataFrame({"c": lab, "a": atk})
        per = cl.groupby("c")["a"].agg(["size", "mean"])
        purity = float((per["size"] * np.maximum(per["mean"], 1 - per["mean"])).sum() / len(cl))
        noise = lab == -1
        post.append({"posthoc_nmi_family": float(normalized_mutual_info_score(fam, lab)),
                     "posthoc_ari_family": float(adjusted_rand_score(fam, lab)),
                     "posthoc_weighted_purity": purity, "posthoc_purity_baseline": max(base, 1 - base),
                     "posthoc_attack_rate_in_noise": float(atk[noise].mean()) if noise.any() else np.nan})
    sel = pd.concat([sel.reset_index(drop=True), pd.DataFrame(post)], axis=1)
    sel.to_csv(results_path(cfg, "metrics", "clustering_algorithm_selection.csv"), index=False)

    _plot(cfg, grid_df, sel, n_feat_grid)
    log.info("best valid configuration per algorithm (label-free):\n%s",
             sel[sel["n_features"] == sel["n_features"].iloc[0]][["algorithm", "params", "silhouette", "noise_share", "covered_silhouette", "n_clusters", "stability_ari"]].to_string(index=False))
    return {"grid": grid_df, "selection": sel}


def _plot(cfg: dict, grid: pd.DataFrame, sel: pd.DataFrame, n_feat_grid: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nf0 = sorted(grid["n_features"].unique())[len(grid["n_features"].unique()) // 2]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    g = grid[(grid["n_features"] == nf0) & grid["valid"]]
    for name, sub in [("kmeans", g[g.algorithm == "kmeans"]), ("gmm", g[g.algorithm == "gmm"]),
                      ("agnes ward", g[(g.algorithm == "agnes") & g.params.str.contains("ward")]),
                      ("agnes average", g[(g.algorithm == "agnes") & g.params.str.contains("average")])]:
        if len(sub):
            ax[0].plot(sub["n_clusters"], sub["silhouette"], marker="o", ms=3, label=name)
    ax[0].set_xlabel("number of clusters"); ax[0].set_ylabel("silhouette (valid configurations only)")
    ax[0].set_title(f"Silhouette vs number of clusters ({nf0} features)"); ax[0].legend()
    s = sel[(sel["n_features"] == nf0) & sel["silhouette"].notna()].sort_values("silhouette")
    ax[1].barh(s["algorithm"], s["silhouette"])
    for i, (v, k) in enumerate(zip(s["silhouette"], s["n_clusters"])):
        ax[1].text(v, i, f" {v:.2f} ({int(k)} cl.)", va="center", fontsize=8)
    ax[1].set_xlabel("silhouette of the best valid configuration"); ax[1].set_title("Best valid configuration per algorithm")
    fig.tight_layout(); fig.savefig(results_path(cfg, "figures", "clustering_algorithm_comparison.png"), dpi=130); plt.close(fig)