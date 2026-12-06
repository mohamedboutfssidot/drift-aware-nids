"""Stage 3b (Member 3): discretise -> transactions -> FP-Growth/Apriori -> filtered rules."""
from __future__ import annotations

import pandas as pd

from ..common import data_interface as di
from ..common.config import get_logger, results_path, set_seed
from ..common.manifest import write_manifest
from ..clustering.features import select_representative_features
from .discretize import QuantileDiscretizer, to_transactions
from .mining import contrast_rules, itemset_support, mine_rules

log = get_logger("association_rules")


def _flagged_keys(cfg: dict):
    """Row keys flagged by the (label-free) k-NN detector of Member 2, if its predictions exist."""
    path = results_path(cfg, "tables", "anomaly_predictions.csv")
    if not path.exists():
        return None, None
    p = pd.read_csv(path)
    methods = p["method"].unique()
    method = next((m for m in methods if m.startswith("knn_euclidean")), methods[0])
    return p.loc[(p["method"] == method) & (p["is_anomaly"] == 1), "row_key"].to_numpy(), method


def _posthoc(rules: pd.DataFrame, tx: pd.DataFrame, lab: pd.DataFrame, ranking: str, n: int = 50) -> pd.DataFrame:
    """POST-HOC ONLY: attack rate among flows matching each of the first ``n`` rules."""
    base = float(lab["is_attack"].mean())
    rows = []
    for _, row in rules.head(n).iterrows():
        its = row["antecedent"].split(" & ") + row["consequent"].split(" & ")
        m = tx[its].all(axis=1)
        rows.append({"ranking": ranking, "antecedent": row["antecedent"], "consequent": row["consequent"],
                     "lift": row["lift"], "growth_rate": row.get("growth_rate", float("nan")),
                     "n_flows": int(m.sum()),
                     "posthoc_attack_rate": float(lab.loc[m[m].index, "is_attack"].mean()) if m.any() else float("nan"),
                     "baseline_attack_rate": base})
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    r = cfg["association_rules"]
    X, meta = di.load_experiment_data(cfg)
    ref = X[meta["role"].isin(["fit", "calib"])]
    feats, _ = select_representative_features(ref, r["max_features"])
    disc = QuantileDiscretizer(r["n_bins"]).fit(ref[feats])
    items = disc.transform(X[feats])
    tx = to_transactions(items)
    log.info("transactions: %d flows x %d items", *tx.shape)

    bins = pd.DataFrame([{"feature": c, "edges": [round(float(e), 4) for e in disc.edges_[c]], "bins": disc.bin_names(c)} for c in disc.edges_])
    bins.to_csv(results_path(cfg, "tables", "association_discretization.csv"), index=False)

    raw, kept = mine_rules(tx, r)
    log.info("rules: %d generated, %d kept after lift/redundancy filtering", len(raw), len(kept))

    flagged_keys, method = _flagged_keys(cfg)
    emerging = pd.DataFrame()
    if flagged_keys is not None and len(kept):
        tx_flag = tx.loc[tx.index.intersection(flagged_keys)]
        kept = contrast_rules(kept, tx, tx_flag)
        # "emerging" rules: over-represented among detector-flagged flows (label-free criterion)
        emerging = (kept[kept["growth_rate"] >= float(r.get("emerging_growth_min", 1.5))]
                    .sort_values(["growth_rate", "lift"], ascending=False).reset_index(drop=True))
        raw_f, kept_f = mine_rules(tx_flag, r) if len(tx_flag) >= 200 else (pd.DataFrame(), pd.DataFrame())
        if len(kept_f):
            kept_f.head(r["top_rules_exported"]).to_csv(results_path(cfg, "tables", "association_rules_flagged_subset.csv"), index=False)
    top = kept.head(r["top_rules_exported"])
    top.to_csv(results_path(cfg, "tables", "association_rules.csv"), index=False)     # rules are FIXED here
    if flagged_keys is not None:
        emerging.head(r["top_rules_exported"]).to_csv(results_path(cfg, "tables", "association_rules_emerging.csv"), index=False)

    # post-hoc: attack rate among flows matching each exported rule (labels used only now)
    lab = di.load_labels(cfg, row_keys=tx.index)
    post = _posthoc(top, tx, lab, "lift")
    if len(emerging):
        post = pd.concat([post, _posthoc(emerging, tx, lab, "growth_rate")], ignore_index=True)
    post.to_csv(results_path(cfg, "tables", "association_rules_posthoc.csv"), index=False)
    write_manifest(cfg, "association_rules", {**r, "features": feats, "n_transactions": len(tx), "n_items": tx.shape[1],
                                              "n_rules_raw": len(raw), "n_rules_kept": len(kept), "n_rules_emerging": len(emerging), "flag_source": method})
    return {"features": feats, "transactions": tx, "raw_rules": raw, "rules": top, "emerging": emerging, "discretization": bins, "posthoc": post}