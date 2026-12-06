"""Parameter sensitivity and algorithm equivalence for the association rules (Member 3).

Question answered: "does the conclusion depend on the thresholds I picked?"

* Apriori vs FP-Growth are both EXACT algorithms: they must return the same frequent itemsets, so the
  choice between them is only about speed. We check this equality and time both.
* Thresholds (number of bins, min_support, min_confidence, min_lift, max_len) are varied around the
  defaults. For every setting we report how many rules are kept, how many are "emerging"
  (more frequent among detector-flagged flows, label-free) and - AFTER the rules are fixed - the share of
  attack flows among the flows each rule covers, compared with the overall attack rate.

Itemsets are mined once per (bins, support) and reused for the other thresholds (confidence / lift /
max_len only filter), so the full grid stays cheap.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..clustering.features import select_representative_features
from ..common import data_interface as di
from ..common.config import get_logger, results_path, rng_for, set_seed
from .discretize import QuantileDiscretizer, to_transactions
from .mining import filter_rules, generate_rules, mine_itemsets
from .run import _flagged_keys

log = get_logger("association_rules.sensitivity")


def _canon(itemsets: pd.DataFrame) -> set:
    return {(frozenset(s), round(float(v), 9)) for s, v in zip(itemsets["itemsets"], itemsets["support"])}


def algorithm_equivalence(cfg: dict, tx: pd.DataFrame, n_rows: int = 2000) -> pd.DataFrame:
    r = cfg["association_rules"]
    sub = tx.iloc[np.random.default_rng(cfg["project"]["seed"]).choice(len(tx), min(n_rows, len(tx)), replace=False)]
    out, sets = [], {}
    for algo in ("apriori", "fpgrowth"):
        t0 = time.perf_counter()
        its = mine_itemsets(sub, r["min_support"], r["max_len"], algo)
        out.append({"algorithm": algo, "n_rows": len(sub), "n_itemsets": len(its), "seconds": time.perf_counter() - t0})
        sets[algo] = _canon(its)
    same = sets["apriori"] == sets["fpgrowth"]
    for o in out:
        o["same_itemsets_as_apriori"] = bool(same)
    return pd.DataFrame(out)


def _flag_matrix(tx: pd.DataFrame, flagged_keys) -> pd.DataFrame:
    return tx.loc[tx.index.intersection(flagged_keys)]


def _posthoc_rate(tx_np: np.ndarray, col_pos: dict, atk: np.ndarray, rules: pd.DataFrame, n: int = 50) -> float:
    rates = []
    for _, row in rules.head(n).iterrows():
        idx = [col_pos[i] for i in row["antecedent"].split(" & ") + row["consequent"].split(" & ")]
        m = tx_np[:, idx].all(axis=1)
        if m.any():
            rates.append(float(atk[m].mean()))
    return float(np.mean(rates)) if rates else np.nan


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    r = cfg["association_rules"]
    sc = cfg.get("compare", {})
    bins_grid = list(sc.get("rules_bins_grid", [3, 5]))
    support_grid = list(sc.get("rules_support_grid", [0.02, 0.05, 0.10]))
    conf_grid = list(sc.get("rules_confidence_grid", [0.60, 0.70, 0.80]))
    lift_grid = list(sc.get("rules_lift_grid", [1.2, 1.5]))
    len_grid = list(sc.get("rules_max_len_grid", [2, 3, 4]))
    growth_min = float(r.get("emerging_growth_min", 1.5))
    n_rows = int(sc.get("rules_sample_rows", 50000))

    X, meta = di.load_experiment_data(cfg)
    ref = X[meta["role"].isin(["fit", "calib"])]
    feats, _ = select_representative_features(ref, r["max_features"])
    keys = X.index
    if len(keys) > n_rows:
        keys = pd.Index(np.sort(rng_for(cfg, "rules_sensitivity").choice(keys.to_numpy(), n_rows, replace=False)))
    Xs = X.loc[keys, feats]
    flagged, method = _flagged_keys(cfg)
    lab = di.load_labels(cfg, row_keys=keys)
    atk = lab.loc[keys, "is_attack"].to_numpy().astype(float)
    base = float(atk.mean())
    log.info("sensitivity sample: %d flows, flag source: %s, attack base rate %.3f", len(keys), method, base)

    rows, eq_done = [], None
    for nb in bins_grid:
        disc = QuantileDiscretizer(nb).fit(ref[feats])
        tx = to_transactions(disc.transform(Xs))
        tx_np, col_pos = tx.to_numpy(), {c: i for i, c in enumerate(tx.columns)}
        flag_np = _flag_matrix(tx, flagged).to_numpy() if flagged is not None else np.empty((0, tx.shape[1]), dtype=bool)
        if eq_done is None:
            eq_done = algorithm_equivalence(cfg, to_transactions(QuantileDiscretizer(r["n_bins"]).fit(ref[feats]).transform(Xs)))
        for sup in support_grid:
            t0 = time.perf_counter()
            its = mine_itemsets(tx, sup, max(len_grid), r["algorithm"])
            t_mine = time.perf_counter() - t0
            its = its.assign(_len=its["itemsets"].map(len))
            for L in len_grid:
                sub = its[its["_len"] <= L].drop(columns="_len")
                base_rules = generate_rules(sub, min(conf_grid), r.get("single_item_consequent", True))
                if base_rules.empty:
                    continue
                for cf in conf_grid:
                    rc = base_rules[base_rules["confidence"] >= cf]
                    for lf in lift_grid:
                        kept = filter_rules(rc, lf, r.get("redundancy_epsilon", 0.01))
                        row = {"n_bins": nb, "min_support": sup, "min_confidence": cf, "min_lift": lf, "max_len": L,
                               "is_default": bool(nb == r["n_bins"] and sup == r["min_support"] and cf == r["min_confidence"]
                                                  and lf == r["min_lift"] and L == r["max_len"]),
                               "n_items": int(tx.shape[1]), "n_itemsets": int(len(sub)), "n_rules": int(len(kept)),
                               "mining_seconds": t_mine}
                        if len(kept) and len(flag_np):
                            sf = np.array([flag_np[:, [col_pos[i] for i in (a + " & " + c).split(" & ")]].all(axis=1).mean()
                                           for a, c in zip(kept["antecedent"], kept["consequent"])])
                            kept = kept.assign(support_flagged=sf, growth_rate=sf / kept["support"].to_numpy())
                            emerging = kept[kept["growth_rate"] >= growth_min].sort_values(["growth_rate", "lift"], ascending=False)
                            by_lift = kept.sort_values("lift", ascending=False)
                            row.update({"n_emerging": int(len(emerging)),
                                        "mean_lift_top50": float(by_lift["lift"].head(50).mean()),
                                        # post-hoc (labels used only now, rules already fixed):
                                        "posthoc_attack_rate_by_lift": _posthoc_rate(tx_np, col_pos, atk, by_lift),
                                        "posthoc_attack_rate_emerging": _posthoc_rate(tx_np, col_pos, atk, emerging)})
                            row["baseline_attack_rate"] = base
                            row["enrichment_emerging"] = row["posthoc_attack_rate_emerging"] / base if base > 0 else np.nan
                        rows.append(row)
        log.info("bins=%d done (%d settings so far)", nb, len(rows))

    out = pd.DataFrame(rows)
    out.to_csv(results_path(cfg, "metrics", "rules_parameter_sensitivity.csv"), index=False)
    eq_done.to_csv(results_path(cfg, "metrics", "rules_algorithm_equivalence.csv"), index=False)
    if "enrichment_emerging" in out.columns and out["enrichment_emerging"].notna().any():
        e = out["enrichment_emerging"].dropna()
        log.info("emerging-rule enrichment over %d settings: min %.2f, median %.2f, max %.2f (1.0 = no better than chance); "
                 "share of settings > 1: %.0f%%", len(e), e.min(), e.median(), e.max(), 100 * (e > 1).mean())
    log.info("algorithm equivalence:\n%s", eq_done.to_string(index=False))
    return {"sensitivity": out, "equivalence": eq_done}