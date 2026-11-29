"""Frequent itemsets (FP-Growth / Apriori) -> association rules with support, confidence, lift.

Rule generation is implemented here (not delegated) so that filtering is explicit and testable:

* trivial rules  : antecedent and consequent items from the SAME feature are impossible by
                   construction for a given flow, so they are never generated;
* weak rules     : lift < ``min_lift`` (no more than chance co-occurrence) are removed;
* redundant rules: a rule is dropped if a rule with the same consequent and a strictly smaller
                   antecedent has (almost) the same confidence - the extra items add nothing.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth


def mine_itemsets(tx: pd.DataFrame, min_support: float, max_len: int, algorithm: str = "apriori") -> pd.DataFrame:
    fn = {"fpgrowth": fpgrowth, "apriori": apriori}[algorithm]
    return fn(tx, min_support=min_support, use_colnames=True, max_len=max_len)


def _feature_of(item: str) -> str:
    return item.rsplit("=", 1)[0]


def generate_rules(itemsets: pd.DataFrame, min_confidence: float, single_consequent: bool = True) -> pd.DataFrame:
    support = {frozenset(s): float(v) for s, v in zip(itemsets["itemsets"], itemsets["support"])}
    rows = []
    for items, sup in support.items():
        if len(items) < 2:
            continue
        if len({_feature_of(i) for i in items}) < len(items):     # two bins of one feature -> impossible
            continue
        for r in range(1, len(items)):
            for ante in combinations(sorted(items), r):
                ante = frozenset(ante)
                cons = items - ante
                if single_consequent and len(cons) > 1:   # one item on the right keeps the rule set readable
                    continue
                sa, sc = support.get(ante), support.get(cons)
                if not sa or not sc:
                    continue
                conf = sup / sa
                if conf < min_confidence:
                    continue
                rows.append({
                    "antecedent": " & ".join(sorted(ante)), "consequent": " & ".join(sorted(cons)),
                    "n_antecedent": len(ante), "n_consequent": len(cons),
                    "support": sup, "confidence": conf, "lift": conf / sc,
                    "leverage": sup - sa * sc,
                    "conviction": (1 - sc) / (1 - conf) if conf < 1 else np.inf,
                })
    return pd.DataFrame(rows)


def filter_rules(rules: pd.DataFrame, min_lift: float, epsilon: float = 0.01) -> pd.DataFrame:
    if rules.empty:
        return rules
    r = rules[rules["lift"] >= min_lift].copy()
    keep = np.ones(len(r), dtype=bool)
    ante = [frozenset(a.split(" & ")) for a in r["antecedent"]]
    cons = r["consequent"].tolist()
    conf = r["confidence"].to_numpy()
    by_cons: dict[str, list[int]] = {}
    for i, c in enumerate(cons):
        by_cons.setdefault(c, []).append(i)
    for idxs in by_cons.values():
        for i in idxs:
            for j in idxs:
                if i != j and ante[j] < ante[i] and conf[j] >= conf[i] - epsilon:
                    keep[i] = False
                    break
    return r[keep].sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)


def mine_rules(tx: pd.DataFrame, cfg_rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (all rules before filtering, filtered rules)."""
    itemsets = mine_itemsets(tx, cfg_rules["min_support"], cfg_rules["max_len"], cfg_rules["algorithm"])
    raw = generate_rules(itemsets, cfg_rules["min_confidence"], cfg_rules.get("single_item_consequent", True))
    kept = filter_rules(raw, cfg_rules["min_lift"], cfg_rules.get("redundancy_epsilon", 0.01))
    return raw, kept


def itemset_support(tx: pd.DataFrame, items: list[str]) -> float:
    if not all(i in tx.columns for i in items):
        return 0.0
    return float(tx[items].all(axis=1).mean())


def contrast_rules(rules: pd.DataFrame, tx_all: pd.DataFrame, tx_flagged: pd.DataFrame) -> pd.DataFrame:
    """Compare each rule's itemset support among detector-flagged flows with its support overall.

    ``growth_rate`` > 1 means the combination is over-represented among flagged flows ("emerging
    pattern"). Flags come from an unsupervised detector, not from labels."""
    out = rules.copy()
    sup_all, sup_flag = [], []
    for a, c in zip(out["antecedent"], out["consequent"]):
        items = a.split(" & ") + c.split(" & ")
        sup_all.append(itemset_support(tx_all, items))
        sup_flag.append(itemset_support(tx_flagged, items) if len(tx_flagged) else np.nan)
    out["support_all"], out["support_flagged"] = sup_all, sup_flag
    out["growth_rate"] = out["support_flagged"] / out["support_all"].replace(0, np.nan)
    return out
