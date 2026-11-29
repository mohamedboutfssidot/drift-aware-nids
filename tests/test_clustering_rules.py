import numpy as np
import pandas as pd

from src.association_rules.discretize import QuantileDiscretizer, to_transactions
from src.association_rules.mining import filter_rules, generate_rules, mine_itemsets, mine_rules
from src.clustering.agnes import choose, compare_linkages
from src.clustering.dbscan import default_min_samples, k_distance_curve, knee_point, run_dbscan
from src.clustering.features import select_representative_features


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal([0, 0], 0.3, (200, 2))
    b = rng.normal([6, 6], 0.3, (200, 2))
    noise = rng.uniform(-3, 9, (10, 2))
    return np.vstack([a, b, noise])


def test_dbscan_finds_two_clusters():
    X = _blobs()
    lab = run_dbscan(X, eps=0.5, min_samples=8)
    assert len(set(lab) - {-1}) == 2
    assert (lab == -1).sum() >= 3


def test_default_min_samples_rule():
    assert default_min_samples(15) == 30 and default_min_samples(2) == 4 and default_min_samples(15, 12) == 12


def test_kdistance_knee_is_sensible():
    curve = k_distance_curve(_blobs(), 8)
    assert (np.diff(curve) >= 0).all()
    i, v = knee_point(curve)
    assert 0 < i < len(curve) - 1 and curve[0] <= v <= curve[-1]


def test_agnes_recovers_two_clusters():
    X = _blobs()[:400]
    table, Zs = compare_linkages(X, ["ward", "average"], [2, 5])
    best = choose(table)
    assert int(best["k"]) == 2 and best["silhouette"] > 0.8


def test_feature_selection_picks_one_per_correlated_group():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 3))
    X = pd.DataFrame({"a": base[:, 0], "a2": base[:, 0] + rng.normal(0, 0.01, 500), "b": base[:, 1], "b2": base[:, 1] * 2, "c": base[:, 2]})
    feats, groups = select_representative_features(X, 3)
    assert len(feats) == 3
    assert not ({"a", "a2"} <= set(feats)) and not ({"b", "b2"} <= set(feats))


def test_discretizer_fitted_on_reference_applies_unchanged():
    ref = pd.DataFrame({"x": np.arange(300, dtype=float)})
    d = QuantileDiscretizer(3).fit(ref)
    items = d.transform(pd.DataFrame({"x": [0.0, 150.0, 299.0, 1000.0, -5.0]}))["x"].tolist()
    assert items == ["x=low", "x=mid", "x=high", "x=high", "x=low"]


def test_binary_flag_not_collapsed():
    ref = pd.DataFrame({"flag": np.r_[np.zeros(700), np.ones(300)]})
    d = QuantileDiscretizer(3).fit(ref)
    out = d.transform(pd.DataFrame({"flag": [0.0, 1.0]}))["flag"].tolist()
    assert out[0] != out[1]


def _tx():
    # f1 -> f2 strongly associated; f3 EXACTLY independent of both (full cross design)
    base = [(1, 1)] * 600 + [(0, 1)] * 200 + [(0, 0)] * 1200
    rows = [(a, b, c) for (a, b) in base for c in (0, 1)]
    return pd.DataFrame(rows, columns=["f1=hi", "f2=hi", "f3=hi"]).astype(bool)


def test_rule_metrics_exact():
    tx = pd.DataFrame({"f1=hi": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], "f2=hi": [1, 1, 0, 1, 0, 0, 0, 0, 0, 0]}).astype(bool)
    its = mine_itemsets(tx, 0.1, 2)
    rules = generate_rules(its, 0.0)
    r = rules[(rules.antecedent == "f1=hi") & (rules.consequent == "f2=hi")].iloc[0]
    assert np.isclose(r.support, 0.2) and np.isclose(r.confidence, 2 / 3) and np.isclose(r.lift, (2 / 3) / 0.3)


def test_filtering_removes_lift_below_one_and_redundant():
    tx = _tx()
    cfg_r = {"min_support": 0.05, "min_confidence": 0.5, "min_lift": 1.2, "max_len": 3, "algorithm": "fpgrowth", "redundancy_epsilon": 0.01}
    raw, kept = mine_rules(tx, cfg_r)
    assert len(kept) <= len(raw) and (kept["lift"] >= 1.2).all()
    assert not kept["antecedent"].str.contains("f3=hi").any() and not kept["consequent"].str.contains("f3=hi").any()
    # no kept rule has a strict-subset antecedent with ~same confidence and the same consequent
    for _, r in kept.iterrows():
        sub = kept[(kept.consequent == r.consequent) & (kept.antecedent != r.antecedent)]
        for _, s in sub.iterrows():
            if set(s.antecedent.split(" & ")) < set(r.antecedent.split(" & ")):
                assert s.confidence < r.confidence - 0.01


def test_fpgrowth_equals_apriori():
    tx = _tx()
    a = mine_itemsets(tx, 0.05, 3, "apriori")
    f = mine_itemsets(tx, 0.05, 3, "fpgrowth")
    sa = {frozenset(s): round(v, 6) for s, v in zip(a["itemsets"], a["support"])}
    sf = {frozenset(s): round(v, 6) for s, v in zip(f["itemsets"], f["support"])}
    assert sa == sf


def test_no_same_feature_rules():
    tx = pd.DataFrame({"x=low": [1, 0, 1, 0] * 50, "x=high": [0, 1, 0, 1] * 50, "y=a": [1, 0, 1, 0] * 50}).astype(bool)
    its = mine_itemsets(tx, 0.05, 3)
    rules = generate_rules(its, 0.0)
    for _, r in rules.iterrows():
        feats = [i.rsplit("=", 1)[0] for i in (r.antecedent + " & " + r.consequent).split(" & ")]
        assert len(feats) == len(set(feats))


def test_stages_run(cfg, processed):
    from src.anomaly_detection.run import run as anom
    from src.clustering.run import run as clus
    from src.association_rules.run import run as rules
    anom(cfg)
    c = clus(cfg)
    assert {"dbscan", "agnes"} == set(c["assignments"]["algorithm"])
    assert not any("label" in col.lower() for col in c["assignments"].columns)
    r = rules(cfg)
    assert r["transactions"].dtypes.eq(bool).all()
