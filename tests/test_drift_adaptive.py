import numpy as np
import pandas as pd
import pytest

from src.drift_detection.indicators import js_divergence, ks_statistic, psi, quantile_edges
from src.drift_detection.monitor import confirm, window_summary


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert psi(a, rng.normal(0, 1, 20000)) < 0.02
    assert psi(a, rng.normal(0.5, 1, 20000)) > 0.1
    assert psi(a, rng.normal(2, 1, 20000)) > 0.25


def test_psi_known_value():
    ref = np.r_[np.zeros(50), np.ones(50)]
    edges = np.array([0.5])
    cur = np.r_[np.zeros(80), np.ones(20)]
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert np.isclose(psi(ref, cur, edges=edges), expected)


def test_js_bounded_and_ks_effect():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 5000), rng.normal(3, 1, 5000)
    assert 0 <= js_divergence(a, a) < 1e-9
    assert 0.3 < js_divergence(a, b) <= 1
    d, p = ks_statistic(a, b)
    assert d > 0.7 and p < 1e-6


def test_confirm_requires_persistence():
    assert confirm(["stable", "drift", "stable", "drift", "drift"], 2) == [False, False, False, False, True]


def test_window_summary_status_levels():
    d = {"psi_warn": 0.1, "psi_major": 0.25, "ks_effect": 0.2, "js_major": 0.1, "warn_feature_share": 0.15, "trigger_feature_share": 0.3}
    def tbl(n_major):
        psis = [0.5] * n_major + [0.01] * (10 - n_major)
        return pd.DataFrame({"feature": list("abcdefghij"), "psi": psis, "ks_stat": 0.0, "js_divergence": 0.0})
    assert window_summary(tbl(0), d)["status"] == "stable"
    assert window_summary(tbl(2), d)["status"] == "warning"
    assert window_summary(tbl(4), d)["status"] == "drift"


def test_adaptive_pipeline_guards_and_causality(cfg, processed):
    from src.anomaly_detection.run import run as anom
    from src.common import data_interface as di
    from src.drift_detection.adaptive import run_variant
    anom(cfg)
    X, meta = di.load_experiment_data(cfg)
    k = 5
    static = run_variant(cfg, X, meta, "static", k)
    assert (static.log["action"] == "none").all()
    assert static.predictions.groupby("window_id")["threshold"].nunique().eq(1).all()
    assert static.predictions["threshold"].nunique() == 1      # never changes

    # an impossible guard must block every update (flag-rate hold)
    import copy
    c2 = copy.deepcopy(cfg)
    c2["adaptive"]["update"]["max_flag_rate"] = 0.0
    held = run_variant(c2, X, meta, "adaptive_periodic", k)
    assert (held.log["action"] != "update").all() and held.log["n_updates"].max() == 0

    per = run_variant(cfg, X, meta, "adaptive_periodic", k)
    # causality: the first scored window always uses the initial threshold
    first = per.predictions[per.predictions["window_id"] == per.predictions["window_id"].min()]["threshold"].iloc[0]
    assert np.isclose(first, static.predictions["threshold"].iloc[0])
    # a threshold change can only appear AFTER an update event
    thr = per.log.set_index("window_id")["threshold"]
    upd = per.log[per.log["action"] == "update"]["window_id"].tolist()
    for w in thr.index[1:]:
        prev = thr.index[thr.index.get_loc(w) - 1]
        if not np.isclose(thr[w], thr[prev]):
            assert prev in upd or per.log.set_index("window_id").loc[prev, "action"] == "rollback"


def test_full_drift_stage_outputs(cfg, processed):
    from src.drift_detection.run import run
    r = run(cfg)
    assert set(r["overall"]["variant"]) == {"static", "adaptive_drift", "adaptive_periodic"}
    assert not any("label" in c.lower() for c in r["predictions"].columns)
    assert r["drift_vs_attack"]["attack_share"].between(0, 1).all()
    assert len(r["logs"]) == 3 * r["monitor_summary"]["window_id"].nunique()
