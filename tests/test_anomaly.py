import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from src.anomaly_detection.detectors import KNNAnomalyDetector, LOFAnomalyDetector
from src.anomaly_detection.thresholds import decide, percentile_threshold
from src.evaluation.metrics import binary_metrics


@pytest.fixture
def blob():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (500, 4))
    inl = rng.normal(0, 1, (50, 4))
    out = rng.normal(8, 0.5, (10, 4))
    return train, inl, out


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_knn_matches_bruteforce(blob, metric):
    train, inl, _ = blob
    k = 7
    det = KNNAnomalyDetector(k, metric, n_jobs=1).fit(train)
    got = det.score_samples(inl)
    p = 2 if metric == "euclidean" else 1
    d = (np.abs(inl[:, None, :] - train[None, :, :]) ** p).sum(-1) ** (1 / p)
    expected = np.sort(d, axis=1)[:, k - 1]
    np.testing.assert_allclose(got, expected, rtol=1e-4)


def test_knn_multi_k_consistent(blob):
    train, inl, _ = blob
    det = KNNAnomalyDetector(20, "euclidean", n_jobs=1).fit(train)
    multi = det.score_multi_k(inl, [5, 10, 20])
    for k in (5, 10, 20):
        single = KNNAnomalyDetector(k, "euclidean", n_jobs=1).fit(train).score_samples(inl)
        np.testing.assert_allclose(multi[k], single, rtol=1e-5)


@pytest.mark.parametrize("cls", [KNNAnomalyDetector, LOFAnomalyDetector])
def test_outliers_score_higher(blob, cls):
    train, inl, out = blob
    det = cls(10, "euclidean", n_jobs=1).fit(train)
    assert det.score_samples(out).min() > np.percentile(det.score_samples(inl), 95)


def test_lof_inlier_scores_near_one(blob):
    train, inl, _ = blob
    s = LOFAnomalyDetector(20, "euclidean", n_jobs=1).fit(train).score_samples(inl)
    assert 0.8 < np.median(s) < 1.3


def test_lof_detects_local_outlier_that_knn_ranks_low():
    """Dense cluster + sparse cluster: a point just outside the dense cluster is a *local* outlier."""
    rng = np.random.default_rng(1)
    dense = rng.normal(0, 0.1, (300, 2))
    sparse = rng.normal(10, 3.0, (300, 2))
    train = np.vstack([dense, sparse])
    probe = np.array([[0.9, 0.0]])          # 9 sigma from the dense blob, but closer than sparse spacing
    lof = LOFAnomalyDetector(20, "euclidean", n_jobs=1).fit(train)
    knn = KNNAnomalyDetector(20, "euclidean", n_jobs=1).fit(train)
    typical_sparse = sparse[:20]
    lof_rank = (lof.score_samples(typical_sparse) < lof.score_samples(probe)[0]).mean()
    knn_rank = (knn.score_samples(typical_sparse) < knn.score_samples(probe)[0]).mean()
    assert lof_rank > knn_rank


def test_percentile_threshold_gives_expected_fpr():
    rng = np.random.default_rng(2)
    calib = rng.exponential(1, 20000)
    thr = percentile_threshold(calib, 99.0)
    new = rng.exponential(1, 20000)
    assert abs(decide(new, thr).mean() - 0.01) < 0.004


def test_binary_metrics_known_values():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [1, 1, 0, 1, 0, 0, 0, 0]
    m = binary_metrics(y, p, [0.9, 0.8, 0.3, 0.6, 0.1, 0.2, 0.1, 0.05])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["fpr"], 0.2) and 0 < m["pr_auc"] <= 1


def test_stage_runs_and_labels_not_in_predictions(cfg, processed):
    from src.anomaly_detection.run import run
    r = run(cfg)
    preds = r["predictions"]
    assert not any("label" in c.lower() for c in preds.columns)
    assert set(preds["is_anomaly"].unique()) <= {0, 1}
    assert preds["row_key"].is_unique is False   # one row per method
    hold = r["metrics"][r["metrics"]["scope_type"] == "reference_holdout"]
    assert (hold["fpr"] < 0.05).all()           # near the 1% target, loose bound for tiny samples
