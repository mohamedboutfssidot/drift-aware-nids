import json

import numpy as np
import pandas as pd
import pytest

from src.common import data_interface as di
from src.preprocessing.loader import normalize_label, parse_timestamps
from src.preprocessing.pipeline import PreprocessingPipeline, signed_log1p


def test_normalize_label_variants():
    assert normalize_label("Web Attack – XSS") == "Web Attack - XSS"
    assert normalize_label("Web Attack � Brute Force") == "Web Attack - Brute Force"
    assert normalize_label("  BENIGN ") == "BENIGN"
    assert normalize_label("DoS Hulk") == "DoS Hulk"


def test_timestamp_pm_repair():
    s = pd.Series(["3/7/2017 9:20", "3/7/2017 1:05", "3/7/2017 11:59", "3/7/2017 5:30"])
    ts = parse_timestamps(s, 8)
    assert list(ts.dt.hour) == [9, 13, 11, 17]
    assert (ts.dt.day == 3).all() and (ts.dt.month == 7).all()   # day-first


def test_signed_log1p_symmetry():
    a = np.array([-10.0, 0.0, 10.0])
    out = signed_log1p(a)
    assert out[1] == 0 and np.isclose(out[0], -out[2])


def test_frozen_interface_files(cfg, processed):
    X = di.load_features(cfg)
    meta = di.load_meta(cfg)
    labels = di.load_labels(cfg)
    assert len(X) == len(meta) == len(labels) == processed["rows_final"]
    assert X.index.is_unique and set(X.index) == set(meta["row_key"]) == set(labels.index)
    assert not X.isna().any().any() and np.isfinite(X.to_numpy()).all()
    assert list(X.columns) == di.load_feature_list(cfg)
    assert meta["timestamp"].is_monotonic_increasing


def test_no_leakage_in_features(cfg, processed):
    X = di.load_features(cfg)
    di.assert_no_leakage(X.columns)
    assert "Destination Port" not in X.columns
    with pytest.raises(di.LeakageError):
        di.assert_no_leakage(["Flow Duration", "Label"])
    with pytest.raises(di.LeakageError):
        di.assert_no_leakage(["Source IP"])


def test_scaler_fitted_on_reference_only(cfg, processed):
    X = di.load_features(cfg)
    meta = di.load_meta(cfg).set_index("row_key")
    ref = X[meta.loc[X.index, "window_id"].isin(di.reference_window_ids(cfg))]
    assert np.abs(ref.mean()).max() < 0.2       # ~0 on the reference window (standard scaler)
    later = X[meta.loc[X.index, "window_id"] == meta["window_id"].max()]
    assert np.abs(later.mean()).max() > np.abs(ref.mean()).max()   # later windows are not re-centred


def test_windows_are_chronological(cfg, processed):
    meta = di.load_meta(cfg)
    g = meta.groupby("window_id")["timestamp"].agg(["min", "max"]).sort_index()
    assert (g["min"].iloc[1:].to_numpy() >= g["max"].iloc[:-1].to_numpy()).all()
    assert set(meta["window_name"]) == {"early", "middle", "later"}


def test_duplicates_and_constants_removed(cfg, processed):
    dropped = processed["dropped_features"]
    assert any("constant" in v for v in dropped.values())
    assert any("duplicate" in v for v in dropped.values())
    assert processed["rows_final"] < processed["rows_loaded"]


def test_pipeline_transform_reproduces(cfg, processed):
    pipe = PreprocessingPipeline.load(f"{cfg['paths']['processed_dir']}/pipeline.joblib")
    assert pipe.feature_columns == di.load_feature_list(cfg)


def test_experiment_sample_deterministic(cfg, processed):
    a = di.experiment_index(cfg)
    b = di.experiment_index(cfg)
    pd.testing.assert_frame_equal(a, b)
    ref = a[a["window_id"].isin(di.reference_window_ids(cfg))]
    assert set(ref["role"]) == {"fit", "calib", "holdout"}
    assert set(a[~a["window_id"].isin(di.reference_window_ids(cfg))]["role"]) == {"test"}
    assert (a.groupby("window_id").size() <= cfg["experiment"]["sample_per_window"]).all()
