"""FROZEN shared data interface (Member 1 -> Members 2, 3, 4).

Files in ``<processed_dir>`` (all keyed by ``row_key``, int64, unique, chronological order):

* ``features.parquet`` : row_key + model features (float32, scaled). NO labels.
* ``meta.parquet``     : row_key, timestamp, day_index, window_id, window_name,
                         flow_id, source_file, source_row
* ``labels.parquet``   : row_key, label, label_family, is_attack   (EVALUATION ONLY)
* ``feature_list.json``: ordered list of feature names
* ``pipeline.joblib``  : fitted preprocessing pipeline
* ``manifest.json``    : decisions, counts, versions

Model-fitting code must only use :func:`load_experiment_data`. Labels are reachable
only through :func:`load_labels`, which must be called after predictions are fixed.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .config import processed_path, rng_for

FEATURES_FILE = "features.parquet"
META_FILE = "meta.parquet"
LABELS_FILE = "labels.parquet"
FEATURE_LIST_FILE = "feature_list.json"

META_COLUMNS = ["row_key", "timestamp", "day_index", "window_id", "window_name", "flow_id", "source_file", "source_row"]
LABEL_COLUMNS = ["row_key", "label", "label_family", "is_attack"]

_FORBIDDEN_EXACT = {
    "label", "labels", "is_attack", "label_family", "attack", "attack_cat", "class",
    "flow id", "flow_id", "source ip", "destination ip", "src_ip", "dst_ip",
    "source port", "timestamp", "row_key", "window_id", "window_name", "day_index",
    "destination port",
}


class LeakageError(ValueError):
    pass


def assert_no_leakage(columns) -> None:
    """Raise if a label / identifier / time column is among the model features."""
    bad = []
    for c in columns:
        low = str(c).strip().lower()
        if low in _FORBIDDEN_EXACT or re.search(r"label|attack", low):
            bad.append(c)
    if bad:
        raise LeakageError(f"Leakage-prone columns in feature matrix: {bad}")


def load_feature_list(cfg: dict) -> list[str]:
    return json.loads(processed_path(cfg, FEATURE_LIST_FILE).read_text(encoding="utf-8"))


def load_meta(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(processed_path(cfg, META_FILE))


def load_features(cfg: dict, row_keys=None) -> pd.DataFrame:
    df = pd.read_parquet(processed_path(cfg, FEATURES_FILE)).set_index("row_key")
    assert_no_leakage(df.columns)
    if row_keys is not None:
        df = df.loc[row_keys]
    return df


def load_labels(cfg: dict, row_keys=None) -> pd.DataFrame:
    """EVALUATION ONLY. Never call this before the predictions of a run are fixed."""
    df = pd.read_parquet(processed_path(cfg, LABELS_FILE)).set_index("row_key")
    if row_keys is not None:
        df = df.loc[row_keys]
    return df


def reference_window_ids(cfg: dict) -> list[int]:
    return [int(w) for w in cfg["windows"]["reference_window_ids"]]


def experiment_index(cfg: dict, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Deterministic per-window sample shared by all members.

    Returns the meta rows of the sample (chronological order) with an extra ``role``
    column: reference windows are split into ``fit`` / ``calib`` / ``holdout`` rows,
    all other windows are ``test``. Sampling is random but seeded and label-free.
    """
    meta = load_meta(cfg) if meta is None else meta
    n_per = int(cfg["experiment"]["sample_per_window"])
    ref_ids = set(reference_window_ids(cfg))
    fr = cfg["experiment"]["reference_roles"]
    parts = []
    for wid, g in meta.groupby("window_id", sort=True):
        rng = rng_for(cfg, "experiment_sample", int(wid))
        if len(g) > n_per:
            pos = np.sort(rng.choice(len(g), size=n_per, replace=False))
            g = g.iloc[pos]
        g = g.copy()
        if int(wid) in ref_ids:
            u = rng_for(cfg, "reference_roles", int(wid)).random(len(g))
            role = np.where(u < fr["fit"], "fit", np.where(u < fr["fit"] + fr["calib"], "calib", "holdout"))
            g["role"] = role
        else:
            g["role"] = "test"
        parts.append(g)
    out = pd.concat(parts).sort_values(["window_id", "timestamp", "row_key"]).reset_index(drop=True)
    return out


def load_experiment_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(X, meta)``: features (float32, index=row_key) and the sample meta (index=row_key,
    includes ``role``). Neither contains labels."""
    meta = experiment_index(cfg).set_index("row_key")
    X = load_features(cfg, row_keys=meta.index)
    return X, meta
