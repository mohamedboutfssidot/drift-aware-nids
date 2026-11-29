"""Integration contract: column schemas of every exchanged table.

Members 2/3 export these files, Member 4 consumes them. ``validate`` raises early
with a readable message instead of failing deep inside an experiment.
"""
from __future__ import annotations

import pandas as pd

PREDICTIONS_SCHEMA = {
    "row_key": "int64",
    "window_id": "int",
    "window_name": "str",
    "method": "str",         # e.g. knn_euclidean_k20, lof_manhattan_k35
    "score": "float",        # higher = more anomalous
    "threshold": "float",
    "is_anomaly": "int",     # 0/1
}

CLUSTER_ASSIGNMENT_SCHEMA = {
    "row_key": "int64",
    "algorithm": "str",      # dbscan | agnes
    "cluster_id": "int",     # -1 = DBSCAN noise
    "is_noise": "int",
}

STATIC_VS_ADAPTIVE_SCHEMA = {"variant": "str", "scope": "str", "window_id": "float"}

_KIND = {
    "int64": lambda s: pd.api.types.is_integer_dtype(s),
    "int": lambda s: pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s),
    "float": lambda s: pd.api.types.is_numeric_dtype(s),
    "str": lambda s: pd.api.types.is_string_dtype(s) or s.dtype == object,
}


def validate(df: pd.DataFrame, schema: dict, name: str = "table") -> None:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    for col, kind in schema.items():
        if not _KIND[kind](df[col]):
            raise ValueError(f"{name}: column '{col}' should be {kind}, got {df[col].dtype}")
    if "label" in " ".join(df.columns).lower():
        raise ValueError(f"{name}: exported prediction tables must not carry labels")
