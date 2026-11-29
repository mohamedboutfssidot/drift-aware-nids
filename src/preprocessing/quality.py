"""Data-quality diagnostics on the raw (pre-cleaning) frame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pipeline import NON_FEATURE_COLUMNS


def feature_columns_raw(df: pd.DataFrame, cfg: dict) -> list[str]:
    excl = set(cfg["identifier_columns"]) | NON_FEATURE_COLUMNS | {cfg["data"]["flow_id_column"]}
    return [c for c in df.columns if c not in excl and pd.api.types.is_numeric_dtype(df[c])]


def data_quality(df: pd.DataFrame, cfg: dict) -> dict:
    cols = feature_columns_raw(df, cfg)
    # column by column: never materialise a (rows x columns) float64 matrix (memory on 2.8M rows)
    nan_c, inf_c, neg_c, nun = {}, {}, {}, {}
    for c in cols:
        a = df[c].to_numpy(dtype="float32", na_value=np.nan)
        nan_c[c] = int(np.isnan(a).sum())
        inf_c[c] = int(np.isinf(a).sum())
        neg_c[c] = int((a < 0).sum())          # NaN < 0 is False, -inf counts as negative
        nun[c] = int(df[c].nunique(dropna=True))
    dup_mask = df.drop(columns=[c for c in ["source_file", "file_id", "source_row", "row_key"] if c in df.columns]).duplicated()
    lab = df["label"].value_counts()
    benign = cfg["data"]["benign_label"]
    atk = lab.drop(benign, errors="ignore")
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_numeric_candidate_columns": len(cols),
        "missing_by_column": {c: v for c, v in nan_c.items() if v > 0},
        "infinite_by_column": {c: v for c, v in inf_c.items() if v > 0},
        "negative_by_column": {c: v for c, v in neg_c.items() if v > 0},
        "constant_columns": [c for c in cols if nun[c] <= 1],
        "exact_duplicate_rows": int(dup_mask.sum()),
        "duplicate_share": float(dup_mask.mean()),
        "unparseable_timestamps": int(df["timestamp"].isna().sum()),
        "timestamp_min": str(df["timestamp"].min()),
        "timestamp_max": str(df["timestamp"].max()),
        "label_counts": {k: int(v) for k, v in lab.items()},
        "attack_share": float(atk.sum() / max(len(df), 1)),
        "imbalance_ratio_benign_to_rarest_attack": float(lab.get(benign, 0) / max(atk.min(), 1)) if len(atk) else None,
    }
