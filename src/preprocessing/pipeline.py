"""Reusable, fitted preprocessing pipeline shared by the whole team.

Fit ONLY on the reference window (no look-ahead, no labels); ``transform`` can then be
applied to any later window or to new raw data and yields exactly the same feature space.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..common.data_interface import assert_no_leakage

NON_FEATURE_COLUMNS = {
    "label", "label_family", "is_attack", "timestamp", "source_file", "file_id", "source_row",
    "row_key", "day_index", "window_id", "window_name", "flow_id",
}


def signed_log1p(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))


class PreprocessingPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.p = cfg["preprocessing"]
        self.feature_columns: list[str] = []
        self.dropped: dict[str, str] = {}
        self.medians_: np.ndarray | None = None
        self.scaler_ = None
        self.reference_rows_: int = 0

    # ------------------------------------------------------------------ helpers
    def candidate_columns(self, df: pd.DataFrame) -> list[str]:
        excl = set(self.cfg["identifier_columns"]) | set(self.cfg["leakage_prone_columns"]) | NON_FEATURE_COLUMNS
        excl |= {self.cfg["data"]["label_column"], self.cfg["data"]["flow_id_column"]}
        return [c for c in df.columns if c not in excl and pd.api.types.is_numeric_dtype(df[c])]

    def _values(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        a = np.array(df[cols].to_numpy(dtype="float64", na_value=np.nan), dtype="float64", copy=True)
        a[~np.isfinite(a)] = np.nan
        if self.p["transform"] == "signed_log1p":
            a = signed_log1p(a)
        return a

    def row_nan_fraction(self, df: pd.DataFrame, cols: list[str], chunk: int = 300_000) -> np.ndarray:
        out = np.empty(len(df), dtype="float32")
        for s in range(0, len(df), chunk):
            a = df[cols].iloc[s : s + chunk].to_numpy(dtype="float32", na_value=np.nan)
            out[s : s + chunk] = (~np.isfinite(a)).mean(axis=1)
        return out

    # ---------------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame, reference_mask: np.ndarray) -> "PreprocessingPipeline":
        cand = self.candidate_columns(df)
        for c in self.cfg["leakage_prone_columns"]:
            if c in df.columns:
                self.dropped[c] = "leakage-prone identifier (configurable)"
        ref = df.loc[reference_mask]
        self.reference_rows_ = int(len(ref))
        if len(ref) < 50:
            raise ValueError("Reference window too small to fit the preprocessing pipeline.")

        # 1) globally constant columns (no information at all)
        keep = []
        for c in cand:
            if df[c].nunique(dropna=True) <= 1:
                self.dropped[c] = "constant over the whole dataset"
            else:
                keep.append(c)

        # 2) exact duplicate columns (e.g. 'Fwd Header Length.1')
        rs = np.random.default_rng(self.cfg["project"]["seed"])
        samp = df[keep].iloc[rs.choice(len(df), size=min(len(df), 100_000), replace=False)]
        dup_flags = samp.T.duplicated(keep="first").to_numpy()
        keep2 = []
        for c, is_dup in zip(keep, dup_flags):
            if is_dup:
                twin = next(k for k in keep2 if samp[k].equals(samp[c]))
                if df[twin].equals(df[c]):
                    self.dropped[c] = f"exact duplicate of '{twin}'"
                    continue
            keep2.append(c)

        # 3) highly correlated columns on the reference window (log space)
        ref_s = ref[keep2]
        if len(ref_s) > int(self.p["corr_sample_size"]):
            ref_s = ref_s.iloc[rs.choice(len(ref_s), size=int(self.p["corr_sample_size"]), replace=False)]
        a = self._values(ref_s, keep2)
        med = np.nanmedian(a, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        a = np.where(np.isnan(a), med, a)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(a, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        kept_idx: list[int] = []
        thr = float(self.p["corr_threshold"])
        for j, c in enumerate(keep2):
            hit = next((i for i in kept_idx if abs(corr[i, j]) > thr), None)
            if hit is None:
                kept_idx.append(j)
            else:
                self.dropped[c] = f"|corr| = {abs(corr[hit, j]):.3f} > {thr} with '{keep2[hit]}' (reference window)"
        self.feature_columns = [keep2[j] for j in kept_idx]
        assert_no_leakage(self.feature_columns)

        # 4) imputation medians + scaler, both fitted on the reference window
        a = self._values(ref, self.feature_columns)
        self.medians_ = np.nan_to_num(np.nanmedian(a, axis=0), nan=0.0)
        a = np.where(np.isnan(a), self.medians_, a)
        scalers = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}
        self.scaler_ = scalers[self.p["scaler"]]().fit(a)
        return self

    # ---------------------------------------------------------------- transform
    def transform(self, df: pd.DataFrame, chunk: int = 400_000) -> pd.DataFrame:
        if self.scaler_ is None:
            raise RuntimeError("fit() first")
        outs = []
        for s in range(0, len(df), chunk):
            part = df.iloc[s : s + chunk]
            a = self._values(part, self.feature_columns)
            a = np.where(np.isnan(a), self.medians_, a)
            a = self.scaler_.transform(a)
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            outs.append(pd.DataFrame(a.astype(self.p["float_dtype"]), columns=self.feature_columns, index=part.index))
        return pd.concat(outs) if outs else pd.DataFrame(columns=self.feature_columns)

    # --------------------------------------------------------------------- I/O
    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "PreprocessingPipeline":
        return joblib.load(path)
