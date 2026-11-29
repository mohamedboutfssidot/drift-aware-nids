"""Stage 1 (Member 1): raw CIC-IDS2017 -> frozen shared data interface."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..common import data_interface as di
from ..common.config import get_logger, processed_path, set_seed
from ..common.manifest import software_versions
from .loader import label_family, load_raw
from .pipeline import PreprocessingPipeline
from .quality import data_quality
from .windows import assign_windows, window_table

log = get_logger("preprocessing")


def run(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    d = cfg["data"]
    steps: list[dict] = []

    def record(step, before, after, detail=""):
        steps.append({"step": step, "rows_before": int(before), "rows_after": int(after), "detail": detail})
        log.info("%-34s %9d -> %9d  %s", step, before, after, detail)

    df, inventory, load_quality = load_raw(cfg)
    n_loaded = len(df)
    df["row_key"] = df["file_id"].astype("int64") * 10**7 + df["source_row"].astype("int64")
    if df["row_key"].duplicated().any():
        raise ValueError("row_key collision: a raw file has more than 10^7 rows")
    df = df.rename(columns={d["flow_id_column"]: "flow_id"}) if d["flow_id_column"] in df.columns else df.assign(flow_id="")
    # NOTE: the feature columns keep their original names; identifiers are renamed only for meta.

    quality_pre = data_quality(df, cfg)
    quality_pre.update(load_quality)

    # 1) unparseable timestamps
    n = len(df)
    df = df[df["timestamp"].notna()]
    record("drop unparseable timestamps", n, len(df))

    # 2) exact duplicates (all raw columns except provenance)
    if cfg["preprocessing"]["drop_duplicate_rows"]:
        n = len(df)
        prov = ["source_file", "file_id", "source_row", "row_key"]
        df = df.loc[~df.drop(columns=prov).duplicated(keep="first")]
        record("drop exact duplicate rows", n, len(df))

    # 3) chronological order (stable: timestamp, file, row)
    df = df.sort_values(["timestamp", "file_id", "source_row"], kind="mergesort").reset_index(drop=True)

    # 4) windows
    df = assign_windows(df, cfg)
    ref_ids = di.reference_window_ids(cfg)
    ref_mask = df["window_id"].isin(ref_ids).to_numpy()
    if ref_mask.sum() < 100:
        raise ValueError(f"Reference windows {ref_ids} contain only {ref_mask.sum()} rows. Check windows.* in the config.")

    pipe = PreprocessingPipeline(cfg)
    cand = pipe.candidate_columns(df)

    # 5) rows with too many invalid values
    n = len(df)
    frac = pipe.row_nan_fraction(df, cand)
    bad = frac > cfg["preprocessing"]["max_nan_row_fraction"]
    df, ref_mask = df.loc[~bad].reset_index(drop=True), ref_mask[~bad]
    record("drop rows with >%.0f%% invalid values" % (100 * cfg["preprocessing"]["max_nan_row_fraction"]), n, len(df))
    n_rows_with_invalid = int((frac[~bad] > 0).sum())

    # 6) fit on the reference window, transform everything
    pipe.fit(df, ref_mask)
    X = pipe.transform(df)
    log.info("features kept: %d / %d candidates", len(pipe.feature_columns), len(cand))

    # 7) write the frozen interface
    feats = X.copy()
    feats.insert(0, "row_key", df["row_key"].to_numpy())
    di.assert_no_leakage([c for c in feats.columns if c != "row_key"])
    feats.to_parquet(processed_path(cfg, di.FEATURES_FILE), index=False)
    meta = df[["row_key", "timestamp", "day_index", "window_id", "window_name", "flow_id", "source_file", "source_row"]]
    meta.to_parquet(processed_path(cfg, di.META_FILE), index=False)
    labels = pd.DataFrame({
        "row_key": df["row_key"].to_numpy(),
        "label": df["label"].to_numpy(),
        "label_family": df["label"].map(label_family).to_numpy(),
        "is_attack": (df["label"] != d["benign_label"]).astype("int8").to_numpy(),
    })
    labels.to_parquet(processed_path(cfg, di.LABELS_FILE), index=False)
    processed_path(cfg, di.FEATURE_LIST_FILE).write_text(json.dumps(pipe.feature_columns, indent=2), encoding="utf-8")
    pipe.save(processed_path(cfg, "pipeline.joblib"))

    wt = window_table(meta)
    manifest = {
        "dataset": d["dataset"],
        "rows_loaded": int(n_loaded),
        "rows_final": int(len(df)),
        "rows_with_residual_invalid_values_imputed": n_rows_with_invalid,
        "steps": steps,
        "n_candidate_columns": len(cand),
        "n_features": len(pipe.feature_columns),
        "features": pipe.feature_columns,
        "dropped_features": pipe.dropped,
        "reference_window_ids": ref_ids,
        "reference_rows": int(pipe.reference_rows_),
        "windows": json.loads(wt.to_json(orient="records", date_format="iso")),
        "inventory": json.loads(inventory.to_json(orient="records", date_format="iso")),
        "quality_pre_cleaning": quality_pre,
        "label_counts_final": {k: int(v) for k, v in labels["label"].value_counts().items()},
        "preprocessing_params": cfg["preprocessing"],
        "seed": cfg["project"]["seed"],
        "software": software_versions(),
        "interface_version": "1.0",
    }
    processed_path(cfg, "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    log.info("frozen interface written to %s", cfg["paths"]["processed_dir"])
    from .report import build_reports
    build_reports(cfg)
    return manifest
