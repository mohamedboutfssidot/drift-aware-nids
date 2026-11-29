"""Raw CIC-IDS2017 loading, type coercion, timestamp and label normalisation."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import get_logger

log = get_logger("preprocessing.loader")

# Attack family mapping (post-hoc analysis only; never a model input)
LABEL_FAMILY = {
    "BENIGN": "BENIGN",
    "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "Heartbleed": "Heartbleed",
    "Web Attack - Brute Force": "Web Attack", "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Infiltration": "Infiltration", "Bot": "Bot", "PortScan": "PortScan", "DDoS": "DDoS",
}


def normalize_column_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip())


def normalize_label(label) -> str:
    """'Web Attack \\x96 XSS' / 'Web Attack \\ufffd XSS' -> 'Web Attack - XSS'."""
    s = str(label).strip()
    s = re.sub(r"\s*[^\w\s\.\-]+\s*", " - ", s)
    return re.sub(r"\s+", " ", s).strip()


def label_family(label: str) -> str:
    return LABEL_FAMILY.get(label, label)


def list_raw_files(raw_dir: str | Path, pattern: str = "*.csv") -> list[Path]:
    files = sorted(Path(raw_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No CSV files matching '{pattern}' in {raw_dir}. See data/README.md to download CIC-IDS2017 "
            "or run `python scripts/make_synthetic_cicids.py` for a synthetic smoke-test dataset."
        )
    return files


def parse_timestamps(series: pd.Series, pm_fix_before_hour: int | None) -> pd.Series:
    """Day-first parsing + AM/PM repair (hours 1..pm_fix-1 -> +12h)."""
    ts = pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")
    if pm_fix_before_hour:
        shift = (ts.dt.hour >= 1) & (ts.dt.hour < int(pm_fix_before_hour))
        ts = ts.where(~shift, ts + pd.Timedelta(hours=12))
    return ts


def read_raw_csv(path: Path, cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(path, encoding=d["encoding"], nrows=d["max_rows_per_file"], low_memory=False)
    df.columns = [normalize_column_name(c) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    return df


def load_raw(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load every raw CSV.

    Returns ``(df, inventory, quality)``: ``df`` has cleaned column names, parsed
    ``timestamp``, normalised ``label`` (kept apart from features), ``source_file`` and
    ``source_row`` (position in its file), numeric feature columns coerced (float32).
    """
    d = cfg["data"]
    files = list_raw_files(cfg["paths"]["raw_dir"], d["file_glob"])
    frames, inv_rows = [], []
    coerced_total, inf_total = 0, 0
    id_cols = set(cfg["identifier_columns"]) | {d["label_column"], d["timestamp_column"], d["flow_id_column"]}
    for fid, path in enumerate(files):
        df = read_raw_csv(path, cfg)
        n_raw = len(df)
        for need in (d["timestamp_column"], d["label_column"]):
            if need not in df.columns:
                raise KeyError(
                    f"{path.name}: column '{need}' missing. Use the 'TrafficLabelling' (GeneratedLabelledFlows) CSVs, "
                    "not 'MachineLearningCVE', which carries neither Flow ID nor Timestamp."
                )
        num_cols = [c for c in df.columns if c not in id_cols]
        for c in num_cols:
            if not pd.api.types.is_numeric_dtype(df[c]):
                before = df[c].isna().sum()
                df[c] = pd.to_numeric(df[c], errors="coerce")
                coerced_total += int(df[c].isna().sum() - before)
        vals = df[num_cols].to_numpy(dtype="float64", na_value=np.nan)
        n_inf = int(np.isinf(vals).sum())
        inf_total += n_inf
        df[num_cols] = df[num_cols].astype(cfg["preprocessing"]["float_dtype"])
        df["timestamp"] = parse_timestamps(df[d["timestamp_column"]], d["pm_fix_before_hour"])
        df["label"] = df[d["label_column"]].map(normalize_label)
        # IP addresses are never model inputs and are heavy text columns: drop early (memory on 2.8M rows)
        df = df.drop(columns=[c for c in ("Source IP", "Destination IP") if c in df.columns])
        df["source_file"] = path.name
        df["file_id"] = fid
        df["source_row"] = np.arange(n_raw, dtype="int64")
        df = df.drop(columns=[d["label_column"], d["timestamp_column"]])
        inv_rows.append({
            "file": path.name, "size_mb": round(path.stat().st_size / 1e6, 2), "rows": n_raw,
            "columns": int(df.shape[1]), "inf_values": n_inf,
            "ts_min": df["timestamp"].min(), "ts_max": df["timestamp"].max(),
            "n_labels": int(df["label"].nunique()),
        })
        frames.append(df)
        log.info("loaded %s: %d rows", path.name, n_raw)
    allcols = set.intersection(*[set(f.columns) for f in frames])
    if any(set(f.columns) != allcols for f in frames):
        log.warning("column sets differ between files; keeping the intersection (%d columns)", len(allcols))
    first = [c for c in frames[0].columns if c in allcols]
    df = pd.concat([f[first] for f in frames], ignore_index=True)
    inventory = pd.DataFrame(inv_rows)
    quality = {"non_numeric_coerced_to_nan": coerced_total, "inf_values": inf_total}
    return df, inventory, quality
