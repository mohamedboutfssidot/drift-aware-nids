"""Generate the preprocessing report and the data dictionary (markdown) from the run manifest."""
from __future__ import annotations

import json

import pandas as pd

from ..common import data_interface as di
from ..common.config import docs_path, processed_path


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)) + "\n"


def build_reports(cfg: dict) -> tuple:
    man = json.loads(processed_path(cfg, "manifest.json").read_text(encoding="utf-8"))
    q = man["quality_pre_cleaning"]
    steps = pd.DataFrame(man["steps"])
    wins = pd.DataFrame(man["windows"])[["window_id", "window_name", "n_flows", "start", "end"]]
    pp = man["preprocessing_params"]
    lab = pd.Series(man["label_counts_final"], name="flows").rename_axis("label").reset_index()

    rep = [
        "# Preprocessing report (auto-generated)\n",
        f"Dataset: **{man['dataset']}** - seed {man['seed']} - interface v{man['interface_version']}\n",
        "## 1. Raw inventory\n", _table(pd.DataFrame(man["inventory"])[["file", "rows", "columns", "inf_values", "n_labels"]]),
        "\n## 2. Quality problems found (before cleaning)\n",
        f"* rows: **{q['n_rows']:,}**; exact duplicate rows: **{q['exact_duplicate_rows']:,}** ({100 * q['duplicate_share']:.2f}%)",
        f"* columns with infinite values: {len(q['infinite_by_column'])} ({', '.join(list(q['infinite_by_column'])[:6])})",
        f"* columns with missing values: {len(q['missing_by_column'])}; non-numeric cells coerced to NaN: {q.get('non_numeric_coerced_to_nan', 0):,}",
        f"* columns with negative values: {len(q['negative_by_column'])} (some are legitimate sentinels, e.g. `Init_Win_bytes_*` = -1)",
        f"* constant columns: {len(q['constant_columns'])}; unparseable timestamps: {q['unparseable_timestamps']}",
        f"* attack share: {100 * q['attack_share']:.2f}%; imbalance benign : rarest attack = {q['imbalance_ratio_benign_to_rarest_attack']}",
        "\n## 3. Cleaning decisions (in order)\n", _table(steps),
        f"* rows kept with residual invalid values (median-imputed, reference-fitted): {man['rows_with_residual_invalid_values_imputed']:,}",
        "\n## 4. Feature selection\n",
        f"* candidate numeric columns: **{man['n_candidate_columns']}** -> kept **{man['n_features']}**",
        f"* correlation threshold: |r| > {pp['corr_threshold']} on the reference window (log space)",
        f"* transform: `{pp['transform']}`; scaler: `{pp['scaler']}` fitted on the **reference window only** ({man['reference_rows']:,} rows)\n",
        _table(pd.DataFrame([{"dropped": k, "reason": v} for k, v in man["dropped_features"].items()])),
        "\n## 5. Chronological windows\n",
        f"Reference window ids (fit of scaler / thresholds / drift reference): `{man['reference_window_ids']}` - chosen from the dataset documentation (Monday = attack-free), not from labels.\n",
        _table(wins),
        "\n## 6. Labels (evaluation only)\n", _table(lab),
        "\n## 7. Leakage controls\n",
        "* labels, IPs, ports, Flow ID and timestamp never enter `features.parquet` (`assert_no_leakage`, tested)",
        "* `Destination Port` excluded (near-proxy of the attacked service)",
        "* scaler, imputation medians and correlation filter fitted on the reference window - no look-ahead",
        "* duplicates removed before any fitting\n",
        "## 8. Reproducibility\n",
        f"Software: `{json.dumps(man['software'])}`\n",
    ]
    p1 = docs_path(cfg, "preprocessing_report.md")
    p1.write_text("\n".join(rep), encoding="utf-8")

    X = di.load_features(cfg)
    meta = di.load_meta(cfg).set_index("row_key")
    ref = X[meta.loc[X.index, "window_id"].isin(di.reference_window_ids(cfg))]
    st = ref.describe().T[["mean", "std", "min", "50%", "max"]].round(3).rename(columns={"50%": "median"})
    dd = ["# Data dictionary (auto-generated)\n",
          "## Metadata columns (never model features)\n",
          _table(pd.DataFrame([
              ("row_key", "int64", "unique flow id = file_id * 10^7 + source_row"),
              ("timestamp", "datetime", "flow start, day-first, PM-repaired"),
              ("day_index / window_id / window_name", "int / int / str", "chronological windows (see config `windows`)"),
              ("flow_id, source_file, source_row", "str / str / int", "provenance"),
              ("label, label_family, is_attack", "str / str / int", "**evaluation only** - `labels.parquet`")],
              columns=["column", "type", "meaning"])),
          "\n## Model features (float32, standardised on the reference window)\n",
          _table(st.reset_index().rename(columns={"index": "feature"})),
          "\nStatistics are in scaled space on the reference window: mean ~ 0, std ~ 1 by construction. Original names follow CICFlowMeter.\n",
          "\n## Dropped columns and why\n",
          _table(pd.DataFrame([{"column": k, "reason": v} for k, v in man["dropped_features"].items()]))]
    p2 = docs_path(cfg, "data_dictionary.md")
    p2.write_text("\n".join(dd), encoding="utf-8")
    return p1, p2
