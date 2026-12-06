"""Auto-generated results summary (markdown) built only from exported CSVs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common.config import results_path


def _read(cfg, sub, name):
    p = results_path(cfg, sub, name)
    return pd.read_csv(p) if p.exists() else None


def _md(df: pd.DataFrame, cols: list[str], floatfmt=3) -> str:
    d = df[cols].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(floatfmt)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)) + "\n"


def build_summary(cfg: dict) -> Path:
    out = ["# Results summary (auto-generated)\n",
           f"Config: `{cfg.get('_config_file')}` - seed {cfg['project']['seed']}\n"]
    m = _read(cfg, "metrics", "anomaly_detection_metrics.csv")
    if m is not None:
        t = m[m["scope_type"] == "overall_later_windows"]
        out += ["\n## k-NN / LOF (later windows, retrospective labels)\n",
                _md(t, ["method", "n_attack", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc"])]
        h = m[m["scope_type"] == "reference_holdout"]
        out += ["\nFalse-alarm rate on held-out reference rows (target = 1 - percentile/100):\n", _md(h, ["method", "n", "fpr"])]
    g = _read(cfg, "metrics", "cluster_posthoc_summary.csv")
    if g is not None:
        out += ["\n## Clustering (post-hoc label comparison)\n",
                _md(g, ["algorithm", "noise_share", "attack_rate_overall", "attack_rate_in_noise", "weighted_purity", "nmi_family", "ari_family"])]
    r = _read(cfg, "tables", "association_rules.csv")
    if r is not None:
        out += [f"\n## Association rules: {len(r)} exported (top 10 by lift)\n",
                _md(r.head(10), ["antecedent", "consequent", "support", "confidence", "lift"])]
    e = _read(cfg, "tables", "association_rules_emerging.csv")
    if e is not None and len(e):
        out += [f"\n## Emerging rules (over-represented among flagged flows): {len(e)} exported (top 10 by growth rate)\n",
        _md(e.head(10), ["antecedent", "consequent", "support_flagged", "support_all", "growth_rate", "lift"])]  
    ph = _read(cfg, "tables", "association_rules_posthoc.csv")
    if ph is not None and "ranking" in ph.columns:
        agg = ph.groupby("ranking").agg(n_rules=("lift", "size"), mean_posthoc_attack_rate=("posthoc_attack_rate", "mean"),
                                     baseline_attack_rate=("baseline_attack_rate", "first")).reset_index()
        out += ["\n## Rules, post-hoc attack rate (top 50 per ranking, labels used only after export)\n",
                _md(agg, ["ranking", "n_rules", "mean_posthoc_attack_rate", "baseline_attack_rate"])]    
    s = _read(cfg, "metrics", "static_vs_adaptive_overall.csv")
    if s is not None:
        out += ["\n## Static vs adaptive (later windows)\n", _md(s, ["variant", "recall", "precision", "f1", "fpr", "pr_auc"])]
    c = _read(cfg, "metrics", "static_vs_adaptive_coarse.csv")
    if c is not None:
        out += ["\nBy coarse window:\n", _md(c, ["variant", "window_name", "recall", "precision", "f1", "fpr"])]
    lg = _read(cfg, "tables", "adaptive_update_log.csv")
    if lg is not None:
        a = lg[lg["action"] != "none"][["variant", "window_id", "action", "reason"]]
        out += ["\nUpdate / guard events:\n", _md(a, ["variant", "window_id", "action", "reason"]) if len(a) else "none\n"]
    path = results_path(cfg, "summary.md")
    path.write_text("\n".join(out), encoding="utf-8")
    return path
