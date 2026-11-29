#!/usr/bin/env python
"""Generate (and optionally execute) the project notebooks.

    python scripts/build_notebooks.py                      # write notebooks/*.ipynb
    NIDS_CONFIG=configs/synthetic.yaml python scripts/build_notebooks.py --execute

Notebooks are thin: they call the tested code in src/ and add commentary, tables and figures.
"""
import argparse
import os
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = '''import sys, os
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
%matplotlib inline
from src.common.config import load_config, set_seed
from src.common import data_interface as di
cfg = load_config(); set_seed(cfg["project"]["seed"])
print("config:", cfg["_config_file"])'''

NB = {}


def nb(name, title, owner, cells):
    NB[name] = (title, owner, cells)


def md(s):
    return ("md", s)


def code(s):
    return ("code", s)


nb("01_data_inventory_eda", "Data inventory, data dictionary and EDA", "Member 1 - Oussama (Data Engineering)", [
    md("""**Purpose.** Inventory the raw CIC-IDS2017 files, document quality problems, and explore the data *before* any modelling.
Everything below reads the outputs of `python scripts/run_pipeline.py --stage preprocess`.

> If the config points to the synthetic data, numbers are for smoke-testing only and must not be reported."""),
    code(SETUP),
    code('''import json
man = json.load(open(Path(cfg["paths"]["processed_dir"]) / "manifest.json"))
inv = pd.DataFrame(man["inventory"]); inv'''),
    md("### Data quality before cleaning"),
    code('''q = man["quality_pre_cleaning"]
pd.Series({k: v for k, v in q.items() if not isinstance(v, (dict, list))}, name="value").to_frame()'''),
    code('''print("columns with infinite values:", q["infinite_by_column"])
print("columns with missing values   :", q["missing_by_column"])
print("constant columns              :", q["constant_columns"])'''),
    md("### Cleaning log (rows in -> rows out)"),
    code('pd.DataFrame(man["steps"])'),
    md("### Data dictionary draft\nOne row per retained feature, with descriptive statistics on the reference window (scaled space) and the reason other columns were dropped."),
    code('''X = di.load_features(cfg); meta = di.load_meta(cfg).set_index("row_key")
ref = X[meta.loc[X.index, "window_id"].isin(di.reference_window_ids(cfg))]
dd = ref.describe().T[["mean", "std", "min", "50%", "max"]].round(3)
dd["dtype"] = X.dtypes.astype(str).values
dd.to_csv(Path(cfg["paths"]["results_dir"]) / "tables" / "data_dictionary_stats.csv") if (Path(cfg["paths"]["results_dir"]) / "tables").exists() else None
dd'''),
    code('pd.Series(man["dropped_features"], name="reason").to_frame()'),
    md("### Class balance and chronology\nLabels are used **only** for these descriptive plots (EDA), never for fitting."),
    code('''from src.preprocessing import eda
lab = di.load_labels(cfg)
fig, _ = eda.plot_class_balance(lab["label"], cfg); plt.show()
print("imbalance ratio benign : rarest attack =", q["imbalance_ratio_benign_to_rarest_attack"])'''),
    code('''dl = meta.join(lab[["label"]])[["day_index", "label"]]
fig, _ = eda.plot_labels_by_day(dl, cfg); plt.show()
fig, _ = eda.plot_timeline(meta.reset_index(), lab.loc[meta.index, "is_attack"], cfg); plt.show()'''),
    md("**Reading.** Attacks are scheduled on specific days: the dataset is non-stationary *by construction* - a random split would hide exactly the shift this project studies. Monday is attack-free, which is why it is the reference window."),
    code('''fig, _ = eda.plot_feature_distributions(X.sample(min(len(X), 50000), random_state=0), cfg); plt.show()
fig, _ = eda.plot_correlation(X.sample(min(len(X), 50000), random_state=0), cfg); plt.show()'''),
    md("### Which features separate classes? (descriptive only)"),
    code('eda.class_conditional_summary(X.sample(min(len(X), 100000), random_state=0), lab.loc[X.sample(min(len(X), 100000), random_state=0).index, "label"])'),
    md("""### Known pitfalls recorded for the team
* `Destination Port` is excluded from features (near-perfect proxy for the service attacked).
* Timestamps have no AM/PM: hours 1-7 are shifted by +12 h before windowing.
* `Infinity` / `NaN` appear in the rate features; handled by median imputation fitted on the reference window.
* `Fwd Header Length.1` duplicates `Fwd Header Length`; removed by the exact-duplicate rule.
* Label strings contain a mis-encoded dash; normalised in `normalize_label`."""),
])

nb("02_preprocessing_windows", "Preprocessing pipeline and chronological windows", "Member 1 - Oussama (Data Engineering)", [
    md("""**Purpose.** Show that the shared pipeline is leakage-free, fitted on the reference window only, and that the chronological windows behave as designed."""),
    code(SETUP),
    code('''import json
man = json.load(open(Path(cfg["paths"]["processed_dir"]) / "manifest.json"))
print("features kept:", man["n_features"], "of", man["n_candidate_columns"], "candidates")
pd.DataFrame(man["windows"])'''),
    md("### Windows"),
    code('''meta = di.load_meta(cfg)
lab = di.load_labels(cfg).reset_index()
w = meta.merge(lab[["row_key", "is_attack", "label_family"]], on="row_key")
tab = w.groupby(["window_id", "window_name"]).agg(flows=("row_key", "size"), attack_share=("is_attack", "mean")).reset_index()
tab'''),
    code('''ct = pd.crosstab(w["window_id"], w["label_family"])
ct.plot.bar(stacked=True, figsize=(10, 4), colormap="tab20"); plt.yscale("symlog"); plt.title("Traffic families per window"); plt.show()'''),
    md("### Leakage guard\nThe frozen interface refuses any label / identifier / time column in the feature matrix."),
    code('''X = di.load_features(cfg)
di.assert_no_leakage(X.columns); print("OK:", X.shape)
try:
    di.assert_no_leakage(list(X.columns) + ["Label"])
except di.LeakageError as e:
    print("guard works ->", e)'''),
    md("### Reference-only fitting\nOn the reference window the scaled features are centred (~0); on later windows they are **not** re-centred - the shift stays visible for drift detection."),
    code('''m = meta.set_index("row_key")
byw = X.groupby(m.loc[X.index, "window_id"].to_numpy()).mean()
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(byw.abs().mean(axis=1), "o-"); ax.set_xlabel("window id"); ax.set_ylabel("mean |mean z-score|")
ax.axvspan(min(di.reference_window_ids(cfg)) - .5, max(di.reference_window_ids(cfg)) + .5, alpha=.15); ax.set_title("Distance of each window from the reference (all features)"); plt.show()'''),
    md("### Shared experiment sample and roles"),
    code('''idx = di.experiment_index(cfg)
idx.groupby(["window_id", "role"]).size().unstack(fill_value=0)'''),
    md("### Reproducibility\n`manifest.json` records software versions, seed, all cleaning counts and the dropped-feature reasons."),
    code('pd.Series(man["software"], name="version").to_frame()'),
])

nb("03_knn_lof_anomaly_detection", "k-NN and LOF anomaly detection", "Member 2 - Mohamed El Masoudi", [
    md("""**Purpose.** Compare k-NN distance and LOF, with Euclidean and Manhattan distances, on chronological windows.
Fit and threshold use the **reference window only**; labels are read after predictions are fixed."""),
    code(SETUP),
    md("""### Method in one paragraph
* **k-NN score** = distance to the k-th nearest reference neighbour (global isolation).
* **LOF** = ratio of the neighbours' local density to the point's own (local isolation; ~1 = normal).
* **Threshold** = 99th percentile of scores on *held-out reference calibration rows*, so the expected false-alarm rate on reference-like traffic is 1%.
* **k** is chosen **without labels**: smallest k whose ranking is stable (Spearman >= rho with the next k)."""),
    code('''from src.anomaly_detection.run import run
res = run(cfg)
res["grid"][["detector", "metric", "k", "p99_over_p50", "spearman_with_next_k", "fit_seconds", "score_seconds_shared", "selected"]]'''),
    md("### Overall results on the later windows (labels used for scoring only)"),
    code('''m = res["metrics"]
overall = m[m.scope_type == "overall_later_windows"]
overall[["method", "n_attack", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "fit_seconds", "score_seconds", "rows_per_second"]].round(3)'''),
    md("Calibration check - the false-alarm rate on held-out **reference** rows should be near 1%:"),
    code('m[m.scope_type == "reference_holdout"][["method", "n", "fpr"]].round(4)'),
    md("### Behaviour over time"),
    code('''w = m[m.scope_type == "window"].copy(); w["scope"] = w["scope"].astype(int)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, met in zip(axes, ["recall", "fpr", "pr_auc"]):
    for name, g in w.groupby("method"):
        g = g.sort_values("scope"); ax.plot(g["scope"], g[met], "o-", label=name)
    ax.set_title(met); ax.set_xlabel("window id")
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()'''),
    md("### Error analysis by attack family\nWhich attacks look like normal traffic to a distance detector?"),
    code('''fam = res["family_recall"].pivot_table(index="label_family", columns="method", values="recall").round(3); fam'''),
    code('''fam.plot.bar(figsize=(10, 4)); plt.ylabel("recall"); plt.title("Recall by attack family"); plt.xticks(rotation=30, ha="right"); plt.show()'''),
    md("### False positives: what do they look like?\nMedian z-score of false positives vs true negatives on the strongest method (descriptive)."),
    code('''p = res["predictions"]; best = overall.sort_values("f1", ascending=False)["method"].iloc[0]
pb = p[(p.method == best) & (p.role == "test")].set_index("row_key")
lab = di.load_labels(cfg, row_keys=pb.index); pb = pb.join(lab[["is_attack", "label_family"]])
X = di.load_features(cfg, row_keys=pb.index)
fp = X[(pb.is_anomaly == 1) & (pb.is_attack == 0)].median(); tn = X[(pb.is_anomaly == 0) & (pb.is_attack == 0)].median()
(fp - tn).abs().sort_values(ascending=False).head(8).to_frame("|median shift FP vs TN|").round(2)'''),
    md("""### Limits to state in the report
* A threshold calibrated on benign reference traffic controls false alarms, **not** detection. Recall depends on how far each attack sits from normal.
* An anomaly is not automatically an attack (new benign services are flagged). Precision therefore degrades as benign traffic drifts - the motivation for Member 4's work.
* k-NN needs the whole reference set at scoring time: cost grows with fit size (see `rows_per_second`)."""),
    code('print("best method on F1:", best)'),
])

nb("04_clustering_dbscan_agnes", "DBSCAN and AGNES clustering", "Member 3 - Mohamed Boutfsi", [
    md("""**Purpose.** Discover traffic structure without labels. Features are reduced to one representative per correlated group (curse of dimensionality + redundancy), then DBSCAN (density) and AGNES (hierarchy) are applied."""),
    code(SETUP),
    code('''from src.clustering.run import run
res = run(cfg)
print(len(res["features"]), "features:", res["features"])'''),
    md("### DBSCAN: choosing eps\n`min_samples = 2 * n_features` (Sander et al.); `eps` is the elbow of the sorted k-distance curve."),
    code('''kd = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "tables" / "dbscan_kdistance.csv")
plt.figure(figsize=(7, 4)); plt.plot(kd["k_distance"]); plt.axhline(res["eps"], color="r", ls="--", label=f"eps = {res['eps']:.2f}")
plt.legend(); plt.title("k-distance diagnostic"); plt.show()
res["dbscan_summary"]'''),
    md("### Sensitivity of DBSCAN to its parameters"),
    code('''s = res["sensitivity"]
s.pivot_table(index="min_samples", columns="eps", values="n_clusters").round(0)'''),
    code('s.pivot_table(index="min_samples", columns="eps", values="noise_share").round(3)'),
    md("A solution is only credible if it is **stable** around the chosen parameters: look at neighbouring cells. Large jumps mean the clustering is an artefact of eps."),
    md("### AGNES: linkage comparison\nAGNES is O(n^2), so it runs on a sample. Linkages are compared by silhouette and cophenetic correlation; solutions where one cluster holds >90% of the sample (chaining) are rejected."),
    code('''t = res["agnes_table"]
t.groupby("linkage").agg(cophenetic=("cophenetic_corr", "first"), best_silhouette=("silhouette", "max"), max_largest_share=("largest_cluster_share", "max")).round(3)'''),
    code('''fig, ax = plt.subplots(figsize=(8, 4))
for l, g in t.groupby("linkage"): ax.plot(g["k"], g["silhouette"], "o-", label=l)
ax.set_xlabel("k"); ax.set_ylabel("silhouette"); ax.legend(); plt.show()
print("chosen:", dict(res["agnes_best"][["linkage", "k", "silhouette", "largest_cluster_share"]]))'''),
    code('''from IPython.display import Image; Image(str(Path(cfg["paths"]["results_dir"]) / "figures" / "agnes_dendrogram.png"))'''),
    md("### Cluster profiles (label-free evidence)\nEach cluster is described by the features that deviate most from the global mean."),
    code('''p = res["profiles"]
p[["algorithm", "cluster_id", "size", "share", "share_in_early", "share_in_middle", "share_in_later", "top_features"]].round(3)'''),
    md("### Post-hoc comparison with labels\nOnly now are labels read. Questions: is the DBSCAN noise enriched in attacks? Do clusters align with attack families?"),
    code('res["posthoc_summary"].round(3)'),
    code('''pc = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "tables" / "cluster_posthoc_labels.csv")
pc[pc.algorithm == "dbscan"].round(3)'''),
    md("""### Interpretation rules used
* A cluster is *named* only from measured feature deviations, never invented from its label.
* Low NMI/ARI is expected: clusters describe **behaviour**, attack families describe **intent**; several families share behaviour (e.g. DoS variants).
* DBSCAN noise is a candidate-anomaly set; compare its attack rate with the overall rate to see whether it is useful."""),
])

nb("05_association_rules", "Association rules (FP-Growth / Apriori)", "Member 3 - Mohamed Boutfsi", [
    md("""**Purpose.** Turn flows into transactions (items = `feature=low|mid|high`) and mine human-readable co-occurrence patterns. Bins are fitted on the reference window only, so "high" has one meaning across the week."""),
    code(SETUP),
    code('''from src.association_rules.run import run
res = run(cfg)
tx = res["transactions"]; print("transactions:", tx.shape, "| rules generated:", len(res["raw_rules"]), "| kept:", len(res["rules"]))'''),
    md("### Discretisation"),
    code('res["discretization"]'),
    md("### Top rules\nFilters: confidence >= min_confidence, **lift >= min_lift**, trivial same-feature rules impossible, redundant rules removed (a longer antecedent that adds nothing)."),
    code('res["rules"][["antecedent", "consequent", "support", "confidence", "lift", "leverage"]].head(15).round(3)'),
    code('''r = res["rules"]
plt.figure(figsize=(6, 4.5)); sc = plt.scatter(r["support"], r["confidence"], c=r["lift"], cmap="viridis"); plt.colorbar(sc, label="lift")
plt.xlabel("support"); plt.ylabel("confidence"); plt.title("Rules: support vs confidence"); plt.show()'''),
    md("### Apriori vs FP-Growth\nBoth return identical itemsets (verified in the tests). FP-Growth avoids candidate generation, which pays off with *many* items; here there are only ~25-30 items and rules are limited to length 3, so Apriori can be faster. Measured on 5 000 transactions so the comparison stays quick; the speed of FP-Growth depends strongly on the mlxtend/pandas versions."),
    code('''import time
from src.association_rules.mining import mine_itemsets
sub = tx.sample(min(len(tx), 5000), random_state=0)
rows = []
for algo in ["apriori", "fpgrowth"]:
    t0 = time.perf_counter(); its = mine_itemsets(sub, cfg["association_rules"]["min_support"], cfg["association_rules"]["max_len"], algo)
    rows.append({"algorithm": algo, "itemsets": len(its), "seconds": round(time.perf_counter() - t0, 2)})
pd.DataFrame(rows)'''),
    md("### Emerging patterns in detector-flagged flows\n`growth_rate` = support among flows flagged by the (label-free) k-NN detector / support overall. > 1 means the combination is over-represented in flagged traffic."),
    code('''cols = [c for c in ["antecedent", "consequent", "lift", "support_all", "support_flagged", "growth_rate"] if c in res["rules"].columns]
res["rules"].sort_values("growth_rate", ascending=False)[cols].head(10).round(3) if "growth_rate" in res["rules"] else "run the anomaly stage first"'''),
    md("### Post-hoc: do rules say anything about attacks?"),
    code('res["posthoc"].head(10).round(3)'),
    md("""**Caveats for the report.** Association rules describe co-occurrence, not causation. Equal-frequency bins make "low/high" relative to the reference week. With few distinct values (binary flags) fewer bins are produced. Rules with lift near 1 are chance and are filtered out."""),
])

nb("06_drift_detection", "Drift detection (PSI / KS / JS)", "Member 4 - Lahsen Oufkir", [
    md("""**Purpose.** Quantify how each window departs from the reference, without labels, and decide when drift is *confirmed*.

**Definitions.** *Feature drift*: P(X) changes - measurable now. *Concept drift*: P(y|X) changes - cannot be confirmed without feedback labels. A feature alarm is therefore only a **proxy**."""),
    code(SETUP),
    code('''from src.drift_detection.run import run
res = run(cfg)
s = res["monitor_summary"]
s[["window_id", "window_name", "n", "mean_psi", "max_psi", "share_psi_major", "share_ks_material", "mean_js", "status", "confirmed_drift"]].round(3)'''),
    md("### Thresholds and their justification\n* **PSI** 0.10 / 0.25: conventional warning / major levels from credit-risk monitoring.\n* **KS statistic** used as an *effect size* (>= 0.20); p-values are ignored because with ~10^4 rows any tiny shift is 'significant'.\n* **Window status** needs >= 30% of features with major PSI (warning at 15%): a single noisy feature must not trigger a refit.\n* **Persistence** of 2 consecutive windows before confirming, to avoid reacting to a one-window burst."),
    code('cfg["drift"]'),
    md("### Which features moved?"),
    code('''from IPython.display import Image; Image(str(Path(cfg["paths"]["results_dir"]) / "figures" / "drift_psi_heatmap.png"))'''),
    code('''fd = res["feature_drift"]; fd.sort_values("psi", ascending=False).head(12).round(3)'''),
    md("### Sensitivity of the alarm to the thresholds\nHow many windows would be flagged for other `trigger_feature_share` / `psi_major` values?"),
    code('''rows = []
for pm in [0.10, 0.25, 0.40]:
    for share in [0.15, 0.30, 0.50]:
        sh = fd.assign(major=fd.psi >= pm).groupby("window_id")["major"].mean()
        rows.append({"psi_major": pm, "trigger_share": share, "windows_in_drift": int((sh >= share).sum()), "of": len(sh)})
pd.DataFrame(rows).pivot(index="psi_major", columns="trigger_share", values="windows_in_drift")'''),
    md("### Drift is not attack\nPost-hoc, the alarm is compared with the true attack share per window (labels used for this plot only)."),
    code('''Image(str(Path(cfg["paths"]["results_dir"]) / "figures" / "drift_vs_attack_share.png"))'''),
    code('res["drift_vs_attack"][["window_id", "status", "share_psi_major", "attack_share"]].round(3)'),
    md("""**Reading.** Windows containing large attack bursts raise the feature-drift alarm *without any benign change*, while gradual benign drift (new traffic mix late in the week) raises it with few attacks. The monitor cannot tell them apart from features alone - which is why adaptation is guarded (flag-rate hold) rather than triggered blindly."""),
])

nb("07_static_vs_adaptive_integration", "Static vs adaptive pipeline and integrated evaluation", "Member 4 - Lahsen Oufkir (integration)", [
    md("""**Purpose.** Compare three variants on identical windows with the same detector and the same label-free threshold rule:

| variant | updates |
|---|---|
| `static` | never |
| `adaptive_drift` | only on *confirmed* drift, subject to guards |
| `adaptive_periodic` | after every window (naive baseline), same guards |

Strictly causal: window *w* is scored by the model available before *w*."""),
    code(SETUP),
    code('''from src.drift_detection.run import run
res = run(cfg); print("detector:", cfg["adaptive"]["detector"], cfg["adaptive"]["metric"], "k =", res["k"])'''),
    md("### Overall (later windows)"),
    code('res["overall"][["variant", "n", "n_attack", "recall", "precision", "f1", "fpr", "pr_auc"]].round(3)'),
    code('res["by_coarse"][["variant", "window_name", "recall", "precision", "f1", "fpr", "pr_auc"]].round(3)'),
    md("### Update log - what the guards did"),
    code('lg = res["logs"]; lg[lg.action != "none"][["variant", "window_id", "action", "reason"]]'),
    code('lg[lg.variant == "adaptive_drift"][["window_id", "flag_rate", "threshold", "status", "confirmed_drift", "buffer_size", "action"]].round(3)'),
    md("### Per-window behaviour (dotted lines = model updates)"),
    code('''from IPython.display import Image
for f in ["adaptive_f1_by_window.png", "adaptive_fpr_by_window.png", "adaptive_thresholds.png"]:
    display(Image(str(Path(cfg["paths"]["results_dir"]) / "figures" / f)))'''),
    md("### Does adaptation help on the attacks it matters for?"),
    code('res["family_recall"].pivot_table(index="label_family", columns="variant", values="recall").round(3)'),
    code('Image(str(Path(cfg["paths"]["results_dir"]) / "figures" / "adaptive_pr_curves.png"))'),
    md("""### Integration with the other modules
The association-rule stage consumes the flagged flows of the k-NN detector to compute *emerging patterns*; the clustering stage profiles the same shared sample. All hand-offs go through the frozen schemas in `src/common/schemas.py`."""),
    code('''from src.common import schemas
preds = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "tables" / "adaptive_predictions.csv")
schemas.validate(preds, schemas.PREDICTIONS_SCHEMA, "adaptive_predictions"); print("schema OK; columns:", list(preds.columns))'''),
    md("""### How to read the comparison honestly
* The gain (or absence of gain) is judged per window and per family, not by a single average.
* Updates use **self-labelled normal traffic**: undetected attacks can be absorbed. Guards (anchor rows, flag-rate hold, threshold-ratio and anchor-FPR checks, rollback) limit this but cannot remove it - report any update that was rejected or rolled back.
* If static and adaptive are close, that is a legitimate finding: drift may be too mild, or the reference may already cover the later normal traffic."""),
])


def build():
    OUT.mkdir(exist_ok=True)
    paths = []
    for name, (title, owner, cells) in NB.items():
        n = nbf.v4.new_notebook()
        n.cells.append(nbf.v4.new_markdown_cell(f"# {title}\n_Owner: {owner}_"))
        for kind, src in cells:
            n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
        n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        p = OUT / f"{name}.ipynb"
        nbf.write(n, p)
        paths.append(p)
    return paths


def execute(paths):
    from nbclient import NotebookClient
    for p in paths:
        n = nbf.read(p, as_version=4)
        NotebookClient(n, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.write(n, p)
        print("executed", p.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    ps = build()
    print("wrote", len(ps), "notebooks")
    if a.execute:
        execute(ps)
