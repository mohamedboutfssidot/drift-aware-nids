# Adaptive Network Intrusion Detection Using Unsupervised Data Mining

Advanced Data Mining project - **CIC-IDS2017**, k-NN / LOF, DBSCAN / AGNES, association rules, drift
detection and a guarded static-vs-adaptive pipeline.

> **Research question.** Does a distance-based intrusion detector fitted once on early (Monday) traffic
> degrade on later windows, and does drift-triggered, guarded adaptation help without absorbing attacks?

## Team and ownership

| # | Member | Module | Code | Notebooks |
|---|---|---|---|---|
| 1 | Oussama | Data engineering | `src/preprocessing/`, `src/common/` | 01, 02 |
| 2 | Mohamed El Masoudi | k-NN and LOF | `src/anomaly_detection/` | 03 |
| 3 | Mohamed Boutfsi | Clustering and association rules | `src/clustering/`, `src/association_rules/` | 04, 05 |
| 4 | Lahsen Oufkir | Drift detection and integration | `src/drift_detection/`, `src/evaluation/` | 06, 07 |

## Getting started, step by step

Follow the steps in order. Steps 1-5 need no dataset and take about 15 minutes; step 6 is where the real data comes in.
`make` is **not** required (it does not exist on Windows): everything runs through `python nids.py`.

### Step 1 - Prerequisites
* Python **3.10 or newer** (`python --version`).
* About **16 GB of RAM** for the full dataset (about 6 GB at peak during preprocessing), and **10 GB of free disk**.
* The project folder unzipped somewhere, e.g. `C:\Users\you\Desktop\Data Mining\adaptive-nids`.

### Step 2 - Create the environment and install the packages
Open a terminal **in the project folder**.

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\activate          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
macOS / Linux:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
The prompt shows `(.venv)` when the environment is active. Re-activate it (same line) every time you open a new terminal.

### Step 3 - Check the installation
```
python nids.py check
```
All packages must show `ok`. At this point `data/raw: 0 CSV file(s)` is expected. (The very first run can take a few seconds to import scikit-learn: wait, do not interrupt.)

### Step 4 - Run the smoke test on synthetic data (optional but recommended)
```
python nids.py smoke
```
It generates a small CIC-IDS2017-*like* dataset and runs all six stages in 2-4 minutes, writing to separate folders (`data/synthetic`, `results/synthetic`). It proves your installation works. **Its numbers are meaningless: never use them in the report.**

### Step 5 - Look at the dashboard
```
python nids.py dashboard
```
A browser tab opens on <http://localhost:8501>. A yellow banner reminds you that these are synthetic results. Stop it with `Ctrl+C`.

### Step 6 - Download and install the real dataset (CIC-IDS2017)
1. Open <https://www.unb.ca/cic/datasets/ids-2017.html> and click **Download this dataset** at the bottom of the page (a short form may be asked).
2. Download **`GeneratedLabelledFlows.zip`** (the labeled flows). Do **not** use `MachineLearningCSV.zip`: it has no timestamp and no flow id, which the chronological windows need.
3. Unzip it. You get a folder `TrafficLabelling` with 8 `.csv` files (Monday ... Friday, about 1 GB in total).
4. Copy the 8 `.csv` files **directly** into `data/raw/` (no sub-folder):
```
data/raw/
    Monday-WorkingHours.pcap_ISCX.csv
    Tuesday-WorkingHours.pcap_ISCX.csv
    Wednesday-workingHours.pcap_ISCX.csv
    Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    Friday-WorkingHours-Morning.pcap_ISCX.csv
    Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```
File names may differ slightly: the pipeline reads every `*.csv` in the folder.
5. Verify: `python nids.py check` must now show **8 CSV file(s)**.
6. Cite the dataset in the report: Sharafaldin, Habibi Lashkari, Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018.

### Step 7 - First real run on a small part of the data
Open `configs/config.yaml`, find the `data:` block and set:
```yaml
data:
  max_rows_per_file: 50000     # quick trial: first 50 000 rows of each file
```
Then run:
```
python nids.py pipeline
```
This takes a few minutes. If it fails, copy the error message to the team: a trial is exactly meant to reveal format problems early.
Caution: with a truncated trial the windows contain fewer attacks, so read the numbers as a test only.

### Step 8 - Full run on the whole dataset
Set the value back to `null` in `configs/config.yaml`:
```yaml
  max_rows_per_file: null
```
and run `python nids.py pipeline` again. Expect a long run: preprocessing alone took about 1 minute per million rows in our tests on synthetic data (the real dataset has about 2.8 million rows), plus a few minutes for the other stages, and about 6 GB of RAM at peak. These figures were not measured on the real files. Real results are written to `results/` and `docs/generated/`.

### Step 9 - Read the results
```
python nids.py dashboard
```
In the sidebar, choose **"Données réelles (configs/config.yaml)"** in the list "Jeu de résultats". Only these results can go into the report. Files: `results/summary.md` (text summary), `results/metrics/`, `results/tables/`, `results/figures/`, notebooks `notebooks/01..07`.

### Other commands
| Command | What it does |
|---|---|
| `python nids.py check` | verifies the packages and the CSV files in `data/raw/` |
| `python nids.py smoke` | full chain on synthetic data, separate folders |
| `python nids.py pipeline` | the six stages on real data |
| `python nids.py stage drift` | one stage only: `preprocess anomaly clustering rules drift summary` |
| `python nids.py compare [clustering\|rules]` | algorithm and parameter comparison (member 3): `results/metrics/clustering_algorithm_*.csv`, `rules_*.csv` |
| `python nids.py dashboard` | Streamlit dashboard |
| `python nids.py notebooks [--execute]` | regenerate (and run) the 7 notebooks |
| `python nids.py test` | the 39 tests |

### Troubleshooting
| Message | Cause and fix |
|---|---|
| `make : ... n'est pas reconnu` | `make` does not exist on Windows: use `python nids.py ...` |
| `.venv\Scripts\activate` refused | `Set-ExecutionPolicy -Scope Process Bypass`, then activate again |
| `FileNotFoundError: No CSV files matching '*.csv' in ...data\raw` | step 6 not done: CSVs are not directly in `data/raw/` |
| `KeyError: column 'Timestamp' missing` | you downloaded `MachineLearningCSV.zip`: use `GeneratedLabelledFlows.zip` |
| `MemoryError` or the computer freezes | set `data.max_rows_per_file` (step 7), or use a machine with more RAM |
| Dashboard shows "Aucun résultat" | the pipeline has not run yet for the chosen result set: `python nids.py pipeline` |
| `ModuleNotFoundError` | the environment is not active (`(.venv)` missing) or step 2 was not completed |

The `Makefile` is kept as a shortcut for Linux/macOS only.

## Repository layout

```
configs/            config.yaml (all parameters) - synthetic.yaml (smoke test, separate paths)
data/raw/           CIC-IDS2017 CSVs (not versioned)         data/processed/   frozen shared interface
src/common/         config, FROZEN data interface, schemas, manifests
src/preprocessing/  loader, quality, windows, fitted pipeline, EDA, report generator, synthetic generator
src/anomaly_detection/  detectors (k-NN, LOF), label-free grid, thresholds, run
src/clustering/     feature subset, DBSCAN (k-distance), AGNES (linkages), profiling, run
src/association_rules/  discretiser, Apriori/FP-Growth, rule filtering, run
src/drift_detection/    PSI/KS/JS indicators, monitor, static vs adaptive pipelines, run
src/evaluation/     metrics, plots, auto summary
notebooks/          01..07 (one per deliverable)             tests/   39 tests (pytest)
results/            metrics/ tables/ figures/ manifests/ summary.md     docs/   methodology + generated reports
scripts/            run_pipeline.py, build_notebooks.py, make_synthetic_cicids.py
dashboard/          app.py (Streamlit)        nids.py   cross-platform launcher (replaces make)
```

## Methodological rules enforced by the code

1. **Chronological windows** (early = Mon-Tue, middle = Wed-Thu, later = Fri; 10 half-day windows). No random split.
2. **Fit on the reference window only**: scaler, imputation, correlation filter, discretisation bins, detector, threshold, drift reference.
3. **Labels never reach a model.** `features.parquet` has none; `assert_no_leakage` blocks label/ID/time columns; prediction tables are schema-checked to carry no label; `load_labels` is called only after predictions are written to disk.
4. **Label-free hyper-parameter choices** (k by ranking stability, DBSCAN eps by k-distance elbow, AGNES by silhouette with a chaining guard, threshold = reference percentile). All rules are declared in the code and docs *before* evaluation.
5. **Strict causality** in the adaptive loop: window *w* is scored by the model available before *w*.
6. **Everything configurable and logged**: seed, parameters and software versions in `results/manifests/*.json`.

## Shared interface (Member 1 -> 2, 3, 4)

`data/processed/` : `features.parquet` (scaled, no labels), `meta.parquet` (timestamp, windows), `labels.parquet`
(evaluation only), `feature_list.json`, `pipeline.joblib`, `manifest.json`. Load with
`src.common.data_interface.load_experiment_data(cfg)` - same deterministic sample for everyone.
Exchanged result tables are validated by `src/common/schemas.py`.

## Honest scope statement

* Synthetic data exists only to test code paths. **Never quote its numbers.**
* Feature drift is measurable without labels; **concept drift is not** - a feature alarm is a proxy, and attack bursts also raise it (see notebook 06).
* Adaptation here is self-training on predicted-normal traffic: attacks that evade detection can be absorbed. Guards reduce, not remove, that risk (see `docs/methodology.md`).
* Unsupervised anomaly detection flags *unusual* traffic, which is not always *malicious* traffic.

## Documentation

`docs/architecture.md` - design and data flow - `docs/methodology.md` - methods, thresholds and justifications -
`docs/team_workflow.md` - deadlines, hand-offs, definition of done - `docs/reproducibility.md` -
`docs/generated/` - preprocessing report and data dictionary (created by the pipeline).
