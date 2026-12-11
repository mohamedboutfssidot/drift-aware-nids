# Team workflow, hand-offs and definition of done

Code for all four members is already in place and tested on synthetic data. Each member now
**runs it on the real data, inspects the results, tunes within the rules, and writes the report section**.

## Deadlines and where the deliverable lives

### 1. Oussama - Data engineering (`src/preprocessing`, notebooks 01-02)
| Date | Deliverable | Where |
|---|---|---|
| Nov 28 | Inventory, data dictionary draft, EDA | notebook 01, `docs/generated/data_dictionary.md` |
| Dec 1 | Cleaned dataset, preprocessing code, windows | `python nids.py stage preprocess`, `data/processed/` |
| Dec 4 | Final shared pipeline + report | `pipeline.joblib`, `docs/generated/preprocessing_report.md` |
| Dec 9 | Final notebooks, docs, reproducibility | notebooks 01-02, `docs/reproducibility.md` |

### 2. Mohamed El Masoudi - k-NN and LOF (`src/anomaly_detection`, notebook 03)
Nov 28 methodology -> `docs/methodology.md` section 2. Dec 1 prototypes -> `detectors.py`. Dec 4 results ->
`results/metrics/anomaly_detection_*.csv`. Dec 7 comparison + error analysis -> notebook 03. Dec 9 report section.

### 3. Mohamed Boutfsi - Clustering and rules (`src/clustering`, `src/association_rules`, notebooks 04-05)
Nov 28 methodology -> `docs/methodology.md` sections 3-4. Dec 1 DBSCAN prototype, AGNES feasibility, transactions. Dec 4 DBSCAN/AGNES results and Apriori rules (FP-Growth compared; Apriori kept, identical itemsets and much faster).
Dec 7 cluster analysis + rules + algorithm and threshold comparison (`python nids.py compare`) -> `results/tables/cluster_profiles.csv`, `association_rules.csv`, `association_rules_emerging.csv`, `results/metrics/clustering_algorithm_*.csv`, `rules_*.csv`, `docs/cluster_analysis.md`. Dec 9 executed notebooks 04-05 and report section.

### 4. Lahsen Oufkir - Drift and integration (`src/drift_detection`, `src/evaluation`, notebooks 06-07)
Nov 28 protocol -> section 5-7. Dec 1 monitor + threshold justification. Dec 4 static vs adaptive prototype.
Dec 7 integrated evaluation, plots, adaptation analysis. Dec 9 final integration + architecture + report section.

## Hand-off contracts (frozen)
| From -> to | Contract |
|---|---|
| 1 -> 2, 3, 4 | `data_interface.load_experiment_data(cfg)`; never read `labels.parquet` before predictions exist |
| 2 -> 3, 4 | `results/tables/anomaly_predictions.csv`, schema `PREDICTIONS_SCHEMA` |
| 3 -> 4 | `cluster_assignments.csv` (`CLUSTER_ASSIGNMENT_SCHEMA`), `association_rules.csv` |
| 4 -> report | `results/metrics/static_vs_adaptive_*.csv`, figures, `results/summary.md` |

## Git rules
* Branch per member (`feat/knn-lof`, `feat/clustering`, ...); PR into `main`, one reviewer from another module.
* Do not edit `src/common/` without telling the team: it defines the frozen interface. Bump `interface_version` if you must.
* Parameters change in `configs/config.yaml` only, never hard-coded; commit the manifest of the run you report.
* Never commit `data/raw`, `data/processed`, `results/` large files (see `.gitignore`).

## Definition of done (per module)
1. `pytest` green. 2. Stage runs on real data from a clean checkout with one command. 3. Notebook executes top to bottom.
4. Every hyper-parameter choice is justified in the report **without referring to attack labels**. 5. Limits stated (what the method cannot do).
6. Report section cites only numbers produced from real data and present in `results/`.

## Integration checklist (Dec 7-9)
- [ ] same `config.yaml` and seed used by all stages  - [ ] no label column in any exported prediction table
- [ ] drift-vs-attack plot discussed  - [ ] per-family recall discussed  - [ ] rejected/rolled-back updates listed
- [ ] runtime table included  - [ ] synthetic results excluded from the report