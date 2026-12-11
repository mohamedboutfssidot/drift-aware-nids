# Architecture

```
 data/raw/*.csv ──► [1 preprocessing] ──► data/processed/ (FROZEN INTERFACE)
                         │                  features | meta | labels | pipeline | manifest
                         ▼
                shared experiment sample  (seeded, window-stratified, roles: fit/calib/holdout/test)
                 │              │                         │
        [2 k-NN / LOF]   [3a clustering]          [3b association rules]
   predictions.csv ──┐   assignments, profiles        rules.csv, emerging rules ◄── flagged flows of [2]
                     │   + compare (algorithms, thresholds)
                     ▼
              [4 drift monitor] ── PSI/KS/JS per window vs current reference
                     │
              [4 static | adaptive_drift | adaptive_periodic]  (guards, rollback)
                     ▼
        retrospective evaluation (labels read HERE, after predictions are fixed)
                     ▼
        results/metrics, tables, figures, summary.md  ──►  notebooks 01..07  ──►  report
```

## Modules and responsibilities

| Module | Input | Output | Does NOT do |
|---|---|---|---|
| `preprocessing` | raw CSVs | frozen interface, report, dictionary | model fitting |
| `anomaly_detection` | features + roles | `anomaly_predictions.csv`, grid, metrics | read labels before predictions are saved |
| `clustering` | features | `cluster_assignments.csv`, profiles, algorithm comparison (`clustering_algorithm_*.csv`) | name clusters from labels |
| `association_rules` | features (+ flags of module 2) | `association_rules.csv`, `association_rules_emerging.csv`, sensitivity (`rules_*.csv`) | claim causation |
| `drift_detection` | features, windows | monitor tables, update log, predictions | confirm concept drift |
| `evaluation` | predictions + labels | metrics, figures, summary | train anything |

## Key design decisions

* **Frozen data interface** (`src/common/data_interface.py`): one loader, one sample, one leakage guard for all members; changes require a version bump in `manifest.json`.
* **Roles in the reference window**: `fit` (build detector) / `calib` (threshold) / `holdout` (measure calibration). Never reuse rows across roles.
* **row_key** = `file_id * 10^7 + source_row` gives a stable join key across every table.
* **Config inheritance** (`extends:`): `synthetic.yaml` overrides paths, so synthetic and real outputs can never mix.
* **Adaptive loop is a pure function of past windows**: `run_variant` returns predictions and a log; nothing reads labels.

## Adaptive update guards

```
window scored ─► drift status ─► trigger? ─► HOLD if flag-rate > max / buffer small / cooldown
                                    │
                                    ▼ refit (anchor + recent predicted-normal rows)
                           REJECT if threshold ratio or anchor-FPR check fails
                                    │
                                    ▼ update ─► probation next window ─► ROLLBACK if flag rate explodes
```