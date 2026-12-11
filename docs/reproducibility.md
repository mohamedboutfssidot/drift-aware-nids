# Reproducibility instructions

1. **Environment** - Python 3.10+; `pip install -r requirements.txt` (versions pinned as minimums; exact versions of each run are written to `results/manifests/*.json` and `data/processed/manifest.json`).
2. **Data** - follow `data/README.md`; place the 8 "TrafficLabelling" CSVs in `data/raw/`.
3. **Run** - `python nids.py pipeline` (equivalent: `python scripts/run_pipeline.py --stage all`). Stages are idempotent and deterministic: the seed (`project.seed`) drives sampling, role splits and every stochastic step through `rng_for(cfg, salt)`.
3b. **Comparisons (Member 3)** - `python nids.py compare` (or `compare clustering` / `compare rules`) runs the algorithm and parameter comparison after the pipeline; it writes `results/metrics/clustering_algorithm_*.csv` and `rules_*.csv`.
4. **Check** - `python nids.py test`; then `python nids.py dashboard`, `results/summary.md` and the notebooks.
5. **Notebooks** - `python nids.py notebooks --execute` re-runs them top to bottom with the active config (`NIDS_CONFIG` env var selects another config).
6. **Smoke test** - `python nids.py smoke` uses synthetic data and separate output folders (`data/synthetic`, `results/synthetic`); nothing from it may be reported.

## What is deterministic
Sampling, fit/calib/holdout roles, DBSCAN/AGNES/k-NN/LOF, discretisation, rules, drift indicators, adaptive updates.

## What can vary
Wall-clock timings (reported as indicative), and results across library versions (compare the manifest). Multi-core k-NN gives identical neighbours but may change tie order.

## Changing the experiment
Edit `configs/config.yaml` only (reference window, window grouping, percentile, grids, drift thresholds, update guards), re-run, and commit the new manifest next to the results you report.