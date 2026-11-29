# Methodology, thresholds and justifications

Every choice below is made **before** looking at attack performance, and is parameterised in `configs/config.yaml`.

## 1. Data and windows
* CIC-IDS2017, "TrafficLabelling" CSVs (they carry Flow ID, IPs, Timestamp and Label; the `MachineLearningCVE` version does not).
* Cleaning: unparseable timestamps, exact duplicates, rows with > 50% invalid cells; `Infinity`/`NaN` -> missing -> median of the reference window.
* Timestamp repair: day-first parsing; hours 1-7 are afternoon (no AM/PM in the files) -> +12 h.
* Features: drop constant, exact-duplicate and |r| > 0.95 columns (reference window, log space); `Destination Port` excluded as a label proxy.
* Transform: signed log1p (heavy-tailed rates/durations) then standard scaling fitted on the reference window.
* Windows: 10 half-day windows grouped into early (Mon-Tue), middle (Wed-Thu), later (Fri). Reference = Monday (documented attack-free).

## 2. k-NN and LOF (Member 2)
| Item | Choice | Why |
|---|---|---|
| k-NN score | distance to k-th reference neighbour | global isolation; simple, interpretable |
| LOF score | mean neighbour density / own density | local isolation; handles clusters of different density |
| Metrics | Euclidean and Manhattan (both reported) | Manhattan is less dominated by a single large deviation in high dimension |
| k | smallest k whose score ranking has Spearman >= 0.99 with the next k | label-free, avoids noisy tiny k and costly large k |
| Threshold | 99th percentile of scores of held-out reference rows | controls false alarms to ~1% on reference-like traffic |
| Scaling of cost | k-NN scoring is O(n_fit) per query; fit size capped (`anomaly.fit_size`) | stated in runtime table |

Metrics: precision, recall, F1, FPR, PR-AUC (primary under imbalance), ROC-AUC (secondary); per window, per coarse window, per attack family.
**Limits**: the threshold says nothing about recall; slow/low-volume attacks (infiltration, some web attacks, slowloris) can look normal in flow features.

## 3. Clustering (Member 3)
* Feature subset: one representative per correlated group (max 15) - density methods degrade in high dimension and redundant features double-weight a behaviour.
* **DBSCAN**: `min_samples = 2 * d` (Sander et al.), `eps` = elbow of the sorted k-distance curve; sensitivity grid around eps and min_samples to show stability.
* **AGNES**: runs on a sample (O(n^2)); linkages ward/average/complete/single compared by silhouette and cophenetic correlation; solutions with one cluster > 90% are rejected (chaining).
* Profiles use measured feature deviations; labels are compared **post hoc** (attack rate in noise vs clusters, purity, NMI, ARI).

## 4. Association rules (Member 3)
* Items = `feature=bin` from equal-frequency bins fitted on the reference window (3 bins; fewer for zero-inflated features).
* Apriori (default) or FP-Growth - identical itemsets (tested). Apriori is the default because it was measured faster here: 27 items, rules of length <= 3. On 30 000 transactions: Apriori 0.15 s vs FP-Growth 48 s (mlxtend 0.23.4, pandas 2.3.3) and 0.08 s vs 0.16 s (mlxtend 0.25, pandas 3.0). Apriori on 120 000 transactions: 1.2 s. Set `association_rules.algorithm: fpgrowth` to compare.
* Rule generation: single-item consequent, confidence >= 0.70, **lift >= 1.2**, no same-feature rules, redundant rules removed.
* Emerging patterns: support among k-NN-flagged flows / support overall (growth rate) - flags are unsupervised.

## 5. Drift (Member 4)
| Indicator | Threshold | Justification |
|---|---|---|
| PSI per feature | 0.10 warn / 0.25 major | standard model-monitoring levels |
| KS statistic | >= 0.20 as effect size | p-values are meaningless at n ~ 10^4 |
| JS divergence | >= 0.10 | bounded [0,1], symmetric |
| Window status | drift if >= 30% of features major (warn at 15%) | one noisy feature must not trigger a refit |
| Confirmation | 2 consecutive drift windows | ignore single bursts |

**Feature drift vs concept drift.** Feature drift = P(X) changes (measured). Concept drift = P(y|X) changes (not observable without feedback labels). The alarm is a proxy; attack bursts also move P(X). The report must state this and show the drift-vs-attack-share plot.

## 6. Static vs adaptive
Variants: `static`, `adaptive_drift`, `adaptive_periodic` (naive baseline). Update = refit on 50% anchor rows (original reference) + recent predicted-normal rows; threshold recomputed with the same percentile rule on reference + recent calibration rows.

Guards: flag-rate hold (> 20%), min buffer, cooldown (2 windows), threshold ratio in [0.5, 2], anchor false-alarm check (<= 3x target), probation rollback (new model flags > 3x old on next window).
**Known risk**: self-training can absorb undetected attacks (poisoning). Report rejected/rolled-back updates, and per-family recall, not just averages.

## 7. Evaluation protocol
1. Fix predictions on disk. 2. Read labels. 3. Report per window / coarse window / family. 4. Calibration check on reference hold-out. 5. Compare variants on identical rows.
Report effect sizes with caution: one capture week, one run per seed - differences of a few points are not evidence.
