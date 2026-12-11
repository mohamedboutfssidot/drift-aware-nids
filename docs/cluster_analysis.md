# Cluster analysis (Member 3)

Scope: DBSCAN and AGNES on the shared processed data, with a comparison against k-means, Gaussian mixture and HDBSCAN. Association rules are summarised at the end. All numbers come from the real run (`results/metrics`, `results/tables`, `results/manifests`), not from the synthetic data.

## 1. Data and samples

- Input: 2,830,540 flows described by 39 scaled variables (log transform and standardisation fitted on the Monday reference only). Labels, IPs and destination port are never inputs.
- Time: 10 half-day windows grouped into three periods: early (Mon-Tue), middle (Wed-Thu), later (Fri). Monday is the reference.
- Samples (seed 42, spread over all windows): 30,000 flows for DBSCAN, 3,000 for AGNES and for the algorithm comparison, 100,000 for the rules. AGNES needs an n x n distance matrix (about 72 MB for 3,000 flows, about 64 TB for 2.83 M), hence the sample.

## 2. Feature subset

39 variables are grouped by correlation (hierarchical clustering of 1-|corr|, cut into 15 groups) and one representative per group is kept: **15 variables** (`results/tables/clustering_feature_groups.csv`). Reason: correlated variables count twice in a Euclidean distance, and distances lose meaning in high dimension. Checked with 10 and 20 variables: same conclusions.

## 3. DBSCAN

- Metric: Euclidean. `min_samples` = 2 x 15 = 30 (Sander et al. rule).
- `eps` = elbow of the sorted 30-th neighbour distance curve = **2.657** (`results/figures/dbscan_kdistance.png`).
- Result: 9 clusters, 0.33 % noise, largest cluster 82 % of the sample.
- Sensitivity (`dbscan_sensitivity.csv`): eps x 0.6 gives 20 clusters with the largest at 38 %. The elbow value is kept because it was fixed before looking at results; the effect is listed as a limit.

## 4. AGNES

- Linkages tested: ward, average, complete, single; k from 2 to 20.
- A solution is rejected if one cluster holds 90 % or more of the flows (chaining; this is what single linkage does).
- Choice: **ward, k = 20**, silhouette 0.40 (`agnes_linkage_comparison.csv`, `agnes_dendrogram.png`).

## 5. Algorithm comparison (label-free selection)

455 configurations (149 with 10 variables, 149 with 15, 157 with 20). A configuration is valid if it has at least 2 clusters, a largest cluster under 90 % and noise at most 30 %. Score = silhouette x (1 - noise share). Stability = mean ARI between two 80 % subsamples, 5 repeats. Labels are not used.

| Algorithm | Best setting (15 variables) | Clusters | Noise | Score | Stability (ARI) |
|---|---|---|---|---|---|
| HDBSCAN | min size 20 | 30 | 22 % | 0.444 | 0.85 |
| DBSCAN | eps x 0.3, min_samples 10 | 38 | 20 % | 0.428 | 0.89 |
| k-means | k = 20 | 20 | 0 % | 0.421 | 0.79 |
| AGNES | ward, k = 20 | 20 | 0 % | 0.411 | 0.89 |
| Gaussian mixture | k = 10 | 10 | 0 % | 0.342 | 0.71 |

Reading: the four best algorithms are within about 0.03 of each other; the Gaussian mixture is clearly worse. DBSCAN and AGNES are the most stable. They are kept because they are required and are not worse than the alternatives. The best settings sit at the edge of the grids, so there is no natural number of clusters: the traffic looks like a continuum. The covered-silhouette correction was added after seeing that DBSCAN could raise its silhouette by declaring more flows noise; this is disclosed, and no label was used.

## 6. Cluster profiles (label-free)

`results/tables/cluster_profiles.csv` gives, per cluster: size, share, share in early/middle/later periods and the variables that deviate most from the mean (z-score). No attack category is assigned while building clusters.

## 7. Post-hoc comparison with labels (only after the clusters were fixed)

- Agreement with attack families is weak: NMI 0.09 (DBSCAN) and 0.14 (AGNES), up to 0.21 across settings. Purity 0.89, against 0.88 for a model that always answers "normal".
- DBSCAN noise holds 10 % attacks, below the 12 % average: noise is not a reliable attack signal.
- Some clusters appear in one period only. DBSCAN 7 (353 flows, 100 % attack, all DoS, 0/100/0 % in early/middle/later), AGNES 0 (31 flows, same profile) and DBSCAN 6 (34 flows, 56 % attack, 35/62/3 %). They line up with the Wednesday DoS traffic, so a change of traffic type shows up as new clusters.

## 8. Association rules (summary)

12 variables, 3 bins from the reference (31 items), Apriori (min support 0.05, max length 3, min confidence 0.70, min lift 1.2): 1,615 rules, 181 kept after redundancy filtering. Emerging rules (growth rate at least 1.5 among detector-flagged flows, label-free): 42. After the fact, rules ranked by lift cover 3.4 % attack flows (base 12.1 %), emerging rules 22.2 %. Over 108 threshold combinations the enrichment is above 1 in 107 (median 1.70). Apriori and FP-Growth give the same 1,566 itemsets on 2,000 flows (0.04 s against 11.9 s).

## 9. Limits

- Samples are small compared with 2.83 M flows; the rules were not tested on the full data.
- Best settings at the edge of the grids; with the elbow eps one cluster holds 82 % of the sample.
- Two choices were made after seeing results (covered silhouette, ranking of rules), without labels.
- Clusters do not follow attack families; rules describe what the detector flags (78 % of flows under emerging rules are normal), not attacks.
- Not tested: OPTICS, k-medoids, other distances. The growth-rate threshold was not varied.

## 10. Reproduce

```
python nids.py stage clustering
python nids.py stage rules
python nids.py compare
```

Python 3.10.8, pandas 2.3.3, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, mlxtend 0.23.4, seed 42.
