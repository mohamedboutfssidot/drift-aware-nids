# Results summary (auto-generated)

Config: `C:\Users\MOHAMED\Desktop\Data Mining\adaptive-nids\configs\config.yaml` - seed 42


## k-NN / LOF (later windows, retrospective labels)

| method | n_attack | precision | recall | f1 | fpr | pr_auc | roc_auc |
|---|---|---|---|---|---|---|---|
| knn_euclidean_k200 | 12053 | 0.546 | 0.106 | 0.177 | 0.016 | 0.413 | 0.858 |
| knn_manhattan_k200 | 12053 | 0.247 | 0.035 | 0.061 | 0.019 | 0.382 | 0.845 |
| lof_euclidean_k200 | 12053 | 0.419 | 0.126 | 0.193 | 0.031 | 0.331 | 0.75 |
| lof_manhattan_k200 | 12053 | 0.513 | 0.19 | 0.278 | 0.032 | 0.393 | 0.789 |


False-alarm rate on held-out reference rows (target = 1 - percentile/100):

| method | n | fpr |
|---|---|---|
| knn_euclidean_k200 | 5111 | 0.01 |
| knn_manhattan_k200 | 5111 | 0.012 |
| lof_euclidean_k200 | 5111 | 0.01 |
| lof_manhattan_k200 | 5111 | 0.009 |


## Clustering (post-hoc label comparison)

| algorithm | noise_share | attack_rate_overall | attack_rate_in_noise | weighted_purity | nmi_family | ari_family |
|---|---|---|---|---|---|---|
| agnes | 0.0 | 0.115 | nan | 0.895 | 0.136 | 0.009 |
| dbscan | 0.003 | 0.12 | 0.101 | 0.892 | 0.092 | -0.019 |


## Association rules: 181 exported (top 10 by lift)

| antecedent | consequent | support | confidence | lift |
|---|---|---|---|---|
| Fwd IAT Min=mid & Fwd Packet Length Min=high | Bwd IAT Total=mid | 0.1 | 0.881 | 3.54 |
| Flow IAT Min=low & Fwd Packet Length Min=high | Bwd IAT Total=mid | 0.118 | 0.87 | 3.496 |
| Bwd Packets/s=high & Fwd Packet Length Min=high | Bwd IAT Total=mid | 0.098 | 0.809 | 3.252 |
| Flow Bytes/s=mid & Flow IAT Min=high | Bwd Packets/s=mid | 0.097 | 0.933 | 3.236 |
| Bwd Packets/s=high & Fwd IAT Min=mid | Bwd IAT Total=mid | 0.1 | 0.804 | 3.232 |
| Bwd Packets/s=mid & Fwd Packet Length Min=high | Flow Bytes/s=mid | 0.148 | 0.942 | 3.226 |
| Bwd IAT Total=mid & Bwd Packets/s=mid | Flow Bytes/s=mid | 0.081 | 0.941 | 3.223 |
| Flow Bytes/s=mid & Fwd IAT Min=low | Bwd Packets/s=mid | 0.117 | 0.92 | 3.192 |
| Flow Bytes/s=high & Fwd Packet Length Min=high | Bwd IAT Total=mid | 0.081 | 0.778 | 3.126 |
| Bwd IAT Total=low & Flow Bytes/s=mid | Bwd Packets/s=mid | 0.094 | 0.887 | 3.076 |


## Emerging rules (over-represented among flagged flows): 42 exported (top 10 by growth rate)

| antecedent | consequent | support_flagged | support_all | growth_rate | lift |
|---|---|---|---|---|---|
| Flow Bytes/s=low & min_seg_size_forward=low | Bwd Packets/s=low | 0.738 | 0.156 | 4.717 | 2.315 |
| Flow Bytes/s=low & Flow IAT Min=mid | Bwd Packets/s=low | 0.315 | 0.07 | 4.474 | 2.081 |
| Bwd IAT Total=high & Flow Bytes/s=low | Bwd Packets/s=low | 0.792 | 0.177 | 4.462 | 2.581 |
| Bwd IAT Total=high & Bwd Packets/s=low | Flow Bytes/s=low | 0.792 | 0.177 | 4.462 | 2.526 |
| Bwd IAT Total=high & Fwd IAT Min=low | Flow IAT Min=low | 0.241 | 0.056 | 4.264 | 2.135 |
| Bwd Packets/s=low & Fwd IAT Min=low | Flow IAT Min=low | 0.233 | 0.057 | 4.12 | 2.148 |
| Fwd Packet Length Min=low & min_seg_size_forward=low | Bwd IAT Total=high | 0.563 | 0.14 | 4.029 | 2.407 |
| Bwd IAT Total=high & Flow Bytes/s=low | Fwd Packet Length Min=low | 0.614 | 0.156 | 3.933 | 1.893 |
| Bwd IAT Total=high & Bwd Packets/s=low | Fwd Packet Length Min=low | 0.61 | 0.162 | 3.771 | 1.934 |
| Bwd Packets/s=low & Flow IAT Min=mid | Fwd Packet Length Min=low | 0.281 | 0.075 | 3.764 | 1.82 |


## Rules, post-hoc attack rate (top 50 per ranking, labels used only after export)

| ranking | n_rules | mean_posthoc_attack_rate | baseline_attack_rate |
|---|---|---|---|
| growth_rate | 42 | 0.222 | 0.121 |
| lift | 50 | 0.034 | 0.121 |


## Static vs adaptive (later windows)

| variant | recall | precision | f1 | fpr | pr_auc |
|---|---|---|---|---|---|
| adaptive_drift | 0.106 | 0.546 | 0.177 | 0.016 | 0.413 |
| adaptive_periodic | 0.107 | 0.473 | 0.175 | 0.021 | 0.364 |
| static | 0.106 | 0.546 | 0.177 | 0.016 | 0.413 |


By coarse window:

| variant | window_name | recall | precision | f1 | fpr |
|---|---|---|---|---|---|
| adaptive_drift | early | 0.0 | 0.0 | nan | 0.014 |
| adaptive_drift | later | 0.001 | 0.011 | 0.002 | 0.031 |
| adaptive_drift | middle | 0.217 | 0.792 | 0.341 | 0.01 |
| adaptive_periodic | early | 0.0 | 0.0 | nan | 0.015 |
| adaptive_periodic | later | 0.001 | 0.007 | 0.002 | 0.048 |
| adaptive_periodic | middle | 0.22 | 0.739 | 0.339 | 0.013 |
| static | early | 0.0 | 0.0 | nan | 0.014 |
| static | later | 0.001 | 0.011 | 0.002 | 0.031 |
| static | middle | 0.217 | 0.792 | 0.341 | 0.01 |


Update / guard events:

| variant | window_id | action | reason |
|---|---|---|---|
| adaptive_periodic | 2 | update | refit on 9900 anchor + 7872 recent rows; threshold 6.991->6.385 |
| adaptive_periodic | 3 | hold | cooldown |
| adaptive_periodic | 4 | hold | cooldown |
| adaptive_periodic | 5 | update | refit on 9900 anchor + 8080 recent rows; threshold 6.385->6.343 |
| adaptive_periodic | 6 | hold | cooldown |
| adaptive_periodic | 7 | hold | cooldown |
| adaptive_periodic | 8 | update | refit on 9900 anchor + 8080 recent rows; threshold 6.343->6.334 |
| adaptive_periodic | 9 | hold | cooldown |
