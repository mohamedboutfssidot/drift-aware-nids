"""Label-free feature subset for distance-based clustering / pattern mining.

Why a subset? Density-based clustering suffers from the curse of dimensionality (distances
concentrate as dimension grows) and redundant features silently over-weight one aspect of the
traffic. We therefore keep one *representative* feature per group of mutually correlated
features: hierarchical clustering of ``1 - |corr|`` on the reference window, cut into at most
``max_features`` groups, representative = the feature with the highest mean absolute
correlation to the other members of its group (the group "medoid").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def select_representative_features(X_ref: pd.DataFrame, max_features: int = 15) -> tuple[list[str], pd.DataFrame]:
    corr = X_ref.corr().fillna(0.0).abs()
    cols = list(corr.columns)
    if len(cols) <= max_features:
        return cols, pd.DataFrame({"feature": cols, "group": range(len(cols)), "representative": True})
    dist = 1.0 - corr.to_numpy()
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(np.clip((dist + dist.T) / 2, 0, None), checks=False), method="average")
    groups = fcluster(Z, t=max_features, criterion="maxclust")
    rows, chosen = [], []
    for g in sorted(set(groups)):
        members = [c for c, gg in zip(cols, groups) if gg == g]
        if len(members) == 1:
            rep = members[0]
        else:
            sub = corr.loc[members, members]
            rep = (sub.sum(axis=1) - 1.0).idxmax()
        chosen.append(rep)
        rows += [{"feature": m, "group": int(g), "representative": m == rep} for m in members]
    return chosen, pd.DataFrame(rows)
