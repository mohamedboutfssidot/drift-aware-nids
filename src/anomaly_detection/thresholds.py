"""Label-free threshold policies.

Policy used by the project (declared BEFORE any evaluation): the threshold is the q-th
percentile of the anomaly scores of *held-out reference-window* rows ("calibration" rows,
disjoint from the rows used to fit the detector).  Consequence: on reference-like traffic
the expected false-alarm rate is ``1 - q/100``.

Limitations (documented in docs/distance_comparison.md):
* it assumes the reference window is representative of normal traffic (and nearly attack-free);
* it says nothing about the *attack* detection rate - that is only measured afterwards;
* traffic that is merely unusual (new but benign service, backup job...) will be flagged: an
  anomaly is not automatically malicious.
"""
from __future__ import annotations

import numpy as np


def percentile_threshold(calib_scores, percentile: float) -> float:
    s = np.asarray(calib_scores, dtype="float64")
    s = s[np.isfinite(s)]
    if len(s) == 0:
        raise ValueError("no finite calibration scores")
    return float(np.percentile(s, percentile))


def decide(scores, threshold: float) -> np.ndarray:
    return (np.asarray(scores) > threshold).astype("int8")
