"""Static vs adaptive detection pipeline (label-free, strictly causal).

Variants
--------
* ``static``          : model + threshold fitted once on the reference window, never changed.
* ``adaptive_drift``  : refit only when a *confirmed* drift alarm fires (and guards allow it).
* ``adaptive_periodic``: refit after every window (naive baseline, same guards) - shows what
                          drift-triggering buys compared to blind continual updating.

Causality: window w is scored with the model available BEFORE seeing w; any update decided
after w only affects w+1. No label is read anywhere in this module.

Update recipe (self-training on predicted-normal traffic)
---------------------------------------------------------
new fit set  = anchor rows (original reference, ``anchor_fraction``) + recently accepted
               (predicted normal) rows;  new threshold = same percentile rule, computed on
               calibration rows = original reference calibration rows + a held-out part of the
               accepted rows.

Guards (each blocks or reverts an update, and is logged):
* HOLD     flag rate of the window > ``max_flag_rate``  (attack burst / poisoning risk)
* HOLD     accepted buffer too small
* COOLDOWN too soon after the previous update
* REJECT   new/old threshold ratio outside [1/r, r]
* REJECT   new model flags too many ORIGINAL reference calibration rows (it forgot "normal")
* ROLLBACK on the window after an update, the new model flags > ratio x what the old one would

Known risk, stated plainly: if attacks slip under the threshold they enter the buffer and the
model slowly learns them as normal (poisoning). The anchor, the flag-rate hold and the anchor
FPR check limit this; they do not eliminate it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..anomaly_detection.detectors import make_detector
from ..anomaly_detection.grid import reference_arrays
from ..anomaly_detection.thresholds import percentile_threshold
from ..common.config import rng_for
from .indicators import feature_drift_table
from .monitor import confirm, window_summary

VARIANTS = ("static", "adaptive_drift", "adaptive_periodic")


@dataclass
class ModelState:
    det: object
    thr: float
    fit_keys: pd.Index
    calib_keys: pd.Index
    drift_ref: pd.DataFrame


@dataclass
class RunResult:
    predictions: pd.DataFrame
    log: pd.DataFrame
    drift_features: pd.DataFrame = field(default_factory=pd.DataFrame)


def _fit_state(cfg, X, kind, k, metric, fit_keys, calib_keys, drift_ref) -> ModelState:
    a = cfg["anomaly"]
    det = make_detector(kind, k, metric, a["n_jobs"]).fit(X.loc[fit_keys].to_numpy())
    thr = percentile_threshold(det.score_samples(X.loc[calib_keys].to_numpy()), a["threshold"]["percentile"])
    return ModelState(det, thr, fit_keys, calib_keys, drift_ref)


def run_variant(cfg: dict, X: pd.DataFrame, meta: pd.DataFrame, variant: str, k: int,
                kind: str | None = None, metric: str | None = None) -> RunResult:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    ad, dr, a = cfg["adaptive"], cfg["drift"], cfg["anomaly"]
    up = ad["update"]
    kind, metric = kind or ad["detector"], metric or ad["metric"]
    q = float(a["threshold"]["percentile"])
    expected_fpr = 1 - q / 100.0

    ref_fit, ref_calib = reference_arrays(cfg, X, meta)
    ref_ids = set(cfg["windows"]["reference_window_ids"])
    drift_ref0 = X[meta["window_id"].isin(ref_ids)]
    state = _fit_state(cfg, X, kind, k, metric, ref_fit, ref_calib, drift_ref0)

    test_meta = meta[~meta["window_id"].isin(ref_ids) & (meta["role"] == "test")]
    buffer: list[pd.Index] = []
    cooldown, n_updates, probation = 0, 0, None
    statuses: list[str] = []
    preds, logs, feats = [], [], []
    name = f"{variant}__{kind}_{metric}_k{k}"

    for wid, g in test_meta.groupby("window_id", sort=True):
        Xw = X.loc[g.index]
        sc = state.det.score_samples(Xw.to_numpy())
        flag = (sc > state.thr).astype("int8")
        rate = float(flag.mean())
        p = pd.DataFrame({"row_key": g.index.to_numpy(), "window_id": int(wid), "window_name": g["window_name"].iloc[0],
                          "role": "test", "method": name, "score": sc, "threshold": state.thr, "is_anomaly": flag})
        preds.append(p)

        # ---- drift monitoring against the CURRENT reference (label-free)
        t = feature_drift_table(state.drift_ref, Xw, dr["n_bins"])
        summ = window_summary(t, dr)
        statuses.append(summ["status"])
        confirmed = confirm(statuses, dr["persistence"])[-1]
        t.insert(0, "window_id", int(wid)); t.insert(0, "variant", variant)
        feats.append(t)

        # ---- keep accepted (predicted-normal) rows for a future update
        buffer.append(g.index[flag == 0])
        buf_keys = buffer[0].append(buffer[1:]) if len(buffer) > 1 else buffer[0]

        action, reason = "none", ""

        # ---- probation of the previous update (decided on flag rates only)
        if probation is not None:
            old_rate = float((probation.det.score_samples(Xw.to_numpy()) > probation.thr).mean())
            if rate > up["probation_ratio_max"] * max(old_rate, expected_fpr):
                state, probation = probation, None
                action, reason = "rollback", f"new flag rate {rate:.3f} > {up['probation_ratio_max']}x old {old_rate:.3f}"
                buffer, statuses = [], []
            else:
                probation = None

        # ---- update decision
        if variant != "static" and action == "none":
            trigger = True if variant == "adaptive_periodic" else confirmed
            if cooldown > 0:
                cooldown -= 1
                if trigger:
                    action, reason = "hold", "cooldown"
            elif trigger:
                if rate > up["max_flag_rate"]:
                    action, reason = "hold", f"flag rate {rate:.2f} > {up['max_flag_rate']} (possible attack burst)"
                elif len(buf_keys) < up["min_buffer"]:
                    action, reason = "hold", f"buffer {len(buf_keys)} < {up['min_buffer']}"
                else:
                    new, why = _try_update(cfg, X, state, buf_keys, ref_fit, ref_calib, kind, k, metric, int(wid), up, expected_fpr)
                    if new is None:
                        action, reason = "reject", why
                    else:
                        probation, state = state, new
                        action, reason = "update", why
                        n_updates += 1
                        cooldown = int(up["cooldown_windows"])
                        buffer, statuses = [], []
        logs.append({"variant": variant, "window_id": int(wid), "window_name": g["window_name"].iloc[0], "n": len(g),
                     "flag_rate": rate, "threshold": float(p["threshold"].iloc[0]), "status": summ["status"], "confirmed_drift": bool(confirmed),
                     "mean_psi": summ["mean_psi"], "share_psi_major": summ["share_psi_major"], "mean_js": summ["mean_js"],
                     "top_features": summ["top_features"], "buffer_size": int(len(buf_keys)), "action": action, "reason": reason,
                     "n_updates": n_updates})
    return RunResult(pd.concat(preds, ignore_index=True), pd.DataFrame(logs), pd.concat(feats, ignore_index=True))


def _try_update(cfg, X, old: ModelState, buf_keys: pd.Index, ref_fit, ref_calib, kind, k, metric, wid, up, expected_fpr):
    a = cfg["anomaly"]
    rng = rng_for(cfg, "adaptive_update", wid)
    n_anchor = int(up["max_fit_size"] * up["anchor_fraction"])
    anchor = ref_fit if len(ref_fit) <= n_anchor else ref_fit[np.sort(rng.choice(len(ref_fit), n_anchor, replace=False))]
    perm = rng.permutation(len(buf_keys))
    n_buf = min(len(buf_keys), up["max_fit_size"] - len(anchor))
    chosen = buf_keys[perm[:n_buf]]
    n_cal = max(200, int(0.2 * len(chosen)))
    buf_calib, buf_fit = chosen[:n_cal], chosen[n_cal:]
    fit_keys = anchor.append(buf_fit)
    calib_keys = ref_calib.append(buf_calib)
    drift_ref = X.loc[chosen]
    new = _fit_state(cfg, X, kind, k, metric, fit_keys, calib_keys, drift_ref)
    ratio = new.thr / old.thr if old.thr > 0 else np.inf
    if not (1 / up["threshold_ratio_max"] <= ratio <= up["threshold_ratio_max"]):
        return None, f"threshold ratio {ratio:.2f} outside [1/{up['threshold_ratio_max']}, {up['threshold_ratio_max']}]"
    fpr_anchor = float((new.det.score_samples(X.loc[ref_calib].to_numpy()) > new.thr).mean())
    if fpr_anchor > up["anchor_fpr_factor"] * expected_fpr:
        return None, f"flags {fpr_anchor:.3f} of reference rows (> {up['anchor_fpr_factor']}x expected {expected_fpr:.3f})"
    return new, f"refit on {len(anchor)} anchor + {len(buf_fit)} recent rows; threshold {old.thr:.3f}->{new.thr:.3f}"
