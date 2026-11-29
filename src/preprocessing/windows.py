"""Chronological window definition (early / middle / later + fine windows)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_windows(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add ``day_index``, ``window_id`` and ``window_name`` to a frame with a ``timestamp`` column.

    * ``weekday`` strategy: day_index = rank of the calendar day; fine window =
      day_index * windows_per_day + (hour >= 12); coarse window from ``windows.day_groups``.
    * ``quantile`` strategy: equal-count fine windows over the time-sorted rows;
      coarse windows split the fine windows in thirds.
    """
    w = cfg["windows"]
    out = meta.copy()
    ts = out["timestamp"]
    days = ts.dt.normalize()
    uniq = np.sort(days.dropna().unique())
    out["day_index"] = pd.Series(days).map({d: i for i, d in enumerate(uniq)}).astype("int16")

    if w["strategy"] == "weekday":
        per_day = int(w["windows_per_day"])
        if per_day == 1:
            half = 0
        elif per_day == 2:
            half = (ts.dt.hour >= 12).astype(int)
        else:  # equal clock segments between 8h and 18h
            seg = np.clip(((ts.dt.hour - 8) / 10 * per_day).astype(int), 0, per_day - 1)
            half = seg
        out["window_id"] = (out["day_index"].astype(int) * per_day + half).astype("int16")
        lookup = {}
        for name, idxs in w["day_groups"].items():
            for i in idxs:
                lookup[int(i)] = name
        last = list(w["day_groups"].keys())[-1]
        out["window_name"] = out["day_index"].map(lambda i: lookup.get(int(i), last))
    elif w["strategy"] == "quantile":
        n = int(w["n_fine_windows"])
        rank = ts.rank(method="first")
        out["window_id"] = pd.qcut(rank, n, labels=False).astype("int16")
        third = np.array_split(np.arange(n), 3)
        names = ["early", "middle", "later"]
        mapping = {int(i): names[t] for t, part in enumerate(third) for i in part}
        out["window_name"] = out["window_id"].map(mapping)
    else:
        raise ValueError(f"unknown windows.strategy {w['strategy']}")
    return out


def window_table(meta: pd.DataFrame) -> pd.DataFrame:
    g = meta.groupby(["window_id", "window_name"]).agg(
        n_flows=("row_key", "size"), start=("timestamp", "min"), end=("timestamp", "max"),
        day_index=("day_index", "first"),
    ).reset_index()
    return g
