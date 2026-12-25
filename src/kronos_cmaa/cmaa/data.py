"""Inputs for CMAA: HAR design, Kronos states and per-day headline windows.

Everything is indexed by trading day d of the price calendar. Day d's headlines are those
news/align.py assigned to d's window (available before origin(d)); their age is measured at
origin(d). The Kronos states of day d are computed from bars closing at or before origin(d)
(baselines/kronos_states.py). So every input of row d is known at d's forecast time, and
training for a forecast of day t only reads rows < t (cmaa/train.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kronos_cmaa.baselines.har_news import design
from kronos_cmaa.baselines.kronos_zs import Schedule

HAR_FEATS = ["d", "w", "m", "dow1", "dow2", "dow3", "dow4", "dow5", "dow6"]


@dataclass
class Inputs:
    days: pd.DatetimeIndex     # price calendar
    X: pd.DataFrame            # HAR plus weekday design (HAR_FEATS, y, ok), indexed by days
    kron: np.ndarray           # [D, 2 * k] Kronos states (last bar, context mean); NaN if missing
    cls: np.ndarray            # [H, 768] FinBERT CLS per headline
    extra: np.ndarray          # [H, e] probabilities, age at origin in days, (gold) local flag
    win: list                  # per day position: int array of headline rows, most recent last


def windows(day_pos: np.ndarray, avail_ns: np.ndarray, n_days: int, max_headlines: int) -> list:
    """Per day position, the indices of its headlines sorted by availability, keeping the latest."""
    order = np.lexsort((avail_ns, day_pos))
    dp = day_pos[order]
    out = [np.empty(0, dtype=np.int64)] * n_days
    starts = np.searchsorted(dp, np.arange(n_days), side="left")
    ends = np.searchsorted(dp, np.arange(n_days), side="right")
    for k in range(n_days):
        if ends[k] > starts[k]:
            out[k] = order[starts[k]:ends[k]][-max_headlines:]
    return out


def load_inputs(daily: pd.DataFrame, schedule: Schedule, states: pd.DataFrame, rows: pd.DataFrame,
                cls: np.ndarray, max_headlines: int, gold_local: bool) -> Inputs:
    days = daily.index
    X = design(daily, None, [])
    kron = states.reindex(days).to_numpy(dtype=np.float32)

    rows = rows.reset_index(drop=True)
    if len(rows) != len(cls):
        raise ValueError("headline table and CLS array differ in length")
    day = pd.DatetimeIndex(rows["day"])
    if days.tz is not None and day.tz is None:
        day = day.tz_localize(days.tz)
    ok = day.notna() & day.isin(days)
    rows, cls = rows[ok].reset_index(drop=True), cls[np.asarray(ok)]
    day = day[ok]
    pos = days.get_indexer(day)
    origins = pd.DatetimeIndex([schedule.origin(d) for d in days])
    avail = pd.DatetimeIndex(rows["available_at"]).tz_convert("UTC")
    org = origins[pos].tz_convert("UTC")
    age = np.asarray((org - avail) / pd.Timedelta(days=1), dtype=np.float32)
    if (age < 0).any():
        raise ValueError("a headline is available after its day's origin")
    cols = [rows[c].to_numpy(np.float32) for c in ["p_positive", "p_negative", "p_neutral"]] + [age]
    if gold_local:
        cols.append(rows["local_price_listing"].to_numpy(np.float32))
    extra = np.column_stack(cols)
    win = windows(pos, avail.asi8, len(days), max_headlines)
    return Inputs(days, X, kron, np.asarray(cls), extra, win)
