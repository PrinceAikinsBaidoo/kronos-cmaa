"""Leakage-safe alignment of headlines to forecast days.

The forecast for trading day d is made at origin(d), the start of that trading day (see
baselines/kronos_zs.Schedule). A headline is usable for day d only if

    seen_at + availability_lag <= origin(d)

where seen_at is the 15-minute GDELT crawl in which the headline was first seen, and the
lag covers GDELT publishing that crawl at its end.

Day d's window is everything that became available after the previous forecast origin
and up to origin(d): (origin(d-1), origin(d)]. So every headline lands in exactly one
window and none falls between two (for gold, Monday's window runs from Thursday 17:00 to
Sunday 17:00 New York and includes Friday and the weekend). The first day uses
`first_lookback_hours`.

This is the only place that decides which news a forecast may see. tests/test_news_alignment.py
checks the boundary and that news after the cutoff cannot change anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _utc_ns(ts) -> np.ndarray:
    s = pd.Series(pd.DatetimeIndex(ts))
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")


def assign_windows(seen_at: pd.Series, origins: pd.Series, lag_minutes: float,
                   first_lookback_hours: float) -> pd.Series:
    """Trading day each headline belongs to (NaT if before the first window or after the last).

    seen_at: UTC timestamps, any order. origins: index = trading days, values = UTC forecast
    times, strictly increasing.
    """
    o = _utc_ns(origins.to_numpy())
    if not (np.diff(o) > np.timedelta64(0, "ns")).all():
        raise ValueError("origins must be strictly increasing")
    avail = _utc_ns(seen_at.to_numpy()) + np.timedelta64(int(lag_minutes * 60), "s")
    # Window k is (o[k-1], o[k]]; searchsorted 'left' gives the first origin >= avail.
    k = np.searchsorted(o, avail, side="left")
    start0 = o[0] - np.timedelta64(int(first_lookback_hours * 3600), "s")
    valid = (k < len(o)) & ~((k == 0) & (avail <= start0))
    days = np.array(origins.index, dtype=object)
    out = pd.Series(pd.NaT, index=seen_at.index, dtype="object")
    out[valid] = days[k[valid]]
    return out
