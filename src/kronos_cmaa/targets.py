"""Realized volatility target.

Definition (fixed, see configs/data_*.yaml and data/DATA_CARD.md):
    r_t  = log(C_t) - log(C_{t-1}) for consecutive bars in the sorted series
    RV_d = sum of r_t^2 over bars whose open time falls in trading day d

Trading days ("session" in the config):
    utc     the UTC calendar day (BTC, which trades around the clock)
    ny1700  17:00 New York time on the previous day to 17:00 on day d (gold). The first
            return of each such day spans the daily break or the weekend. It is stored as
            ret_gap and left out of RV, so RV measures in-session variation only.

The daily log return (ret) is also stored for return-based models.

The very first return of the series is dropped. A return spanning a data gap is kept
(it carries the price move over the gap), and the day's bar count is recorded so
days with poor coverage can be flagged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED


def trading_day(open_time: pd.DatetimeIndex, session: str) -> pd.DatetimeIndex:
    """Label each bar (UTC open time) with its trading day, as a naive midnight date."""
    if session == "utc":
        return open_time.tz_convert("UTC").tz_localize(None).floor("D")
    if session == "ny1700":
        ny = open_time.tz_convert("America/New_York").tz_localize(None)
        return (ny + pd.Timedelta(hours=7)).floor("D")
    raise ValueError(f"unknown session {session!r}")


def daily_realized_variance(bars: pd.DataFrame, min_bars_per_day: int, session: str = "utc") -> pd.DataFrame:
    """bars: columns open_time (UTC, sorted, unique) and close."""
    if not bars["open_time"].is_monotonic_increasing or bars["open_time"].duplicated().any():
        raise ValueError("bars must be sorted with unique open_time")
    r = np.log(bars["close"].to_numpy())
    ret = pd.Series(np.diff(r, prepend=np.nan), index=pd.DatetimeIndex(bars["open_time"]))
    day = trading_day(ret.index, session)
    if session == "utc":
        day = pd.DatetimeIndex(day).tz_localize("UTC")  # keep the BTC file format unchanged
    ret.index = day
    first = ~ret.index.duplicated(keep="first")
    intraday = ret.where(~first) if session != "utc" else ret
    g = ret.groupby(level=0)
    gi = intraday.groupby(level=0)
    out = pd.DataFrame({
        "rv": gi.apply(lambda s: float(np.nansum(s.to_numpy() ** 2))),
        # Daily log return = sum of the day's 5-min log returns = log(last close d / last close d-1).
        # Used by return-based models (GARCH family); not part of the target.
        "ret": g.apply(lambda s: float(np.nansum(s.to_numpy()))),
        "n_bars": g.size(),
    })
    if session != "utc":
        out["ret_gap"] = ret[first].to_numpy()
    out.index.name = "date"
    out["low_quality"] = out["n_bars"] < min_bars_per_day
    out["log_rv"] = np.log(out["rv"].where(out["rv"] > 0))
    return out


def main(argv: list[str]) -> None:
    cfg = yaml.safe_load(Path(argv[1]).read_text())
    bars = pd.read_parquet(DATA_PROCESSED / f"{cfg['asset'].lower()}_{cfg['interval']}.parquet")
    session = cfg["target"].get("session", "utc")
    rv = daily_realized_variance(bars, cfg["target"]["min_bars_per_day"], session)
    if session != "utc":
        weekend = rv.index.day_of_week >= 5
        if weekend.any():
            raise RuntimeError(f"{int(weekend.sum())} trading days fall on a weekend: check the clock")
    # The first day has no prior close for its first bar; drop it for a clean start.
    rv = rv.iloc[1:]
    out = DATA_PROCESSED / f"{cfg['asset'].lower()}_daily_rv.parquet"
    rv.to_parquet(out)
    print(f"{len(rv)} days, {int(rv['low_quality'].sum())} low-quality, zero-RV days: {int((rv['rv'] <= 0).sum())}")
    print(rv["rv"].describe())
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
