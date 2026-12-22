"""Realized volatility target.

Definition (fixed, see configs/data_btc.yaml and data/DATA_CARD.md):
    r_t  = log(C_t) - log(C_{t-1}) for consecutive bars in the sorted series
    RV_d = sum of r_t^2 over bars whose open time falls on UTC day d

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


def daily_realized_variance(bars: pd.DataFrame, min_bars_per_day: int) -> pd.DataFrame:
    """bars: columns open_time (UTC, sorted, unique) and close."""
    if not bars["open_time"].is_monotonic_increasing or bars["open_time"].duplicated().any():
        raise ValueError("bars must be sorted with unique open_time")
    r = np.log(bars["close"].to_numpy())
    ret = pd.Series(np.diff(r, prepend=np.nan), index=bars["open_time"])
    day = ret.index.floor("D")
    g = ret.groupby(day)
    out = pd.DataFrame({
        "rv": g.apply(lambda s: float(np.nansum(s.to_numpy() ** 2))),
        # Daily log return = sum of the day's 5-min log returns = log(last close d / last close d-1).
        # Used by return-based models (GARCH family); not part of the target.
        "ret": g.apply(lambda s: float(np.nansum(s.to_numpy()))),
        "n_bars": g.size(),
    })
    out.index.name = "date"
    out["low_quality"] = out["n_bars"] < min_bars_per_day
    out["log_rv"] = np.log(out["rv"].where(out["rv"] > 0))
    return out


def main(argv: list[str]) -> None:
    cfg = yaml.safe_load(Path(argv[1]).read_text())
    bars = pd.read_parquet(DATA_PROCESSED / f"{cfg['asset'].lower()}_{cfg['interval']}.parquet")
    rv = daily_realized_variance(bars, cfg["target"]["min_bars_per_day"])
    # The first day has no prior close for its first bar; drop it for a clean start.
    rv = rv.iloc[1:]
    out = DATA_PROCESSED / f"{cfg['asset'].lower()}_daily_rv.parquet"
    rv.to_parquet(out)
    print(f"{len(rv)} days, {int(rv['low_quality'].sum())} low-quality, zero-RV days: {int((rv['rv'] <= 0).sum())}")
    print(rv["rv"].describe())
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
