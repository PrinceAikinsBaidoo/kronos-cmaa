import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.data.binance import _to_utc
from kronos_cmaa.targets import daily_realized_variance


def _bars(closes, start="2024-01-01", freq="5min"):
    t = pd.date_range(start, periods=len(closes), freq=freq, tz="UTC")
    return pd.DataFrame({"open_time": t, "close": closes})


def test_constant_price_has_zero_rv():
    rv = daily_realized_variance(_bars(np.full(288 * 2, 100.0)), 274)
    assert (rv["rv"] == 0).all()
    assert rv["log_rv"].isna().all()  # log of zero is undefined, never silently -inf


def test_rv_equals_sum_of_squared_log_returns():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.001, 288 * 3)
    closes = 100 * np.exp(np.cumsum(r))
    rv = daily_realized_variance(_bars(closes), 274)
    logret = np.diff(np.log(closes))
    assert rv["rv"].iloc[1] == pytest.approx(np.sum(logret[287:575] ** 2))
    assert rv["rv"].iloc[2] == pytest.approx(np.sum(logret[575:] ** 2))


def test_daily_return_is_close_to_close():
    rng = np.random.default_rng(2)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 288 * 3)))
    rv = daily_realized_variance(_bars(closes), 274)
    last = closes[287::288]
    assert rv["ret"].iloc[1] == pytest.approx(np.log(last[1] / last[0]))
    assert rv["ret"].iloc[2] == pytest.approx(np.log(last[2] / last[1]))


def test_day_boundaries_are_utc():
    rv = daily_realized_variance(_bars(np.linspace(100, 110, 288 * 2), start="2024-01-01 00:00"), 274)
    assert list(rv.index) == list(pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    assert list(rv["n_bars"]) == [288, 288]


def test_low_coverage_day_is_flagged():
    b = _bars(np.linspace(100, 110, 288 * 2))
    b = b.drop(index=range(300, 400)).reset_index(drop=True)
    rv = daily_realized_variance(b, 274)
    assert list(rv["low_quality"]) == [False, True]


def test_rejects_unsorted_bars():
    b = _bars(np.linspace(100, 110, 10)).iloc[::-1]
    with pytest.raises(ValueError):
        daily_realized_variance(b, 1)


def test_binance_ms_and_us_timestamps_agree():
    ms = pd.Series([1735689600000])          # 2025-01-01 00:00 UTC in ms
    us = pd.Series([1735689600000000])       # same instant in microseconds
    assert _to_utc(ms).iloc[0] == _to_utc(us).iloc[0] == pd.Timestamp("2025-01-01", tz="UTC")
