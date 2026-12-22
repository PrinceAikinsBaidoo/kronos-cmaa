"""A forecast for day t must not change when anything from day t onwards is altered.
Every forecaster added to the project gets a case here."""

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.har import forecast_har_log, forecast_naive, forecast_rolling_mean


def _daily(n=400, seed=1):
    rng = np.random.default_rng(seed)
    log_rv = np.cumsum(rng.normal(0, 0.1, n)) * 0.3 - 8
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"rv": np.exp(log_rv), "log_rv": log_rv, "low_quality": False}, index=idx)


FORECASTERS = {
    "naive": forecast_naive,
    "mean22": forecast_rolling_mean,
    "har": forecast_har_log,
}


@pytest.mark.parametrize("name", FORECASTERS)
def test_future_corruption_does_not_change_forecast(name):
    f = FORECASTERS[name]
    daily = _daily()
    t = daily.index[350]
    before = f(daily, pd.DatetimeIndex([t])).iloc[0]

    corrupted = daily.copy()
    corrupted.loc[t:, "rv"] *= 1000
    corrupted.loc[t:, "log_rv"] += np.log(1000)
    corrupted.loc[t:, "low_quality"] = True
    after = f(corrupted, pd.DatetimeIndex([t])).iloc[0]
    assert after == pytest.approx(before, rel=1e-12)


@pytest.mark.parametrize("name", FORECASTERS)
def test_past_change_does_change_forecast(name):
    """Sanity check that the test above is not passing vacuously."""
    f = FORECASTERS[name]
    daily = _daily()
    t = daily.index[350]
    before = f(daily, pd.DatetimeIndex([t])).iloc[0]
    changed = daily.copy()
    prev = daily.index[349]
    changed.loc[prev, "rv"] *= 10
    changed.loc[prev, "log_rv"] += np.log(10)
    assert f(changed, pd.DatetimeIndex([t])).iloc[0] != pytest.approx(before)
