"""A forecast for day t must not change when anything from day t onwards is altered.
Every forecaster added to the project gets a case here."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.garch import SPECS, forecast_garch
from kronos_cmaa.baselines.har import forecast_har_log, forecast_naive, forecast_rolling_mean


def _daily(n=400, seed=1):
    rng = np.random.default_rng(seed)
    # Mean-reverting log volatility (AR(1)), like real volatility, so GARCH models fit sensibly.
    log_rv = np.empty(n)
    log_rv[0] = -8.0
    for i in range(1, n):
        log_rv[i] = -8.0 + 0.95 * (log_rv[i - 1] + 8.0) + rng.normal(0, 0.3)
    rv = np.exp(log_rv)
    ret = np.sqrt(rv) * rng.standard_t(5, n) / np.sqrt(5 / 3)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"rv": rv, "log_rv": log_rv, "ret": ret, "low_quality": False}, index=idx)


FORECASTERS = {
    "naive": forecast_naive,
    "mean22": forecast_rolling_mean,
    "har": forecast_har_log,
    "har_weekday": partial(forecast_har_log, weekday=True),
    **{s: partial(forecast_garch, spec=s, min_train=200) for s in SPECS},
}


def _corrupt_from(daily, t, factor):
    out = daily.copy()
    out.loc[t:, "rv"] *= factor
    out.loc[t:, "log_rv"] += np.log(factor)
    out.loc[t:, "ret"] *= np.sqrt(factor)
    out.loc[t:, "low_quality"] = True
    return out


@pytest.mark.parametrize("name", FORECASTERS)
def test_future_corruption_does_not_change_forecast(name):
    f = FORECASTERS[name]
    daily = _daily()
    t = daily.index[350]
    before = f(daily, pd.DatetimeIndex([t])).iloc[0]
    after = f(_corrupt_from(daily, t, 1000), pd.DatetimeIndex([t])).iloc[0]
    assert after == pytest.approx(before, rel=1e-12)


@pytest.mark.parametrize("spec", SPECS)
def test_garch_fits_test_data_without_fallback(spec):
    """Keeps the leakage tests honest: they must exercise a real fitted model, not the fallback."""
    daily = _daily()
    f = forecast_garch(daily, pd.DatetimeIndex([daily.index[350]]), spec=spec, min_train=200)
    assert f.attrs["n_fallback"] == 0


def test_garch_guard_replaces_degenerate_forecast():
    daily = _daily()
    daily["ret"] = 0.0  # a flat series cannot be fitted sensibly
    daily.iloc[-60:, daily.columns.get_loc("ret")] = 1e-3
    f = forecast_garch(daily, pd.DatetimeIndex([daily.index[-1]]), spec="egarch11_t", min_train=200)
    assert np.isfinite(f.iloc[0]) and f.iloc[0] > 0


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
    changed.loc[prev, "ret"] *= 10
    assert f(changed, pd.DatetimeIndex([t])).iloc[0] != pytest.approx(before)
