import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.kronos_linear import SPECS, design, forecast_calibrated


def _data(n=400, n_k=200, seed=3, tz="UTC"):
    rng = np.random.default_rng(seed)
    log_rv = np.empty(n)
    log_rv[0] = -8.0
    for i in range(1, n):
        log_rv[i] = -8.0 + 0.9 * (log_rv[i - 1] + 8.0) + rng.normal(0, 0.3)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz=tz)
    daily = pd.DataFrame({"rv": np.exp(log_rv), "log_rv": log_rv, "low_quality": False}, index=idx)
    # A noisy, biased, compressed signal of the next day, like zero-shot Kronos.
    k_idx = idx[-n_k:]
    kronos = pd.Series(np.exp(1.0 + 0.4 * log_rv[-n_k:] + rng.normal(0, 0.2, n_k)), index=k_idx)
    return daily, kronos


def _corrupt_from(daily, kronos, t, factor=1000.0):
    d, k = daily.copy(), kronos.copy()
    d.loc[t:, "rv"] *= factor
    d.loc[t:, "log_rv"] += np.log(factor)
    d.loc[t:, "low_quality"] = True
    k.loc[k.index > t] *= factor  # K_t itself is known at t's origin, later ones are not
    return d, k


@pytest.mark.parametrize("spec", SPECS)
def test_future_corruption_does_not_change_forecast(spec):
    daily, kronos = _data()
    t = kronos.index[150]
    before = forecast_calibrated(daily, kronos, pd.DatetimeIndex([t]), spec).iloc[0]
    d, k = _corrupt_from(daily, kronos, t)
    after = forecast_calibrated(d, k, pd.DatetimeIndex([t]), spec).iloc[0]
    assert after == pytest.approx(before, rel=1e-12)


@pytest.mark.parametrize("spec", ["kronos_lin", "har_kronos"])
def test_past_kronos_change_does_change_forecast(spec):
    daily, kronos = _data()
    t = kronos.index[150]
    before = forecast_calibrated(daily, kronos, pd.DatetimeIndex([t]), spec).iloc[0]
    k = kronos.copy()
    k.iloc[149] *= 50
    assert forecast_calibrated(daily, k, pd.DatetimeIndex([t]), spec).iloc[0] != pytest.approx(before)


def test_har_window_ignores_kronos_values():
    daily, kronos = _data()
    t = pd.DatetimeIndex([kronos.index[150]])
    a = forecast_calibrated(daily, kronos, t, "har_window").iloc[0]
    b = forecast_calibrated(daily, kronos * 7, t, "har_window").iloc[0]
    assert a == pytest.approx(b, rel=1e-12)


def test_features_line_up_with_log_har():
    """har_window trained on all days must equal the expanding log-HAR on the same rows."""
    daily, _ = _data()
    days = daily.index[22:]  # every day with complete HAR features
    kronos = pd.Series(1.0, index=days)
    t = daily.index[-1]
    a = forecast_calibrated(daily, kronos, pd.DatetimeIndex([t]), "har_window").iloc[0]
    b = forecast_har_log(daily, pd.DatetimeIndex([t])).iloc[0]
    assert a == pytest.approx(b, rel=1e-10)


def test_recovers_exact_linear_map():
    daily, kronos = _data()
    # Make log RV an exact affine function of log K on the Kronos days.
    d = daily.copy()
    d.loc[kronos.index, "log_rv"] = -3.0 + 2.0 * np.log(kronos)
    d["rv"] = np.exp(d["log_rv"])
    t = kronos.index[-1]
    f = forecast_calibrated(d, kronos, pd.DatetimeIndex([t]), "kronos_lin")
    c = f.attrs["coefs"].iloc[0]
    assert c["const"] == pytest.approx(-3.0, abs=1e-8) and c["log_k"] == pytest.approx(2.0, abs=1e-8)
    assert f.iloc[0] == pytest.approx(d.loc[t, "rv"], rel=1e-6)


def test_needs_min_train():
    daily, kronos = _data()
    with pytest.raises(ValueError):
        forecast_calibrated(daily, kronos, pd.DatetimeIndex([kronos.index[50]]), "kronos_lin", min_train=100)


def test_trading_day_index_uses_previous_row():
    """Gold uses tz-naive trading days with weekend gaps; features must come from the previous row."""
    daily, kronos = _data(tz=None)
    keep = daily.index.day_of_week < 5
    daily, kronos = daily[keep], kronos[kronos.index.day_of_week < 5]
    df = design(daily, kronos)
    monday = df.index[df.index.day_of_week == 0][0]
    friday = daily.index[daily.index.get_loc(monday) - 1]
    assert friday.day_of_week == 4
    assert df.loc[monday, "d"] == daily.loc[friday, "log_rv"]
