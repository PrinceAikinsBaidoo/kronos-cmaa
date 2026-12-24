import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.har import forecast_har_log, har_features
from kronos_cmaa.baselines.kronos_probe import SPECS, forecast_probe, forecast_probe_parallel

GRID = 10.0 ** np.arange(-4, 2.5, 0.5)


def _data(n=420, p=24, seed=5, tz="UTC"):
    rng = np.random.default_rng(seed)
    log_rv = np.empty(n)
    log_rv[0] = -8.0
    for i in range(1, n):
        log_rv[i] = -8.0 + 0.9 * (log_rv[i - 1] + 8.0) + rng.normal(0, 0.3)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz=tz)
    daily = pd.DataFrame({"rv": np.exp(log_rv), "log_rv": log_rv, "low_quality": False}, index=idx)
    # States weakly informative about today's log RV, plus noise dimensions.
    H = rng.normal(size=(n, p))
    H[:, 0] += 0.5 * (log_rv + 8.0)
    states = pd.DataFrame(H, index=idx, columns=[f"h{i}" for i in range(p)])
    return daily, states


def _corrupt_from(daily, states, t, factor=1000.0):
    d, s = daily.copy(), states.copy()
    d.loc[t:, "rv"] *= factor
    d.loc[t:, "log_rv"] += np.log(factor)
    d.loc[t:, "low_quality"] = True
    s.loc[s.index > t] *= -50  # H_t is known at t's origin; later states are not
    return d, s


@pytest.mark.parametrize("spec", SPECS)
def test_future_corruption_does_not_change_forecast(spec):
    daily, states = _data()
    t = daily.index[380]
    before = forecast_probe(daily, states, pd.DatetimeIndex([t]), spec, lam_grid=GRID).iloc[0]
    d, s = _corrupt_from(daily, states, t)
    after = forecast_probe(d, s, pd.DatetimeIndex([t]), spec, lam_grid=GRID).iloc[0]
    assert after == pytest.approx(before, rel=1e-10)


@pytest.mark.parametrize("spec", SPECS)
def test_past_state_change_does_change_forecast(spec):
    daily, states = _data()
    t = daily.index[380]
    before = forecast_probe(daily, states, pd.DatetimeIndex([t]), spec, lam_grid=GRID).iloc[0]
    s = states.copy()
    s.iloc[300:379, 0] += 5.0
    assert forecast_probe(daily, s, pd.DatetimeIndex([t]), spec, lam_grid=GRID).iloc[0] != pytest.approx(before)


def test_huge_penalty_reduces_to_har_and_mean():
    daily, states = _data()
    t = daily.index[380]
    big = np.array([1e12])
    hp = forecast_probe(daily, states, pd.DatetimeIndex([t]), "har_probe", lam_grid=big).attrs["info"].iloc[0]
    pr = forecast_probe(daily, states, pd.DatetimeIndex([t]), "probe", lam_grid=big).attrs["info"].iloc[0]
    # Plain OLS log-HAR on the same rows, computed independently.
    X = har_features(daily["log_rv"]).shift(1).loc[:t]
    y = daily["log_rv"].loc[:t]
    rows = X.index[(X.index < t) & X.notna().all(axis=1)]
    A = np.column_stack([np.ones(len(rows)), X.loc[rows].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, y.loc[rows].to_numpy(), rcond=None)
    assert hp["mu"] == pytest.approx(np.r_[1.0, X.loc[t].to_numpy()] @ beta, abs=1e-8)
    assert pr["mu"] == pytest.approx(y.loc[rows].mean(), abs=1e-8)
    assert hp["n_train"] == len(rows)


def test_training_rows_match_log_har():
    """Same training days as forecast_har_log, including low-quality exclusions."""
    daily, states = _data()
    daily.iloc[[100, 200, 250], daily.columns.get_loc("low_quality")] = True
    t = daily.index[380]
    info = forecast_probe(daily, states, pd.DatetimeIndex([t]), "har_probe", lam_grid=GRID).attrs["info"].iloc[0]
    X = har_features(daily["log_rv"]).loc[:t - pd.Timedelta(days=1)].iloc[:-1]
    ok = X.notna().all(axis=1) & ~daily["low_quality"].shift(-1, fill_value=True).loc[X.index]
    assert info["n_train"] == int(ok.sum())
    assert np.isfinite(forecast_har_log(daily, pd.DatetimeIndex([t])).iloc[0])


def test_recovers_exact_linear_signal():
    daily, states = _data()
    d = daily.copy()
    d["log_rv"] = -8.0 + states.to_numpy() @ np.linspace(0.1, -0.1, states.shape[1])
    d["rv"] = np.exp(d["log_rv"])
    t = d.index[-1]
    f = forecast_probe(d, states, pd.DatetimeIndex([t]), "probe", lam_grid=np.array([1e-10]))
    assert f.attrs["info"].iloc[0]["mu"] == pytest.approx(d.loc[t, "log_rv"], abs=1e-6)


def test_parallel_matches_serial():
    daily, states = _data()
    dates = daily.index[370:380]
    a = forecast_probe(daily, states, dates, "har_probe", lam_grid=GRID)
    b = forecast_probe_parallel(daily, states, dates, "har_probe", workers=3, lam_grid=GRID)
    assert b.index.equals(dates) and b.attrs["info"].index.equals(dates)
    np.testing.assert_allclose(b.to_numpy(), a.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(b.attrs["info"].to_numpy(), a.attrs["info"].to_numpy(), rtol=1e-12)


def test_weekday_terms_use_the_target_day():
    """HAR plus weekday, and the probe built on it, must pick up an exact weekend effect."""
    from kronos_cmaa.baselines.har import forecast_har_log
    daily, states = _data()
    d = daily.copy()
    weekend = d.index.day_of_week >= 5
    d.loc[weekend, "log_rv"] -= 2.0
    d["rv"] = np.exp(d["log_rv"])
    sat = d.index[(d.index.day_of_week == 5) & (np.arange(len(d)) > 380)][0]
    fri = sat - pd.Timedelta(days=1)
    for f in [lambda t: forecast_har_log(d, pd.DatetimeIndex([t]), weekday=True).iloc[0],
              lambda t: forecast_probe(d, states, pd.DatetimeIndex([t]), "har_dow_probe", lam_grid=GRID).iloc[0]]:
        ratio = f(sat) / f(fri)
        assert 0.05 < ratio < 0.3  # about exp(-2), against about 1 without the weekday terms


def test_weekday_har_with_missing_weekends():
    """Gold has no weekend days: the unused weekday columns must not break either model."""
    daily, states = _data(tz=None)
    keep = daily.index.day_of_week < 5
    daily, states = daily[keep], states[keep]
    from kronos_cmaa.baselines.har import forecast_har_log
    t = pd.DatetimeIndex([daily.index[-1]])
    a = forecast_har_log(daily, t, weekday=True).iloc[0]
    b = forecast_probe(daily, states, t, "har_dow_probe", lam_grid=GRID).iloc[0]
    assert np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0
