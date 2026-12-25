"""HAR plus weekday plus news: equivalence with HAR plus weekday, and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.har_news import forecast_har_news, news_features

COLS = ["abn_volume", "mean_p_negative", "mean_p_positive", "no_news"]


def _data(n=500, seed=4, tz="UTC", weekdays_only=False):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz=tz)
    if weekdays_only:
        idx = idx[idx.day_of_week < 5]
    m = len(idx)
    log_rv = np.empty(m); log_rv[0] = -8
    for i in range(1, m):
        log_rv[i] = -8 + 0.9 * (log_rv[i - 1] + 8) + rng.normal(0, 0.3)
    daily = pd.DataFrame({"rv": np.exp(log_rv), "log_rv": log_rv, "low_quality": False}, index=idx)
    daily.iloc[::37, daily.columns.get_loc("low_quality")] = True
    cnt = rng.poisson(30, m); cnt[::50] = 0
    neg = rng.uniform(0.1, 0.5, m); pos = rng.uniform(0.1, 0.5, m)
    news = pd.DataFrame({"n_headlines": cnt, "mean_p_negative": np.where(cnt > 0, neg, np.nan),
                         "mean_p_positive": np.where(cnt > 0, pos, np.nan),
                         "mean_p_neutral": np.where(cnt > 0, 1 - neg - pos, np.nan)}, index=idx)
    return daily, news


@pytest.mark.parametrize("tz,weekdays_only", [("UTC", False), (None, True)])
def test_without_news_equals_har_plus_weekday(tz, weekdays_only):
    daily, _ = _data(tz=tz, weekdays_only=weekdays_only)
    dates = daily.index[-40:][~daily["low_quality"].iloc[-40:]]
    a = forecast_har_news(daily, None, dates, [])
    b = forecast_har_log(daily, dates, weekday=True)
    assert np.allclose(a.to_numpy(), b.loc[a.index].to_numpy(), rtol=1e-10)


def test_future_corruption_does_not_change_forecast():
    daily, news = _data()
    t = daily.index[450]
    f = lambda d, n: forecast_har_news(d, news_features(n), pd.DatetimeIndex([t]), COLS).iloc[0]
    before = f(daily, news)
    d2, n2 = daily.copy(), news.copy()
    d2.loc[t:, ["rv"]] *= 1000; d2.loc[t:, "log_rv"] += np.log(1000); d2.loc[t:, "low_quality"] = True
    n2.loc[n2.index > t, "n_headlines"] *= 50                    # later windows
    n2.loc[n2.index > t, ["mean_p_negative", "mean_p_positive"]] = 0.9
    assert f(d2, n2) == pytest.approx(before, rel=1e-12)


def test_own_window_news_does_change_forecast():
    """Day t's own window is known at t's origin, so it must matter (the test above is not vacuous)."""
    daily, news = _data()
    t = daily.index[450]
    f = lambda n: forecast_har_news(daily, news_features(n), pd.DatetimeIndex([t]), COLS).iloc[0]
    n2 = news.copy(); n2.loc[t, "n_headlines"] = 500
    assert f(n2) != pytest.approx(f(news))


def test_volume_baseline_uses_only_earlier_windows_and_start():
    _, news = _data()
    feats = news_features(news, 22, start=news.index[100])
    assert feats.iloc[:122]["abn_volume"].isna().all()           # 22 full earlier windows needed
    assert feats.iloc[:100].isna().all().all()
    t = news.index[200]
    n2 = news.copy(); n2.loc[n2.index > t, "n_headlines"] = 999
    assert news_features(n2, 22, news.index[100]).loc[t, "abn_volume"] == pytest.approx(feats.loc[t, "abn_volume"])
    lv = np.log1p(news["n_headlines"].astype(float))
    assert feats.loc[t, "abn_volume"] == pytest.approx(lv.loc[t] - lv.iloc[178:200].mean())


def test_no_news_days():
    _, news = _data()
    feats = news_features(news)
    z = news["n_headlines"] == 0
    assert (feats.loc[z, "no_news"] == 1).all() and (feats.loc[z, ["mean_p_negative", "mean_p_positive"]] == 0).all().all()


def test_rolling_window_uses_only_recent_rows():
    """With window_days, rows older than t - window_days must not matter."""
    daily, _ = _data()
    t = daily.index[480]
    f = lambda d: forecast_har_news(d, None, pd.DatetimeIndex([t]), [], min_train=100, window_days=200).iloc[0]
    before = f(daily)
    d2 = daily.copy()
    old = d2.index < t - pd.Timedelta(days=260)       # older than the window plus HAR's 22-day lookback
    d2.loc[old, "log_rv"] += 3.0; d2.loc[old, "rv"] = np.exp(d2.loc[old, "log_rv"])
    assert f(d2) == pytest.approx(before, rel=1e-12)
    assert forecast_har_news(d2, None, pd.DatetimeIndex([t]), [], min_train=100).iloc[0] != pytest.approx(before)
