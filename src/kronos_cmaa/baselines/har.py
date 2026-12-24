"""Volatility baselines forecasting RV for day d+1 using information up to the end of day d.

Every forecaster takes the full daily series and the list of forecast dates, and for a
forecast of day t may only read rows with date < t. tests/test_no_leakage.py enforces this
by corrupting the future and checking forecasts do not change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def har_features(log_rv: pd.Series) -> pd.DataFrame:
    """Row t holds features known at the end of day t (to forecast day t+1)."""
    return pd.DataFrame({
        "d": log_rv,
        "w": log_rv.rolling(5).mean(),
        "m": log_rv.rolling(22).mean(),
    })


def forecast_naive(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Random walk: RV_{t} forecast = RV_{t-1}."""
    rv = daily["rv"]
    return pd.Series([rv.loc[:t - pd.Timedelta(days=1)].iloc[-1] for t in dates], index=dates)


def forecast_rolling_mean(daily: pd.DataFrame, dates: pd.DatetimeIndex, window: int = 22) -> pd.Series:
    rv = daily["rv"]
    return pd.Series([rv.loc[:t - pd.Timedelta(days=1)].iloc[-window:].mean() for t in dates], index=dates)


def weekday_dummies(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-of-week indicators of the TARGET day (known in advance), Monday as the base."""
    dow = np.asarray(days.day_of_week)
    return pd.DataFrame({f"dow{k}": (dow == k).astype(float) for k in range(1, 7)}, index=days)


def forecast_har_log(daily: pd.DataFrame, dates: pd.DatetimeIndex, min_train: int = 250,
                     weekday: bool = False) -> pd.Series:
    """Log-HAR (Corsi 2009) refit on an expanding window before every forecast.

    Fitted by OLS on log RV; the level forecast applies the log-normal correction
    exp(mu + s^2 / 2) with s^2 the in-sample residual variance.
    Low-quality days stay in the features (they are real prices) but are excluded as
    training targets.
    weekday=True adds day-of-week indicators of the target day (HAR plus weekday), which
    captures the much lower weekend volatility of BTC. Days that never occur (weekends for
    gold) give all-zero columns, which least squares ignores.
    """
    log_rv = daily["log_rv"]
    X_all = har_features(log_rv)
    if weekday:
        # Row s predicts the next row, so its indicators are those of the next day.
        nxt = pd.DatetimeIndex(list(daily.index[1:]) + [daily.index[-1] + pd.Timedelta(days=1)])
        X_all = X_all.join(weekday_dummies(nxt).set_axis(daily.index))
    y_next = log_rv.shift(-1)
    ok_target = ~daily["low_quality"].shift(-1, fill_value=True)
    preds = {}
    for t in dates:
        last = t - pd.Timedelta(days=1)          # last day whose data is known
        X = X_all.loc[:last]
        # training pairs (X_s, y_{s+1}) need s+1 <= last
        Xtr = X.iloc[:-1]
        ytr = y_next.loc[Xtr.index]
        mask = Xtr.notna().all(axis=1) & ytr.notna() & ok_target.loc[Xtr.index]
        Xtr, ytr = Xtr[mask], ytr[mask]
        if len(Xtr) < min_train:
            raise ValueError(f"only {len(Xtr)} training rows before {t.date()}")
        A = np.column_stack([np.ones(len(Xtr)), Xtr.to_numpy()])
        beta, _, rank, _ = np.linalg.lstsq(A, ytr.to_numpy(), rcond=None)
        resid = ytr.to_numpy() - A @ beta
        s2 = resid.var(ddof=rank)  # rank = number of columns, except all-zero weekday columns
        x_last = X.iloc[-1].to_numpy(dtype=float, copy=True)
        if weekday:  # the last known row predicts day t itself
            x_last[-6:] = weekday_dummies(pd.DatetimeIndex([t])).to_numpy()[0]
        mu = beta[0] + x_last @ beta[1:]
        preds[t] = float(np.exp(mu + s2 / 2))
    return pd.Series(preds)
