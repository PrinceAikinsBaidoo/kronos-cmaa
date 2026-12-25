"""HAR plus weekday plus daily news features, refit by OLS on log RV before every forecast.

The design is indexed by TARGET day t. Row t holds what is known at t's forecast origin:
  - HAR terms from days before t (d, w, m of the previous rows);
  - weekday indicators of t itself (known in advance);
  - news features of t's own news window (origin(t-1), origin(t)], all available before
    the origin by construction (news/align.py).
For a forecast of day t, only rows s < t are used for training. With no news columns and no
start date this reproduces forecast_har_log(weekday=True) exactly (tests/test_har_news.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_cmaa.baselines.har import har_features, weekday_dummies


def news_features(daily_news: pd.DataFrame, volume_window: int = 22,
                  start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per trading day, from news_daily_<asset>.parquet (n_headlines, mean_p_*).

    abn_volume: log(1 + n) minus its mean over the previous `volume_window` days (strictly
    earlier windows, so still known at the origin). Days without headlines get probabilities 0
    and no_news = 1. Days before `start` (no news source yet) are NaN, so they are neither
    training rows nor part of the volume baseline.
    """
    n = daily_news["n_headlines"].astype(float)
    if start is not None:
        n = n.where(daily_news.index >= start)
    lv = np.log1p(n)
    base = lv.shift(1).rolling(volume_window, min_periods=volume_window).mean()
    out = pd.DataFrame(index=daily_news.index)
    out["abn_volume"] = lv - base
    no = daily_news["n_headlines"] == 0
    out["no_news"] = no.astype(float).where(n.notna())
    for c in ["mean_p_negative", "mean_p_positive"]:
        out[c] = daily_news[c].where(~no, 0.0).fillna(0.0).where(n.notna())
    return out


def daily_from_headlines(rows: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Rebuild the daily table from per-headline rows (used for the gold ablation)."""
    g = rows.dropna(subset=["day"]).groupby("day")
    out = pd.DataFrame(index=days)
    out["n_headlines"] = g.size().reindex(days).fillna(0).astype(int)
    for lab in ["positive", "negative", "neutral"]:
        out[f"mean_p_{lab}"] = g[f"p_{lab}"].mean().reindex(days)
    return out


def design(daily: pd.DataFrame, news: pd.DataFrame | None, cols: list[str]) -> pd.DataFrame:
    har = har_features(daily["log_rv"]).shift(1)          # row t = HAR terms known before t
    X = har.join(weekday_dummies(daily.index))
    if cols:
        X = X.join(news.reindex(daily.index)[cols])
    X["y"] = daily["log_rv"]
    X["ok"] = ~daily["low_quality"]
    return X


def forecast_har_news(daily: pd.DataFrame, news: pd.DataFrame | None, dates: pd.DatetimeIndex, cols: list[str],
                      min_train: int = 250, train_start: pd.Timestamp | None = None,
                      window_days: int | None = None) -> pd.Series:
    """window_days: if set, train only on rows dated in [t - window_days, t) (rolling window)."""
    X = design(daily, news, cols)
    feats = [c for c in X.columns if c not in ("y", "ok")]
    preds = {}
    for t in dates:
        tr = X[(X.index < t) & X["ok"]]
        if train_start is not None:
            tr = tr[tr.index >= train_start]
        if window_days is not None:
            tr = tr[tr.index >= t - pd.Timedelta(days=window_days)]
        tr = tr[tr[feats].notna().all(axis=1) & tr["y"].notna()]
        if len(tr) < min_train:
            raise ValueError(f"only {len(tr)} training rows before {t}")
        A = np.column_stack([np.ones(len(tr)), tr[feats].to_numpy(dtype=float)])
        beta, _, rank, _ = np.linalg.lstsq(A, tr["y"].to_numpy(), rcond=None)
        s2 = (tr["y"].to_numpy() - A @ beta).var(ddof=rank)
        x = X.loc[t, feats].to_numpy(dtype=float)
        if np.isnan(x).any():
            raise ValueError(f"missing features on {t}")
        preds[t] = float(np.exp(beta[0] + x @ beta[1:] + s2 / 2))
    return pd.Series(preds)
