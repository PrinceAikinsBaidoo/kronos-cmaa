"""Calibrated Kronos: a linear head on log Kronos RV, refit walk-forward before every forecast.

Specs (all OLS on log RV, level forecast exp(mu + s^2 / 2) as in log-HAR):
    kronos_lin  log RV_t = a + b log K_t
    har_kronos  log RV_t = a + HAR(t-1) + c log K_t
    har_window  log RV_t = a + HAR(t-1), fitted on exactly the same training days as the two
                above. It isolates what log K_t adds, since those models see far less history
                than the full-sample log-HAR benchmark.

K_t is Kronos's zero-shot forecast for day t, made at day t's forecast origin. Kronos
forecasts exist only for the evaluation days, so the head is trained on earlier evaluation
days: for a forecast of day t it uses the pairs (K_s, RV_s) with s < t, which are all known at
the origin of day t. The first min_train evaluation days are a warm-up and are not scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_cmaa.baselines.har import har_features

SPECS = ("kronos_lin", "har_kronos", "har_window")


def design(daily: pd.DataFrame, kronos: pd.Series) -> pd.DataFrame:
    """One row per Kronos day t: the target log RV_t and every feature known at t's origin."""
    har = har_features(daily["log_rv"]).shift(1)  # row t = HAR features at the end of the previous day
    df = har.loc[kronos.index].copy()
    df["log_k"] = np.log(kronos.to_numpy())
    df["y"] = daily["log_rv"].loc[kronos.index]
    return df


def forecast_calibrated(daily: pd.DataFrame, kronos: pd.Series, dates: pd.DatetimeIndex, spec: str,
                        min_train: int = 100) -> pd.Series:
    if spec not in SPECS:
        raise ValueError(spec)
    cols = {"kronos_lin": ["log_k"], "har_kronos": ["d", "w", "m", "log_k"], "har_window": ["d", "w", "m"]}[spec]
    df = design(daily, kronos)
    if df[["d", "w", "m", "log_k"]].isna().any().any():
        raise ValueError("missing features on a Kronos day")
    preds, coefs = {}, {}
    for t in dates:
        tr = df[df.index < t]
        if len(tr) < min_train:
            raise ValueError(f"only {len(tr)} training days before {t.date()}")
        A = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, tr["y"].to_numpy(), rcond=None)
        resid = tr["y"].to_numpy() - A @ beta
        s2 = resid.var(ddof=A.shape[1])
        mu = beta[0] + df.loc[t, cols].to_numpy(dtype=float) @ beta[1:]
        preds[t] = float(np.exp(mu + s2 / 2))
        coefs[t] = dict(zip(["const", *cols], beta.tolist()))
    out = pd.Series(preds)
    out.attrs["coefs"] = pd.DataFrame.from_dict(coefs, orient="index")
    return out
