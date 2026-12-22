"""GARCH-family baselines on daily log returns, refit on an expanding window before every forecast.

Each model forecasts the conditional variance of day t's return using returns up to day t-1.
BTC trades 24/7, so there is no overnight gap and this variance targets the same quantity as
daily realized variance (RV is the less noisy measurement of it). Returns are scaled by 100
for numerical stability and the forecast is scaled back.

Same contract as har.py: a forecast for day t only reads rows with date < t.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

SCALE = 100.0

SPECS = {
    # name: (vol, p, o, q)
    "garch11_t": ("GARCH", 1, 0, 1),
    "gjr_garch11_t": ("GARCH", 1, 1, 1),   # asymmetric (leverage) term
    "egarch11_t": ("EGARCH", 1, 1, 1),
}


def _fit(y: pd.Series, vol: str, p: int, o: int, q: int, start: np.ndarray | None):
    am = arch_model(y, mean="Constant", vol=vol, p=p, o=o, q=q, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off", starting_values=start, options={"maxiter": 1000})
        if res.convergence_flag != 0 and start is not None:
            res = am.fit(disp="off", options={"maxiter": 1000})  # retry from default start
    return res


def forecast_garch(daily: pd.DataFrame, dates: pd.DatetimeIndex, spec: str = "garch11_t",
                   min_train: int = 500) -> pd.Series:
    vol, p, o, q = SPECS[spec]
    ret = daily["ret"] * SCALE
    preds, start, nonconv = {}, None, 0
    for t in dates:
        y = ret.loc[:t - pd.Timedelta(days=1)].dropna()
        if len(y) < min_train:
            raise ValueError(f"only {len(y)} returns before {t.date()}")
        res = _fit(y, vol, p, o, q, start)
        var = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        # Guard: an optimizer can report success yet produce a degenerate model
        # (e.g. EGARCH forecasting ~1e-100). Treat a forecast more than 100x away from the
        # recent sample variance as a failure, fall back to that sample variance, and count it.
        ref = float(y.iloc[-22:].var())
        bad = res.convergence_flag != 0 or not np.isfinite(var) or not (ref / 100 <= var <= ref * 100)
        if bad:
            nonconv += 1
            var = ref
            start = None
        else:
            start = res.params.to_numpy()  # warm start next day's fit (speed only)
        preds[t] = var / SCALE**2
    out = pd.Series(preds)
    out.attrs["n_fallback"] = nonconv
    return out
