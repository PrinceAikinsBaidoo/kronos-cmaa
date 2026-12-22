"""Forecast loss functions and the Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Patton (2011) QLIKE, robust to noise in the RV proxy. Lower is better, 0 is perfect."""
    ratio = rv / f
    return ratio - np.log(ratio) - 1.0


def mse_log(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (np.log(rv) - np.log(f)) ** 2


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = 1) -> dict:
    """DM test of equal predictive accuracy, Newey-West HAC variance with horizon-1 lags,
    plus the Harvey-Leybourne-Newbold small-sample correction.
    Negative statistic means model A has lower loss than model B."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma0 = dc @ dc / n
    lrv = gamma0
    for k in range(1, horizon):
        gk = dc[k:] @ dc[:-k] / n
        lrv += 2 * (1 - k / horizon) * gk
    dm = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"stat": float(stat), "p_value": float(p), "mean_loss_diff": float(dbar), "n": n}


def score(rv: pd.Series, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, f in forecasts.items():
        f = f.loc[rv.index]
        rows.append({
            "model": name,
            "qlike": float(qlike(rv.to_numpy(), f.to_numpy()).mean()),
            "mse_log": float(mse_log(rv.to_numpy(), f.to_numpy()).mean()),
            "n": len(rv),
        })
    return pd.DataFrame(rows).set_index("model")
