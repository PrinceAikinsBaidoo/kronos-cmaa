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


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def block_bootstrap_means(losses: np.ndarray, reps: int, block: int, seed: int, chunk: int = 500) -> np.ndarray:
    """Moving-block bootstrap of the column means of `losses` [n, m]; returns [reps, m]."""
    rng = np.random.default_rng(seed)
    n = len(losses)
    nb = -(-n // block)
    out = np.empty((reps, losses.shape[1]))
    for r0 in range(0, reps, chunk):
        r = min(chunk, reps - r0)
        starts = rng.integers(0, n - block + 1, size=(r, nb))
        idx = (starts[:, :, None] + np.arange(block)).reshape(r, -1)[:, :n]
        out[r0:r0 + r] = losses[idx].mean(axis=1)
    return out


def mcs(losses: np.ndarray, names: list[str], alpha: float = 0.10, reps: int = 10_000, block: int = 5,
        seed: int = 0) -> dict:
    """Model Confidence Set (Hansen, Lunde and Nason 2011) with the T_max statistic.

    Models are eliminated one at a time (the one with the largest standardized loss relative to
    the set's average) and each gets the MCS p-value at its elimination (running maximum).
    The set at level alpha holds every model with p >= alpha."""
    L = np.asarray(losses, dtype=float)
    boot = block_bootstrap_means(L, reps, block, seed)
    lbar = L.mean(0)
    alive = list(range(L.shape[1]))
    pvals, running = {}, 0.0
    while len(alive) > 1:
        a = np.array(alive)
        d = lbar[a] - lbar[a].mean()
        z = (boot[:, a] - boot[:, a].mean(1, keepdims=True)) - d
        se = np.sqrt((z ** 2).mean(0))
        t = d / se
        p = float(((z / se).max(1) >= t.max()).mean())
        running = max(running, p)
        worst = int(a[np.argmax(t)])
        pvals[names[worst]] = running
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    return {"p_values": pvals, "set": [n for n in names if pvals[n] >= alpha], "alpha": alpha,
            "reps": reps, "block": block, "seed": seed}
