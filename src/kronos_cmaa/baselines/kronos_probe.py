"""Linear probe on Kronos hidden states, refit walk-forward before every forecast.

Specs (log RV target, level forecast exp(mu + s^2 / 2) as in log-HAR):
    probe      log RV_t = a + H_t b                (ridge on b)
    har_probe  log RV_t = a + HAR(t-1) g + H_t b   (HAR terms unpenalized, ridge on b)
    har_dow_probe  as har_probe plus unpenalized day-of-week indicators of day t. Added after
               the first probe run showed that BTC's gain over log-HAR was mostly weekday
               seasonality (Kronos sees bar timestamps); it asks whether H adds anything
               beyond HAR plus weekday.

H_t is the Kronos state at day t's origin (kronos_states.py), standardized on the training
rows. Training rows for a forecast of day t are all days s < t with a state, complete HAR
features and a valid target, the same rows log-HAR uses, so log-HAR is the like-for-like
benchmark.

The ridge penalty is chosen on the most recent `holdout_frac` of the training rows (fit on
the earlier part), then the model is refit on all rows. s^2 is the residual variance on that
held-out part, so the level correction is not shrunk by in-sample overfitting.
Unpenalized terms are handled by projecting them out first (Frisch-Waugh), which gives the
exact partially penalized ridge solution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_cmaa.baselines.har import har_features, weekday_dummies

SPECS = ("probe", "har_probe", "har_dow_probe")


def design(daily: pd.DataFrame, states: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Rows indexed by target day t: unpenalized HAR terms, state H_t, and log RV_t."""
    har = har_features(daily["log_rv"]).shift(1).loc[states.index]
    y = daily["log_rv"].loc[states.index]
    ok = ~daily["low_quality"].loc[states.index] & np.isfinite(y) & har.notna().all(axis=1)
    return har, states, y.where(ok)


class _Ridge:
    """Partially penalized ridge: Z unpenalized (includes the intercept), H penalized."""

    def __init__(self, Z: np.ndarray, H: np.ndarray, y: np.ndarray):
        self.Z = Z
        self.Q, _ = np.linalg.qr(Z)
        Hr = H - self.Q @ (self.Q.T @ H)
        self.yr = y - self.Q @ (self.Q.T @ y)
        self.U, self.s, self.Vt = np.linalg.svd(Hr, full_matrices=False)
        self.H, self.y = H, y

    def coef(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        b = self.Vt.T @ ((self.s / (self.s ** 2 + lam)) * (self.U.T @ self.yr))
        g, *_ = np.linalg.lstsq(self.Z, self.y - self.H @ b, rcond=None)
        return g, b


def forecast_probe(daily: pd.DataFrame, states: pd.DataFrame, dates: pd.DatetimeIndex, spec: str, *,
                   lam_grid: np.ndarray, holdout_frac: float = 0.2, min_train: int = 250) -> pd.Series:
    if spec not in SPECS:
        raise ValueError(spec)
    har, H_all, y_all = design(daily, states)
    preds, info = {}, {}
    for t in dates:
        tr = y_all.index[(y_all.index < t) & y_all.notna().to_numpy()]
        if len(tr) < min_train:
            raise ValueError(f"only {len(tr)} training days before {t.date()}")
        H = H_all.loc[tr].to_numpy(dtype=np.float64)
        mu_h, sd_h = H.mean(axis=0), H.std(axis=0) + 1e-8
        H = (H - mu_h) / sd_h
        ones = np.ones((len(tr), 1))
        Z = ones if spec == "probe" else np.column_stack([ones, har.loc[tr].to_numpy()])
        z_t = np.ones(1) if spec == "probe" else np.r_[1.0, har.loc[t].to_numpy(dtype=np.float64)]
        if spec == "har_dow_probe":
            Z = np.column_stack([Z, weekday_dummies(tr).to_numpy()])
            z_t = np.r_[z_t, weekday_dummies(pd.DatetimeIndex([t])).to_numpy()[0]]
            keep = np.any(Z != 0, axis=0)  # weekdays that never occur (gold weekends)
            Z, z_t = Z[:, keep], z_t[keep]
        y = y_all.loc[tr].to_numpy()
        n_fit = int(round(len(tr) * (1 - holdout_frac)))
        n = len(tr)

        # Choose the penalty on the held-out tail; the grid is relative to the sample size.
        fit = _Ridge(Z[:n_fit], H[:n_fit], y[:n_fit])
        errs = []
        for k in lam_grid:
            g, b = fit.coef(k * n_fit)
            errs.append(y[n_fit:] - Z[n_fit:] @ g - H[n_fit:] @ b)
        best = int(np.argmin([np.mean(e ** 2) for e in errs]))
        s2 = float(np.mean(errs[best] ** 2))

        g, b = _Ridge(Z, H, y).coef(lam_grid[best] * n)
        h_t = (states.loc[t].to_numpy(dtype=np.float64) - mu_h) / sd_h
        mu = float(z_t @ g + h_t @ b)
        preds[t] = float(np.exp(mu + s2 / 2))
        info[t] = {"mu": mu, "lam_rel": float(lam_grid[best]), "grid_index": best, "holdout_mse": s2, "n_train": n,
                   "state_share": float(np.var(H @ b) / np.var(y))}
    out = pd.Series(preds)
    out.attrs["info"] = pd.DataFrame.from_dict(info, orient="index")
    return out


def forecast_probe_parallel(daily: pd.DataFrame, states: pd.DataFrame, dates: pd.DatetimeIndex, spec: str, *,
                            workers: int, **kw) -> pd.Series:
    """forecast_probe with the forecast days split across processes. Each day is fitted on its
    own, so the result is identical to the serial version (tested)."""
    from concurrent.futures import ProcessPoolExecutor

    if workers <= 1:
        return forecast_probe(daily, states, dates, spec, **kw)
    chunks = [c for c in np.array_split(np.arange(len(dates)), workers) if len(c)]
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(_run_chunk, [(daily, states, dates[c], spec, kw) for c in chunks]))
    out = pd.concat([p for p, _ in parts])
    out.attrs["info"] = pd.concat([i for _, i in parts])
    return out


def _run_chunk(args):
    daily, states, dates, spec, kw = args
    f = forecast_probe(daily, states, dates, spec, **kw)
    info = f.attrs.pop("info")  # pandas would try to compare attrs when concatenating
    return f, info
