"""Training-window check for HAR plus weekday on the VALIDATION period.

Usage:
    python -m kronos_cmaa.run_train_window configs/data_btc.yaml configs/train_window.yaml

Compares expanding windows from several start dates and rolling windows against the reference
(expanding from the news models' first training day), and applies the decision rule fixed in
the config. Forecast days and exclusions are those of run_baselines.py. No news is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.har_news import design, forecast_har_news
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike, score
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=p.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def evaluate(rv: pd.Series, fc: dict[str, pd.Series], ref: str) -> dict:
    out = {"n": len(rv), "scores": score(rv, fc).to_dict(orient="index"), "dm_vs_reference": {}}
    for m in fc:
        if m == ref:
            continue
        for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
            la = loss(rv.to_numpy(), fc[m].loc[rv.index].to_numpy())
            lb = loss(rv.to_numpy(), fc[ref].loc[rv.index].to_numpy())
            out["dm_vs_reference"][f"{m}_{name}"] = diebold_mariano(la, lb)
    return out


def yearly_fits(daily: pd.DataFrame, end: pd.Timestamp) -> dict:
    """HAR plus weekday fitted separately on each calendar year before `end` (descriptive)."""
    X = design(daily, None, [])
    X = X[X["ok"] & (X.index < end)].dropna()
    feats = [c for c in X.columns if c not in ("y", "ok")]
    out = {}
    for yr, g in X.groupby(X.index.year):
        A = np.column_stack([np.ones(len(g)), g[feats].to_numpy(dtype=float)])
        beta, _, rank, _ = np.linalg.lstsq(A, g["y"].to_numpy(), rcond=None)
        r = g["y"].to_numpy() - A @ beta
        out[int(yr)] = {"n": len(g), "resid_sd": float(r.std(ddof=rank)), "mean_log_rv": float(g["y"].mean()),
                        **{k: float(v) for k, v in zip(["const"] + feats, beta)}}
    return out


def main(argv: list[str]) -> None:
    dcfg = yaml.safe_load(Path(argv[1]).read_text())
    wcfg = yaml.safe_load(Path(argv[2]).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    a = asset.lower()
    rv_path = DATA_PROCESSED / f"{a}_daily_rv.parquet"
    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v0, v1 = pd.Timestamp(sp["validation_start"], tz=tz), pd.Timestamp(sp["validation_end"], tz=tz)
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    assert v1 < pd.Timestamp(sp["test_start"], tz=tz)
    daily = daily.loc[:v1]           # hard cut: nothing from the test period
    window = daily.loc[v0:v1]
    dates = window.index[~window["low_quality"] & (window["rv"] > 0)]

    run = start_run(f"train_window_{a}_val", {"data": dcfg, "train_window": wcfg}, inputs=[rv_path])
    mt = wcfg["min_train"]
    ref = wcfg["reference"]
    fc = {ref: forecast_har_news(daily, None, dates, [], mt, pd.Timestamp(wcfg["train_start_news"][asset], tz=tz))}
    for name, s in wcfg["expanding_from"].items():
        fc[name] = forecast_har_news(daily, None, dates, [], mt, pd.Timestamp(s, tz=tz))
    for name, n in wcfg["rolling_days"].items():
        fc[name] = forecast_har_news(daily, None, dates, [], mt, window_days=n)

    rv = daily.loc[dates, "rv"]
    parts = {"all": rv, "overlap_with_pretraining": rv[rv.index <= cut], "after_pretraining": rv[rv.index > cut]}
    metrics = {"period": [str(v0.date()), str(v1.date())], "n_forecasts": len(dates),
               **{k: evaluate(v, fc, ref) for k, v in parts.items()}}

    # decision rule (configs/train_window.yaml)
    dm = metrics["all"]["dm_vs_reference"]
    cands = [m for m in fc if m != ref]
    p_one = {m: (dm[f"{m}_qlike"]["p_value"] if dm[f"{m}_qlike"]["stat"] < 0 else 1.0) for m in cands}
    p_holm = holm(p_one)
    q_all = {m: metrics["all"]["scores"][m]["qlike"] for m in fc}
    q_after = {m: metrics["after_pretraining"]["scores"][m]["qlike"] for m in fc}
    ok = [m for m in cands if p_holm[m] < wcfg["alpha"] and q_after[m] < q_after[ref]]
    chosen = min(ok, key=q_all.get) if ok else ref
    metrics["decision"] = {"p_better_two_sided_if_better": p_one, "p_holm": p_holm, "qualify": ok, "chosen": chosen}

    # diagnostics
    metrics["yearly_fits"] = yearly_fits(daily, v0)
    ql = {m: pd.Series(qlike(rv.to_numpy(), fc[m].loc[dates].to_numpy()), index=dates) for m in fc}
    monthly = (ql["start_2019"] - ql[ref]).groupby(dates.strftime("%Y-%m")).mean()
    metrics["monthly_qlike_diff_start2019_minus_reference"] = monthly.round(5).to_dict()

    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}}))
    for part in ["all", "after_pretraining"]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        print(pd.DataFrame(m["scores"]).T.round(4).to_string())
        for k, v in m["dm_vs_reference"].items():
            print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print("\ndecision:", metrics["decision"])
    print("\nyearly fits:\n", pd.DataFrame(metrics["yearly_fits"]).T.round(3).to_string())
    print("\nmonthly qlike diff (start_2019 - reference):\n", monthly.round(4).to_string())
    print(f"run saved to {run}")


if __name__ == "__main__":
    main(sys.argv)
