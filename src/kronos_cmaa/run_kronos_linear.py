"""Calibrated Kronos baselines on the validation period, scored against log-HAR.

Usage:
    python -m kronos_cmaa.run_kronos_linear configs/data_btc.yaml configs/kronos_linear.yaml

Reads the saved zero-shot forecasts (no GPU). Scored days are the zero-shot run's days minus
the first min_train, which train the first head. The raw zero-shot forecast and the
full-history log-HAR are scored on the same days.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED, PROJECT_ROOT
from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.kronos_linear import SPECS, forecast_calibrated
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike
from kronos_cmaa.run_kronos_zs import evaluate as _evaluate
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def evaluate(rv: pd.Series, fc: dict[str, pd.Series]) -> dict:
    """Everything against log-HAR, plus har_kronos against har_window: the value of log K
    with the training sample held fixed."""
    out = _evaluate(rv, fc)
    for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
        la = loss(rv.to_numpy(), fc["har_kronos"].loc[rv.index].to_numpy())
        lb = loss(rv.to_numpy(), fc["har_window"].loc[rv.index].to_numpy())
        out["diebold_mariano"][f"har_kronos_vs_har_window_{name}"] = diebold_mariano(la, lb)
    return out


def main(argv: list[str]) -> None:
    dcfg = yaml.safe_load(Path(argv[1]).read_text())
    lcfg = yaml.safe_load(Path(argv[2]).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    rv_path = DATA_PROCESSED / f"{asset.lower()}_daily_rv.parquet"
    zs_dir = PROJECT_ROOT / lcfg["kronos_runs"][asset]
    zs_path = zs_dir / "predictions.parquet"

    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v0, v1 = pd.Timestamp(sp["validation_start"], tz=tz), pd.Timestamp(sp["validation_end"], tz=tz)
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    assert v1 < pd.Timestamp(sp["test_start"], tz=tz)
    daily = daily.loc[:v1]
    window = daily.loc[v0:v1]
    days = window.index[~window["low_quality"] & (window["rv"] > 0)]

    # The zero-shot run must cover exactly these days and agree with the current target data.
    zs = pd.read_parquet(zs_path)
    if not zs.index.equals(days):
        raise RuntimeError("zero-shot run days differ from the evaluation days")
    if not np.array_equal(zs["rv"].to_numpy(), daily.loc[days, "rv"].to_numpy()):
        raise RuntimeError("zero-shot run used different RV targets")
    if yaml.safe_load((zs_dir / "config.yaml").read_text())["data"] != dcfg:
        raise RuntimeError("zero-shot run used a different data config")
    kronos = zs[lcfg["feature"]]

    n0 = lcfg["min_train"]
    dates = days[n0:]
    run = start_run(f"kronos_linear_{asset.lower()}_val", {"data": dcfg, "linear": lcfg},
                    inputs=[rv_path, zs_path])
    fc = {"har_log": forecast_har_log(daily, dates), "kronos_zs": kronos.loc[dates]}
    coefs = {}
    for spec in SPECS:
        fc[spec] = forecast_calibrated(daily, kronos, dates, spec, min_train=n0)
        coefs[spec] = fc[spec].attrs["coefs"]
    if not np.allclose(fc["har_log"].to_numpy(), zs.loc[dates, "har_log"].to_numpy(), rtol=1e-10):
        raise RuntimeError("log-HAR differs from the zero-shot run")

    rv = daily.loc[dates, "rv"]
    metrics = {
        "period": [str(v0.date()), str(v1.date())],
        "scored_from": str(dates[0].date()),
        "warmup_days": n0,
        "kronos_pretrain_end": str(cut.date()),
        "zero_shot_run": zs_dir.name,
        "all": evaluate(rv, fc),
        "overlap_with_pretraining": evaluate(rv[rv.index <= cut], fc),
        "after_pretraining": evaluate(rv[rv.index > cut], fc),
        "coefficients_last_fit": {s: c.iloc[-1].to_dict() for s, c in coefs.items()},
        "coefficients_first_fit": {s: c.iloc[0].to_dict() for s, c in coefs.items()},
    }
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}}))
    pd.concat(coefs, axis=1).to_parquet(run / "coefficients.parquet")
    for part in ["all", "overlap_with_pretraining", "after_pretraining"]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        print(pd.DataFrame(m["scores"]).T.round(4).to_string())
        for k, v in m["diebold_mariano"].items():
            print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print("\nlast fit:", {s: {k: round(v, 3) for k, v in c.items()} for s, c in metrics["coefficients_last_fit"].items()})
    print(f"run saved to {run}")


if __name__ == "__main__":
    main(sys.argv)
