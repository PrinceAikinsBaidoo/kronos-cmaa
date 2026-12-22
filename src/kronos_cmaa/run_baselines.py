"""Walk-forward evaluation of classical baselines on the VALIDATION period only.

    python -m kronos_cmaa.run_baselines configs/data_btc.yaml

The test period is never touched here; the script refuses any forecast date after
validation_end.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.har import forecast_har_log, forecast_naive, forecast_rolling_mean
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike, score
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def main(argv: list[str]) -> None:
    cfg_path = Path(argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())
    sp = cfg["splits"]
    rv_path = DATA_PROCESSED / f"{cfg['asset'].lower()}_daily_rv.parquet"
    daily = pd.read_parquet(rv_path)

    v0, v1 = pd.Timestamp(sp["validation_start"], tz="UTC"), pd.Timestamp(sp["validation_end"], tz="UTC")
    assert v1 < pd.Timestamp(sp["test_start"], tz="UTC")
    daily = daily.loc[:v1]  # hard cut: nothing from the test period is even loaded past here
    window = daily.loc[v0:v1]
    dates = window.index[~window["low_quality"] & (window["rv"] > 0)]
    dropped = len(window) - len(dates)

    run = start_run(f"baselines_{cfg['asset'].lower()}_val", cfg, inputs=[rv_path])
    fc = {
        "naive_rw": forecast_naive(daily, dates),
        "mean_22d": forecast_rolling_mean(daily, dates, 22),
        "har_log": forecast_har_log(daily, dates),
    }
    rv = daily.loc[dates, "rv"]
    table = score(rv, fc)

    dm = {}
    for other in ["naive_rw", "mean_22d"]:
        for loss_name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
            la = loss(rv.to_numpy(), fc["har_log"].to_numpy())
            lb = loss(rv.to_numpy(), fc[other].loc[dates].to_numpy())
            dm[f"har_log_vs_{other}_{loss_name}"] = diebold_mariano(la, lb)

    metrics = {
        "period": [str(v0.date()), str(v1.date())],
        "n_forecasts": len(dates),
        "n_days_excluded_low_quality_or_zero": int(dropped),
        "scores": table.to_dict(orient="index"),
        "diebold_mariano": dm,
    }
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}}))

    print(table.round(4).to_string())
    for k, v in dm.items():
        print(f"DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print(f"run saved to {run}")


if __name__ == "__main__":
    main(sys.argv)
