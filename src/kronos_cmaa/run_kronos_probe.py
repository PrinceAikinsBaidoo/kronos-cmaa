"""Linear probe on Kronos hidden states, validation period, scored against log-HAR.

Usage:
    python -m kronos_cmaa.run_kronos_probe configs/data_btc.yaml configs/kronos_probe.yaml [--workers 8]
        [--period test --states RUN_DIR]

The test period needs states extracted --through test; it has no zero-shot run.

Reads saved states (run_kronos_states.py) and the zero-shot run (for reference). No GPU.
"""

from __future__ import annotations

import os

# One BLAS thread per process; the forecast days are spread over processes instead.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from kronos_cmaa import DATA_PROCESSED, PROJECT_ROOT
from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.kronos_probe import SPECS, forecast_probe_parallel
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike  # noqa: E402
from kronos_cmaa.run_kronos_zs import evaluate as _evaluate
from kronos_cmaa.periods import PERIODS, forecast_days, tag
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def evaluate(rv: pd.Series, fc: dict[str, pd.Series]) -> dict:
    """Everything against log-HAR, plus the HAR-based probes against HAR plus weekday."""
    out = _evaluate(rv, fc)
    for m in ["har_probe", "har_dow_probe"]:
        for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
            la = loss(rv.to_numpy(), fc[m].loc[rv.index].to_numpy())
            lb = loss(rv.to_numpy(), fc["har_dow"].loc[rv.index].to_numpy())
            out["diebold_mariano"][f"{m}_vs_har_dow_{name}"] = diebold_mariano(la, lb)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_cfg")
    ap.add_argument("probe_cfg")
    ap.add_argument("--workers", type=int, default=8, help="processes; does not change the results")
    ap.add_argument("--period", choices=PERIODS, default="validation")
    ap.add_argument("--states", type=Path, help="states run folder (required for the test period)")
    a = ap.parse_args()
    test = a.period == "test"
    if test and a.states is None:
        ap.error("--period test needs --states")
    dcfg = yaml.safe_load(Path(a.data_cfg).read_text())
    pcfg = yaml.safe_load(Path(a.probe_cfg).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    rv_path = DATA_PROCESSED / f"{asset.lower()}_daily_rv.parquet"
    st_dir = a.states.resolve() if a.states else PROJECT_ROOT / pcfg["states_runs"][asset]
    st_path = st_dir / "states.parquet"
    zs_path = PROJECT_ROOT / pcfg["zero_shot_runs"][asset] / "predictions.parquet"

    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    v0, v1, daily, dates = forecast_days(daily, sp, a.period)

    if yaml.safe_load((st_dir / "config.yaml").read_text())["data"] != dcfg:
        raise RuntimeError("states were extracted with a different data config")
    states = pd.read_parquet(st_path).loc[:v1]
    if not dates.isin(states.index).all():
        raise RuntimeError("states do not cover the forecast days")
    zs = None if test else pd.read_parquet(zs_path)
    if zs is not None and not zs.index.equals(dates):
        raise RuntimeError("zero-shot run days differ from the evaluation days")

    grid = 10.0 ** np.arange(pcfg["lam_log10_min"], pcfg["lam_log10_max"] + 1e-9, pcfg["lam_log10_step"])
    run = start_run(f"kronos_probe_{asset.lower()}_{tag(a.period)}", {"data": dcfg, "probe": pcfg, "states_run": str(st_dir)},
                    inputs=[rv_path, st_path] + ([] if test else [zs_path]))
    fc = {"har_log": forecast_har_log(daily, dates), "har_dow": forecast_har_log(daily, dates, weekday=True)}
    if zs is not None:
        fc["kronos_zs"] = zs["kronos_zs"]
    info = {}
    for spec in SPECS:
        fc[spec] = forecast_probe_parallel(daily, states, dates, spec, workers=a.workers, lam_grid=grid, holdout_frac=pcfg["holdout_frac"],
                                  min_train=pcfg["min_train"])
        info[spec] = fc[spec].attrs["info"]
    if zs is not None and not np.allclose(fc["har_log"].to_numpy(), zs["har_log"].to_numpy(), rtol=1e-10):
        raise RuntimeError("log-HAR differs from the zero-shot run")

    rv = daily.loc[dates, "rv"]
    metrics = {
        "period": [str(v0.date()), str(v1.date())],
        "kronos_pretrain_end": str(cut.date()),
        "states_run": st_dir.name,
        "lam_grid_relative": grid.tolist(),
        "period_name": a.period,
        **{k: evaluate(p, fc) for k, p in {"all": rv, "overlap_with_pretraining": rv[rv.index <= cut],
                                           "after_pretraining": rv[rv.index > cut]}.items() if len(p) >= 10},
        "penalty": {s: {"share_at_grid_low_edge": float((i["grid_index"] == 0).mean()),
                        "share_at_grid_high_edge": float((i["grid_index"] == len(grid) - 1).mean()),
                        "median_lam_rel": float(i["lam_rel"].median()),
                        "mean_state_share_of_var": float(i["state_share"].mean())} for s, i in info.items()},
    }
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}}))
    pd.concat(info, axis=1).to_parquet(run / "probe_info.parquet")
    for part in [p for p in ["all", "overlap_with_pretraining", "after_pretraining"] if p in metrics]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        print(pd.DataFrame(m["scores"]).T.round(4).to_string())
        for k, v in m["diebold_mariano"].items():
            print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print("\npenalty:", metrics["penalty"])
    print(f"run saved to {run}")


if __name__ == "__main__":
    main()
