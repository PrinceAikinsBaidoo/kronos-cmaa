"""Kronos zero-shot RV forecasts on the validation period, scored against log-HAR.

Usage:
    python -m kronos_cmaa.run_kronos_zs configs/data_btc.yaml configs/kronos_zs.yaml [--limit N]

Forecast days and exclusions are exactly those of run_baselines.py. Scores are reported for
the whole validation period and separately before and after Kronos's pretraining cutoff
(splits.kronos_pretrain_end), to measure any benefit from overlap with pretraining.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.kronos_zs import Schedule, forecast_kronos, load_predictor
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike, score
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def evaluate(rv: pd.Series, fc: dict[str, pd.Series]) -> dict:
    out = {"n": int(len(rv)), "scores": score(rv, fc).to_dict(orient="index"), "diebold_mariano": {}}
    for m in [k for k in fc if k != "har_log"]:
        for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
            la, lb = loss(rv.to_numpy(), fc[m].loc[rv.index].to_numpy()), loss(rv.to_numpy(), fc["har_log"].loc[rv.index].to_numpy())
            out["diebold_mariano"][f"{m}_vs_har_log_{name}"] = diebold_mariano(la, lb)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_cfg")
    ap.add_argument("kronos_cfg")
    ap.add_argument("--limit", type=int, default=None, help="only the first N days (smoke test, not recorded)")
    ap.add_argument("--resume", default=None, help="run folder of an interrupted run to continue")
    a = ap.parse_args()
    dcfg = yaml.safe_load(Path(a.data_cfg).read_text())
    kcfg = yaml.safe_load(Path(a.kronos_cfg).read_text())
    sp = dcfg["splits"]

    rv_path = DATA_PROCESSED / f"{dcfg['asset'].lower()}_daily_rv.parquet"
    bars_path = DATA_PROCESSED / f"{dcfg['asset'].lower()}_{dcfg['interval']}.parquet"
    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v0, v1 = pd.Timestamp(sp["validation_start"], tz=tz), pd.Timestamp(sp["validation_end"], tz=tz)
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    assert v1 < pd.Timestamp(sp["test_start"], tz=tz)
    daily = daily.loc[:v1]
    window = daily.loc[v0:v1]
    dates = window.index[~window["low_quality"] & (window["rv"] > 0)]
    if a.limit:
        dates = dates[: a.limit]

    # Hard cut on the bars too: nothing at or after the start of the test period is loaded.
    sched = Schedule(dcfg["target"].get("session", "utc"), dcfg["target"]["bars_per_day"])
    bars = pd.read_parquet(bars_path)
    bars = bars[bars["open_time"] < sched.origin(pd.Timestamp(sp["test_start"], tz=tz))].reset_index(drop=True)

    run = None
    if a.resume:
        run = Path(a.resume)
        saved = yaml.safe_load((run / "config.yaml").read_text())
        if saved != {"data": dcfg, "kronos": kcfg}:
            raise RuntimeError("config differs from the interrupted run; start a new run instead")
    elif not a.limit:
        # Recorded before the long computation, so the commit and tree state are those that ran.
        name = kcfg["model"].split("/")[-1].lower()
        run = start_run(f"kronos_zs_{name}_{dcfg['asset'].lower()}_val", {"data": dcfg, "kronos": kcfg},
                        inputs=[rv_path, bars_path], seed=kcfg["seed"])
        print(f"run folder: {run}", flush=True)

    predictor = load_predictor(kcfg["model"], kcfg["max_context"])
    t0 = time.time()
    kz = forecast_kronos(bars, dates, sched, predictor, context=kcfg["context"], n_paths=kcfg["n_paths"],
                         days_per_batch=kcfg["days_per_batch"], T=kcfg["T"], top_p=kcfg["top_p"], seed=kcfg["seed"],
                         checkpoint=(run / "partial.parquet") if run else None)
    secs = time.time() - t0
    print(f"Kronos: {len(dates)} days, {secs/60:.1f} min this session")
    if a.limit:
        print(kz.join(daily["rv"]).head(a.limit).to_string())
        return
    fc = {"har_log": forecast_har_log(daily, dates), "kronos_zs": kz["rv_mean"], "kronos_zs_median": kz["rv_median"]}
    rv = daily.loc[dates, "rv"]
    metrics = {
        "period": [str(v0.date()), str(v1.date())],
        "kronos_pretrain_end": str(cut.date()),
        "runtime_minutes_last_session": round(secs / 60, 1),
        "resumed": bool(a.resume),
        "all": evaluate(rv, fc),
        "overlap_with_pretraining": evaluate(rv[rv.index <= cut], fc),
        "after_pretraining": evaluate(rv[rv.index > cut], fc),
    }
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}, "kronos_rv_sd": kz["rv_sd"]}))
    for part in ["all", "overlap_with_pretraining", "after_pretraining"]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        print(pd.DataFrame(m["scores"]).T.round(4).to_string())
        for k, v in m["diebold_mariano"].items():
            print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print(f"run saved to {run}")


if __name__ == "__main__":
    main()
