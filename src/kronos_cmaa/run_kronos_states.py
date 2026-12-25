"""Extract Kronos hidden states for every trading day from the start of the data to the end
of validation (default; nothing from the test period is loaded) or, with --through test, to the
end of the test period. States are inputs only: day d's state reads bars closing before d's
forecast origin, never the day's own RV.

Usage:
    python -m kronos_cmaa.run_kronos_states configs/data_btc.yaml configs/kronos_states.yaml [--through test]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.kronos_states import extract_states
from kronos_cmaa.baselines.kronos_zs import Schedule, load_predictor
from kronos_cmaa.periods import PERIODS, period_bounds
from kronos_cmaa.runlog import save_metrics, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_cfg")
    ap.add_argument("states_cfg")
    ap.add_argument("--through", choices=PERIODS, default="validation")
    a = ap.parse_args()
    dcfg = yaml.safe_load(Path(a.data_cfg).read_text())
    kcfg = yaml.safe_load(Path(a.states_cfg).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    rv_path = DATA_PROCESSED / f"{asset.lower()}_daily_rv.parquet"
    bars_path = DATA_PROCESSED / f"{asset.lower()}_{dcfg['interval']}.parquet"

    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    _, v1 = period_bounds(sp, a.through, tz)
    v1 = min(v1, daily.index.max())
    sched = Schedule(dcfg["target"].get("session", "utc"), dcfg["target"]["bars_per_day"])
    bars = pd.read_parquet(bars_path)
    nxt = daily.index[daily.index > v1]
    if len(nxt):   # no bar at or after the next day's origin is loaded
        bars = bars[bars["open_time"] < sched.origin(nxt[0])].reset_index(drop=True)

    # Every day up to the end of validation with a full context window before its origin.
    n_before = bars["open_time"].searchsorted(
        pd.DatetimeIndex([sched.origin(d) for d in daily.loc[:v1].index]) - pd.Timedelta("5min"), side="right")
    days = daily.loc[:v1].index[n_before >= kcfg["context"]]

    suffix = "" if a.through == "validation" else "_through_test"
    run = start_run(f"kronos_states_{kcfg['model'].split('/')[-1].lower()}_{asset.lower()}{suffix}",
                    {"data": dcfg, "states": kcfg}, inputs=[rv_path, bars_path])
    pred = load_predictor(kcfg["model"], kcfg["max_context"])
    t = time.time()
    states = extract_states(bars, days, sched, pred.model, pred.tokenizer, context=kcfg["context"],
                            batch=kcfg["batch"], device=pred.device)
    states.to_parquet(run / "states.parquet", compression="zstd")
    save_metrics(run, {"n_days": len(days), "first_day": str(days[0].date()), "last_day": str(days[-1].date()),
                       "dim": states.shape[1], "runtime_minutes": round((time.time() - t) / 60, 1)})
    print(f"{len(days)} days {days[0].date()} to {days[-1].date()}, {states.shape[1]} dims, "
          f"{(time.time() - t) / 60:.1f} min; run saved to {run}")


if __name__ == "__main__":
    main()
