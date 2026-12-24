"""Extract Kronos hidden states for every trading day from the start of the data to the end
of validation. Nothing from the test period is loaded.

Usage:
    python -m kronos_cmaa.run_kronos_states configs/data_btc.yaml configs/kronos_states.yaml
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.kronos_states import extract_states
from kronos_cmaa.baselines.kronos_zs import Schedule, load_predictor
from kronos_cmaa.runlog import save_metrics, start_run


def main(argv: list[str]) -> None:
    dcfg = yaml.safe_load(Path(argv[1]).read_text())
    kcfg = yaml.safe_load(Path(argv[2]).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    rv_path = DATA_PROCESSED / f"{asset.lower()}_daily_rv.parquet"
    bars_path = DATA_PROCESSED / f"{asset.lower()}_{dcfg['interval']}.parquet"

    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v1, t0 = pd.Timestamp(sp["validation_end"], tz=tz), pd.Timestamp(sp["test_start"], tz=tz)
    assert v1 < t0
    sched = Schedule(dcfg["target"].get("session", "utc"), dcfg["target"]["bars_per_day"])
    bars = pd.read_parquet(bars_path)
    bars = bars[bars["open_time"] < sched.origin(t0)].reset_index(drop=True)

    # Every day up to the end of validation with a full context window before its origin.
    n_before = bars["open_time"].searchsorted(
        pd.DatetimeIndex([sched.origin(d) for d in daily.loc[:v1].index]) - pd.Timedelta("5min"), side="right")
    days = daily.loc[:v1].index[n_before >= kcfg["context"]]

    run = start_run(f"kronos_states_{kcfg['model'].split('/')[-1].lower()}_{asset.lower()}",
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
    main(sys.argv)
