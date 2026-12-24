"""HAR plus weekday plus news on the VALIDATION period, scored against HAR plus weekday.

Usage:
    python -m kronos_cmaa.run_har_news configs/data_btc.yaml configs/har_news.yaml

Forecast days and exclusions are those of run_baselines.py. Reads the daily news table
(news/embed.py); no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.har import forecast_har_log
from kronos_cmaa.baselines.har_news import daily_from_headlines, forecast_har_news, news_features
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike
from kronos_cmaa.run_kronos_zs import evaluate as _evaluate
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def evaluate(rv: pd.Series, fc: dict[str, pd.Series]) -> dict:
    """Everything against log-HAR (inherited), plus every news model against HAR plus weekday
    and against HAR plus weekday refit on the same days."""
    out = _evaluate(rv, fc)
    for m in [k for k in fc if "news" in k]:
        for base in ["har_dow", "har_dow_samewin"]:
            for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
                la = loss(rv.to_numpy(), fc[m].loc[rv.index].to_numpy())
                lb = loss(rv.to_numpy(), fc[base].loc[rv.index].to_numpy())
                out["diebold_mariano"][f"{m}_vs_{base}_{name}"] = diebold_mariano(la, lb)
    return out


def main(argv: list[str]) -> None:
    dcfg = yaml.safe_load(Path(argv[1]).read_text())
    ncfg = yaml.safe_load(Path(argv[2]).read_text())
    sp, asset = dcfg["splits"], dcfg["asset"]
    a = asset.lower()
    rv_path = DATA_PROCESSED / f"{a}_daily_rv.parquet"
    news_path = DATA_PROCESSED / f"news_daily_{a}.parquet"
    rows_path = DATA_PROCESSED / f"news_finbert_{a}.parquet"

    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v0, v1 = pd.Timestamp(sp["validation_start"], tz=tz), pd.Timestamp(sp["validation_end"], tz=tz)
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    assert v1 < pd.Timestamp(sp["test_start"], tz=tz)
    daily = daily.loc[:v1]           # hard cut: nothing from the test period
    window = daily.loc[v0:v1]
    dates = window.index[~window["low_quality"] & (window["rv"] > 0)]

    news_daily = pd.read_parquet(news_path)
    if not news_daily.index.equals(pd.read_parquet(rv_path).index):
        raise RuntimeError("news table is not on the price calendar")
    start = pd.Timestamp(ncfg["news_start"], tz=tz)
    feats = {"all": news_features(news_daily.loc[:v1], ncfg["volume_window"], start)}
    inputs = [rv_path, news_path]
    if asset == "XAUUSD":
        rows = pd.read_parquet(rows_path)
        rows = rows[~rows["local_price_listing"]]
        feats["nolocal"] = news_features(daily_from_headlines(rows, news_daily.index).loc[:v1],
                                         ncfg["volume_window"], start)
        inputs.append(rows_path)
    first = feats["all"].dropna().index.min()     # same training start for every news model
    print(f"{asset}: news features from {first.date()}, {len(dates)} forecast days")

    run = start_run(f"har_news_{a}_val", {"data": dcfg, "har_news": ncfg}, inputs=inputs)
    fc = {"har_log": forecast_har_log(daily, dates), "har_dow": forecast_har_log(daily, dates, weekday=True)}
    for name, cols in ncfg["specs"].items():
        fc[name] = forecast_har_news(daily, feats["all"], dates, cols, ncfg["min_train"], train_start=first)
    if "nolocal" in feats:
        fc[ncfg["gold_ablation"]] = forecast_har_news(daily, feats["nolocal"], dates, ncfg["specs"]["har_dow_news"],
                                                      ncfg["min_train"], train_start=first)
    rv = daily.loc[dates, "rv"]
    metrics = {
        "period": [str(v0.date()), str(v1.date())],
        "news_features_from": str(first.date()),
        "n_forecasts": len(dates),
        "all": evaluate(rv, fc),
        "overlap_with_pretraining": evaluate(rv[rv.index <= cut], fc),
        "after_pretraining": evaluate(rv[rv.index > cut], fc),
    }
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[dates] for k, v in fc.items()}}))
    for part in ["all", "after_pretraining"]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        print(pd.DataFrame(m["scores"]).T.round(4).to_string())
        for k, v in m["diebold_mariano"].items():
            if "_vs_har_dow" in k:
                print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print(f"run saved to {run}")


if __name__ == "__main__":
    main(sys.argv)
