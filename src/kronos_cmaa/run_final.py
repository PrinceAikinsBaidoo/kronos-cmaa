"""Final comparison of all models on one period: primary hypotheses with Holm correction,
secondary tests, splits and the Model Confidence Set (configs/final.yaml).

Usage:
    python -m kronos_cmaa.run_final configs/data_btc.yaml configs/final.yaml --period test \
        --har-news RUN --probe RUN --cmaa RUN

Every run must be for the same period, asset and forecast days, from a clean git tree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED
from kronos_cmaa.baselines.har_news import news_features
from kronos_cmaa.evaluation import diebold_mariano, holm, mcs, mse_log, qlike, score
from kronos_cmaa.periods import PERIODS, forecast_days, tag
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run

LOSSES = {"qlike": qlike, "mse_log": mse_log}


def load(run: Path, period: str, asset: str) -> pd.DataFrame:
    meta = json.loads((run / "meta.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    met = json.loads((run / "metrics.json").read_text())
    if meta.get("git_dirty"):
        raise RuntimeError(f"{run.name} was made from a dirty tree")
    if met.get("period_name", "validation") != period:
        raise RuntimeError(f"{run.name} is not a {period} run")
    if met.get("partial"):
        raise RuntimeError(f"{run.name} is partial")
    if cfg["data"]["asset"] != asset:
        raise RuntimeError(f"{run.name} is for another asset")
    return pd.read_parquet(run / "predictions.parquet")


def dm_table(rv: pd.Series, fc: dict, pairs: list) -> dict:
    out = {}
    for a, b in pairs:
        for name, loss in LOSSES.items():
            la = loss(rv.to_numpy(), fc[a].loc[rv.index].to_numpy())
            lb = loss(rv.to_numpy(), fc[b].loc[rv.index].to_numpy())
            out[f"{a}_vs_{b}_{name}"] = diebold_mariano(la, lb)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_cfg")
    ap.add_argument("final_cfg")
    ap.add_argument("--period", choices=PERIODS, required=True)
    ap.add_argument("--har-news", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--cmaa", type=Path, required=True)
    a = ap.parse_args()
    dcfg = yaml.safe_load(Path(a.data_cfg).read_text())
    cfg = yaml.safe_load(Path(a.final_cfg).read_text())
    asset, low = dcfg["asset"], dcfg["asset"].lower()
    rv_path = DATA_PROCESSED / f"{low}_daily_rv.parquet"
    news_path = DATA_PROCESSED / f"news_daily_{low}.parquet"
    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    v0, v1, daily, dates = forecast_days(daily, dcfg["splits"], a.period)

    runs = {"har_news": a.har_news.resolve(), "probe": a.probe.resolve(), "cmaa": a.cmaa.resolve()}
    fc, rv = {}, None
    for src, run in runs.items():
        df = load(run, a.period, asset)
        if not pd.DatetimeIndex(df.index).equals(dates):
            raise RuntimeError(f"{run.name} covers different days")
        if rv is None:
            rv = df["rv"]
        elif not np.allclose(df["rv"], rv, rtol=0, atol=0):
            raise RuntimeError(f"{run.name} has a different RV target")
        for m in cfg["sources"][src]:
            fc[m] = df[m]
    if not np.allclose(rv, daily.loc[dates, "rv"], rtol=0, atol=0):
        raise RuntimeError("RV target differs from the data file")
    fc = {m: fc[m] for m in cfg["models"]}

    nd = pd.read_parquet(news_path).loc[:v1]
    feats = news_features(nd, 22, pd.Timestamp("2019-09-23", tz=tz)).reindex(dates)
    base = fc["har_dow_samewin_r21"]
    masks = {"all": np.ones(len(dates), bool),
             "no_outage": ~nd["news_missing"].reindex(dates).fillna(False).to_numpy(bool),
             "high_news": (feats["abn_volume"] >= feats["abn_volume"].quantile(0.9)).to_numpy(),
             "high_vol": (base >= base.quantile(2 / 3)).to_numpy()}

    run = start_run(f"final_{low}_{tag(a.period)}", {"data": dcfg, "final": cfg, "runs": {k: str(v) for k, v in runs.items()}},
                    inputs=[rv_path, news_path] + [r / "predictions.parquet" for r in runs.values()])
    prim = [tuple(p) for p in cfg["primary_tests"]]
    out = {"period": [str(v0.date()), str(v1.date())], "period_name": a.period, "splits": {}}
    for sname in cfg["splits"]:
        r = rv[masks[sname]]
        res = {"n": len(r), "scores": score(r, fc).to_dict(orient="index"),
               "primary": dm_table(r, fc, prim), "secondary": dm_table(r, fc, [tuple(p) for p in cfg["secondary_tests"]])}
        for loss in LOSSES:
            p = {f"{x}_vs_{y}": res["primary"][f"{x}_vs_{y}_{loss}"]["p_value"] for x, y in prim}
            adj = holm(p)
            res[f"primary_holm_{loss}"] = {k: {"p_holm": adj[k], "cmaa_lower": res["primary"][f"{k}_{loss}"]["stat"] < 0,
                                              "holds": adj[k] < cfg["alpha"] and res["primary"][f"{k}_{loss}"]["stat"] < 0}
                                          for k in adj}
        if sname in cfg["mcs"]["splits"]:
            res["mcs"] = {}
            for loss in cfg["mcs"]["losses"]:
                L = np.column_stack([LOSSES[loss](r.to_numpy(), fc[m].loc[r.index].to_numpy()) for m in cfg["models"]])
                res["mcs"][loss] = mcs(L, cfg["models"], cfg["mcs"]["alpha"], cfg["mcs"]["reps"], cfg["mcs"]["block"],
                                       cfg["mcs"]["seed"])
        out["splits"][sname] = res
    ph = out["splits"][cfg["primary_split"]][f"primary_holm_{cfg['primary_loss']}"]
    out["verdict"] = {"H1": ph["cmaa_vs_har_dow_samewin_r21"]["holds"], "H2": ph["cmaa_vs_cmaa_zero"]["holds"],
                      "H3": ph["cmaa_vs_cmaa_shuffled"]["holds"], "H4": ph["cmaa_vs_har_dow_news_sent"]["holds"]}
    out["verdict"]["news_helps_cmaa"] = out["verdict"]["H2"] and out["verdict"]["H3"]
    save_metrics(run, out)
    save_predictions(run, pd.DataFrame({"rv": rv, **fc}))

    for sname, res in out["splits"].items():
        print(f"\n{sname} (n={res['n']})")
        print(pd.DataFrame(res["scores"]).T[["qlike", "mse_log"]].round(4).to_string())
        for loss in LOSSES:
            print(f"  primary, {loss}:", {k: (round(v["p_holm"], 3), v["holds"]) for k, v in res[f"primary_holm_{loss}"].items()})
        for loss, m in res.get("mcs", {}).items():
            print(f"  MCS {loss}: {m['set']}")
    print("\nverdict:", out["verdict"])
    print(f"run saved to {run}")


if __name__ == "__main__":
    main()
