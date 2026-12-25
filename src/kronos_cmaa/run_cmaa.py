"""CMAA on the validation period (default) or the test period (docs/CMAA_DESIGN.md).

Usage:
    python -m kronos_cmaa.run_cmaa configs/data_btc.yaml configs/cmaa.yaml [--device cuda]
        [--variants cmaa cmaa_zero ...] [--seeds 0 1 ...] [--max-blocks N] [--resume RUN_DIR]
        [--period test --states STATES_RUN_DIR]

In the test period the linear controls come from their own test runs and are compared in
run_final.py; this runner only scores the CMAA variants against har_dow_samewin_r21.

Each refit block is saved to RUN_DIR/blocks/ as soon as it is done, so a stopped run can be
resumed. --max-blocks is for timing only; such runs are marked partial and not reported.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED, PROJECT_ROOT as ROOT
from kronos_cmaa.baselines.har_news import news_features
from kronos_cmaa.baselines.kronos_zs import Schedule
from kronos_cmaa.cmaa.data import load_inputs
from kronos_cmaa.cmaa.train import blocks, fit_block, level, training_rows
from kronos_cmaa.evaluation import diebold_mariano, mse_log, qlike, score
from kronos_cmaa.periods import PERIODS, forecast_days, tag
from kronos_cmaa.runlog import save_metrics, save_predictions, start_run


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def compare(rv: pd.Series, fc: dict, pairs: list) -> dict:
    out = {}
    for a, b in pairs:
        for name, loss in [("qlike", qlike), ("mse_log", mse_log)]:
            la = loss(rv.to_numpy(), fc[a].loc[rv.index].to_numpy())
            lb = loss(rv.to_numpy(), fc[b].loc[rv.index].to_numpy())
            out[f"{a}_vs_{b}_{name}"] = diebold_mariano(la, lb)
    return out


def evaluate(rv: pd.Series, fc: dict, primary: list, secondary: list) -> dict:
    out = {"n": len(rv), "scores": score(rv, fc).to_dict(orient="index"),
           "primary": compare(rv, fc, primary), "secondary": compare(rv, fc, secondary)}
    for loss in ["qlike", "mse_log"]:
        p = {f"{a}_vs_{b}": out["primary"][f"{a}_vs_{b}_{loss}"]["p_value"] for a, b in primary}
        out[f"primary_holm_{loss}"] = holm(p)
    return out


def controls(cfg: dict, asset: str, dates: pd.DatetimeIndex) -> dict:
    out = {}
    hn = pd.read_parquet(ROOT / cfg["control_runs"]["har_news"][asset] / "predictions.parquet")
    pr = pd.read_parquet(ROOT / cfg["control_runs"]["probe"][asset] / "predictions.parquet")
    for df, cols in [(hn, ["har_dow", "har_dow_samewin", "har_dow_news_sent"]), (pr, ["har_dow_probe"])]:
        if not pd.DatetimeIndex(df.index).equals(dates):
            raise RuntimeError("control run covers different days")
        for c in cols:
            out[c] = df[c]
    if not np.allclose(hn["har_dow"], pr["har_dow"], rtol=1e-10):
        raise RuntimeError("har_dow differs between control runs")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_cfg")
    ap.add_argument("cmaa_cfg")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--max-blocks", type=int)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--period", choices=PERIODS, default="validation")
    ap.add_argument("--states", type=Path, help="states run folder (required for the test period)")
    a = ap.parse_args()
    test = a.period == "test"
    if test and a.states is None:
        ap.error("--period test needs --states")
    dcfg = yaml.safe_load(Path(a.data_cfg).read_text())
    cfg = yaml.safe_load(Path(a.cmaa_cfg).read_text())
    variants = a.variants or cfg["variants"]
    seeds = cfg["seeds"] if a.seeds is None else a.seeds
    sp, asset = dcfg["splits"], dcfg["asset"]
    low = asset.lower()

    rv_path = DATA_PROCESSED / f"{low}_daily_rv.parquet"
    rows_path = DATA_PROCESSED / f"news_finbert_{low}.parquet"
    cls_path = DATA_PROCESSED / f"news_finbert_{low}_cls.npy"
    news_path = DATA_PROCESSED / f"news_daily_{low}.parquet"
    st_dir = a.states.resolve() if a.states else ROOT / cfg["kronos"]["states_runs"][asset]
    states_path = st_dir / "states.parquet"
    if yaml.safe_load((st_dir / "config.yaml").read_text())["data"] != dcfg:
        raise RuntimeError("states were extracted with a different data config")
    daily = pd.read_parquet(rv_path)
    tz = daily.index.tz
    cut = pd.Timestamp(sp["kronos_pretrain_end"], tz=tz)
    v0, v1, daily, dates = forecast_days(daily, sp, a.period)   # hard cut at the period's end

    states = pd.read_parquet(states_path)
    states.index = pd.DatetimeIndex(states.index)
    if tz is None and states.index.tz is not None:
        states.index = states.index.tz_localize(None)
    rows = pd.read_parquet(rows_path)
    cls = np.load(cls_path, mmap_mode="r")
    sched = Schedule(dcfg["target"].get("session", "utc"), dcfg["target"]["bars_per_day"])
    t0 = time.time()
    inp = load_inputs(daily, sched, states, rows, cls, cfg["news"]["max_headlines"], asset == "XAUUSD")
    print(f"{asset}: inputs ready in {time.time() - t0:.0f}s, {len(inp.cls)} headlines, {len(dates)} forecast days")

    run_cfg = {"data": dcfg, "cmaa": cfg, "variants": variants, "seeds": seeds, "device": a.device,
               "max_blocks": a.max_blocks, "period": a.period, "states_run": str(st_dir)}
    run = a.resume or start_run(f"cmaa_{low}_{tag(a.period)}" + ("_partial" if a.max_blocks else ""), run_cfg,
                                inputs=[rv_path, rows_path, cls_path, news_path, states_path])
    bdir = run / "blocks"
    bdir.mkdir(exist_ok=True)
    start_pos = int(inp.days.searchsorted(pd.Timestamp(cfg["train_start"][asset], tz=tz)))
    bl = blocks(inp.days.get_indexer(dates), cfg["refit_every"])[: a.max_blocks]
    res = []
    for k, fc_pos in enumerate(bl):
        f = bdir / f"block_{k:03d}.pkl"
        if f.exists():
            res.append(pickle.loads(f.read_bytes()))
            continue
        t1 = time.time()
        tr = training_rows(inp, int(fc_pos[0]), start_pos, cfg["min_train"])
        if np.isnan(inp.kron[fc_pos]).any():
            raise RuntimeError("missing Kronos states on a forecast day")
        r = fit_block(inp, tr, fc_pos, cfg, variants, seeds, a.device)
        f.write_bytes(pickle.dumps(r))
        res.append(r)
        ep = {v: [r["runs"][(v, s)]["epochs"] for s in seeds] for v in variants}
        print(f"block {k + 1}/{len(bl)}: {len(tr)} training days, {time.time() - t1:.0f}s, epochs {ep}", flush=True)

    used = inp.days[np.concatenate([r["fc_pos"] for r in res])]
    y = inp.X["y"].to_numpy(float)
    fc = {"har_dow_samewin_r21": np.concatenate([np.exp(r["base_fc"] + r["base_s2"] / 2) for r in res])}
    epochs = {}
    for v in variants:
        ens, per = [], {s: [] for s in seeds}
        for r in res:
            yh = y[r["ho_pos"]]
            mu = np.mean([r["runs"][(v, s)]["fc"] for s in seeds], 0)
            ph = np.mean([r["runs"][(v, s)]["ho"] for s in seeds], 0)
            ens.append(level(mu, yh, ph))
            for s in seeds:
                per[s].append(level(r["runs"][(v, s)]["fc"], yh, r["runs"][(v, s)]["ho"]))
        fc[v] = np.concatenate(ens)
        for s in seeds:
            fc[f"{v}_s{s}"] = np.concatenate(per[s])
        epochs[v] = [r["runs"][(v, s)]["epochs"] for r in res for s in seeds]
    fc = {k: pd.Series(v, index=used) for k, v in fc.items()}
    if a.max_blocks is None and not test:
        fc.update(controls(cfg, asset, dates))
    rv = daily.loc[used, "rv"]

    primary = [tuple(p) for p in cfg["primary_tests"] if all(m in fc for m in p)]
    secondary = [(x, y_) for x, y_ in [("cmaa", "cmaa_nokronos"), ("cmaa", "cmaa_meanpool"), ("cmaa", "har_dow_samewin"),
                                       ("cmaa", "har_dow_probe"), ("cmaa_zero", "har_dow_samewin_r21")]
                 if x in fc and y_ in fc]
    nd = news_features(pd.read_parquet(news_path).loc[:v1], 22, pd.Timestamp("2019-09-23", tz=tz))
    hi_news = nd["abn_volume"].reindex(used) >= nd["abn_volume"].reindex(used).quantile(0.9)
    base = fc["har_dow_samewin_r21"]
    hi_vol = base >= base.quantile(2 / 3)
    parts = {"all": rv, "overlap_with_pretraining": rv[rv.index <= cut], "after_pretraining": rv[rv.index > cut],
             "high_news": rv[hi_news.to_numpy()], "high_vol": rv[hi_vol.to_numpy()]}
    metrics = {"period": [str(v0.date()), str(v1.date())], "period_name": a.period, "n_forecasts": len(used), "partial": a.max_blocks is not None,
               "epochs": {v: {"mean": float(np.mean(e)), "zero_share": float(np.mean(np.array(e) == 0)), "all": e}
                          for v, e in epochs.items()},
               **{k: evaluate(p, fc, primary, secondary) for k, p in parts.items() if len(p) >= 10}}
    save_metrics(run, metrics)
    save_predictions(run, pd.DataFrame({"rv": rv, **{k: v.loc[used] for k, v in fc.items()}}))
    for part in [p for p in ["all", "after_pretraining"] if p in metrics]:
        m = metrics[part]
        print(f"\n{part} (n={m['n']})")
        sc = pd.DataFrame(m["scores"]).T
        print(sc[~sc.index.str.contains("_s[0-9]$")].round(4).to_string())
        for k, v in {**m["primary"], **m["secondary"]}.items():
            print(f"  DM {k}: stat={v['stat']:.2f} p={v['p_value']:.4f}")
    print(f"run saved to {run}")


if __name__ == "__main__":
    main()
