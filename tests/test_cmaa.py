"""CMAA: nesting of HAR plus weekday, no look-ahead, determinism, and a planted-signal check."""

import copy

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.har_news import design, forecast_har_news
from kronos_cmaa.cmaa.data import Inputs, windows
from kronos_cmaa.cmaa.train import fit_block, training_rows

CFG = {
    "news": {"cls_pca": 6}, "kronos": {"pca": 4},
    "model": {"width": 16, "heads": 2, "dropout": 0.0, "head_hidden": 16, "zero_init_head": True},
    "train": {"lr": 3e-3, "weight_decay": 1e-2, "batch": 32, "max_epochs": 60, "patience": 10,
              "holdout_frac": 0.2, "headline_dropout": 0.0},
}


def _inputs(n=420, seed=0, planted=0.0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
    has = rng.random(n) < 0.35                       # days carrying the planted headline
    log_rv = np.empty(n); log_rv[0] = -8
    for i in range(1, n):
        log_rv[i] = -8 + 0.8 * (log_rv[i - 1] + 8) + rng.normal(0, 0.3) + planted * has[i]
    daily = pd.DataFrame({"rv": np.exp(log_rv), "log_rv": log_rv, "low_quality": False}, index=days)
    cnt = rng.poisson(8, n) + 1
    day_pos = np.repeat(np.arange(n), cnt)
    H = len(day_pos)
    cls = rng.normal(0, 1, (H, 24)).astype(np.float32)
    u = np.zeros(24, dtype=np.float32); u[0] = 8.0
    first = np.r_[0, np.cumsum(cnt)[:-1]]
    cls[first[has]] += u                             # one headline of each planted day
    extra = np.column_stack([rng.dirichlet([1, 1, 1], H), rng.random(H)]).astype(np.float32)
    avail = rng.integers(0, 10**9, H)
    inp = Inputs(days, design(daily, None, []), rng.normal(0, 1, (n, 16)).astype(np.float32), cls, extra,
                 windows(day_pos, avail, n, 256))
    return daily, inp, day_pos


def _block(inp, fc_pos, variants=("cmaa",), seeds=(0,), cfg=CFG, max_epochs=None):
    tr = training_rows(inp, int(fc_pos[0]), 30, 100)
    return fit_block(inp, tr, np.asarray(fc_pos), cfg, list(variants), list(seeds), "cpu", max_epochs)


def test_zero_head_equals_har_plus_weekday_on_same_days():
    daily, inp, _ = _inputs()
    t = 400
    r = _block(inp, [t], max_epochs=0)
    assert r["runs"][("cmaa", 0)]["fc"][0] == r["base_fc"][0]
    har = forecast_har_news(daily, None, daily.index[[t]], [], min_train=100, train_start=daily.index[30])
    assert np.exp(r["base_fc"][0] + r["base_s2"] / 2) == pytest.approx(har.iloc[0], rel=1e-10)


def test_future_inputs_do_not_change_forecast():
    _, inp, day_pos = _inputs(planted=1.0)
    t = 400
    a = _block(inp, [t], variants=("cmaa", "cmaa_shuffled"))
    inp2 = copy.deepcopy(inp)
    later = day_pos > t
    inp2.cls[later] = 50.0
    inp2.extra[later] = 0.9
    inp2.kron[t + 1:] = 7.0
    inp2.X.loc[inp2.X.index[t]:, "y"] += 5.0             # targets from day t on are unknown at t
    b = _block(inp2, [t], variants=("cmaa", "cmaa_shuffled"))
    for k in a["runs"]:
        assert b["runs"][k]["fc"][0] == pytest.approx(a["runs"][k]["fc"][0], rel=1e-6)
        assert a["runs"][k]["epochs"] == b["runs"][k]["epochs"]


def test_own_headlines_change_forecast():
    _, inp, day_pos = _inputs(planted=1.0)
    t = 400
    a = _block(inp, [t])
    assert a["runs"][("cmaa", 0)]["epochs"] > 0
    inp2 = copy.deepcopy(inp)
    inp2.cls[day_pos == t, 0] += 8.0
    b = _block(inp2, [t])
    assert b["runs"][("cmaa", 0)]["fc"][0] != pytest.approx(a["runs"][("cmaa", 0)]["fc"][0], rel=1e-6)


def test_deterministic_on_cpu():
    _, inp, _ = _inputs(planted=1.0)
    a = _block(inp, [400, 401, 402])
    b = _block(inp, [400, 401, 402])
    assert np.array_equal(a["runs"][("cmaa", 0)]["fc"], b["runs"][("cmaa", 0)]["fc"])


def test_planted_headline_is_learned_and_shuffling_removes_it():
    _, inp, _ = _inputs(planted=1.0)
    fc = np.arange(360, 420)
    r = _block(inp, fc, variants=("cmaa", "cmaa_shuffled", "cmaa_zero"))
    y = inp.X["y"].to_numpy()[fc]
    mse = lambda m: np.mean((y - m) ** 2)
    base = mse(r["base_fc"])
    assert mse(r["runs"][("cmaa", 0)]["fc"]) < 0.6 * base
    assert mse(r["runs"][("cmaa_shuffled", 0)]["fc"]) > 0.9 * base
    assert mse(r["runs"][("cmaa_zero", 0)]["fc"]) > 0.9 * base
