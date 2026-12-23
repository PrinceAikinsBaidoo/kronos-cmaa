"""Kronos forecaster plumbing: forecast times, context cut-off and path RV (no model needed)."""

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.kronos_zs import Schedule, context_window, path_rv
from kronos_cmaa.targets import daily_realized_variance, trading_day

BTC = Schedule("utc", 288)
GOLD = Schedule("ny1700", 276)


def test_origins():
    assert BTC.origin(pd.Timestamp("2024-03-05", tz="UTC")) == pd.Timestamp("2024-03-05 00:00", tz="UTC")
    # Monday's gold day starts Sunday 17:00 New York: 21:00 UTC in summer, 22:00 UTC in winter.
    assert GOLD.origin(pd.Timestamp("2024-07-08")) == pd.Timestamp("2024-07-07 21:00", tz="UTC")
    assert GOLD.origin(pd.Timestamp("2024-12-09")) == pd.Timestamp("2024-12-08 22:00", tz="UTC")


@pytest.mark.parametrize("day", ["2024-07-08", "2024-12-09", "2024-03-11", "2024-11-04"])
def test_gold_schedule_matches_target_labels(day):
    ft = GOLD.future_times(pd.Timestamp(day))
    assert len(ft) == 276
    assert (trading_day(ft, "ny1700") == pd.Timestamp(day)).all()
    assert ft[0].tz_convert("America/New_York").strftime("%H:%M") == "18:00"
    assert ft[-1].tz_convert("America/New_York").strftime("%H:%M") == "16:55"


def test_btc_schedule_matches_target_labels():
    ft = BTC.future_times(pd.Timestamp("2024-03-05", tz="UTC"))
    assert len(ft) == 288 and (ft.floor("D") == pd.Timestamp("2024-03-05", tz="UTC")).all()


def test_context_stops_at_origin_and_ignores_the_future():
    t = pd.date_range("2024-03-04 00:00", "2024-03-06 00:00", freq="5min", tz="UTC")
    bars = pd.DataFrame({"open_time": t, "open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(len(t), dtype=float)})
    origin = BTC.origin(pd.Timestamp("2024-03-05", tz="UTC"))
    ctx = context_window(bars, origin, 100)
    assert ctx["open_time"].iloc[-1] == origin - pd.Timedelta("5min") and len(ctx) == 100
    future = bars["open_time"] >= origin
    corrupted = bars.copy()
    corrupted.loc[future, ["open", "high", "low", "close"]] = 1e9
    pd.testing.assert_frame_equal(context_window(corrupted, origin, 100), ctx)


@pytest.mark.parametrize("sched", [BTC, GOLD])
def test_path_rv_matches_target(sched):
    rng = np.random.default_rng(0)
    day = pd.Timestamp("2024-07-09", tz="UTC") if sched is BTC else pd.Timestamp("2024-07-09")
    ft = sched.future_times(day)
    prev = pd.DatetimeIndex([sched.origin(day) - pd.Timedelta("1h")])  # last bar before the day
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(ft) + 1)))
    bars = pd.DataFrame({"open_time": prev.append(ft), "close": close})
    target = daily_realized_variance(bars, 1, sched.session).loc[day, "rv"]
    assert path_rv(close[0], close[None, 1:], sched.gap_first_return)[0] == pytest.approx(target)


class _FakePredictor:
    """Stand-in for KronosPredictor: random-walk paths drawn from torch's RNG."""

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def predict_batch(self, dfs, xts, yts, pred_len, **kw):
        import torch
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt
        out = []
        for x, yt in zip(dfs, yts):
            steps = torch.randn(pred_len).numpy() * 1e-3
            out.append(pd.DataFrame({"close": float(x["close"].iloc[-1]) * np.exp(np.cumsum(steps))}, index=yt))
        return out


def test_resumed_run_matches_uninterrupted(tmp_path):
    from kronos_cmaa.baselines.kronos_zs import forecast_kronos
    t = pd.date_range("2024-01-01", "2024-01-12", freq="5min", tz="UTC")
    bars = pd.DataFrame({"open_time": t, "open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0})
    days = list(pd.date_range("2024-01-03", "2024-01-10", freq="D", tz="UTC"))
    kw = dict(context=50, n_paths=3, days_per_batch=2, T=1.0, top_p=1.0, seed=7, progress=False)
    full = forecast_kronos(bars, days, BTC, _FakePredictor(), **kw)
    ck = tmp_path / "partial.parquet"
    with pytest.raises(KeyboardInterrupt):
        forecast_kronos(bars, days, BTC, _FakePredictor(fail_after=2), checkpoint=ck, **kw)
    assert len(pd.read_parquet(ck)) == 4
    resumed_pred = _FakePredictor()
    resumed = forecast_kronos(bars, days, BTC, resumed_pred, checkpoint=ck, **kw)
    assert resumed_pred.calls == 2
    pd.testing.assert_frame_equal(resumed, full)
