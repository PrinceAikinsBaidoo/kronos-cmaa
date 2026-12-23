"""Kronos zero-shot realized-variance forecasts.

For each trading day d, Kronos sees the last `context` 5-minute bars that close at or
before the start of day d, and samples `n_paths` independent 5-minute price paths for day
d on the fixed bar schedule. Each path's realized variance is computed exactly like the
target (same returns, same gap rule), and the forecast is the mean over paths.

Two details matter:
  * Kronos's own `sample_count` option averages the sampled price paths before returning
    them. An averaged path is much smoother than any real path, so its RV is far too low.
    We therefore put the same input in the batch `n_paths` times with sample_count=1, so
    each batch entry is one independent path.
  * Only OHLC is given (volume and amount are zero), as in the Kronos paper's crypto and
    forex evaluations, and timestamps are UTC.

Kronos code: https://github.com/shiyu-coder/Kronos at the commit pinned in README.md,
cloned into third_party/kronos. Weights: Hugging Face NeoQuasar/Kronos-*.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kronos_cmaa import PROJECT_ROOT

KRONOS_DIR = PROJECT_ROOT / "third_party" / "kronos"


@dataclass(frozen=True)
class Schedule:
    """Where a trading day starts and which 5-minute bars it has."""
    session: str          # "utc" or "ny1700"
    bars_per_day: int     # 288 (BTC) or 276 (gold)

    def origin(self, day: pd.Timestamp) -> pd.Timestamp:
        """Forecast time for trading day `day`: the start of that trading day, in UTC."""
        day = pd.Timestamp(day)
        if self.session == "utc":
            return (day.tz_convert("UTC") if day.tz else day.tz_localize("UTC")).floor("D")
        if self.session == "ny1700":
            start = day.tz_localize(None).normalize() - pd.Timedelta(hours=7)  # 17:00 NY the day before
            return start.tz_localize("America/New_York").tz_convert("UTC")
        raise ValueError(self.session)

    def future_times(self, day: pd.Timestamp) -> pd.DatetimeIndex:
        """Open times of the day's bars on the regular schedule (known in advance)."""
        o = self.origin(day)
        first = o if self.session == "utc" else o + pd.Timedelta(hours=1)  # gold reopens at 18:00 NY
        return pd.date_range(first, periods=self.bars_per_day, freq="5min")

    @property
    def gap_first_return(self) -> bool:
        # Gold's first return spans the daily break and is not part of the RV target.
        return self.session != "utc"


def context_window(bars: pd.DataFrame, origin: pd.Timestamp, n: int) -> pd.DataFrame:
    """Last n bars that close at or before `origin` (bar open_time + 5 min <= origin)."""
    end = int(bars["open_time"].searchsorted(origin - pd.Timedelta("5min"), side="right"))
    if end < n:
        raise ValueError(f"only {end} bars before {origin}, need {n}")
    return bars.iloc[end - n:end]


def path_rv(last_close: float, closes: np.ndarray, gap_first_return: bool) -> np.ndarray:
    """RV of each sampled path. closes: (n_paths, n_bars)."""
    full = np.concatenate([np.full((closes.shape[0], 1), last_close), closes], axis=1)
    r = np.diff(np.log(full), axis=1)
    if gap_first_return:
        r = r[:, 1:]
    return np.sum(r ** 2, axis=1)


def load_predictor(model_name: str, max_context: int, device: str | None = None):
    sys.path.insert(0, str(KRONOS_DIR))
    from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

    tok_name = "NeoQuasar/Kronos-Tokenizer-2k" if model_name.endswith("mini") else "NeoQuasar/Kronos-Tokenizer-base"
    tokenizer = KronosTokenizer.from_pretrained(tok_name)
    model = Kronos.from_pretrained(model_name)
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device=device, max_context=max_context)


def forecast_kronos(bars: pd.DataFrame, days, schedule: Schedule, predictor, *, context: int,
                    n_paths: int, days_per_batch: int, T: float, top_p: float, seed: int,
                    progress: bool = True, checkpoint: Path | None = None) -> pd.DataFrame:
    """One row per forecast day: rv_mean, rv_median, rv_sd over the sampled paths.

    With `checkpoint`, finished batches are saved after each batch, and batches already in
    the file are skipped. Batches and their seeds are fixed by position in `days`, so a
    resumed run gives the same forecasts as an uninterrupted one.
    """
    import time

    import torch

    days = list(days)
    rows = []
    done: set = set()
    if checkpoint is not None and checkpoint.exists():
        prev = pd.read_parquet(checkpoint)
        rows = prev.reset_index().to_dict("records")
        done = set(prev.index)
        print(f"  resuming: {len(done)} days already in {checkpoint.name}", flush=True)
    t_start = time.time()
    for b0 in range(0, len(days), days_per_batch):
        chunk = days[b0:b0 + days_per_batch]
        if all(d in done for d in chunk):
            continue
        t_batch = time.time()
        dfs, xts, yts, last = [], [], [], []
        for d in chunk:
            ctx = context_window(bars, schedule.origin(d), context)
            x = ctx[["open", "high", "low", "close"]].reset_index(drop=True)
            xt = ctx["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).reset_index(drop=True)
            yt = pd.Series(schedule.future_times(d).tz_convert("UTC").tz_localize(None))
            for _ in range(n_paths):
                dfs.append(x)
                xts.append(xt)
                yts.append(yt)
            last.append(float(ctx["close"].iloc[-1]))
        # Seed per batch, so a day's forecast does not depend on what ran before it.
        torch.manual_seed(seed + b0)
        np.random.seed(seed + b0)
        preds = predictor.predict_batch(dfs, xts, yts, pred_len=schedule.bars_per_day,
                                        T=T, top_k=0, top_p=top_p, sample_count=1, verbose=False)
        for i, d in enumerate(chunk):
            closes = np.stack([p["close"].to_numpy() for p in preds[i * n_paths:(i + 1) * n_paths]])
            closes = np.maximum(closes, 1e-12)
            rv = path_rv(last[i], closes, schedule.gap_first_return)
            rows.append({"date": d, "rv_mean": rv.mean(), "rv_median": float(np.median(rv)),
                         "rv_sd": rv.std(ddof=1) if n_paths > 1 else np.nan})
        if checkpoint is not None:
            pd.DataFrame(rows).set_index("date").to_parquet(checkpoint)
        if progress:
            print(f"  {min(b0 + days_per_batch, len(days))}/{len(days)} days, batch {time.time() - t_batch:.0f}s, "
                  f"session {(time.time() - t_start) / 60:.1f} min", flush=True)
    out = pd.DataFrame(rows).set_index("date")
    return out.loc[days]
