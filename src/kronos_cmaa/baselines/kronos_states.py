"""Kronos hidden states at each day's forecast origin, for the linear probe and for CMAA.

For trading day d, Kronos reads the same context as the zero-shot forecast (the last
`context` 5-minute bars closing at or before the origin of d), prepared exactly as
KronosPredictor.predict_batch prepares it: OHLC with zero volume and amount, z-scored per
window, clipped, tokenized, and passed once through the transformer (no sampling, eval mode,
so the result is deterministic). The output is the final-layer, normalized hidden state.

Two pooled vectors are kept per day, each of size d_model:
    last  the state at the last context bar (what Kronos uses to predict the next bar)
    mean  the mean state over all context bars

Per-window z-scoring removes the price level and scale, so these states describe the shape
of recent prices, not the absolute size of moves. Absolute scale is carried by HAR in the
probe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_cmaa.baselines.kronos_zs import Schedule, context_window

PRICE_COLS = ["open", "high", "low", "close"]


def _prepare(ctx: pd.DataFrame, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """Same steps as KronosPredictor.predict_batch for one context window."""
    # Built through pandas like the predictor: float32 rounding in the mean depends on memory order.
    df = ctx[PRICE_COLS].reset_index(drop=True).copy()
    df["volume"], df["amount"] = 0.0, 0.0
    x = df[PRICE_COLS + ["volume", "amount"]].values.astype(np.float32)
    mean, std = x.mean(axis=0), x.std(axis=0)
    x = np.clip((x - mean) / (std + 1e-5), -clip, clip)
    t = ctx["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    stamp = np.stack([t.dt.minute, t.dt.hour, t.dt.day_of_week, t.dt.day, t.dt.month], axis=1).astype(np.float32)
    return x.astype(np.float32), stamp


def encode_windows(model, tokenizer, windows: list[pd.DataFrame], device: str, clip: float = 5.0) -> np.ndarray:
    """(n_windows, 2 * d_model): [last | mean] final-layer states. All windows must have equal length."""
    import torch

    xs, stamps = zip(*(_prepare(w, clip) for w in windows))
    x = torch.from_numpy(np.stack(xs)).to(device)
    stamp = torch.from_numpy(np.stack(stamps)).to(device)
    with torch.no_grad():
        x = torch.clip(x, -clip, clip)
        s1, s2 = tokenizer.encode(x, half=True)
        _, h = model.decode_s1(s1, s2, stamp)
    h = h.float().cpu().numpy()
    return np.concatenate([h[:, -1, :], h.mean(axis=1)], axis=1)


def extract_states(bars: pd.DataFrame, days, schedule: Schedule, model, tokenizer, *, context: int,
                   batch: int, device: str, progress: bool = True) -> pd.DataFrame:
    """One row per day, columns last_0..last_{d-1}, mean_0..mean_{d-1} (float32)."""
    days = list(days)
    out = []
    for b0 in range(0, len(days), batch):
        chunk = days[b0:b0 + batch]
        out.append(encode_windows(model, tokenizer, [context_window(bars, schedule.origin(d), context) for d in chunk],
                                  device))
        if progress and (b0 // batch) % 10 == 0:
            print(f"  {min(b0 + batch, len(days))}/{len(days)} days", flush=True)
    h = np.concatenate(out).astype(np.float32)
    d = h.shape[1] // 2
    cols = [f"last_{i}" for i in range(d)] + [f"mean_{i}" for i in range(d)]
    return pd.DataFrame(h, index=pd.Index(days, name="date"), columns=cols)
