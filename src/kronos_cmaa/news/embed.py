"""FinBERT headline embeddings, assigned to leakage-safe trading-day windows.

Usage:
    python -m kronos_cmaa.news.embed configs/news.yaml BTCUSDT --calendar PATH/btcusdt_daily_rv.parquet

Reads data/processed/news_gdelt_<asset>_clean.parquet and writes, in data/processed/:
  news_finbert_<asset>.parquet       one row per headline: time stamps, trading day, flags,
                                     FinBERT probabilities (row i matches row i of the .npy)
  news_finbert_<asset>_cls.npy       float16 [n, 768], last-layer [CLS] vectors
  news_daily_<asset>.parquet         one row per trading day: headline count, mean
                                     probabilities, net sentiment, news_missing
  news_finbert_<asset>_manifest.json model revision, versions, input and output hashes

The calendar is the price pipeline's daily file; its hash must match the config, so the
windows are exactly those of the forecast days.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED, PROJECT_ROOT
from kronos_cmaa.baselines.kronos_zs import Schedule
from kronos_cmaa.news.align import assign_windows

LABELS = ("positive", "negative", "neutral")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_finbert(model: str, revision: str, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    net = AutoModelForSequenceClassification.from_pretrained(model, revision=revision, use_safetensors=True)
    net.eval().to(device)
    return tok, net


def encode(titles: list[str], tok, net, max_tokens: int, batch_size: int, device: str, log_every: int = 50):
    """[CLS] vectors (float32 [n, 768]), probabilities in LABELS order (float32 [n, 3]) and
    the number of truncated headlines. Batches are sorted by length for speed; output order
    matches the input."""
    import torch

    id2label = {i: l.lower() for i, l in net.config.id2label.items()}
    col = [next(i for i, l in id2label.items() if l == lab) for lab in LABELS]
    lengths = [len(t) for t in titles]
    order = np.argsort(lengths, kind="stable")
    cls = np.empty((len(titles), net.config.hidden_size), dtype=np.float32)
    probs = np.empty((len(titles), 3), dtype=np.float32)
    n_trunc = 0
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(titles), batch_size)):
            idx = order[start:start + batch_size]
            batch = [titles[i] for i in idx]
            full = tok(batch, add_special_tokens=True)["input_ids"]
            n_trunc += sum(len(x) > max_tokens for x in full)
            enc = tok(batch, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt").to(device)
            out = net(**enc, output_hidden_states=True)
            cls[idx] = out.hidden_states[-1][:, 0, :].float().cpu().numpy()
            probs[idx] = torch.softmax(out.logits.float(), dim=-1)[:, col].cpu().numpy()
            if log_every and b % log_every == 0:
                print(f"  {min(start + batch_size, len(titles)):,} / {len(titles):,}", flush=True)
    return cls, probs, n_trunc


def daily_table(df: pd.DataFrame, days: pd.DatetimeIndex, origins: pd.Series, outage: tuple[str, str]) -> pd.DataFrame:
    """Per trading day: headline count, mean probabilities, net sentiment, news_missing."""
    g = df.dropna(subset=["day"]).groupby("day")
    out = pd.DataFrame(index=days)
    out.index.name = "day"
    out["n_headlines"] = g.size().reindex(days).fillna(0).astype(int)
    for lab in LABELS:
        out[f"mean_p_{lab}"] = g[f"p_{lab}"].mean().reindex(days)
    out["net_sentiment"] = out["mean_p_positive"] - out["mean_p_negative"]
    # Window of day d is (origin(d-1), origin(d)]; flag it if it overlaps the outage.
    o = pd.DatetimeIndex(origins.to_numpy())
    prev = o.insert(0, o[0] - pd.Timedelta(hours=24))[:-1]
    o0 = pd.Timestamp(outage[0], tz="UTC")
    o1 = pd.Timestamp(outage[1], tz="UTC") + pd.Timedelta(days=1)
    out["news_missing"] = (prev < o1) & (o > o0)
    return out


def run(cfg: dict, asset: str, calendar: Path, device: str | None = None) -> dict:
    import torch
    import transformers

    e = cfg["embed"]
    cal = e["calendars"][asset]
    if sha256(calendar) != cal["sha256"]:
        raise SystemExit(f"{calendar} does not match the calendar hash in the config")
    dcfg = yaml.safe_load((PROJECT_ROOT / cal["data_cfg"]).read_text())
    sched = Schedule(dcfg["target"].get("session", "utc"), dcfg["target"]["bars_per_day"])
    days = pd.read_parquet(calendar).index
    origins = pd.Series([sched.origin(d) for d in days], index=days)

    src = DATA_PROCESSED / f"news_gdelt_{asset.lower()}_clean.parquet"
    news = pd.read_parquet(src).sort_values(["seen_at", "url"], kind="stable").reset_index(drop=True)
    lag = cfg["align"]["availability_lag_minutes"]
    news["available_at"] = news["seen_at"] + pd.Timedelta(minutes=lag)
    news["day"] = pd.to_datetime(assign_windows(news["seen_at"], origins, lag, cfg["align"]["lookback_hours"]))

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, net = load_finbert(e["model"], e["revision"], device)
    print(f"{asset}: {len(news):,} headlines on {device}", flush=True)
    cls, probs, n_trunc = encode(news["title"].tolist(), tok, net, e["max_tokens"], e["batch_size"], device)
    for i, lab in enumerate(LABELS):
        news[f"p_{lab}"] = probs[:, i]

    keep = ["url_key", "title", "domain", "seen_at", "available_at", "day", "title_match",
            *[c for c in ["local_price_listing"] if c in news], *[f"p_{lab}" for lab in LABELS]]
    a = asset.lower()
    rows_path = DATA_PROCESSED / f"news_finbert_{a}.parquet"
    vec_path = DATA_PROCESSED / f"news_finbert_{a}_cls.npy"
    daily_path = DATA_PROCESSED / f"news_daily_{a}.parquet"
    news[keep].to_parquet(rows_path, index=False)
    np.save(vec_path, cls.astype(np.float16))
    daily = daily_table(news, days, origins, tuple(e["outage"]))
    daily.to_parquet(daily_path)

    manifest = {
        "asset": asset,
        "model": e["model"], "revision": e["revision"], "max_tokens": e["max_tokens"], "vector": e["vector"],
        "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
        "inputs": {"clean_news": {"file": src.name, "sha256": sha256(src)},
                   "calendar": {"file": calendar.name, "sha256": cal["sha256"]}},
        "n_headlines": len(news), "n_truncated": int(n_trunc),
        "n_outside_calendar": int(news["day"].isna().sum()),
        "outputs": {p.name: sha256(p) for p in (rows_path, vec_path, daily_path)},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (DATA_PROCESSED / f"news_finbert_{a}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("asset")
    ap.add_argument("--calendar", type=Path, required=True, help="the price pipeline's <asset>_daily_rv.parquet")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    run(yaml.safe_load(Path(a.cfg).read_text()), a.asset, a.calendar, a.device)


if __name__ == "__main__":
    main()
