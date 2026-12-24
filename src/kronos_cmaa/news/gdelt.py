"""Frozen snapshot of GDELT DOC 2.0 headline lists.

Usage:
    python -m kronos_cmaa.news.gdelt collect configs/news.yaml BTCUSDT [--start 2019-01-01 --end 2019-01-31]
    python -m kronos_cmaa.news.gdelt build   configs/news.yaml BTCUSDT

`collect` walks the period in fixed windows. Each response body is stored unchanged, one
file per window, and logged in MANIFEST.csv with its SHA-256. A window that returns the
250-record cap is split in half and both halves are fetched, down to 15 minutes; a
15-minute window that is still full is marked `capped` (some articles may be missing).
Collection is resumable: windows already in the manifest are skipped.

The DOC API is not fully deterministic (repeat queries can return different sets), so
the stored responses, not the API, are the snapshot. `audit` re-fetches a random sample
of windows and reports how much they overlap with the snapshot.

`build` parses every stored response into one table of articles.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
import yaml

from kronos_cmaa import DATA_PROCESSED, DATA_RAW

API = "https://api.gdeltproject.org/api/v2/doc/doc"
FIELDS = ["window_start", "window_end", "file", "status", "n_articles", "sha256", "bytes", "request_url", "fetched_at_utc"]
RATE_LIMIT_TEXT = "Please limit requests"
FMT = "%Y%m%d%H%M%S"


def raw_dir(asset: str) -> Path:
    return DATA_RAW / "news" / "gdelt" / asset


def request_url(query: str, language: str, start: pd.Timestamp, end: pd.Timestamp, max_records: int) -> str:
    """[start, end) as GDELT's inclusive second-resolution bounds."""
    params = {
        "query": f"{query} sourcelang:{language}",
        "mode": "artlist",
        "format": "json",
        "sort": "dateasc",
        "maxrecords": max_records,
        "startdatetime": start.strftime(FMT),
        "enddatetime": (end - pd.Timedelta(seconds=1)).strftime(FMT),
    }
    return f"{API}?{urlencode(params)}"


class Client:
    """Polite GDELT client: fixed minimum spacing, long backoff after a rate-limit reply."""

    def __init__(self, min_interval: float, backoff: float):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "research-news-snapshot/1.0"
        self.min_interval, self.backoff = min_interval, backoff
        self.last = 0.0

    def get(self, url: str) -> str:
        wait = self.backoff
        for _ in range(12):
            time.sleep(max(0.0, self.last + self.min_interval - time.time()))
            self.last = time.time()
            try:
                r = self.s.get(url, timeout=90)
            except requests.RequestException as e:
                print(f"  network error ({e.__class__.__name__}), retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 1800)
                continue
            if r.status_code == 429 or r.text.startswith(RATE_LIMIT_TEXT):
                print(f"  rate limited, waiting {wait:.0f}s", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 1800)
                continue
            r.raise_for_status()
            return r.text
        raise RuntimeError(f"gave up after repeated failures: {url}")


def parse(body: str) -> list[dict]:
    """Articles in one response. An empty result can come back as '{}' or an empty body."""
    body = body.strip()
    if not body:
        return []
    try:
        return json.loads(body).get("articles", [])
    except json.JSONDecodeError:
        # GDELT occasionally emits invalid escapes in titles; strict=False tolerates control chars.
        return json.loads(body, strict=False).get("articles", [])


def read_manifest(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["window_start"], r["window_end"]): r for r in csv.DictReader(f)}


def append_manifest(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def collect(cfg: dict, asset: str, start: str | None = None, end: str | None = None) -> None:
    out = raw_dir(asset)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "MANIFEST.csv"
    done = read_manifest(manifest_path)
    c = cfg["collect"]
    client = Client(c["min_interval_seconds"], c["backoff_seconds"])
    query, lang = cfg["queries"][asset], cfg["language"]
    t0 = pd.Timestamp(start or cfg["start"], tz="UTC")
    t1 = pd.Timestamp(end or cfg["end"], tz="UTC") + pd.Timedelta(days=1)
    step = pd.Timedelta(hours=c["window_hours"])
    min_step = pd.Timedelta(minutes=c["min_window_minutes"])

    stack = [(t, min(t + step, t1)) for t in pd.date_range(t0, t1, freq=step, inclusive="left")][::-1]
    n_req = 0
    while stack:
        a, b = stack.pop()
        key = (a.strftime(FMT), b.strftime(FMT))
        if key in done and done[key]["status"] in ("ok", "capped", "split"):
            if done[key]["status"] == "split":
                mid = a + (b - a) / 2
                stack += [(mid, b), (a, mid)]
            continue
        url = request_url(query, lang, a, b, c["max_records"])
        body = client.get(url)
        n_req += 1
        arts = parse(body)
        full = len(arts) >= c["max_records"]
        if full and (b - a) > min_step:
            status = "split"
        else:
            status = "capped" if full else "ok"
        fname = f"{a.strftime('%Y')}/{key[0]}_{key[1]}.json"
        row = {"window_start": key[0], "window_end": key[1], "file": "", "status": status, "n_articles": len(arts),
               "sha256": "", "bytes": len(body.encode("utf-8")), "request_url": url,
               "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if status != "split":
            p = out / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
            row["file"], row["sha256"] = fname, hashlib.sha256(body.encode("utf-8")).hexdigest()
        append_manifest(manifest_path, row)
        done[key] = row
        if status == "split":
            mid = a + (b - a) / 2
            stack += [(mid, b), (a, mid)]
        if n_req % 50 == 0:
            print(f"{asset}: {n_req} requests, now at {a}", flush=True)
    print(f"{asset}: done, {n_req} requests this session")


def build(cfg: dict, asset: str) -> Path:
    src = raw_dir(asset)
    rows = []
    for key, m in read_manifest(src / "MANIFEST.csv").items():
        if m["status"] == "split":
            continue
        body = (src / m["file"]).read_text(encoding="utf-8")
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != m["sha256"]:
            raise RuntimeError(f"{m['file']} changed since collection; raw data must stay frozen")
        for art in parse(body):
            rows.append({"url": art.get("url", ""), "title": art.get("title", ""), "seen_at": art.get("seendate", ""),
                         "domain": art.get("domain", ""), "language": art.get("language", ""),
                         "source_country": art.get("sourcecountry", ""), "window_capped": m["status"] == "capped"})
    df = pd.DataFrame(rows)
    df["seen_at"] = pd.to_datetime(df["seen_at"], format="%Y%m%dT%H%M%SZ", utc=True)
    df = df.sort_values(["seen_at", "url"], kind="stable").reset_index(drop=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / f"news_gdelt_{asset.lower()}_raw.parquet"
    df.to_parquet(out, index=False)
    print(f"{asset}: {len(df)} raw articles, {df['seen_at'].min()} to {df['seen_at'].max()}, "
          f"capped windows: {int(df['window_capped'].sum())} articles in them")
    return out


def audit(cfg: dict, asset: str, n: int, seed: int = 0) -> None:
    """Re-fetch n random stored windows and compare URL sets with the snapshot."""
    src = raw_dir(asset)
    man = [m for m in read_manifest(src / "MANIFEST.csv").values() if m["status"] != "split"]
    c = cfg["collect"]
    client = Client(c["min_interval_seconds"], c["backoff_seconds"])
    random.Random(seed).shuffle(man)
    stats = []
    for m in man[:n]:
        old = {a["url"] for a in parse((src / m["file"]).read_text(encoding="utf-8"))}
        new = {a["url"] for a in parse(client.get(m["request_url"]))}
        stats.append((len(old), len(new), len(old & new)))
    s = pd.DataFrame(stats, columns=["snapshot", "refetch", "both"])
    print(s.sum().to_dict(), "| share of re-fetched URLs already in snapshot:",
          round(s["both"].sum() / max(1, s["refetch"].sum()), 3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "build", "audit"])
    ap.add_argument("cfg")
    ap.add_argument("asset")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.cfg).read_text())
    if a.cmd == "collect":
        collect(cfg, a.asset, a.start, a.end)
    elif a.cmd == "build":
        build(cfg, a.asset)
    else:
        audit(cfg, a.asset, a.n)


if __name__ == "__main__":
    main()
