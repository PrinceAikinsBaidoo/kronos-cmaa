"""Coverage probe for the Alpaca (Benzinga) news API. Read-only, about 20 requests in total.

Usage:
    python -m kronos_cmaa.news.alpaca_probe

Keys are read from the environment or from a .env file in the repository root (gitignored):
    APCA_API_KEY_ID=...
    APCA_API_SECRET_KEY=...
They are never printed or written anywhere.

For each candidate symbol it reports the earliest article the API returns, and the number
of articles in one sample week per year, so we can see whether the free plan has history
back to 2019 and whether gold is covered at all.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import requests

from kronos_cmaa import PROJECT_ROOT

API = "https://data.alpaca.markets/v1beta1/news"
SYMBOLS = ["BTCUSD", "GLD", "IAU", "GOLD"]   # GOLD is Barrick Gold (a miner): a contrast, not a gold-price proxy
YEARS = range(2019, 2027)
SAMPLE_WEEK = ("03-04", "03-11")              # first full week of March in each year


def load_keys(env: Path | None = None) -> dict:
    env = env or PROJECT_ROOT / ".env"
    vals = dict(os.environ)
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                vals.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    try:
        return {"APCA-API-KEY-ID": vals["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": vals["APCA_API_SECRET_KEY"]}
    except KeyError:
        raise SystemExit(f"Put APCA_API_KEY_ID and APCA_API_SECRET_KEY in {env}") from None


def get(headers: dict, **params) -> dict:
    r = requests.get(API, headers=headers, params=params, timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
    time.sleep(0.5)  # far below the documented 200 requests a minute
    return r.json()


def count(headers: dict, symbol: str, start: str, end: str, max_pages: int = 10) -> tuple[int, bool]:
    n, token = 0, None
    for _ in range(max_pages):
        p = {"symbols": symbol, "start": start, "end": end, "limit": 50, "sort": "asc"}
        if token:
            p["page_token"] = token
        js = get(headers, **p)
        n += len(js.get("news", []))
        token = js.get("next_page_token")
        if not token:
            return n, False
    return n, True  # more pages left


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", type=Path, default=None, help="keys file, default .env in the repo root")
    h = load_keys(ap.parse_args().env_file)
    for sym in SYMBOLS:
        first = get(h, symbols=sym, start="2010-01-01T00:00:00Z", limit=1, sort="asc").get("news", [])
        if not first:
            print(f"{sym}: no articles at all")
            continue
        a = first[0]
        print(f"{sym}: earliest article {a['created_at']}  ({a['source']}) {a['headline'][:90]!r}")
        for y in YEARS:
            n, more = count(h, sym, f"{y}-{SAMPLE_WEEK[0]}T00:00:00Z", f"{y}-{SAMPLE_WEEK[1]}T00:00:00Z")
            print(f"    week of {y}-{SAMPLE_WEEK[0]}: {n}{'+' if more else ''} articles")
    print("\nNo keys were printed. Delete or rotate them any time in the Alpaca dashboard.")


if __name__ == "__main__":
    main()
