"""Frozen snapshot of Binance spot klines from the public archive.

Usage:
    python -m kronos_cmaa.data.binance download configs/data_btc.yaml
    python -m kronos_cmaa.data.binance build configs/data_btc.yaml

`download` fetches monthly zip archives plus Binance's published SHA-256 checksums,
verifies every file, and writes MANIFEST.csv. Files already present and verified are
never re-downloaded. `build` turns the verified archives into one UTC parquet file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml

from kronos_cmaa import DATA_PROCESSED, DATA_RAW

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "n_trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
MANIFEST_FIELDS = ["file", "sha256", "bytes", "source_url", "verified_against", "downloaded_at_utc"]


def months(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def raw_dir(cfg: dict) -> Path:
    return DATA_RAW / "binance" / cfg["asset"] / cfg["interval"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def write_manifest(path: Path, rows: dict[str, dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for name in sorted(rows):
            w.writerow(rows[name])


def download(cfg: dict) -> None:
    out = raw_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "MANIFEST.csv"
    manifest = read_manifest(manifest_path)
    session = requests.Session()
    sym, iv = cfg["asset"], cfg["interval"]

    for m in months(cfg["start_month"], cfg["end_month"]):
        name = f"{sym}-{iv}-{m}.zip"
        path = out / name
        if name in manifest and path.exists() and sha256_file(path) == manifest[name]["sha256"]:
            continue
        url = f"{BASE_URL}/{sym}/{iv}/{name}"
        r = session.get(url, timeout=60)
        r.raise_for_status()
        c = session.get(url + ".CHECKSUM", timeout=60)
        c.raise_for_status()
        expected = c.text.split()[0].strip().lower()
        actual = sha256_bytes(r.content)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        path.write_bytes(r.content)
        manifest[name] = {
            "file": name,
            "sha256": actual,
            "bytes": len(r.content),
            "source_url": url,
            "verified_against": url + ".CHECKSUM",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        write_manifest(manifest_path, manifest)
        print(f"ok {name} {len(r.content)/1e6:.2f} MB")

    write_manifest(manifest_path, manifest)
    print(f"{len(manifest)} files verified in {out}")


def _to_utc(ts: pd.Series) -> pd.Series:
    # Binance switched spot archives from milliseconds to microseconds on 2025-01-01.
    ts = ts.astype("int64")
    unit_us = ts > 10**14
    ms = ts.where(~unit_us, ts // 1000)
    return pd.to_datetime(ms, unit="ms", utc=True)


def load_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        (inner,) = z.namelist()
        raw = z.read(inner)
    df = pd.read_csv(io.BytesIO(raw), header=None)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():  # some archives ship a header row
        df = df.iloc[1:]
    df = df.iloc[:, :12]
    df.columns = KLINE_COLUMNS
    out = pd.DataFrame({"open_time": _to_utc(df["open_time"])})
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        out[col] = df[col].astype("float64").to_numpy()
    out["n_trades"] = df["n_trades"].astype("int64").to_numpy()
    return out


def build(cfg: dict) -> Path:
    src = raw_dir(cfg)
    manifest = read_manifest(src / "MANIFEST.csv")
    expected = [f"{cfg['asset']}-{cfg['interval']}-{m}.zip" for m in months(cfg["start_month"], cfg["end_month"])]
    missing = [n for n in expected if n not in manifest]
    if missing:
        raise RuntimeError(f"Run download first; missing {len(missing)} files, e.g. {missing[:3]}")
    for n in expected:
        if sha256_file(src / n) != manifest[n]["sha256"]:
            raise RuntimeError(f"{n} changed on disk since download; raw data must stay frozen")

    df = pd.concat([load_month(src / n) for n in expected], ignore_index=True)
    df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)

    step = pd.Timedelta(cfg["interval"].replace("m", "min"))
    gaps = df["open_time"].diff().dropna()
    n_gaps = int((gaps > step).sum())
    full = pd.date_range(df["open_time"].iloc[0], df["open_time"].iloc[-1], freq=step)
    print(f"{len(df)} bars, {df['open_time'].iloc[0]} to {df['open_time'].iloc[-1]}")
    print(f"missing bars: {len(full) - len(df)} ({(len(full) - len(df)) / len(full):.4%}), gap events: {n_gaps}")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / f"{cfg['asset'].lower()}_{cfg['interval']}.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {out} sha256={sha256_file(out)}")
    return out


def main(argv: list[str]) -> None:
    cmd, cfg_path = argv[1], argv[2]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    {"download": download, "build": build}[cmd](cfg)


if __name__ == "__main__":
    main(sys.argv)
