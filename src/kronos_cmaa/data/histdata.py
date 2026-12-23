"""Frozen snapshot of HistData.com 1-minute FX/metal bars (Generic ASCII format).

Usage:
    python -m kronos_cmaa.data.histdata download configs/data_xau.yaml
    python -m kronos_cmaa.data.histdata build configs/data_xau.yaml

HistData serves each file through a small form (a page with a token, then a POST to
/get.php). `download` repeats that form request, stores each zip unchanged and records
its SHA-256 in MANIFEST.csv. HistData publishes no checksums, so the hash we record at
download time is the reference from then on. Files already present and matching the
manifest are never fetched again.

Time zone. HistData documents its ASCII timestamps as EST without daylight saving
(fixed UTC-5). The data says otherwise. US CPI and payroll releases (08:30 New York time)
appear at 08:30 on the file clock in both summer and winter, so the clock does shift for
daylight saving. In the two or three weeks a year when Europe and the US change clocks on
different dates, the same releases appear at 07:30, so the shift follows the European
dates, not the US ones. The file clock is therefore London time minus 5 hours, and `build`
converts it that way. The evidence is in data/DATA_CARD.md and tests/test_histdata.py.

Duplicate minutes. Each year's file repeats one hour of identical bars at the Sunday open
after the European clock change. The 2026 monthly files also contain minutes that appear
twice with different prices and rows out of time order. `build` sorts stably, keeps the
first row for each minute in file order, and reports how many it dropped.

Patch. If the config has a `patch` section, minutes that HistData lacks inside the patch
window are taken from a second 1-minute file (UTC timestamps), after checking its hash.
Minutes HistData has are never replaced. Each 5-minute bar records how many of its
1-minute bars came from the patch (`n_1m_patch`).
"""

from __future__ import annotations

import io
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml

from kronos_cmaa import DATA_PROCESSED, DATA_RAW
from kronos_cmaa.data.binance import read_manifest, sha256_bytes, sha256_file, write_manifest

PAGE_URL = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{period}"
GET_URL = "https://www.histdata.com/get.php"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data snapshot)"}
FILE_TZ = "Europe/London"   # file clock + 5h is London local time, see module docstring
FILE_SHIFT = pd.Timedelta(hours=5)


def periods(cfg: dict) -> list[str]:
    """Download units: whole years as 'YYYY', then single months as 'YYYYMM'."""
    out = [str(y) for y in cfg["years"]]
    out += [p.strftime("%Y%m") for p in pd.period_range(cfg["months_start"], cfg["months_end"], freq="M")]
    return out


def file_name(pair: str, period: str) -> str:
    return f"HISTDATA_COM_ASCII_{pair}_M1{period}.zip"


def raw_dir(cfg: dict) -> Path:
    return DATA_RAW / "histdata" / cfg["asset"] / "M1"


def _hidden(page: str, name: str) -> str:
    m = re.search(rf'name="{name}" id="{name}" value="([^"]*)"', page)
    if not m:
        raise RuntimeError(f"form field {name} not found; the HistData page layout may have changed")
    return m.group(1)


def _fetch(session: requests.Session, pair: str, period: str) -> tuple[bytes, str]:
    url_period = period if len(period) == 4 else f"{period[:4]}/{int(period[4:])}"
    page_url = PAGE_URL.format(pair=pair.lower(), period=url_period)
    page = session.get(page_url, timeout=60)
    page.raise_for_status()
    form = {k: _hidden(page.text, k) for k in ["tk", "date", "datemonth", "platform", "timeframe", "fxpair"]}
    if form["datemonth"] != period or form["fxpair"] != pair:
        raise RuntimeError(f"page offers {form['fxpair']} {form['datemonth']}, wanted {pair} {period}")
    r = session.post(GET_URL, data=form, headers={"Referer": page_url}, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"PK"):
        raise RuntimeError(f"{pair} {period}: response is not a zip ({r.content[:80]!r})")
    return r.content, page_url


def download(cfg: dict) -> None:
    out = raw_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "MANIFEST.csv"
    manifest = read_manifest(manifest_path)
    session = requests.Session()
    session.headers.update(HEADERS)
    pair = cfg["asset"]

    for period in periods(cfg):
        name = file_name(pair, period)
        path = out / name
        if name in manifest and path.exists() and sha256_file(path) == manifest[name]["sha256"]:
            continue
        for attempt in range(3):
            try:
                content, page_url = _fetch(session, pair, period)
                break
            except requests.ConnectionError:
                if attempt == 2:
                    raise
                time.sleep(15)
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(f"{name}: corrupt member {bad}")
        path.write_bytes(content)
        manifest[name] = {
            "file": name,
            "sha256": sha256_bytes(content),
            "bytes": len(content),
            "source_url": page_url,
            "verified_against": "none published; zip CRC checked, hash recorded at download",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        write_manifest(manifest_path, manifest)
        print(f"ok {name} {len(content)/1e6:.2f} MB")
        time.sleep(2)  # be polite to a free service

    write_manifest(manifest_path, manifest)
    print(f"{len(manifest)} files recorded in {out}")


def load_file(path: Path) -> pd.DataFrame:
    """One HistData zip to a frame of 1-minute bars with UTC open_time."""
    with zipfile.ZipFile(path) as z:
        (inner,) = [n for n in z.namelist() if n.endswith(".csv")]
        raw = z.read(inner)
    df = pd.read_csv(io.BytesIO(raw), sep=";", header=None,
                     names=["ts", "open", "high", "low", "close", "volume"])
    london = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S") + FILE_SHIFT
    # London changes clocks at 01:00 UTC on a Sunday, while the market is closed, so an
    # ambiguous or nonexistent local time would mean something is wrong: raise, don't guess.
    utc = london.dt.tz_localize(FILE_TZ, ambiguous="raise", nonexistent="raise").dt.tz_convert("UTC")
    out = pd.DataFrame({"open_time": utc})
    for col in ["open", "high", "low", "close"]:
        out[col] = df[col].astype("float64").to_numpy()
    return out


def apply_patch(m1: pd.DataFrame, patch: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Add patch minutes that m1 lacks, for UTC times in [start, end + 1 day)."""
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    cols = ["open_time", "open", "high", "low", "close"]
    p = patch.loc[(patch["open_time"] >= lo) & (patch["open_time"] < hi), cols].copy()
    p["open_time"] = p["open_time"].astype(m1["open_time"].dtype)  # same time resolution
    p = p[~p["open_time"].isin(m1["open_time"])].assign(patched=True)
    out = pd.concat([m1.assign(patched=False), p], ignore_index=True)
    out = out.sort_values("open_time", kind="stable").reset_index(drop=True)
    assert isinstance(out["open_time"].dtype, pd.DatetimeTZDtype) and not out["open_time"].duplicated().any()
    return out


def to_5min(m1: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-minute bars into 5-minute bars aligned to :00, :05, ... UTC.

    Only 5-minute windows that contain at least one 1-minute bar are kept, so market
    closures stay as gaps rather than being filled.
    """
    s = m1.set_index("open_time")
    g = s.resample("5min", label="left", closed="left")
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "n_1m": g["close"].count(),
    })
    if "patched" in s.columns:
        out["n_1m_patch"] = g["patched"].sum()
    out = out[out["n_1m"] > 0].reset_index()
    for col in ["n_1m", "n_1m_patch"]:
        if col in out:
            out[col] = out[col].astype("int64")
    return out


def build(cfg: dict) -> Path:
    src = raw_dir(cfg)
    manifest = read_manifest(src / "MANIFEST.csv")
    expected = [file_name(cfg["asset"], p) for p in periods(cfg)]
    missing = [n for n in expected if n not in manifest]
    if missing:
        raise RuntimeError(f"Run download first; missing {len(missing)} files, e.g. {missing[:3]}")
    for n in expected:
        if sha256_file(src / n) != manifest[n]["sha256"]:
            raise RuntimeError(f"{n} changed on disk since download; raw data must stay frozen")

    m1 = pd.concat([load_file(src / n) for n in expected], ignore_index=True)
    n_back = int((m1["open_time"].diff() < pd.Timedelta(0)).sum())
    n_dup = int(m1["open_time"].duplicated().sum())
    # Stable sort, so "first" below means first in file order.
    m1 = m1.sort_values("open_time", kind="stable").drop_duplicates("open_time", keep="first")
    m1 = m1.reset_index(drop=True)
    bad = (m1["high"] < m1[["open", "close"]].max(axis=1)) | (m1["low"] > m1[["open", "close"]].min(axis=1))
    print(f"{len(m1)} 1-min bars, {m1['open_time'].iloc[0]} to {m1['open_time'].iloc[-1]}")
    print(f"rows out of time order: {n_back}, duplicate timestamps dropped: {n_dup}, OHLC-inconsistent bars: {int(bad.sum())}, "
          f"non-positive prices: {int((m1[['open', 'high', 'low', 'close']] <= 0).any(axis=1).sum())}")

    if "patch" in cfg:
        pc = cfg["patch"]
        ppath = DATA_RAW / pc["file"]
        if sha256_file(ppath) != pc["sha256"]:
            raise RuntimeError(f"{ppath.name} does not match the hash in the config")
        patch = pd.read_parquet(ppath).rename(columns={"timestamp": "open_time"})
        m1 = apply_patch(m1, patch, pc["start"], pc["end"])
        print(f"patch: {int(m1['patched'].sum())} 1-min bars added from {ppath.name} "
              f"({pc['start']} to {pc['end']})")

    bars = to_5min(m1)
    print(f"{len(bars)} 5-min bars")
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / f"{cfg['asset'].lower()}_{cfg['interval']}.parquet"
    bars.to_parquet(out, index=False)
    print(f"wrote {out} sha256={sha256_file(out)}")
    return out


def main(argv: list[str]) -> None:
    cmd, cfg_path = argv[1], argv[2]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    {"download": download, "build": build}[cmd](cfg)


if __name__ == "__main__":
    main(sys.argv)
