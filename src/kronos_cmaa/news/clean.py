"""Cleaning and deduplication of collected headlines.

Usage:
    python -m kronos_cmaa.news.clean configs/news.yaml BTCUSDT

Steps, in order, each counted in the printed report:
  1. Normalise the headline text. GDELT splits punctuation into separate tokens
     ("All - Time High .") and drops apostrophes; spacing is repaired, words are not
     changed. The raw title is kept in `title_raw`.
  2. Drop headlines that are too short, or mostly non-Latin characters (non-English that
     slipped past the language filter).
  3. Exact duplicates: the same canonical URL (lower-case host without www., no query
     string or fragment, no trailing slash, no AMP suffix). The first sighting is kept.
  4. Syndicated duplicates: the same normalised headline (letters and digits only, lower
     case) within `dedup_hours` of the first sighting. The first sighting is kept.
  5. Flag whether the headline itself mentions the asset (`title_match`), after removing
     the asset's `exclude_phrases` (other coins with "bitcoin" in their name).

Optional `rules` (configs/news.yaml, clean section) add, before deduplication:
  - strip a trailing " | Site Name" (strip_site_suffix);
  - drop headlines that do not mention the asset (require_title_match);
  - drop headlines matching the asset's `drop` pattern;
  - add a boolean column per `flag` pattern (kept, for ablations).
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED

_SPACE_BEFORE = re.compile(r"\s+([.,!?:;%)\]])")
_SPACE_AFTER = re.compile(r"([(\[$])\s+")
_HYPHEN = re.compile(r"(\w)\s+-\s+(\w)")
_MULTI = re.compile(r"\s+")
_KEY = re.compile(r"[^a-z0-9]+")


def normalise_title(t: str) -> str:
    t = html.unescape(str(t or ""))
    t = _MULTI.sub(" ", t).strip()
    t = _HYPHEN.sub(r"\1-\2", t)
    t = _SPACE_BEFORE.sub(r"\1", t)
    t = _SPACE_AFTER.sub(r"\1", t)
    return t.rstrip(" .").strip()


def title_key(t: str) -> str:
    return _KEY.sub(" ", t.lower()).strip()


def canonical_url(u: str) -> str:
    p = urlsplit(str(u).strip())
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    path = re.sub(r"/(amp|amp\.html)$", "", p.path.rstrip("/"))
    return f"{host}{path}".lower()


_SITE_SUFFIX = re.compile(r"\s+\|\s+[^|]{2,60}$")


def strip_site_suffix(t: str) -> str:
    out = _SITE_SUFFIX.sub("", t)
    return out if len(out.split()) >= 4 else t


def latin_share(t: str) -> float:
    letters = [ch for ch in t if ch.isalpha()]
    return sum(ch.isascii() for ch in letters) / len(letters) if letters else 0.0


def clean(df: pd.DataFrame, title_keywords: list[str], min_words: int, dedup_hours: float,
          rules: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """df: url, title, seen_at (UTC), domain, ... sorted or not. Returns kept rows and counts.

    rules: {strip_site_suffix, require_title_match, exclude_phrases, drop, flag}, all optional.
    """
    rules = rules or {}
    report = {"raw": len(df)}
    df = df.sort_values(["seen_at", "url"], kind="stable").copy()
    df["title_raw"] = df["title"]
    df["title"] = df["title"].map(normalise_title)
    if rules.get("strip_site_suffix"):
        stripped = df["title"].map(strip_site_suffix)
        report["site_suffix_stripped"] = int((stripped != df["title"]).sum())
        df["title"] = stripped

    ok = (df["title"].str.split().str.len() >= min_words) & (df["title"].map(latin_share) >= 0.9)
    report["dropped_short_or_non_latin"] = int((~ok).sum())
    df = df[ok]

    pat = re.compile(r"\b(?:" + "|".join(map(re.escape, title_keywords)) + r")\b", re.IGNORECASE)
    tested = df["title"]
    if rules.get("exclude_phrases"):
        tested = tested.str.replace(rules["exclude_phrases"], " ", regex=True)
    df["title_match"] = tested.str.contains(pat)
    if rules.get("require_title_match"):
        report["dropped_no_title_match"] = int((~df["title_match"]).sum())
        df = df[df["title_match"]]
    if rules.get("drop"):
        bad = df["title"].str.contains(rules["drop"], regex=True)
        report["dropped_by_pattern"] = int(bad.sum())
        df = df[~bad]
    for name, fpat in (rules.get("flag") or {}).items():
        df[name] = df["title"].str.contains(fpat, regex=True)

    df["url_key"] = df["url"].map(canonical_url)
    dup = df["url_key"].duplicated(keep="first")
    report["dropped_same_url"] = int(dup.sum())
    df = df[~dup]

    df["title_key"] = df["title"].map(title_key)
    keep = []
    last_kept: dict[str, pd.Timestamp] = {}
    span = pd.Timedelta(hours=dedup_hours)
    for k, t in zip(df["title_key"], df["seen_at"]):
        first = last_kept.get(k)
        if first is not None and t - first <= span:
            keep.append(False)
        else:
            keep.append(True)
            last_kept[k] = t
    keep = pd.Series(keep, index=df.index, dtype=bool)
    report["dropped_syndicated"] = int((~keep).sum())
    df = df[keep]

    report["kept"] = len(df)
    report["kept_title_match"] = int(df["title_match"].sum())
    for name in (rules.get("flag") or {}):
        report[f"flagged_{name}"] = int(df[name].sum())
    return df.reset_index(drop=True), report


def main(argv: list[str]) -> None:
    cfg = yaml.safe_load(Path(argv[1]).read_text())
    asset = argv[2]
    raw = pd.read_parquet(DATA_PROCESSED / f"news_gdelt_{asset.lower()}_raw.parquet")
    c = cfg["clean"]
    rules = {"strip_site_suffix": c.get("strip_site_suffix", False),
             "require_title_match": c.get("require_title_match", False),
             **(c.get("rules") or {}).get(asset, {})}
    out, rep = clean(raw, cfg["title_keywords"][asset], c["min_title_words"], c["dedup_hours"], rules)
    path = DATA_PROCESSED / f"news_gdelt_{asset.lower()}_clean.parquet"
    out.to_parquet(path, index=False)
    print(asset, rep)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv)
