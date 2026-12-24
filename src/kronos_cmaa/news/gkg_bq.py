"""Frozen snapshot of GDELT GKG 2.0 headlines from Google BigQuery.

Usage (after `gcloud auth application-default login`):
    python -m kronos_cmaa.news.gkg_bq collect configs/news.yaml --project YOUR_PROJECT_ID
    python -m kronos_cmaa.news.gkg_bq build   configs/news.yaml BTCUSDT

`collect` runs ONE query for both assets. It first dry-runs it (free) and refuses to run
if the estimate is above bigquery.max_bytes_billed; the same cap is passed to BigQuery,
which then rejects the job itself rather than bill more. The result is stored unchanged as
one parquet file, with the SQL, the job record and SHA-256 hashes in MANIFEST.json.

`build` checks the hash and writes the per-asset table that news/clean.py reads, with the
same columns as the DOC API collector produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import DATA_PROCESSED, DATA_RAW

RAW = DATA_RAW / "news" / "gdelt_gkg"
TITLE_SQL = r"REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>')"


def _pattern(keywords: list[str], sep: str) -> str:
    alts = [sep.join(re.escape(w) for w in k.lower().split()) for k in keywords]
    return r"\b(?:" + "|".join(alts) + r")\b"


def title_pattern(keywords: list[str]) -> str:
    """Whole-word match of any keyword (input is lower-cased in SQL)."""
    return _pattern(keywords, " ")


def url_pattern(keywords: list[str]) -> str:
    """Same keywords in a URL, where spaces appear as - or _."""
    return _pattern(keywords, "[-_]")


def partition_filter(start: str, end: str) -> str:
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return f"_PARTITIONTIME >= TIMESTAMP('{start}') AND _PARTITIONTIME < TIMESTAMP('{end_excl}')"


def query(cfg: dict) -> str:
    table = cfg["bigquery"]["table"]
    cols = []
    for asset, kws in cfg["title_keywords"].items():
        a = asset.lower()
        cols.append(f"REGEXP_CONTAINS(LOWER(title), r'{title_pattern(kws)}') AS title_{a}")
        cols.append(f"REGEXP_CONTAINS(LOWER(url), r'{url_pattern(kws)}') AS url_{a}")
    any_match = " OR ".join(f"title_{a.lower()} OR url_{a.lower()}" for a in cfg["title_keywords"])
    return f"""-- kronos-cmaa news snapshot: English GKG headlines for BTC and gold, {cfg['start']} to {cfg['end']}
WITH base AS (
  SELECT DATE, DocumentIdentifier AS url, SourceCommonName AS domain, {TITLE_SQL} AS title
  FROM `{table}`
  WHERE {partition_filter(cfg['start'], cfg['end'])}
    AND (TranslationInfo IS NULL OR TranslationInfo = '')
),
tagged AS (
  SELECT *,
    {(','+chr(10)+'    ').join(cols)}
  FROM base
  WHERE title IS NOT NULL AND TRIM(title) != ''
)
SELECT * FROM tagged
WHERE {any_match}
ORDER BY DATE, url
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(cfg: dict, project: str) -> Path:
    from google.cloud import bigquery

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"gkg_headlines_{cfg['start']}_{cfg['end']}.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; the snapshot is frozen. Delete it deliberately to re-collect.")
    sql = query(cfg)
    cap = int(cfg["bigquery"]["max_bytes_billed"])
    client = bigquery.Client(project=project)
    est = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)).total_bytes_processed
    print(f"dry run: {est / 2**40:.3f} TiB (cap {cap / 2**40:.3f} TiB)", flush=True)
    if est > cap:
        raise SystemExit("estimate above the cap; not running")
    job = client.query(sql, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=cap))
    job.result()
    return save_job(cfg, client, job, sql, out)


def download(client, job, chunk: int = 25_000, tries: int = 6) -> pd.DataFrame:
    """The job's result table in chunks, each retried, so a dropped connection loses one chunk."""
    import time

    table = client.get_table(job.destination)
    parts = []
    for start in range(0, table.num_rows, chunk):
        for attempt in range(tries):
            try:
                parts.append(client.list_rows(table, start_index=start, max_results=chunk)
                             .to_dataframe(create_bqstorage_client=False, progress_bar_type=None))
                break
            except Exception as e:  # network errors surface as several exception types
                if attempt == tries - 1:
                    raise
                print(f"  rows {start}: {type(e).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(10 * (attempt + 1))
        print(f"  {min(start + chunk, table.num_rows):,} / {table.num_rows:,} rows", flush=True)
    df = pd.concat(parts, ignore_index=True)
    if len(df) != table.num_rows:
        raise RuntimeError(f"downloaded {len(df)} rows, table has {table.num_rows}")
    return df


def resume(cfg: dict, project: str, job_id: str) -> Path:
    """Download a finished job's result without running (or billing) the query again."""
    from google.cloud import bigquery

    out = RAW / f"gkg_headlines_{cfg['start']}_{cfg['end']}.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; the snapshot is frozen.")
    client = bigquery.Client(project=project)
    job = client.get_job(job_id)
    sql = query(cfg)
    if job.query.strip() != sql.strip():
        raise SystemExit("job SQL differs from the configured query")
    if job.state != "DONE" or job.error_result:
        raise SystemExit(f"job not usable: {job.state} {job.error_result}")
    RAW.mkdir(parents=True, exist_ok=True)
    return save_job(cfg, client, job, sql, out)


def save_job(cfg: dict, client, job, sql: str, out: Path) -> Path:
    print(f"job {job.job_id}: {job.total_bytes_billed / 2**40:.3f} TiB billed; downloading", flush=True)
    df = download(client, job)
    df.to_parquet(out, index=False)
    (RAW / "query.sql").write_text(sql, encoding="utf-8")
    table = client.get_table(cfg["bigquery"]["table"])
    manifest = {
        "file": out.name,
        "sha256": sha256(out),
        "rows": len(df),
        "query_file": "query.sql",
        "query_sha256": hashlib.sha256(sql.encode("utf-8")).hexdigest(),
        "job_id": job.job_id,
        "job_location": job.location,
        "bytes_processed": job.total_bytes_processed,
        "bytes_billed": job.total_bytes_billed,
        "cache_hit": job.cache_hit,
        "job_started_utc": job.started.isoformat() if job.started else None,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "table": cfg["bigquery"]["table"],
        "table_last_modified_utc": table.modified.isoformat() if table.modified else None,
    }
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return out


def to_asset_table(raw: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Rows of one asset, in the column layout news/clean.py expects."""
    a = asset.lower()
    sel = raw[raw[f"title_{a}"] | raw[f"url_{a}"]]
    df = pd.DataFrame({
        "url": sel["url"].astype(str),
        "title": sel["title"].astype(str),
        "seen_at": pd.to_datetime(sel["DATE"].astype("int64").astype(str), format="%Y%m%d%H%M%S", utc=True),
        "domain": sel["domain"].fillna("").astype(str),
        "language": "English",
        "source_country": "",
        "window_capped": False,
        "selected_by_title": sel[f"title_{a}"].astype(bool),
    })
    return df.sort_values(["seen_at", "url"], kind="stable").reset_index(drop=True)


def build(cfg: dict, asset: str) -> Path:
    m = json.loads((RAW / "MANIFEST.json").read_text(encoding="utf-8"))
    path = RAW / m["file"]
    if sha256(path) != m["sha256"]:
        raise RuntimeError(f"{path} changed since collection; raw data must stay frozen")
    df = to_asset_table(pd.read_parquet(path), asset)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / f"news_gdelt_{asset.lower()}_raw.parquet"
    df.to_parquet(out, index=False)
    print(f"{asset}: {len(df):,} raw articles ({df['selected_by_title'].mean():.0%} by headline), "
          f"{df['seen_at'].min()} to {df['seen_at'].max()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "resume", "build"])
    ap.add_argument("cfg")
    ap.add_argument("asset", nargs="?")
    ap.add_argument("--project")
    ap.add_argument("--job", help="for resume: id of the finished query job")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.cfg).read_text())
    if a.cmd == "collect":
        if not a.project:
            raise SystemExit("--project is required")
        collect(cfg, a.project)
    elif a.cmd == "resume":
        if not (a.project and a.job):
            raise SystemExit("--project and --job are required")
        resume(cfg, a.project, a.job)
    else:
        build(cfg, a.asset)


if __name__ == "__main__":
    main()
