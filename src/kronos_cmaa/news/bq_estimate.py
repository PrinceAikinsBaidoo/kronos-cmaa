"""Free size estimate for pulling GDELT GKG headlines from BigQuery. Runs nothing that is billed.

Usage (after `gcloud auth application-default login`):
    python -m kronos_cmaa.news.bq_estimate configs/news.yaml --project YOUR_PROJECT_ID

BigQuery bills by the bytes of every column a query reads in the partitions it touches,
however few rows match. This script uses only table metadata and dry runs (both free) to
report, for the configured period:
  - the size of each column we might read, one dry run per column;
  - the size of the planned extraction query, which reads both assets in a single scan.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from google.cloud import bigquery

TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
COLUMNS = ["DATE", "DocumentIdentifier", "SourceCommonName", "TranslationInfo", "V2Themes", "Extras"]
TIB = 1024 ** 4
PRICE_PER_TIB = 6.25   # on-demand price, USD, after the free 1 TiB a month; check the pricing page
FREE_TIB = 1.0


def partition_filter(start: str, end: str) -> str:
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return f"_PARTITIONTIME >= TIMESTAMP('{start}') AND _PARTITIONTIME < TIMESTAMP('{end_excl}')"


def extraction_query(cfg: dict) -> str:
    """Every article whose URL or headline mentions either asset, tagged per asset."""
    kw = cfg["title_keywords"]
    pats = {a: "|".join(k.lower() for k in kws) for a, kws in kw.items()}
    title = r"REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>')"
    tags = ",\n  ".join(
        f"REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'{p}') OR REGEXP_CONTAINS(LOWER({title}), r'\\b({p})\\b') AS match_{a.lower()}"
        for a, p in pats.items())
    any_match = " OR ".join(f"match_{a.lower()}" for a in pats)
    return f"""
WITH t AS (
  SELECT DATE, DocumentIdentifier, SourceCommonName, TranslationInfo, {title} AS title,
  {tags}
  FROM `{TABLE}`
  WHERE {partition_filter(cfg['start'], cfg['end'])}
)
SELECT * FROM t WHERE {any_match}
"""


def dry_run_bytes(client: bigquery.Client, sql: str) -> int:
    job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    return int(job.total_bytes_processed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--project", required=True, help="your Google Cloud project id (queries are attributed to it)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.cfg).read_text())
    client = bigquery.Client(project=a.project)

    t = client.get_table(TABLE)
    print(f"{TABLE}: {t.num_rows:,} rows, {t.num_bytes / TIB:.2f} TiB in total, partitioned by {t.time_partitioning.type_}")
    where = partition_filter(cfg["start"], cfg["end"])
    print(f"period {cfg['start']} to {cfg['end']}\n")
    for col in COLUMNS:
        b = dry_run_bytes(client, f"SELECT {col} FROM `{TABLE}` WHERE {where}")
        print(f"  {col:<20} {b / TIB:8.3f} TiB")
    sql = extraction_query(cfg)
    b = dry_run_bytes(client, sql)
    tib = b / TIB
    cost = max(0.0, tib - FREE_TIB) * PRICE_PER_TIB
    print(f"\nplanned extraction query: {tib:.3f} TiB")
    print(f"  fits in one month's free 1 TiB: {tib <= FREE_TIB}")
    print(f"  on-demand cost beyond the free tier, if billing were enabled: about ${cost:.2f}")
    print(f"  months of free quota needed if split by date: {int(-(-tib // FREE_TIB))}")


if __name__ == "__main__":
    main()
