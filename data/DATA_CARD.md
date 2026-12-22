# Data card

Fill this in as each snapshot is taken. Once a raw file is listed here, it is frozen.

## Price data

| Asset | Source | Frequency | Date range (UTC) | File | SHA-256 | Downloaded on |
| --- | --- | --- | --- | --- | --- | --- |
| BTC/USDT | Binance spot public archive | 5 min | 2019-01-01 00:00 to 2026-11-30 23:55 | 95 monthly zips, see MANIFEST.csv | per file in MANIFEST.csv | 2026-12-22 |
| XAU/USD | | | | | | |

- Timezone: all timestamps stored in UTC
- Gaps and missing bars: _how they were handled_
- Trading-hours note for XAU/USD (weekend closures): _how handled_

### BTC/USDT snapshot details

- Source: Binance spot public archive, `https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/`
- Every monthly zip is verified against Binance's published `.CHECKSUM` (SHA-256) before it is saved. Per-file hashes, sizes, URLs and download times: `data/raw/binance/BTCUSDT/5m/MANIFEST.csv`
- Script: `python -m kronos_cmaa.data.binance download|build configs/data_btc.yaml`. `build` refuses to run if any raw file's hash differs from the manifest.
- Built file: `data/processed/btcusdt_5m.parquet`, 831,794 bars, SHA-256 `ff7a78d750f465eb240c992004e656d71fd098624edefb1fd4f806f5386a69f9`
- Missing bars: 814 of 832,608 (0.098%) across 21 gap events (exchange maintenance). Gaps are not filled.
- Daily target file: `data/processed/btcusdt_daily_rv.parquet`, 2,890 days, 17 flagged low-quality (16 of them in 2019 to 2021, one on 2023-03-24), no zero-RV days. Columns: `rv`, `ret` (daily close-to-close log return, for GARCH), `n_bars`, `low_quality`, `log_rv`. SHA-256 `fa057b75a37a4966c495e67571ecd8e5cb84471d1cb72c5b544c04c9a5666603`.
- Return check: `ret` matches an independent close-to-close calculation exactly. Its standard deviation (3.23% daily) is close to the square root of mean RV (3.40%), as expected.
- Sanity check: median daily RV 0.00059 (about 2.4% daily, 46% annualised). The largest days are 2020-03-13, 2021-05-19 and 2020-03-12, which match the COVID crash and the May 2021 sell-off.
- Timestamp units: Binance switched spot archives from milliseconds to microseconds on 2025-01-01. Both are converted to UTC (tested in `tests/test_targets.py`).

## Target definition

- Realized variance: `RV_d = sum of r_t^2`, where `r_t = log(C_t) - log(C_{t-1})` over consecutive 5-minute closes, for bars whose open time falls on UTC day `d`. Modelled in logs as `log RV_d`.
- Horizon: one day ahead. The forecast of day `d+1` is made at 00:00 UTC of day `d+1`, using only data up to the end of day `d`.
- Coverage rule: a day with fewer than 274 of 288 bars (95%) is flagged `low_quality`. It stays in the features but is excluded as a training target and from scoring.
- Gaps: a return that spans missing bars is kept, since it carries the real price move across the gap.
- Code: `src/kronos_cmaa/targets.py`
- Defined on: 2026-12-22. Any change must be logged below with a reason.

## News data

| Source | Coverage | Date range (UTC) | Articles (raw) | Articles (after dedup) | File | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | | |

- Timestamp used: original publish time, converted to UTC
- Deduplication rule: _e.g. exact URL plus near-duplicate headline match_
- Language and translation policy: _English only, or translated with which tool and version; translated articles flagged_
- Asset assignment: _how an article is linked to BTC, XAU or both_
- Alignment rule: a forecast at time t sees only articles with publish time < t (enforced by `tests/`)

## Embeddings

- Model: _FinBERT checkpoint name and version_
- Input: _headline only, or headline plus body; truncation length_
- Cache file and hash: _path, SHA-256_

## Splits

| Split | Start (UTC) | End (UTC) |
| --- | --- | --- |
| Train (expanding window start) | 2019-01-01 | 2022-12-31 |
| Validation (all development and tuning) | 2023-01-01 | 2024-12-31 |
| Test (untouched until final runs) | 2025-01-01 | 2026-11-30 |

Open item: confirm the test period starts after Kronos's pretraining data cutoff. If Kronos saw 2025 BTC prices during pretraining, the test period must move later.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-22 | Added `ret` column to the daily file (file hash changed). RV target unchanged. | GARCH-family baselines need daily returns. |
