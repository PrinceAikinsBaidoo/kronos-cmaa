# Data card

Fill this in as each snapshot is taken. Once a raw file is listed here, it is frozen.

## Price data

| Asset | Source | Frequency | Date range (UTC) | File | SHA-256 | Downloaded on |
| --- | --- | --- | --- | --- | --- | --- |
| BTC/USDT | Binance spot public archive | 5 min | 2019-01-01 00:00 to 2026-11-30 23:55 | 95 monthly zips, see MANIFEST.csv | per file in MANIFEST.csv | 2026-12-22 |
| XAU/USD | HistData.com, Generic ASCII 1-minute bars | 1 min, built to 5 min | 2019-01-01 23:00 to 2026-11-13 21:58 | 7 yearly + 11 monthly zips, see MANIFEST.csv | per file in MANIFEST.csv | 2026-12-23 |

- Timezone: all timestamps stored in UTC
- Gaps and missing bars: never filled. Coverage is recorded per day and poorly covered days are flagged (see the target definition).
- Trading hours for XAU/USD: gold closes from Friday 17:00 to Sunday 18:00 New York time and for one hour each weekday at 17:00. These are trading days, not UTC days (see the target definition).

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

### XAU/USD snapshot details

- Source: HistData.com free data, XAU/USD, Generic ASCII, 1-minute bars. Page pattern: `https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/<year>[/<month>]`. Dukascopy was the first choice, but its free feed now refuses requests and points to a requester-pays S3 bucket.
- HistData publishes no checksums. Each zip is CRC-checked and its SHA-256 recorded at download in `data/raw/histdata/XAUUSD/M1/MANIFEST.csv` (manifest SHA-256 `5a79b6b6d6de3604f7801bde2017df14235e393eea462e3f23f94ea9739dfbf0`). From then on the recorded hash is the reference, and `build` refuses to run if a file changes.
- Script: `python -m kronos_cmaa.data.histdata download|build configs/data_xau.yaml`
- **Clock (important).** HistData documents its timestamps as EST without daylight saving. That is wrong for this data. US CPI and payroll releases (08:30 New York) appear at 08:30 on the file clock in summer and winter, and at 07:30 in the weeks when Europe and the US change clocks on different dates. So the file clock is London time minus 5 hours, and it is converted that way. After conversion, all 12 release checks (2019 to 2026, including 6 in the mismatched weeks) land at 08:30 to 08:36 New York, and the daily reopen is at 18:00 New York. A fixed UTC-5 conversion would have put every summer bar an hour late. Tested in `tests/test_histdata.py`.
- Duplicates: 2,456 duplicate minutes dropped. 420 are a repeated hour of identical bars at the Sunday open after each European autumn clock change (one per year). The other 2,036 are in the 2026 monthly files from June onward, which also have 1,025 rows out of time order and some minutes listed twice with different prices. The first row in file order is kept. This only affects the test period.
- Built file: `data/processed/xauusd_5m.parquet`, 548,805 five-minute bars from 2,742,417 one-minute bars, column `n_1m` gives the one-minute bars inside each. SHA-256 `a53df21b9bdc19e91cb204699524bf7b86ae4f62d161ffdee04ff2feaf31b2c4`. No OHLC-inconsistent or non-positive prices.
- The data ends on 2026-11-13 (HistData's November file was published mid-month). The gold test period therefore ends 2026-11-13.
- **Known hole:** from 2023-01-16 to 2023-11-24, HistData is missing about three hours on many days (mostly 21:00 to 00:00 UTC, the Asian open). 119 days in 2023 fall below the coverage threshold, so 129 of 516 validation days are excluded from gold scoring. These days still feed the features, where their RV is understated. If this matters for the CMAA comparison, the fix is a second source for 2023 only.
- Daily target file: `data/processed/xauusd_daily_rv.parquet`, 2,031 trading days (weekdays only; none fall on a weekend, which `targets.py` checks), 178 low-quality, no zero-RV days. Columns as BTC plus `ret_gap`. SHA-256 `e2473be34d0476e742d3b402499c77f2f72e1f75ed155b7a11b7f280196f2b2e`.
- Sanity check: median daily RV gives 0.85% daily, about 13.4% annualised, typical for gold. The standard deviation of `ret` (1.102%) matches the square root of mean RV plus squared gap return (1.101%). The gap return is 2.6% of daily return variance. The largest days are in late January to March 2026 and 2020-03-16.

## Target definition

- Realized variance: `RV_d = sum of r_t^2`, where `r_t = log(C_t) - log(C_{t-1})` over consecutive 5-minute closes, for bars whose open time falls in trading day `d`. Modelled in logs as `log RV_d`.
- Trading day: BTC uses the UTC calendar day. Gold uses 17:00 New York on the previous day to 17:00 on day `d`, so the Sunday evening open belongs to Monday and daylight saving is handled automatically. For gold, the first return of each day spans the daily break or the weekend. It is stored as `ret_gap` and left out of RV, so RV measures in-session variation only. The daily return `ret` stays close to close and includes it.
- Horizon: one day ahead. The forecast of day `d+1` is made at the start of day `d+1` (00:00 UTC for BTC, 17:00 New York for gold), using only data up to the end of day `d`.
- Coverage rule: a day with fewer than 95% of its bars (274 of 288 for BTC, 262 of 276 for gold) is flagged `low_quality`. It stays in the features but is excluded as a training target and from scoring.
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
| Test (untouched until final runs) | 2025-01-01 | 2026-11-30 (gold data ends 2026-11-13) |

Open item: confirm the test period starts after Kronos's pretraining data cutoff. If Kronos saw 2025 BTC prices during pretraining, the test period must move later.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-22 | Added `ret` column to the daily file (file hash changed). RV target unchanged. | GARCH-family baselines need daily returns. |
| 2026-12-23 | Added XAU/USD and the `session` option (trading days). BTC daily file regenerated and byte-identical. | Gold does not trade around the clock. |
