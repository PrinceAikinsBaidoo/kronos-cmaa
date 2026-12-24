# Data card

Fill this in as each snapshot is taken. Once a raw file is listed here, it is frozen.

## Price data

| Asset | Source | Frequency | Date range (UTC) | File | SHA-256 | Downloaded on |
| --- | --- | --- | --- | --- | --- | --- |
| BTC/USDT | Binance spot public archive | 5 min | 2019-01-01 00:00 to 2026-11-30 23:55 | 95 monthly zips, see MANIFEST.csv | per file in MANIFEST.csv | 2026-12-22 |
| XAU/USD | HistData.com, Generic ASCII 1-minute bars; 2023 gaps filled from Dukascopy (via Hugging Face) | 1 min, built to 5 min | 2019-01-01 23:00 to 2026-11-13 21:58 | 7 yearly + 11 monthly HistData zips, 1 Dukascopy parquet; see both MANIFEST.csv files | per file in MANIFEST.csv | 2026-12-23 |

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
- Built file: `data/processed/xauusd_5m.parquet`, 557,652 five-minute bars from 2,742,417 HistData one-minute bars plus 44,217 patch minutes. Column `n_1m` gives the one-minute bars inside each bar and `n_1m_patch` how many of them came from the patch (8,855 bars, all in 2023). SHA-256 `146edec54788acbdf9288212e6ba17807e3a0fa4119dbae54f0214229ad87f7d`. No OHLC-inconsistent or non-positive prices.
- The data ends on 2026-11-13 (HistData's November file was published mid-month). The gold test period therefore ends 2026-11-13.
- **2023 hole and patch.** From 2023-01-16 to 2023-11-24 HistData is missing whole hours on many days: about 6 hours (median 72 of 276 five-minute bars) on 119 days, at different times each day and including the 08:30 New York release hour. HistData's tick files for 2023 have the same holes, so the gap is upstream. Rescaling RV would be biased, so the missing minutes are filled from a second source:
  - File: `data/raw/dukascopy_hf/XAUUSD/XAUUSD_1min_20080101_20260812.parquet`, from the Hugging Face dataset `Rogendo/forex-dukas-copy` (card: "Source: Dukascopy historical market data"), pinned to commit `3507e5e8e906213e1502d45480f60a1cb0104967`. SHA-256 `e9acb5b33d7a38520c6eeec9a60aa2b4ccd71fa1f59c83666b8381bf5d8cfb92`, equal to the hash Hugging Face publishes for that file. Manifest: `data/raw/dukascopy_hf/XAUUSD/MANIFEST.csv`. Timestamps are UTC.
  - Agreement check before use: on every overlapping 5-minute bar in 2021 to 2024 (about 70,000 a year) the two sources give the same close (median and 99th percentile difference 0.0 bp), and 5-minute returns correlate 1.000 at zero lag versus about 0.00 at lags of one or two hours. So they are the same underlying feed, and the zero-lag match independently confirms the London-minus-5h clock conversion above. On days both cover fully, daily RV matches (median ratio 1.000).
  - Rule: only minutes HistData lacks between 2023-01-01 and 2023-12-31 (UTC) are taken from the patch; HistData minutes are never replaced. Set in the `patch` section of `configs/data_xau.yaml`; `build` refuses to run if the patch file's hash changes. Tested in `tests/test_histdata.py`.
  - Result: 111 of the 119 days are fully filled. The 8 days still below the coverage threshold in 2023 are US holidays with short sessions (2023-01-16, 02-20, 05-29, 06-19, 07-04, 09-04, 11-23, 11-24), as in other years. On the patched days RV rises by a median 3.9%.
- Daily target file: `data/processed/xauusd_daily_rv.parquet`, 2,031 trading days (weekdays only; none fall on a weekend, which `targets.py` checks), 67 low-quality (8 to 10 a year, nearly all US holidays and early closes), no zero-RV days. Columns as BTC plus `ret_gap`. SHA-256 `50107e110db514bf6c9292cc5ea787af4b64be6247583985e3adf06e0573caf4`.
- Sanity check: median daily RV gives 0.85% daily, about 13.4% annualised, typical for gold. The standard deviation of `ret` (1.102%) matches the square root of mean RV plus squared gap return (1.101%), before and after the patch. The gap return is 2.6% of daily return variance. The largest days are in late January to March 2026 and 2020-03-16.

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
| GDELT GKG 2.0 via BigQuery, one query (job `e96c6eeb-71d1-41a6-903b-d58219eb4118`, 0.485 TiB billed, 2026-12-24) | Both assets, English | 2019-09-22 to 2026-11-30 (see gaps) | 457,493 rows | | `data/raw/news/gdelt_gkg/gkg_headlines_2019-01-01_2026-11-30.parquet` | 421b2555d7619fb0e07a256a102b661c01edcb112f8cf3c92c250b5ef79659f5 |
| BTC/USDT subset | URL or headline match | 2019-09-22 to 2026-11-30 | 376,511 | 258,103 | `data/processed/news_gdelt_btcusdt_clean.parquet` | 49b6da8567c14caebf1326c88311d5abafe2acfde6a6824c82d69cae3ebf8410 |
| XAU/USD subset | URL or headline match | 2019-09-22 to 2026-11-30 | 81,701 | 61,194 (15,326 flagged as local price listings) | `data/processed/news_gdelt_xauusd_clean.parquet` | 2097d9a4b86b491d602c5d790353102170b6da2471448144098683031bc16d6f |

Per-asset tables before cleaning: `news_gdelt_btcusdt_raw.parquet` 03b92dbc32db81203d8197535fa8a6ca013e928dc646204d0f98a730bdc9484d, `news_gdelt_xauusd_raw.parquet` 2222beb31de04899a9f462c4636e5ae04486fb9da01b5d2c5596770ad88d8cb7 (both rebuilt from the snapshot by `news/gkg_bq.py build`).

Raw snapshot files: `query.sql` (sha256 9bd8ab17c45e0036b76d476114eaf232944afb8da6a948383b876c62b36d0020) and `MANIFEST.json` (job record, bytes billed, row count, file hash), both in `data/raw/news/gdelt_gkg/`.

Cleaning, BTC / gold (in order): 5,316 / 2,289 trailing site names stripped; 1,567 / 361 short or non-Latin headlines dropped; 21,899 / 4,465 dropped because the headline does not mention the asset (URL-only matches, and for BTC other coins named "Bitcoin ..."); 729 / 927 dropped by the asset's pattern (BTC machine-written price notices, gold "bullion van" crime stories); 4,638 / 1,064 repeated URLs; 89,575 / 13,690 syndicated repeats within 72 hours.

Clean headlines per year (BTC / gold): 2019 (from Sep 22) 5,822 / 1,929; 2020 18,659 / 8,765; 2021 39,313 / 6,817; 2022 24,837 / 6,409; 2023 45,399 / 9,623; 2024 60,857 / 9,749; 2025 38,288 / 9,944; 2026 (to Nov 30) 24,928 / 7,958. Median per day from 2020: BTC 81, gold 24. Largest BTC source is the aggregator biztoc.com (about 17%); largest gold sources are fxstreet.com, indiatimes.com and dailyfx.com.

**Headline review (2026-12-24, before any model used the news).** 60 random headlines per asset were read and each problem was then counted over the full set. Five rules came out of it, all in `configs/news.yaml` (clean section) and tested on real headlines in `tests/test_news_rules.py`:
1. Keep only headlines that mention the asset. URL-only matches (BTC 3%, gold 6%) were mostly off-topic.
2. BTC: other coins named "Bitcoin ..." (Bitcoin Cash, SV, Gold, Diamond, Latinum, Hyper, Pepe, Minetrix and about 30 others) and wrapped or staked BTC tokens (Wrapped BTC, HDBTC, CBBTC, LBTC) are removed before testing for bitcoin/btc. A headline about only those coins is dropped; one that also names bitcoin is kept. Names that are also ordinary words (plus, red, zero, interest, vault and others) count as coin names only when the coin's ticker follows in brackets, so "Bitcoin red flags" or "Bitcoin plus Ethereum ETFs" stay. Bitcoin ETFs and trusts (IBIT, GBTC, ARKB), Bitcoin Depot and bitcoin miners are bitcoin businesses and stay.
3. BTC: machine-written price notices are dropped whichever coin they are about, because they only restate past prices: "... Price Reaches $X on Top Exchanges", "Trading 0.2% Higher Over Last Week", "Price Down 7.9% Over Last 7 Days", "24 Hour Trading Volume Tops $X", "Hits Market Cap of $836.42 Billion" (amounts with cents) and "Self Reported Market Capitalization ...". Human-written versions ("Bitcoin market cap hits $2 trillion as rally extends") stay.
4. Gold: "bullion van" crime stories (Ghana, Nigeria) are dropped.
5. A trailing " | Site Name" is stripped when at least 4 words remain.

Gold local retail price listings ("Gold price increases Rs 150 per tola", "Gold prices in Dubai today") are kept but flagged `local_price_listing` (25% of gold headlines). They are legitimate and available before the forecast, but mostly restate moves already in the global price. The main model uses them; one ablation removes them. Timing was checked against known events: the busiest BTC days are the spot ETF approval (2024-01-10 and 11), the first close above $100,000 (2024-12-05) and the March 2024 record, and the first "SEC approves spot bitcoin ETF" headline appears at 21:45 UTC on 2024-01-09, matching the false SEC post that evening.

**Gaps (checked in BigQuery on 2026-12-24, both on GDELT's side):**
- **No headlines before 2019-09-22.** GKG rows exist (about 480,000 a day) but `Extras` carries no `PAGE_TITLE` before that date. News-based training therefore starts 2019-09-22; price-only models keep 2019-01-01.
- **2025-06-15 to 2025-07-01 (17 days, test period): no GKG rows at all** (a GDELT outage). Rule fixed now, before any test result: these days get an empty news window and are flagged `news_missing`; test results are reported on all days and, separately, without the windows that overlap the outage.

Fixed before collection (2026-12-24):
- **Source.** GDELT's GKG 2.0 table on Google BigQuery, one query for both assets. The DOC 2.0 API was the first plan, but it rate-limited and then blocked this machine (HTTP 429 on 2026-12-23 and 2026-12-24) and the full period would have needed many thousands of requests. Alpaca's free news API was also checked and has no usable history (only 2026 articles from one provider, none for bitcoin). The exact SQL, BigQuery job id and bytes billed are stored with the snapshot. The GKG table is append-only, so re-running the stored SQL should return the same rows.
- **Timestamp.** GKG's `DATE`: the 15-minute GDELT batch in which the article was first seen (UTC), not the publisher's own time. Alignment adds a 15-minute availability lag (see Alignment rule).
- **Language.** English only: rows with an empty `TranslationInfo`. GDELT's machine-translated (Translingual) rows are excluded.
- **Asset assignment.** A row belongs to an asset if its headline (`PAGE_TITLE` in `Extras`) contains one of the asset's `title_keywords` as whole words, or its URL contains one (spaces as `-` or `_`). BTC: bitcoin, btc. Gold: gold price(s), spot gold, gold futures, bullion, price of gold, xau. The bare word "gold" is not used: a one-week pilot (2024-03-04 to 2024-03-10) showed it mostly matches unrelated stories. `title_match` records whether the headline itself matched. An article can belong to both assets.
- **Cleaning and deduplication** (`news/clean.py`): HTML entities decoded and spacing repaired; headlines under 4 words or under 90% Latin letters dropped; same canonical URL kept once (first sighting); the same normalised headline within 72 hours kept once (first sighting).
- **Alignment rule:** a forecast for trading day d sees only headlines with `seen_at + 15 min <= origin(d)`, each headline in exactly one daily window (`news/align.py`, enforced by `tests/test_news_alignment.py`).

## Embeddings

Fixed 2026-12-24, before any embedding was computed (`configs/news.yaml`, embed section; code `news/embed.py`).
- **Model:** `ProsusAI/finbert` at Hugging Face commit `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` (BERT-base fine-tuned on financial sentiment; licence CC BY-NC-SA 4.0, so research use only). Weights `model.safetensors`, 438 MB. Frozen, evaluation mode, float32 on the GPU.
- **Input:** the cleaned headline only (no article body), at most 64 tokens. Headlines have a median of 11 words and a 99th percentile of 24, so truncation is rare; the count is reported.
- **Output per headline:** the 768-d `[CLS]` vector of the last layer, which is what FinBERT's own sentiment head reads (stored as float16), and FinBERT's positive, negative and neutral probabilities.
- **Daily windows:** each headline gets `available_at = seen_at + 15 min` and the trading day whose window `(origin(d-1), origin(d)]` contains it (`news/align.py`), using the price pipeline's daily calendars (hashes checked against this card). Days whose window overlaps the GDELT outage (2025-06-15 to 2025-07-01) are flagged `news_missing`.
- **Run (2026-12-24):** local GTX 1660 Ti, torch 2.11.0+cu128, transformers 5.27.1, about 10 minutes for both assets. Manifests with every input and output hash: `data/processed/news_finbert_<asset>_manifest.json`.

| Asset | File | SHA-256 |
| --- | --- | --- |
| BTCUSDT | news_finbert_btcusdt.parquet | 9fd8b05625985a3447a98e2145d1f27a61926a6d91efd3c1f7cbc0e63d43a3bd |
| BTCUSDT | news_finbert_btcusdt_cls.npy | 8312e288451db82fedb8286221cd67457804d8c993c8e055380c2f77483dce54 |
| BTCUSDT | news_daily_btcusdt.parquet | 1f748d0335ce0ba1048ec6441dfcaa97abf6ce2ff8d5767c7facad4c8e20cbd1 |
| XAUUSD | news_finbert_xauusd.parquet | f141b32710753acbfcccc97f579c6f6b1b1dbf59896a5b8fe0916a29cf6db7f7 |
| XAUUSD | news_finbert_xauusd_cls.npy | bb61315c4fe9aaf762abf6e306635e0f9943b32f165cf453298ee840ef9153b6 |
| XAUUSD | news_daily_xauusd.parquet | 48a0029919094ec7893a30970172a44a39a3e04d90c14f5c0caed38662ce7267 |

- **Counts:** BTC 258,103 headlines (392 truncated at 64 tokens), gold 61,194 (47 truncated). Headlines after the last calendar day get no window: BTC 48 (seen on 2026-11-30), gold 510 (after gold data ends on 2026-11-13). `news_missing` days: BTC 17, gold 14.
- **Checks on the real data:**
  - Every headline's `available_at` is at or before its trading day's forecast origin (both assets).
  - From 2019-09-23, 99.4% of BTC days and 99.3% of gold days have at least one headline.
  - Timing behaves as expected. Net sentiment of day d's window correlates with the previous day's return (BTC 0.31, gold 0.43) but not with day d's own return (0.02, 0.00), so the window holds news about the past, not the forecast day.
  - The log headline count correlates with the previous day's log RV (BTC 0.31, gold 0.25) and, more weakly, with day d's (0.10, 0.15). That is the predictive signal the news model has to add beyond HAR, and it is modest.
  - FinBERT labels by highest probability: BTC 50% neutral, 26% positive, 25% negative; gold 32% neutral, 34% positive, 35% negative.
- **Second review pass (2026-12-24, after the first embedding run).** The first embedding check found about 574 BTC headlines that rules 2 and 3 did not catch: machine-written notices for minor coins ("Bitcoin Latinum (LTNM) Trading Down 0% Over Last Week", "Bitcoin Red Reaches 24 Hour Volume of $102.00") and notice wordings the first patterns missed. Rather than leave them in, every "Bitcoin X (TICKER)" and "X BTC (TICKER)" pattern in the cleaned headlines was listed and reviewed, rules 2 and 3 were widened (above), and BTC was cleaned and embedded again. Two further problems were found and fixed in the same pass:
  - "plus" had been on the first coin list without the ticker requirement, which wrongly removed real headlines such as "Bitcoin plus Tesla equals a $1.5trn market bubble" and the Trump Media "Bitcoin Plus ETF" stories. They are back.
  - 392 "Bitcoin Hyper" presale promotions survived because "hyper" was first put in the ticker-guarded group. It is now a plain coin name.
  - Net effect on BTC: 259,673 to 258,103 headlines (1,578 removed, 8 restored). After the pass no headline matches any notice pattern, and of the 601 headlines that name a minor coin, all but one also name bitcoin itself ("Bitcoin Price Nears ATH as Bitcoin Minetrix ICO Edges Towards $12M"), which rule 2 keeps by design. The one exception is "Bitcoin Hyper-Next Crypto to Explode as Presale Blazes Through $24.5M", let through by the guard that protects hyphenated words such as "hyper-growth"; one headline in 258,103 is left as is. Gold was not affected (its clean file is byte-identical). The rules are tested on 43 real headlines in `tests/test_news_rules.py`. FinBERT, its settings and the timing checks are unchanged, and the BTC correlations below are the same to two decimals.

## Splits

| Split | Start (UTC) | End (UTC) |
| --- | --- | --- |
| Train (expanding window start) | 2019-01-01 | 2022-12-31 |
| Validation (all development and tuning) | 2023-01-01 | 2024-12-31 |
| Test (untouched until final runs) | 2025-01-01 | 2026-11-30 (gold data ends 2026-11-13) |

### Kronos overlap (checked 2026-12-23)

- **Cutoff.** The Kronos paper states that its pretraining data extends up to June 2024, and its own tests start in July 2024 (Shi et al., "Kronos: A Foundation Model for the Language of Financial Markets", arXiv 2508.02739 v1, section "Forecasting Task Setup"; AAAI 2026).
- **Released weights match the paper.** On Hugging Face, `NeoQuasar/Kronos-mini`, `Kronos-small` and `Kronos-base` each received their weights in a single commit (2025-06-30, mini 2025-07-01). Every later commit only edits the model card. So there is no sign of a later retrain on newer data. Weight hashes (LFS SHA-256 prefixes): mini `a7d5f37e2e9f`, small `b082dfcbd8e8`, base `abff193acab6`.
- **What it saw that we use.** Its corpus includes all Binance spot pairs and perpetuals at 1-minute to weekly frequency from 2021-01-31, so it has seen our exact BTC/USDT source and frequency up to June 2024. It also includes more than 1,000 forex pairs; the paper does not list them, so gold is likely but not confirmed.
- **Test period: clean.** Testing starts 2025-01-01, six months after the cutoff. No change to the splits is needed.
- **Validation: partly contaminated.** 2023-01 to 2024-06 lies inside Kronos's pretraining window; 2024-07 to 2024-12 does not. The adapter's training years 2021 to 2022 also overlap for BTC. Kronos's validation scores on the overlapping part may therefore be too good, and an adapter trained there may lean on Kronos more than it should.
- **How we handle it.** (1) All claims come from the clean test period only. (2) The main comparison is CMAA against Kronos without news, which share the same frozen backbone, so overlap affects both. (3) Every Kronos-based validation result is reported separately for 2023-01 to 2024-06 and 2024-07 to 2024-12. A large gap between the two would show memorisation, and if it appears we revisit the splits (fallback: validation 2024-07 to 2025-06, test 2025-07 onward) before touching the test period.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-22 | Added `ret` column to the daily file (file hash changed). RV target unchanged. | GARCH-family baselines need daily returns. |
| 2026-12-23 | Added XAU/USD and the `session` option (trading days). BTC daily file regenerated and byte-identical. | Gold does not trade around the clock. |
| 2026-12-23 | Filled HistData's missing 2023 minutes from pinned Dukascopy data (gold 5-min and daily file hashes changed). Target definition unchanged. | 119 validation days were unusable; rescaling would bias RV. |
| 2026-12-24 | News source set to GDELT GKG 2.0 on BigQuery, with fixed headline filters, before any news was collected. | DOC API blocked; Alpaca free news has no history. |
| 2026-12-24 | News snapshot collected (457,493 rows); coverage gaps and the outage rule recorded. | First news snapshot. |
| 2026-12-24 | Five headline rules from a manual review (clean files changed: BTC 277,948 to 259,673, gold 66,427 to 61,194). Raw snapshot unchanged. | Off-topic and machine-written headlines; fixed before any model used the news. |
| 2026-12-24 | FinBERT embeddings and daily news windows computed for both assets. | News input for CMAA. |
| 2026-12-24 | Second headline review: BTC rules 2 and 3 widened, 'plus' and 'Bitcoin Hyper' fixed; BTC re-cleaned (258,103) and re-embedded. Gold unchanged. | 574 machine-written minor-coin notices were left after the first pass; fixed rather than left in. |
