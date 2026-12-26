# Kronos-CMAA

Cross-Modal Attention Adapter (CMAA) that grounds a frozen Kronos time-series foundation model in FinBERT news embeddings, for realized volatility forecasting on BTC/USDT and XAU/USD.

Supervisor: Dr. Eric Opoku Osei (KNUST).

## Research question

Does conditioning a frozen time-series foundation model on financial news improve volatility forecasts, and under which market conditions (calm vs. stressed, crypto vs. gold)?

## Ground rules

1. **Every number is traceable.** A result goes in the paper only if it was produced by a script in `src/` and saved in `results/` with its config, data hash, git commit and seed.
2. **Raw data is frozen.** Files in `data/raw/` are never edited or re-downloaded mid-project. Each one is listed with its hash in `data/DATA_CARD.md`.
3. **No look-ahead.** A forecast made at time t may only use prices and news published before t. `tests/` contains a leakage test that must pass.
4. **Baselines first.** HAR-RV, GARCH, Kronos zero-shot and Kronos with a simple head are evaluated before the adapter.
5. **Old results are hypotheses.** Nothing from the previous attempt (`old-work/`) is reported unless it is reproduced by the new pipeline.
6. **Report honestly.** Negative and mixed results are reported as they are.

## Layout

| Folder | Contents |
| --- | --- |
| `data/raw/` | Frozen price and news snapshots (not in git) |
| `data/processed/` | Cleaned, aligned data and cached FinBERT embeddings (not in git) |
| `data/DATA_CARD.md` | Sources, date ranges, hashes, gap handling, translation policy |
| `src/` | Data pipeline, baselines, adapter, evaluation |
| `configs/` | One config file per experiment |
| `docs/` | Designs fixed before their results (CMAA) |
| `tests/` | Pipeline tests, including the news leakage test |
| `results/` | One folder per run: config, metrics, data hash, commit, seed |
| `paper/` | Write-up; tables are generated from `results/` by script |
| `old-work/` | Previous attempt, kept only for the audit (not in git) |

## Plan

- [x] **Phase 0:** Audit old work. Nothing recoverable (GitHub repo empty, notebook 0 bytes); rebuilt from scratch. The original proposal is on OneDrive.
- [ ] **Phase 1:** Data pipeline
  - [x] BTC/USDT 5-min snapshot, checksum-verified (2026-12-22)
  - [x] Daily realized variance target
  - [x] XAU/USD 1-min snapshot from HistData, hashed, clock verified against US releases (2026-12-23)
  - [x] 2023 gold gaps filled from pinned Dukascopy data that matches HistData exactly where both exist
  - [x] Gold trading-day (17:00 New York) RV target
  - [x] News: GDELT GKG headlines via BigQuery (2019-09-22 on), cleaned with reviewed rules, English only, aligned to each day's forecast time, FinBERT embeddings cached (see `data/DATA_CARD.md`)
- [ ] **Phase 2:** Baselines on fixed walk-forward splits
  - [x] BTC: random walk, 22-day mean, log-HAR (validation 2023 to 2024)
  - [x] BTC: GARCH(1,1), GJR-GARCH, EGARCH with Student-t errors
  - [x] XAU/USD: same six baselines
  - [x] Kronos pretraining cutoff checked: June 2024, so the 2025+ test period is clean (see `data/DATA_CARD.md`)
  - [x] Kronos-small zero-shot on both assets (Kaggle T4, commit `4533bb4`): far worse than HAR, over-forecasts about 3x
  - [x] Kronos plus linear head (calibrated Kronos): fixes the bias, adds nothing beyond HAR
  - [x] Linear probe on Kronos hidden states: modest, non-significant gain on BTC beyond HAR plus weekday; gold gain only inside pretraining
  - [x] HAR plus weekday baseline (new benchmark; large BTC gain, none for gold)
  - [x] HAR plus weekday plus news: daily news summaries add almost nothing; the apparent BTC gain comes from the shorter training window
  - [x] Training-window check: no alternative window passes the fixed rule; all models keep the expanding window from the news start
- [ ] **Phase 3:** CMAA adapter, multiple seeds
  - [x] Design, variants, hypotheses and settings fixed before any CMAA result (`docs/CMAA_DESIGN.md`, `configs/cmaa.yaml`)
  - [x] Adapter, walk-forward training and tests built (`src/kronos_cmaa/cmaa/`, `run_cmaa.py`, `tests/test_cmaa.py`)
  - [x] Validation runs, both assets, 5 variants x 5 seeds: no primary hypothesis holds over the full validation period; one tentative BTC signal after June 2024
  - [x] Test run prepared: Kronos states through November 2026, test mode for every runner (checked to reproduce validation), final comparison with Holm and Model Confidence Set fixed in `configs/final.yaml`, protocol in `docs/TEST_PROTOCOL.md`
  - [x] Test run (once): the primary claim (news helps CMAA on QLIKE) is not supported on either asset; on BTC log MSE, real news clearly beats no news and shuffled news
- [ ] **Phase 4:** Ablations (shuffled news, zeroed news, sentiment feature, regime split) and statistical tests (Diebold-Mariano, Model Confidence Set)
- [ ] **Phase 5:** Write-up, public repo, arXiv and workshop submission

## Results so far (validation only, never test)

### BTC/USDT

One-day-ahead daily RV, 730 forecasts, 2023-01-01 to 2024-12-31. Run: `results/20261222T151920Z_baselines_btcusdt_val` (commit `7fd48ec`, clean tree, 0 GARCH fallback forecasts). Earlier runs `20261222T063908Z` and `20261222T150748Z` give identical numbers for the first three models.

| Model | QLIKE | MSE (log RV) | Mean forecast / mean RV | DM vs HAR (QLIKE) |
| --- | --- | --- | --- | --- |
| Random walk | 0.6227 | 0.8296 | 1.00 | worse, p < 0.001 |
| 22-day mean | 0.5104 | 0.8721 | 0.99 | worse, p < 0.001 |
| **Log-HAR** | **0.4068** | **0.7278** | 1.06 | benchmark |
| GARCH(1,1)-t | 0.4522 | 1.2527 | 1.41 | not significant, p = 0.47 |
| GJR-GARCH-t | 0.4521 | 1.2119 | 1.38 | not significant, p = 0.43 |
| EGARCH-t | 0.5192 | 1.4250 | 1.70 | worse, p = 0.006 |

Reading: log-HAR is the best baseline on both losses and is the number Kronos and CMAA must beat. On MSE (log RV) it beats every model significantly (p < 0.001). The GARCH models over-forecast volatility by 40 to 70% on average in 2023 to 2024, most likely because their long-run variance is pulled up by the turbulent 2019 to 2022 training years. QLIKE penalises over-forecasting lightly, so GARCH and GJR are not significantly worse than HAR on QLIKE, but they are clearly worse on MSE.

### XAU/USD

One-day-ahead RV per 17:00 New York trading day, 498 forecasts, validation period 2023-01-01 to 2024-12-31. Run: `results/20261223T042258Z_baselines_xauusd_val` (commit `8c5a305`, clean tree, 0 GARCH fallback forecasts). 18 of 516 validation days are excluded as low coverage, all US holidays or early closes. This run uses the 2023 gap patch (see `data/DATA_CARD.md`); the earlier unpatched run `20261223T035952Z` had only 387 forecasts and reached the same conclusions.

| Model | QLIKE | MSE (log RV) | Mean forecast / mean RV | DM vs HAR (QLIKE) |
| --- | --- | --- | --- | --- |
| Random walk | 0.1681 | 0.2853 | 0.99 | worse, p < 0.001 |
| 22-day mean | 0.1450 | 0.2444 | 0.98 | worse, p < 0.001 |
| **Log-HAR** | **0.1100** | **0.2031** | 1.03 | benchmark |
| GARCH(1,1)-t | 0.1409 | 0.3031 | 1.19 | worse, p < 0.001 |
| GJR-GARCH-t | 0.1362 | 0.3063 | 1.24 | worse, p = 0.002 |
| EGARCH-t | 0.1373 | 0.3170 | 1.27 | worse, p = 0.002 |

Reading: log-HAR again wins, and on gold it beats every other baseline significantly on both losses (all p < 0.01). Gold is far calmer than BTC (QLIKE about a quarter of BTC's), and the GARCH over-forecast is smaller (19 to 27%). Part of it is by construction: GARCH models the close-to-close return, which includes the overnight and weekend gap, while the RV target leaves the gap out (about 2.6% of return variance).

### Kronos-small zero-shot

Same days as the tables above. For each day, Kronos-small sees the last 512 five-minute bars and samples 16 price paths for the day; the forecast is the mean RV of the paths (`kronos_zs`), with the median as a variant. Runs: `results/20261223T164832Z_kronos_zs_kronos-small_btcusdt_val` and `..._xauusd_val` (Kaggle Tesla T4, commit `4533bb4`, clean tree, Kronos code `67b630e`, data hashes as in `data/DATA_CARD.md`, 8.2 and 5.7 hours). Log-HAR rows are recomputed in the same runs and equal the earlier ones exactly.

| Asset, period | n | HAR QLIKE | Kronos QLIKE | Kronos median QLIKE | Kronos mean forecast / mean RV | corr(log forecast, log RV): HAR / Kronos |
| --- | --- | --- | --- | --- | --- | --- |
| BTC, all validation | 730 | **0.4068** | 0.8711 | 0.8997 | 2.80 | 0.57 / 0.43 |
| BTC, 2023-01 to 2024-06 (inside Kronos pretraining) | 546 | **0.4519** | 0.9516 | 1.0024 | 2.93 | 0.58 / 0.45 |
| BTC, 2024-07 to 2024-12 (after it) | 184 | **0.2728** | 0.6322 | 0.5950 | 2.50 | 0.41 / 0.25 |
| Gold, all validation | 498 | **0.1100** | 0.4586 | 0.3869 | 3.28 | 0.62 / 0.36 |
| Gold, 2023-01 to 2024-06 (inside) | 372 | **0.1123** | 0.4373 | 0.3702 | 3.35 | 0.66 / 0.42 |
| Gold, 2024-07 to 2024-12 (after) | 126 | **0.1034** | 0.5214 | 0.4363 | 3.08 | 0.39 / 0.04 |

Diebold-Mariano: Kronos is worse than HAR on both losses in every row (all p < 0.001).

Reading:
- **Zero-shot Kronos is badly calibrated.** It over-forecasts RV about 3 times on both assets. Its forecasts still carry information on BTC (log correlation 0.43), but they are compressed: a regression of log RV on log forecast has slope 0.33 for BTC and 0.20 for gold, against 0.84 and 0.90 for HAR. Sampling with the paper's truncated settings made paths too calm (smoke test); sampling the full distribution makes them too wild. Neither is a calibrated volatility forecast, which is what the planned Kronos plus linear head baseline is for.
- **Pretraining overlap.** Kronos's correlation with realised RV drops after June 2024, most sharply on gold (0.42 to 0.04), while HAR's also falls (0.66 to 0.39) because late 2024 was calmer. The after-cutoff window is short (126 gold days), so this is a warning sign of some benefit from overlap, not proof. It supports keeping all claims to the clean test period and comparing CMAA with Kronos-based baselines that share the same backbone.
- **The sampling setting was fixed before these runs** (temperature 1, top-p 1, from a 2-day smoke test) and is not tuned on these results.

### Calibrated Kronos (linear head on the zero-shot forecast)

Kronos's zero-shot forecast K (path-mean RV) only exists for the validation days, so each head is refit by OLS on log RV before every forecast, using only earlier validation days. The first 100 days train the first head and are not scored, so these tables start in mid-April 2023 (BTC) and late May 2023 (gold) and differ slightly from those above. Three heads:
- `kronos_lin`: log RV = a + b log K.
- `har_kronos`: log-HAR plus log K.
- `har_window`: log-HAR fitted on exactly the same days as the two above. It isolates what log K adds, because those heads see far less history than the full-sample log-HAR benchmark.

Settings were fixed in `configs/kronos_linear.yaml` before any result. Runs: `results/20261224T112753Z_kronos_linear_btcusdt_val` and `results/20261224T112809Z_kronos_linear_xauusd_val` (commit `217674c`, clean tree). The runs check that the zero-shot forecasts cover the same days, RV targets and data config, and that log-HAR matches the zero-shot run.

QLIKE (lower is better), bold is the best in each row:

| Asset, period | n | HAR | Kronos zero-shot | `kronos_lin` | `har_kronos` | `har_window` |
| --- | --- | --- | --- | --- | --- | --- |
| BTC, all scored | 630 | 0.4295 | 0.9157 | 0.4379 | 0.4145 | **0.4037** |
| BTC, inside pretraining | 446 | 0.4942 | 1.0327 | 0.4802 | 0.4739 | **0.4595** |
| BTC, after June 2024 | 184 | 0.2728 | 0.6322 | 0.3355 | 0.2704 | **0.2685** |
| Gold, all scored | 398 | **0.1132** | 0.4577 | 0.1586 | 0.1166 | 0.1170 |
| Gold, inside pretraining | 272 | **0.1178** | 0.4282 | 0.1685 | 0.1209 | 0.1232 |
| Gold, after June 2024 | 126 | **0.1034** | 0.5214 | 0.1371 | 0.1073 | 0.1036 |

Diebold-Mariano, `har_kronos` against `har_window` (the value of adding log K): no significant gain anywhere. On gold after June 2024 adding K is significantly worse on MSE (p = 0.04). `kronos_lin` against HAR is not significantly different on BTC QLIKE (p = 0.85) but is worse on MSE (p < 0.001), and is worse on gold on both losses (p < 0.001 overall, p = 0.03 after June 2024).

Reading:
- **Rescaling fixes the bias, not the information.** Calibrated alone, Kronos gets close to HAR on BTC QLIKE but stays clearly worse on gold and on log-MSE.
- **Kronos's sampled forecast adds nothing beyond HAR.** In `har_kronos` the weight on log K shrinks to about 0.02 (BTC) and 0.03 (gold) by the last fit, and the HAR coefficients barely move from `har_window`. Whatever Kronos's sampled paths know about tomorrow's volatility, HAR already has it.
- **Implication for CMAA.** An adapter that only corrects Kronos's sampled-path forecast has little to work with. The adapter should read Kronos's hidden states rather than its sampled paths, and the comparison must include HAR plus news, so that any gain from news is not credited to Kronos. The next baseline is a linear probe on Kronos hidden states, which needs one forward pass per day (no sampling), so it is cheap and can cover the training years too.
- `har_window` slightly beating full-history HAR on BTC (not significant, p = 0.13) suggests recent data matters more than the 2019 to 2022 years for BTC.

### Linear probe on Kronos hidden states, and HAR plus weekday

**States.** For every trading day from January 2019 to December 2024, Kronos-small reads the same 512-bar context as the zero-shot runs, prepared exactly as Kronos's own predictor prepares it (tested against it), in one forward pass with no sampling. Two 512-dim summaries of the final-layer states are kept: the state at the last context bar and the mean over the context. That gives 1,024 features per day. Runs: `results/20261224T114219Z_kronos_states_kronos-small_btcusdt` and `results/20261224T114556Z_kronos_states_kronos-small_xauusd` (laptop GTX 1660 Ti, under 2 minutes each, clean tree). Extraction is deterministic: two gold runs gave bit-identical states. Kronos z-scores each context window, so the states describe the shape of recent prices but not the absolute size of moves; HAR carries the scale.

**Probes.** Ridge regressions of log RV, refit before every forecast on all earlier days from 2019 (the same training days as log-HAR). The penalty is chosen on the latest 20% of each training window, and the level correction uses that held-out residual variance. Settings were fixed in `configs/kronos_probe.yaml` before any probe result.
- `probe`: the state alone.
- `har_probe`: HAR terms unpenalized, ridge on the state.
- `har_dow`: log-HAR plus day-of-week indicators of the target day, plain OLS.
- `har_dow_probe`: `har_dow` terms unpenalized, ridge on the state.

**Added after seeing results:** `har_dow` and `har_dow_probe` were added after the first probe run (`results/20261224T120426Z_kronos_probe_btcusdt_val`, `results/20261224T123213Z_kronos_probe_xauusd_val`). That run showed `har_probe` beating log-HAR on BTC by 21%, and a check showed HAR plus weekday matches it. Kronos's input includes each bar's timestamp, so its state knows the weekday, and BTC is much calmer at weekends. Final runs: `results/20261224T124911Z_kronos_probe_btcusdt_val` and `results/20261224T133351Z_kronos_probe_xauusd_val` (commit `432a6ec`, clean tree); they reproduce the first run's numbers exactly.

QLIKE, bold is the best in each row:

| Asset, period | n | HAR | HAR + weekday | Kronos zero-shot | `probe` | `har_probe` | `har_dow_probe` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BTC, all validation | 730 | 0.4068 | 0.3373 | 0.8711 | 0.6171 | 0.3214 | **0.3017** |
| BTC, inside pretraining | 546 | 0.4519 | 0.3859 | 0.9516 | 0.7225 | 0.3618 | **0.3450** |
| BTC, after June 2024 | 184 | 0.2728 | 0.1932 | 0.6322 | 0.3044 | 0.2014 | **0.1731** |
| Gold, all validation | 498 | 0.1100 | 0.1107 | 0.4586 | 0.1642 | 0.1037 | **0.1028** |
| Gold, inside pretraining | 372 | 0.1123 | 0.1136 | 0.4373 | 0.1791 | 0.1026 | **0.1017** |
| Gold, after June 2024 | 126 | 0.1034 | **0.1020** | 0.5214 | 0.1204 | 0.1069 | 0.1061 |

Diebold-Mariano on QLIKE (negative favours the first model):

| Comparison | BTC all | BTC after June 2024 | Gold all | Gold inside pretraining | Gold after June 2024 |
| --- | --- | --- | --- | --- | --- |
| HAR + weekday vs HAR | p < 0.001 | p < 0.001 | p = 0.80 | p = 0.68 | p = 0.64 |
| `har_probe` vs HAR + weekday | p = 0.58 | p = 0.53 | p = 0.16 | p = 0.09 | p = 0.25 |
| `har_dow_probe` vs HAR + weekday | p = 0.24 | p = 0.10 | **p = 0.03** | **p = 0.01** | p = 0.21 (worse) |

Reading:
- **Calendar effects first.** HAR plus weekday cuts BTC's QLIKE by 17% against plain HAR (p < 0.001, also after June 2024). It does nothing for gold, which only trades on weekdays. From here on, HAR plus weekday is the benchmark every model must beat, CMAA and HAR plus news included, so that a calendar effect is never credited to news or to Kronos. The classical baseline tables above predate this and use plain HAR.
- **The Kronos state alone is a weak forecaster** (worse than HAR on both assets), as expected from per-window z-scoring removing the scale.
- **On top of HAR plus weekday, the state helps a little on BTC but not significantly.** QLIKE falls 11% overall and 10% after June 2024, with p = 0.24 and 0.10. That is a consistent direction on the clean post-cutoff days, but not evidence.
- **On gold, the state's gain is confined to the pretraining period.** It is significant inside pretraining (p = 0.01) and absent after June 2024, where it is slightly worse. Combined with the zero-shot drop in correlation after the cutoff, this is the second sign that Kronos's gold representations benefit from having seen those years. In about 22% of gold days the penalty choice sat at the top of its grid, so the state was shrunk to almost nothing. That is reported as it is, without widening the grid after the fact.
- **Implication for CMAA.** The frozen Kronos state carries at most a modest, uncertain amount of next-day volatility information beyond HAR plus weekday on BTC, and none detectable on gold outside pretraining. A CMAA gain would therefore have to come mostly from the news. The decisive comparisons are CMAA against HAR plus weekday plus news (no Kronos), and against `har_dow_probe`, evaluated on the clean 2025+ test period.

### HAR plus weekday plus news

Same 730 BTC and 498 gold validation days. News features for forecast day d come from day d's own news window, which holds only headlines available before day d's forecast time (`news/align.py`, `data/DATA_CARD.md`):
- `abn_volume`: log(1 + headline count) minus its mean over the previous 22 windows (raw counts grow with GDELT's coverage, so the level mostly tracks time);
- `mean_p_negative`, `mean_p_positive`: average FinBERT probabilities of the window's headlines;
- `no_news`: no headline in the window.

Models (OLS on log RV, refit before every forecast, as log-HAR):
- `har_dow_news_vol` (volume), `har_dow_news_sent` (sentiment), `har_dow_news` (all four).
- `har_dow_samewin`: HAR plus weekday with no news, fitted on exactly the news models' training days. News starts 2019-09-22, so with the 22-day volume baseline the news models train from 2019-10-15 (BTC) and 2019-10-23 (gold), while `har_dow` uses everything from January 2019. This control separates the effect of news from the effect of the shorter sample.
- Gold only, `har_dow_news_nolocal`: all features rebuilt without the headlines flagged as local retail price listings (the ablation promised in the data card).

Settings were fixed in `configs/har_news.yaml` before any result. Runs: `results/20261224T231236Z_har_news_btcusdt_val` and `results/20261224T231341Z_har_news_xauusd_val` (commit `48e751c`, clean tree). Tests (`tests/test_har_news.py`) check that with no news columns the code reproduces `har_dow` exactly, and that changing anything after a forecast's own news window leaves the forecast unchanged.

QLIKE (lower is better):

| Asset, period | n | HAR + weekday | same days, no news | + volume | + sentiment | + all news | + all news, no local listings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BTC, all | 730 | 0.3373 | 0.3334 | 0.3339 | **0.3326** | 0.3329 | |
| BTC, after June 2024 | 184 | 0.1932 | 0.1882 | 0.1885 | **0.1875** | 0.1878 | |
| Gold, all | 498 | 0.1107 | 0.1110 | 0.1108 | **0.1104** | **0.1104** | 0.1106 |
| Gold, after June 2024 | 126 | 0.1020 | 0.1024 | 0.1028 | **0.1019** | 0.1023 | 0.1032 |

Diebold-Mariano against the same-days control, which is the fair test of news:
- **BTC, QLIKE:** no news model is significantly better (p = 0.22 to 0.69 in every period).
- **BTC, log MSE:** sentiment helps a little and significantly (0.5% lower overall, p = 0.001; 1.2% after June 2024, p = 0.013). Volume alone is slightly worse (p = 0.03).
- **Gold:** no gain on QLIKE anywhere (p > 0.6). On log MSE, adding news is worse, not better (sentiment +1.8%, p = 0.025). Dropping the local price listings changes nothing (QLIKE 0.1106 against 0.1104).

Against `har_dow` itself, every BTC news model looks significantly better (QLIKE about 1.3% lower, p < 0.01). That gain is almost entirely the training window: the no-news control already gets 1.2 of those 1.3 points.

Reading:
- **Simple daily news summaries carry almost no volatility information beyond HAR plus weekday.** The only robust trace is a small log-MSE gain from FinBERT sentiment on BTC, which also holds after June 2024. Gold shows nothing. That matches the data card's check: a day's news mostly describes the previous day's move, which HAR already uses.
- **The training window matters more than the news.** Dropping January to October 2019 from the training sample improves BTC by about as much as all the news features together. Two consequences, fixed now: every news model, CMAA included, is compared against HAR plus weekday fitted on the same training days (`har_dow_samewin` here), and the effect of the training window gets its own check before the test period.
- **Implication for CMAA.** If the news helps, it has to come from what daily averages throw away: individual headlines, which stories matter, and rare event days. That is what an attention adapter over headline embeddings can test. The bar is `har_dow_samewin` and `har_dow_news_sent`, on the clean 2025+ test period. Modest expectations are justified: neither the Kronos state nor simple news features has beaten HAR plus weekday convincingly so far.
- Nothing here was tuned after seeing results.

### Training-window check

Why did dropping January to mid-October 2019 help BTC, and should the training window change before the test period? HAR plus weekday was refit on the same validation days with different windows: the reference (expanding from the news start, `har_dow_samewin` above), expanding from 2019, 2020 and 2021, and rolling windows of the last 2, 3 and 4 years. The candidates and the decision rule were fixed in `configs/train_window.yaml` before running: a candidate replaces the reference for every model only if it beats it on QLIKE over the full validation period (Diebold-Mariano, p < 0.05 after Holm correction across candidates) and is also better after June 2024. Runs: `results/20261225T145029Z_train_window_btcusdt_val` and `results/20261225T145056Z_train_window_xauusd_val` (commit `3b79f01`, clean tree).

QLIKE (log MSE in brackets):

| Window | BTC all (730) | BTC after June 2024 (184) | Gold all (498) | Gold after June 2024 (126) |
| --- | --- | --- | --- | --- |
| **Reference: from news start** | 0.3334 (0.498) | 0.1882 (0.359) | 0.1110 (0.204) | 0.1024 (0.185) |
| From 2019 (`har_dow`) | 0.3373 (0.515) | 0.1932 (0.375) | 0.1107 (0.200) | 0.1020 (0.183) |
| From 2020 | 0.3336 (0.492) | 0.1869 (0.354) | 0.1112 (0.207) | 0.1022 (0.186) |
| From 2021 | 0.3418 (0.467) | 0.1825 (0.336) | 0.1117 (0.198) | 0.1015 (0.177) |
| Last 2 years | 0.3315 (0.440) | 0.1762 (0.294) | 0.1127 (0.198) | 0.1029 (0.177) |
| Last 3 years | 0.3345 (0.463) | 0.1767 (0.313) | 0.1116 (0.199) | 0.1014 (0.176) |
| Last 4 years | 0.3313 (0.492) | 0.1838 (0.341) | 0.1111 (0.202) | 0.1019 (0.179) |

**Decision: no change.** No candidate passes the rule on either asset. The best BTC candidate, the 4-year rolling window, has p = 0.037 before and 0.22 after Holm correction. Every model, CMAA included, keeps the expanding window from the news start, as `docs/CMAA_DESIGN.md` already assumes.

Reading:
- **The 2019 effect is steady, not one event.** Training from 2019 is worse than the reference in 19 of the 24 validation months on BTC (p = 0.001), so it is not a single bad day in the early sample.
- **The likely reason is that BTC's weekend effect has grown.** In HAR plus weekday fitted on each calendar year, the Saturday coefficient is -0.41 in 2019, -0.55 in 2020 and 2021, and -1.27 in 2022, and the 2019 residuals are the noisiest (sd 0.73 against 0.59 to 0.65 later). Early years dilute a calendar pattern that keeps strengthening.
- **On log MSE, shorter BTC windows win clearly** (2-year rolling: 12% lower overall and 18% lower after June 2024, both p < 0.002), but not on QLIKE, which is the decision metric. This points to slowly drifting BTC dynamics. It is reported, not acted on.
- **Gold is insensitive to the window.** All QLIKE differences have p > 0.47.

### CMAA (validation)

Design, variants and hypotheses as fixed in `docs/CMAA_DESIGN.md` and `configs/cmaa.yaml`; nothing was changed after these results. Every variant is the mean of 5 seeds, refit every 21 forecast days on an expanding window from the news start. Runs: `results/20261225T153029Z_cmaa_btcusdt_val` and `results/20261225T153029Z_cmaa_xauusd_val` (commit `020eed5`, clean tree, laptop GTX 1660 Ti, about 2 hours for BTC and 1.25 hours for gold, running side by side; a 25-minute laptop sleep paused both without affecting results). Validation is for finding bugs and checking stability. The hypotheses are decided on the 2025+ test period only.

QLIKE (log MSE in brackets), bold is the best in each column:

| Model | BTC all (730) | BTC after June 2024 (184) | Gold all (498) | Gold after June 2024 (126) |
| --- | --- | --- | --- | --- |
| HAR + weekday, same days, refit every 21 days (`_r21`) | 0.3320 (0.499) | 0.1881 (0.359) | 0.1109 (0.204) | 0.1025 (0.185) |
| **`cmaa`** | 0.3209 (**0.472**) | **0.1630** (**0.325**) | 0.1071 (0.198) | 0.1107 (0.203) |
| `cmaa_zero` (no news) | 0.3182 (0.480) | 0.1678 (0.341) | 0.1080 (0.201) | 0.1062 (0.200) |
| `cmaa_shuffled` | 0.3197 (0.477) | 0.1680 (0.339) | 0.1068 (0.199) | 0.1051 (0.196) |
| `cmaa_nokronos` | 0.3351 (0.515) | 0.1825 (0.346) | 0.1090 (0.197) | 0.1082 (0.193) |
| `cmaa_meanpool` | 0.3149 (0.473) | 0.1646 (0.331) | 0.1067 (0.198) | 0.1088 (0.202) |
| HAR + weekday + sentiment | 0.3326 (0.495) | 0.1875 (0.355) | 0.1104 (0.207) | **0.1019** (0.188) |
| `har_dow_probe` (linear probe on Kronos states) | **0.3017** (0.501) | 0.1731 (0.361) | **0.1028** (**0.189**) | 0.1061 (0.190) |
| `har_dow` (full history, daily refit) | 0.3373 (0.515) | 0.1932 (0.375) | 0.1107 (0.200) | 0.1020 (**0.183**) |

Primary tests (Diebold-Mariano p, two-sided, then Holm across the four):

| Test | BTC all, QLIKE | BTC all, log MSE | BTC after June 2024, QLIKE | BTC after June 2024, log MSE | Gold all, QLIKE | Gold after June 2024, QLIKE |
| --- | --- | --- | --- | --- | --- | --- |
| H1 `cmaa` vs `_r21` | 0.33 | 0.03 (Holm 0.13) | 0.10 | 0.07 | 0.33 | 0.20 (worse) |
| H2 `cmaa` vs `cmaa_zero` | 0.73 (worse) | 0.06 | 0.05 | **0.004 (Holm 0.017)** | 0.67 | 0.38 (worse) |
| H3 `cmaa` vs `cmaa_shuffled` | 0.78 (worse) | 0.25 | 0.12 | 0.04 (Holm 0.13) | 0.87 (worse) | 0.26 (worse) |
| H4 `cmaa` vs sentiment | 0.32 | 0.06 | 0.11 | 0.12 | 0.32 | 0.12 (worse) |

Reading:
- **Over the full validation period, no primary hypothesis holds on either asset.** CMAA is 3% better than the same-days control on QLIKE for both assets, but not significantly, and on QLIKE the no-news and shuffled-news variants do about as well as real news (on BTC both are slightly better). Whatever CMAA gains over the full period comes from the Kronos state and the extra flexibility, not from what the headlines say.
- **One tentative BTC signal, on the clean days after June 2024.** There, CMAA beats every alternative: 13% lower QLIKE than the control and 3% lower than no news, and on log MSE the gain over no news survives Holm correction (p = 0.017), with the gain over shuffled news at p = 0.04 before correction. Inside the pretraining period the order reverses (no news and shuffled news are slightly better than real news). This is 184 days and one of several splits, so it is a hypothesis for the test period, not a finding.
- **Gold shows nothing from the news, and is worse after June 2024.** Real and shuffled headlines score the same, and CMAA loses to the control after the cutoff, the same pretraining pattern as the zero-shot and probe results.
- **Kronos matters inside the adapter on BTC.** Without Kronos queries (`cmaa_nokronos`) BTC falls back to roughly the control (log MSE p = 0.001 against `cmaa`).
- **The linear probe is still the QLIKE leader over the full period** (BTC 0.3017, gold 0.1028), though CMAA beats it on BTC log MSE (p < 0.001) and on BTC after June 2024 (QLIKE p = 0.12).
- **Little to learn.** Early stopping picks about 4 epochs on BTC and 3 on gold; 15% of gold fits choose no correction at all. Single seeds spread from 0.318 to 0.333 (BTC) and 0.103 to 0.113 (gold) QLIKE, so averaging seeds matters.
- **High-news and high-volatility days** (descriptive): on the top decile of headline volume, shuffled news does best on BTC, so there is no sign that CMAA exploits event days. On the top third of forecast volatility, CMAA beats no news on BTC QLIKE (p = 0.03, Holm 0.13).
- **Nothing was tuned.** The test run uses this design unchanged; Kronos states for 2025 onward still have to be extracted first.

## Test results (final, run once)

Test period 2025-01-01 to 2026-11-30 (BTC, 699 days) and to 2026-11-13 (gold, 467 scored days), all after Kronos's pretraining data. Everything was fixed beforehand in `docs/TEST_PROTOCOL.md`, `docs/CMAA_DESIGN.md` and `configs/final.yaml`, and run once from commit `77d3889` (clean tree). The app restarted during the run; CMAA resumed from its saved blocks and the probe was rerun from the start, as the protocol allows. Runs: HAR plus news `results/20261225T222230Z_har_news_btcusdt_test`, `results/20261225T222254Z_har_news_xauusd_test`; probe `results/20261226T005437Z_kronos_probe_btcusdt_test`, `results/20261226T014229Z_kronos_probe_xauusd_test`; CMAA `results/20261225T223346Z_cmaa_btcusdt_test`, `results/20261225T223346Z_cmaa_xauusd_test`; final comparison `results/20261226T032445Z_final_btcusdt_test`, `results/20261226T032453Z_final_xauusd_test`.

QLIKE (log MSE in brackets), bold is the best in each column:

| Model | BTC | Gold |
| --- | --- | --- |
| Log-HAR | 0.2797 (0.689) | 0.1469 (0.233) |
| HAR + weekday (`har_dow`) | 0.2018 (0.414) | 0.1481 (0.233) |
| HAR + weekday, same days, refit every 21 days (`_r21`) | 0.1983 (0.398) | 0.1483 (0.233) |
| HAR + weekday + sentiment | 0.1980 (0.400) | 0.1435 (0.231) |
| Linear probe on Kronos states | 0.1925 (0.370) | 0.1396 (0.227) |
| **`cmaa`** | 0.1926 (**0.345**) | 0.1383 (0.225) |
| `cmaa_zero` (no news) | **0.1905** (0.359) | 0.1423 (0.230) |
| `cmaa_shuffled` | 0.1922 (0.360) | 0.1447 (0.232) |
| `cmaa_nokronos` | 0.2006 (0.373) | 0.1401 (0.228) |
| `cmaa_meanpool` | 0.1911 (0.347) | **0.1380** (**0.224**) |

Primary hypotheses (QLIKE, all test days, Diebold-Mariano, Holm across the four; "holds" needs Holm p < 0.05 with CMAA lower):

| Hypothesis | BTC QLIKE | BTC log MSE (secondary) | Gold QLIKE | Gold log MSE (secondary) |
| --- | --- | --- | --- | --- |
| H1 `cmaa` beats `_r21` | p = 0.63, does not hold | Holm p < 0.001 | p = 0.13, does not hold (Holm 0.26) | Holm 0.34 |
| H2 `cmaa` beats no news | p = 0.66 (no news is lower), does not hold | Holm p < 0.001 | p = 0.044, does not hold (Holm 0.13) | Holm 0.12 |
| H3 `cmaa` beats shuffled news | p = 0.93, does not hold | Holm p < 0.001 | **holds** (p = 0.011, Holm 0.042) | Holm 0.038 |
| H4 `cmaa` beats daily sentiment | p = 0.65, does not hold | Holm p < 0.001 | p = 0.31, does not hold | Holm 0.34 |

**Verdict under the pre-registered rule: the claim "news helps CMAA" (H2 and H3 on QLIKE) is not supported on either asset.** On BTC no primary test holds. On gold H3 holds but H2 does not. The same results hold without the GDELT outage days.

Model Confidence Set (10%): on BTC QLIKE it keeps every model except log-HAR; on BTC log MSE it keeps only `cmaa` and `cmaa_meanpool` (no news, shuffled news and the probe are out, p = 0.02 to 0.03). On gold it keeps every model on both losses.

Reading:
- **The headline result is negative on the primary loss.** On QLIKE, CMAA is no better than HAR plus weekday fitted on the same days, and on BTC the no-news variant is slightly better than real news. A paper cannot claim that news improves the QLIKE accuracy of volatility forecasts with this design.
- **On BTC log MSE, the news effect is strong and replicates validation.** Real headlines beat no news by 3.9% and shuffled headlines by 4.0% (both Holm p < 0.001), and CMAA is 13% below the same-days control. This was the tentative validation signal after June 2024 (H2 on log MSE), now on 699 fresh days. It is a secondary result because log MSE was not the pre-chosen loss, and it is reported as such. Log MSE is also not robust to noise in the RV proxy (Patton 2011), unlike QLIKE, so this shows a better typical forecast in log terms, not a better volatility forecast in general.
- **Why the two losses disagree on BTC (descriptive):** CMAA moves the typical day's forecast closer to the truth (the median log error falls from 0.30 for the control to 0.23), which log MSE rewards. QLIKE is dominated by large moves, where no news does as well.
- **Gold: content matters, the net gain is uncertain.** Real headlines beat shuffled ones on QLIKE (Holm 0.042), but not no news, and CMAA's 6.7% QLIKE gain over the control is not significant. All gold models under-forecast the 2025 to 2026 volatility by about 17% on average.
- **Attention is not needed.** `cmaa_meanpool` (a learned average of the headline vectors) matches `cmaa` on both assets and both losses (BTC p = 0.18 on QLIKE and 0.41 on log MSE, gold 0.68 and 0.47). Daily FinBERT sentiment alone adds nothing, so what carries the BTC signal is the content of the headline embeddings, pooled, not the sentiment scores and not attention.
- **Kronos helps on BTC.** Without the Kronos queries, BTC log MSE is clearly worse (p = 0.001); on gold it makes no difference.
- **High-volatility days** (top third of the base forecast, BTC): CMAA beats the control and daily sentiment on QLIKE after Holm (0.034 and 0.028), and shuffled news on log MSE (Holm 0.033). On the top decile of headline volume nothing is significant (70 BTC days, 47 gold days).
- **These numbers are final.** Any follow-up (for example, why QLIKE and log MSE disagree) is exploratory and will be labelled as such.

## Evaluation (fixed up front)

- Target: realized volatility (definition recorded in `data/DATA_CARD.md`, never changed silently)
- Splits: walk-forward / rolling origin, test period untouched until final runs. The test period (2025 onward) starts after Kronos's pretraining data ends (June 2024).
- Metrics: QLIKE, MSE
- Significance: Diebold-Mariano, Model Confidence Set
