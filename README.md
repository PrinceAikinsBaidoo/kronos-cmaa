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
  - [ ] News collection, dedup, translation, timestamp alignment, cached embeddings
- [ ] **Phase 2:** Baselines on fixed walk-forward splits
  - [x] BTC: random walk, 22-day mean, log-HAR (validation 2023 to 2024)
  - [x] BTC: GARCH(1,1), GJR-GARCH, EGARCH with Student-t errors
  - [x] XAU/USD: same six baselines
  - [x] Kronos pretraining cutoff checked: June 2024, so the 2025+ test period is clean (see `data/DATA_CARD.md`)
  - [x] Kronos-small zero-shot on both assets (Kaggle T4, commit `4533bb4`): far worse than HAR, over-forecasts about 3x
  - [x] Kronos plus linear head (calibrated Kronos): fixes the bias, adds nothing beyond HAR
  - [ ] Linear probe on Kronos hidden states, and HAR plus news
- [ ] **Phase 3:** CMAA adapter, multiple seeds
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

## Evaluation (fixed up front)

- Target: realized volatility (definition recorded in `data/DATA_CARD.md`, never changed silently)
- Splits: walk-forward / rolling origin, test period untouched until final runs. The test period (2025 onward) starts after Kronos's pretraining data ends (June 2024).
- Metrics: QLIKE, MSE
- Significance: Diebold-Mariano, Model Confidence Set
