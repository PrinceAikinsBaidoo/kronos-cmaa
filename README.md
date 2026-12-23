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
  - [ ] Kronos zero-shot, Kronos plus linear head, validation reported before and after June 2024. Runs on Kaggle (`notebooks/kaggle_kronos_zs.ipynb`, pinned to code commit `4533bb4` and Kronos `67b630e`): the laptop GPU throttles to about a third of its power under sustained load.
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

## Evaluation (fixed up front)

- Target: realized volatility (definition recorded in `data/DATA_CARD.md`, never changed silently)
- Splits: walk-forward / rolling origin, test period untouched until final runs. The test period (2025 onward) starts after Kronos's pretraining data ends (June 2024).
- Metrics: QLIKE, MSE
- Significance: Diebold-Mariano, Model Confidence Set
