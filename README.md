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
  - [ ] XAU/USD snapshot
  - [ ] News collection, dedup, translation, timestamp alignment, cached embeddings
- [ ] **Phase 2:** Baselines on fixed walk-forward splits
  - [x] BTC: random walk, 22-day mean, log-HAR (validation 2023 to 2024)
  - [ ] GARCH family, Kronos zero-shot, Kronos plus linear head
  - [ ] XAU/USD

## Results so far (validation only, never test)

BTC/USDT, one-day-ahead daily RV, 730 forecasts, 2023-01-01 to 2024-12-31. Run: `results/20261222T150748Z_baselines_btcusdt_val` (commit `3534613`, clean tree). It reproduces the earlier pre-commit run `20261222T063908Z` exactly, on the same input hash.

| Model | QLIKE | MSE (log RV) |
| --- | --- | --- |
| Random walk | 0.6227 | 0.8296 |
| 22-day mean | 0.5104 | 0.8721 |
| Log-HAR | **0.4068** | **0.7278** |

Log-HAR beats both on both losses (Diebold-Mariano p ≤ 0.001). This is the number Kronos and CMAA must beat.
- [ ] **Phase 3:** CMAA adapter, multiple seeds
- [ ] **Phase 4:** Ablations (shuffled news, zeroed news, sentiment feature, regime split) and statistical tests (Diebold-Mariano, Model Confidence Set)
- [ ] **Phase 5:** Write-up, public repo, arXiv and workshop submission

## Evaluation (fixed up front)

- Target: realized volatility (definition recorded in `data/DATA_CARD.md`, never changed silently)
- Splits: walk-forward / rolling origin, test period untouched until final runs
- Metrics: QLIKE, MSE
- Significance: Diebold-Mariano, Model Confidence Set
