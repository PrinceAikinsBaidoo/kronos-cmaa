# Test protocol (fixed before any test-period forecast)

Written 2026-12-25. The test period is 2025-01-01 to 2026-11-30 for BTC (699 days) and 2025-01-01 to 2026-11-13 for gold (483 days, 16 of them low quality and not scored), as set in `configs/data_*.yaml`. Kronos's pretraining data ends June 2024, so every test day is outside it. The test is run once. Its numbers are final and are reported whatever they show.

## What is fixed

- **Models, training and hypotheses:** `docs/CMAA_DESIGN.md` and `configs/cmaa.yaml`, unchanged since the validation runs. The linear models use `configs/har_news.yaml` and `configs/kronos_probe.yaml`, also unchanged.
- **Comparison:** `configs/final.yaml`: the models, the primary tests H1 to H4 (QLIKE, all test days, Diebold-Mariano two-sided, Holm-adjusted p < 0.05 with CMAA having the lower loss), the secondary tests, the splits (all days; without the days whose news window overlaps the GDELT outage of 2025-06-15 to 2025-07-01; top decile of abnormal headline volume; top third of the base forecast) and the Model Confidence Set (T_max, 10%, 10,000 moving-block bootstrap draws, block length 5, seed 0, on QLIKE and log MSE, all days and without the outage).
- **Claim rule:** "news helps CMAA" on an asset needs both H2 (beats no news) and H3 (beats shuffled news). The tentative BTC signal seen on validation after June 2024 (H2 on log MSE) is a secondary result here, not a primary one.
- **Training data:** every model is refit walk-forward on all days before each forecast (or each 21-day block for CMAA), so the validation years become training data. No model sees any test day's RV before forecasting it.

## Inputs

- Kronos states through the test period: `results/20261225T174452Z_kronos_states_kronos-small_btcusdt_through_test` and `results/20261225T174544Z_kronos_states_kronos-small_xauusd_through_test` (commit `43d14b8`, clean tree). On 2019 to 2024 they are bit-identical to the states used for validation.
- Prices, RV targets, headlines and FinBERT embeddings: the frozen files listed in `data/DATA_CARD.md`, unchanged.

## Checks done before the test run

- The test-mode code reproduces validation (commits `43d14b8` and `22fd348`, run with the default validation period). HAR plus news forecasts are bit-identical to the committed validation runs on both assets. The probe, run with the new states, gives bit-identical forecasts on both assets. The CMAA runner with the new states reproduces the first two gold validation blocks with identical epoch counts and base forecasts, and log forecasts within 5e-8 (GPU floating-point noise). These reproduction runs duplicate committed runs and were deleted after the comparison.
- `run_final.py` was run on the validation period with the committed validation runs, which also gives the validation MCS.
- All tests pass.

## Commands (in this order, from a clean tree)

```
python -m kronos_cmaa.run_har_news configs/data_btc.yaml configs/har_news.yaml --period test
python -m kronos_cmaa.run_har_news configs/data_xau.yaml configs/har_news.yaml --period test
python -m kronos_cmaa.run_kronos_probe configs/data_btc.yaml configs/kronos_probe.yaml --period test --states results/20261225T174452Z_kronos_states_kronos-small_btcusdt_through_test
python -m kronos_cmaa.run_kronos_probe configs/data_xau.yaml configs/kronos_probe.yaml --period test --states results/20261225T174544Z_kronos_states_kronos-small_xauusd_through_test
python -m kronos_cmaa.run_cmaa configs/data_btc.yaml configs/cmaa.yaml --device cuda --period test --states results/20261225T174452Z_kronos_states_kronos-small_btcusdt_through_test
python -m kronos_cmaa.run_cmaa configs/data_xau.yaml configs/cmaa.yaml --device cuda --period test --states results/20261225T174544Z_kronos_states_kronos-small_xauusd_through_test
python -m kronos_cmaa.run_final configs/data_btc.yaml configs/final.yaml --period test --har-news RUN --probe RUN --cmaa RUN
python -m kronos_cmaa.run_final configs/data_xau.yaml configs/final.yaml --period test --har-news RUN --probe RUN --cmaa RUN
```

## If something goes wrong

A run that crashes or is interrupted is resumed (CMAA: `--resume`) or rerun with the same code; that changes nothing. If a bug is found after test numbers exist, the fix, the reason and both sets of numbers are reported, and the first set is never hidden.
