# CMAA design (fixed before any CMAA result)

Written 2026-12-25, before any adapter code was run. Settings live in `configs/cmaa.yaml`. Anything changed after seeing a CMAA result is listed at the end under "Changes after results", with the reason, in the same way the README marks `har_dow`.

## What the earlier results imply

- HAR plus weekday is the benchmark. Plain HAR is no longer a fair bar on BTC.
- The frozen Kronos state adds at most a modest, non-significant amount on BTC, and nothing on gold outside pretraining.
- Daily news averages add almost nothing; the one trace is a small BTC log-MSE gain from FinBERT sentiment.
- The training window moved BTC as much as all the news did, so every news model is compared with HAR plus weekday fitted on the same training days.
- Training data is small: about 1,170 BTC days and 830 gold days before the validation period starts. The adapter must be tiny, and it must be able to fall back to the baseline exactly.

So CMAA is designed as a small correction on top of HAR plus weekday, which starts at zero and only moves away from it if the training data supports that.

## Model

For forecast day d (target: log RV of day d, origin as in `data/DATA_CARD.md`):

```
log RV_hat(d) = HAR_dow(d) + c(d)
c(d) = head( CrossAttention( queries = Kronos(d), keys/values = [null] + headlines(d) ) )
```

1. **Base.** `HAR_dow(d)`: log-HAR plus weekday dummies, OLS on the training window. Identical to `har_dow_samewin`.
2. **Queries: Kronos.** The two stored 512-dim summaries of Kronos-small's final layer at the origin (last context bar, mean over context), from the states runs already in `results/`. Each is reduced by PCA (fit on the training window only) to 64 dims and projected to 2 query tokens of width 32, with a learned type embedding for each.
3. **Keys and values: headlines.** Every headline in day d's news window (available before the origin, as in `news/align.py`), at most the 256 most recent (truncates about 3% of BTC days, no gold days). Each headline token is:
   - FinBERT last-layer CLS, reduced by PCA to 64 dims (fit on training-window headlines only);
   - FinBERT positive, negative and neutral probabilities;
   - age at the origin in days (0 to 1), so recency can matter;
   - gold only: the local price listing flag.
   It is projected to width 32 with LayerNorm.
4. **Null token.** A learned key/value that is always present. Attention can put its weight there, so a day with no news, or with irrelevant news, does not force a correction. No-news days work without special cases.
5. **Attention.** One cross-attention layer, 4 heads, width 32, dropout 0.1.
6. **Head.** The 2 attended query tokens are concatenated (64), then GELU MLP 64 to 32 to 1. The last layer starts at zero, so at initialisation CMAA equals `har_dow_samewin` exactly.

About 15,000 trainable parameters.

## Training

- **Two stages.** Stage 1 fits the HAR plus weekday OLS. Stage 2 trains the adapter on that fit's residuals with MSE on log RV. The base is not retrained by the network, so CMAA nests `har_dow_samewin` exactly.
- **Training days.** From `train_start` = the news models' first day (2019-10-15 BTC, 2019-10-23 gold) up to the day before the forecast. Expanding window.
- **Refit every 21 forecast days**, for cost. Between refits the frozen model is applied to new days, using only their own inputs. To keep refit frequency from being a confounder, the control `har_dow_samewin_r21` refits on the same 21-day schedule.
- **Optimiser.** AdamW, learning rate 1e-3, weight decay 1e-2, batch 64, at most 200 epochs.
- **Headline dropout.** During training each headline is dropped with probability 0.2, so the model cannot memorise single headlines.
- **Number of epochs.** Chosen by early stopping (patience 20) on the latest 20% of the training window, the same split the probe uses. The adapter is then retrained on the full window for that many epochs.
- **Level correction.** `exp(mu + s2/2)`, with s2 the residual variance on that latest 20%, as in the probe.
- **Seeds.** 5 seeds (0 to 4). The primary forecast is the mean of the 5 seeds' log forecasts; each seed's own score is reported as the spread.
- **No hyperparameter search.** The numbers above are defaults fixed now. The validation period is used to find bugs and check that training is stable, not to pick settings.

## Variants (same code, one change each)

| Name | Change | Question it answers |
| --- | --- | --- |
| `cmaa` | none | full model |
| `cmaa_zero` | headlines removed, only the null token | does news add anything beyond Kronos in the same architecture? |
| `cmaa_shuffled` | each day gets the headlines of a random earlier training day, at train and forecast time | is any gain from the content of the news or just from extra capacity? |
| `cmaa_nokronos` | queries are 2 learned vectors instead of Kronos | does grounding in Kronos matter? |
| `cmaa_meanpool` | attention replaced by the mean of the headline tokens | does attention over headlines beat averaging? |

Linear comparisons, recomputed in the same run: `har_dow`, `har_dow_samewin`, `har_dow_samewin_r21`, `har_dow_news_sent`, `har_dow_probe`.

## Hypotheses (decided on the test period, 2025 onward)

Primary, per asset, QLIKE, Diebold-Mariano (HAC with HLN correction), Holm correction across the four:

1. **H1** `cmaa` beats `har_dow_samewin_r21`: news plus Kronos helps at all.
2. **H2** `cmaa` beats `cmaa_zero`: the news adds beyond Kronos. This is the paper's central claim.
3. **H3** `cmaa` beats `cmaa_shuffled`: the gain comes from what the news says.
4. **H4** `cmaa` beats `har_dow_news_sent`: attention over headlines beats daily sentiment.

Secondary (reported, not used for the main claim):
- the same tests on log MSE;
- `cmaa` against `cmaa_nokronos` and `cmaa_meanpool`;
- Model Confidence Set at 10% over all models;
- splits: high-news days (top decile of abnormal headline volume), high-volatility days (top third of the base forecast), and with and without the GDELT outage days (2025-06-15 to 2025-07-01);
- per-seed scores.

A claim that news helps needs H2 and H3 on the test period. If CMAA wins on validation but not on test, that is the result.

## Leakage and correctness checks (tests before any run)

- With the head at zero, CMAA's forecast equals `har_dow_samewin` to numerical precision.
- Changing any headline or price after day d's origin leaves the forecast for day d unchanged.
- PCA, the level correction and the shuffled-news draws use only training days.
- Same seed and inputs give the same forecast on CPU.
- A synthetic check: if the target is made to depend on one planted headline feature, CMAA learns it and `cmaa_shuffled` does not.

## Data needed for the test period

- Kronos states for 2025 onward (one deterministic forward pass, same settings as the existing states runs).
- News is already collected to 2026-11; RV targets extend to the end of the price snapshots.
- These are extracted only when the test run is due, and their hashes go in `data/DATA_CARD.md`.

## Order of work

1. Training-window check (already committed to in the README), because it can change the base model for every model equally.
2. Build CMAA and its tests. Time one fit on CPU to estimate the full cost (validation is about 35 refits per asset, times 5 seeds, times 5 variants).
3. Validation runs: bugs and stability only.
4. Test run, once, with this design and any recorded changes.

## Details settled while building (2026-12-25)

These fill gaps in the text above, written while writing the code and its tests. One timing run existed at that point: `cmaa` only, seed 0, BTC's first refit block (the first 21 validation days). It crashed in the scoring step before any score was computed, its folder was deleted, and nothing below was changed because of it. Its only output used here is the time per fit.

- **Residual connection.** Each query token is `q + attention(q, ...)`, the standard transformer form. Without it `cmaa_zero` (null token only) would output a constant and could not use Kronos, so H2 would not test what it says.
- **Headline age** is measured in days at the origin. It runs from 0 to about 1 for BTC and up to about 4 for gold (Monday windows hold Friday and the weekend, longer after holidays), not 0 to 1 as written above.
- **PCA is whitened** (each component divided by its standard deviation) and refit in each phase on that phase's training rows only.
- **Shuffled news.** Training rows get a random permutation of the training rows' windows; holdout and forecast days get the window of a random training row. All drawn windows are from before the forecast day.
- **Holdout and level correction.** In phase 1 the OLS base is also fitted on the earliest 80% only, so the holdout residuals are true out-of-sample errors of base plus adapter. s2 is the mean squared holdout residual of the seed-averaged log forecast (per seed for the per-seed scores). If no epoch beats the zero correction on the holdout, the chosen epoch count is 0 and that seed's correction is exactly zero.
- **Nesting.** With a zero correction CMAA's log forecast equals `har_dow_samewin_r21`'s exactly (tested). The level correction differs (holdout s2 against in-sample s2), so H1 and H4 also compare the two level corrections. H2 and H3 compare CMAA variants with identical treatment.
- **Controls reused from earlier runs.** `har_dow`, `har_dow_samewin` and `har_dow_news_sent` come from the HAR plus news runs, and `har_dow_probe` from the probe runs (paths in `configs/cmaa.yaml`). They are checked to cover the same days. `har_dow_samewin_r21` is computed inside the CMAA run.
- **Cost.** One fit (one block, one variant, one seed) took about 11 s on the laptop GPU in the timing run, so the full validation run should take roughly 3 to 4 hours per asset.

## Changes after results

None yet.
