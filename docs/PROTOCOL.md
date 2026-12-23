# Evaluation protocol (causal-v3)

Fixed and committed before any model was scored on market data. The settings are in
[`backend/protocol.py`](../backend/protocol.py). Their hash is stored in every result file and
checked by a test. If a setting changes, the old results no longer apply.

## Question

Does a small LSTM predict the next 1 to 5 daily closes better than repeating the last close?

**Primary endpoint:** skill at one day, pooled over all symbols and test years.
**Decision rule:** "better than naive" only if the whole 95% interval of skill is above zero.
Horizons 2 to 5, single symbols, direction and coverage are secondary. They are not corrected for
multiple comparisons, so one good cell among many is expected by chance.

## Data

- 16 US-listed symbols, daily bars, 2011-01-03 to 2026-11-30, from Yahoo's chart endpoint.
- Eight symbols come from the original app. SOFI and INAB were dropped because they listed too late
  for the first fold. Eight more were added to cover other sectors and an index fund.
- **Survivorship bias:** all 16 are companies known today to have survived, and mostly to have done
  well. This flatters any forecast that leans upward (drift, and "always up" direction).
- Closes are split-adjusted and not dividend-adjusted.

## Leakage controls

| Risk | Control |
|---|---|
| Labels overlapping the next segment | An origin `t` is kept only if `t + 5 + 5 (embargo) <` first row of the next segment. Applied before validation and before test |
| Scalers, weights or stopping seeing the test year | All fitted on training rows. Validation (the 252 sessions before the gap) only stops training, picks the ridge penalty and calibrates intervals |
| Price levels | No feature is a price level. Vendors rescale past prices after a split, so a level encodes a future event |
| Missing sessions shifting labels | Labels are computed on the shared calendar before any row is dropped |
| Everything else | `tests/test_leakage.py` rewrites all prices after a date and requires bitwise-identical earlier forecasts from every model |

## Folds

Eight expanding windows, one per test year from 2019 to 2026 (through November). Each model is fitted
once per fold and then used for the whole year, as the served model would be.

## Models

All models forecast the cumulative log return at each horizon and are scored on the same rows.

- **naive**: the last close. **drift**: plus the symbol's mean daily return up to the origin.
- **ar**: per-symbol AR(5) on returns, one least-squares fit per horizon.
- **ridge**: pooled linear model on the LSTM's exact inputs (30 days by 8 features).
- **lstm**: pooled, one 32-unit layer, the mean of three seeds. It replaces the old
  256/128-unit-plus-attention network, which had far more weights than independent observations.

A single configuration was chosen in advance. There is no search over LSTM settings.

## Metrics

- **MASE**: absolute error divided by the symbol's mean absolute daily return in training.
- **Skill** = 1 - MASE / MASE of naive. Zero means no better than repeating the last close.
- **Direction** is compared with "always up" on the same rows, because stocks rise on more than half
  of all days and 50% is therefore too low a bar.
- **Coverage** of 90% split-conformal intervals calibrated on validation errors.
- **Intervals:** circular block bootstrap over dates (21-day blocks, 2,000 resamples). Whole dates are
  resampled, which keeps the correlation between symbols and between overlapping multi-day labels.

**Why not price MAPE?** Tomorrow's price is mostly today's price. Repeating the last close scores a MAPE
of roughly 1 to 2% with no information about the future, so a low MAPE says nothing about a model.
It is reported only beside the naive value.

## Controls

A result of "no skill" means little if the pipeline could not find skill. Two synthetic panels are run
through the same code: `ar` has a planted AR(1) signal with a best possible one-day skill of 2.0%,
and `null` is a random walk.

## Not covered

Trading costs, position sizing, returns to a strategy, intraday data, news or fundamentals. Nothing here
is evidence about profitability.
