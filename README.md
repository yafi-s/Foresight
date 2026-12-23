# Foresight

Does an LSTM predict stock prices better than repeating yesterday's close? This repository tests that
under a leakage-controlled walk-forward protocol, then serves the model through FastAPI and React with
its measured skill beside every forecast.

**Result: no measurable one-day skill.** The LSTM's error is 0.13% lower than the naive forecast's, with a
95% interval of -0.05% to +0.31% that includes zero. Its error also matches a plain upward drift
(-0.04%, interval -0.16% to +0.09%), and it calls direction slightly worse than always guessing "up".

One day ahead, 31,744 forecasts for 16 symbols on 1,984 dates, 2019 to November 2026:

| Model | MASE | Skill vs naive (95% CI) | Direction (95% CI) | Direction minus always-up (95% CI) | 90% interval coverage | Price MAPE |
|---|---|---|---|---|---|---|
| naive | 1.2010 | 0 (reference) | n/a | n/a | 90.0% | 1.363% |
| drift | 1.1991 | +0.16% (+0.07% to +0.26%) | 52.7% (51.7 to 53.7) | +0.0 pp (-0.2 to +0.2) | 90.0% | 1.362% |
| ar | 1.2042 | -0.26% (-0.50% to -0.04%) | 51.7% (50.8 to 52.4) | -1.1 pp (-1.9 to -0.2) | 90.0% | 1.367% |
| ridge | 1.1999 | +0.09% (-0.06% to +0.25%) | 51.9% (51.0 to 52.8) | -0.8 pp (-1.4 to -0.2) | 90.0% | 1.363% |
| lstm | 1.1995 | +0.13% (-0.05% to +0.31%) | 52.3% (51.4 to 53.3) | -0.4 pp (-0.7 to -0.0) | 90.0% | 1.363% |

Skill is 1 - error / naive error. [All five horizons](backend/evaluation/README.md) and
[the protocol](docs/PROTOCOL.md), which was committed before the first run on market data.

**Why the MAPE column matters:** repeating the last close scores a 1.36% MAPE while knowing nothing about
the future, and every model lands within 0.01 points of it. A low price MAPE is not evidence of skill. Earlier
versions of this project reported MAPEs under 1%. A future close leaked into their inputs, so they are invalid. They
are kept, labelled, in [`legacy/`](legacy/).

**Can the test find skill at all?** Yes. With a weak signal planted in synthetic prices, where the best
possible skill is 2.0%, the same pipeline measures +1.85% (+1.58% to +2.09%) for the LSTM. On a pure random walk it
measures -0.05% (-0.09% to -0.00%).

## Run it

Python 3.12 and Node 22.

```sh
cd backend
pip install -r requirements.txt
python main.py                      # API on http://127.0.0.1:8000, docs at /docs

cd frontend                         # second terminal
npm ci && npm run dev               # http://localhost:5173
```

The trained model is included. Forecasts need network access to Yahoo Finance.

![Forecast page](docs/app.png)

## Reproduce the result

```sh
cd backend
python evaluate.py --report evaluation/market    # tables from the committed daily sums, seconds
python prices.py                                 # download prices, check them against SHA-256s
python evaluate.py --out var/rerun               # full run, 8 to 9 minutes on a shared 4-core machine
python train.py                                  # retrain the served model
python -m pytest                                 # offline, synthetic data
```

Prices are not committed, because Yahoo's terms do not grant redistribution. A stock split after the
manifest was written changes that symbol's checksum. A second full run on the
same machine and data gave a byte-identical `daily_sums.csv`. Other CPUs may differ in the last digits.

## How it works

| File in `backend/` | Role |
|---|---|
| `protocol.py` | Every setting, frozen and hashed into results and models |
| `features.py`, `causal.py` | Scale-free features; purged and embargoed splits |
| `forecasters.py`, `lstm.py` | Naive, drift, AR, ridge and LSTM behind one interface |
| `scoring.py`, `evaluate.py` | MASE, skill, direction, coverage, block bootstrap |
| `bundle.py`, `train.py` | The served model, tied by hash to the evaluation that measured it |
| `store.py`, `main.py` | Price cache, forecast log, API |

- **Leakage test:** `tests/test_leakage.py` rewrites every price after a date and requires bitwise-identical
  earlier forecasts from all five models. It also reintroduces the two original bugs and checks that they are caught.
- **One pooled model, 16 symbols.** Pooling gives 27,000 to 55,000 training windows instead of about 1,000 per
  symbol. The API refuses other symbols, because their skill was never measured.
- **Training never runs in a request.** The API only loads a bundle whose protocol, files and evaluation all match.
- **Live scoring:** `/api/history/{symbol}` scores past forecasts once the sessions have happened.

## Limits

- All 16 symbols are known survivors, which flatters drift and "always up".
- The skill shown was measured on eight yearly models built the same way as the served one. The served
  model itself has no held-out score.
- At two days the LSTM's interval excludes zero (+0.03% to +0.86%), and so do two single symbols at one day.
  These are uncorrected secondary results, and at no horizon does the LSTM separate from drift.
- Ridge picked the largest penalty in its grid in every fold, so a wider grid might help it slightly.
  The grid was not changed after seeing this.
- Trading costs and returns are out of scope. Nothing here suggests a profitable strategy.
- Yahoo's endpoint is undocumented and may change. It sometimes lists a session without prices; the app then
  forecasts from the last complete session and says so.

Educational project. Not financial advice. MIT License.
