# Legacy artifacts: invalid as evidence

Kept for history. Nothing here is loaded by the app or used by the evaluation.

- `metrics/`: 84 per-run reports from June 2025. **Their MAPE figures (many under 1%)
  are not held-out accuracy.** Each input row contained a close from 29 rows ahead and the
  scalers were fitted on the full dataset. Repeated runs per symbol were also compared on
  the same validation slice. See [the causal repair notes](../docs/CAUSAL_EVALUATION.md).
- `models/`: checkpoints and pickled scalers from those runs. The `.joblib` files are
  pickles; do not load them from an untrusted copy.
- `data/`: the SQLite database and Parquet price caches the old app wrote into the repository.

Current results are in [`backend/evaluation/`](../backend/evaluation/).
