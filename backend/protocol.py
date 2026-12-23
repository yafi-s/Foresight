"""The evaluation protocol, fixed before the first run on market data.

Every number that could be tuned lives here. Its hash is stored in each result file and
in the serving bundle, so a result cannot be silently paired with a different setup.
See docs/PROTOCOL.md for the reasoning.
"""
import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Protocol:
    version: str = "causal-v3"
    # Eight of the app's original ten symbols (SOFI and INAB listed too late to give the
    # first fold a training set), plus eight that add other sectors and an index fund.
    symbols: tuple = ("AAPL", "GOOGL", "MSFT", "NFLX", "NVDA", "TM", "TSLA", "UL",
                      "CAT", "JNJ", "JPM", "KO", "NEE", "SPY", "WMT", "XOM")
    start: str = "2011-01-03"
    end: str = "2026-11-30"
    test_years: tuple = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)
    horizons: int = 5
    primary_horizon: int = 1
    window: int = 30
    vol_window: int = 20
    val_days: int = 252
    embargo: int = 5
    feature_clip: float = 5.0
    ar_lags: int = 5
    ridge_alphas: tuple = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
    lstm_units: int = 32
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 1e-3
    lstm_batch: int = 512
    lstm_epochs: int = 20
    lstm_patience: int = 3
    lstm_seeds: tuple = (0, 1, 2)
    interval_level: float = 0.9
    bootstrap_block: int = 21
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 0

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


PROTOCOL = Protocol()
