"""Synthetic panels: offline fixtures for tests, and controls for the evaluation itself.

A null result is only informative if the pipeline can find a signal that exists. `ar`
plants a weak one with a known best achievable skill; `null` is a pure random walk.
"""
import numpy as np
from features import Panel

AR_COEFFICIENT = 0.2


def panel(kind="null", start="2011-01-03", end="2026-11-30", symbols=16, seed=7, daily_vol=0.015):
    rng = np.random.default_rng(seed)
    dates = np.arange(start, np.datetime64(end) + 1, dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)]
    shape = (len(dates), symbols)
    returns = rng.normal(0, daily_vol, shape)
    if kind == "ar":
        for t in range(1, len(dates)):
            returns[t] += AR_COEFFICIENT * returns[t - 1]
    elif kind != "null":
        raise ValueError(f"Unknown synthetic panel: {kind}")
    close = 100 * np.exp(np.cumsum(returns, axis=0))
    open_ = close * np.exp(rng.normal(0, daily_vol / 2, shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, daily_vol / 3, shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, daily_vol / 3, shape)))
    volume = np.round(np.exp(rng.normal(14, 0.3, shape)))
    return Panel(dates, tuple(f"SYN{i:02d}" for i in range(symbols)), open_, high, low, close, volume)


def best_one_day_skill():
    """Skill of the true conditional mean over naive at h=1: 1 - sqrt(1 - phi^2)."""
    return 1 - np.sqrt(1 - AR_COEFFICIENT ** 2)
