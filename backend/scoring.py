"""Error relative to naive, direction, coverage, and block-bootstrap intervals."""
import numpy as np


def daily_table(data, split, forecasts, half_widths):
    """Cross-sectional sums per (date, model, horizon) on the split's test origins.

    Errors are divided by the symbol's mean absolute one-day return over the training rows
    (the MASE denominator), so a volatile symbol does not dominate the pooled score.
    Only sums are kept. They are enough to recompute every pooled metric and interval
    without redistributing prices.
    """
    rows, columns = data.samples(split.test)
    actual = data.future[rows, columns]
    training = data.returns[:split.train[-1] + 1]
    unit = np.nanmean(np.abs(training), axis=0)[columns][:, None]
    out = {}
    for name, predicted in forecasts.items():
        moved = (actual != 0) & (predicted != 0)
        half = half_widths[name] * data.scale[rows, columns]
        price_error = np.abs(np.exp(predicted) - np.exp(actual)) / np.exp(actual)
        out[name] = {
            "scaled_error": np.abs(actual - predicted) / unit,
            "price_ape": price_error * 100,
            "hits": moved & (np.sign(actual) == np.sign(predicted)),
            "directional": moved,
            "ups": moved & (actual > 0),
            "covered": np.abs(actual - predicted) <= half,
            "width": 2 * half / unit,
            "n": np.ones_like(actual),
        }
    return rows, columns, out


METRICS = ("scaled_error", "price_ape", "hits", "directional", "ups", "covered", "width", "n")


def block_indices(length, block, resamples, seed):
    """Circular moving-block bootstrap of dates.

    Whole dates are resampled, so correlation between symbols is preserved, and blocks
    preserve the overlap between multi-day labels.
    """
    rng = np.random.default_rng(seed)
    block = min(block, length)
    starts = rng.integers(0, length, size=(resamples, int(np.ceil(length / block))))
    index = (starts[..., None] + np.arange(block)) % length
    return index.reshape(resamples, -1)[:, :length]


def ratio_interval(numerator, denominator, index, level=0.95):
    """Point estimate and percentile interval of sum(numerator) / sum(denominator)."""
    tail = (1 - level) / 2 * 100
    samples = numerator[index].sum(axis=1) / denominator[index].sum(axis=1)
    low, high = np.percentile(samples, [tail, 100 - tail])
    return {"value": float(numerator.sum() / denominator.sum()), "low": float(low), "high": float(high)}


def summarise(model, naive, index):
    """Metrics for one model and horizon from per-date sums; `naive` is the same rows for naive."""
    result = {
        "n_forecasts": int(model["n"].sum()),
        "n_dates": int(len(model["n"])),
        "mase": float(model["scaled_error"].sum() / model["n"].sum()),
        "price_mape": float(model["price_ape"].sum() / model["n"].sum()),
        # 1 - MASE / MASE_naive. Positive means a smaller error than repeating the last close.
        "skill": ratio_interval(naive["scaled_error"] - model["scaled_error"], naive["scaled_error"], index),
        "coverage": ratio_interval(model["covered"], model["n"], index),
        "width": float(model["width"].sum() / model["n"].sum()),
    }
    if model["directional"].sum():
        result["direction"] = ratio_interval(model["hits"], model["directional"], index)
        # "Always up" on the same rows is the bar for direction, not 50%.
        result["always_up"] = float(model["ups"].sum() / model["directional"].sum())
        result["direction_minus_always_up"] = ratio_interval(
            model["hits"] - model["ups"], model["directional"], index)
    return result


def verdict(skill):
    if skill["low"] > 0:
        return "better than naive"
    if skill["high"] < 0:
        return "worse than naive"
    return "not distinguishable from naive"
