"""Price panels, features and targets. Pure NumPy: no network, database or TensorFlow.

Arrays are (dates, symbols). Row t of every feature uses rows <= t only. No feature carries
a price *level*: vendors rescale old prices after a split, so a level encodes the future.
"""
from dataclasses import dataclass

import numpy as np

FEATURES = ("return", "open_to_close", "high_low_range", "momentum_5", "momentum_20",
            "bollinger_z", "volume_ratio", "volatility_ratio")


@dataclass
class Panel:
    dates: np.ndarray  # datetime64[D], strictly increasing
    symbols: tuple
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __post_init__(self):
        shape = (len(self.dates), len(self.symbols))
        if np.any(np.diff(self.dates) <= np.timedelta64(0, "D")):
            raise ValueError("Panel dates must be strictly increasing")
        for name in ("open", "high", "low", "close", "volume"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != shape:
                raise ValueError(f"{name} does not match dates and symbols")
            # Zero and negative values are missing data, never a price.
            setattr(self, name, np.where(values > 0, values, np.nan))

    def head(self, rows: int) -> "Panel":
        return Panel(self.dates[:rows], self.symbols, *(getattr(self, n)[:rows] for n in
                     ("open", "high", "low", "close", "volume")))


def panel_from_rows(rows_by_symbol: dict) -> Panel:
    """Align {symbol: [(date, o, h, l, c, v), ...]} on the union of dates; gaps stay NaN."""
    symbols = tuple(rows_by_symbol)
    dates = sorted({row[0] for rows in rows_by_symbol.values() for row in rows})
    position = {date: i for i, date in enumerate(dates)}
    cube = np.full((5, len(dates), len(symbols)), np.nan)
    for n, symbol in enumerate(symbols):
        for date, *values in rows_by_symbol[symbol]:
            cube[:, position[date], n] = [np.nan if v is None else v for v in values]
    return Panel(np.array(dates, dtype="datetime64[D]"), symbols, *cube)


def _trailing(values, size, reduce):
    """reduce() over the `size` rows ending at each row; NaN until enough rows exist."""
    out = np.full(values.shape, np.nan)
    if len(values) >= size:
        out[size - 1:] = reduce(np.lib.stride_tricks.sliding_window_view(values, size, axis=0), axis=-1)
    return out


def _lagged_log_ratio(values, lag):
    out = np.full(values.shape, np.nan)
    out[lag:] = np.log(values[lag:] / values[:-lag])
    return out


def log_returns(close):
    return _lagged_log_ratio(close, 1)


def trailing_volatility(close, size):
    return np.maximum(_trailing(log_returns(close), size, np.std), 1e-4)


def build_features(panel: Panel, vol_window: int):
    """Return (features[T, N, F], volatility[T, N])."""
    close = panel.close
    vol = trailing_volatility(close, vol_window)
    with np.errstate(divide="ignore", invalid="ignore"):
        band = _trailing(close, vol_window, np.std)
        columns = {
            "return": log_returns(close) / vol,
            "open_to_close": np.log(close / panel.open) / vol,
            "high_low_range": np.log(panel.high / panel.low) / vol,
            "momentum_5": _lagged_log_ratio(close, 5) / (vol * np.sqrt(5)),
            "momentum_20": _lagged_log_ratio(close, 20) / (vol * np.sqrt(20)),
            "bollinger_z": (close - _trailing(close, vol_window, np.mean)) / np.where(band > 0, band, np.nan),
            "volume_ratio": np.log(panel.volume / _trailing(panel.volume, vol_window, np.mean)),
            "volatility_ratio": np.log(np.maximum(_trailing(log_returns(close), 5, np.std), 1e-4) / vol),
        }
    return np.stack([columns[name] for name in FEATURES], axis=-1), vol


def future_returns(close, horizons):
    """Cumulative log return from t to t+h on the original time axis: (T, N, H)."""
    out = np.full(close.shape + (horizons,), np.nan)
    for h in range(1, horizons + 1):
        out[:-h, :, h - 1] = np.log(close[h:] / close[:-h])
    return out


def horizon_scale(vol, horizons):
    """Volatility known at t, scaled to each horizon. Models predict returns in this unit."""
    return vol[..., None] * np.sqrt(np.arange(1, horizons + 1))


def complete_windows(features, window):
    """True where every feature in the `window` rows ending at t is finite."""
    ok = np.isfinite(features).all(axis=-1)
    out = np.zeros(ok.shape, dtype=bool)
    if len(ok) >= window:
        out[window - 1:] = np.lib.stride_tricks.sliding_window_view(ok, window, axis=0).all(axis=-1)
    return out


def take_windows(features, rows, columns, window):
    """Stack (samples, window, F) input windows ending at the given rows."""
    offsets = np.arange(-window + 1, 1)
    return features[rows[:, None] + offsets, columns[:, None]].astype(np.float32)
