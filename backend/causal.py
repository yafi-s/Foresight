"""Chronological splits with purge and embargo, and transforms fitted on training rows only."""
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


@dataclass(frozen=True)
class Split:
    name: str
    train: np.ndarray  # forecast-origin rows
    val: np.ndarray    # model selection and interval calibration
    test: np.ndarray   # scored once


def _before(first_row, gap):
    """Origins whose last label lands more than the embargo before `first_row`."""
    return np.arange(0, max(0, first_row - gap))


def split_before(first_row, test, name, *, horizons, val_days, embargo, first_usable=0):
    """Train, then validation, then `first_row`.

    An origin t has labels up to t + horizons. It is kept only if
    t + horizons + embargo < the first row of the next segment.
    """
    gap = horizons + embargo
    fit = _before(first_row, gap)
    fit = fit[fit >= first_usable]
    val = fit[-val_days:]
    if len(val) < val_days:
        raise ValueError(f"{name}: not enough history for validation")
    train = _before(val[0], gap)
    train = train[train >= first_usable]
    if not len(train):
        raise ValueError(f"{name}: no training rows left after the purge")
    return Split(name, train, val, test)


def walk_forward(dates, test_years, **kwargs):
    """Expanding-window folds, one per test year."""
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    for year in test_years:
        test = np.flatnonzero(years == year)
        if not len(test):
            raise ValueError(f"No rows in test year {year}")
        yield split_before(test[0], test, str(year), **kwargs)


def final_split(rows, **kwargs):
    """The split used for the served model: same rules, with the end of data as the boundary.

    There is no later segment to protect, so labels may run up to the last row.
    """
    kwargs = {**kwargs}
    return split_before(rows + kwargs["embargo"], np.array([], dtype=int), "serving", **kwargs)


@dataclass
class Scaler:
    """Standardise and clip. Plain numbers, so it is stored as JSON and not as a pickle."""
    mean: np.ndarray
    std: np.ndarray
    clip: float

    @classmethod
    def fit(cls, features, last_train_row, clip):
        seen = features[:last_train_row + 1].reshape(-1, features.shape[-1])
        seen = seen[np.isfinite(seen).all(axis=1)]
        return cls(seen.mean(axis=0), np.maximum(seen.std(axis=0), 1e-8), clip)

    def transform(self, features):
        return np.clip((features - self.mean) / self.std, -self.clip, self.clip)

    def to_json(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "clip": self.clip}

    @classmethod
    def from_json(cls, data):
        return cls(np.array(data["mean"]), np.array(data["std"]), data["clip"])


def estimated_weekday_dates(origin_date, horizons):
    """Weekdays after the origin. Exchange holidays are not modelled."""
    current = datetime.fromisoformat(str(origin_date)[:10]).date()
    dates = []
    while len(dates) < horizons:
        current += timedelta(days=1)
        if current.weekday() < 5:
            dates.append(current.isoformat())
    return dates
