"""Forecasters behind one interface: fit(data, split), predict(data, rows, columns).

predict returns cumulative log returns, shape (samples, horizons). Everything is fitted on
split.train; split.val only picks the ridge penalty and stops LSTM training.
"""
from dataclasses import dataclass

import numpy as np
from causal import Scaler
from features import Panel, build_features, complete_windows, future_returns, horizon_scale, log_returns, take_windows
from protocol import Protocol


@dataclass
class Data:
    panel: Panel
    protocol: Protocol

    def __post_init__(self):
        p = self.protocol
        self.features, vol = build_features(self.panel, p.vol_window)
        self.returns = log_returns(self.panel.close)
        self.future = future_returns(self.panel.close, p.horizons)
        self.scale = horizon_scale(vol, p.horizons)
        # The same origins for every model, so all of them are scored on identical rows.
        self.ready = complete_windows(self.features, p.window)
        self.labelled = self.ready & np.isfinite(self.future).all(axis=-1)

    @property
    def first_usable(self):
        return int(np.flatnonzero(self.ready.any(axis=1))[0])

    def samples(self, rows, labelled=True):
        """(row, column) pairs in `rows` that have inputs and, by default, labels."""
        mask = (self.labelled if labelled else self.ready)[rows]
        r, c = np.nonzero(mask)
        return rows[r], c

    def target(self, rows, columns):
        """Future return in units of volatility known at the origin."""
        return self.future[rows, columns] / self.scale[rows, columns]


class Naive:
    """Random walk: the last close is the forecast at every horizon."""
    name = "naive"

    def fit(self, data, split):
        return self

    def predict(self, data, rows, columns):
        return np.zeros((len(rows), data.protocol.horizons))


class Drift:
    """Random walk plus the symbol's mean daily return over all history up to the origin."""
    name = "drift"

    def fit(self, data, split):
        return self

    def predict(self, data, rows, columns):
        seen = np.isfinite(data.returns)
        mean = np.cumsum(np.where(seen, data.returns, 0), axis=0) / np.maximum(np.cumsum(seen, axis=0), 1)
        return mean[rows, columns][:, None] * np.arange(1, data.protocol.horizons + 1)


class Autoregression:
    """Per-symbol AR(p) on daily returns, one least-squares fit per horizon."""
    name = "ar"

    def _design(self, data, rows, column):
        lags = [data.returns[rows - k, column] for k in range(data.protocol.ar_lags)]
        return np.column_stack([np.ones(len(rows)), *lags])

    def fit(self, data, split):
        rows, columns = data.samples(split.train)
        self.coef = {}
        for column in np.unique(columns):
            mine = rows[columns == column]
            self.coef[column] = np.linalg.lstsq(
                self._design(data, mine, column), data.future[mine, column], rcond=None)[0]
        return self

    def predict(self, data, rows, columns):
        out = np.empty((len(rows), data.protocol.horizons))
        for column in np.unique(columns):
            mine = columns == column
            out[mine] = self._design(data, rows[mine], column) @ self.coef[column]
        return out


class Ridge:
    """Pooled linear model on the LSTM's exact inputs: the flattened feature window."""
    name = "ridge"

    def _inputs(self, data, rows, columns):
        x = take_windows(self.scaler.transform(data.features), rows, columns, data.protocol.window)
        return x.reshape(len(x), -1).astype(float)

    def fit(self, data, split):
        self.scaler = Scaler.fit(data.features, split.train[-1], data.protocol.feature_clip)
        rows, columns = data.samples(split.train)
        x, y = self._inputs(data, rows, columns), data.target(rows, columns)
        self.x_mean, self.y_mean = x.mean(axis=0), y.mean(axis=0)
        gram = (x - self.x_mean).T @ (x - self.x_mean)
        cross = (x - self.x_mean).T @ (y - self.y_mean)
        val_rows, val_columns = data.samples(split.val)
        x_val, y_val = self._inputs(data, val_rows, val_columns), data.target(val_rows, val_columns)
        best = np.inf
        for alpha in data.protocol.ridge_alphas:
            coef = np.linalg.solve(gram + alpha * np.eye(len(gram)), cross)
            loss = np.abs((x_val - self.x_mean) @ coef + self.y_mean - y_val).mean()
            if loss < best:
                best, self.coef, self.alpha = loss, coef, alpha
        return self

    def predict(self, data, rows, columns):
        scaled = (self._inputs(data, rows, columns) - self.x_mean) @ self.coef + self.y_mean
        return scaled * data.scale[rows, columns]


class LSTMEnsemble:
    """Mean forecast of small LSTMs that differ only in seed."""
    name = "lstm"

    def fit(self, data, split):
        import lstm  # TensorFlow loads only when an LSTM is needed.

        p = data.protocol
        self.scaler = Scaler.fit(data.features, split.train[-1], p.feature_clip)
        scaled = self.scaler.transform(data.features)
        parts = []
        for rows in (split.train, split.val):
            r, c = data.samples(rows)
            parts += [take_windows(scaled, r, c, p.window), data.target(r, c).astype(np.float32)]
        self.members, self.epochs = [], []
        for seed in p.lstm_seeds:
            model, epochs = lstm.train(*parts, protocol=p, seed=seed)
            self.members.append(model)
            self.epochs.append(epochs)
        return self

    def predict_members(self, data, rows, columns):
        """(seeds, samples, horizons), for reporting the spread between seeds."""
        x = take_windows(self.scaler.transform(data.features), rows, columns, data.protocol.window)
        return np.stack([m.predict(x, batch_size=4096, verbose=0) for m in self.members]) \
            * data.scale[rows, columns]

    def predict(self, data, rows, columns):
        return self.predict_members(data, rows, columns).mean(axis=0)


BASELINES = (Naive, Drift, Autoregression, Ridge)


def interval_quantiles(data, rows, columns, predicted):
    """Split-conformal half-widths per horizon, in units of volatility at the origin."""
    errors = np.sort(np.abs(data.future[rows, columns] - predicted) / data.scale[rows, columns], axis=0)
    rank = int(np.ceil((len(errors) + 1) * data.protocol.interval_level)) - 1
    return errors[min(rank, len(errors) - 1)]
