"""Change the future and check that no forecast made before it moves."""
from dataclasses import replace

import forecasters
import numpy as np
import pytest
from evaluate import folds, run_fold
from features import Panel, build_features
from forecasters import BASELINES, Data, LSTMEnsemble, Ridge

FIELDS = ("open", "high", "low", "close", "volume")


def rewrite_future(panel, last_known_row, seed=1):
    """Same panel through last_known_row, unrelated prices and volumes afterwards."""
    rng = np.random.default_rng(seed)
    rows = len(panel.dates) - last_known_row - 1
    noise = np.exp(np.cumsum(rng.normal(0.02, 0.2, (rows, len(panel.symbols))), axis=0))
    changed = {}
    for field in FIELDS:
        values = getattr(panel, field).copy()
        values[last_known_row + 1:] = values[last_known_row] * noise
        changed[field] = values
    changed["high"][last_known_row + 1:] *= 1.05
    changed["low"][last_known_row + 1:] *= 0.95
    return Panel(panel.dates, panel.symbols, **changed)


def forecasts_up_to(panel, protocol, fold, last_row, models):
    data = Data(panel, protocol)
    split = list(folds(data))[fold]
    predicted, widths, _ = run_fold(data, split, models)
    # Ask for inputs only: whether an origin has labels is itself information about the future.
    fitted_rows, _ = data.samples(split.test)
    return {name: (p[fitted_rows <= last_row], widths[name], p[fitted_rows > last_row])
            for name, p in predicted.items()}


@pytest.mark.parametrize("fold", [0, 1])
@pytest.mark.parametrize("where", ["first test day", "mid-year"])
def test_future_prices_cannot_change_a_past_forecast(small_panel, small, fold, where):
    split = list(folds(Data(small_panel, small)))[fold]
    cut = split.test[0] if where == "first test day" else split.test[len(split.test) // 2]
    models = (*BASELINES, LSTMEnsemble)
    before = forecasts_up_to(small_panel, small, fold, cut, models)
    after = forecasts_up_to(rewrite_future(small_panel, cut), small, fold, cut, models)
    for name in before:
        assert len(before[name][0]) > 0
        # Bitwise: scalers, fitted weights, early stopping and intervals are all unchanged.
        np.testing.assert_array_equal(before[name][0], after[name][0], err_msg=name)
        np.testing.assert_array_equal(before[name][1], after[name][1], err_msg=name)
        if name != "naive":
            assert not np.array_equal(before[name][2], after[name][2]), f"{name} ignores its inputs"


def leak_next_close(panel, vol_window):
    features, vol = build_features(panel, vol_window)
    features[:-1, :, 0] = np.log(panel.close[1:] / panel.close[:-1]) / vol[:-1]
    return features, vol


def leak_through_scaling(panel, vol_window):
    features, vol = build_features(panel, vol_window)
    return features - np.nanmean(features, axis=0), vol


@pytest.mark.parametrize("leak", [leak_next_close, leak_through_scaling])
def test_the_leakage_check_catches_real_leaks(small_panel, small, monkeypatch, leak):
    """The two faults of the original trainer, reintroduced: a future close and full-data scaling."""
    monkeypatch.setattr(forecasters, "build_features", leak)
    split = list(folds(Data(small_panel, small)))[0]
    cut = split.test[len(split.test) // 2]
    before = forecasts_up_to(small_panel, small, 0, cut, (Ridge,))["ridge"][0]
    after = forecasts_up_to(rewrite_future(small_panel, cut), small, 0, cut, (Ridge,))["ridge"][0]
    assert not np.array_equal(before, after)


def test_a_later_split_adjustment_cannot_change_features(small_panel):
    """Vendors divide all earlier prices after a split, so price levels would encode the future."""
    rescaled = replace(small_panel, volume=small_panel.volume * 10,
                       **{f: getattr(small_panel, f) / 10 for f in ("open", "high", "low", "close")})
    np.testing.assert_allclose(build_features(rescaled, 20)[0], build_features(small_panel, 20)[0], atol=1e-8)
