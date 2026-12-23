import causal
import numpy as np
import pytest
import scoring
import synthetic
from evaluate import evaluate, folds, pooled_metrics
from features import build_features, future_returns, panel_from_rows
from forecasters import Autoregression, Data, Ridge
from protocol import PROTOCOL


def test_protocol_is_frozen():
    """Changing the protocol invalidates the committed results. Re-run them, then update this."""
    assert PROTOCOL.digest() == "97bd8f9f690fc667ea1acc0f21ff4fb24f8991abb4f621e2b751941497732240"


def test_labels_never_reach_the_next_segment(small_data):
    p = small_data.protocol
    for split in folds(small_data):
        assert split.train[-1] + p.horizons + p.embargo < split.val[0]
        assert split.val[-1] + p.horizons + p.embargo < split.test[0]
        # Tight: the purge drops exactly the rows it must.
        assert split.train[-1] + p.horizons + p.embargo == split.val[0] - 1
        assert split.val[-1] + p.horizons + p.embargo == split.test[0] - 1


def test_folds_expand_and_test_years_do_not_overlap(small_data):
    first, second = folds(small_data)
    assert first.train[0] == second.train[0] and first.train[-1] < second.train[-1]
    assert not set(first.test) & set(second.test)


def test_serving_split_uses_every_label(small_data):
    p = small_data.protocol
    rows = len(small_data.panel.dates)
    split = causal.final_split(rows, horizons=p.horizons, val_days=p.val_days, embargo=p.embargo)
    assert split.val[-1] + p.horizons == rows - 1


def test_too_little_history_is_an_error():
    with pytest.raises(ValueError, match="validation"):
        causal.split_before(50, np.arange(50, 60), "x", horizons=5, val_days=60, embargo=5)
    with pytest.raises(ValueError, match="purge"):
        causal.split_before(70, np.arange(70, 80), "x", horizons=5, val_days=60, embargo=5)


def test_gaps_keep_labels_on_the_original_time_axis():
    """A missing session must not let day t+6 stand in for day t+5."""
    days = np.arange("2020-01-01", "2020-04-10", dtype="datetime64[D]").astype(str)
    bar = {d: (d, *[100.0 + i] * 4, 1000.0) for i, d in enumerate(days)}
    gappy = [bar[d] for i, d in enumerate(days) if i != 80]
    panel = panel_from_rows({"FULL": list(bar.values()), "GAP": gappy})
    future = future_returns(panel.close, 5)
    assert np.isnan(future[75, 1, 4]) and np.isfinite(future[75, 0, 4])
    assert future[76, 1, 4] == pytest.approx(np.log(181 / 176))
    features, _ = build_features(panel, 20)
    assert np.isnan(features[80, 1]).all() and np.isfinite(features[79, 1]).all()


def test_unordered_dates_and_nonpositive_prices():
    panel = synthetic.panel(start="2020-01-01", end="2020-03-01", symbols=1)
    with pytest.raises(ValueError, match="increasing"):
        type(panel)(panel.dates[::-1], panel.symbols, panel.open, panel.high, panel.low, panel.close, panel.volume)
    close = panel.close.copy()
    close[3] = 0
    fixed = type(panel)(panel.dates, panel.symbols, panel.open, panel.high, panel.low, close, panel.volume)
    assert np.isnan(fixed.close[3])


def test_linear_baselines_recover_a_planted_signal():
    """phi = 0.2 allows 2.0% skill at one day. A pipeline that cannot see it proves nothing by a null."""
    from dataclasses import replace
    p = replace(PROTOCOL, start="2014-01-01", end="2019-12-31", test_years=(2018, 2019), window=10)
    panel = synthetic.panel("ar", start=p.start, end=p.end, symbols=8)
    data = Data(panel, p)
    for model in (Autoregression, Ridge):
        errors, naive = 0.0, 0.0
        for split in folds(data):
            rows, columns = data.samples(split.test)
            actual = data.future[rows, columns][:, 0]
            errors += np.abs(actual - model().fit(data, split).predict(data, rows, columns)[:, 0]).sum()
            naive += np.abs(actual).sum()
        assert 0.01 < 1 - errors / naive < 0.03, model.name


def test_daily_sums_reproduce_the_metrics(small_panel, small):
    daily, by_symbol, fold_log, symbols = evaluate(small_panel, small, log=lambda _: None)
    metrics = pooled_metrics(daily, small)
    assert metrics["naive"]["1"]["skill"]["value"] == 0
    assert 0.8 < metrics["naive"]["1"]["coverage"]["value"] < 0.97
    assert metrics["lstm"]["1"]["n_forecasts"] == sum(f["test_forecasts"] for f in fold_log)
    # The per-symbol file adds up to the pooled one.
    pooled = sum(row[3] for row in daily if row[1:3] == ("lstm", 1))
    assert sum(row[3] for row in by_symbol if row[1:3] == ("lstm", 1)) == pytest.approx(pooled)
    assert set(symbols) == set(small_panel.symbols)


def test_bootstrap_resamples_contiguous_dates():
    index = scoring.block_indices(100, 21, 50, seed=0)
    assert index.shape == (50, 100)
    assert np.all(np.diff(index[:, :21], axis=1) % 100 == 1)


def test_verdict_needs_the_whole_interval():
    assert scoring.verdict({"low": 0.001, "high": 0.02}) == "better than naive"
    assert scoring.verdict({"low": -0.001, "high": 0.02}) == "not distinguishable from naive"
    assert scoring.verdict({"low": -0.02, "high": -0.001}) == "worse than naive"
