"""The API end to end: a real (tiny) trained bundle, a real SQLite file, a fake price provider."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import bundle as bundles
import main
import numpy as np
import pytest
import scoring
import store
from evaluate import evaluate, folds, pooled_metrics
from fastapi.testclient import TestClient
from features import Panel
from forecasters import Data, LSTMEnsemble
from train import fit_serving_model
from yahoo import ProviderError


@pytest.fixture(scope="module")
def trained(tmp_path_factory, small_panel, small):
    """Evaluate, train and save exactly as the command-line tools do."""
    from dataclasses import replace
    p = replace(small, symbols=("AAA", "BBB", "CCC"), lstm_epochs=1)
    panel = Panel(small_panel.dates, p.symbols, *(getattr(small_panel, f) for f in
                  ("open", "high", "low", "close", "volume")))
    root = tmp_path_factory.mktemp("bundle")
    daily, _, fold_log, symbols = evaluate(panel, p, log=lambda _: None)
    pooled = pooled_metrics(daily, p)
    (root / "results.json").write_text(json.dumps({
        "protocol": {"primary_horizon": 1}, "protocol_sha256": p.digest(), "folds": fold_log, "pooled": pooled,
        "verdict": scoring.verdict(pooled["lstm"]["1"]["skill"]), "lstm_skill_by_symbol": symbols}))
    model, half_widths, through = fit_serving_model(panel, p)
    bundles.write_bundle(root / "serving", model, half_widths, through, p, root / "results.json")
    return root, p, panel


class Provider:
    """Serves the synthetic panel and counts downloads."""

    def __init__(self, panel):
        self.panel, self.calls, self.fail, self.scale, self.missing = panel, 0, False, 1.0, ()

    def __call__(self, symbol, start, end):
        self.calls += 1
        if self.fail:
            raise ProviderError("secret upstream detail")
        n, p = self.panel.symbols.index(symbol), self.panel
        rows = [(str(d), *(float(getattr(p, f)[i, n] * self.scale) for f in ("open", "high", "low", "close")),
                 float(p.volume[i, n] / self.scale)) for i, d in enumerate(p.dates)]
        return [(row[0], *[None] * 5) if i - len(rows) in self.missing else row for i, row in enumerate(rows)]


@pytest.fixture
def api(trained, tmp_path, monkeypatch):
    root, p, panel = trained
    monkeypatch.setenv("FORESIGHT_DB", str(tmp_path / "test.db"))
    monkeypatch.setattr(main, "Bundle", lambda *_: bundles.Bundle(root / "serving", p, root / "results.json"))
    provider = Provider(panel)
    with TestClient(main.app) as client:
        now = [datetime(2019, 1, 2, 12, tzinfo=timezone.utc)]
        client.app.state.store = store.PriceStore(client.app.state.engine, provider, lambda: now[0])
        client.provider, client.now = provider, now
        yield client


def test_forecast_comes_with_its_measured_skill(api, trained):
    root, _, panel = trained
    body = api.get("/api/predict/bbb").json()
    recorded = json.loads((root / "results.json").read_text())
    assert body["symbol"] == "BBB" and body["origin"] == str(panel.dates[-1])
    assert [f["horizon"] for f in body["forecast"]] == [1, 2, 3, 4, 5]
    assert all(f["low"] < f["price"] < f["high"] and f["naive"] == body["lastClose"] for f in body["forecast"])
    assert body["skill"]["symbol"] == recorded["lstm_skill_by_symbol"]["BBB"]
    assert body["skill"]["pooled"][0]["value"] == recorded["pooled"]["lstm"]["1"]["skill"]["value"]
    assert body["skill"]["verdict"] == recorded["verdict"]
    assert "Not financial advice" in body["disclaimer"]


def test_served_forecast_equals_the_offline_forecast(api, trained):
    """No train/serve skew: one symbol through the API equals the full panel in batch."""
    root, p, panel = trained
    model = bundles.Bundle(root / "serving", p, root / "results.json").forecaster
    offline = model.predict(Data(panel, p), np.array([len(panel.dates) - 1]), np.array([2]))[0]
    served = [f["price"] for f in api.get("/api/predict/CCC").json()["forecast"]]
    np.testing.assert_allclose(served, panel.close[-1, 2] * np.exp(offline), rtol=1e-6)


def test_saved_model_equals_the_trained_model(trained, tmp_path):
    root, p, panel = trained
    data = Data(panel, p)
    split = list(folds(data))[0]
    model = LSTMEnsemble().fit(data, split)
    (tmp_path / "results.json").write_text((root / "results.json").read_text())
    bundles.write_bundle(tmp_path / "s", model, np.ones(5), "2018-01-01", p, tmp_path / "results.json")
    loaded = bundles.Bundle(tmp_path / "s", p, tmp_path / "results.json").forecaster
    rows = data.samples(split.test)
    np.testing.assert_allclose(loaded.predict(data, *rows), model.predict(data, *rows), rtol=1e-6)


@pytest.mark.parametrize("symbol,status", [
    ("ZZZ", 404), ("TOOLONG", 422), ("..", 404), ("..%2F..%2Fetc", 404), ("A'--", 422), ("%00", 422)])
def test_unknown_and_malformed_symbols_never_reach_the_provider(api, symbol, status):
    assert api.get(f"/api/predict/{symbol}").status_code == status
    assert api.provider.calls == 0


def test_restart_keeps_the_forecast_log(api):
    """The old startup dropped every table."""
    api.get("/api/predict/AAA")
    with TestClient(main.app) as restarted:
        with restarted.app.state.engine.connect() as db:
            assert db.exec_driver_sql("select count(*) from forecast").scalar() == 5
            assert db.exec_driver_sql("select count(*) from bar").scalar() > 0


def test_repeated_requests_log_one_forecast(api):
    for _ in range(3):
        assert api.get("/api/predict/AAA").status_code == 200
    assert len(api.get("/api/history/AAA").json()["forecasts"]) == 5
    assert api.provider.calls == 1


def test_history_scores_forecasts_after_the_sessions_happen(api, trained):
    """The old endpoint failed with a 500 as soon as one forecast existed."""
    _, p, panel = trained
    api.provider.panel = panel.head(len(panel.dates) - 3)
    api.get("/api/predict/AAA")
    pending = api.get("/api/history/AAA").json()
    assert pending["summary"] is None and all(f["actual"] is None for f in pending["forecasts"])
    # Three more sessions arrive, and the vendor halves all prices for a split.
    api.provider.panel, api.provider.scale = panel, 0.5
    api.now[0] += timedelta(hours=2)
    body = api.get("/api/history/AAA").json()
    assert [f["actual"] is not None for f in body["forecasts"]] == [True, True, True, False, False]
    assert body["summary"]["scored"] == 3
    first = body["forecasts"][0]
    assert first["actual"] == pytest.approx(panel.close[-3, 0] / 2)
    assert abs(first["forecast"] / first["originClose"] - 1) < 0.2


def test_many_requests_do_not_exhaust_connections(api):
    """The old dependency never closed its session. The pool holds 15 connections."""
    with ThreadPoolExecutor(16) as pool:
        codes = list(pool.map(lambda i: api.get(f"/api/{'predict' if i % 2 else 'history'}/AAA").status_code,
                              range(60)))
    assert codes == [200] * 60
    assert api.provider.calls == 1
    assert api.app.state.engine.pool.checkedout() == 0


def test_a_missing_latest_session_moves_the_origin_back_and_says_so(api, trained):
    _, _, panel = trained
    api.provider.missing = (-1,)
    body = api.get("/api/predict/AAA").json()
    assert body["origin"] == str(panel.dates[-2])
    assert str(panel.dates[-1]) in body["warnings"][0]
    assert body["recent"][-1]["date"] == body["origin"]
    first = api.get("/api/history/AAA").json()["forecasts"][0]
    assert first["actual"] is None


def test_a_missing_session_inside_the_window_is_not_bridged(api):
    api.provider.missing = (-3,)
    assert api.get("/api/predict/AAA").status_code == 503


def test_provider_failure(api):
    api.provider.fail = True
    response = api.get("/api/predict/AAA")
    assert response.status_code == 503 and "secret" not in response.text
    api.get("/api/predict/AAA")
    assert api.provider.calls == 1, "a failing provider is not retried on every request"
    api.provider.fail = False
    api.now[0] += timedelta(minutes=2)
    assert api.get("/api/predict/AAA").json()["warnings"] == []
    api.provider.fail = True
    api.now[0] += timedelta(hours=2)
    assert "cached prices" in api.get("/api/predict/AAA").json()["warnings"][0]


def test_model_older_than_the_evaluation_covers_is_flagged(api, trained):
    _, _, panel = trained
    shifted = Panel(panel.dates + np.timedelta64(500, "D"), panel.symbols, panel.open, panel.high, panel.low,
                    panel.close, panel.volume)
    api.provider.panel = shifted
    assert "days old" in api.get("/api/predict/AAA").json()["warnings"][0]


def test_concurrent_writers_wait(api):
    engine, barrier = api.app.state.engine, threading.Barrier(8)

    def write(i):
        barrier.wait()
        store.log_forecast(engine, "AAA", "2018-01-02", f"m{i}", [0.0] * 5)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(8)))
    with engine.connect() as db:
        assert db.exec_driver_sql("select count(*) from forecast").scalar() == 40


def test_bundle_rejects_changes(trained, tmp_path):
    import shutil
    from dataclasses import replace
    root, p, _ = trained
    copy = shutil.copytree(root, tmp_path / "copy")
    with pytest.raises(bundles.BundleError, match="different protocol"):
        bundles.Bundle(copy / "serving", replace(p, lstm_units=99), copy / "results.json")
    weights = next((copy / "serving").glob("*.keras"))
    original = weights.read_bytes()
    weights.write_bytes(original + b"x")
    with pytest.raises(bundles.BundleError, match="missing or changed"):
        bundles.Bundle(copy / "serving", p, copy / "results.json")
    weights.write_bytes(original)
    (copy / "results.json").write_text((copy / "results.json").read_text() + " ")
    with pytest.raises(bundles.BundleError, match="different evaluation"):
        bundles.Bundle(copy / "serving", p, copy / "results.json")


def test_missing_bundle_disables_forecasts_only(tmp_path, monkeypatch):
    monkeypatch.setenv("FORESIGHT_DB", str(tmp_path / "test.db"))
    monkeypatch.setattr(main, "SERVING", tmp_path / "nothing")
    with TestClient(main.app) as client:
        assert client.get("/api/health").json() == {"status": "ok", "modelLoaded": False}
        assert client.get("/api/predict/AAPL").status_code == 503
