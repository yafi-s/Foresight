"""Forecast API. Training never runs here: see train.py.

    python main.py       # http://127.0.0.1:8000, docs at /docs
"""
import logging
import threading
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

import numpy as np
import uvicorn
from bundle import SERVING, Bundle, BundleError
from causal import estimated_weekday_dates
from database import open_engine
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from forecasters import Data
from protocol import PROTOCOL
from store import PriceStore, log_forecast, scored_forecasts
from yahoo import ProviderError

log = logging.getLogger("foresight")
DISCLAIMER = "Educational project. Not financial advice."
RECENT_SESSIONS = 60


@asynccontextmanager
async def lifespan(app):
    app.state.engine = open_engine()
    app.state.store = PriceStore(app.state.engine)
    app.state.inference = threading.Lock()
    app.state.bundle = None
    try:
        app.state.bundle = Bundle(SERVING, PROTOCOL)
    except BundleError as error:
        app.state.bundle_error = str(error)
        log.error("Forecasts are disabled: %s", error)
    yield
    app.state.engine.dispose()


app = FastAPI(title="Foresight", version="2.0.0", lifespan=lifespan,
              description=f"1 to 5 day LSTM forecasts with their measured skill. {DISCLAIMER}")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["GET"])

Symbol = Annotated[str, Path(pattern=r"^[A-Za-z]{1,5}$", description="A symbol listed by /api/symbols")]


def ready_bundle(request):
    if request.app.state.bundle is None:
        raise HTTPException(503, request.app.state.bundle_error)
    return request.app.state.bundle


def known(symbol, bundle):
    symbol = symbol.upper()
    if symbol not in bundle.protocol.symbols:
        raise HTTPException(404, f"{symbol} was not part of the evaluation, so its forecast skill is unknown. "
                                 f"Available: {', '.join(bundle.protocol.symbols)}")
    return symbol


def load_panel(request, symbol):
    try:
        return request.app.state.store.panel(symbol)
    except ProviderError as error:
        log.warning("%s: %s", symbol, error)
        raise HTTPException(503, "The price provider is unavailable and nothing is cached. Try again shortly.") \
            from error


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "modelLoaded": request.app.state.bundle is not None}


@app.get("/api/symbols")
def symbols(request: Request):
    return {"symbols": sorted(ready_bundle(request).protocol.symbols)}


@app.get("/api/evaluation")
def evaluation(request: Request):
    """Pooled walk-forward results for every model and horizon."""
    result = ready_bundle(request).evaluation
    return {"verdict": result["verdict"], "primaryHorizon": result["protocol"]["primary_horizon"],
            "testPeriod": [result["folds"][0]["test"][0], result["folds"][-1]["test"][1]],
            "pooled": {name: rows for name, rows in result["pooled"].items() if "_seed" not in name}}


@app.get("/api/predict/{symbol}")
def predict(symbol: Symbol, request: Request):
    """Forecast the next five closes, next to the naive forecast and the model's measured skill."""
    bundle = ready_bundle(request)
    symbol = known(symbol, bundle)
    panel, stale = load_panel(request, symbol)
    data = Data(panel, bundle.protocol)
    priced = np.flatnonzero(np.isfinite(panel.close[:, 0]))
    last = priced[-1]
    if not data.ready[last, 0]:
        raise HTTPException(503, "The provider's recent price history is too short or has a missing session, "
                                 "so no forecast can be made")
    row, column = np.array([last]), np.array([0])
    with request.app.state.inference:
        log_returns = bundle.forecaster.predict(data, row, column)[0]
    half = bundle.half_widths * data.scale[last, 0]
    origin, close = str(panel.dates[last]), float(panel.close[last, 0])
    log_forecast(request.app.state.engine, symbol, origin, bundle.id, log_returns)

    age = (date.fromisoformat(origin) - bundle.trained_through).days
    warnings = []
    if last < len(panel.dates) - 1:
        warnings.append(f"The provider lists {panel.dates[-1]} without prices. "
                        f"This forecast starts from {origin}, the last complete session.")
    if stale:
        warnings.append("The price provider is unavailable. This forecast uses cached prices.")
    if age > bundle.longest_evaluated_age:
        warnings.append(f"The model is {age} days old. Skill was only measured up to "
                        f"{bundle.longest_evaluated_age} days after training.")
    result = bundle.evaluation
    primary = str(bundle.protocol.primary_horizon)
    return {
        "symbol": symbol,
        "origin": origin,
        "lastClose": close,
        "forecast": [
            {"horizon": h + 1, "estimatedDate": day, "price": float(close * np.exp(log_returns[h])),
             "low": float(close * np.exp(log_returns[h] - half[h])),
             "high": float(close * np.exp(log_returns[h] + half[h])), "naive": close}
            for h, day in enumerate(estimated_weekday_dates(origin, bundle.protocol.horizons))],
        "intervalLevel": bundle.protocol.interval_level,
        "skill": {
            "verdict": result["verdict"],
            "meaning": "1 - error / error of repeating the last close. Zero or less means no better than naive.",
            "pooled": [{"horizon": int(h), **m["skill"]} for h, m in result["pooled"]["lstm"].items()],
            "symbol": result["lstm_skill_by_symbol"][symbol],
            "pooledCoverage": result["pooled"]["lstm"][primary]["coverage"],
        },
        "model": {"id": bundle.id, "trainedThrough": str(bundle.trained_through), "ageDays": age},
        "recent": [{"date": str(d), "close": float(c)}
                   for d, c in zip(panel.dates[priced][-RECENT_SESSIONS:], panel.close[priced][-RECENT_SESSIONS:, 0])],
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/history/{symbol}")
def history(symbol: Symbol, request: Request):
    """Forecasts this server has made, scored against the sessions that followed."""
    symbol = known(symbol, ready_bundle(request))
    panel, _ = load_panel(request, symbol)
    rows = scored_forecasts(request.app.state.engine, symbol, panel)
    done = [r for r in rows if r["actual"] is not None]
    summary = None
    if done:
        model = np.mean([abs(np.log(r["forecast"] / r["actual"])) for r in done])
        naive = np.mean([abs(np.log(r["originClose"] / r["actual"])) for r in done])
        summary = {"scored": len(done), "skill": float(1 - model / naive) if naive > 0 else None}
    return {"symbol": symbol, "forecasts": rows, "summary": summary}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=8000)
