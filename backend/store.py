"""Price cache and forecast log."""
import logging
import threading
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np
from database import session
from features import panel_from_rows
from models import Bar, Forecast, Refresh
from sqlalchemy import delete
from sqlalchemy.dialects.sqlite import insert
from sqlmodel import select
from yahoo import ProviderError, fetch_daily

log = logging.getLogger(__name__)

HISTORY = timedelta(days=5 * 365)
FRESH_FOR = timedelta(hours=1)
RETRY_AFTER_FAILURE = timedelta(minutes=1)


def utcnow():
    return datetime.now(timezone.utc)


class PriceStore:
    """Bars for one symbol at a time, downloaded at most once per hour.

    A refresh replaces all of a symbol's bars in one transaction. Appending would mix prices
    from before and after a split adjustment.
    """

    def __init__(self, engine, fetch=fetch_daily, clock=utcnow):
        self.engine, self.fetch, self.clock = engine, fetch, clock
        self.locks = defaultdict(threading.Lock)
        self.failed_at = {}

    def _cached(self, symbol):
        with session(self.engine) as db:
            bars = db.exec(select(Bar).where(Bar.symbol == symbol).order_by(Bar.day)).all()
            refresh = db.get(Refresh, symbol)
            rows = [(b.day.isoformat(), b.open, b.high, b.low, b.close, b.volume) for b in bars]
            return rows, refresh.fetched_at if refresh else None

    def _is_fresh(self, fetched_at):
        return fetched_at is not None and self.clock() - fetched_at < FRESH_FOR

    def bars(self, symbol):
        """Return (rows, stale). stale means the provider failed and older bars are served."""
        rows, fetched_at = self._cached(symbol)
        if self._is_fresh(fetched_at):
            return rows, False
        with self.locks[symbol]:  # Concurrent requests share one download.
            rows, fetched_at = self._cached(symbol)
            if self._is_fresh(fetched_at):
                return rows, False
            try:
                fetched = self._download(symbol)
            except ProviderError as error:
                if not rows:
                    raise
                log.warning("Serving cached %s bars: %s", symbol, error)
                return rows, True
            self._replace(symbol, fetched)
            return fetched, False

    def _download(self, symbol):
        failed = self.failed_at.get(symbol)
        if failed and self.clock() - failed < RETRY_AFTER_FAILURE:
            raise ProviderError("The price provider failed moments ago")
        today = self.clock().date()
        try:
            rows = self.fetch(symbol, today - HISTORY, today)
            if not rows:
                raise ProviderError("The price provider returned no completed sessions")
        except ProviderError:
            self.failed_at[symbol] = self.clock()
            raise
        return rows

    def _replace(self, symbol, rows):
        with session(self.engine) as db:
            db.exec(delete(Bar).where(Bar.symbol == symbol))
            db.add_all(Bar(symbol=symbol, day=date.fromisoformat(day), open=o, high=h, low=low, close=c, volume=v)
                       for day, o, h, low, c, v in rows)
            db.merge(Refresh(symbol=symbol, fetched_at=self.clock()))
            db.commit()

    def panel(self, symbol):
        rows, stale = self.bars(symbol)
        return panel_from_rows({symbol: rows}), stale


def log_forecast(engine, symbol, origin, model_id, log_returns):
    rows = [{"symbol": symbol, "origin": date.fromisoformat(str(origin)), "horizon": h + 1,
             "model_id": model_id, "log_return": float(value)} for h, value in enumerate(log_returns)]
    with session(engine) as db:
        db.exec(insert(Forecast).values(rows).on_conflict_do_nothing())
        db.commit()


def scored_forecasts(engine, symbol, panel):
    """Join logged forecasts to the sessions that followed. Unresolved ones have actual=None.

    Horizon h means the h-th session after the origin, so holidays need no calendar.
    """
    with session(engine) as db:
        logged = db.exec(select(Forecast).where(Forecast.symbol == symbol)
                         .order_by(Forecast.origin.desc(), Forecast.horizon)).all()
        logged = [(f.origin.isoformat(), f.horizon, f.model_id, f.log_return) for f in logged]
    position = {str(day): i for i, day in enumerate(panel.dates)}
    close = panel.close[:, 0]
    out = []
    for origin, horizon, model_id, log_return in logged:
        start = position.get(origin)
        if start is None or np.isnan(close[start]):
            continue
        row = {"origin": origin, "horizon": horizon, "modelId": model_id, "originClose": float(close[start]),
               "forecast": float(close[start] * np.exp(log_return)), "actual": None, "actualDate": None}
        if start + horizon < len(close) and np.isfinite(close[start + horizon]):
            row["actual"] = float(close[start + horizon])
            row["actualDate"] = str(panel.dates[start + horizon])
        out.append(row)
    return out
