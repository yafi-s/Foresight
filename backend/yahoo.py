"""Daily bars from Yahoo's public chart endpoint, used by both training and serving.

The endpoint is undocumented and rate limited. Prices are split-adjusted and not
dividend-adjusted. They are for local use: do not commit or republish them.
"""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
NEW_YORK = ZoneInfo("America/New_York")
# The closing print can take a few minutes to settle.
SETTLED_AFTER_CLOSE = timedelta(minutes=15)


class ProviderError(RuntimeError):
    pass


def _epoch(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def parse_chart(payload, now=None):
    """Return [(YYYY-MM-DD, open, high, low, close, volume)], completed sessions only.

    Yahoo sometimes lists a session without prices for a day or two. It is kept with None
    values: dropping it would join its neighbours and turn a two-day move into one day's.
    """
    now = now or datetime.now(timezone.utc)
    try:
        result = payload["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        stamps = result.get("timestamp") or []
        columns = [quote[name] for name in ("open", "high", "low", "close", "volume")]
        session_end = result["meta"]["currentTradingPeriod"]["regular"]["end"]
    except (KeyError, IndexError, TypeError) as error:
        raise ProviderError("Unexpected response from the price provider") from error
    session_end = datetime.fromtimestamp(session_end, timezone.utc)
    rows = {}
    for stamp, *values in zip(stamps, *columns):
        day = datetime.fromtimestamp(stamp, NEW_YORK).date()
        # Until the session closes, today's bar holds the last trade and not a close.
        if day == session_end.astimezone(NEW_YORK).date() and now < session_end + SETTLED_AFTER_CLOSE:
            continue
        complete = all(v is not None and v > 0 for v in values)
        rows[day.isoformat()] = (day.isoformat(), *(map(float, values) if complete else [None] * 5))
    if all(row[1] is None for row in rows.values()):
        raise ProviderError("The price provider returned no completed sessions")
    return [rows[day] for day in sorted(rows)]


def fetch_daily(symbol, start: date, end: date, client=None):
    """Completed daily bars with start <= date <= end."""
    params = {"period1": _epoch(start), "period2": _epoch(end + timedelta(days=1)), "interval": "1d"}
    get = client.get if client else httpx.get
    try:
        response = get(URL.format(symbol=symbol), params=params, timeout=20,
                       headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise ProviderError(f"Price request for {symbol} failed: {type(error).__name__}") from error
    return [row for row in parse_chart(payload) if start.isoformat() <= row[0] <= end.isoformat()]
