from datetime import datetime, timezone

import httpx
import pytest
from yahoo import ProviderError, fetch_daily, parse_chart


def stamp(day, hour=14, minute=30):
    return int(datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc).timestamp())


def payload(bars, session_day=23):
    names = ("open", "high", "low", "close", "volume")
    return {"chart": {"result": [{
        "meta": {"currentTradingPeriod": {"regular": {"end": stamp(session_day, 21, 0)}}},
        "timestamp": [day for day, *_ in bars],
        "indicators": {"quote": [{n: [b[i + 1] for b in bars] for i, n in enumerate(names)}]}}]}}


BARS = [(stamp(21), 1, 2, 1, 2, 10), (stamp(22), 2, 3, 2, 3, 10), (stamp(23), 3, 4, 3, 3.5, 5)]


def test_an_unfinished_session_is_not_a_close():
    during = datetime(2026, 12, 23, 18, tzinfo=timezone.utc)
    after = datetime(2026, 12, 23, 21, 20, tzinfo=timezone.utc)
    assert [r[0] for r in parse_chart(payload(BARS), during)] == ["2026-12-21", "2026-12-22"]
    assert [r[0] for r in parse_chart(payload(BARS), after)][-1] == "2026-12-23"


def test_a_session_without_prices_keeps_its_place():
    bars = [BARS[0], (stamp(22), 2, 3, 2, None, 10), BARS[2]]
    rows = parse_chart(payload(bars), datetime(2026, 12, 24, tzinfo=timezone.utc))
    assert [r[0] for r in rows] == ["2026-12-21", "2026-12-22", "2026-12-23"]
    assert rows[1][1:] == (None,) * 5
    with pytest.raises(ProviderError, match="no completed sessions"):
        parse_chart(payload(bars[1:2]), datetime(2026, 12, 24, tzinfo=timezone.utc))


@pytest.mark.parametrize("body", [{}, {"chart": {"result": None}}, {"chart": {"result": []}}])
def test_unexpected_payload(body):
    with pytest.raises(ProviderError):
        parse_chart(body)


def test_http_errors_become_provider_errors():
    from datetime import date
    for reply in (httpx.Response(429), httpx.Response(200, text="<html>")):
        client = httpx.Client(transport=httpx.MockTransport(lambda _, reply=reply: reply))
        with pytest.raises(ProviderError):
            fetch_daily("AAPL", date(2026, 12, 1), date(2026, 12, 22), client)
