from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from ai_trading.core import bot_engine


@pytest.mark.parametrize(
    ("quote", "age_ms", "source", "arrival"),
    [
        ({"bp": 100, "ap": 102, "t": "2026-12-01T15:00:00Z"}, 500.0, "broker_nbbo", 102.0),
        ({"bp": 100, "ap": 102, "t": "2026-12-01T15:00:01Z"}, -500.0, "broker_nbbo", 102.0),
        ({"bp": 100, "ap": 102}, None, "broker_nbbo", 102.0),
        (None, None, "last_trade", 98.0),
    ],
)
def test_order_arrival_quote_timing(
    monkeypatch, caplog, quote, age_ms, source, arrival
) -> None:
    received_at = datetime(2026, 12, 1, 15, 0, 0, 500_000, tzinfo=UTC)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return received_at

    clock = iter((100.0, 100.125, 100.15))
    monkeypatch.setattr(bot_engine, "monotonic_time", lambda: next(clock))
    monkeypatch.setattr(bot_engine, "datetime", FixedDatetime)
    monkeypatch.setattr(bot_engine, "get_price_source", lambda _symbol: "last_trade")
    monkeypatch.setattr(bot_engine, "_fetch_quote", lambda _ctx, _symbol: quote)
    caplog.set_level(logging.INFO)

    result = bot_engine._resolve_order_quote_basis(
        SimpleNamespace(), symbol="AAPL", side="buy", fallback_price=98.0
    )

    assert result[0] == source
    assert result[4] == arrival
    records = [rec for rec in caplog.records if rec.msg == "ORDER_ARRIVAL_QUOTE_TIMING"]
    assert len(records) == 1
    record = records[0]
    assert record.symbol == "AAPL"
    assert record.side == "buy"
    assert record.quote_source == source
    assert record.quote_available is (quote is not None)
    assert record.quote_received_utc == (received_at.isoformat() if quote is not None else None)
    assert record.quote_timestamp_utc == (result[5].isoformat() if result[5] is not None else None)
    assert record.quote_age_at_receipt_ms == age_ms
    assert record.quote_retrieval_ms == pytest.approx(125.0)
    assert record.quote_basis_processing_ms == pytest.approx(25.0)


def test_future_quote_is_unusable_on_receipt(monkeypatch):
    monkeypatch.setattr(bot_engine, "_fetch_quote", lambda *_: {
        "bp": 100, "ap": 102, "t": "2099-01-01T00:00:00Z",
    })
    result = bot_engine._resolve_order_quote_basis(
        SimpleNamespace(), symbol="AAPL", side="buy", strict_timestamp=True
    )
    assert result[5] is None
