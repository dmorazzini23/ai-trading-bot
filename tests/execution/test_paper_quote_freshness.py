"""Synthetic passive entry and final broker-boundary tests."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_trading.execution.quote_freshness import PassiveQuoteCheck, quote_time
from tests.execution.test_limit_price_reaches_broker import _make_engine, _sent


def _quote(**changes):
    return {"symbol": "AAPL", "bid": 100.0, "ask": 100.1, "source": "broker_nbbo",
            "ts": datetime.now(UTC).isoformat(), **changes}


def _send(engine, quote):
    return engine.execute_order(
        "AAPL", "buy", 1, order_type="limit", limit_price=100.0, time_in_force="day",
        client_order_id="freshness-order", annotations={
            "quote": quote, "paper_sampling": True, "paper_sampling_policy": "passive_only",
        },
    )


@pytest.mark.parametrize("value", [None, "", "bad", "2026-12-18T15:30:00", datetime(2026, 12, 18)])
def test_unknown_time_cannot_authorize_entry(monkeypatch, value):
    assert quote_time(value) is None
    engine = _make_engine(monkeypatch)
    assert _send(engine, _quote(ts=value)) is None
    assert not engine.trading_client.submitted


def test_timestamp_with_offset():
    assert quote_time("2026-12-18T10:30:00-05:00") == datetime(2026, 12, 18, 15, 30, tzinfo=UTC)


@pytest.mark.parametrize("change", [
    {"symbol": "MSFT"}, {"bid": 99.99}, {"ask": 100.2}, {"ask": 100.0},
    {"ts": None}, {"ts": "2020-01-01T00:00:00Z"}, {"ts": "2099-01-01T00:00:00Z"},
    {"synthetic": True}, {"source": "backup"}, {"bid": float("nan")},
])
def test_bad_refresh_stops_before_broker(monkeypatch, change):
    engine = _make_engine(monkeypatch)
    fetch = Mock(return_value=_quote(**change))
    monkeypatch.setattr(engine, "_refresh_passive_quote", fetch)
    assert _send(engine, _quote(ts=datetime.now(UTC) - timedelta(seconds=15))) is None
    fetch.assert_called_once_with("AAPL")
    assert not engine.trading_client.submitted


def test_expired_on_retry_does_not_refresh_twice():
    check = PassiveQuoteCheck.from_quote("AAPL", _quote(ts="2020-01-01T00:00:00Z"), 2000)
    assert check
    fetch = Mock(side_effect=_quote)
    assert check.validate(fetch) is None
    check.timestamp -= timedelta(seconds=5)
    assert check.validate(fetch) == "refresh_expired"
    fetch.assert_called_once_with()


@pytest.mark.parametrize("outcome", ["same", "changed", "unavailable", "expired_again"])
def test_delay_after_checks_requires_fresh_evidence_at_broker(monkeypatch, outcome):
    engine = _make_engine(monkeypatch)
    fetch = Mock()
    engine.ctx = SimpleNamespace(data_client=SimpleNamespace(get_stock_latest_quote=fetch))
    monkeypatch.setattr(engine, "_paper_sampling_reprice_entry_block", lambda **kwargs: None)
    def refresh(request):
        assert request.symbol_or_symbols == ["AAPL"]
        if outcome == "unavailable":
            raise TimeoutError()
        return {"AAPL": SimpleNamespace(symbol="AAPL", bid_price=100.0,
                ask_price=100.2 if outcome == "changed" else 100.1, timestamp=datetime.now(UTC))}
    fetch.side_effect = refresh
    def pause(func, payload):
        check = payload["_passive_check"]
        if outcome == "expired_again":
            check.refreshed = True
        check.timestamp -= timedelta(seconds=5)
        return func(payload)
    monkeypatch.setattr(engine, "_execute_with_retry", pause)
    _send(engine, _quote())
    assert fetch.call_count == int(outcome != "expired_again")
    if outcome == "same":
        request = _sent(engine)
        assert float(request.limit_price) == 100.0
        assert request.client_order_id == "freshness-order"
        assert 0 <= engine._last_submit_outcome["recorded_quote_age_ms"] <= 2000
        assert float(request.qty) == 1.0
    else:
        assert not engine.trading_client.submitted


def test_protective_close_skips_passive_refresh(monkeypatch):
    engine = _make_engine(monkeypatch)
    refresh = Mock(side_effect=AssertionError("exit waited on entry refresh"))
    monkeypatch.setattr(engine, "_refresh_passive_quote", refresh)
    engine.execute_order(
        "AAPL", "sell", 1, price=99.9, price_hint=100.0, closing_position=True,
        reduce_only=True, client_order_id="protective-close",
        annotations={"protective_exit": True, "paper_sampling_policy": "passive_only",
                     "quote": _quote(ts="2020-01-01T00:00:00Z")},
    )
    assert _sent(engine).client_order_id == "protective-close"
    refresh.assert_not_called()


def test_stricter_approved_limit_is_preserved():
    check = PassiveQuoteCheck.from_quote("AAPL", _quote(approved_max_age_ms=450), 2000)
    assert check and check.max_age_ms == 450


def test_expired_replacement_does_not_reprice_or_send(monkeypatch):
    engine = _make_engine(monkeypatch)
    result = engine._submit_order_to_alpaca({
        "symbol": "AAPL", "side": "buy", "quantity": 1, "type": "limit", "limit_price": 100,
        "time_in_force": "day", "client_order_id": "replacement",
        "_reprice_deadline": (datetime.now(UTC) - timedelta(seconds=2), 500),
    })
    assert result["reason"] == "reprice_quote_expired"
    assert not engine.trading_client.submitted


def test_failover_cannot_send_expired_evidence(monkeypatch):
    from ai_trading.execution import live_trading

    engine = _make_engine(monkeypatch)
    adapter = Mock()
    monkeypatch.setenv("AI_TRADING_BROKER_FAILOVER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_BROKER_FAILOVER_PROVIDER", "paper")
    monkeypatch.setattr(live_trading, "build_broker_adapter", lambda **kwargs: adapter)
    check = PassiveQuoteCheck.from_quote("AAPL", _quote(ts="2020-01-01T00:00:00Z"), 2000)
    assert check
    check.refreshed = True
    result = engine._attempt_failover_submit(
        {"symbol": "AAPL", "side": "buy", "quantity": 1, "type": "limit", "limit_price": 100,
         "time_in_force": "day", "_passive_check": check},
        primary_error=TimeoutError(),
    )
    assert result and result["reason"] == "refresh_expired"
    adapter.submit_order.assert_not_called()


def test_transport_does_not_retry_or_mutate_shared_client(monkeypatch):
    from alpaca.data.historical import StockHistoricalDataClient
    import requests  # type: ignore[import-untyped]
    from ai_trading.core.bot_engine import _DataClientAdapter
    from ai_trading.execution.quote_freshness import latest_quote

    client = StockHistoricalDataClient("synthetic", "synthetic")
    original = client._session, client._retry
    response = requests.Response()
    response.status_code = 429
    response._content = b'{"message":"busy"}'
    request = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "request", request)
    with pytest.raises(RuntimeError, match="unavailable"):
        latest_quote(_DataClientAdapter(client), "AAPL")
    request.assert_called_once()
    assert request.call_args.kwargs["timeout"] == (0.3, 0.5)
    assert request.call_args.kwargs["allow_redirects"] is False
    assert (client._session, client._retry) == original


def test_paper_sdk_submit_cannot_retry_behind_the_gate():
    from alpaca.trading.client import TradingClient
    from ai_trading.execution.quote_freshness import single_attempt_submit

    client = TradingClient("synthetic", "synthetic", paper=True)
    original = client._retry
    submit = single_attempt_submit(client)
    assert getattr(submit, "__self__")._retry == 0
    assert client._retry == original > 0


def test_refresh_does_not_waive_new_halt(monkeypatch):
    engine = _make_engine(monkeypatch)
    monkeypatch.setattr(engine, "_refresh_passive_quote", lambda symbol: _quote())
    halted = Mock(return_value=("worker_halt", None))
    monkeypatch.setattr(engine, "_paper_sampling_reprice_entry_block", halted)
    _send(engine, _quote(ts="2020-01-01T00:00:00Z"))
    halted.assert_called_once()
    assert not engine.trading_client.submitted


@pytest.mark.parametrize("direct", [False, True])
def test_market_cannot_bypass_passive_policy(monkeypatch, direct):
    engine = _make_engine(monkeypatch)
    tags = {"paper_sampling_policy": "passive_only", "quote": _quote()}
    if direct:
        engine.submit_market_order("AAPL", "buy", 1, annotations=tags)
    else:
        engine.execute_order("AAPL", "buy", 1, order_type="market", annotations=tags)
    assert not engine.trading_client.submitted


def test_direct_passive_limit_requires_evidence(monkeypatch):
    engine = _make_engine(monkeypatch)
    engine.submit_limit_order("AAPL", "buy", 1, limit_price=100, time_in_force="day",
                              annotations={"paper_sampling_policy": "passive_only"})
    assert not engine.trading_client.submitted
