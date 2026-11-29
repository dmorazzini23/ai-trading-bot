"""The limit a caller passes to ``submit_limit_order`` is the limit the broker gets.

Each test drives the real ``ExecutionEngine.submit_limit_order`` down to a fake
Alpaca trading client and reads the order request handed to it. Opening
orders go out at the caller's limit (a pre-execution check may still set a
different ``limit_price``); orders that close a position keep going out at
``price_hint``, as before.
"""

from __future__ import annotations

import types
from decimal import Decimal
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce

from ai_trading.execution import live_trading


class _CapturingTradingClient:
    def __init__(self) -> None:
        self.submitted: list[Any] = []

    def submit_order(self, *, order_data: Any) -> dict[str, Any]:
        self.submitted.append(order_data)
        return {
            "id": f"broker-{len(self.submitted)}",
            "client_order_id": getattr(order_data, "client_order_id", None),
            "status": "accepted",
            "symbol": getattr(order_data, "symbol", None),
            "qty": getattr(order_data, "qty", None),
            "limit_price": getattr(order_data, "limit_price", None),
        }


def _make_engine(monkeypatch: pytest.MonkeyPatch) -> Any:
    engine: Any = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine.is_initialized = True
    engine.shadow_mode = False
    engine.stats = {
        "total_execution_time": 0.0,
        "total_orders": 0,
        "successful_orders": 0,
        "failed_orders": 0,
        "retry_count": 0,
        "capacity_skips": 0,
        "skipped_orders": 0,
        "circuit_breaker_trips": 0,
    }
    engine.retry_config = {
        "base_delay": 0.01,
        "max_attempts": 1,
        "exponential_base": 2,
        "max_delay": 0.01,
    }
    engine.circuit_breaker = {
        "failure_count": 0,
        "max_failures": 5,
        "reset_time": 300,
        "last_failure": None,
        "is_open": False,
    }
    engine.trading_client = _CapturingTradingClient()
    engine._cycle_account = {"cash": "100000", "buying_power": "100000"}
    monkeypatch.setattr(engine, "_refresh_settings", lambda: None)
    monkeypatch.setattr(engine, "_ensure_initialized", lambda: True)
    monkeypatch.setattr(engine, "_pre_execution_checks", lambda: True)
    monkeypatch.setattr(engine, "_warmup_data_only_mode_active", lambda: False)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_k: False)
    monkeypatch.setattr(engine, "_pre_execution_order_checks", lambda _order: True)
    monkeypatch.setattr(
        engine,
        "_resolve_capacity_account_snapshot",
        lambda _broker, snapshot: snapshot,
    )
    monkeypatch.setattr(
        engine,
        "_clip_sell_quantity_to_available_position",
        lambda **kwargs: (int(kwargs["requested_qty"]), None),
    )
    monkeypatch.setattr(
        engine,
        "_execute_with_retry",
        types.MethodType(lambda self, func, *args, **kwargs: func(*args, **kwargs), engine),
    )
    monkeypatch.setattr(
        live_trading,
        "_effective_closing_position",
        lambda _engine, **kwargs: bool(kwargs["closing_position"]),
    )
    monkeypatch.setattr(
        live_trading,
        "_short_sale_precheck",
        lambda *_a, **_k: (True, {}, None),
    )
    monkeypatch.setattr(
        live_trading,
        "get_trading_config",
        lambda: types.SimpleNamespace(
            nbbo_required_for_limit=False,
            execution_require_realtime_nbbo=False,
            execution_market_on_degraded=False,
            degraded_feed_mode="widen",
            degraded_feed_limit_widen_bps=0,
            min_quote_freshness_ms=1500,
        ),
    )
    monkeypatch.setattr(live_trading, "get_tick_size", lambda _symbol: Decimal("0.01"))
    monkeypatch.setattr(live_trading.provider_monitor, "is_disabled", lambda *_a, **_k: False)
    monkeypatch.setattr(live_trading, "_require_bid_ask_quotes", lambda: False)
    monkeypatch.setattr(live_trading, "_safe_mode_guard", lambda *_a, **_k: False)
    monkeypatch.setattr(live_trading, "is_safe_mode_active", lambda: False)
    return engine


def _sent(engine: Any) -> Any:
    submitted = engine.trading_client.submitted
    assert len(submitted) == 1
    return submitted[0]


def test_passive_sampling_buy_goes_out_at_the_bid_not_the_ask(monkeypatch):
    # The paper-sampling submit path sends the bid as limit_price and the
    # arrival ask as price_hint; the bid must reach the broker.
    engine = _make_engine(monkeypatch)

    result = engine.submit_limit_order(
        "AMZN",
        "buy",
        1,
        limit_price=246.26,
        price_hint=246.40,
        price=246.31,
        time_in_force="day",
        capacity_prechecked=True,
        client_order_id="sample-buy-1",
        annotations={"paper_sampling_policy": "passive_only"},
    )

    assert result is not None
    request = _sent(engine)
    assert request.side == OrderSide.BUY
    assert float(request.limit_price) == pytest.approx(246.26)
    assert request.time_in_force == TimeInForce.DAY


def test_opening_short_sale_goes_out_at_the_callers_limit(monkeypatch):
    # Mirror case. Sampling itself blocks opening shorts upstream
    # (PAPER_SAMPLING_SHORT_BLOCK), so this is the generic opening sell.
    engine = _make_engine(monkeypatch)

    result = engine.submit_limit_order(
        "AMZN",
        "sell",
        1,
        limit_price=246.40,
        price_hint=246.26,
        time_in_force="day",
        capacity_prechecked=True,
        client_order_id="open-short-1",
    )

    assert result is not None
    request = _sent(engine)
    assert request.side == OrderSide.SELL
    assert float(request.limit_price) == pytest.approx(246.40)
    assert request.time_in_force == TimeInForce.DAY


def test_caller_without_price_hint_keeps_its_limit(monkeypatch):
    # No price_hint: the hint falls back to the limit itself, as before.
    engine = _make_engine(monkeypatch)

    engine.submit_limit_order(
        "AAPL",
        "buy",
        2,
        limit_price=358.10,
        capacity_prechecked=True,
        client_order_id="no-hint-1",
    )

    assert float(_sent(engine).limit_price) == pytest.approx(358.10)


def test_opening_order_with_no_limit_in_the_check_dict_falls_back_to_price_hint(monkeypatch):
    # A pre-execution check that clears limit_price leaves the price_hint
    # read-back in charge, exactly as before this change.
    engine = _make_engine(monkeypatch)

    def _clear_limit(order: dict[str, Any]) -> bool:
        order["limit_price"] = None
        return True

    monkeypatch.setattr(engine, "_pre_execution_order_checks", _clear_limit)

    engine.submit_limit_order(
        "AAPL",
        "buy",
        1,
        limit_price=358.10,
        price_hint=358.35,
        capacity_prechecked=True,
        client_order_id="cleared-limit-1",
    )

    assert float(_sent(engine).limit_price) == pytest.approx(358.35)


@pytest.mark.parametrize("closing_position", [False, True])
def test_pre_execution_check_limit_price_wins(monkeypatch, closing_position):
    engine = _make_engine(monkeypatch)

    def _set_limit(order: dict[str, Any]) -> bool:
        order["limit_price"] = 358.20
        return True

    monkeypatch.setattr(engine, "_pre_execution_order_checks", _set_limit)

    engine.submit_limit_order(
        "AAPL",
        "sell" if closing_position else "buy",
        1,
        limit_price=358.10,
        price_hint=358.35,
        closing_position=closing_position,
        capacity_prechecked=True,
        client_order_id=f"precheck-limit-{closing_position}",
    )

    assert float(_sent(engine).limit_price) == pytest.approx(358.20)


def test_closing_exit_still_goes_out_at_price_hint(monkeypatch):
    # Pins today's exit behaviour: an urgent netting exit priced at
    # bid - 10 bps (244.93) with the arrival bid (245.18) as price_hint is
    # sent at the price_hint. Exit pricing is deliberately left unchanged.
    engine = _make_engine(monkeypatch)

    engine.submit_limit_order(
        "AMZN",
        "sell",
        1,
        limit_price=244.93,
        price_hint=245.18,
        price=244.93,
        time_in_force="day",
        closing_position=True,
        reduce_only=True,
        capacity_prechecked=True,
        client_order_id="urgent-exit-1",
    )

    request = _sent(engine)
    assert request.side == OrderSide.SELL
    assert float(request.limit_price) == pytest.approx(245.18)


def test_closing_cover_still_goes_out_at_price_hint(monkeypatch):
    engine = _make_engine(monkeypatch)
    monkeypatch.setattr(
        engine,
        "_clip_cover_quantity_to_current_short",
        lambda **kwargs: (int(kwargs["requested_qty"]), None),
    )

    engine.submit_limit_order(
        "AMZN",
        "buy",
        1,
        limit_price=246.65,
        price_hint=246.40,
        closing_position=True,
        capacity_prechecked=True,
        client_order_id="cover-exit-1",
    )

    assert float(_sent(engine).limit_price) == pytest.approx(246.40)


@pytest.mark.parametrize("closing_position", [False, True])
def test_invalid_precheck_limit_price_still_skips_the_order(monkeypatch, closing_position):
    engine = _make_engine(monkeypatch)
    skips: list[dict[str, Any]] = []

    def _sub_tick_limit(order: dict[str, Any]) -> bool:
        order["limit_price"] = 0.001
        return True

    monkeypatch.setattr(engine, "_pre_execution_order_checks", _sub_tick_limit)
    monkeypatch.setattr(engine, "_skip_submit", lambda **kwargs: skips.append(kwargs))

    result = engine.submit_limit_order(
        "AAPL",
        "sell" if closing_position else "buy",
        1,
        limit_price=358.10,
        price_hint=358.35,
        closing_position=closing_position,
        capacity_prechecked=True,
        client_order_id=f"invalid-limit-{closing_position}",
    )

    assert result is None
    assert engine.trading_client.submitted == []
    assert [skip["reason"] for skip in skips] == ["precheck_limit_price_invalid"]


def test_execute_order_sampling_entry_reaches_broker_at_the_bid(monkeypatch):
    # The same call submit_order_runtime makes for a passive sampling entry.
    engine = _make_engine(monkeypatch)

    engine.execute_order(
        "AMZN",
        "buy",
        1,
        order_type="limit",
        limit_price=246.26,
        price=246.31,
        price_hint=246.40,
        time_in_force="day",
        client_order_id="sample-exec-1",
    )

    request = _sent(engine)
    assert float(request.limit_price) == pytest.approx(246.26)
    assert request.time_in_force == TimeInForce.DAY


def test_execute_order_closing_exit_reaches_broker_at_price_hint(monkeypatch):
    # The netting urgent exit: price is the bid - 10 bps limit, price_hint the
    # arrival bid. Unchanged: the broker still gets the price_hint.
    engine = _make_engine(monkeypatch)

    engine.execute_order(
        "AMZN",
        "sell",
        1,
        price=244.93,
        price_hint=245.18,
        closing_position=True,
        reduce_only=True,
        client_order_id="exit-exec-1",
    )

    assert float(_sent(engine).limit_price) == pytest.approx(245.18)
