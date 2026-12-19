"""The passive-reprice manager recognises a finished cancel from alpaca-py.

``TradingClient.get_order_by_id`` returns ``OrderStatus`` enums, and
``str(OrderStatus.CANCELED)`` is ``"OrderStatus.CANCELED"``. The cancel wait
used to compare that text with bare words, never saw the cancel finish and
ended every attempt with ``cancel_not_final`` and no replacement. These tests
drive the real ``_get_order_status_alpaca`` against a fake broker client that
returns the enum, and pin the replacement rules: one DAY limit at the current
bid for the unfilled remainder, nothing after a fill, and cancel only near
the close or in the end-of-day window.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType

from ai_trading.core import bot_engine
from ai_trading.execution import live_trading as lt
from tests.execution.test_execution_runtime_controls import (
    _engine_stub,
    _open_reprice_entry_gates,
    _paper_sampling_reprice_config,
    _verified_sampling_pending_entry,
)

_NOW = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)
_BID = 100.01
_ASK = 100.03
_CONFIG = {"quote_max_age_ms": 500.0, "max_spread_bps": 10.0, "max_notional": 750.0}


class _FakeBrokerClient:
    """Answers ``get_order_by_id`` the way alpaca-py does, with enums."""

    def __init__(self, status: Any, filled_qty: Any) -> None:
        self.status = status
        self.filled_qty = filled_qty

    def get_order_by_id(self, order_id: str) -> Any:
        return SimpleNamespace(
            id=order_id,
            status=self.status,
            symbol="AAPL",
            side=OrderSide.BUY,
            qty="2",
            filled_qty=self.filled_qty,
            filled_avg_price=None,
        )


def _stale_order() -> SimpleNamespace:
    return SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type=OrderType.LIMIT,
        limit_price="100.00",
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )


def _engine(
    monkeypatch: pytest.MonkeyPatch, *, status: Any, filled_qty: Any
) -> tuple[Any, list[str], list[dict[str, Any]]]:
    engine = _engine_stub()
    engine.ctx = SimpleNamespace()
    # The replacement's entry checks pass unless a test sets a gate.
    _open_reprice_entry_gates(engine, monkeypatch)
    engine.trading_client = _FakeBrokerClient(status, filled_qty)
    engine._pending_orders = {"sampling-order-1": _verified_sampling_pending_entry()}
    canceled: list[str] = []
    submitted: list[dict[str, Any]] = []
    engine._lookup_order_by_client_order_id = lambda *_, **__: None
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    engine._pre_execution_order_checks = lambda _payload: True
    engine._record_runtime_order_event = lambda _payload: None

    def _submit(payload: dict[str, Any]) -> dict[str, Any]:
        request = dict(payload)
        assert request.pop("_reprice_deadline") == (_NOW - timedelta(milliseconds=100), 500.0)
        submitted.append(request)
        return {
            "id": "sampling-order-pr1",
            "client_order_id": payload["client_order_id"],
            "status": "accepted",
            "symbol": payload["symbol"],
            "side": payload["side"],
            "qty": payload["quantity"],
        }

    engine._submit_order_to_alpaca = _submit
    # Read the fake broker, not the pytest short-circuit, in
    # _get_order_status_alpaca.
    monkeypatch.delenv("PYTEST_RUNNING", raising=False)
    clock = itertools.count(start=0.0, step=1.0)
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(next(clock)))
    monkeypatch.setattr(lt.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_, **__: (
            "broker_nbbo",
            _BID,
            _ASK,
            (_BID + _ASK) / 2.0,
            _ASK,
            _NOW - timedelta(milliseconds=100),
        ),
    )
    return engine, canceled, submitted


def _replace(engine: Any) -> dict[str, Any]:
    return engine._replace_paper_sampling_limit_passively(
        order=_stale_order(),
        context=_verified_sampling_pending_entry(),
        config=_CONFIG,
        generation=1,
        now_dt=_NOW,
    )


def test_enum_canceled_status_is_recognised_and_one_replacement_goes_out_at_the_bid(
    monkeypatch,
):
    engine, canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    engine._engine_cycle_index = 1
    engine.trading_client.list_orders = lambda status="open": [_stale_order()]
    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: _paper_sampling_reprice_config())
    monkeypatch.setattr(
        engine, "_paper_sampling_reprice_session_status", lambda **_: (True, "ok", 1800.0)
    )
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "off")

    assert engine._apply_pending_new_timeout_policy() is True

    assert canceled == ["sampling-order-1"]
    assert submitted == [
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 2,
            "type": "limit",
            "limit_price": _BID,
            "time_in_force": "day",
            "extended_hours": False,
            "client_order_id": "sampling-client-1-pr1",
        }
    ]
    assert "sampling-order-1" not in engine._pending_orders
    assert engine._pending_orders["sampling-order-pr1"]["paper_sampling_reprice_generation"] == 1


@pytest.mark.parametrize(
    ("status", "filled_qty"),
    [
        (OrderStatus.FILLED, "2"),
        # A filled parent whose payload carries no quantity is still not
        # replaced: the status alone rules out a second entry.
        (OrderStatus.FILLED, None),
        ("filled", None),
    ],
)
def test_parent_filled_during_the_cancel_posts_no_replacement(monkeypatch, status, filled_qty):
    engine, canceled, submitted = _engine(monkeypatch, status=status, filled_qty=filled_qty)

    outcome = _replace(engine)

    assert outcome["action"] == "filled_during_cancel"
    assert outcome["replaced"] is False
    assert canceled == ["sampling-order-1"]
    assert submitted == []


def test_partial_fill_during_the_cancel_replaces_only_the_remainder(monkeypatch):
    engine, canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="1"
    )

    outcome = _replace(engine)

    assert outcome["replaced"] is True
    assert canceled == ["sampling-order-1"]
    assert len(submitted) == 1
    assert submitted[0]["quantity"] == 1
    assert submitted[0]["limit_price"] == _BID
    assert submitted[0]["time_in_force"] == "day"


@pytest.mark.parametrize(
    ("seconds_to_close", "eod_active", "expected_reason"),
    [
        (120.0, False, "hard_cancel_before_close"),
        (1800.0, True, "eod_flatten_window"),
    ],
)
def test_near_the_close_or_in_the_eod_window_the_manager_only_cancels(
    monkeypatch, seconds_to_close, eod_active, expected_reason, caplog
):
    from ai_trading.utils import market_calendar

    engine, canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    engine._engine_cycle_index = 1
    engine.trading_client.list_orders = lambda status="open": [_stale_order()]
    engine._replace_paper_sampling_limit_passively = lambda **_: pytest.fail(
        "no replacement near the close"
    )
    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: _paper_sampling_reprice_config())
    monkeypatch.setattr(lt, "_market_is_open_now", lambda _now=None: True)
    monkeypatch.setattr(
        lt, "_eod_flatten_window_active", lambda _now=None: (eod_active, {})
    )
    close_utc = datetime.now(UTC) + timedelta(seconds=seconds_to_close)
    monkeypatch.setattr(
        market_calendar,
        "session_info",
        lambda _day: SimpleNamespace(end_utc=close_utc),
    )
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "off")
    caplog.set_level("WARNING")

    assert engine._apply_pending_new_timeout_policy() is True

    assert canceled == ["sampling-order-1"]
    assert submitted == []
    actions = [r for r in caplog.records if r.msg == "PAPER_SAMPLING_PASSIVE_REPRICE_ACTION"]
    assert [r.reason for r in actions] == [expected_reason]
