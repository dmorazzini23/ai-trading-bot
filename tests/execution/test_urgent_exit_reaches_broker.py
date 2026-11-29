"""An urgent exit reaches the broker at its urgent-exit limit.

The netting cycle prices an urgent exit (protective exit or full close) at
the bid less 10 bps (sell) or the ask plus 10 bps (buy to cover) and passes
``urgent_exit`` down; ``submit_order_runtime`` forwards it to the broker call
as an annotation, and ``submit_limit_order`` sends that limit instead of the
arrival touch (``price_hint``). Every other closing order is sent exactly as
before. These tests drive ``bot_engine.submit_order`` through the real
``ExecutionEngine`` down to the fake broker client.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide

from ai_trading.core import bot_engine
from tests.core.test_submit_runtime import _base_cfg, _reset_submit_state
from tests.execution.test_limit_price_reaches_broker import _make_engine, _sent

_BID = 245.18
_ASK = 245.30


def _wire(monkeypatch: pytest.MonkeyPatch, *, position_qty: str, side: str) -> Any:
    engine = _make_engine(monkeypatch)
    ctx = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(list_positions=lambda: []),
        position_map={"AMZN": SimpleNamespace(qty=position_qty, side=side)},
    )
    cfg = _base_cfg()
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            _BID,
            _ASK,
            (_BID + _ASK) / 2.0,
            _BID,
            datetime.now(UTC),
        ),
    )
    return engine, ctx


def _cover_clip(engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        engine,
        "_clip_cover_quantity_to_current_short",
        lambda **kwargs: (int(kwargs["requested_qty"]), None),
    )


def _capture_engine_calls(engine: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = engine.execute_order

    def _capture(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "execute_order", _capture)
    return calls


def test_urgent_sell_goes_out_at_the_bid_less_10_bps(monkeypatch):
    # AMZN 2026-11-25 20:06: computed 244.93, sent 245.18 (the bid).
    engine, ctx = _wire(monkeypatch, position_qty="1", side="long")

    order = bot_engine.submit_order(
        ctx, "AMZN", 1, "sell", price=244.93, price_hint=_BID,
        urgent_exit=True, protective_exit=False, exit_reference_price=245.0,
    )

    assert order is not None
    request = _sent(engine)
    assert request.side == OrderSide.SELL
    assert float(request.limit_price) == pytest.approx(244.93)


def test_urgent_cover_goes_out_at_the_ask_plus_10_bps(monkeypatch):
    engine, ctx = _wire(monkeypatch, position_qty="-1", side="short")
    _cover_clip(engine, monkeypatch)

    order = bot_engine.submit_order(
        ctx, "AMZN", 1, "buy", price=245.55, price_hint=_ASK,
        urgent_exit=True, protective_exit=False, exit_reference_price=245.0,
    )

    assert order is not None
    request = _sent(engine)
    assert request.side == OrderSide.BUY
    assert float(request.limit_price) == pytest.approx(245.55)


def test_protective_exit_is_an_urgent_exit(monkeypatch):
    # The netting cycle's urgent decision is "protective exit or full close"
    # (netting_symbol_cycle: urgent_exit = protective_exit or full_close_exit);
    # a protective exit, including a position-backstop exit, carries the flag.
    engine, ctx = _wire(monkeypatch, position_qty="1", side="long")

    bot_engine.submit_order(
        ctx, "AMZN", 1, "sell", price=244.93, price_hint=_BID,
        urgent_exit=True, protective_exit=True, exit_reference_price=245.0,
    )

    assert float(_sent(engine).limit_price) == pytest.approx(244.93)


@pytest.mark.parametrize(
    ("side", "position_qty", "position_side", "urgent_limit", "touch"),
    [
        # Priced from a stale bar close (bar close less 50 bps) above the bid.
        ("sell", "1", "long", 245.50, _BID),
        # Priced from a stale bar close below the ask.
        ("buy", "-1", "short", 245.10, _ASK),
    ],
)
def test_urgent_exit_less_aggressive_than_the_touch_goes_out_at_the_touch(
    monkeypatch, side, position_qty, position_side, urgent_limit, touch
):
    engine, ctx = _wire(monkeypatch, position_qty=position_qty, side=position_side)
    _cover_clip(engine, monkeypatch)

    bot_engine.submit_order(
        ctx, "AMZN", 1, side, price=urgent_limit, price_hint=touch,
        urgent_exit=True, protective_exit=False, exit_reference_price=245.0,
    )

    assert float(_sent(engine).limit_price) == pytest.approx(touch)


@pytest.mark.parametrize(
    ("position_qty", "label"),
    [
        ("1", "non-urgent netting exit"),
        ("3", "trim"),
    ],
)
def test_non_urgent_closing_sell_is_sent_exactly_as_before(monkeypatch, position_qty, label):
    engine, ctx = _wire(monkeypatch, position_qty=position_qty, side="long")
    calls = _capture_engine_calls(engine, monkeypatch)

    bot_engine.submit_order(ctx, "AMZN", 1, "sell", price=244.93, price_hint=_BID)

    assert "urgent_exit" not in calls[0]["annotations"], label
    # Unchanged: a closing order without the flag goes out at price_hint.
    assert float(_sent(engine).limit_price) == pytest.approx(_BID), label


def test_urgent_flag_on_an_order_that_does_not_reduce_is_not_forwarded(monkeypatch):
    # The exit relaxations count only while the order reduces the position.
    engine, ctx = _wire(monkeypatch, position_qty="0", side="long")
    calls = _capture_engine_calls(engine, monkeypatch)

    bot_engine.submit_order(
        ctx, "AMZN", 1, "buy", price=245.20, price_hint=_ASK,
        urgent_exit=True, protective_exit=False, exit_reference_price=245.0,
    )

    assert calls
    assert "urgent_exit" not in calls[0]["annotations"]


def test_send_exit_order_does_not_carry_the_urgent_flag(monkeypatch):
    from ai_trading.core import execution_flow
    from ai_trading.services import execution as services_execution

    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        services_execution,
        "submit_order",
        lambda _ctx, **kwargs: captured.append(dict(kwargs)) or None,
    )
    ctx = SimpleNamespace(
        api=SimpleNamespace(
            get_position=lambda _symbol: SimpleNamespace(symbol="AMZN", qty="1", side="long")
        )
    )

    execution_flow.send_exit_order(ctx, "AMZN", 1, 244.93, "stop")

    assert len(captured) == 1
    assert captured[0]["closing_position"] is True
    assert "urgent_exit" not in captured[0]
    assert "annotations" not in captured[0]


def test_eod_market_flatten_is_still_a_market_order(monkeypatch):
    engine = _make_engine(monkeypatch)

    engine.execute_order(
        "AMZN",
        "sell",
        1,
        order_type="market",
        closing_position=True,
        reduce_only=True,
        client_order_id="eod-flatten-1",
    )

    request = _sent(engine)
    assert request.side == OrderSide.SELL
    assert getattr(request, "limit_price", None) is None
    assert str(getattr(request.type, "value", request.type)).lower() == "market"
