"""A passive sampling slot survives a restart of the pending-order reconcile.

The passive reprice cancels a stale bid and posts a replacement (one chain,
one reservation token). It drops the parent from the in-memory pending store
and writes no terminal row for it, so the parent's last status row in
``order_events.jsonl`` is the original ``accepted`` one. When the store is
rebuilt from that log (a restart, or an empty store mid-session) the
reconcile used to reload the parent, see "canceled, 0 filled" from the broker
and release the chain's slot while the replacement was live or had filled,
letting a fifth entry through the daily cap.

The reprice writes a ``paper_sampling_passive_reprice_planned`` row naming
the parent before the replacement is sent. The bootstrap now marks a parent
named by such a row as replaced, and a replaced parent never releases. Any
fill the reconcile sees for an order of the chain marks the reservation
filled, so the slot is kept for the day. Each test persists the event log
and the reservation state to disk and "restarts" by building a fresh engine
with an empty pending store over the same files and the same fake broker.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide, OrderStatus

from ai_trading.execution import live_trading as lt
from tests.execution.test_execution_runtime_controls import _verified_sampling_pending_entry
from tests.execution.test_passive_reprice_cancel_status import _CONFIG, _NOW, _engine
from tests.execution.test_passive_sampling_slot_release import (
    _released,
    _reserve,
    _state,
    sampling_cfg,  # noqa: F401  (fixture)
)

_PARENT = "sampling-order-1"
_CHILD = "sampling-order-pr1"


class _Broker:
    """Answers ``get_order_by_id`` per order, with alpaca-py enums."""

    def __init__(self) -> None:
        self.orders: dict[str, tuple[Any, str]] = {}

    def get_order_by_id(self, order_id: str) -> Any:
        status, filled_qty = self.orders[order_id]
        return SimpleNamespace(
            id=order_id,
            status=status,
            symbol="AAPL",
            side=OrderSide.BUY,
            qty="2",
            filled_qty=filled_qty,
            filled_avg_price=None,
        )


@pytest.fixture
def order_events(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "runtime" / "order_events.jsonl"
    monkeypatch.setenv("AI_TRADING_RUNTIME_EXEC_EVENT_PERSIST_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_ORDER_EVENTS_PATH", str(path))
    return path


def _session(monkeypatch: pytest.MonkeyPatch, broker: _Broker) -> Any:
    """A freshly started engine: empty pending store, real event persistence."""

    engine, _canceled, _submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    del engine._record_runtime_order_event
    engine.trading_client = broker
    engine._pending_orders = {}
    return engine


def _submit_parent(engine: Any, token: str) -> None:
    """The original entry as the submit path tracked and logged it."""

    entry = _verified_sampling_pending_entry()
    entry.update({"status": "accepted", "paper_sampling_reservation_token": token})
    engine._pending_orders = {_PARENT: entry}
    engine._record_runtime_order_event(
        {"event": "submit_order", "quantity": 2, "price": 100.0, **entry}
    )


def _reprice(engine: Any, broker: _Broker) -> None:
    broker.orders[_PARENT] = (OrderStatus.CANCELED, "0")
    parent = engine._pending_orders[_PARENT]
    outcome = engine._replace_paper_sampling_limit_passively(
        order=parent | {"id": _PARENT},
        context=dict(parent),
        config=_CONFIG,
        generation=1,
        now_dt=_NOW,
    )
    assert outcome["replaced"] is True
    assert list(engine._pending_orders) == [_CHILD]
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")


def _reconcile(engine: Any) -> None:
    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])


def _replaced_chain(
    monkeypatch: pytest.MonkeyPatch, sampling_cfg: Any
) -> tuple[_Broker, Any, str]:
    token = _reserve(sampling_cfg)
    broker = _Broker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    _reprice(engine, broker)
    return broker, engine, token


def test_restart_with_the_replacement_still_live_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, _engine_before, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    # The parent was settled from the log; the live child is still tracked.
    assert list(restarted._pending_orders) == [_CHILD]


def test_restart_after_the_replacement_filled_normally_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")

    _reconcile(engine)
    # A fill anywhere in the chain marks the reservation, so it is kept.
    assert _state(tmp_path)["reservations"][0]["filled"] is True

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


def test_store_rebuilt_from_the_log_mid_session_after_the_child_filled_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # No restart: once the filled child leaves the store it is empty, and the
    # next reconcile rebuilds it from the log just as a restart would.
    broker, engine, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")

    _reconcile(engine)
    assert engine._pending_orders == {}
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


def test_replacement_canceled_unfilled_after_a_restart_releases_exactly_once(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    other_token = _reserve(sampling_cfg)
    broker, _engine_before, token = _replaced_chain(monkeypatch, sampling_cfg)
    assert _state(tmp_path)["count"] == 2
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    # The child ends with nothing filled and no further replacement.
    broker.orders[_CHILD] = (OrderStatus.CANCELED, "0")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    state = _state(tmp_path)
    assert state["count"] == 1
    assert [row["reservation_token"] for row in state["reservations"]] == [other_token]
    assert [record.order_id for record in _released(caplog)] == [_CHILD]

    # Another restart, and the same chain seen again: nothing more released.
    again = _session(monkeypatch, broker)
    _reconcile(again)
    again._pending_orders = {
        _CHILD: _verified_sampling_pending_entry()
        | {"order_id": _CHILD, "paper_sampling_reservation_token": token}
    }
    _reconcile(again)

    assert _state(tmp_path)["count"] == 1
    assert len(_released(caplog)) == 1


def test_replacement_canceled_unfilled_without_a_restart_releases_once(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.orders[_CHILD] = (OrderStatus.CANCELED, "0")

    _reconcile(engine)
    # The emptied store is rebuilt from the log; the parent is replaced and
    # the child already terminal, so nothing more is released.
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_CHILD]


def test_child_live_without_a_restart_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    _broker, engine, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert list(engine._pending_orders) == [_CHILD]
    assert _released(caplog) == []


def test_restart_after_the_replacement_ended_partially_filled_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # The child fills 1 of 2 and is later cancelled for the rest; the chain
    # has a fill, so it keeps its slot whichever order the reconcile sees.
    broker, _engine_before, _token = _replaced_chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.orders[_CHILD] = (OrderStatus.CANCELED, "1")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 1
    assert _state(tmp_path)["reservations"][0]["filled"] is True
    assert _released(caplog) == []


def test_legacy_parent_row_without_terminal_or_child_information_releases(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # An entry whose log holds only its original accepted row and no reprice
    # row was never replaced: every replacement is preceded by a
    # paper_sampling_passive_reprice_planned row naming its parent. The
    # broker's "canceled, 0 filled" is the chain's unfilled end, so the slot
    # is released, as for any single-order entry.
    token = _reserve(sampling_cfg)
    broker = _Broker()
    _submit_parent(_session(monkeypatch, broker), token)
    broker.orders[_PARENT] = (OrderStatus.CANCELED, "0")
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]


def test_legacy_parent_named_by_a_reprice_row_from_an_earlier_session_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # A log written before this fix: the parent's accepted row, the reprice
    # planned row naming it, and nothing about the child (the session ended
    # before the submitted row). The parent is replaced, so it keeps the slot.
    token = _reserve(sampling_cfg)
    broker = _Broker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    engine._record_runtime_order_event(
        {
            "event": "paper_sampling_passive_reprice_planned",
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 2,
            "order_id": _PARENT,
            "client_order_id": "sampling-client-1",
            "replacement_client_order_id": "sampling-client-1-pr1",
            "root_client_order_id": "sampling-client-1",
            "paper_sampling": True,
            "paper_sampling_policy": "passive_only",
            "paper_sampling_reservation_token": token,
            "paper_sampling_reprice_generation": 1,
        }
    )
    rows = [json.loads(line) for line in order_events.read_text().splitlines()]
    assert [row["event"] for row in rows] == [
        "submit_order",
        "paper_sampling_passive_reprice_planned",
    ]
    broker.orders[_PARENT] = (OrderStatus.CANCELED, "0")
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    # The reconcile wrote the parent's terminal row; the next rebuild skips it.
    assert restarted._load_pending_candidates_from_runtime_order_events() == {}
