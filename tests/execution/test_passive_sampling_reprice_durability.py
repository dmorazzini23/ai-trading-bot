"""A passive sampling slot stays held while a replacement may be live.

The passive reprice cancels a stale bid, writes a
``paper_sampling_passive_reprice_planned`` row naming the parent and only
then sends the replacement. The chain holds one daily slot, released only
when its last order ended with nothing filled and no replacement exists.

* The planned row is what keeps the parent's slot after a restart, so a
  replacement is never sent when that row could not be written.
* A replacement whose submit raised (the broker may still have accepted it)
  keeps the slot until a lookup by its client order id settles it: found, it
  is tracked like any child; definitively not found, the slot is released;
  a lookup that fails keeps the slot.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderSide, OrderStatus

from tests.execution.test_passive_reprice_cancel_status import _CONFIG, _NOW
from tests.execution.test_passive_sampling_slot_release import (
    _released,
    _reserve,
    _state,
    sampling_cfg,  # noqa: F401  (fixture)
)
from tests.execution.test_passive_sampling_slot_restart import (
    _PARENT,
    _Broker,
    _reconcile,
    _session,
    _submit_parent,
    order_events,  # noqa: F401  (fixture)
)

_CHILD_CLIENT = "sampling-client-1-pr1"
_CHILD = "sampling-order-pr1"
_CHILD2_CLIENT = "sampling-client-1-pr2"
_CHILD2 = "sampling-order-pr2"


class _LookupBroker(_Broker):
    """Adds ``get_order_by_client_id``; ``lookup`` is the next answer."""

    def __init__(self) -> None:
        super().__init__()
        self.lookup: Any = None
        self.lookups: list[str] = []

    def get_order_by_client_id(self, client_order_id: str) -> Any:
        self.lookups.append(client_order_id)
        if isinstance(self.lookup, Exception):
            raise self.lookup
        return self.lookup


def _not_found() -> APIError:
    return APIError(
        json.dumps({"code": 40410000, "message": "order not found"}),
        SimpleNamespace(response=SimpleNamespace(status_code=404), request=None),
    )


def _child_at_broker(status: Any = OrderStatus.NEW, filled_qty: str = "0") -> Any:
    return SimpleNamespace(
        id=_CHILD,
        client_order_id=_CHILD_CLIENT,
        status=status,
        symbol="AAPL",
        side=OrderSide.BUY,
        qty="2",
        filled_qty=filled_qty,
        filled_avg_price=None,
    )


def _reprice(engine: Any, broker: _Broker, *, generation: int = 1) -> dict[str, Any]:
    parent_key = next(iter(engine._pending_orders))
    parent = engine._pending_orders[parent_key]
    broker.orders[str(parent.get("order_id") or parent_key)] = (OrderStatus.CANCELED, "0")
    return engine._replace_paper_sampling_limit_passively(
        order=parent | {"id": str(parent.get("order_id") or parent_key)},
        context=dict(parent),
        config=_CONFIG,
        generation=generation,
        now_dt=_NOW,
    )


def _events(path: Path) -> list[str]:
    return [json.loads(line)["event"] for line in path.read_text().splitlines()]


def _submit_raises(engine: Any, sent: list[dict[str, Any]]) -> None:
    def _submit(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(dict(payload))
        raise TimeoutError("read timed out")

    engine._submit_order_to_alpaca = _submit


def _started(monkeypatch, sampling_cfg) -> tuple[_LookupBroker, Any, str, list[dict[str, Any]]]:
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    sent: list[dict[str, Any]] = []
    _submit_raises(engine, sent)
    return broker, engine, token, sent


# --- M1: the planned row must be durable before a replacement is sent -------


def test_no_replacement_is_sent_when_the_planned_row_cannot_be_written(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    sent: list[dict[str, Any]] = []
    engine._submit_order_to_alpaca = lambda payload: sent.append(dict(payload)) or {}
    # The log can no longer be appended to (a directory took its place).
    order_events.unlink()
    order_events.mkdir()
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    outcome = _reprice(engine, broker)

    assert sent == []
    assert outcome["replaced"] is False
    assert outcome["reason"] == "reprice_plan_not_durable"
    assert [r.msg for r in caplog.records if r.levelno == logging.WARNING] == [
        "PAPER_SAMPLING_PASSIVE_REPRICE_PLAN_NOT_DURABLE"
    ]
    # The cancelled parent is the chain's unfilled end: released once.
    _reconcile(engine)
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]


def test_no_replacement_without_a_durable_plan_releases_once_after_a_restart(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    sent: list[dict[str, Any]] = []
    engine._submit_order_to_alpaca = lambda payload: sent.append(dict(payload)) or {}
    saved = order_events.read_text()
    order_events.unlink()
    order_events.mkdir()
    _reprice(engine, broker)
    order_events.rmdir()
    order_events.write_text(saved)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)
    _reconcile(restarted)

    assert sent == []
    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]
