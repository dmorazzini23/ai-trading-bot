"""A passive sampling slot stays held while a replacement may be live.

The passive reprice cancels a stale bid, writes a
``paper_sampling_passive_reprice_planned`` row naming the parent and only
then sends the replacement. The chain holds one daily slot, released only
when its last order ended with nothing filled and no replacement exists.

* The planned row is what keeps the parent's slot after a restart, so a
  replacement is never sent when that row could not be written.
* A replacement whose submit raised (the broker may still have accepted it)
  keeps the slot until a lookup by its client order id settles it: found, it
  is tracked like any child; not found by as many lookups as the reconcile
  needs to call any order gone (``lookup_missing_count`` reaching
  ``AI_TRADING_PENDING_RECONCILE_MISSING_LOOKUP_MIN_MISSES``, default 2), the
  slot is released; a lookup that fails otherwise keeps the slot and does not
  count as a miss.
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
# Logged by the reprice whose submit raised, before any reconcile.
_SUBMIT_FAILED = "PAPER_SAMPLING_PASSIVE_REPRICE_SUBMIT_FAILED"


class _LookupBroker(_Broker):
    """Adds ``get_order_by_client_id``; ``lookup`` is the next answer.

    ``avg_price`` gives ``get_order_by_id`` a ``filled_avg_price`` per order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lookup: Any = None
        self.lookups: list[str] = []
        self.avg_price: dict[str, str] = {}

    def get_order_by_id(self, order_id: str) -> Any:
        order = super().get_order_by_id(order_id)
        order.filled_avg_price = self.avg_price.get(order_id)
        return order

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


def _child_at_broker(
    status: Any = OrderStatus.NEW, filled_qty: str = "0", filled_avg_price: str | None = None
) -> Any:
    return SimpleNamespace(
        id=_CHILD,
        client_order_id=_CHILD_CLIENT,
        status=status,
        symbol="AAPL",
        side=OrderSide.BUY,
        qty="2",
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
    )


def _spy_fills(engine: Any) -> list[dict[str, Any]]:
    """Record each fill-bookkeeping call while still running the real one."""

    calls: list[dict[str, Any]] = []
    real = engine._persist_fill_derived_trade_record

    def _persist(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(**kwargs)

    engine._persist_fill_derived_trade_record = _persist
    return calls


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
    # The reconcile's fresh-lookup grace is waived; one test pins it.
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_FRESH_LOOKUP_GRACE_SEC", "0")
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


# --- H2: a replacement whose submit outcome is unknown ----------------------


def test_child_accepted_although_the_submit_raised_keeps_the_slot_and_is_tracked(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, sent = _started(monkeypatch, sampling_cfg)
    outcome = _reprice(engine, broker)
    assert outcome["replaced"] is False
    assert len(sent) == 1
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    # The broker did accept it; the reconcile finds it by client order id.
    broker.lookup = _child_at_broker()
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    assert broker.lookups == [_CHILD_CLIENT]
    assert list(engine._pending_orders) == [_CHILD]
    assert _events(order_events)[-1] == "paper_sampling_passive_reprice_submitted"

    # Tracked like any child: its unfilled end releases the slot once, and
    # no further lookup by client order id is made.
    broker.orders[_CHILD] = (OrderStatus.CANCELED, "0")
    _reconcile(engine)
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_CHILD]
    assert broker.lookups == [_CHILD_CLIENT]


def test_adopted_child_that_filled_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _child_at_broker(OrderStatus.FILLED, "2")
    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")

    _reconcile(engine)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _state(tmp_path)["reservations"][0]["filled"] is True
    assert _released(caplog) == []


def test_adopted_child_filled_with_a_price_runs_the_fill_bookkeeping_and_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    fills = _spy_fills(engine)
    broker.lookup = _child_at_broker(OrderStatus.FILLED, "2", "99.95")
    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")
    broker.avg_price[_CHILD] = "99.95"

    _reconcile(engine)
    assert list(engine._pending_orders) == [_CHILD]
    _reconcile(engine)
    _reconcile(engine)

    assert [(c["order_id"], c["filled_qty"], c["fill_price"], c["order_status"]) for c in fills] == [
        (_CHILD, 2.0, 99.95, "filled")
    ]
    assert engine._pending_orders == {}
    assert _state(tmp_path)["count"] == 1
    assert _state(tmp_path)["reservations"][0]["filled"] is True
    assert _released(caplog) == []
    assert [
        r.msg for r in caplog.records if r.levelno >= logging.WARNING and r.msg != _SUBMIT_FAILED
    ] == []


def test_adopted_child_partially_filled_keeps_the_slot_and_books_the_partial_fill(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    fills = _spy_fills(engine)
    broker.lookup = _child_at_broker(OrderStatus.PARTIALLY_FILLED, "1", "99.95")
    broker.orders[_CHILD] = (OrderStatus.PARTIALLY_FILLED, "1")
    broker.avg_price[_CHILD] = "99.95"

    _reconcile(engine)
    _reconcile(engine)

    # Still working at the broker: tracked, slot held, nothing booked yet.
    assert list(engine._pending_orders) == [_CHILD]
    assert engine._pending_orders[_CHILD]["status"] == "partially_filled"
    assert fills == []
    assert _state(tmp_path)["count"] == 1

    # The rest is cancelled: the partial fill is booked and the slot kept.
    broker.orders[_CHILD] = (OrderStatus.CANCELED, "1")
    _reconcile(engine)
    _reconcile(engine)

    assert [(c["order_id"], c["filled_qty"], c["fill_price"], c["order_status"]) for c in fills] == [
        (_CHILD, 1.0, 99.95, "partially_filled")
    ]
    assert engine._pending_orders == {}
    assert _state(tmp_path)["count"] == 1
    assert _state(tmp_path)["reservations"][0]["filled"] is True
    assert _released(caplog) == []
    assert [
        r.msg for r in caplog.records if r.levelno >= logging.WARNING and r.msg != _SUBMIT_FAILED
    ] == []


def test_adopted_child_already_cancelled_unfilled_releases_once_and_survives_a_restart(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _child_at_broker()
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")
    _reconcile(engine)
    # The adopted child is in the log, so a restart tracks it too.
    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)
    assert _state(tmp_path)["count"] == 1
    assert list(restarted._pending_orders) == [_CHILD]

    broker.orders[_CHILD] = (OrderStatus.CANCELED, "0")
    _reconcile(restarted)
    _reconcile(_session(monkeypatch, broker))

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_CHILD]


def test_duplicate_client_order_id_skip_waits_for_the_lookup(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    engine._submit_order_to_alpaca = lambda payload: {
        "status": "skipped",
        "reason": "duplicate_client_order_id",
        "client_order_id": payload["client_order_id"],
    }
    assert _reprice(engine, broker)["reason"] == "replacement_skipped"
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = TimeoutError("read timed out")

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    assert broker.lookups == [_CHILD_CLIENT]


@pytest.mark.parametrize(
    "lookup_error",
    (
        TimeoutError("read timed out"),
        APIError('{"code": 50010000, "message": "internal"}'),
    ),
)
def test_unknown_child_outcome_keeps_the_slot_with_one_warning(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog, lookup_error
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = lookup_error

    for _cycle in range(3):
        _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    # One lookup per cycle, one warning in all.
    assert broker.lookups == [_CHILD_CLIENT] * 3
    assert [
        r.msg for r in caplog.records if r.levelno == logging.WARNING
    ] == ["PAPER_SAMPLING_REPLACEMENT_OUTCOME_UNKNOWN"]
    assert list(engine._pending_orders) == [_CHILD_CLIENT]

    # Once the broker answers "no such order" twice, the slot is released once.
    broker.lookup = _not_found()
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 1
    _reconcile(engine)
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1
    assert broker.lookups == [_CHILD_CLIENT] * 5


def test_unconfirmed_child_is_not_looked_up_within_the_fresh_grace(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_FRESH_LOOKUP_GRACE_SEC", "30")
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _not_found()

    _reconcile(engine)

    # A not-found seconds after a timed-out submit is not evidence yet.
    assert broker.lookups == []
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


def test_child_definitively_not_found_releases_the_slot_once(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _not_found()

    # The first not-found is one miss: entry, slot and silence are kept.
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    assert engine._pending_orders[_CHILD_CLIENT]["lookup_missing_count"] == 1
    assert engine._pending_orders[_CHILD_CLIENT]["paper_sampling_child_unconfirmed"] is True
    assert [
        r.msg for r in caplog.records if r.levelno >= logging.WARNING and r.msg != _SUBMIT_FAILED
    ] == []
    assert [
        r.msg for r in caplog.records if r.msg == "PENDING_ORDER_RECONCILE_LOOKUP_NOT_FOUND_DEFERRED"
    ] == ["PENDING_ORDER_RECONCILE_LOOKUP_NOT_FOUND_DEFERRED"]

    # The second reaches the reconcile's two-miss rule: released once.
    _reconcile(engine)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0
    assert [record.client_order_id for record in _released(caplog)] == [_CHILD_CLIENT]
    assert broker.lookups == [_CHILD_CLIENT] * 2
    assert engine._pending_orders == {}


def test_parent_miss_count_is_not_copied_to_an_unconfirmed_child(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # The parent carried one leftover not-found; the child counts its own.
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    parent = engine._pending_orders[next(iter(engine._pending_orders))]
    parent["lookup_missing_count"] = 1
    parent["lookup_missing_at"] = "2026-07-21T14:59:00+00:00"
    _reprice(engine, broker)
    child = engine._pending_orders[_CHILD_CLIENT]
    assert "lookup_missing_count" not in child
    assert "lookup_missing_at" not in child
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _not_found()

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    assert engine._pending_orders[_CHILD_CLIENT]["lookup_missing_count"] == 1


def test_child_not_found_once_then_found_is_adopted_and_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # The broker was slow to register the replacement: one early 404 is not
    # enough to release, and the order that then appears is managed.
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker.lookup = _not_found()
    _reconcile(engine)

    broker.lookup = _child_at_broker()
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")
    _reconcile(engine)

    assert list(engine._pending_orders) == [_CHILD]
    adopted = engine._pending_orders[_CHILD]
    assert adopted["paper_sampling_child_unconfirmed"] is False
    assert "lookup_missing_count" not in adopted
    assert "lookup_missing_at" not in adopted
    assert _events(order_events)[-1] == "paper_sampling_passive_reprice_submitted"

    _reconcile(engine)
    assert list(engine._pending_orders) == [_CHILD]
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []
    assert broker.lookups == [_CHILD_CLIENT] * 2


def test_child_misses_count_across_a_lookup_error_as_the_reconcile_counts_them(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # Matching the reconcile's own miss count: an error that is not a
    # not-found adds no miss and does not reset the count, so 404, error,
    # 404 is two misses and releases on the second 404.
    broker, engine, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(engine, broker)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    broker.lookup = _not_found()
    _reconcile(engine)
    broker.lookup = TimeoutError("read timed out")
    _reconcile(engine)
    assert engine._pending_orders[_CHILD_CLIENT]["lookup_missing_count"] == 1
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []

    broker.lookup = _not_found()
    _reconcile(engine)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0
    assert [record.client_order_id for record in _released(caplog)] == [_CHILD_CLIENT]
    assert broker.lookups == [_CHILD_CLIENT] * 3


def test_unconfirmed_child_after_a_restart_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # The restarted store is rebuilt from the log: the parent is named by the
    # planned row and kept, whatever happened to the child.
    broker, _engine_before, _token, _sent = _started(monkeypatch, sampling_cfg)
    _reprice(broker=broker, engine=_engine_before)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


# --- A definite rejection of the replacement --------------------------------


def _rejected(
    monkeypatch, sampling_cfg, order_events: Path
) -> tuple[_LookupBroker, Any, list[dict[str, Any]]]:
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    sent: list[dict[str, Any]] = []
    engine._submit_order_to_alpaca = lambda payload: (
        sent.append(dict(payload))
        or {"id": _CHILD, "client_order_id": _CHILD_CLIENT, "status": "rejected"}
    )
    outcome = _reprice(engine, broker)
    assert outcome["reason"] == "replacement_rejected"
    assert len(sent) == 1
    assert _events(order_events)[-1] == "paper_sampling_passive_reprice_planned"
    return broker, engine, sent


def test_planned_then_rejected_replacement_releases_once_in_a_normal_run(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, _sent = _rejected(monkeypatch, sampling_cfg, order_events)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    _reconcile(engine)
    _reconcile(engine)
    # A later restart reloads nothing more to release.
    _reconcile(_session(monkeypatch, broker))

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]
    assert broker.lookups == []


def test_planned_then_rejected_replacement_before_any_reconcile_releases_once_across_a_restart(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    # The rejection ends the chain, so the reprice releases the slot itself.
    # The log still names the parent as replaced, so the restarted reconcile
    # keeps (does not release again) what is already released.
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")
    broker, _engine_before, _sent = _rejected(monkeypatch, sampling_cfg, order_events)
    assert _state(tmp_path)["count"] == 0

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]
    assert broker.lookups == []


# --- A generation-2 chain across a restart ----------------------------------


def test_generation_two_chain_keeps_one_slot_across_a_restart_and_releases_once(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    other_token = _reserve(sampling_cfg)
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    ids = {_CHILD_CLIENT: _CHILD, _CHILD2_CLIENT: _CHILD2}
    engine._submit_order_to_alpaca = lambda payload: {
        "id": ids[payload["client_order_id"]],
        "client_order_id": payload["client_order_id"],
        "status": "accepted",
        "symbol": "AAPL",
        "side": "buy",
        "qty": payload["quantity"],
    }
    assert _reprice(engine, broker, generation=1)["replaced"] is True
    assert list(engine._pending_orders) == [_CHILD]
    assert _reprice(engine, broker, generation=2)["replaced"] is True
    assert list(engine._pending_orders) == [_CHILD2]
    broker.orders[_CHILD2] = (OrderStatus.NEW, "0")
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    restarted = _session(monkeypatch, broker)
    _reconcile(restarted)

    assert _state(tmp_path)["count"] == 2
    assert _released(caplog) == []
    assert list(restarted._pending_orders) == [_CHILD2]

    broker.orders[_CHILD2] = (OrderStatus.CANCELED, "0")
    _reconcile(restarted)
    _reconcile(_session(monkeypatch, broker))

    state = _state(tmp_path)
    assert state["count"] == 1
    assert [row["reservation_token"] for row in state["reservations"]] == [other_token]
    assert [record.order_id for record in _released(caplog)] == [_CHILD2]


# --- The parent settled by a reconcile inside the replacement's own checks --
#
# The order check of a live opening syncs the broker, and that sync runs the
# pending-order reconcile. It found the parent the reprice had just cancelled
# ("canceled, 0 filled") before the parent was marked replaced and released
# the chain's slot; a child that then filled marked a token that no longer
# existed, so the day's sampling counts missed it.


def _checks_reconcile(engine: Any, *, passes: bool = True) -> list[int]:
    """Make the replacement's order check run the reconcile, as the real one does."""

    calls: list[int] = []

    def _check(_payload: Any) -> bool:
        calls.append(len(engine._pending_orders))
        _reconcile(engine)
        return passes

    engine._pre_execution_order_checks = _check
    return calls


def _accepting(engine: Any, sent: list[dict[str, Any]]) -> None:
    ids = {_CHILD_CLIENT: _CHILD, _CHILD2_CLIENT: _CHILD2}

    def _submit(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(dict(payload))
        return {
            "id": ids[payload["client_order_id"]],
            "client_order_id": payload["client_order_id"],
            "status": "accepted",
            "symbol": "AAPL",
            "side": "buy",
            "qty": payload["quantity"],
        }

    engine._submit_order_to_alpaca = _submit


def _chain(
    monkeypatch, sampling_cfg
) -> tuple[_LookupBroker, Any, list[dict[str, Any]], list[int]]:
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    sent: list[dict[str, Any]] = []
    _accepting(engine, sent)
    return broker, engine, sent, _checks_reconcile(engine)


def test_child_that_fills_after_the_checks_settled_the_parent_keeps_the_slot(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    broker, engine, sent, checks = _chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    assert _reprice(engine, broker)["replaced"] is True

    # The reconcile ran with the cancelled parent in the store.
    assert checks == [1]
    assert len(sent) == 1
    assert list(engine._pending_orders) == [_CHILD]
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []

    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")
    _reconcile(engine)
    _reconcile(engine)

    state = _state(tmp_path)
    assert state["count"] == 1
    assert state["reservations"][0]["filled"] is True
    assert _released(caplog) == []

    # A restart rebuilds the chain from the log and keeps the slot.
    _reconcile(_session(monkeypatch, broker))
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


def test_chain_whose_checks_settled_each_parent_releases_once_at_its_unfilled_end(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    other_token = _reserve(sampling_cfg)
    broker, engine, sent, checks = _chain(monkeypatch, sampling_cfg)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    assert _reprice(engine, broker, generation=1)["replaced"] is True
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")
    _reconcile(engine)
    assert _state(tmp_path)["count"] == 2
    assert _reprice(engine, broker, generation=2)["replaced"] is True
    broker.orders[_CHILD2] = (OrderStatus.NEW, "0")
    _reconcile(engine)

    # Never released while a child is working.
    assert checks == [1, 1]
    assert [payload["client_order_id"] for payload in sent] == [_CHILD_CLIENT, _CHILD2_CLIENT]
    assert list(engine._pending_orders) == [_CHILD2]
    assert _state(tmp_path)["count"] == 2
    assert _released(caplog) == []

    # The last child is cancelled unfilled (the retry limit): released once.
    broker.orders[_CHILD2] = (OrderStatus.CANCELED, "0")
    _reconcile(engine)
    _reconcile(engine)
    _reconcile(_session(monkeypatch, broker))

    state = _state(tmp_path)
    assert state["count"] == 1
    assert [row["reservation_token"] for row in state["reservations"]] == [other_token]
    assert [record.order_id for record in _released(caplog)] == [_CHILD2]


def test_unknown_submit_after_the_checks_settled_the_parent_keeps_the_slot_until_not_found(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog
):
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_FRESH_LOOKUP_GRACE_SEC", "0")
    broker, engine, sent, checks = _chain(monkeypatch, sampling_cfg)
    _submit_raises(engine, sent)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    outcome = _reprice(engine, broker)

    assert outcome["reason"] == "replacement_submit_failed"
    assert checks == [1]
    assert len(sent) == 1
    # The broker may hold the replacement: the slot is kept.
    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []

    broker.lookup = _not_found()
    _reconcile(engine)
    _reconcile(engine)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0
    assert [record.client_order_id for record in _released(caplog)] == [_CHILD_CLIENT]


@pytest.mark.parametrize("ending", ["check_failed", "rejected", "entry_gate_blocked"])
def test_cancelled_parent_with_no_replacement_releases_the_slot_once(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog, ending
):
    broker, engine, sent, checks = _chain(monkeypatch, sampling_cfg)
    expected_reason = {
        "check_failed": "replacement_precheck_failed",
        "rejected": "replacement_rejected",
        "entry_gate_blocked": "replacement_entry_gate_blocked",
    }[ending]
    if ending == "check_failed":
        checks = _checks_reconcile(engine, passes=False)
    elif ending == "rejected":
        engine._submit_order_to_alpaca = lambda payload: (
            sent.append(dict(payload))
            or {"id": _CHILD, "client_order_id": _CHILD_CLIENT, "status": "rejected"}
        )
    else:
        engine._worker_halt_this_cycle = (True, "halted")
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    outcome = _reprice(engine, broker)

    assert outcome["replaced"] is False
    assert outcome["reason"] == expected_reason
    assert len(sent) == (1 if ending == "rejected" else 0)
    assert checks == ([] if ending == "entry_gate_blocked" else [1])
    _reconcile(engine)
    _reconcile(engine)
    _reconcile(_session(monkeypatch, broker))

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]


@pytest.mark.parametrize("reconcile_in_checks", [True, False])
def test_exception_in_the_replacement_checks_releases_the_slot_and_propagates(
    monkeypatch, sampling_cfg, order_events, tmp_path, caplog, reconcile_in_checks
):
    # The parent is marked replaced before the checks; an exception there
    # sends nothing, so the unfilled parent is the chain's end and the mark
    # must not hold the slot for the rest of the day.
    broker, engine, sent, _checks = _chain(monkeypatch, sampling_cfg)

    def _check(_payload: Any) -> bool:
        if reconcile_in_checks:
            _reconcile(engine)
        raise ValueError("order check failed unexpectedly")

    engine._pre_execution_order_checks = _check
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    with pytest.raises(ValueError, match="unexpectedly"):
        _reprice(engine, broker)

    assert sent == []
    assert _state(tmp_path)["count"] == 0
    assert all(
        "paper_sampling_replaced_by" not in entry for entry in engine._pending_orders.values()
    )
    _reconcile(engine)
    _reconcile(engine)
    _reconcile(_session(monkeypatch, broker))

    assert _state(tmp_path)["count"] == 0
    assert [record.order_id for record in _released(caplog)] == [_PARENT]


def test_recovered_deterministic_child_does_not_inherit_a_replaced_mark(
    monkeypatch, sampling_cfg, order_events
):
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    engine._lookup_order_by_client_order_id = lambda *_, **__: SimpleNamespace(
        id=_CHILD, client_order_id=_CHILD_CLIENT, status="new"
    )
    parent = engine._pending_orders[_PARENT]

    outcome = engine._replace_paper_sampling_limit_passively(
        order=parent | {"id": _PARENT},
        context=dict(parent) | {"paper_sampling_replaced_by": _CHILD_CLIENT},
        config=_CONFIG,
        generation=1,
        now_dt=_NOW,
    )

    assert outcome["action"] == "passive_reprice_recovered"
    assert list(engine._pending_orders) == [_CHILD]
    assert "paper_sampling_replaced_by" not in engine._pending_orders[_CHILD]


# --- A re-post's own send facts reach its fill record ------------------------
#
# December 4: an AAPL bid was cancelled and re-posted as ``-pr1``, which filled.
# The chain's TCA row is the root's, so the child's own broker send time,
# limit and quote must travel with the child to its fill record.

_CHILD_SEND_KEYS = (
    "paper_sampling_child_submit_ts",
    "paper_sampling_child_limit_price",
    "paper_sampling_child_bid",
    "paper_sampling_child_ask",
)


def _sending(engine: Any, sent: list[dict[str, Any]], send_times: dict[str, Any]) -> None:
    """Accept like ``_accepting`` and read the send clock as the real submit does."""

    _accepting(engine, sent)
    accept = engine._submit_order_to_alpaca

    def _submit(payload: dict[str, Any]) -> dict[str, Any]:
        client_order_id = payload["client_order_id"]
        if client_order_id in send_times:
            engine._last_broker_send = (client_order_id, send_times[client_order_id])
        return accept(payload)

    engine._submit_order_to_alpaca = _submit


def test_child_records_its_own_send_and_its_fill_record_carries_it(
    monkeypatch, sampling_cfg, order_events
):
    from datetime import UTC, datetime

    broker, engine, sent, _checks = _chain(monkeypatch, sampling_cfg)
    sent_at = datetime(2026, 12, 4, 15, 27, 35, 680000, tzinfo=UTC)
    _sending(engine, sent, {_CHILD_CLIENT: sent_at})
    fill_events: list[dict[str, Any]] = []
    engine._record_runtime_fill_event = lambda payload: fill_events.append(dict(payload))
    tca_fill_rows: list[Any] = []
    engine._reconcile_pending_tca_from_fill = lambda **kwargs: tca_fill_rows.append(
        kwargs.get("fill_row")
    )

    assert _reprice(engine, broker)["replaced"] is True

    planned = [
        json.loads(line)
        for line in order_events.read_text().splitlines()
        if json.loads(line)["event"] == "paper_sampling_passive_reprice_planned"
    ][-1]
    child = engine._pending_orders[_CHILD]
    assert child["paper_sampling_child_submit_ts"] == sent_at.isoformat()
    assert child["paper_sampling_child_limit_price"] == planned["limit_price"]
    assert child["paper_sampling_child_bid"] == planned["decision_bid"]
    assert child["paper_sampling_child_ask"] == planned["decision_ask"]
    # Recording only: the order sent is unchanged.
    assert sent[0]["limit_price"] == planned["limit_price"]

    broker.orders[_CHILD] = (OrderStatus.FILLED, "2")
    broker.avg_price[_CHILD] = "99.95"
    _reconcile(engine)

    assert [row["client_order_id"] for row in fill_events] == [_CHILD_CLIENT]
    for key in _CHILD_SEND_KEYS:
        assert fill_events[0][key] == child[key]
    assert len(tca_fill_rows) == 1
    assert {key: tca_fill_rows[0][key] for key in _CHILD_SEND_KEYS} == {
        key: child[key] for key in _CHILD_SEND_KEYS
    }


def test_second_repost_never_inherits_the_first_childs_send_facts(
    monkeypatch, sampling_cfg, order_events
):
    from datetime import UTC, datetime

    broker, engine, sent, _checks = _chain(monkeypatch, sampling_cfg)
    # Only the first child's send clock is seen; the second's is not.
    _sending(engine, sent, {_CHILD_CLIENT: datetime(2026, 12, 4, 15, 27, 35, tzinfo=UTC)})

    assert _reprice(engine, broker, generation=1)["replaced"] is True
    broker.orders[_CHILD] = (OrderStatus.NEW, "0")
    _reconcile(engine)
    assert _reprice(engine, broker, generation=2)["replaced"] is True

    second = engine._pending_orders[_CHILD2]
    assert "paper_sampling_child_submit_ts" not in second
    assert second["paper_sampling_child_limit_price"] == sent[1]["limit_price"]


def test_recovered_repost_never_inherits_the_previous_childs_send_facts(
    monkeypatch, sampling_cfg, order_events
):
    token = _reserve(sampling_cfg)
    broker = _LookupBroker()
    engine = _session(monkeypatch, broker)
    _submit_parent(engine, token)
    # -pr2 already exists at the broker: this run recovers it, never sends it.
    engine._lookup_order_by_client_order_id = lambda *_, **__: SimpleNamespace(
        id=_CHILD2, client_order_id=_CHILD2_CLIENT, status="new"
    )
    first_child = dict(engine._pending_orders[_PARENT]) | {
        "paper_sampling_child_submit_ts": "2026-12-04T15:27:35.680000+00:00",
        "paper_sampling_child_limit_price": 347.69,
        "paper_sampling_child_bid": 347.69,
        "paper_sampling_child_ask": 347.74,
    }

    outcome = engine._replace_paper_sampling_limit_passively(
        order=first_child | {"id": _PARENT},
        context=first_child,
        config=_CONFIG,
        generation=2,
        now_dt=_NOW,
    )

    assert outcome["action"] == "passive_reprice_recovered"
    recovered = engine._pending_orders[_CHILD2]
    assert [key for key in _CHILD_SEND_KEYS if key in recovered] == []


def test_child_records_the_limit_the_submit_path_actually_sent(
    monkeypatch, sampling_cfg, order_events
):
    broker, engine, sent, _checks = _chain(monkeypatch, sampling_cfg)
    accept = engine._submit_order_to_alpaca

    def _normalizing_submit(payload: dict[str, Any]) -> dict[str, Any]:
        # The real submit path rewrites the caller's limit in place with the
        # tick-normalized price it sends.
        payload["limit_price"] = round(float(payload["limit_price"]) - 0.01, 2)
        return accept(payload)

    engine._submit_order_to_alpaca = _normalizing_submit

    assert _reprice(engine, broker)["replaced"] is True

    child = engine._pending_orders[_CHILD]
    assert child["paper_sampling_child_limit_price"] == sent[0]["limit_price"]
