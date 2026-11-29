"""A passive sampling entry that ends unfilled gives its daily slot back.

The reservation was released only when the submit itself failed; an entry
the broker accepted and later cancelled or expired with nothing filled kept
its slot for the rest of the day. The pending-order reconcile now releases
it when the broker reports the order terminal with zero fill. A replaced
parent has left the pending store, so the replacement chain holds one slot
and releases it at most once; a chain with any fill keeps it; releasing an
already released token changes nothing. The state is the persisted
``paper_sampling_state_latest.json`` the reservation itself lives in.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from alpaca.trading.enums import OrderStatus

from ai_trading.execution import live_trading as lt
from ai_trading.runtime.paper_sampling import (
    release_paper_sampling_order,
    reserve_paper_sampling_order,
)
from tests.execution.test_execution_runtime_controls import _verified_sampling_pending_entry
from tests.execution.test_passive_reprice_cancel_status import _engine
from tests.runtime.test_paper_sampling import _cfg


@pytest.fixture
def sampling_cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    cfg = _cfg(paper_sampling_max_trades_per_day=4)
    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: cfg)
    return cfg


def _state(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "runtime" / "paper_sampling_state_latest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _reserve(cfg: Any) -> str:
    # Midday today (UTC date), so the release (which reads today) matches.
    midday = datetime.now(UTC).replace(hour=16, minute=0, second=0, microsecond=0)
    decision = reserve_paper_sampling_order(
        cfg,
        symbol="AAPL",
        side="buy",
        qty=1,
        price=100.0,
        now=midday,
        regime="trend",
    )
    assert decision.allowed is True
    return str(decision.details["reservation_token"])


def _tracked(engine: Any, token: str, order_id: str = "sampling-order-1") -> None:
    entry = _verified_sampling_pending_entry()
    entry.update(
        {
            "order_id": order_id,
            "paper_sampling_reservation_token": token,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    engine._pending_orders = {order_id: entry}


def _reconcile(engine: Any) -> None:
    engine._record_runtime_order_event = lambda _payload: None
    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])


def _released(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.msg == "PAPER_SAMPLING_SLOT_RELEASED"]


def test_unfilled_entry_cancelled_for_good_releases_its_slot_exactly_once(
    monkeypatch, sampling_cfg, tmp_path, caplog
):
    other_token = _reserve(sampling_cfg)
    token = _reserve(sampling_cfg)
    assert _state(tmp_path)["count"] == 2
    engine, _canceled, _submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    _tracked(engine, token)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    _reconcile(engine)

    state = _state(tmp_path)
    assert state["count"] == 1
    assert [row["reservation_token"] for row in state["reservations"]] == [other_token]
    assert "sampling-order-1" not in engine._pending_orders
    assert len(_released(caplog)) == 1
    assert _released(caplog)[0].order_id == "sampling-order-1"

    # The same terminal order seen again (for example re-hydrated after a
    # restart) releases nothing more and leaves the other slot alone.
    _tracked(engine, token)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert len(_released(caplog)) == 1


@pytest.mark.parametrize(
    ("status", "filled_qty"),
    [
        (OrderStatus.FILLED, "2"),
        (OrderStatus.CANCELED, "1"),  # partially filled, then cancelled
        (OrderStatus.EXPIRED, "1"),  # partially filled, then expired
    ],
)
def test_entry_with_any_fill_keeps_its_slot(
    monkeypatch, sampling_cfg, tmp_path, caplog, status, filled_qty
):
    token = _reserve(sampling_cfg)
    engine, _canceled, _submitted = _engine(monkeypatch, status=status, filled_qty=filled_qty)
    _tracked(engine, token)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


@pytest.mark.parametrize("status", [OrderStatus.EXPIRED, OrderStatus.REJECTED])
def test_unfilled_entry_that_expires_or_is_rejected_releases_its_slot(
    monkeypatch, sampling_cfg, tmp_path, status
):
    token = _reserve(sampling_cfg)
    engine, _canceled, _submitted = _engine(monkeypatch, status=status, filled_qty="0")
    _tracked(engine, token)

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0


def test_open_entry_keeps_its_slot(monkeypatch, sampling_cfg, tmp_path):
    token = _reserve(sampling_cfg)
    engine, _canceled, _submitted = _engine(monkeypatch, status=OrderStatus.NEW, filled_qty="0")
    _tracked(engine, token)

    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert "sampling-order-1" in engine._pending_orders


def test_order_the_broker_no_longer_finds_keeps_its_slot(monkeypatch, sampling_cfg, tmp_path):
    # The reconcile treats a long-missing order as cancelled for its own
    # bookkeeping; that is not a broker-reported unfilled end, so the slot
    # stays reserved.
    token = _reserve(sampling_cfg)
    engine, _canceled, _submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    _tracked(engine, token)
    engine._pending_orders["sampling-order-1"]["updated_at"] = "2020-01-01T00:00:00+00:00"
    engine._pending_orders["sampling-order-1"]["lookup_missing_count"] = 5

    def _missing(_order_id: str) -> None:
        raise lt.APIError("order not found")

    engine.trading_client.get_order_by_id = _missing
    monkeypatch.setattr(lt, "_is_missing_order_lookup_error", lambda _err: True)

    _reconcile(engine)

    assert "sampling-order-1" not in engine._pending_orders
    assert _state(tmp_path)["count"] == 1


def test_replacement_chain_holds_one_slot_and_releases_once_when_it_ends_unfilled(
    monkeypatch, sampling_cfg, tmp_path, caplog
):
    token = _reserve(sampling_cfg)
    engine, _canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    _tracked(engine, token)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    context = dict(engine._pending_orders["sampling-order-1"])
    outcome = engine._replace_paper_sampling_limit_passively(
        order=engine._pending_orders["sampling-order-1"] | {"id": "sampling-order-1"},
        context=context,
        config={"quote_max_age_ms": 500.0, "max_spread_bps": 10.0, "max_notional": 750.0},
        generation=1,
        now_dt=datetime(2026, 7, 21, 15, 0, tzinfo=UTC),
    )

    assert outcome["replaced"] is True
    assert len(submitted) == 1
    # The parent left the store; the child carries the same reservation.
    assert list(engine._pending_orders) == ["sampling-order-pr1"]
    child = engine._pending_orders["sampling-order-pr1"]
    assert child["paper_sampling_reservation_token"] == token
    assert _state(tmp_path)["count"] == 1

    # The child then ends unfilled: the chain's one slot is released once.
    _reconcile(engine)
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1


def test_replacement_chain_after_a_partial_fill_keeps_its_slot(
    monkeypatch, sampling_cfg, tmp_path, caplog
):
    token = _reserve(sampling_cfg)
    engine, _canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="1"
    )
    _tracked(engine, token)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    outcome = engine._replace_paper_sampling_limit_passively(
        order=engine._pending_orders["sampling-order-1"] | {"id": "sampling-order-1"},
        context=dict(engine._pending_orders["sampling-order-1"]),
        config={"quote_max_age_ms": 500.0, "max_spread_bps": 10.0, "max_notional": 750.0},
        generation=1,
        now_dt=datetime(2026, 7, 21, 15, 0, tzinfo=UTC),
    )
    assert outcome["replaced"] is True
    assert submitted[0]["quantity"] == 1
    assert _state(tmp_path)["reservations"][0]["filled"] is True

    # The remainder's replacement ends with nothing filled.
    engine.trading_client.filled_qty = "0"
    _reconcile(engine)

    assert _state(tmp_path)["count"] == 1
    assert _released(caplog) == []


def test_double_release_of_a_token_is_harmless(sampling_cfg, tmp_path):
    other_token = _reserve(sampling_cfg)
    token = _reserve(sampling_cfg)

    first = release_paper_sampling_order(
        sampling_cfg, symbol="AAPL", side="buy", reservation_token=token
    )
    second = release_paper_sampling_order(
        sampling_cfg, symbol="AAPL", side="buy", reservation_token=token
    )

    assert (first, second) == (True, False)
    state = _state(tmp_path)
    assert state["count"] == 1
    assert state["by_symbol"] == {"AAPL": 1}
    assert [row["reservation_token"] for row in state["reservations"]] == [other_token]
