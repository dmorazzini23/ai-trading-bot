"""A re-posted sampling bid passes the halt, breaker and limit checks of a first entry.

The passive-reprice manager cancels a stale paper-sampling bid and posts a
replacement at the current bid. A replacement is a new opening bid, so after
the parent's cancel is final it must pass the checks every first entry
passes: the worker's halt state, the halt and safe-mode guard, the engine's
circuit breaker, the kill switch, the drawdown breaker and the account loss
limits (intraday drawdown, daily loss fraction, daily loss in dollars), and,
unlike a first entry, it is blocked without a usable account reading. When
one blocks, nothing is
planned or sent, the cancel still happens, one
``PAPER_SAMPLING_PASSIVE_REPRICE_BLOCKED`` warning names the gate, and the
unfilled parent ends the chain and gives its daily slot back. These tests
drive the real pending-new timeout policy and reprice with a fake broker and
assert on what reaches the broker's submit call.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderStatus

from ai_trading.core import bot_engine
from ai_trading.execution import live_trading as lt
from ai_trading.oms import pretrade
from tests.execution.test_execution_runtime_controls import _paper_sampling_reprice_config
from tests.execution.test_passive_reprice_cancel_status import _BID, _engine, _stale_order
from tests.execution.test_passive_sampling_slot_release import (
    _reconcile,
    _released,
    _reserve,
    _state,
    _tracked,
)
from tests.runtime.test_paper_sampling import _cfg

_BLOCKED = "PAPER_SAMPLING_PASSIVE_REPRICE_BLOCKED"
_PLANNED = "paper_sampling_passive_reprice_planned"
_EXPECTED_REPLACEMENT = {
    "symbol": "AAPL",
    "side": "buy",
    "quantity": 2,
    "type": "limit",
    "limit_price": _BID,
    "time_in_force": "day",
    "extended_hours": False,
    "client_order_id": "sampling-client-1-pr1",
}
# Every account limit on, at the running bot's values.
_LIMITS = {
    "intraday_drawdown_limit": 0.06,
    "daily_loss_limit_pct": 0.05,
    "daily_loss_limit_abs": 150.0,
}


def _gated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **cfg_updates: Any
) -> SimpleNamespace:
    """One reserved, verified sampling bid resting past its reprice timeout."""

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "off")
    monkeypatch.delenv("AI_TRADING_HALT", raising=False)
    values = {
        **vars(_paper_sampling_reprice_config()),
        "paper_sampling_max_trades_per_day": 4,
        "kill_switch": False,
        "kill_switch_path": None,
        "intraday_drawdown_limit": 0.0,
        "daily_loss_limit_pct": 0.0,
        "daily_loss_limit": 0.0,
        "daily_loss_limit_abs": 0.0,
    }
    values.update(cfg_updates)
    cfg = _cfg(**values)
    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: cfg)
    # The replacement reads the kill switch and the limits from the same
    # config resolution a first entry uses.
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _runtime: cfg)
    token = _reserve(cfg)
    engine, canceled, submitted = _engine(
        monkeypatch, status=OrderStatus.CANCELED, filled_qty="0"
    )
    _tracked(engine, token)
    engine._engine_cycle_index = 1
    engine.trading_client.list_orders = lambda status="open": [_stale_order()]
    engine.trading_client.get_account = lambda: pytest.fail(
        "the replacement reuses the cycle's account reading"
    )
    monkeypatch.setattr(
        engine, "_paper_sampling_reprice_session_status", lambda **_: (True, "ok", 1800.0)
    )
    events: list[dict[str, Any]] = []
    engine._record_runtime_order_event = lambda payload: events.append(dict(payload))
    return SimpleNamespace(
        engine=engine,
        canceled=canceled,
        submitted=submitted,
        events=events,
        tmp_path=tmp_path,
    )


def _blocked(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.msg == _BLOCKED]


def _assert_blocked_at_the_cancel(
    g: SimpleNamespace, caplog: pytest.LogCaptureFixture, gate: str
) -> list[logging.LogRecord]:
    assert g.engine._apply_pending_new_timeout_policy() is True

    assert g.canceled == ["sampling-order-1"]
    assert g.submitted == []
    assert [event["event"] for event in g.events if event.get("event") == _PLANNED] == []
    blocked = _blocked(caplog)
    assert len(blocked) == 1
    assert blocked[0].levelno == logging.WARNING
    assert blocked[0].gate == gate
    assert isinstance(blocked[0].gate, str)
    actions = [r for r in caplog.records if r.msg == "PAPER_SAMPLING_PASSIVE_REPRICE_ACTION"]
    assert [(r.action, r.reason) for r in actions] == [
        ("cancel", "replacement_entry_gate_blocked")
    ]
    # The cancelled parent, unfilled and not replaced, ends the chain: the
    # reprice gives the daily slot back once, and the reconcile that later
    # settles the parent releases nothing more.
    assert g.engine._pending_orders["sampling-order-1"].get("paper_sampling_replaced_by") is None
    assert _state(g.tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1
    _reconcile(g.engine)
    _reconcile(g.engine)
    assert _state(g.tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1
    return blocked


@pytest.mark.parametrize("halt", ["env", "flag_file"])
def test_halt_while_a_bid_rests_cancels_it_and_posts_no_replacement(
    monkeypatch, tmp_path, caplog, halt
):
    g = _gated(monkeypatch, tmp_path)
    if halt == "env":
        monkeypatch.setenv("AI_TRADING_HALT", "1")
    else:
        flag = tmp_path / "halt.flag"
        flag.write_text("operator halt", encoding="utf-8")
        monkeypatch.setattr(lt, "_halt_flag_path", lambda: str(flag))
        monkeypatch.setenv("EXECUTION_MODE", "paper")
    caplog.set_level(logging.INFO)

    _assert_blocked_at_the_cancel(g, caplog, "safe_mode_guard")

    reasons = [r.reason for r in caplog.records if r.msg == "ORDER_BLOCKED_SAFE_MODE"]
    assert reasons == ["env_halt" if halt == "env" else "halt_flag"]


@pytest.mark.parametrize("cause", ["provider_safe_mode", "primary_provider_disabled"])
def test_provider_safe_mode_or_disabled_data_provider_blocks_the_replacement(
    monkeypatch, tmp_path, caplog, cause
):
    g = _gated(monkeypatch, tmp_path)
    if cause == "provider_safe_mode":
        monkeypatch.setattr(lt, "is_safe_mode_active", lambda: True)
        monkeypatch.setattr(lt, "safe_mode_reason", lambda: "provider_safe_mode")
    else:
        monkeypatch.setattr(lt.provider_monitor, "is_disabled", lambda name: name == "alpaca")
    caplog.set_level(logging.INFO)

    _assert_blocked_at_the_cancel(g, caplog, "safe_mode_guard")


def test_open_circuit_breaker_blocks_the_replacement(monkeypatch, tmp_path, caplog):
    g = _gated(monkeypatch, tmp_path)
    g.engine.circuit_breaker.update(is_open=True, last_failure=datetime.now(UTC))
    caplog.set_level(logging.INFO)

    _assert_blocked_at_the_cancel(g, caplog, "pre_execution_checks")


def test_kill_switch_blocks_the_replacement(monkeypatch, tmp_path, caplog):
    g = _gated(monkeypatch, tmp_path, kill_switch=True)
    caplog.set_level(logging.INFO)

    blocked = _assert_blocked_at_the_cancel(g, caplog, "kill_switch")

    assert blocked[0].detail == "env"


def test_open_drawdown_breaker_blocks_the_replacement(monkeypatch, tmp_path, caplog):
    g = _gated(monkeypatch, tmp_path)
    scored: list[tuple[Any, Any]] = []

    def _score(runtime: Any, exec_engine: Any) -> dict[str, Any]:
        scored.append((runtime, exec_engine))
        return {"open": True}

    monkeypatch.setattr(bot_engine, "_score_drawdown_breaker", _score)
    caplog.set_level(logging.INFO)

    _assert_blocked_at_the_cancel(g, caplog, "drawdown_breaker")

    assert scored == [(g.engine.ctx, g.engine)]


# (limit, equity, expected detail); prior close is 10,000.
@pytest.mark.parametrize(
    ("limit", "equity", "expected"),
    [
        pytest.param("intraday_drawdown_limit", "9399", "INTRADAY_DRAWDOWN_BLOCK", id="drawdown"),
        pytest.param("daily_loss_limit_pct", "9500", "DAILY_RISK_BUDGET_BLOCK", id="loss-pct"),
        pytest.param("daily_loss_limit_abs", "9850", "DAILY_RISK_BUDGET_BLOCK", id="loss-abs"),
    ],
)
def test_each_account_limit_breached_blocks_the_replacement(
    monkeypatch, tmp_path, caplog, limit, equity, expected
):
    g = _gated(monkeypatch, tmp_path, **{limit: _LIMITS[limit]})
    g.engine._cycle_account = SimpleNamespace(equity=equity, last_equity="10000")
    caplog.set_level(logging.INFO)

    blocked = _assert_blocked_at_the_cancel(g, caplog, "account_limit")

    assert blocked[0].detail == expected


@pytest.mark.parametrize(
    ("limit", "equity"),
    [
        ("intraday_drawdown_limit", "9401"),
        ("daily_loss_limit_pct", "9501"),
        ("daily_loss_limit_abs", "9851"),
    ],
)
def test_account_just_inside_a_limit_gets_its_replacement(
    monkeypatch, tmp_path, caplog, limit, equity
):
    g = _gated(monkeypatch, tmp_path, **{limit: _LIMITS[limit]})
    g.engine._cycle_account = SimpleNamespace(equity=equity, last_equity="10000")
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True

    assert g.submitted == [_EXPECTED_REPLACEMENT]
    assert _blocked(caplog) == []


def test_nothing_blocking_posts_the_replacement_at_the_current_bid(
    monkeypatch, tmp_path, caplog
):
    g = _gated(monkeypatch, tmp_path, **_LIMITS)
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True

    assert g.canceled == ["sampling-order-1"]
    assert g.submitted == [_EXPECTED_REPLACEMENT]
    assert _blocked(caplog) == []
    assert [event["event"] for event in g.events] == [
        _PLANNED,
        "paper_sampling_passive_reprice_submitted",
    ]
    assert list(g.engine._pending_orders) == ["sampling-order-pr1"]


@pytest.mark.parametrize(
    "account",
    [
        pytest.param(None, id="no-reading"),
        pytest.param(SimpleNamespace(equity=None, last_equity="10000"), id="no-equity"),
        pytest.param(SimpleNamespace(equity="0", last_equity="10000"), id="zero-equity"),
        pytest.param(SimpleNamespace(equity="10000", last_equity=None), id="no-prior-close"),
    ],
)
@pytest.mark.parametrize("limits", [_LIMITS, {}], ids=["limits-on", "limits-off"])
def test_no_usable_account_reading_blocks_the_replacement(
    monkeypatch, tmp_path, caplog, account, limits
):
    # A first entry whose account read failed is not held by the limits
    # (``PRETRADE_RISK_METRIC_UNAVAILABLE``); a replacement fails closed.
    g = _gated(monkeypatch, tmp_path, **limits)
    g.engine._cycle_account = account
    monkeypatch.setattr(pretrade, "_UNAVAILABLE_RISK_METRICS_LOGGED", set())
    caplog.set_level(logging.INFO)

    blocked = _assert_blocked_at_the_cancel(g, caplog, "account_reading_unavailable")

    assert blocked[0].detail is None
    assert [
        r for r in caplog.records if r.msg.startswith("PRETRADE_RISK_METRIC_UNAVAILABLE")
    ] == []


def test_a_halt_does_not_stop_the_cancel_of_the_resting_bid(monkeypatch, tmp_path, caplog):
    g = _gated(monkeypatch, tmp_path)
    monkeypatch.setenv("AI_TRADING_HALT", "1")
    sequence: list[str] = []
    cancel = g.engine._cancel_order_alpaca
    g.engine._cancel_order_alpaca = lambda order_id: (sequence.append("cancel"), cancel(order_id))
    guard = lt._safe_mode_guard
    monkeypatch.setattr(
        lt,
        "_safe_mode_guard",
        lambda *args: (sequence.append("halt_check"), guard(*args))[1],
    )
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True

    # The halt is judged only after the bid is cancelled, and never skips it.
    assert sequence == ["cancel", "halt_check"]
    assert g.canceled == ["sampling-order-1"]
    assert g.submitted == []


def test_a_halt_set_while_the_cancel_is_pending_still_ends_the_chain_at_the_cancel(
    monkeypatch, tmp_path, caplog
):
    g = _gated(monkeypatch, tmp_path)
    g.engine.trading_client.status = OrderStatus.PENDING_CANCEL
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True
    assert g.canceled == ["sampling-order-1"]
    pending = g.engine._pending_orders["sampling-order-1"]
    assert pending["paper_sampling_reprice_phase"] == "cancel_requested"

    # The operator halts; the broker then reports the cancel final.
    monkeypatch.setenv("AI_TRADING_HALT", "1")
    g.engine.trading_client.status = OrderStatus.CANCELED
    # A still clock, so the continuation polls the cancel status once.
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    outcome = g.engine._replace_paper_sampling_limit_passively(
        order=_stale_order(),
        context=pending,
        config={"quote_max_age_ms": 500.0, "max_spread_bps": 10.0, "max_notional": 750.0},
        generation=1,
        now_dt=datetime.now(UTC),
    )

    assert outcome["reason"] == "replacement_entry_gate_blocked"
    assert outcome["gate"] == "safe_mode_guard"
    assert g.submitted == []
    assert [r.gate for r in _blocked(caplog)] == ["safe_mode_guard"]


def test_worker_halt_blocks_the_replacement(monkeypatch, tmp_path, caplog):
    # The worker halted (daily hard stop, open dependency breaker, ...) and
    # handed that to the engine for the cycle; a first entry is blocked by it.
    g = _gated(monkeypatch, tmp_path)
    g.engine._worker_halt_this_cycle = (True, "DAILY_RISK_BUDGET_HARD_STOP")
    caplog.set_level(logging.INFO)

    blocked = _assert_blocked_at_the_cancel(g, caplog, "worker_halt")

    assert blocked[0].halt_reason == "DAILY_RISK_BUDGET_HARD_STOP"
    assert blocked[0].detail == "DAILY_RISK_BUDGET_HARD_STOP"


@pytest.mark.parametrize("worker_halt", ["unset", (False, None), None])
def test_no_worker_halt_posts_the_replacement(monkeypatch, tmp_path, caplog, worker_halt):
    # Without the worker (unset) or after its cycle (None) nothing blocks.
    g = _gated(monkeypatch, tmp_path)
    if worker_halt != "unset":
        g.engine._worker_halt_this_cycle = worker_halt
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True

    assert g.submitted == [_EXPECTED_REPLACEMENT]
    assert _blocked(caplog) == []


def test_chain_ended_by_a_gate_is_not_revived_by_the_next_policy_pass(
    monkeypatch, tmp_path, caplog
):
    # The parent's cancel was requested in an earlier cycle and not yet
    # final, so the store holds it in the cancel_requested phase. The next
    # pass finds the cancel final but a halt blocks the replacement: the
    # chain ends and the slot is released. The pass after that, before any
    # reconcile has dropped the parent, must not re-post it on the released
    # token (the child's fill would then go uncounted).
    g = _gated(monkeypatch, tmp_path)
    parent = g.engine._pending_orders["sampling-order-1"]
    parent.update(
        {
            "status": "pending_cancel",
            "paper_sampling_reprice_phase": "cancel_requested",
            "paper_sampling_pending_generation": 1,
            "paper_sampling_pending_child_client_order_id": "sampling-client-1-pr1",
            "updated_at": "2020-01-02T14:00:00+00:00",
        }
    )
    # The broker no longer lists the cancelled parent as open.
    g.engine.trading_client.list_orders = lambda status="open": []
    # A requested cancel gets one status read (a zero-length wait), which a
    # clock that advances on every read would skip.
    monkeypatch.setattr(lt, "monotonic_time", lambda: 0.0)
    g.engine._worker_halt_this_cycle = (True, "operator halt")
    caplog.set_level(logging.INFO)

    assert g.engine._apply_pending_new_timeout_policy() is True
    assert g.submitted == []
    assert [r.gate for r in _blocked(caplog)] == ["worker_halt"]
    assert _state(g.tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1

    g.engine._worker_halt_this_cycle = (False, None)
    g.engine._engine_cycle_index = 2
    g.engine._apply_pending_new_timeout_policy()

    assert g.submitted == []
    assert [event for event in g.events if event.get("event") == _PLANNED] == []
    _reconcile(g.engine)
    assert _state(g.tmp_path)["count"] == 0
    assert len(_released(caplog)) == 1
