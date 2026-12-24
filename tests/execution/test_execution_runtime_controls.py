from __future__ import annotations

from collections import deque
import json
import os
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from alpaca.common.exceptions import APIError as NativeAlpacaAPIError
from alpaca.trading.enums import OrderType
from requests.exceptions import HTTPError

from ai_trading.execution import live_trading as lt
from ai_trading.telemetry import runtime_state


def _engine_stub() -> Any:
    engine: Any = lt.ExecutionEngine.__new__(lt.ExecutionEngine)
    engine.stats = {}
    engine._cycle_submitted_orders = 0
    engine._cycle_new_orders_submitted = 0
    engine._cycle_maintenance_actions = 0
    engine._cycle_order_outcomes = []
    engine._recent_order_intents = {}
    engine._recent_client_order_ids = {}
    engine._pending_new_actions_this_cycle = 0
    engine._pending_new_policy_last_cycle_index = None
    engine._pending_new_replace_last_mono = {}
    engine._pending_new_replacements_this_cycle = 0
    engine._capacity_broker = lambda client: client
    engine._open_order_qty_index = {}
    engine._position_tracker = {}
    engine._position_tracker_last_sync_mono = 0.0
    engine._pending_orders = {}
    engine._cancel_ratio_adaptive_new_orders_cap = None
    engine._cancel_ratio_adaptive_context = {}
    engine._pacing_relax_new_orders_cap = None
    engine._broker_sync = None
    engine._last_submit_outcome = {}
    engine._last_order_ack_timeout_mono = 0.0
    engine._last_order_ack_timeout_order_id = None
    engine._last_order_ack_timeout_client_order_id = None
    engine._reconciliation_mismatch_events = deque(maxlen=128)
    engine._reconciliation_openings_block_until_mono = 0.0
    engine._reconciliation_openings_block_context = {}
    engine._reconciliation_auto_repair_last_mono = 0.0
    engine._reconciliation_auto_repair_last_context = {}
    engine._symbol_loss_streak = {}
    engine._symbol_loss_cooldown_until = {}
    engine._symbol_loss_cooldown_reason = {}
    engine._symbol_submit_no_result_failure_mono = {}
    engine._symbol_submit_no_result_backoff_until = {}
    engine._symbol_submit_no_result_backoff_reason = {}
    engine._symbol_submit_no_result_alert_last_mono = {}
    engine._symbol_submit_no_result_last_cluster_count = {}
    engine._symbol_submit_no_result_last_fingerprint = {}
    engine._submit_no_result_fingerprint_failure_mono = {}
    engine._submit_no_result_fingerprint_backoff_until = {}
    engine._submit_no_result_fingerprint_last_cluster_count = {}
    engine._submit_no_result_recent_events = deque(maxlen=512)
    engine._submit_no_result_broker_health_backoff_until_mono = 0.0
    engine._submit_no_result_broker_health_context = {}
    engine._submit_no_result_broker_health_alert_last_mono = 0.0
    engine._symbol_repeat_loss_streak = {}
    engine._symbol_repeat_loss_blocklist_until = {}
    engine._symbol_repeat_loss_blocklist_reason = {}
    engine._symbol_reentry_cooldown_until = {}
    engine._opening_provider_ready_since_mono = 0.0
    engine._symbol_slippage_budget_cache_until_mono = 0.0
    engine._symbol_slippage_budget_cache = {}
    engine._markout_feedback_bps = deque(maxlen=512)
    engine._symbol_markout_feedback_bps = {}
    engine._slippage_feedback_bps = deque(maxlen=512)
    engine._symbol_live_edge_bps_history = {}
    engine._symbol_session_live_edge_bps_history = {}
    engine._symbol_session_regime_live_edge_bps_history = {}
    engine._regime_stability_observations = deque(maxlen=512)
    engine._cost_shock_history = deque(maxlen=512)
    engine._markout_feedback_last_context = {
        "sample_count": 0,
        "mean_bps": 0.0,
        "toxic": False,
        "threshold_bps": -4.0,
        "min_samples": 12,
    }
    engine._execution_quality_window = deque(maxlen=128)
    engine._execution_quality_last_context = {
        "enabled": False,
        "state": "uninitialized",
        "scale": 1.0,
        "pause_active": False,
        "pause_remaining_s": 0.0,
    }
    engine._execution_quality_pause_until_mono = 0.0
    engine._execution_quality_recovery_streak = 0
    engine._sample_formation_exploration_events = deque(maxlen=512)
    engine._metrics_improvement_control_cache_until_mono = 0.0
    engine._metrics_improvement_control_cache = {}
    engine._metrics_improvement_exploration_events = deque(maxlen=512)
    engine._opening_ramp_last_context = {
        "enabled": False,
        "state": "inactive",
        "order_cap_scale": 1.0,
        "required_edge_add_bps": 0.0,
    }
    engine._stop_bleed_last_context = {"enabled": False, "active": False, "reason": "uninitialized"}
    engine._opening_recovery_pass_streak = 0
    engine._opening_recovery_relaxed_until_mono = 0.0
    engine._opening_recovery_last_context = {
        "enabled": False,
        "active": False,
        "reason": "uninitialized",
    }
    engine._execution_learning_state = lt.ExecutionEngine._default_execution_learning_state()
    engine._execution_learning_last_persist_mono = 0.0
    engine._execution_learning_updates_since_persist = 0
    engine._execution_autotune_cache_until_mono = 0.0
    engine._execution_autotune_cache = {}
    engine._execution_autotune_last_generated_date = ""
    engine._execution_autotune_last_refresh_mono = 0.0
    engine._execution_learning_eod_force_date = ""
    engine._execution_vs_alpha_alert_last_mono = 0.0
    engine._execution_vs_alpha_alert_active = False
    engine._tca_fill_backfill_last_run_mono = 0.0
    engine._tca_fill_backfill_offset = 0
    engine._tca_fill_backfill_bootstrapped = False
    return engine


def _exploration_contract(**overrides: Any) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "contract_version": "1.0.0",
        "governed_universe": ["AAPL", "AMZN", "MSFT"],
        "actionable_symbols": ["AAPL", "AMZN", "MSFT"],
        "paper_only": True,
        "passive_only": True,
        "opening_probe_max_qty": 1,
        "require_finite_expected_net_edge": True,
        "min_expected_net_edge_bps": 0.0,
        "require_quote_age": True,
        "max_quote_age_ms": 1_750.0,
        "require_spread": True,
        "max_spread_bps": 12.5,
    }
    contract.update(overrides)
    return contract


def test_order_expected_edge_extracts_raw_metadata_key() -> None:
    engine = _engine_stub()

    assert engine._order_expected_edge_bps_raw(
        {
            "symbol": "AAPL",
            "side": "buy",
            "metadata": {"expected_net_edge_bps_raw": "6.25"},
        }
    ) == pytest.approx(6.25)


def test_order_expected_edge_raw_prefers_explicit_raw_alias() -> None:
    engine = _engine_stub()

    assert engine._order_expected_edge_bps_raw(
        {
            "expected_net_edge_bps": 12.85,
            "expected_net_edge_bps_raw": 18.15,
        }
    ) == pytest.approx(18.15)


def test_order_expected_edge_does_not_recalibrate_explicit_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        engine,
        "_calibrate_expected_edge_bps",
        lambda **kwargs: calls.append(kwargs) or 1.0,
    )

    value = engine._order_expected_edge_bps(
        {
            "expected_net_edge_bps_raw": 18.15,
            "expected_net_edge_bps": 12.85,
        }
    )

    assert value == pytest.approx(12.85)
    assert calls == []


def test_order_expected_edge_legacy_value_is_still_calibrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        engine,
        "_calibrate_expected_edge_bps",
        lambda **kwargs: calls.append(kwargs) or 7.5,
    )

    assert engine._order_expected_edge_bps(
        {"expected_net_edge_bps": 10.0}
    ) == pytest.approx(7.5)
    assert len(calls) == 1


@pytest.fixture(autouse=True)
def _disable_new_global_controls(monkeypatch):
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_GOVERNOR_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RAMP_ENABLED", "0")


def test_market_sell_long_only_skip_records_submit_outcome(monkeypatch):
    engine = _engine_stub()
    engine.trading_client = object()
    engine.is_initialized = True
    engine._cycle_account = SimpleNamespace()
    engine._position_quantity = lambda symbol: 0
    engine._refresh_settings = lambda: None
    engine._warmup_data_only_mode_active = lambda: False
    engine._broker_lock_suppressed = lambda **_: False
    engine._clip_sell_quantity_to_available_position = lambda **kwargs: (
        int(kwargs["requested_qty"]),
        {},
    )
    engine._resolve_time_in_force = lambda value: value or "day"
    engine._pre_execution_checks = lambda: True
    engine._pre_execution_order_checks = lambda order: True
    engine._resolve_capacity_account_snapshot = lambda broker, snapshot: snapshot
    engine._record_execution_quality_event = lambda payload: None

    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: None)
    monkeypatch.setattr(
        lt,
        "_effective_execution_quote_policy",
        lambda *_, **__: (False, False, False),
    )
    monkeypatch.setattr(
        lt,
        "_short_sale_precheck",
        lambda *_, **__: (
            False,
            {"symbol": "MSFT", "side": "sell", "reason": "long_only_config"},
            "long_only",
        ),
    )

    assert engine.submit_market_order("MSFT", "sell", 1) is None
    assert engine._last_submit_outcome["status"] == "skipped"
    assert engine._last_submit_outcome["reason"] == "open_short_blocked_long_only"
    assert engine._last_submit_outcome["symbol"] == "MSFT"
    assert engine._last_submit_outcome["side"] == "sell"
    assert engine._cycle_order_outcomes[-1]["status"] == "skipped"
    assert engine._cycle_order_outcomes[-1]["reason"] == "open_short_blocked_long_only"


def test_pending_order_reconcile_defers_fresh_lookup_failure(monkeypatch, caplog):
    engine = _engine_stub()
    engine._pending_orders = {
        "ord-fresh": {
            "status": "pending_new",
            "symbol": "AAPL",
            "side": "buy",
            "qty": 1,
            "order_id": "ord-fresh",
            "client_order_id": "cid-fresh",
            "updated_at": datetime.now(UTC).isoformat(),
        }
    }

    def _raise_lookup(_order_id: str) -> None:
        raise RuntimeError("broker lookup warming up")

    engine.trading_client = SimpleNamespace(get_order_by_id=_raise_lookup)
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_FRESH_LOOKUP_GRACE_SEC", "30")

    caplog.set_level(logging.INFO)
    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])

    summaries = [
        record
        for record in caplog.records
        if record.message == "PENDING_ORDER_RECONCILE_NOOP"
    ]
    assert summaries
    summary = summaries[-1]
    assert getattr(summary, "lookup_failed") == 0
    assert getattr(summary, "lookup_deferred_fresh") == 1
    assert "ord-fresh" in engine._pending_orders


def test_alpaca_helpers_require_native_sdk_methods(monkeypatch):
    engine = _engine_stub()
    monkeypatch.delenv("PYTEST_RUNNING", raising=False)

    engine.trading_client = SimpleNamespace(cancel_order=lambda _order_id: None)
    with pytest.raises(AttributeError, match="cancel_order_by_id"):
        engine._cancel_order_alpaca("ord-1")

    engine.trading_client = SimpleNamespace(get_order=lambda _order_id: SimpleNamespace())
    with pytest.raises(AttributeError, match="get_order_by_id"):
        engine._get_order_status_alpaca("ord-1")

    engine.trading_client = SimpleNamespace(list_positions=lambda: [])
    with pytest.raises(AttributeError, match="get_all_positions"):
        engine._get_positions_alpaca()


def test_client_order_lookup_uses_alpaca_py_client_id_method():
    engine = _engine_stub()
    expected = SimpleNamespace(id="ord-1", client_order_id="cid-1")
    engine.trading_client = SimpleNamespace(
        get_order_by_client_id=lambda client_order_id: expected
        if client_order_id == "cid-1"
        else None
    )

    assert engine._lookup_order_by_client_order_id("cid-1") is expected


def test_pending_order_reconcile_terminalizes_stale_lookup_failure(monkeypatch, caplog):
    engine = _engine_stub()
    old_ts = (datetime.now(UTC) - timedelta(hours=8)).isoformat()
    engine._pending_orders = {
        "ord-stale": {
            "status": "partially_filled",
            "symbol": "HD",
            "side": "buy",
            "qty": 9,
            "filled_qty": 5,
            "order_id": "ord-stale",
            "client_order_id": "cid-stale",
            "updated_at": old_ts,
            "expected_price": 320.285,
            "event_seq": 2,
        }
    }
    recorded: list[dict[str, Any]] = []
    engine._record_runtime_order_event = lambda payload: recorded.append(dict(payload))

    def _raise_lookup(_order_id: str) -> None:
        raise RuntimeError("broker lookup unavailable for archived order")

    engine.trading_client = SimpleNamespace(get_order_by_id=_raise_lookup)
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_STALE_LOOKUP_TERMINALIZE_SEC", "3600")

    caplog.set_level(logging.INFO)
    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])

    assert any(
        record.message == "PENDING_ORDER_RECONCILE_STALE_LOOKUP_TERMINALIZED"
        for record in caplog.records
    )
    assert any(
        row.get("event") == "final_state"
        and row.get("order_id") == "ord-stale"
        and row.get("status") == "canceled"
        and row.get("filled_qty") == 5.0
        for row in recorded
    )
    assert engine._pending_orders == {}


def test_pending_order_reconcile_updates_open_partially_filled_order(monkeypatch):
    engine = _engine_stub()
    old_ts = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    engine._pending_orders = {
        "ord-open-partial": {
            "status": "accepted",
            "symbol": "AAPL",
            "side": "buy",
            "qty": 10,
            "filled_qty": 0,
            "order_id": "ord-open-partial",
            "client_order_id": "cid-open-partial",
            "updated_at": old_ts,
            "expected_price": 185.0,
            "event_seq": 1,
        }
    }
    lookup_calls: list[str] = []
    recorded: list[dict[str, Any]] = []
    open_order = SimpleNamespace(
        id="ord-open-partial",
        client_order_id="cid-open-partial",
        symbol="AAPL",
        side="buy",
        qty="10",
        filled_qty="3",
        filled_avg_price="184.75",
        status="partially_filled",
    )

    def _lookup_should_not_run(order_id: str) -> None:
        lookup_calls.append(order_id)
        raise RuntimeError("open order payload should be used")

    engine.trading_client = SimpleNamespace(get_order_by_id=_lookup_should_not_run)
    engine._record_runtime_order_event = lambda payload: recorded.append(dict(payload))

    engine._reconcile_pending_order_runtime_artifacts(open_orders=[open_order])

    assert lookup_calls == []
    assert any(
        row.get("event") == "status_transition"
        and row.get("prev_status") == "accepted"
        and row.get("status") == "partially_filled"
        and row.get("filled_qty") == 3.0
        for row in recorded
    )
    pending = engine._pending_orders["ord-open-partial"]
    assert pending["status"] == "partially_filled"
    assert pending["filled_qty"] == 3.0


def test_pending_order_reconcile_terminal_partial_cancel_records_fill_feedback(monkeypatch):
    engine = _engine_stub()
    old_ts = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    engine._pending_orders = {
        "ord-cancel-partial": {
            "status": "partially_filled",
            "symbol": "MSFT",
            "side": "buy",
            "qty": 10,
            "filled_qty": 4,
            "order_id": "ord-cancel-partial",
            "client_order_id": "cid-cancel-partial",
            "updated_at": old_ts,
            "expected_price": 250.0,
            "expected_net_edge_bps": 8.0,
        }
    }
    order_events: list[dict[str, Any]] = []
    persisted: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    markout_updates: list[dict[str, Any]] = []
    learning_updates: list[dict[str, Any]] = []

    engine.trading_client = SimpleNamespace(
        get_order_by_id=lambda _order_id: {
            "id": "ord-cancel-partial",
            "client_order_id": "cid-cancel-partial",
            "symbol": "MSFT",
            "side": "buy",
            "qty": "10",
            "filled_qty": "4",
            "filled_avg_price": "249.5",
            "status": "canceled",
            "updated_at": datetime(2026, 4, 26, tzinfo=UTC).isoformat(),
        }
    )
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(engine, "_record_runtime_order_event", lambda payload: order_events.append(dict(payload)))
    monkeypatch.setattr(lt, "record_trade_fill", lambda payload: persisted.append(dict(payload)))
    monkeypatch.setattr(engine, "_record_runtime_fill_event", lambda _payload: None)
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_arm_symbol_reentry_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_reconcile_pending_tca_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_record_cycle_order_outcome", lambda **kwargs: outcomes.append(dict(kwargs)))
    monkeypatch.setattr(engine, "_update_markout_feedback", lambda **kwargs: markout_updates.append(dict(kwargs)))
    monkeypatch.setattr(
        engine,
        "_update_execution_learning_feedback",
        lambda **kwargs: learning_updates.append(dict(kwargs)),
    )

    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])

    assert any(
        row.get("event") == "final_state"
        and row.get("status") == "canceled"
        and row.get("filled_qty") == 4.0
        for row in order_events
    )
    assert persisted and persisted[-1]["status"] == "partially_filled"
    assert outcomes and outcomes[-1]["status"] == "partially_filled"
    assert markout_updates and markout_updates[-1]["status"] == "partially_filled"
    assert learning_updates and learning_updates[-1]["status"] == "partially_filled"
    assert learning_updates[-1]["fill_success_ratio"] == pytest.approx(0.4)
    assert engine._pending_orders == {}


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_reconcile_keeps_exact_scan_window(monkeypatch, tmp_path, ending):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_RUNTIME_EXEC_EVENT_PERSIST_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_RECONCILE_ARTIFACT_SCAN_LINES", "100")
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    path = tmp_path / "runtime" / "order_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AI_TRADING_ORDER_EVENTS_PATH", "runtime/order_events.jsonl")
    rows = [json.dumps({"order_id": key, "status": "new"}) for key in ("outside", "inside")]
    path.write_text("\n".join(["{}"] * 500 + rows + ["{}"] * 99) + ending, encoding="utf-8")
    assert set(engine._load_pending_candidates_from_runtime_order_events()) == {"inside"}
    path.write_bytes(b"\xff\n" + path.read_bytes())
    with pytest.raises(UnicodeDecodeError):
        engine._load_pending_candidates_from_runtime_order_events()


def test_pending_candidate_bootstrap_enriches_durable_intent_from_artifact(monkeypatch, tmp_path):
    engine = _engine_stub()
    order_events_path = tmp_path / "runtime" / "order_events.jsonl"
    order_events_path.parent.mkdir(parents=True, exist_ok=True)
    order_events_path.write_text(
        json.dumps(
            {
                "event": "status_transition",
                "order_id": "ord-partial",
                "client_order_id": "cid-partial",
                "status": "partially_filled",
                "symbol": "HD",
                "side": "buy",
                "quantity": 9,
                "filled_qty": 5,
                "event_seq": 2,
                "ts": "2026-04-02T18:08:28+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _IntentStore:
        def get_open_intents(self):
            return [
                SimpleNamespace(
                    broker_order_id="ord-partial",
                    intent_id="cid-partial",
                    status="pending_new",
                    symbol="HD",
                    side="buy",
                    quantity=9,
                    metadata_json=None,
                    updated_at="2026-04-02T18:07:35+00:00",
                )
            ]

    engine.order_manager = SimpleNamespace(_intent_store=_IntentStore())
    monkeypatch.setenv("AI_TRADING_RUNTIME_EXEC_EVENT_PERSIST_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_ORDER_EVENTS_PATH", "runtime/order_events.jsonl")

    candidates = engine._load_pending_candidates_from_runtime_order_events()

    assert candidates["ord-partial"]["status"] == "partially_filled"
    assert candidates["ord-partial"]["filled_qty"] == 5.0
    assert candidates["ord-partial"]["event_seq"] == 2


def test_pending_candidate_bootstrap_keeps_durable_closing_flag(monkeypatch, tmp_path):
    engine = _engine_stub()

    class _IntentStore:
        def get_open_intents(self):
            return [
                SimpleNamespace(
                    broker_order_id="ord-close",
                    intent_id="cid-close",
                    status="accepted",
                    symbol="AAPL",
                    side="sell",
                    quantity=5,
                    metadata_json=json.dumps({"closing_position": True}),
                    updated_at="2026-10-16T15:40:00+00:00",
                )
            ]

    engine.order_manager = SimpleNamespace(_intent_store=_IntentStore())
    monkeypatch.setenv("AI_TRADING_RUNTIME_EXEC_EVENT_PERSIST_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_ORDER_EVENTS_PATH", "runtime/order_events.jsonl")

    candidates = engine._load_pending_candidates_from_runtime_order_events()

    assert candidates["ord-close"]["closing_position"] is True


def test_pending_new_timeout_policy_cancel(monkeypatch, caplog):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    stale_order = SimpleNamespace(
        id="ord-1",
        symbol="AAPL",
        side="buy",
        qty="1",
        status="pending_new",
        created_at=now_dt - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))

    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "cancel")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    caplog.set_level(logging.WARNING)
    applied = engine._apply_pending_new_timeout_policy()

    assert canceled == ["ord-1"]
    assert applied is True
    assert engine._pending_new_actions_this_cycle == 1
    assert engine._cycle_maintenance_actions == 1
    assert engine._cycle_new_orders_submitted == 0
    assert any(record.message == "PENDING_NEW_TIMEOUT_ACTION" for record in caplog.records)


@pytest.mark.parametrize("execution_mode", ["live", "paper"])
@pytest.mark.parametrize("policy", ["cancel", "replace_widen"])
@pytest.mark.parametrize("broker_intent", ["SELL_TO_CLOSE", None])
def test_pending_timeout_cancels_stale_closing_order_in_every_mode(
    monkeypatch, execution_mode, policy, broker_intent
):
    """A stale verified closing order is cancelled (then resubmitted by the
    next netting cycle at the current quote) in real-money and paper mode
    alike; the paper outcome is the same as before the real-money
    suppression was removed."""

    engine = _engine_stub()
    engine.execution_mode = execution_mode
    stale_order = SimpleNamespace(
        id="broker-1", client_order_id="client-1", symbol="AAPL", side="sell",
        qty="2", status="pending_new", type="limit", limit_price="100",
        position_intent=broker_intent,
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    engine.order_manager = SimpleNamespace(
        _intent_store=SimpleNamespace(get_intent=lambda _client_id: SimpleNamespace(
            intent_id="client-1", broker_order_id="broker-1", symbol="AAPL",
            metadata_json=json.dumps({
                "source": "live_execution_engine", "closing_position": True,
            }),
        ))
    )
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", policy)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["broker-1"]
    # The cancel is handed to the pending-order runtime, which holds AAPL
    # until the broker stops listing the order.
    assert engine._pending_new_cancelled_orders == [stale_order]


def test_paper_pending_timeout_outcome_for_closing_order_is_unchanged(monkeypatch):
    """Paper "cancel" policy: never suppressed, cancels exactly once.

    Passes on main and on this branch: removing the real-money suppression
    did not change paper behaviour for the cancel policy. (Paper
    "replace_widen" did change, on purpose, when the in-place replacement was
    removed; see the next test.)
    """

    policy = "cancel"

    engine = _engine_stub()
    engine.execution_mode = "paper"
    stale_order = SimpleNamespace(
        id="broker-1", client_order_id="client-1", symbol="AAPL", side="sell",
        qty="2", status="pending_new", type="limit", limit_price="100",
        position_intent="SELL_TO_CLOSE",
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", policy)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["broker-1"]


def test_paper_replace_widen_now_cancels_closing_order_once_and_submits_nothing(monkeypatch):
    """Intentional change: paper "replace_widen" used to cancel and submit an
    in-place replacement at the old limit; now it only cancels, and the next
    netting cycle may resubmit through pretrade."""

    engine = _engine_stub()
    engine.execution_mode = "paper"
    stale_order = SimpleNamespace(
        id="broker-1", client_order_id="client-1", symbol="AAPL", side="sell",
        qty="2", status="pending_new", type="limit", limit_price="100",
        position_intent="SELL_TO_CLOSE",
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    submitted: list[Any] = []
    engine._submit_order_to_alpaca = lambda order_data: submitted.append(order_data)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "replace_widen")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["broker-1"]
    assert submitted == []
    assert engine._pending_new_cancelled_orders == [stale_order]


def test_pending_new_timeout_policy_idempotent_per_cycle(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    stale_order = SimpleNamespace(
        id="ord-1",
        symbol="AAPL",
        side="buy",
        qty="1",
        status="pending_new",
        created_at=now_dt - timedelta(seconds=120),
    )
    engine._engine_cycle_index = 9
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))

    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "cancel")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    first_applied = engine._apply_pending_new_timeout_policy()
    second_applied = engine._apply_pending_new_timeout_policy()

    assert canceled == ["ord-1"]
    assert first_applied is True
    assert second_applied is False

    engine._reset_pending_new_policy_state_for_tests()
    third_applied = engine._apply_pending_new_timeout_policy()

    assert canceled == ["ord-1", "ord-1"]
    assert third_applied is True


@pytest.mark.parametrize("policy", ["ladder", "replace_widen", "cancel"])
def test_pending_new_timeout_policy_cancels_at_timeout_for_every_policy(monkeypatch, policy):
    """Every policy name means "cancel at the timeout; the next cycle
    resubmits". Nothing is replaced in place, and a young order is left."""

    engine = _engine_stub()
    stale_order = SimpleNamespace(
        id="ord-stale", symbol="AAPL", side="buy", qty="2", status="pending_new",
        type="limit", limit_price="100.0", client_order_id="cid-stale",
        created_at=datetime.now(UTC) - timedelta(seconds=40),
    )
    young_order = SimpleNamespace(
        id="ord-young", symbol="MSFT", side="buy", qty="2", status="pending_new",
        type="limit", limit_price="100.0", client_order_id="cid-young",
        created_at=datetime.now(UTC) - timedelta(seconds=10),
    )
    engine.trading_client = SimpleNamespace(
        list_orders=lambda status="open": [stale_order, young_order]
    )
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    submitted: list[Any] = []
    engine._submit_order_to_alpaca = lambda order_data: submitted.append(order_data)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", policy)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["ord-stale"]
    assert submitted == []


def test_pending_new_policy_config_has_only_cancel_settings(monkeypatch):
    engine = _engine_stub()
    monkeypatch.delenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("ORDER_TTL_SECONDS", raising=False)

    cfg = engine._pending_new_policy_config()

    assert set(cfg) == {"policy", "timeout_s", "max_actions"}
    assert cfg["timeout_s"] >= 8.0


def test_pending_new_timeout_policy_skips_order_already_pending_cancel(monkeypatch):
    engine = _engine_stub()
    order = SimpleNamespace(
        id="ord-pc", symbol="AAPL", side="sell", qty="2", status="pending_cancel",
        type="limit", limit_price="100.0", client_order_id="cid-pc",
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "cancel")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")

    assert engine._apply_pending_new_timeout_policy() is False
    assert canceled == []


def test_timed_out_paper_exit_is_cancelled_then_released_for_next_cycle(monkeypatch):
    """Closest unit-level proof of the cancel-then-resubmit path.

    Shows: in paper mode the timeout policy cancels a stale closing sell
    without submitting anything itself; the pending-order runtime holds the
    symbol out of this netting cycle; once the broker no longer lists the
    order the symbol leaves the blocked set the netting cycle filters on, so
    the next cycle evaluates (and may resubmit) the exit through the
    canonical route. Does not run the netting cycle, pretrade or pricing.
    """

    from ai_trading.core import bot_engine as be
    from ai_trading.core.pending_order_runtime import hold_engine_timeout_cancels

    engine = _engine_stub()
    engine.execution_mode = "paper"
    stale_exit = SimpleNamespace(
        id="exit-1", client_order_id="cid-exit-1", symbol="AAPL", side="sell",
        qty="5", status="accepted", type="limit", limit_price="100.0",
        position_intent="sell_to_close",
        created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_exit])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    submitted: list[Any] = []
    engine._submit_order_to_alpaca = lambda order_data: submitted.append(order_data)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "replace_widen")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_ORDERS_BLOCK_SCOPE", "symbol")
    monkeypatch.setenv("AI_TRADING_PENDING_STALE_SWEEP_ENABLED", "0")
    monkeypatch.setattr(
        be, "get_trading_config", lambda: SimpleNamespace(order_stale_cleanup_interval=3600)
    )
    runtime = SimpleNamespace(state={}, api=SimpleNamespace(), execution_engine=engine)
    setattr(runtime, be._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR, ())

    # start_cycle: the policy cancels and submits nothing itself.
    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["exit-1"]
    assert submitted == []
    hold_engine_timeout_cancels(runtime)
    assert "AAPL" in getattr(runtime, be._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR)

    # Next loop: the broker still lists the order (cancel not yet final).
    be._handle_pending_orders([SimpleNamespace(**{**vars(stale_exit), "status": "pending_cancel"})], runtime)
    assert "AAPL" in getattr(runtime, be._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR)

    # Following loop: the cancel cleared; AAPL is back in the netting cycle.
    be._handle_pending_orders([], runtime)
    assert getattr(runtime, be._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR) == ()


def test_pending_new_timeout_policy_defaults_to_cancel(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    stale_order = SimpleNamespace(
        id="ord-default",
        symbol="AAPL",
        side="buy",
        qty="1",
        status="pending_new",
        created_at=now_dt - timedelta(seconds=120),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))

    monkeypatch.delenv("AI_TRADING_PENDING_NEW_POLICY", raising=False)
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    applied = engine._apply_pending_new_timeout_policy()

    assert applied is True
    assert canceled == ["ord-default"]


def test_pending_new_timeout_policy_returns_false_without_stale_orders(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    fresh_order = SimpleNamespace(
        id="ord-fresh",
        symbol="AAPL",
        side="buy",
        qty="1",
        status="pending_new",
        created_at=now_dt - timedelta(seconds=5),
    )
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [fresh_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))

    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "cancel")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_MAX_ACTIONS_PER_CYCLE", "2")

    applied = engine._apply_pending_new_timeout_policy()

    assert applied is False
    assert canceled == []


def _paper_sampling_reprice_config(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "execution_mode": "paper",
        "paper": True,
        "paper_sampling_enabled": True,
        "paper_sampling_passive_only": True,
        "paper_sampling_relax_edge_gates_enabled": False,
        "paper_sampling_allowed_symbols": ("AAPL", "AMZN", "MSFT"),
        "paper_sampling_max_notional_per_order": 750.0,
        "paper_sampling_passive_reprice_enabled": True,
        "paper_sampling_passive_reprice_timeout_sec": 45.0,
        "paper_sampling_passive_reprice_max_retries": 2,
        "paper_sampling_passive_reprice_cooldown_sec": 0.0,
        "paper_sampling_passive_reprice_quote_max_age_ms": 500.0,
        "paper_sampling_passive_reprice_max_spread_bps": 10.0,
        "paper_sampling_passive_reprice_max_actions_per_cycle": 2,
        "paper_sampling_passive_reprice_hard_cancel_before_close_sec": 300,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _verified_sampling_pending_entry() -> dict[str, Any]:
    return {
        "status": "pending_new",
        "symbol": "AAPL",
        "side": "buy",
        "qty": 2,
        "order_id": "sampling-order-1",
        "client_order_id": "sampling-client-1",
        "root_client_order_id": "sampling-client-1",
        "order_type": "limit",
        "paper_sampling": True,
        "paper_sampling_policy": "passive_only",
        "paper_sampling_consumes_daily_slot": True,
        "paper_sampling_reservation_token": "reservation-1",
        "correlation_id": "correlation-1",
        "paper_sampling_reprice_generation": 0,
    }


def _open_reprice_entry_gates(engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a passive replacement through the entry checks a first entry passes.

    An initialised engine with its circuit breaker closed, a cycle account
    reading inside every loss limit and no drawdown breaker trip.
    """
    from ai_trading.core import bot_engine

    engine.is_initialized = True
    engine.circuit_breaker = lt.ExecutionEngine._default_circuit_breaker_state()
    engine._cycle_account = SimpleNamespace(equity="10000", last_equity="10000")
    engine._cycle_account_fetched = True
    monkeypatch.setattr(bot_engine, "state", SimpleNamespace())
    monkeypatch.setattr(bot_engine, "_score_drawdown_breaker", lambda *_: {"open": False})


@pytest.mark.parametrize(
    ("raw_order_type", "expected"),
    (
        (OrderType.LIMIT, "limit"),
        (OrderType.MARKET, "market"),
    ),
)
def test_canonical_order_type_unwraps_alpaca_enum(
    raw_order_type: OrderType,
    expected: str,
) -> None:
    assert lt._canonical_order_type(raw_order_type) == expected


def test_pending_policy_routes_verified_sample_to_passive_reprice_only(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    stale_order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type=OrderType.LIMIT,
        limit_price="100.00",
        created_at=now_dt - timedelta(seconds=120),
    )
    engine._pending_orders = {
        "sampling-order-1": _verified_sampling_pending_entry()
    }
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    passive_calls: list[dict[str, Any]] = []
    engine._replace_paper_sampling_limit_passively = lambda **kwargs: (
        passive_calls.append(dict(kwargs))
        or {
            "action_taken": True,
            "replaced": True,
            "action": "passive_reprice",
            "reason": "ok",
        }
    )
    engine._cancel_order_alpaca = lambda *_: pytest.fail(
        "successful passive replacement should not be canceled again"
    )
    engine._engine_cycle_index = 1

    monkeypatch.setattr(
        lt,
        "_runtime_trading_config",
        lambda: _paper_sampling_reprice_config(),
    )
    monkeypatch.setattr(
        engine,
        "_paper_sampling_reprice_session_status",
        lambda **_: (True, "ok", 1800.0),
    )
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "off")

    assert engine._apply_pending_new_timeout_policy() is True
    assert len(passive_calls) == 1
    assert passive_calls[0]["generation"] == 1
    assert passive_calls[0]["context"]["correlation_id"] == "correlation-1"
    assert engine._pending_new_ladder_replacements["sampling-client-1"] == 1


@pytest.mark.parametrize(
    ("config_overrides", "entry_overrides", "order_type", "expected_reason"),
    [
        (
            {"execution_mode": "live", "paper": False},
            {},
            OrderType.LIMIT,
            "sampling_reprice_not_enabled",
        ),
        (
            {},
            {"correlation_id": None},
            OrderType.LIMIT,
            "sampling_metadata_unverified",
        ),
        (
            {"paper_sampling_passive_reprice_max_retries": 1},
            {"paper_sampling_reprice_generation": 1},
            OrderType.LIMIT,
            "sampling_reprice_retry_limit",
        ),
        ({}, {}, OrderType.MARKET, "sampling_order_not_limit"),
    ],
)
def test_pending_policy_cancels_sampling_order_when_reprice_is_not_safe(
    monkeypatch,
    caplog,
    config_overrides: dict[str, Any],
    entry_overrides: dict[str, Any],
    order_type: OrderType,
    expected_reason: str,
):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    stale_order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type=order_type,
        limit_price="100.00",
        created_at=now_dt - timedelta(seconds=120),
    )
    entry = _verified_sampling_pending_entry()
    entry.update(entry_overrides)
    engine._pending_orders = {"sampling-order-1": entry}
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    engine._replace_paper_sampling_limit_passively = lambda **_: pytest.fail(
        "unsafe sample must not be replaced"
    )
    engine._engine_cycle_index = 1

    monkeypatch.setattr(
        lt,
        "_runtime_trading_config",
        lambda: _paper_sampling_reprice_config(**config_overrides),
    )
    monkeypatch.setattr(
        engine,
        "_paper_sampling_reprice_session_status",
        lambda **_: (True, "ok", 1800.0),
    )
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "ladder")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    caplog.set_level(logging.WARNING)

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["sampling-order-1"]
    action_records = [
        record
        for record in caplog.records
        if record.message == "PAPER_SAMPLING_PASSIVE_REPRICE_ACTION"
    ]
    assert action_records
    assert action_records[-1].reason == expected_reason


def _sampling_policy_engine(monkeypatch, *, side: str) -> tuple[Any, Any]:
    engine = _engine_stub()
    stale_order = SimpleNamespace(
        id="sampling-order-1", client_order_id="sampling-client-1", symbol="AAPL",
        side=side, qty="2", status="pending_new", type=OrderType.LIMIT,
        limit_price="100.00", created_at=datetime.now(UTC) - timedelta(seconds=120),
    )
    engine._pending_orders = {"sampling-order-1": _verified_sampling_pending_entry()}
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": [stale_order])
    engine._engine_cycle_index = 1
    monkeypatch.setattr(lt, "_runtime_trading_config", lambda: _paper_sampling_reprice_config())
    monkeypatch.setattr(
        engine, "_paper_sampling_reprice_session_status", lambda **_: (True, "ok", 1800.0)
    )
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_POLICY", "cancel")
    monkeypatch.setenv("AI_TRADING_PENDING_NEW_TIMEOUT_SEC", "30")
    return engine, stale_order


def test_sampling_branch_cancel_of_sell_exit_is_handed_to_pending_cancel_hold(monkeypatch):
    engine, stale_order = _sampling_policy_engine(monkeypatch, side="sell")
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    engine._replace_paper_sampling_limit_passively = lambda **_: pytest.fail(
        "a sell is not repriced"
    )

    assert engine._apply_pending_new_timeout_policy() is True
    assert canceled == ["sampling-order-1"]
    assert engine._pending_new_cancelled_orders == [stale_order]


def test_sampling_branch_passive_reprice_parent_is_held(monkeypatch):
    # The passive reprice cancels the parent before submitting any child.
    engine, stale_order = _sampling_policy_engine(monkeypatch, side="buy")
    engine._replace_paper_sampling_limit_passively = lambda **_: {
        "action_taken": True, "replaced": True, "action": "passive_reprice", "reason": "ok",
    }
    engine._cancel_order_alpaca = lambda *_: pytest.fail("reprice already cancelled it")

    assert engine._apply_pending_new_timeout_policy() is True
    assert engine._pending_new_cancelled_orders == [stale_order]


def test_sampling_branch_failed_cancel_is_not_held(monkeypatch):
    engine, _stale_order = _sampling_policy_engine(monkeypatch, side="sell")

    def _fail(_order_id: str) -> None:
        raise TimeoutError("broker timeout")

    engine._cancel_order_alpaca = _fail
    engine._replace_paper_sampling_limit_passively = lambda **_: pytest.fail("not repriced")

    assert engine._apply_pending_new_timeout_policy() is False
    assert engine._pending_new_cancelled_orders == []


def test_passive_sampling_reprice_submits_current_bid_with_lineage(monkeypatch):
    from ai_trading.core import bot_engine

    engine = _engine_stub()
    engine.ctx = SimpleNamespace()
    _open_reprice_entry_gates(engine, monkeypatch)
    now_dt = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)
    order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type="limit",
        limit_price="99.99",
    )
    context = _verified_sampling_pending_entry()
    engine._pending_orders = {"sampling-order-1": dict(context)}
    canceled: list[str] = []
    submitted: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    engine._lookup_order_by_client_order_id = lambda *_, **__: None
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    engine._get_order_status_alpaca = lambda order_id: {
        "id": order_id,
        "status": "canceled",
        "filled_qty": "0",
    }
    engine._pre_execution_order_checks = lambda payload: True
    engine._record_runtime_order_event = lambda payload: events.append(dict(payload))

    def _submit(payload: dict[str, Any]) -> dict[str, Any]:
        submitted.append(dict(payload))
        return {
            "id": "sampling-order-pr1",
            "client_order_id": payload["client_order_id"],
            "status": "accepted",
            "symbol": payload["symbol"],
            "side": payload["side"],
            "qty": payload["quantity"],
            "limit_price": payload["limit_price"],
        }

    engine._submit_order_to_alpaca = _submit
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_, **__: (
            "broker_nbbo",
            100.01,
            100.03,
            100.02,
            100.03,
            now_dt - timedelta(milliseconds=100),
        ),
    )

    outcome = engine._replace_paper_sampling_limit_passively(
        order=order,
        context=context,
        config={
            "quote_max_age_ms": 500.0,
            "max_spread_bps": 10.0,
            "max_notional": 750.0,
        },
        generation=1,
        now_dt=now_dt,
    )

    assert outcome["replaced"] is True
    assert canceled == ["sampling-order-1"]
    assert submitted == [
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 2,
            "type": "limit",
            "limit_price": 100.01,
            "time_in_force": "day",
            "extended_hours": False,
            "client_order_id": "sampling-client-1-pr1",
            "_reprice_deadline": (now_dt - timedelta(milliseconds=100), 500.0),
        }
    ]
    pending = engine._pending_orders["sampling-order-pr1"]
    assert pending["correlation_id"] == "correlation-1"
    assert pending["paper_sampling_reservation_token"] == "reservation-1"
    assert pending["paper_sampling_reprice_generation"] == 1
    assert [event["event"] for event in events] == [
        "paper_sampling_passive_reprice_planned",
        "paper_sampling_passive_reprice_submitted",
    ]


def test_passive_sampling_reprice_recovers_existing_child_and_cancels_parent():
    engine = _engine_stub()
    engine.ctx = SimpleNamespace()
    order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type="limit",
    )
    recovered = {
        "id": "sampling-order-pr1",
        "client_order_id": "sampling-client-1-pr1",
        "status": "accepted",
        "symbol": "AAPL",
        "side": "buy",
        "qty": 2,
    }
    engine._pending_orders = {
        "sampling-order-1": _verified_sampling_pending_entry()
    }
    engine._lookup_order_by_client_order_id = lambda *_, **__: recovered
    canceled: list[str] = []
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))

    outcome = engine._replace_paper_sampling_limit_passively(
        order=order,
        context=_verified_sampling_pending_entry(),
        config={},
        generation=1,
        now_dt=datetime(2026, 7, 21, 15, 0, tzinfo=UTC),
    )

    assert outcome["action"] == "passive_reprice_recovered"
    assert outcome["replaced"] is True
    assert canceled == ["sampling-order-1"]
    assert "sampling-order-1" not in engine._pending_orders
    assert engine._pending_orders["sampling-order-pr1"][
        "paper_sampling_reprice_generation"
    ] == 1


def test_passive_sampling_reprice_continues_pending_cancel_next_cycle(monkeypatch):
    from ai_trading.core import bot_engine

    engine = _engine_stub()
    engine.ctx = SimpleNamespace()
    _open_reprice_entry_gates(engine, monkeypatch)
    now_dt = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)
    order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type="limit",
    )
    context = _verified_sampling_pending_entry()
    engine._pending_orders = {"sampling-order-1": dict(context)}
    engine._lookup_order_by_client_order_id = lambda *_, **__: None
    canceled: list[str] = []
    submitted: list[dict[str, Any]] = []
    statuses = iter(
        [
            {"id": "sampling-order-1", "status": "pending_cancel", "filled_qty": "0"},
            {"id": "sampling-order-1", "status": "canceled", "filled_qty": "0"},
        ]
    )
    engine._cancel_order_alpaca = lambda order_id: canceled.append(str(order_id))
    engine._get_order_status_alpaca = lambda _order_id: next(statuses)
    engine._pre_execution_order_checks = lambda _payload: True
    engine._record_runtime_order_event = lambda _payload: None
    engine._submit_order_to_alpaca = lambda payload: (
        submitted.append(dict(payload))
        or {
            "id": "sampling-order-pr1",
            "client_order_id": payload["client_order_id"],
            "status": "accepted",
            "symbol": payload["symbol"],
            "side": payload["side"],
            "qty": payload["quantity"],
        }
    )
    times = iter([0.0, 0.0, 6.0, 10.0, 10.0])
    monkeypatch.setattr(lt, "monotonic_time", lambda: next(times))
    monkeypatch.setattr(lt.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_, **__: (
            "broker_nbbo",
            100.01,
            100.03,
            100.02,
            100.03,
            now_dt - timedelta(milliseconds=100),
        ),
    )
    config = {"quote_max_age_ms": 500.0, "max_spread_bps": 10.0, "max_notional": 750.0}

    first = engine._replace_paper_sampling_limit_passively(
        order=order,
        context=context,
        config=config,
        generation=1,
        now_dt=now_dt,
    )
    pending = engine._pending_orders["sampling-order-1"]
    second = engine._replace_paper_sampling_limit_passively(
        order=order,
        context=pending,
        config=config,
        generation=1,
        now_dt=now_dt,
    )

    assert first["continuation_pending"] is True
    assert pending["paper_sampling_reprice_phase"] == "cancel_requested"
    assert second["replaced"] is True
    assert canceled == ["sampling-order-1"]
    assert len(submitted) == 1
    assert submitted[0]["client_order_id"] == "sampling-client-1-pr1"


def test_passive_sampling_reprice_cancels_without_submit_on_stale_quote(monkeypatch):
    from ai_trading.core import bot_engine

    engine = _engine_stub()
    engine.ctx = SimpleNamespace()
    _open_reprice_entry_gates(engine, monkeypatch)
    now_dt = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)
    order = SimpleNamespace(
        id="sampling-order-1",
        client_order_id="sampling-client-1",
        symbol="AAPL",
        side="buy",
        qty="2",
        status="pending_new",
        type="limit",
    )
    engine._lookup_order_by_client_order_id = lambda *_, **__: None
    engine._cancel_order_alpaca = lambda *_: True
    engine._get_order_status_alpaca = lambda order_id: {
        "id": order_id,
        "status": "canceled",
        "filled_qty": "0",
    }
    engine._submit_order_to_alpaca = lambda payload: pytest.fail(
        "stale quote must not submit"
    )
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_, **__: (
            "broker_nbbo",
            100.01,
            100.03,
            100.02,
            100.03,
            now_dt - timedelta(milliseconds=501),
        ),
    )

    outcome = engine._replace_paper_sampling_limit_passively(
        order=order,
        context=_verified_sampling_pending_entry(),
        config={
            "quote_max_age_ms": 500.0,
            "max_spread_bps": 10.0,
            "max_notional": 750.0,
        },
        generation=1,
        now_dt=now_dt,
    )

    assert outcome == {
        "action_taken": True,
        "replaced": False,
        "action": "cancel",
        "reason": "quote_age_above_max",
        "quote_age_ms": pytest.approx(501.0),
        "spread_bps": pytest.approx(1.9996000799843442),
    }


def test_retry_capacity_precheck_with_fresh_account_enables_submit(monkeypatch):
    engine = _engine_stub()
    original_account = SimpleNamespace(tag="orig")
    refreshed_account = SimpleNamespace(tag="fresh")
    initial = lt.CapacityCheck(
        can_submit=False,
        suggested_qty=2,
        reason="insufficient_buying_power",
    )
    retry = lt.CapacityCheck(
        can_submit=True,
        suggested_qty=2,
        reason=None,
    )
    monkeypatch.delenv("AI_TRADING_CAPACITY_REFRESH_RETRY_ENABLED", raising=False)
    engine._refresh_cycle_account = lambda: refreshed_account
    engine._account_with_cycle_capacity_reservation = (
        lambda account, *, side, closing_position: account
    )
    monkeypatch.setattr(lt, "_call_preflight_capacity", lambda *args, **kwargs: retry)

    resolved, resolved_account = engine._retry_capacity_precheck_with_fresh_account(
        capacity=initial,
        symbol="AAPL",
        side="buy",
        price_hint=123.45,
        quantity=2,
        broker=object(),
        account_snapshot=original_account,
        closing_position=False,
    )

    assert resolved.can_submit is True
    assert resolved.reason is None
    assert resolved_account is refreshed_account


def test_retry_capacity_precheck_with_fresh_account_skips_non_buying_power_reason(monkeypatch):
    engine = _engine_stub()
    account = SimpleNamespace(tag="orig")
    initial = lt.CapacityCheck(
        can_submit=False,
        suggested_qty=1,
        reason="rate_throttle_block",
    )
    engine._refresh_cycle_account = lambda: pytest.fail("unexpected refresh call")

    resolved, resolved_account = engine._retry_capacity_precheck_with_fresh_account(
        capacity=initial,
        symbol="AAPL",
        side="buy",
        price_hint=123.45,
        quantity=1,
        broker=object(),
        account_snapshot=account,
        closing_position=False,
    )

    assert resolved is initial
    assert resolved_account is account


def test_duplicate_intent_window(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setenv("AI_TRADING_INTENT_BLOCK_WHEN_OPEN_ORDER", "0")
    monkeypatch.setenv("AI_TRADING_DUPLICATE_INTENT_WINDOW_SEC", "60")
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])

    engine._record_order_intent("AAPL", "buy")

    clock["value"] = 130.0
    assert engine._should_suppress_duplicate_intent("AAPL", "buy") is True

    clock["value"] = 200.0
    assert engine._should_suppress_duplicate_intent("AAPL", "buy") is False


def test_duplicate_intent_window_preserves_sell_short(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setenv("AI_TRADING_INTENT_BLOCK_WHEN_OPEN_ORDER", "0")
    monkeypatch.setenv("AI_TRADING_DUPLICATE_INTENT_WINDOW_SEC", "60")
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])

    engine._record_order_intent("MSFT", "sell_short")

    clock["value"] = 130.0
    assert engine._should_suppress_duplicate_intent("MSFT", "sell_short") is True
    assert any(
        key[:2] == ("MSFT", "sell_short")
        for key in engine._recent_order_intents
    )


def test_duplicate_intent_suppressed_when_open_order_present(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_INTENT_BLOCK_WHEN_OPEN_ORDER", "1")
    monkeypatch.setenv("AI_TRADING_DUPLICATE_INTENT_WINDOW_SEC", "0")
    engine._open_order_qty_index = {"AAPL": (2.0, 0.0)}

    assert engine._should_suppress_duplicate_intent("AAPL", "buy") is True


def test_duplicate_intent_suppresses_sell_short_when_open_sell_order_present(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_INTENT_BLOCK_WHEN_OPEN_ORDER", "1")
    monkeypatch.setenv("AI_TRADING_DUPLICATE_INTENT_WINDOW_SEC", "0")
    engine._open_order_qty_index = {"MSFT": (0.0, 3.0)}

    assert engine._should_suppress_duplicate_intent("MSFT", "sell_short") is True


def test_symbol_reentry_cooldown_blocks_same_side_then_expires(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "120")

    engine._arm_symbol_reentry_cooldown_from_fill(symbol="AAPL", side="buy")
    allowed_before, _ = engine._symbol_reentry_cooldown_allows_opening(symbol="AAPL", side="sell")
    allowed_during, context_during = engine._symbol_reentry_cooldown_allows_opening(symbol="AAPL", side="buy")

    assert allowed_before is True
    assert allowed_during is False
    assert context_during["reason"] == "symbol_reentry_cooldown"

    clock["value"] = 260.0
    allowed_after, context_after = engine._symbol_reentry_cooldown_allows_opening(symbol="AAPL", side="buy")
    assert allowed_after is True
    assert context_after["reason"] == "cooldown_inactive"


def test_symbol_reentry_cooldown_relaxes_more_under_severe_precheck_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    clock = {"value": 200.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "120")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_RELAX_SCALE", "0.6")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEVERE_RELAX_SCALE",
        "0.3",
    )
    engine._precheck_failure_pressure_context = {
        "updated_at_mono": 180.0,
        "precheck_failure_count": 60,
        "precheck_detail_counts": {"symbol_reentry_cooldown": 54},
    }

    cooldown_seconds = engine._symbol_reentry_cooldown_seconds()

    assert cooldown_seconds < 72.0
    assert cooldown_seconds >= 30.0


def test_symbol_reentry_cooldown_tightens_under_adverse_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "90")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_REGIME_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_REGIME_REQUIRE_MARKET_OPEN",
        "1",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda now_utc=None: True)

    cooldown_seconds = engine._symbol_reentry_cooldown_seconds(
        symbol="PFE",
        side="buy",
        slippage_context={
            "breach_severity": "hard",
            "symbol_edge_capture_ratio": 0.04,
            "symbol_edge_samples": 10,
        },
        adverse_selection_context={"adverse_selection_risk_bps": 6.0},
        uncertainty_context={"uncertainty": 0.55},
    )

    assert cooldown_seconds > 90.0


def test_symbol_reentry_cooldown_relaxes_when_capture_good_and_uncertainty_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "90")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_REGIME_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_REGIME_REQUIRE_MARKET_OPEN",
        "1",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda now_utc=None: True)

    cooldown_seconds = engine._symbol_reentry_cooldown_seconds(
        symbol="IBM",
        side="buy",
        slippage_context={
            "breach_severity": "none",
            "symbol_edge_capture_ratio": 0.45,
            "symbol_edge_samples": 12,
        },
        adverse_selection_context={"adverse_selection_risk_bps": 0.4},
        uncertainty_context={"uncertainty": 0.12},
    )

    assert cooldown_seconds < 90.0
    assert cooldown_seconds >= 30.0


def test_opening_min_notional_relaxes_more_under_severe_precheck_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 200.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "200")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "0.5")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_SEVERE_RELAX_SCALE",
        "0.25",
    )
    engine._precheck_failure_pressure_context = {
        "updated_at_mono": 180.0,
        "precheck_failure_count": 60,
        "precheck_detail_counts": {"opening_min_notional": 54},
    }

    min_notional = engine._opening_min_notional_dollars()

    assert min_notional < 100.0
    assert min_notional >= 0.0


def test_opening_min_notional_relaxes_for_positive_capture_and_low_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "100")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_REGIME_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_ADAPTIVE_REQUIRE_MARKET_OPEN",
        "1",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda now_utc=None: True)

    min_notional = engine._opening_min_notional_dollars(
        symbol="AAPL",
        uncertainty_context={"uncertainty": 0.10, "session_regime": "opening"},
        slippage_context={
            "breach_severity": "none",
            "symbol_edge_capture_ratio": 0.40,
            "symbol_edge_samples": 10,
            "symbol_expected_edge_sum_bps": 8.0,
        },
    )

    assert min_notional < 100.0
    assert min_notional >= 0.0


def test_opening_min_notional_does_not_relax_when_capture_is_weak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "100")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_REGIME_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_ADAPTIVE_REQUIRE_MARKET_OPEN",
        "1",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda now_utc=None: True)

    min_notional = engine._opening_min_notional_dollars(
        symbol="AAPL",
        uncertainty_context={"uncertainty": 0.10, "session_regime": "opening"},
        slippage_context={
            "breach_severity": "none",
            "symbol_edge_capture_ratio": 0.05,
            "symbol_edge_samples": 10,
            "symbol_expected_edge_sum_bps": 8.0,
        },
    )

    assert min_notional == pytest.approx(100.0)


def test_opening_min_notional_can_relax_without_uncertainty_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "100")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_REGIME_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_ADAPTIVE_REQUIRE_MARKET_OPEN",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_ADAPTIVE_REQUIRE_UNCERTAINTY_CONTEXT",
        "0",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda now_utc=None: True)

    min_notional = engine._opening_min_notional_dollars(
        symbol="AAPL",
        uncertainty_context={},
        slippage_context={
            "breach_severity": "none",
            "symbol_edge_capture_ratio": 0.45,
            "symbol_edge_samples": 10,
            "symbol_expected_edge_sum_bps": 8.5,
        },
    )

    assert min_notional < 100.0
    assert min_notional >= 0.0


def test_opening_min_notional_autosizes_quantity_when_near_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "60")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_AUTOSIZE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_AUTOSIZE_MAX_MULT", "3.0")

    order: dict[str, Any] = {
        "symbol": "MDLZ",
        "side": "buy",
        "quantity": 1,
        "price_hint": 58.8,
    }
    allowed, context = engine._opening_min_notional_allows_order(order)

    assert allowed is True
    assert context["reason"] == "autosized_to_min_notional"
    assert int(order["quantity"]) == 2
    assert float(context["required_qty_multiplier"]) >= 2.0


def test_opening_min_notional_autosize_respects_max_multiplier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "60")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_AUTOSIZE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_AUTOSIZE_MAX_MULT", "1.5")

    order: dict[str, Any] = {
        "symbol": "MDLZ",
        "side": "buy",
        "quantity": 1,
        "price_hint": 58.8,
    }
    allowed, context = engine._opening_min_notional_allows_order(order)

    assert allowed is False
    assert context["reason"] == "opening_min_notional"
    assert int(order["quantity"]) == 1


def test_opening_min_notional_allows_near_threshold_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "60")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_RELAX_SCALE", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_AUTOSIZE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL_NEAR_TOLERANCE_PCT", "0.03")

    order: dict[str, Any] = {
        "symbol": "MDLZ",
        "side": "buy",
        "quantity": 1,
        "price_hint": 58.8,
    }
    allowed, context = engine._opening_min_notional_allows_order(order)

    assert allowed is True
    assert context["reason"] == "near_min_notional_tolerance"
    assert int(order["quantity"]) == 1


def test_submit_market_order_uses_precheck_adjusted_quantity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.shadow_mode = True
    engine.is_initialized = True
    engine.stats = engine._default_stats_state()
    engine.trading_client = None

    monkeypatch.setattr(engine, "_refresh_settings", lambda: None)
    monkeypatch.setattr(engine, "_warmup_data_only_mode_active", lambda: False)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_kwargs: False)
    monkeypatch.setattr(engine, "_pre_execution_checks", lambda: True)
    monkeypatch.setattr(engine, "_ensure_initialized", lambda: True)
    monkeypatch.setattr(
        engine,
        "_resolve_capacity_account_snapshot",
        lambda _broker, snapshot: snapshot,
    )
    monkeypatch.setattr(
        engine,
        "_pre_execution_order_checks",
        lambda order: (
            order.update({"quantity": 3, "qty": 3}) or True
        ),
    )
    monkeypatch.setattr(
        lt,
        "_short_sale_precheck",
        lambda *_args, **_kwargs: (True, {}, None),
    )

    result = engine.submit_market_order(
        "AAPL",
        "buy",
        1,
        price_hint=20.0,
        client_order_id="cid-market-precheck",
    )

    assert isinstance(result, dict)
    assert result["status"] == "shadow"
    assert result["quantity"] == 3


def test_submit_limit_order_uses_precheck_adjusted_quantity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.shadow_mode = True
    engine.is_initialized = True
    engine.stats = engine._default_stats_state()
    engine.trading_client = None

    monkeypatch.setattr(engine, "_refresh_settings", lambda: None)
    monkeypatch.setattr(engine, "_warmup_data_only_mode_active", lambda: False)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_kwargs: False)
    monkeypatch.setattr(engine, "_pre_execution_checks", lambda: True)
    monkeypatch.setattr(engine, "_ensure_initialized", lambda: True)
    monkeypatch.setattr(
        engine,
        "_resolve_capacity_account_snapshot",
        lambda _broker, snapshot: snapshot,
    )
    monkeypatch.setattr(
        engine,
        "_pre_execution_order_checks",
        lambda order: (
            order.update({"quantity": 4, "qty": 4}) or True
        ),
    )
    monkeypatch.setattr(
        lt,
        "_short_sale_precheck",
        lambda *_args, **_kwargs: (True, {}, None),
    )

    result = engine.submit_limit_order(
        "AAPL",
        "buy",
        1,
        20.0,
        price_hint=20.0,
        client_order_id="cid-limit-precheck",
    )

    assert isinstance(result, dict)
    assert result["status"] == "shadow"
    assert result["quantity"] == 4


def test_precheck_guardrail_relax_disables_when_edge_capture_degrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 200.0)
    engine._precheck_failure_pressure_context = {
        "updated_at_mono": 190.0,
        "precheck_failure_count": 60,
        "precheck_detail_counts": {"symbol_reentry_cooldown": 54},
        "filled_realized_edge_samples": 12,
        "filled_edge_capture_ratio": 0.04,
        "filled_realized_net_edge_bps": -0.2,
    }

    scale = engine._precheck_guardrail_relax_scale(
        detail="symbol_reentry_cooldown",
        default_scale=0.6,
        severe_scale=0.3,
    )

    assert scale == pytest.approx(1.0)


def test_cycle_intent_reservation_dedupes_symbol_side():
    engine = _engine_stub()

    assert engine._reserve_cycle_intent("AAPL", "buy") is True
    assert engine._reserve_cycle_intent("AAPL", "buy") is False
    assert engine._reserve_cycle_intent("AAPL", "sell") is True
    assert engine._reserve_cycle_intent("AAPL", "sell_short") is True
    assert engine._reserve_cycle_intent("AAPL", "sell_short") is False


def test_order_pacing_cap_warning_cooldown(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CAP_LOG_COOLDOWN_SEC", "300")

    assert engine._should_emit_order_pacing_cap_log(now_ts=100.0) is True
    assert engine._should_emit_order_pacing_cap_log(now_ts=200.0) is False
    assert engine._should_emit_order_pacing_cap_log(now_ts=401.0) is True


def test_order_pacing_cap_warning_cooldown_zero_disables(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CAP_LOG_COOLDOWN_SEC", "0")

    assert engine._should_emit_order_pacing_cap_log(now_ts=100.0) is True
    assert engine._should_emit_order_pacing_cap_log(now_ts=101.0) is True


def test_order_pacing_cap_log_level_warmup(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_WARMUP_MODE", "1")
    assert engine._order_pacing_cap_log_level() == "info"


def test_order_pacing_cap_log_level_runtime(monkeypatch):
    engine = _engine_stub()
    monkeypatch.delenv("AI_TRADING_WARMUP_MODE", raising=False)
    assert engine._order_pacing_cap_log_level() == "warning"


def test_execution_phase_gate_blocks_open_orders(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "reconcile"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")

    allowed, detail = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed is False
    assert detail == "phase=reconcile"


def test_execution_phase_gate_allows_closing_orders(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "reconcile"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")

    allowed, detail = engine._execution_phase_allows_submits(closing_position=True)

    assert allowed is True
    assert detail is None


def test_broker_sync_unknown_blocks_openings_but_allows_reductions(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    engine._broker_open_orders_unknown = True
    engine._broker_positions_unknown = False
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")

    opening_allowed, opening_detail = engine._execution_phase_allows_submits(
        closing_position=False,
    )
    reduction_allowed, reduction_detail = engine._execution_phase_allows_submits(
        closing_position=True,
    )

    assert opening_allowed is False
    assert opening_detail == "broker_sync_unknown components=open_orders"
    assert reduction_allowed is True
    assert reduction_detail is None


@pytest.mark.parametrize(
    ("statuses", "expected_detail"),
    [
        (["SUBMITTING"], "oms_submit_outcome_unresolved"),
        (["PENDING_SUBMIT", "SUBMITTED"], None),
        ([], None),
    ],
)
def test_unresolved_oms_submission_blocks_new_openings_only(
    monkeypatch, statuses, expected_detail
):
    engine = _engine_stub()
    engine.execution_mode = "paper"
    engine.order_manager = SimpleNamespace(
        _intent_store=SimpleNamespace(
            get_open_intents=lambda: [SimpleNamespace(status=status) for status in statuses]
        )
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "0")

    opening_allowed, opening_detail = engine._execution_phase_allows_submits(
        closing_position=False,
    )
    reduction_allowed, reduction_detail = engine._execution_phase_allows_submits(
        closing_position=True,
    )

    assert opening_allowed is (expected_detail is None)
    assert opening_detail == expected_detail
    assert reduction_allowed is True
    assert reduction_detail is None


def test_unreadable_oms_intents_fail_closed_for_openings(monkeypatch):
    engine = _engine_stub()
    engine.order_manager = SimpleNamespace(
        _intent_store=SimpleNamespace(get_open_intents=lambda: (_ for _ in ()).throw(OSError("db unavailable")))
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "0")

    assert engine._execution_phase_allows_submits(closing_position=False) == (
        False,
        "oms_intent_status_unavailable",
    )
    assert engine._execution_phase_allows_submits(closing_position=True) == (True, None)


def test_live_openings_require_oms_intent_store(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"
    engine.order_manager = SimpleNamespace(_intent_store=None)
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "0")

    assert engine._execution_phase_allows_submits(closing_position=False) == (
        False,
        "oms_intent_store_unavailable",
    )


def test_execution_phase_gate_blocks_open_orders_during_eod_flatten_window(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setattr(
        engine,
        "_eod_flatten_window_blocks_openings",
        lambda: (
            True,
            "eod_flatten_window lead_seconds=300 session_close=2026-04-20T16:00:00-04:00",
        ),
    )

    allowed, detail = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed is False
    assert detail is not None
    assert detail.startswith("eod_flatten_window")


def test_execution_phase_gate_allows_closing_orders_during_eod_flatten_window(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setattr(
        engine,
        "_eod_flatten_window_blocks_openings",
        lambda: (
            True,
            "eod_flatten_window lead_seconds=300 session_close=2026-04-20T16:00:00-04:00",
        ),
    )

    allowed, detail = engine._execution_phase_allows_submits(closing_position=True)

    assert allowed is True
    assert detail is None


def test_live_eod_flatten_window_uses_early_close_calendar(monkeypatch):
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    now_et = datetime(2025, 11, 28, 12, 56, tzinfo=ZoneInfo("America/New_York"))

    active, context = lt._eod_flatten_window_active(now_et)

    assert active is True
    assert context["reason"] == "session_close_window"
    assert context["session_close"].startswith("2025-11-28T13:00:00")


def test_opening_provider_guard_blocks_openings_when_provider_degraded(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setattr(engine, "_opening_provider_guard_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_opening_provider_guard_elapsed_seconds",
        lambda: 120.0,
    )
    monkeypatch.setattr(
        lt.runtime_state,
        "observe_data_provider_state",
        lambda: {
            "status": "degraded",
            "active": "yahoo",
            "using_backup": True,
            "safe_mode": False,
        },
    )
    monkeypatch.setattr(lt.provider_monitor, "is_disabled", lambda _provider: False)
    monkeypatch.setattr(lt, "is_safe_mode_active", lambda: False)

    allowed, detail = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed is False
    assert detail is not None
    assert "opening_provider_guard" in detail


def test_opening_provider_guard_allows_openings_when_provider_healthy(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_PROVIDER_READY_MIN_SEC", "0")
    monkeypatch.setattr(engine, "_opening_provider_guard_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_opening_provider_guard_elapsed_seconds",
        lambda: 120.0,
    )
    monkeypatch.setattr(
        lt.runtime_state,
        "observe_data_provider_state",
        lambda: {
            "status": "healthy",
            "active": "alpaca",
            "using_backup": False,
            "safe_mode": False,
        },
    )
    monkeypatch.setattr(lt.provider_monitor, "is_disabled", lambda _provider: False)
    monkeypatch.setattr(lt, "is_safe_mode_active", lambda: False)

    allowed, detail = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed is True
    assert detail is None


def test_opening_provider_guard_treats_broker_nbbo_as_primary(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_PROVIDER_READY_MIN_SEC", "0")
    monkeypatch.setattr(engine, "_opening_provider_guard_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_opening_provider_guard_elapsed_seconds",
        lambda: 120.0,
    )
    monkeypatch.setattr(
        lt.runtime_state,
        "observe_data_provider_state",
        lambda: {
            "status": "healthy",
            "active": "broker_nbbo",
            "using_backup": False,
            "safe_mode": False,
        },
    )
    monkeypatch.setattr(lt.provider_monitor, "is_disabled", lambda _provider: False)
    monkeypatch.setattr(lt, "is_safe_mode_active", lambda: False)

    allowed, detail = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed is True
    assert detail is None


def test_opening_provider_guard_requires_readiness_warmup(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monotonic_clock = {"value": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: monotonic_clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_PROVIDER_READY_MIN_SEC", "30")
    monkeypatch.setattr(engine, "_opening_provider_guard_enabled", lambda: True)
    monkeypatch.setattr(engine, "_opening_provider_guard_elapsed_seconds", lambda: 120.0)
    monkeypatch.setattr(
        lt.runtime_state,
        "observe_data_provider_state",
        lambda: {
            "status": "healthy",
            "active": "alpaca",
            "using_backup": False,
            "safe_mode": False,
            "quote_fresh_ms": 300.0,
            "updated": datetime.now(UTC).isoformat(),
        },
    )
    monkeypatch.setattr(lt.provider_monitor, "is_disabled", lambda _provider: False)
    monkeypatch.setattr(lt, "is_safe_mode_active", lambda: False)

    allowed_first, detail_first = engine._execution_phase_allows_submits(closing_position=False)
    monotonic_clock["value"] = 140.0
    allowed_second, detail_second = engine._execution_phase_allows_submits(closing_position=False)

    assert allowed_first is False
    assert detail_first is not None and "provider_readiness_warmup" in detail_first
    assert allowed_second is True
    assert detail_second is None


def test_pre_execution_order_checks_blocks_openings_when_exposure_overloaded(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BLOCK_OPENINGS", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BP_MIN_RATIO", "0.03")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "1.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "0.35")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 5,
        "client_order_id": "cid-1",
        "closing_position": False,
        "account_snapshot": {
            "equity": 100000,
            "buying_power": 500,
            "long_market_value": 150000,
            "short_market_value": 80000,
        },
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_prepared_report_still_checked_at_initial_gate(monkeypatch, tmp_path):
    engine = _engine_stub()
    monkeypatch.setattr(engine, "_runtime_trade_history_path", lambda: tmp_path / "trade.parquet")
    monkeypatch.setattr(engine, "_runtime_boundaries_path", lambda: tmp_path / "positions.jsonl")
    engine.execution_mode = "paper"
    engine.trading_client = object()
    monkeypatch.setattr(lt, "_resolve_bool_env", lambda key: True)
    monkeypatch.setattr(engine, "_enforce_opposite_side_policy", lambda *a, **k: (True, None))
    monkeypatch.setattr(engine, "_resolve_exposure_normalization_settings", lambda: {"block_openings": False})
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda account: None)
    decisions = iter([(False, {"reason": "blocked"})])
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", lambda: next(decisions))
    engine.prepare_paper_entry_report("AAPL")
    order = {"symbol": "AAPL", "side": "buy", "quantity": 1, "account_snapshot": {}}
    stages = {}
    token = lt._initial_probe.set((order, stages))
    try:
        assert not engine._pre_execution_order_checks(order)
    finally:
        lt._initial_probe.reset(token)
    assert engine._last_pre_execution_order_check_failure["reason"] == "runtime_gonogo_gate"
    assert stages.keys() == {"initial_opposite_side", "initial_account_exposure", "initial_gonogo"}
    assert min(stages.values()) >= 0


def test_pre_execution_order_checks_blocks_openings_on_launch_profile_gate(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda _account: None)
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", lambda: (True, {}))
    monkeypatch.setattr(
        lt,
        "evaluate_launch_profile_order",
        lambda *_args, **_kwargs: (
            False,
            {"profile": "live_restricted", "reasons": ["notional_cap_exceeded"]},
        ),
    )
    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 5,
        "client_order_id": "cid-launch-profile",
        "closing_position": False,
        "account_snapshot": {"equity": 100000, "buying_power": 100000},
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    failure = engine._last_pre_execution_order_check_failure
    assert failure["reason"] == "launch_profile_gate"
    assert failure["context"]["profile"] == "live_restricted"
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_pre_execution_order_checks_blocks_openings_on_regime_entry_throttle(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_REGIME_ENTRY_THROTTLE_ENABLED", "1")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda _account: None)
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", lambda: (True, {}))
    monkeypatch.setattr(
        lt,
        "evaluate_launch_profile_order",
        lambda *_args, **_kwargs: (True, {"profile": "live_canary"}),
    )
    monkeypatch.setattr(
        lt,
        "evaluate_regime_entry_throttle",
        lambda *_args, **_kwargs: {
            "action": "block_new_entries",
            "qty_scale": 0.0,
            "reasons": ["sample_insufficient"],
        },
    )
    order = {
        "symbol": "AMZN",
        "side": "buy",
        "quantity": 5,
        "client_order_id": "cid-regime-throttle",
        "closing_position": False,
        "account_snapshot": {"equity": 100000, "buying_power": 100000},
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    failure = engine._last_pre_execution_order_check_failure
    assert failure["reason"] == "regime_entry_throttle"
    assert failure["context"]["action"] == "block_new_entries"
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_pre_execution_order_checks_passes_broker_exposure_to_launch_profile_gate(monkeypatch):
    engine = _engine_stub()
    engine._broker_sync = SimpleNamespace(
        positions=(SimpleNamespace(symbol="AAPL", qty="3", market_price="100"),),
        open_orders=(SimpleNamespace(symbol="MSFT", qty="1", limit_price="50"),),
    )
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda _account: None)
    monkeypatch.setattr(engine, "_get_account_snapshot", lambda: {"equity": 1000})
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", lambda: (True, {}))
    captured: dict[str, Any] = {}

    def _capture_launch_profile_order(order, **_kwargs):
        captured.update(dict(order))
        return False, {"profile": "live_canary", "reasons": ["max_gross_exposure_exceeded"]}

    monkeypatch.setattr(lt, "evaluate_launch_profile_order", _capture_launch_profile_order)
    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 1,
        "price_hint": 100.0,
        "client_order_id": "cid-launch-profile-exposure",
        "closing_position": False,
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    assert captured["account_snapshot"] == {"equity": 1000}
    assert captured["positions"] == engine._broker_sync.positions
    assert captured["open_orders"] == engine._broker_sync.open_orders


def test_live_precheck_replaces_caller_exposure_with_new_broker_snapshot(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"
    broker_positions = (SimpleNamespace(symbol="AAPL", qty="3", market_price="100"),)
    broker_orders = (SimpleNamespace(symbol="MSFT", qty="1", limit_price="50"),)
    sync_calls: list[str] = []
    engine.synchronize_broker_state = lambda: (sync_calls.append("synced") or SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=broker_positions, open_orders=broker_orders,
    ))
    engine._refresh_cycle_account = lambda: {"id": "broker-account", "equity": 1000}
    monkeypatch.setattr(engine, "_enforce_opposite_side_policy", lambda *_args, **_kwargs: (True, None))
    monkeypatch.setattr(engine, "_resolve_exposure_normalization_settings", lambda: {"block_openings": False})
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda _account: None)
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", lambda: (True, {}))
    captured: dict[str, Any] = {}

    def _capture(order, **kwargs):
        captured.update(order)
        captured["evaluated_execution_mode"] = kwargs["execution_mode"]
        return False, {"profile": "live_canary", "reasons": ["test_stop"]}

    monkeypatch.setattr(lt, "evaluate_launch_profile_order", _capture)
    order = {"symbol": "AAPL", "side": "buy", "quantity": 1,
             "client_order_id": "live-snapshot", "closing_position": False,
             "positions": [], "open_orders": [], "account_snapshot": {"id": "caller"},
             "daily_loss_state": {"daily_loss_abs": 0},
             "loss_state": {"realized_pnl": 100}}

    assert engine._pre_execution_order_checks(order) is False
    assert sync_calls == ["synced"]
    assert captured["positions"] == broker_positions
    assert captured["open_orders"] == broker_orders
    assert captured["account_snapshot"]["id"] == "broker-account"
    assert captured["evaluated_execution_mode"] == "live"
    assert "daily_loss_state" not in captured
    assert "loss_state" not in captured


def test_live_precheck_blocks_stale_broker_state_before_launch_gate(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"
    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=False, positions_fresh=True, open_orders_fresh=True,
        positions=(), open_orders=(),
    )
    engine._refresh_cycle_account = lambda: {"id": "broker-account", "equity": 1000}
    monkeypatch.setattr(engine, "_enforce_opposite_side_policy", lambda *_args, **_kwargs: (True, None))
    monkeypatch.setattr(lt, "evaluate_launch_profile_order", lambda *_args, **_kwargs: pytest.fail("launch gate reached"))

    assert engine._pre_execution_order_checks({
        "symbol": "AAPL", "side": "buy", "quantity": 1,
        "client_order_id": "live-stale", "closing_position": False,
    }) is False
    assert engine._last_pre_execution_order_check_failure["reason"] == "live_broker_snapshot_unavailable"


def test_pre_execution_order_checks_blocks_openings_for_symbol_reentry_cooldown(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "300")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "0")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})
    engine._arm_symbol_reentry_cooldown_from_fill(symbol="AAPL", side="buy")

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 1,
        "price_hint": "200.0",
        "client_order_id": "cid-1",
        "closing_position": False,
        "account_snapshot": {},
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_pre_execution_order_checks_blocks_openings_for_symbol_slippage_budget(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "0")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        engine,
        "_symbol_intraday_slippage_budget_allows_opening",
        lambda **_: (
            False,
            {
                "enabled": True,
                "reason": "symbol_intraday_slippage_drag_breach",
                "symbol": "AAPL",
            },
        ),
    )

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 1,
        "price_hint": "200.0",
        "client_order_id": "cid-1",
        "closing_position": False,
        "account_snapshot": {},
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is False
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_pre_execution_order_checks_autosizes_openings_below_min_notional(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "250")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 1,
        "price_hint": "120.0",
        "client_order_id": "cid-1",
        "closing_position": False,
        "account_snapshot": {},
    }

    allowed = engine._pre_execution_order_checks(order)

    assert allowed is True
    assert int(str(order["quantity"])) == 3
    if "qty" in order:
        assert int(str(order["qty"])) == 3
    assert engine.stats.get("capacity_skips", 0) == 0
    assert engine.stats.get("skipped_orders", 0) == 0


def test_resolve_exposure_normalization_settings_uses_runtime_env(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BLOCK_OPENINGS", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BP_MIN_RATIO", "0.05")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "3.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "2.2")

    settings = engine._resolve_exposure_normalization_settings()

    assert settings["block_openings"] is False
    assert settings["bp_min_ratio"] == pytest.approx(0.05)
    assert settings["max_gross_to_equity"] == pytest.approx(3.0)
    assert settings["max_net_to_equity"] == pytest.approx(2.2)


def test_prioritize_losing_short_reduction_targets_largest_losses(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_MAX_ACTIONS", "2")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_FRACTION", "0.5")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_COOLDOWN_SEC", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BP_MIN_RATIO", "0.03")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "1.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "0.35")

    submitted: list[tuple[str, int]] = []

    def _submit_cover_order(symbol: str, qty: int) -> bool:
        submitted.append((symbol, qty))
        return True

    monkeypatch.setattr(engine, "_submit_cover_order", _submit_cover_order)

    actions = engine._prioritize_losing_short_reduction(
        positions=[
            {"symbol": "AAA", "side": "short", "qty": 10, "current_price": 50.0, "unrealized_intraday_pl": -100.0},
            {"symbol": "BBB", "side": "short", "qty": 8, "current_price": 80.0, "unrealized_intraday_pl": -50.0},
            {"symbol": "CCC", "side": "short", "qty": 12, "current_price": 40.0, "unrealized_intraday_pl": -200.0},
            {"symbol": "DDD", "side": "short", "qty": 5, "current_price": 25.0, "unrealized_intraday_pl": 20.0},
        ],
        account_snapshot={
            "equity": 100000,
            "buying_power": 1000,
            "long_market_value": 90000,
            "short_market_value": 140000,
        },
    )

    assert actions == 2
    assert submitted[0][0] == "CCC"
    assert submitted[1][0] == "AAA"


def test_submit_cover_order_uses_market_order_request(monkeypatch):
    engine = _engine_stub()

    class MarketReq:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            for key, value in kwargs.items():
                setattr(self, key, value)

    class LimitReq:
        pass

    class Client:
        def __init__(self):
            self.calls: list[dict[str, Any]] = []

        def submit_order(self, **kwargs):
            self.calls.append(dict(kwargs))
            return SimpleNamespace(id="cover-1")

    client = Client()
    engine.trading_client = client
    monkeypatch.setattr(engine, "_position_quantity", lambda _symbol: -7)
    monkeypatch.setattr(lt, "MarketOrderRequest", MarketReq)
    monkeypatch.setattr(lt, "LimitOrderRequest", LimitReq)
    monkeypatch.setattr(lt, "OrderSide", SimpleNamespace(BUY="buy"))
    monkeypatch.setattr(lt, "TimeInForce", SimpleNamespace(DAY="day"))

    assert engine._submit_cover_order("AAPL", 3) is True

    assert len(client.calls) == 1
    assert set(client.calls[0]) == {"order_data"}
    req = client.calls[0]["order_data"]
    assert req.symbol == "AAPL"
    assert req.qty == 3
    assert req.side == "buy"
    assert req.time_in_force == "day"
    assert not hasattr(req, "reduce_only")


def test_live_cover_uses_fresh_broker_truth_and_durable_identity(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"
    events: list[str] = []

    class MarketReq:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class Client:
        def submit_order(self, *, order_data):
            events.append("broker_submit")
            assert order_data.qty == 2
            return SimpleNamespace(id="broker-cover", client_order_id=order_data.client_order_id,
                                   status="new", filled_qty="0")

    class Store:
        def get_open_intents(self):
            return []

    def _begin(**kwargs):
        events.append("durable_claim")
        assert kwargs["metadata"]["account_id"] == "account-1"
        return kwargs["intent_id"]

    def _sync(**kwargs):
        events.append("durable_ack")
        assert kwargs["order_id"] == "broker-cover"
        return kwargs["intent_id"]

    engine.trading_client = Client()
    engine.order_manager = SimpleNamespace(_intent_store=Store(),
                                           begin_external_order_lifecycle=_begin,
                                           sync_external_order_state=_sync)
    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=(),
    )
    engine._refresh_cycle_account = lambda: {"id": "account-1"}
    engine._assert_submit_owner = lambda: events.append("owner_checked")
    monkeypatch.setattr(lt, "MarketOrderRequest", MarketReq)
    monkeypatch.setattr(lt, "OrderSide", SimpleNamespace(BUY="buy"))
    monkeypatch.setattr(lt, "TimeInForce", SimpleNamespace(DAY="day"))

    assert engine._submit_cover_order("AAPL", 2) is True
    assert events == ["durable_claim", "owner_checked", "broker_submit", "durable_ack"]
    assert engine._last_cover_order_quantity == 2


def test_live_cover_blocks_stale_broker_or_unresolved_intent_before_submit():
    engine = _engine_stub()
    engine.execution_mode = "live"
    calls: list[str] = []
    engine.trading_client = SimpleNamespace(submit_order=lambda **_kwargs: calls.append("submit"))
    engine._position_tracker = {"AAPL": -3}
    engine._refresh_cycle_account = lambda: {"id": "account-1"}
    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=False, positions_fresh=False, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=(),
    )
    assert engine._submit_cover_order("AAPL", 2) is False
    assert calls == []

    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="-3", side="long"),),
        open_orders=(),
    )
    assert engine._submit_cover_order("AAPL", 2) is False
    assert calls == []

    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=(SimpleNamespace(symbol="AAPL"),),
    )
    assert engine._submit_cover_order("AAPL", 2) is False
    assert calls == []

    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=None,
    )
    assert engine._submit_cover_order("AAPL", 2) is False
    assert calls == []

    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=(),
    )
    engine.order_manager = SimpleNamespace(
        _intent_store=SimpleNamespace(get_open_intents=lambda: [SimpleNamespace(symbol="AAPL")]),
        begin_external_order_lifecycle=lambda **_kwargs: calls.append("claim"),
    )
    assert engine._submit_cover_order("AAPL", 2) is False
    assert calls == []


@pytest.mark.parametrize("error_kind", ["timeout", "native_504"])
def test_live_cover_lost_broker_response_keeps_intent_unresolved(monkeypatch, error_kind):
    engine = _engine_stub()
    engine.execution_mode = "live"
    attempts: list[str] = []
    unresolved: list[Any] = []

    class Store:
        def get_open_intents(self):
            return list(unresolved)

    def _begin(**kwargs):
        unresolved.append(SimpleNamespace(symbol="AAPL", intent_id=kwargs["intent_id"]))
        return kwargs["intent_id"]

    def _submit(*, order_data):
        attempts.append(order_data.client_order_id)
        if error_kind == "native_504":
            response = SimpleNamespace(status_code=504)
            raise NativeAlpacaAPIError(
                json.dumps({"code": 50410000, "message": "request timed out"}),
                HTTPError("http_504", response=response),
            )
        raise TimeoutError("accepted response lost")

    class MarketReq:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    engine.trading_client = SimpleNamespace(submit_order=_submit)
    engine.order_manager = SimpleNamespace(
        _intent_store=Store(), begin_external_order_lifecycle=_begin,
        record_external_submit_error=lambda **_kwargs: pytest.fail("uncertain intent reset"),
    )
    engine.synchronize_broker_state = lambda: SimpleNamespace(
        fresh=True, positions_fresh=True, open_orders_fresh=True,
        positions=(SimpleNamespace(symbol="AAPL", qty="3", side="short"),),
        open_orders=(),
    )
    engine._refresh_cycle_account = lambda: {"id": "account-1"}
    engine._assert_submit_owner = lambda: None
    monkeypatch.setattr(lt, "MarketOrderRequest", MarketReq)
    monkeypatch.setattr(lt, "OrderSide", SimpleNamespace(BUY="buy"))
    monkeypatch.setattr(lt, "TimeInForce", SimpleNamespace(DAY="day"))

    assert engine._submit_cover_order("AAPL", 2) is False
    assert engine._submit_cover_order("AAPL", 2) is False
    assert len(attempts) == 1
    assert len(unresolved) == 1


def test_order_flip_blocks_unconfirmed_cancellation(monkeypatch):
    engine = _engine_stub()
    order = SimpleNamespace(id="sell-1", side="sell", status="open")
    monkeypatch.setattr(engine, "_list_open_orders_for_symbol", lambda _: [order])
    monkeypatch.setattr(engine, "_order_flip_mode", lambda: "cancel_then_submit")
    monkeypatch.setattr(engine, "_cancel_opposite_orders", lambda *a, **kw: [])
    allowed, payload = engine._enforce_opposite_side_policy(
        "AAPL", "buy", 4, closing_position=False, client_order_id="cid-1",
    )
    assert allowed is False
    assert payload["reason"] == "opposite_cancellation_unconfirmed"


def test_cover_then_long_blocks_when_cover_submit_fails(monkeypatch):
    engine = _engine_stub()
    order = SimpleNamespace(id="sell-1", side="sell", status="open")
    monkeypatch.setattr(engine, "_list_open_orders_for_symbol", lambda _symbol: [order])
    monkeypatch.setattr(engine, "_order_flip_mode", lambda: "cover_then_long")
    monkeypatch.setattr(engine, "_cancel_opposite_orders", lambda *_args, **_kwargs: ["sell-1"])
    monkeypatch.setattr(engine, "_submit_cover_order", lambda *_args, **_kwargs: False)

    allowed, payload = engine._enforce_opposite_side_policy(
        "AAPL",
        "buy",
        4,
        closing_position=False,
        client_order_id="cid-1",
    )

    assert allowed is False
    assert payload == {
        "status": "skipped",
        "reason": "cover_order_failed",
        "policy": "cover_then_long",
        "symbol": "AAPL",
    }


def test_prioritize_short_reduction_enabled_by_default(monkeypatch):
    engine = _engine_stub()
    monkeypatch.delenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_ENABLED", raising=False)
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_MAX_ACTIONS", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_FRACTION", "0.5")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_COOLDOWN_SEC", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "1.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "0.35")

    submitted: list[tuple[str, int]] = []

    def _submit_cover_order(symbol: str, qty: int) -> bool:
        submitted.append((symbol, qty))
        return True

    monkeypatch.setattr(engine, "_submit_cover_order", _submit_cover_order)

    actions = engine._prioritize_losing_short_reduction(
        positions=[
            {"symbol": "AAA", "side": "short", "qty": 10, "current_price": 50.0, "unrealized_intraday_pl": -100.0},
        ],
        account_snapshot={
            "equity": 100000,
            "buying_power": 1000,
            "long_market_value": 90000,
            "short_market_value": 140000,
        },
    )

    assert actions == 1
    assert submitted == [("AAA", 5)]


def test_prioritize_short_reduction_handles_positionside_short(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_REQUIRE_LOSS", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_MAX_ACTIONS", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_COOLDOWN_SEC", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_MIN_NOTIONAL", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "1.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "0.35")

    submitted: list[tuple[str, int]] = []

    def _submit_cover_order(symbol: str, qty: int) -> bool:
        submitted.append((symbol, qty))
        return True

    monkeypatch.setattr(engine, "_submit_cover_order", _submit_cover_order)

    actions = engine._prioritize_losing_short_reduction(
        positions=[
            {
                "symbol": "ABC",
                "side": "PositionSide.SHORT",
                "qty": 10,
                "current_price": 20.0,
                "unrealized_intraday_pl": -25.0,
            }
        ],
        account_snapshot={
            "equity": 100000,
            "buying_power": 1000,
            "long_market_value": 90000,
            "short_market_value": 140000,
        },
    )

    assert actions == 1
    assert submitted and submitted[0][0] == "ABC"


def test_prioritize_short_reduction_can_ignore_loss_filter(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_SHORTS_REQUIRE_LOSS", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_MAX_ACTIONS", "2")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_FRACTION", "0.5")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_REDUCE_COOLDOWN_SEC", "0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_GROSS_TO_EQUITY", "1.0")
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_MAX_NET_TO_EQUITY", "0.35")

    submitted: list[tuple[str, int]] = []

    def _submit_cover_order(symbol: str, qty: int) -> bool:
        submitted.append((symbol, qty))
        return True

    monkeypatch.setattr(engine, "_submit_cover_order", _submit_cover_order)

    actions = engine._prioritize_losing_short_reduction(
        positions=[
            {"symbol": "AAA", "side": "short", "qty": 10, "current_price": 50.0, "unrealized_intraday_pl": 25.0},
            {"symbol": "BBB", "side": "short", "qty": 8, "current_price": 80.0, "unrealized_intraday_pl": 10.0},
        ],
        account_snapshot={
            "equity": 100000,
            "buying_power": 1000,
            "long_market_value": 90000,
            "short_market_value": 140000,
        },
    )

    assert actions == 2
    assert submitted[0][0] == "BBB"
    assert submitted[1][0] == "AAA"


def _write_runtime_gonogo_artifacts(
    *,
    root: Path,
    trade_rows: list[dict[str, Any]],
    gate_summary: dict[str, Any],
) -> None:
    runtime_dir = root / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "trade_history.json").write_text(
        json.dumps(trade_rows),
        encoding="utf-8",
    )
    (runtime_dir / "gate_effectiveness_summary.json").write_text(
        json.dumps(gate_summary),
        encoding="utf-8",
    )


def test_runtime_gonogo_precheck_blocks_openings_when_gate_fails(monkeypatch, tmp_path):
    engine = _engine_stub()
    _write_runtime_gonogo_artifacts(
        root=tmp_path,
        trade_rows=[{"symbol": "AAPL", "side": "buy", "pnl": -10.0}],
        gate_summary={
            "total_records": 10,
            "total_accepted_records": 7,
            "total_rejected_records": 3,
            "total_expected_net_edge_bps": 0.0,
        },
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BLOCK_OPENINGS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_CLOSED_TRADES", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_PROFIT_FACTOR", "1.1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PROFIT_FACTOR_GATE",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE", "0.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_NET_PNL", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE", "0.05")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_USED_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOOKBACK_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_GATE_VALID", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_TRADE_FILL_SOURCE", "all")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION",
        "0",
    )
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )

    allowed = engine._pre_execution_order_checks(
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 5,
            "client_order_id": "cid-gonogo-fail",
            "closing_position": False,
            "account_snapshot": {
                "equity": 100000,
                "buying_power": 20000,
                "long_market_value": 20000,
                "short_market_value": 10000,
            },
        }
    )

    assert allowed is False
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_runtime_gonogo_monitor_only_for_paper_mode_by_default(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"
    _write_runtime_gonogo_artifacts(
        root=tmp_path,
        trade_rows=[{"symbol": "AAPL", "side": "buy", "pnl": -10.0}],
        gate_summary={
            "total_records": 10,
            "total_accepted_records": 7,
            "total_rejected_records": 3,
            "total_expected_net_edge_bps": 0.0,
        },
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.delenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", raising=False)

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert context["enabled"] is True
    assert context["enforced"] is False
    assert context["reason"] == "paper_mode_monitor_only"
    assert context["execution_mode"] == "paper"


def test_runtime_gonogo_passes_fresh_paper_position_bundle_to_report(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"
    boundaries = tmp_path / "runtime" / "broker_position_boundaries.jsonl"
    boundaries.parent.mkdir(parents=True)
    boundaries.write_text("{}\n")
    evidence = tmp_path / "runtime" / "verified_position_evidence" / "bundle.json"
    seen: dict[str, Any] = {}

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION", "1")
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")

    from alpaca.trading import client as trading_client
    from ai_trading.tools import broker_accounting_evidence as broker_evidence
    from ai_trading.tools import runtime_performance_report as runtime_report

    monkeypatch.setattr(
        trading_client,
        "TradingClient",
        lambda **kwargs: seen.setdefault("client_kwargs", kwargs),
    )

    def capture(_client, *, boundaries_path, output_dir):
        seen["boundaries_path"] = boundaries_path
        seen["output_dir"] = output_dir
        return evidence

    def build_report(**kwargs):
        seen["report_kwargs"] = kwargs
        return {"trade_history": {}, "gate_effectiveness": {}}

    monkeypatch.setattr(broker_evidence, "capture_paper_position_gate_evidence", capture)
    monkeypatch.setattr(runtime_report, "build_report", build_report)
    monkeypatch.setattr(
        runtime_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": False,
            "failed_checks": ["closed_trades"],
            "thresholds": {},
            "observed": {},
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert seen["client_kwargs"]["paper"] is True
    assert seen["boundaries_path"] == boundaries
    assert seen["output_dir"] == evidence.parent
    assert seen["report_kwargs"]["verified_position_evidence_path"] == evidence
    assert context["position_evidence_capture"]["available"] is True


def test_runtime_gonogo_keeps_position_gate_unavailable_after_capture_failure(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"
    boundaries = tmp_path / "runtime" / "broker_position_boundaries.jsonl"
    boundaries.parent.mkdir(parents=True)
    boundaries.write_text("{}\n")
    seen: dict[str, Any] = {}

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION", "1")
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")

    from alpaca.trading import client as trading_client
    from ai_trading.tools import broker_accounting_evidence as broker_evidence
    from ai_trading.tools import runtime_performance_report as runtime_report

    monkeypatch.setattr(trading_client, "TradingClient", lambda **_kwargs: object())
    monkeypatch.setattr(
        broker_evidence,
        "capture_paper_position_gate_evidence",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad boundary")),
    )

    def build_report(**kwargs):
        seen.update(kwargs)
        return {"trade_history": {}, "gate_effectiveness": {}}

    monkeypatch.setattr(runtime_report, "build_report", build_report)
    monkeypatch.setattr(
        runtime_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": False,
            "failed_checks": ["open_position_reconciliation_available"],
            "thresholds": {},
            "observed": {},
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert seen["verified_position_evidence_path"] is None
    assert context["position_evidence_capture"] == {
        "attempted": True,
        "available": False,
        "reason": "ValueError",
    }


def test_runtime_gonogo_can_enforce_in_paper_when_enabled(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"
    _write_runtime_gonogo_artifacts(
        root=tmp_path,
        trade_rows=[{"symbol": "AAPL", "side": "buy", "pnl": -10.0}],
        gate_summary={
            "total_records": 10,
            "total_accepted_records": 7,
            "total_rejected_records": 3,
            "total_expected_net_edge_bps": 0.0,
        },
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_CLOSED_TRADES", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_PROFIT_FACTOR", "1.1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PROFIT_FACTOR_GATE",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE", "0.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_NET_PNL", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE", "0.05")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_USED_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOOKBACK_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_GATE_VALID", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER", "0")

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert context["enabled"] is True
    assert context["gate_passed"] is False
    assert "profit_factor" in context["failed_checks"]


def test_runtime_gonogo_soft_derisks_in_paper_when_enabled(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER_QTY_SCALE",
        "0.3",
    )

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {
            "trade_history": {},
            "gate_effectiveness": {},
            "execution_vs_alpha": {},
        },
    )
    monkeypatch.setattr(
        runtime_perf_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": False,
            "failed_checks": ["win_rate", "slippage_drag_bps"],
            "thresholds": {
                "min_win_rate": 0.46,
                "max_slippage_drag_bps": 9.0,
            },
            "observed": {
                "win_rate": 0.435,
                "slippage_drag_bps": 11.5,
            },
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert context["gate_passed"] is False
    assert context["soft_enforced"] is True
    assert context["reason"] == "paper_mode_soft_derisk"
    assert context["execution_capture_guard"]["active"] is True
    assert context["execution_capture_guard"]["order_qty_scale"] == pytest.approx(0.3)
    assert context["execution_capture_guard"]["passive_only"] is True


def test_runtime_gonogo_soft_derisks_paper_live_sample_shortfall(
    monkeypatch,
    tmp_path,
):
    engine = _engine_stub()
    engine.execution_mode = "paper"

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_SOFT_ENFORCE_IN_PAPER_QTY_SCALE",
        "0.25",
    )

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {
            "trade_history": {},
            "gate_effectiveness": {},
            "execution_vs_alpha": {},
        },
    )
    monkeypatch.setattr(
        runtime_perf_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": False,
            "failed_checks": [
                "win_rate",
                "acceptance_rate",
                "live_samples_sufficient",
                "replay_live_parity_gate_consistent",
            ],
            "thresholds": {
                "min_win_rate": 0.46,
                "min_acceptance_rate": 0.015,
                "auto_live_min_closed_trades": 150,
            },
            "observed": {
                "win_rate": 0.4298,
                "acceptance_rate": 0.0,
                "auto_live_selection": {
                    "reason": "live_insufficient_fail_closed",
                    "used_live": False,
                },
            },
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert context["gate_passed"] is False
    assert context["soft_enforced"] is True
    assert context["reason"] == "paper_mode_soft_derisk"
    assert context["failed_checks"] == [
        "win_rate",
        "acceptance_rate",
        "live_samples_sufficient",
        "replay_live_parity_gate_consistent",
    ]
    assert context["execution_capture_guard"]["order_qty_scale"] == pytest.approx(0.25)
    assert context["execution_capture_guard"]["passive_only"] is True


def test_runtime_gonogo_soft_derisk_does_not_bypass_integrity_failures(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "paper"

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_ENFORCE_IN_PAPER", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {
            "trade_history": {},
            "gate_effectiveness": {},
            "execution_vs_alpha": {},
        },
    )
    monkeypatch.setattr(
        runtime_perf_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": False,
            "failed_checks": ["open_position_reconciliation_consistent"],
            "thresholds": {},
            "observed": {
                "open_position_reconciliation_consistent": False,
            },
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert context["gate_passed"] is False
    assert context.get("soft_enforced") is not True
    assert "open_position_reconciliation_consistent" in context["failed_checks"]


def test_runtime_gonogo_persists_latest_report_snapshot(monkeypatch, tmp_path):
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_PERF_REPORT_LATEST_PATH",
        "runtime/runtime_performance_report_latest.json",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_PERF_REPORT_REFRESH_SEC", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_PERF_REPORT_PERSIST_ENABLED", "1")

    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_hourly_guard_allows_openings",
        lambda **_kwargs: (True, {}),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_preopen_readiness_allows_openings",
        lambda **_kwargs: (True, {}),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_intraday_pnl_kill_switch_allows_openings",
        lambda **_kwargs: (True, {}),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_intraday_slippage_kill_switch_allows_openings",
        lambda **_kwargs: (True, {}),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_pending_new_pressure_allows_openings",
        lambda: (True, {}),
    )
    monkeypatch.setattr(engine, "_emit_execution_vs_alpha_alerts", lambda **_kwargs: None)

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {
            "trade_history": {},
            "gate_effectiveness": {},
            "execution_vs_alpha": {
                "expected_edge_for_realism_bps": 12.0,
                "expected_edge_per_traded_notional_bps": 8.5,
                "expected_edge_clip": {"abs_cap_bps": 250.0, "applied": True},
                "realized_net_edge_bps": 3.2,
                "realization_gap_bps": -8.8,
                "edge_realism_gap_ratio": 0.376,
            },
            "edge_realism": {"valid": True, "global_samples": 44},
        },
    )
    monkeypatch.setattr(
        runtime_perf_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {"min_win_rate": 0.5},
            "observed": {"win_rate": 0.6},
        },
    )

    allowed, _context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    report_path = tmp_path / "runtime" / "runtime_performance_report_latest.json"
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["go_no_go"]["gate_passed"] is True
    assert payload["report"]["execution_vs_alpha"]["expected_edge_for_realism_bps"] == pytest.approx(12.0)
    assert payload["expected_edge_for_realism_bps"] == pytest.approx(12.0)
    assert payload["expected_edge_per_filled_trade_bps"] == pytest.approx(8.5)
    assert payload["expected_edge_clip_bps"] == pytest.approx(250.0)
    assert payload["edge_realism_gap_ratio"] == pytest.approx(0.376)
    assert payload["edge_realism_report"]["global_samples"] == 44


def test_runtime_gonogo_eval_failure_forces_fail_closed_outside_pytest(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_FAIL_CLOSED", "0")
    monkeypatch.setattr(lt, "_pytest_mode_active", lambda: False)

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert context["reason"] == "runtime_gonogo_eval_failed"
    assert context["fail_closed_forced"] is True
    assert "runtime_gonogo_eval_failed" in context["failed_checks"]


def test_runtime_gonogo_reconciliation_retry_can_recover_gate(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_ENABLED",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    eval_calls = {"count": 0}

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {"trade_history": {}, "gate_effectiveness": {}},
    )

    def _evaluate_go_no_go(*_args, **_kwargs):
        eval_calls["count"] += 1
        if eval_calls["count"] == 1:
            return {
                "gate_passed": False,
                "failed_checks": ["open_position_reconciliation_consistent"],
                "thresholds": {
                    "max_open_position_mismatch_count": 25,
                    "max_open_position_abs_delta_qty": 50.0,
                },
                "observed": {
                    "open_position_reconciliation_mismatch_count": 1,
                    "open_position_reconciliation_max_abs_delta_qty": 20.0,
                },
            }
        return {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {},
            "observed": {},
        }

    monkeypatch.setattr(runtime_perf_report, "evaluate_go_no_go", _evaluate_go_no_go)
    sync_calls = {"count": 0}
    def _sync_state() -> SimpleNamespace:
        sync_calls["count"] = sync_calls["count"] + 1
        return SimpleNamespace(open_orders=(), positions=())

    monkeypatch.setattr(engine, "synchronize_broker_state", _sync_state)
    monkeypatch.setattr(
        engine,
        "_backfill_pending_tca_from_fill_events",
        lambda: {"enabled": True, "reason": "no_new_fill_events"},
    )
    monkeypatch.setattr(
        engine,
        "_finalize_stale_pending_tca_events",
        lambda: {"enabled": True, "reason": "interval_not_elapsed"},
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert sync_calls["count"] == 1
    assert eval_calls["count"] == 2
    retry = context["reconciliation_retry"]
    assert retry["attempted"] is True
    assert retry["gate_passed_after"] is True
    assert context["reason"] == "reconciliation_retry_passed"


def test_runtime_gonogo_retry_preserves_position_bundle(monkeypatch, tmp_path):
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_ENABLED",
        "1",
    )
    monkeypatch.setattr(
        engine,
        "synchronize_broker_state",
        lambda: SimpleNamespace(open_orders=(), positions=()),
    )
    seen: list[Path | None] = []
    evidence = tmp_path / "position_bundle.json"

    def build_report(**kwargs):
        seen.append(kwargs.get("verified_position_evidence_path"))
        return {"trade_history": {}}

    report_module = SimpleNamespace(
        build_report=build_report,
        evaluate_go_no_go=lambda *_args, **_kwargs: {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {},
            "observed": {},
        },
    )
    decision, context = engine._attempt_runtime_gonogo_reconciliation_retry(
        failed_checks=["open_position_reconciliation_available"],
        observed={},
        thresholds={},
        trade_history_path=tmp_path / "trades.json",
        gate_summary_path=tmp_path / "gates.json",
        gate_log_path=None,
        performance_report_module=report_module,
        now_mono=100.0,
        verified_position_evidence_path=evidence,
    )

    assert decision is not None and decision["gate_passed"] is True
    assert context["attempted"] is True
    assert seen == [evidence]


def test_runtime_gonogo_reconciliation_retry_runs_with_mixed_failed_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_REQUIRE_ONLY_RECON_FAILS",
        "0",
    )

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    eval_calls = {"count": 0}

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {"trade_history": {}, "gate_effectiveness": {}},
    )

    def _evaluate_go_no_go(*_args, **_kwargs):
        eval_calls["count"] += 1
        if eval_calls["count"] == 1:
            return {
                "gate_passed": False,
                "failed_checks": [
                    "open_position_reconciliation_consistent",
                    "win_rate",
                ],
                "thresholds": {
                    "max_open_position_mismatch_count": 25,
                    "max_open_position_abs_delta_qty": 50.0,
                },
                "observed": {
                    "open_position_reconciliation_mismatch_count": 2,
                    "open_position_reconciliation_max_abs_delta_qty": 4.0,
                },
            }
        return {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {},
            "observed": {},
        }

    monkeypatch.setattr(runtime_perf_report, "evaluate_go_no_go", _evaluate_go_no_go)
    monkeypatch.setattr(
        engine,
        "synchronize_broker_state",
        lambda: SimpleNamespace(open_orders=(), positions=()),
    )
    monkeypatch.setattr(
        engine,
        "_backfill_pending_tca_from_fill_events",
        lambda: {"enabled": True, "reason": "no_new_fill_events"},
    )
    monkeypatch.setattr(
        engine,
        "_finalize_stale_pending_tca_events",
        lambda: {"enabled": True, "reason": "interval_not_elapsed"},
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert eval_calls["count"] == 2
    retry = context["reconciliation_retry"]
    assert retry["eligible"] is True
    assert retry["attempted"] is True
    assert context["reason"] == "reconciliation_retry_passed"


def test_runtime_gonogo_reconciliation_retry_can_run_multiple_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_RECONCILIATION_RETRY_ATTEMPTS",
        "3",
    )

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    eval_calls = {"count": 0}
    sync_calls = {"count": 0}

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {"trade_history": {}, "gate_effectiveness": {}},
    )

    def _evaluate_go_no_go(*_args, **_kwargs):
        eval_calls["count"] += 1
        if eval_calls["count"] == 1:
            return {
                "gate_passed": False,
                "failed_checks": ["open_position_reconciliation_consistent"],
                "thresholds": {
                    "max_open_position_mismatch_count": 25,
                    "max_open_position_abs_delta_qty": 50.0,
                },
                "observed": {
                    "open_position_reconciliation_mismatch_count": 2,
                    "open_position_reconciliation_max_abs_delta_qty": 6.0,
                },
            }
        if eval_calls["count"] == 2:
            return {
                "gate_passed": False,
                "failed_checks": ["open_position_reconciliation_consistent"],
                "thresholds": {
                    "max_open_position_mismatch_count": 25,
                    "max_open_position_abs_delta_qty": 50.0,
                },
                "observed": {
                    "open_position_reconciliation_mismatch_count": 1,
                    "open_position_reconciliation_max_abs_delta_qty": 2.0,
                },
            }
        return {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {},
            "observed": {},
        }

    monkeypatch.setattr(runtime_perf_report, "evaluate_go_no_go", _evaluate_go_no_go)

    def _sync_state() -> SimpleNamespace:
        sync_calls["count"] += 1
        return SimpleNamespace(open_orders=(), positions=())

    monkeypatch.setattr(engine, "synchronize_broker_state", _sync_state)
    monkeypatch.setattr(
        engine,
        "_backfill_pending_tca_from_fill_events",
        lambda: {"enabled": True, "reason": "no_new_fill_events"},
    )
    monkeypatch.setattr(
        engine,
        "_finalize_stale_pending_tca_events",
        lambda: {"enabled": True, "reason": "interval_not_elapsed"},
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is True
    assert eval_calls["count"] == 3
    assert sync_calls["count"] == 2
    retry = context["reconciliation_retry"]
    assert retry["attempted"] is True
    assert retry["max_attempts"] == 3
    assert retry["attempt"] == 2
    assert len(retry["attempts"]) == 2
    assert retry["gate_passed_after"] is True
    assert context["reason"] == "reconciliation_retry_passed"


def test_reconciliation_mismatch_burst_arms_openings_freeze(monkeypatch):
    engine = _engine_stub()
    clock = {"mono": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["mono"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_BURST_COUNT", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_WINDOW_SEC", "600")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_COOLDOWN_SEC", "900")

    engine._register_reconciliation_mismatch(symbol="AAPL", reconcile_summary={"status": "filled"})
    clock["mono"] = 120.0
    engine._register_reconciliation_mismatch(symbol="AAPL", reconcile_summary={"status": "filled"})

    allowed, context = engine._reconciliation_openings_guard_allows_openings()

    assert allowed is False
    assert context["reason"] == "reconciliation_openings_freeze"
    assert context["block_remaining_s"] > 0.0


def test_reconciliation_mismatch_burst_triggers_guarded_auto_repair(monkeypatch):
    engine = _engine_stub()
    clock = {"mono": 500.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["mono"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_BURST_COUNT", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_WINDOW_SEC", "600")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_FREEZE_COOLDOWN_SEC", "900")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RECONCILIATION_AUTO_REPAIR_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RECONCILIATION_AUTO_REPAIR_TRIGGER_COUNT",
        "2",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RECONCILIATION_AUTO_REPAIR_COOLDOWN_SEC",
        "60",
    )

    sync_calls = {"count": 0}
    event_rows: list[dict[str, Any]] = []
    def _sync_broker_state():
        sync_calls["count"] += 1
        return SimpleNamespace(open_orders=("ord-1",), positions=("pos-1",))

    monkeypatch.setattr(engine, "synchronize_broker_state", _sync_broker_state)
    monkeypatch.setattr(
        engine,
        "_backfill_pending_tca_from_fill_events",
        lambda: {"enabled": True, "reconciled": 0},
    )
    monkeypatch.setattr(
        engine,
        "_finalize_stale_pending_tca_events",
        lambda: {"enabled": True, "finalized": 0},
    )
    monkeypatch.setattr(
        engine,
        "_record_execution_quality_event",
        lambda payload: event_rows.append(dict(payload)),
    )

    engine._register_reconciliation_mismatch(
        symbol="AAPL",
        reconcile_summary={"status": "filled"},
    )
    clock["mono"] = 520.0
    engine._register_reconciliation_mismatch(
        symbol="AAPL",
        reconcile_summary={"status": "filled"},
    )

    context = dict(engine._reconciliation_openings_block_context)
    auto_repair = dict(context.get("auto_repair") or {})
    assert auto_repair["enabled"] is True
    assert auto_repair["attempted"] is True
    assert auto_repair["success"] is True
    assert sync_calls["count"] == 1
    assert any(
        str(row.get("event") or "").strip().lower() == "reconciliation_auto_repair"
        for row in event_rows
    )


def test_runtime_gonogo_capture_guard_hard_block(monkeypatch):
    engine = _engine_stub()
    engine.execution_mode = "live"

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_CAPTURE_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_CAPTURE_GUARD_HARD_BLOCK_FLOOR", "0.05")

    from ai_trading.tools import runtime_performance_report as runtime_perf_report

    monkeypatch.setattr(
        runtime_perf_report,
        "build_report",
        lambda *args, **kwargs: {
            "trade_history": {},
            "gate_effectiveness": {},
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.01,
                "slippage_drag_bps": 8.0,
            },
        },
    )
    monkeypatch.setattr(
        runtime_perf_report,
        "evaluate_go_no_go",
        lambda *_args, **_kwargs: {
            "gate_passed": True,
            "failed_checks": [],
            "thresholds": {
                "min_execution_capture_ratio": 0.08,
                "max_slippage_drag_bps": 18.0,
            },
            "observed": {"execution_capture_ratio": 0.01},
        },
    )

    allowed, context = engine._runtime_gonogo_openings_allowed()

    assert allowed is False
    assert "execution_capture_ratio_hard_guard" in context["failed_checks"]
    assert context["reason"] == "execution_capture_ratio_hard_guard"


def test_runtime_gonogo_precheck_allows_openings_when_gate_passes(monkeypatch, tmp_path):
    engine = _engine_stub()
    _write_runtime_gonogo_artifacts(
        root=tmp_path,
        trade_rows=[
            {"symbol": "AAPL", "side": "buy", "pnl": 20.0},
            {"symbol": "MSFT", "side": "sell", "pnl": -10.0},
        ],
        gate_summary={
            "total_records": 20,
            "total_accepted_records": 10,
            "total_rejected_records": 10,
            "total_expected_net_edge_bps": 10.0,
        },
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH", "runtime/trade_history.json")
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_EXPOSURE_NORMALIZE_BLOCK_OPENINGS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_BLOCK_OPENINGS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_CACHE_TTL_SEC", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_CLOSED_TRADES", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_PROFIT_FACTOR", "1.1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE", "0.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_NET_PNL", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE", "0.05")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_USED_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOOKBACK_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_MIN_USED_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_LOOKBACK_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_GATE_VALID", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOCK_THRESHOLDS_INTRADAY", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_TRADE_FILL_SOURCE", "all")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION",
        "0",
    )
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )

    allowed = engine._pre_execution_order_checks(
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 5,
            "client_order_id": "cid-gonogo-pass",
            "closing_position": False,
            "account_snapshot": {
                "equity": 100000,
                "buying_power": 20000,
                "long_market_value": 20000,
                "short_market_value": 10000,
            },
        }
    )

    assert allowed is True
    assert engine.stats.get("capacity_skips", 0) == 0
    assert engine.stats.get("skipped_orders", 0) == 0


def test_runtime_gonogo_threshold_lock_prevents_intraday_loosening(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOCK_THRESHOLDS_INTRADAY", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOCK_TZ", "UTC")

    first, first_context = engine._locked_runtime_gonogo_thresholds(
        {
            "min_closed_trades": 50,
            "min_profit_factor": 0.90,
            "min_win_rate": 0.50,
            "min_net_pnl": -300.0,
            "min_acceptance_rate": 0.015,
            "min_expected_net_edge_bps": -50.0,
            "min_used_days": 3,
            "lookback_days": 5,
            "trade_fill_source": "live",
            "require_pnl_available": True,
            "require_gate_valid": True,
        }
    )
    assert first["min_profit_factor"] == pytest.approx(0.90)
    assert first_context["enabled"] is True

    relaxed, _ = engine._locked_runtime_gonogo_thresholds(
        {
            "min_closed_trades": 10,
            "min_profit_factor": 0.70,
            "min_win_rate": 0.45,
            "min_net_pnl": -1100.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -100.0,
            "min_used_days": 1,
            "lookback_days": 1,
            "trade_fill_source": "all",
            "require_pnl_available": False,
            "require_gate_valid": False,
        }
    )

    assert relaxed["min_closed_trades"] == 50
    assert relaxed["min_profit_factor"] == pytest.approx(0.90)
    assert relaxed["min_win_rate"] == pytest.approx(0.50)
    assert relaxed["min_net_pnl"] == pytest.approx(-300.0)
    assert relaxed["min_acceptance_rate"] == pytest.approx(0.015)
    assert relaxed["min_expected_net_edge_bps"] == pytest.approx(-50.0)
    assert relaxed["min_used_days"] == 3
    assert relaxed["lookback_days"] == 5
    assert relaxed["trade_fill_source"] == "live"
    assert relaxed["require_pnl_available"] is True
    assert relaxed["require_gate_valid"] is True

    tightened, _ = engine._locked_runtime_gonogo_thresholds(
        {
            "min_closed_trades": 80,
            "min_profit_factor": 1.05,
            "min_win_rate": 0.52,
            "min_net_pnl": -200.0,
            "min_acceptance_rate": 0.02,
            "min_expected_net_edge_bps": -10.0,
            "min_used_days": 4,
            "lookback_days": 7,
            "trade_fill_source": "live",
            "require_pnl_available": True,
            "require_gate_valid": True,
        }
    )
    assert tightened["min_profit_factor"] == pytest.approx(1.05)
    assert tightened["min_net_pnl"] == pytest.approx(-200.0)
    assert tightened["min_closed_trades"] == 80
    assert tightened["lookback_days"] == 7


def test_runtime_gonogo_hourly_guard_blocks_current_weakest_hour(monkeypatch, tmp_path):
    engine = _engine_stub()
    gate_log_path = tmp_path / "runtime" / "gate_effectiveness.jsonl"
    gate_log_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    rows = [
        {
            "ts": now.isoformat(),
            "records_total": 120,
            "accepted_records": 12,
            "total_expected_net_edge_bps": -240.0,
        },
        {
            "ts": (now - timedelta(hours=1)).isoformat(),
            "records_total": 120,
            "accepted_records": 96,
            "total_expected_net_edge_bps": 120.0,
        },
    ]
    gate_log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_TZ", "UTC")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_LOOKBACK_DAYS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_MIN_RECORDS", "20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_MIN_ACCEPTANCE_RATE", "0.20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_MIN_EDGE_BPS_PER_RECORD", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_HOURLY_BLOCK_ONLY_WEAKEST", "1")

    allowed, context = engine._runtime_gonogo_hourly_guard_allows_openings(
        gate_log_path=gate_log_path,
        thresholds={"min_acceptance_rate": 0.015},
    )

    assert allowed is False
    assert context["enabled"] is True
    assert "hourly_acceptance_rate" in context["failed_checks"]
    assert "hourly_expected_edge_bps_per_record" in context["failed_checks"]


def test_runtime_gonogo_after_close_tighten_overrides(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AFTER_CLOSE_TIGHTEN_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AFTER_CLOSE_MIN_PROFIT_FACTOR",
        "0.95",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AFTER_CLOSE_MIN_NET_PNL",
        "-200",
    )
    monkeypatch.setattr(lt, "_market_is_open_now", lambda *_args, **_kwargs: False)

    tightened, context = engine._apply_after_close_runtime_gonogo_overrides(
        {
            "min_profit_factor": 0.73,
            "min_net_pnl": -1100.0,
            "min_win_rate": 0.50,
            "min_acceptance_rate": 0.015,
        }
    )

    assert context["enabled"] is True
    assert context["reason"] == "market_closed"
    assert tightened["min_profit_factor"] == pytest.approx(0.95)
    assert tightened["min_net_pnl"] == pytest.approx(-200.0)


def test_runtime_gonogo_intraday_pnl_kill_switch_blocks(monkeypatch):
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    monkeypatch.setenv("AI_TRADING_EXECUTION_INTRADAY_PNL_KILL_SWITCH_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_INTRADAY_PNL_KILL_SWITCH_MAX_LOSS", "-50")
    monkeypatch.setenv("AI_TRADING_EXECUTION_INTRADAY_PNL_KILL_SWITCH_TZ", "UTC")
    allowed, context = engine._runtime_intraday_pnl_kill_switch_allows_openings(
        report={
            "trade_history": {
                "daily_trade_stats": [
                    {
                        "date": today,
                        "net_pnl": 100.0,
                    }
                ],
                "operational_daily_trade_stats": [
                    {
                        "date": today,
                        "net_pnl": -100.0,
                    }
                ]
            }
        },
        thresholds={"trade_fill_source": "all"},
    )

    assert allowed is False
    assert context["reason"] == "intraday_loss_breach"
    assert context["daily_stats_view"] == "operational"


def test_runtime_gonogo_intraday_slippage_kill_switch_blocks(monkeypatch):
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_MAX_DRAG",
        "25",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_MIN_TRADES",
        "5",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_TZ",
        "UTC",
    )
    allowed, context = engine._runtime_intraday_slippage_kill_switch_allows_openings(
        report={
            "trade_history": {
                "daily_trade_stats": [
                    {
                        "date": today,
                        "trades": 10,
                        "slippage_cost": 1.0,
                    }
                ],
                "operational_daily_trade_stats": [
                    {
                        "date": today,
                        "trades": 10,
                        "slippage_cost": 40.0,
                    }
                ]
            }
        },
        thresholds={"trade_fill_source": "all"},
    )

    assert allowed is False
    assert context["reason"] == "intraday_slippage_drag_breach"
    assert context["daily_stats_view"] == "operational"


def test_runtime_gonogo_intraday_slippage_kill_switch_adaptive_tightens(monkeypatch):
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_MAX_DRAG",
        "25",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_MIN_TRADES",
        "5",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_KILL_SWITCH_TZ",
        "UTC",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_ADAPTIVE_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_ADAPTIVE_CAPTURE_SOFT_FLOOR",
        "0.20",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_INTRADAY_SLIPPAGE_ADAPTIVE_MAX_TIGHTEN_PCT",
        "0.60",
    )
    allowed, context = engine._runtime_intraday_slippage_kill_switch_allows_openings(
        report={
            "trade_history": {
                "daily_trade_stats": [
                    {
                        "date": today,
                        "trades": 10,
                        "slippage_cost": 20.0,
                    }
                ]
            },
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.05,
                "slippage_drag_bps": 14.0,
                "realized_net_edge_bps": -1.0,
            },
        },
        thresholds={"trade_fill_source": "all", "min_execution_capture_ratio": 0.08},
    )

    assert allowed is False
    assert context["threshold_slippage_drag"] < context["threshold_slippage_drag_base"]
    assert context["adaptive"]["reason"].startswith("capture_below_floor")


def test_runtime_pending_new_pressure_guard_blocks_openings(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    orders = [
        SimpleNamespace(status="pending_new", created_at=now_dt - timedelta(seconds=180))
        for _ in range(10)
    ]
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": list(orders))
    monkeypatch.setenv("AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_MIN_PENDING_ORDERS",
        "8",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_MAX_OLDEST_AGE_SEC",
        "90",
    )

    allowed, context = engine._runtime_pending_new_pressure_allows_openings()

    assert allowed is False
    assert context["reason"] == "pending_new_pressure_breach"


def test_runtime_pending_new_pressure_guard_allows_when_pending_is_light(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    orders = [
        SimpleNamespace(status="pending_new", created_at=now_dt - timedelta(seconds=30))
        for _ in range(3)
    ]
    engine.trading_client = SimpleNamespace(list_orders=lambda status="open": list(orders))
    monkeypatch.setenv("AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_MIN_PENDING_ORDERS",
        "8",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_MAX_OLDEST_AGE_SEC",
        "90",
    )

    allowed, context = engine._runtime_pending_new_pressure_allows_openings()

    assert allowed is True
    assert context["reason"] == "below_pending_order_threshold"


def test_pending_new_pressure_guard_blocks_when_broker_snapshot_fails(monkeypatch):
    engine = _engine_stub()

    class Broker:
        def get_orders(self, *, filter: Any) -> list[Any]:
            raise TimeoutError("broker order read timed out")

    engine.trading_client = Broker()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PENDING_NEW_PRESSURE_GUARD_ENABLED", "1")

    allowed, context = engine._runtime_pending_new_pressure_allows_openings()

    assert allowed is False
    assert context["reason"] == "broker_open_orders_unavailable"


def test_symbol_intraday_slippage_budget_blocks_symbol_when_drag_breaches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": f"{today}T14:30:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 210.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": f"{today}T15:00:00+00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AI_TRADING_FILL_EVENTS_PATH",
        "runtime/fill_events.jsonl",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG",
        "30",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS",
        "2",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ",
        "UTC",
    )

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(
        symbol="AAPL"
    )

    assert allowed is False
    assert context["reason"] == "symbol_intraday_slippage_drag_breach"
    assert context["symbol_fills"] == 2
    assert context["today_symbol_slippage_drag"] > 30.0


def test_symbol_intraday_slippage_budget_allows_soft_breach_under_hard_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": f"{today}T14:30:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 210.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": f"{today}T15:00:00+00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AI_TRADING_FILL_EVENTS_PATH",
        "runtime/fill_events.jsonl",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG",
        "30",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SOFT_MULTIPLIER",
        "1.1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_HARD_MULTIPLIER",
        "1.5",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS",
        "2",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ",
        "UTC",
    )

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(
        symbol="AAPL"
    )

    assert allowed is True
    assert context["reason"] == "soft_breach_allow"
    assert context["breach_severity"] == "elevated"
    assert context["today_symbol_slippage_drag"] > context["threshold_symbol_slippage_drag"]
    assert context["threshold_symbol_slippage_drag_hard"] == pytest.approx(45.0)


def test_symbol_intraday_slippage_budget_applies_tolerance_drag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        json.dumps(
            {
                "event": "fill_recorded",
                "symbol": "AAPL",
                "side": "buy",
                "fill_price": 310.0,
                "fill_qty": 10.0,
                "slippage_bps": 100.0,
                "entry_time": f"{today}T14:30:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AI_TRADING_FILL_EVENTS_PATH",
        "runtime/fill_events.jsonl",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG",
        "30",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TOLERANCE_DRAG",
        "2",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ",
        "UTC",
    )

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(
        symbol="AAPL"
    )

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["breach_severity"] == "none"
    assert context["today_symbol_slippage_drag"] == pytest.approx(31.0)
    assert context["today_symbol_slippage_drag"] > context["threshold_symbol_slippage_drag"]


def test_symbol_intraday_slippage_budget_uses_notional_bps_floor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    now = datetime.now(UTC)
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": (now - timedelta(minutes=20)).isoformat(),
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 100.0,
                        "entry_time": (now - timedelta(minutes=10)).isoformat(),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", "runtime/fill_events.jsonl")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG", "9")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG_BPS",
        "120",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ", "UTC")

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(symbol="AAPL")

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["threshold_symbol_slippage_drag"] == pytest.approx(9.0)
    assert context["threshold_symbol_slippage_drag_from_bps"] == pytest.approx(48.0)
    assert context["today_symbol_slippage_drag"] == pytest.approx(40.0)
    assert context["breach_ratio_vs_effective_threshold"] < 1.0


def test_symbol_intraday_slippage_budget_lookback_minutes_ignores_older_fills(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    now = datetime.now(UTC)
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 250.0,
                        "entry_time": (now - timedelta(hours=3)).isoformat(),
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 100.0,
                        "fill_qty": 1.0,
                        "slippage_bps": 50.0,
                        "entry_time": (now - timedelta(minutes=5)).isoformat(),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", "runtime/fill_events.jsonl")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_LOOKBACK_MINUTES",
        "15",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ", "UTC")

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(symbol="AAPL")

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["symbol_fills"] == 1
    assert context["today_symbol_slippage_drag"] == pytest.approx(0.5)
    assert context["lookback_minutes"] == 15


def test_symbol_intraday_slippage_budget_hard_blocks_on_capture_ratio_breach(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": 1.0,
                        "entry_time": f"{today}T14:30:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 210.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": 1.0,
                        "entry_time": f"{today}T15:00:00+00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", "runtime/fill_events.jsonl")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG", "1000")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_SOFT_FLOOR", "0.20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_HARD_FLOOR", "0.10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ", "UTC")

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(symbol="AAPL")

    assert allowed is False
    assert context["reason"] == "symbol_intraday_capture_ratio_hard_breach"
    assert context["breach_severity"] == "hard"
    assert context["symbol_edge_capture_ratio"] == pytest.approx(0.05)
    assert context["capture_ratio_state"] == "hard_breach"


def test_symbol_intraday_slippage_budget_capture_ratio_requires_min_notional(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 5.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": -8.0,
                        "entry_time": f"{today}T14:00:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 210.0,
                        "fill_qty": 5.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": -8.0,
                        "entry_time": f"{today}T14:30:00+00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", "runtime/fill_events.jsonl")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG", "1000")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_MIN_NOTIONAL", "5000")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_SOFT_FLOOR", "0.20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_HARD_FLOOR", "0.10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ", "UTC")

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(symbol="AAPL")

    assert allowed is True
    assert context["capture_ratio_guard_enabled"] is True
    assert context["capture_ratio_min_notional"] == pytest.approx(5000.0)
    assert context["today_symbol_notional"] == pytest.approx(2050.0)
    assert context["capture_ratio_state"] == "insufficient_samples"


def test_symbol_intraday_slippage_budget_uses_global_fill_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    today = datetime.now(UTC).date().isoformat()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fill_events_path = runtime_dir / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 200.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": 1.0,
                        "entry_time": f"{today}T14:30:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "AAPL",
                        "side": "buy",
                        "fill_price": 210.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 20.0,
                        "realized_net_edge_bps": 1.0,
                        "entry_time": f"{today}T15:00:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "MSFT",
                        "side": "buy",
                        "fill_price": 300.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 40.0,
                        "realized_net_edge_bps": 30.0,
                        "entry_time": f"{today}T15:30:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "event": "fill_recorded",
                        "symbol": "MSFT",
                        "side": "buy",
                        "fill_price": 305.0,
                        "fill_qty": 10.0,
                        "slippage_bps": 5.0,
                        "expected_net_edge_bps": 40.0,
                        "realized_net_edge_bps": 30.0,
                        "entry_time": f"{today}T16:00:00+00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", "runtime/fill_events.jsonl")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MAX_DRAG", "1000")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_MIN_FILLS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_SOFT_FLOOR", "0.20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_CAPTURE_RATIO_HARD_FLOOR", "0.10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_TZ", "UTC")

    allowed, context = engine._symbol_intraday_slippage_budget_allows_opening(symbol="AAPL")

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["capture_ratio_state"] == "ok"
    assert context["symbol_edge_capture_ratio"] == pytest.approx(0.5166666666666667)


def test_symbol_loss_cooldown_triggers_and_expires(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_TRIGGER_STREAK", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_MIN_SLIPPAGE_BPS", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_MINUTES", "1")

    engine._update_symbol_loss_cooldown_from_fill(symbol="AAPL", slippage_bps=2.5)
    allowed_before, _ = engine._symbol_loss_cooldown_allows_opening(symbol="AAPL")
    assert allowed_before is True

    engine._update_symbol_loss_cooldown_from_fill(symbol="AAPL", slippage_bps=3.0)
    allowed_during, context_during = engine._symbol_loss_cooldown_allows_opening(symbol="AAPL")
    assert allowed_during is False
    assert context_during["reason"] == "symbol_loss_cooldown"

    clock["value"] = 170.0
    allowed_after, context_after = engine._symbol_loss_cooldown_allows_opening(symbol="AAPL")
    assert allowed_after is True
    assert context_after["reason"] == "cooldown_inactive"


def test_symbol_loss_cooldown_triggers_from_realized_loss(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 200.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_TRIGGER_STREAK", "5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_REALIZED_TRIGGER_STREAK", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_MIN_SLIPPAGE_BPS", "10.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_MIN_REALIZED_PNL", "-25.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_MINUTES", "1")

    engine._update_symbol_loss_cooldown_from_fill(
        symbol="AAPL",
        slippage_bps=0.5,
        realized_pnl=-30.0,
    )
    allowed_before, _ = engine._symbol_loss_cooldown_allows_opening(symbol="AAPL")
    assert allowed_before is True

    engine._update_symbol_loss_cooldown_from_fill(
        symbol="AAPL",
        slippage_bps=0.5,
        realized_pnl=-40.0,
    )
    allowed_after, context_after = engine._symbol_loss_cooldown_allows_opening(symbol="AAPL")
    assert allowed_after is False
    assert context_after["reason"] == "symbol_loss_cooldown"
    assert context_after["cooldown_reason"] == "realized_loss_streak"


def test_symbol_repeat_loss_blocklist_triggers_and_expires(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 300.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_TRIGGER_STREAK",
        "2",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_MIN_SLIPPAGE_BPS",
        "10.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_MIN_REALIZED_PNL",
        "-20.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_MINUTES",
        "2",
    )

    engine._update_symbol_repeat_loss_blocklist_from_fill(
        symbol="AAPL",
        slippage_bps=1.0,
        realized_pnl=-25.0,
    )
    allowed_before, _ = engine._symbol_repeat_loss_blocklist_allows_opening(symbol="AAPL")
    assert allowed_before is True

    engine._update_symbol_repeat_loss_blocklist_from_fill(
        symbol="AAPL",
        slippage_bps=1.0,
        realized_pnl=-40.0,
    )
    allowed_during, context_during = engine._symbol_repeat_loss_blocklist_allows_opening(
        symbol="AAPL"
    )
    assert allowed_during is False
    assert context_during["reason"] == "symbol_repeat_loss_blocklist"
    assert context_during["block_reason"] == "repeat_realized_losses"

    clock["value"] = 480.0
    allowed_after, context_after = engine._symbol_repeat_loss_blocklist_allows_opening(symbol="AAPL")
    assert allowed_after is True
    assert context_after["reason"] == "blocklist_inactive"


def test_symbol_repeat_loss_blocklist_updates_even_when_cooldown_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_TRIGGER_STREAK",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_MIN_SLIPPAGE_BPS",
        "5.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_MINUTES",
        "5",
    )

    engine._update_symbol_loss_cooldown_from_fill(
        symbol="AAPL",
        slippage_bps=8.0,
        realized_pnl=-5.0,
    )
    allowed, context = engine._symbol_repeat_loss_blocklist_allows_opening(symbol="AAPL")

    assert allowed is False
    assert context["reason"] == "symbol_repeat_loss_blocklist"


def test_order_ack_timeout_recovery_clears_state(monkeypatch):
    engine = _engine_stub()
    engine._last_order_ack_timeout_mono = 10.0
    engine._last_order_ack_timeout_order_id = "oid-1"
    engine._last_order_ack_timeout_client_order_id = "cid-1"
    clock = {"value": 100.0}
    updates: list[dict[str, Any]] = []
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setattr(
        lt.runtime_state,
        "update_broker_status",
        lambda **kwargs: updates.append(dict(kwargs)),
    )
    monkeypatch.setenv("AI_TRADING_ORDER_ACK_RECOVERY_SEC", "30")

    recovered = engine._maybe_recover_order_ack_timeout(open_orders_count=0)

    assert recovered is True
    assert engine._last_order_ack_timeout_mono == 0.0
    assert engine._last_order_ack_timeout_order_id is None
    assert engine._last_order_ack_timeout_client_order_id is None
    assert updates
    assert updates[-1]["last_error"] is None


def test_resolve_order_submit_cap_uses_bootstrap_defaults(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "bootstrap"})
    engine._engine_started_mono = 100.0
    engine._engine_cycle_index = 1
    monkeypatch.setattr(lt, "monotonic_time", lambda: 110.0)
    monkeypatch.delenv("EXECUTION_MAX_NEW_ORDERS_PER_CYCLE", raising=False)
    monkeypatch.delenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", raising=False)
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_MAX_NEW_ORDERS_PER_CYCLE", "2")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_CAP_CYCLES", "3")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_CAP_SECONDS", "180")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 2
    assert source == "bootstrap"


def test_resolve_order_submit_cap_combines_configured_and_bootstrap(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "bootstrap"})
    engine._engine_started_mono = 100.0
    engine._engine_cycle_index = 1
    monkeypatch.setattr(lt, "monotonic_time", lambda: 110.0)
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "1")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_MAX_NEW_ORDERS_PER_CYCLE", "3")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 1
    assert source == "configured+bootstrap"


def test_resolve_order_submit_cap_includes_adaptive(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "bootstrap"})
    engine._engine_started_mono = 100.0
    engine._engine_cycle_index = 1
    engine._adaptive_new_orders_cap = 2
    monkeypatch.setattr(lt, "monotonic_time", lambda: 110.0)
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "5")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_MAX_NEW_ORDERS_PER_CYCLE", "4")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 2
    assert source == "configured+bootstrap+adaptive"


def test_resolve_order_submit_cap_includes_pending_backlog(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "runtime"})
    engine._pending_orders = {"AAPL": {"status": "pending_new"}}
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "5")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_VALUE", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_CAP_ENABLED", "0")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 1
    assert source == "configured+pending_backlog"


def test_resolve_order_submit_cap_includes_cancel_ratio(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "runtime"})
    engine._cancel_ratio_adaptive_new_orders_cap = 2
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "5")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "100")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 2
    assert source == "configured+cancel_ratio"


def test_resolve_order_submit_cap_applies_pacing_relax_floor(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "runtime"})
    engine._pacing_relax_new_orders_cap = 4
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "2")
    monkeypatch.setenv("AI_TRADING_BOOTSTRAP_ORDER_CAP_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "100")

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 4
    assert source == "configured+pacing_relax"


def test_resolve_order_submit_cap_includes_opening_ramp(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "runtime"})
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RAMP_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RAMP_WINDOW_SEC", "1200")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RAMP_MIN_SCALE", "0.4")
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "10")
    monkeypatch.setattr(engine, "_opening_provider_guard_elapsed_seconds", lambda: 120.0)

    cap, source = engine._resolve_order_submit_cap()

    assert cap is not None
    assert int(cap) < 10
    assert "opening_ramp" in source


def test_resolve_order_submit_cap_applies_stop_bleed_scaling(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_MAX_NEW_ORDERS_PER_CYCLE", "10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_STOP_BLEED_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_STOP_BLEED_CAP_SCALE", "0.4")
    monkeypatch.setenv("AI_TRADING_EXECUTION_STOP_BLEED_HARD_CAPTURE_RATIO_FLOOR", "0.01")
    engine._runtime_gonogo_cache_context = {
        "gate_passed": False,
        "failed_checks": ["slippage_drag_bps"],
        "observed": {"slippage_drag_bps": 14.0, "execution_capture_ratio": 0.06},
    }

    cap, source = engine._resolve_order_submit_cap()

    assert cap == 4
    assert "stop_bleed" in source


def test_execution_quality_pause_blocks_openings(monkeypatch):
    engine = _engine_stub()
    clock = {"value": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["value"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_GOVERNOR_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_MIN_SUBMITTED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_LOOKBACK_CYCLES", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_FILL_RATIO_WARN", "0.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_FILL_RATIO_PAUSE", "0.3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_P95_FILL_SEC_WARN", "20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_P95_FILL_SEC_PAUSE", "40")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_PAUSE_COOLDOWN_SEC", "90")

    engine._update_execution_quality_governor(
        fill_ratio=0.1,
        filled_durations=[45.0, 60.0, 75.0],
        submitted=8,
    )
    allowed, context = engine._execution_quality_allows_openings()

    assert allowed is False
    assert context["reason"] == "execution_quality_pause"
    assert context["pause_remaining_s"] > 0.0


def test_execution_quality_insufficient_samples_do_not_throttle(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_GOVERNOR_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_QUALITY_MIN_SUBMITTED", "30")

    engine._update_execution_quality_governor(
        fill_ratio=0.0,
        filled_durations=[],
        submitted=0,
    )
    allowed, context = engine._execution_quality_allows_openings()
    cap, cap_context = engine._execution_quality_order_cap(baseline_cap=20)

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["state"] == "insufficient_samples"
    assert cap is None
    assert cap_context["reason"] == "normal"
    assert cap_context["state"] == "insufficient_samples"
    assert cap_context["pause_active"] is False
    assert cap_context["samples"] == 0


def test_cost_aware_entry_adaptive_context_uses_live_feedback(monkeypatch):
    engine = _engine_stub()
    engine._slippage_feedback_bps = deque([3.0, 5.0, 7.0, 9.0], maxlen=512)
    engine._markout_feedback_bps = deque([-6.0, -5.0, -4.0, -3.0], maxlen=512)
    engine._markout_feedback_last_context = {
        "sample_count": 24,
        "mean_bps": -4.5,
        "toxic": True,
        "threshold_bps": -4.0,
        "min_samples": 12,
    }
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_AWARE_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_AWARE_ADAPTIVE_MIN_SAMPLES", "3")

    context = engine._cost_aware_entry_adaptive_context()

    assert context["enabled"] is True
    assert context["sufficient_samples"] is True
    assert context["slippage_mean_bps"] == pytest.approx(6.0)
    assert context["additional_required_edge_bps"] > 0.0


def test_cancel_ratio_adaptive_cap_triggers_and_recovers(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_TRIGGER", "0.65")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_CLEAR", "0.40")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_SCALE", "0.50")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_MIN_CAP", "2")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_MIN_SUBMITTED", "8")

    engine._update_cancel_ratio_adaptive_cap(cancel_ratio=0.8, submitted=10)

    assert engine._cancel_ratio_adaptive_new_orders_cap == 5
    assert engine._cancel_ratio_adaptive_context.get("state") == "triggered"

    engine._update_cancel_ratio_adaptive_cap(cancel_ratio=0.3, submitted=10)

    assert engine._cancel_ratio_adaptive_new_orders_cap is None
    assert engine._cancel_ratio_adaptive_context.get("state") == "recovered"


def test_cancel_ratio_adaptive_cap_triggers_pacing_relax_when_quality_good(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_ADAPTIVE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_TRIGGER", "0.65")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_CANCEL_RATIO_MIN_SUBMITTED", "8")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_TRIGGER_PCT", "10")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_CLEAR_PCT", "4")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_MIN_SUBMITTED", "8")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_MAX_CANCEL_RATIO", "0.45")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_MAX_REJECT_RATE_PCT", "3.0")
    monkeypatch.setenv("AI_TRADING_ORDER_PACING_RELAX_CAP", "4")

    engine._update_cancel_ratio_adaptive_cap(
        cancel_ratio=0.10,
        submitted=12,
        pacing_cap_hit_rate_pct=25.0,
        reject_rate_pct=0.1,
    )
    assert engine._cancel_ratio_adaptive_new_orders_cap is None
    assert engine._pacing_relax_new_orders_cap == 4
    assert engine._cancel_ratio_adaptive_context.get("pacing_relax_state") == "triggered"

    engine._update_cancel_ratio_adaptive_cap(
        cancel_ratio=0.10,
        submitted=12,
        pacing_cap_hit_rate_pct=2.0,
        reject_rate_pct=0.1,
    )
    assert engine._pacing_relax_new_orders_cap is None
    assert engine._cancel_ratio_adaptive_context.get("pacing_relax_state") == "recovered"


def test_pending_backlog_cap_supports_adaptive_scaling(monkeypatch):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    engine._pending_orders = {
        f"ord-{idx}": {
            "status": "pending_new",
            "updated_at": (now_dt - timedelta(seconds=40 + idx)).isoformat(),
        }
        for idx in range(6)
    }
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "3")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_VALUE", "2")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_CAP_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_MIN_CAP", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_MAX_CAP", "4")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_STEP_ORDERS", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_AGE_SOFT_SEC", "600")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_ADAPTIVE_AGE_HARD_SEC", "1200")

    cap = engine._pending_backlog_order_cap()

    assert cap == 1
    context = getattr(engine, "_pending_backlog_last_context", {})
    assert context.get("adaptive_enabled") is True
    assert context.get("adaptive_cap") == 1
    assert context.get("selected_cap") == 1


def test_pending_backlog_cap_ignores_stale_local_pending(monkeypatch):
    engine = _engine_stub()
    stale_ts = (datetime.now(UTC) - timedelta(seconds=900)).isoformat()
    engine._pending_orders = {"ord-1": {"status": "pending_new", "updated_at": stale_ts}}

    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_VALUE", "1")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_LOCAL_STALE_SEC", "60")

    cap = engine._pending_backlog_order_cap()

    assert cap is None
    context = getattr(engine, "_pending_backlog_last_context", {})
    assert context.get("stale_ignored_count") == 1
    assert context.get("local_pending_count") == 0


def test_pending_backlog_local_stale_default_respects_sweep_threshold(monkeypatch):
    engine = _engine_stub()
    monkeypatch.delenv("AI_TRADING_PENDING_BACKLOG_LOCAL_STALE_SEC", raising=False)
    monkeypatch.setenv("AI_TRADING_PENDING_STALE_SWEEP_SEC", "240")

    stale_seconds = engine._pending_backlog_local_stale_seconds()

    assert stale_seconds == 240.0


def test_pending_backlog_hard_block_by_count(monkeypatch):
    engine = _engine_stub()
    engine._pending_orders = {
        "ord-1": {"status": "pending_new"},
        "ord-2": {"status": "pending_new"},
    }
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "10")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_HARD_BLOCK_COUNT", "2")

    cap = engine._pending_backlog_order_cap()

    assert cap == 0
    context = getattr(engine, "_pending_backlog_last_context", {})
    assert context.get("hard_block_triggered") is True
    assert "count" in tuple(context.get("hard_block_reasons", ()))


def test_pending_backlog_hard_block_by_age(monkeypatch):
    engine = _engine_stub()
    stale_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
    engine._pending_orders = {"ord-1": {"status": "pending_new", "updated_at": stale_ts}}
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_CAP_THRESHOLD", "10")
    monkeypatch.setenv("AI_TRADING_PENDING_BACKLOG_HARD_BLOCK_AGE_SEC", "300")

    cap = engine._pending_backlog_order_cap()

    assert cap == 0
    context = getattr(engine, "_pending_backlog_last_context", {})
    assert context.get("hard_block_triggered") is True
    assert "age" in tuple(context.get("hard_block_reasons", ()))


def test_ensure_initialized_uses_existing_client_validation(monkeypatch):
    engine = _engine_stub()
    engine.trading_client = object()
    engine.is_initialized = False
    init_calls: list[bool] = []
    monkeypatch.setattr(engine, "_validate_connection", lambda: True)

    def _initialize() -> bool:
        init_calls.append(True)
        return False

    monkeypatch.setattr(engine, "initialize", _initialize)

    assert engine._ensure_initialized() is True
    assert engine.is_initialized is True
    assert init_calls == []


def test_resolve_midpoint_offset_bps_honors_annotation_and_clamp(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_MAX_OFFSET_BPS", "12")
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_MIN_OFFSET_BPS", "2")
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_HARD_CAP_BPS", "20")
    monkeypatch.setenv("AI_TRADING_ADAPTIVE_LIMIT_OFFSET_ENABLED", "0")

    resolved = engine._resolve_midpoint_offset_bps(
        symbol="AAPL",
        annotations={"execution_aggressiveness_bps": 15},
        metadata=None,
    )
    clamped = engine._resolve_midpoint_offset_bps(
        symbol="AAPL",
        annotations={"execution_aggressiveness_bps": 50},
        metadata=None,
    )

    assert resolved == 15
    assert clamped == 20


def test_resolve_midpoint_offset_bps_applies_symbol_adaptive_ewma(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_MAX_OFFSET_BPS", "12")
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_MIN_OFFSET_BPS", "2")
    monkeypatch.setenv("AI_TRADING_MIDPOINT_LIMIT_HARD_CAP_BPS", "25")
    monkeypatch.setenv("AI_TRADING_ADAPTIVE_LIMIT_OFFSET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_ADAPTIVE_LIMIT_OFFSET_WEIGHT", "1.0")
    monkeypatch.setattr("ai_trading.execution.slippage_log.get_ewma_cost_bps", lambda _symbol, default=2.0: 18.0)

    resolved = engine._resolve_midpoint_offset_bps(
        symbol="AAPL",
        annotations=None,
        metadata=None,
    )

    assert resolved == 18.0


def test_warmup_data_only_mode_defaults_to_block_orders(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_WARMUP_MODE", "1")
    monkeypatch.delenv("AI_TRADING_WARMUP_ALLOW_ORDERS", raising=False)
    assert engine._warmup_data_only_mode_active() is True


def test_warmup_data_only_mode_can_allow_orders(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_WARMUP_MODE", "1")
    monkeypatch.setenv("AI_TRADING_WARMUP_ALLOW_ORDERS", "1")
    assert engine._warmup_data_only_mode_active() is False


def test_warmup_data_only_mode_does_not_block_after_active_phase(monkeypatch):
    engine = _engine_stub()
    engine.ctx = SimpleNamespace(state={"service_phase": "active"})
    monkeypatch.setenv("AI_TRADING_WARMUP_MODE", "1")
    monkeypatch.delenv("AI_TRADING_WARMUP_ALLOW_ORDERS", raising=False)

    assert engine._warmup_data_only_mode_active() is False


def test_execute_order_skips_submit_during_data_only_warmup(monkeypatch, caplog):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_WARMUP_MODE", "1")
    monkeypatch.delenv("AI_TRADING_WARMUP_ALLOW_ORDERS", raising=False)

    caplog.set_level(logging.INFO)
    result = engine.execute_order("AAPL", "buy", 1, order_type="market")

    assert result is None
    assert any(
        record.message == "ORDER_SUBMIT_SKIPPED"
        and getattr(record, "reason", None) == "warmup_data_only"
        for record in caplog.records
    )


def test_skip_submit_records_execution_quality_event(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )

    engine._skip_submit(
        symbol="AAPL",
        side="buy",
        reason="unit_skip_reason",
        order_type="limit",
        detail="unit detail",
        context={"gate": "test"},
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["event"] == "submit_skipped"
    assert payload["status"] == "skipped"
    assert payload["reason"] == "unit_skip_reason"
    assert payload["symbol"] == "AAPL"
    assert payload["side"] == "buy"


def test_skip_submit_precheck_adds_failed_checks_field(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )

    engine._skip_submit(
        symbol="AAPL",
        side="buy",
        reason="pre_execution_order_checks_failed",
        order_type="limit",
        detail="symbol_intraday_slippage_budget",
        context={"gate": "test"},
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["failed_checks"] == ["symbol_intraday_slippage_budget"]


def test_submit_failure_records_execution_quality_event(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )

    engine._record_submit_failure(
        symbol="MSFT",
        side="sell",
        reason="unit_failure_reason",
        client_order_id="cid-submit-fail-1",
        order_type="market",
        status_code=503,
        detail="upstream unavailable",
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["event"] == "submit_failed"
    assert payload["status"] == "failed"
    assert payload["reason"] == "unit_failure_reason"
    assert payload["symbol"] == "MSFT"
    assert payload["side"] == "sell"
    assert payload["phase"] in {"active", "bootstrap", "warmup", "reconcile", "unknown"}
    assert payload["trace_id"] == "cid-submit-fail-1"
    assert payload["client_order_id"] == "cid-submit-fail-1"
    assert payload["error_code"] == 503
    assert payload["status_code"] == 503
    assert payload["submit_no_result_failure"] is False


def test_execution_quality_event_enriches_phase_trace_and_error_code(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(engine, "_service_phase", lambda: "active")
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )

    engine._record_execution_quality_event(
        {
            "event": "submit_failed",
            "status": "failed",
            "reason": "submit_no_result",
            "client_order_id": "cid-telemetry-1",
        }
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["phase"] == "active"
    assert payload["trace_id"] == "cid-telemetry-1"
    assert payload["error_code"] == "submit_no_result"
    assert payload["submit_no_result_failure"] is True
    assert payload["submit_no_result_error_fingerprint"]


def test_persist_fill_derived_trade_record_preserves_sell_short_side(monkeypatch):
    engine = _engine_stub()
    fill_records: list[dict[str, Any]] = []
    fill_events: list[dict[str, Any]] = []
    reentry_sides: list[str] = []
    tca_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(lt, "record_trade_fill", lambda payload: fill_records.append(dict(payload)))
    monkeypatch.setattr(engine, "_record_runtime_fill_event", lambda payload: fill_events.append(dict(payload)))
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(
        engine,
        "_arm_symbol_reentry_cooldown_from_fill",
        lambda **kwargs: reentry_sides.append(str(kwargs["side"])),
    )
    monkeypatch.setattr(
        engine,
        "_reconcile_pending_tca_from_fill",
        lambda **kwargs: tca_calls.append(dict(kwargs)),
    )

    engine._persist_fill_derived_trade_record(
        symbol="AAPL",
        side="sell_short",
        filled_qty=2.0,
        fill_price=99.0,
        expected_price=100.0,
        order_id="ord-short-1",
        client_order_id="cid-short-1",
        order_status="filled",
        signal=None,
        timestamp=datetime(2026, 4, 26, tzinfo=UTC),
        closing_position=False,
        runtime_payload={
            "correlation_id": "correlation-short-1",
            "source_timestamp": "2026-04-26T13:30:00+00:00",
            "decision_ts": "2026-04-26T13:30:01+00:00",
            "quote_timestamp": "2026-04-26T13:30:00.900000+00:00",
            "paper_sampling_reservation_token": "reservation-short-1",
        },
    )

    assert fill_records[-1]["side"] == "sell_short"
    assert fill_events[-1]["side"] == "sell_short"
    assert reentry_sides == ["sell_short"]
    assert fill_records[-1]["correlation_id"] == "correlation-short-1"
    assert fill_records[-1]["evidence_type"] == "fill_execution"
    assert fill_records[-1]["fill_based_evidence"] is True
    assert fill_records[-1]["promotion_eligible"] is True
    assert fill_records[-1]["paper_sampling_reservation_token"] == (
        "reservation-short-1"
    )
    assert tca_calls[-1]["side"] == "sell_short"
    assert tca_calls[-1]["correlation_id"] == "correlation-short-1"


def test_closing_fill_preserves_decision_and_position_lineage(monkeypatch):
    engine = _engine_stub()
    fill_records: list[dict[str, Any]] = []
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(lt, "record_trade_fill", lambda payload: fill_records.append(dict(payload)))
    monkeypatch.setattr(engine, "_record_runtime_fill_event", lambda _payload: None)
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_arm_symbol_reentry_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_reconcile_pending_tca_from_fill", lambda **_kwargs: None)

    engine._persist_fill_derived_trade_record(
        symbol="AMZN",
        side="sell",
        filled_qty=1.0,
        fill_price=268.30,
        expected_price=268.30,
        order_id="exit-order",
        client_order_id="exit-client",
        order_status="filled",
        signal=None,
        timestamp=datetime(2026, 8, 13, tzinfo=UTC),
        closing_position=True,
        runtime_payload={
            "correlation_id": "exit-decision",
            "metadata": {"correlation_id": "entry-decision", "closing_position": True},
        },
    )

    record = fill_records[-1]
    assert record["decision_correlation_id"] == "exit-decision"
    assert record["position_entry_correlation_id"] == "entry-decision"
    assert record["correlation_id"] == "entry-decision"
    assert record["closing_position"] is True
    assert record["order_role"] == "exit"


def test_live_side_normalizer_preserves_short_open_vocabulary():
    engine = _engine_stub()
    engine._position_tracker = {}
    engine._position_tracker_last_sync_mono = 0.0

    assert engine._normalized_order_side("sell_short") == "sell_short"
    assert engine._normalized_order_side("short") == "sell_short"
    assert engine._normalized_order_side("sellshort") == "sell_short"
    assert engine._normalized_order_side("sell") == "sell"
    assert engine._normalized_order_side("exit") == "sell"

    engine.trading_client = SimpleNamespace(
        get_open_position=lambda _symbol: SimpleNamespace(qty="7", side="sell_short")
    )

    assert engine._position_quantity("MSFT") == -7

    engine._update_position_tracker_snapshot(
        [SimpleNamespace(symbol="TSLA", qty="3", side="sell_short")]
    )

    assert engine._position_tracker["TSLA"] == -3


def test_short_open_reentry_and_learning_buckets_keep_sell_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_SEC", "60")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_REGIME_ADAPTIVE_ENABLED",
        "0",
    )
    monkeypatch.setattr(lt, "monotonic_time", lambda: 1000.0)
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "opening"},
    )

    engine._arm_symbol_reentry_cooldown_from_fill(symbol="AAPL", side="sell_short")

    assert ("AAPL", "sell_short") in engine._symbol_reentry_cooldown_until
    allowed, context = engine._symbol_reentry_cooldown_allows_opening(
        symbol="AAPL",
        side="sell_short",
    )
    assert allowed is False
    assert context["side"] == "sell_short"

    bucket = engine._execution_learning_bucket_context(
        symbol="AAPL",
        side="sell_short",
        market_regime="trend",
        execution_profile_context={
            "profile": "passive",
            "session_regime": "opening",
        },
    )
    assert bucket["side"] == "sell_short"
    assert bucket["bucket_key"] == "opening:passive:sell_short"
    assert bucket["symbol_bucket_key"] == "AAPL:opening:trend:passive:sell_short"


def test_pending_reconcile_preserves_sell_short_fill_side(monkeypatch):
    engine = _engine_stub()
    old_ts = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    engine._pending_orders = {
        "ord-short-reconcile": {
            "status": "pending_new",
            "symbol": "MSFT",
            "side": "sell_short",
            "qty": 4,
            "filled_qty": 0,
            "order_id": "ord-short-reconcile",
            "client_order_id": "cid-short-reconcile",
            "updated_at": old_ts,
            "expected_price": 100.0,
        }
    }
    persisted: list[dict[str, Any]] = []
    order_events: list[dict[str, Any]] = []

    engine.trading_client = SimpleNamespace(
        get_order_by_id=lambda _order_id: {
            "id": "ord-short-reconcile",
            "client_order_id": "cid-short-reconcile",
            "symbol": "MSFT",
            "side": "sell_short",
            "qty": "4",
            "filled_qty": "4",
            "filled_avg_price": "99.5",
            "status": "filled",
            "filled_at": datetime(2026, 4, 26, tzinfo=UTC).isoformat(),
        }
    )
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(engine, "_record_runtime_order_event", lambda payload: order_events.append(dict(payload)))
    monkeypatch.setattr(lt, "record_trade_fill", lambda payload: persisted.append(dict(payload)))
    monkeypatch.setattr(engine, "_record_runtime_fill_event", lambda _payload: None)
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_arm_symbol_reentry_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_reconcile_pending_tca_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_record_cycle_order_outcome", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_update_markout_feedback", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_update_execution_learning_feedback", lambda **_kwargs: None)

    engine._reconcile_pending_order_runtime_artifacts(open_orders=[])

    assert persisted[-1]["side"] == "sell_short"
    assert any(
        row.get("event") == "final_state"
        and row.get("side") == "sell_short"
        for row in order_events
    )
    assert engine._pending_orders == {}


def test_submit_no_result_symbol_backoff_triggers_after_cluster(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: False)
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_WINDOW_SEC", "600"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_TRIGGER_COUNT", "3"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_COOLDOWN_SEC", "120"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ALERT_COOLDOWN_SEC", "0"
    )
    now = {"value": 10_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    for idx in range(3):
        now["value"] = 10_000.0 + float(idx)
        engine._record_submit_failure(
            symbol="GOOGL",
            side="buy",
            reason="submit_no_result",
            client_order_id=f"cid-snr-{idx}",
            order_type="limit",
            status_code=504,
            detail="no broker response",
        )

    allowed, context = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="GOOGL"
    )
    assert allowed is False
    assert context["reason"] == "submit_no_result_symbol_backoff"
    assert context["cluster_count"] >= 3


def test_submit_no_result_symbol_backoff_expires(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1"
    )
    now = {"value": 20_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))
    engine._symbol_submit_no_result_backoff_until["AAPL"] = float(now["value"] + 10.0)
    engine._symbol_submit_no_result_backoff_reason["AAPL"] = "submit_no_result_504_cluster"
    engine._symbol_submit_no_result_last_cluster_count["AAPL"] = 6

    allowed, _context = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="AAPL"
    )
    assert allowed is False

    now["value"] = 20_020.0
    allowed_after, context_after = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="AAPL"
    )
    assert allowed_after is True
    assert context_after["reason"] == "backoff_inactive"


def test_submit_no_result_symbol_backoff_uses_session_close_window(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_TRIGGER_COUNT", "1"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_COOLDOWN_SEC", "120"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_UNTIL_SESSION_CLOSE",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ALERT_COOLDOWN_SEC", "0"
    )
    now = {"value": 30_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    class _SessionDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 4, 14, 15, 0, 0, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _SessionDateTime)

    engine._record_submit_failure(
        symbol="AAPL",
        side="buy",
        reason="submit_no_result",
        client_order_id="cid-snr-session-close-1",
        order_type="limit",
        status_code=504,
        detail="no broker response",
    )

    allowed, context = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="AAPL"
    )
    assert allowed is False
    assert context["reason"] == "submit_no_result_symbol_backoff"
    assert float(context["remaining_seconds"]) > 3000.0
    assert float(context["remaining_seconds"]) <= 3600.0


def test_submit_no_result_symbol_backoff_session_close_falls_back_offhours(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_TRIGGER_COUNT", "1"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_COOLDOWN_SEC", "120"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_UNTIL_SESSION_CLOSE",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ALERT_COOLDOWN_SEC", "0"
    )
    now = {"value": 40_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    class _AfterHoursDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 4, 14, 16, 30, 0, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _AfterHoursDateTime)

    engine._record_submit_failure(
        symbol="MSFT",
        side="sell",
        reason="submit_no_result",
        client_order_id="cid-snr-after-hours-1",
        order_type="limit",
        status_code=504,
        detail="no broker response",
    )

    allowed, context = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="MSFT"
    )
    assert allowed is False
    assert context["reason"] == "submit_no_result_symbol_backoff"
    assert 100.0 <= float(context["remaining_seconds"]) <= 120.0


def test_submit_no_result_fingerprint_backoff_triggers_without_symbol_backoff(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_TRIGGER_COUNT", "99"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_FINGERPRINT_BACKOFF_TRIGGER_COUNT", "2"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_FINGERPRINT_BACKOFF_BASE_COOLDOWN_SEC", "90"
    )
    now = {"value": 40_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    for idx in range(2):
        now["value"] = 40_000.0 + float(idx)
        engine._record_submit_failure(
            symbol="AAPL",
            side="buy",
            reason="submit_no_result",
            client_order_id=f"cid-fp-{idx}",
            order_type="limit",
            status_code=504,
            detail="no broker response",
        )

    allowed, context = engine._symbol_submit_no_result_backoff_allows_opening(
        symbol="AAPL"
    )
    assert allowed is False
    assert context["reason"] == "submit_no_result_fingerprint_backoff"
    assert context["cluster_count"] >= 2


def test_submit_no_result_broker_health_backoff_blocks_new_openings(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_SYMBOL_BACKOFF_TRIGGER_COUNT", "99"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_BROKER_HEALTH_GUARD_ENABLED", "1"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_BROKER_HEALTH_TRIGGER_COUNT", "2"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_BROKER_HEALTH_MIN_SYMBOLS", "2"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_BROKER_HEALTH_COOLDOWN_SEC", "60"
    )
    now = {"value": 50_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    engine._record_submit_failure(
        symbol="AAPL",
        side="buy",
        reason="submit_no_result",
        client_order_id="cid-bh-1",
        order_type="limit",
        status_code=504,
        detail="no broker response",
    )
    now["value"] += 1.0
    engine._record_submit_failure(
        symbol="MSFT",
        side="buy",
        reason="submit_no_result",
        client_order_id="cid-bh-2",
        order_type="limit",
        status_code=504,
        detail="no broker response",
    )

    allowed, context = engine._submit_no_result_broker_health_allows_opening(
        symbol="NVDA"
    )
    assert allowed is False
    assert context["reason"] == "submit_no_result_broker_health_backoff"

    now["value"] += 120.0
    allowed_after, context_after = engine._submit_no_result_broker_health_allows_opening(
        symbol="NVDA"
    )
    assert allowed_after is True
    assert context_after["reason"] == "backoff_inactive"


def test_adaptive_submit_no_result_recovery_wait_scales_with_backoff_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    now = {"value": 70_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_RECOVERY_WAIT_MAX_SECONDS", "5.0"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_RECOVERY_WAIT_FINGERPRINT_MULTIPLIER",
        "1.8",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SUBMIT_NO_RESULT_RECOVERY_WAIT_BROKER_HEALTH_MULTIPLIER",
        "2.5",
    )
    engine._symbol_submit_no_result_last_fingerprint["AAPL"] = "504:no_broker_response"
    engine._submit_no_result_fingerprint_backoff_until[
        "504:no_broker_response"
    ] = float(now["value"]) + 120.0
    engine._submit_no_result_broker_health_backoff_until_mono = (
        float(now["value"]) + 90.0
    )

    adapted_wait, context = engine._adaptive_submit_no_result_recovery_wait_seconds(
        base_wait_seconds=2.0,
        symbol="AAPL",
    )

    assert adapted_wait == pytest.approx(5.0)
    assert context["applied"] is True
    assert context["multiplier"] == pytest.approx(2.5)
    assert context["error_fingerprint"] == "504:no_broker_response"
    assert context["fingerprint_backoff_remaining_s"] > 0.0
    assert context["broker_health_backoff_remaining_s"] > 0.0


def test_sample_formation_override_applies_when_execution_quality_starved(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SAMPLE_FORMATION_EXPLORATION_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_REQUIRE_INSUFFICIENT_SAMPLES", "1"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_SYMBOLS", "AAPL,MSFT"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_MAX_EVENTS_PER_WINDOW", "2"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_MAX_EVENTS_PER_SYMBOL_PER_WINDOW", "1"
    )
    monkeypatch.setattr(
        engine,
        "_execution_quality_context",
        lambda: {
            "enabled": True,
            "state": "insufficient_samples",
            "scale": 1.0,
            "pause_active": False,
            "pause_remaining_s": 0.0,
        },
    )
    now = {"value": 60_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))

    action_first, context_first = (
        engine._maybe_override_passive_fill_low_prob_action_for_sample_formation(
            symbol="AAPL",
            action_token="skip",
            fill_probability=0.19,
            threshold=0.32,
        )
    )
    assert action_first == "ioc"
    assert context_first["applied"] is True

    now["value"] += 1.0
    action_second, context_second = (
        engine._maybe_override_passive_fill_low_prob_action_for_sample_formation(
            symbol="AAPL",
            action_token="skip",
            fill_probability=0.17,
            threshold=0.31,
        )
    )
    assert action_second == "skip"
    assert context_second["reason"] == "symbol_quota_exhausted"


def test_sample_formation_override_allowlist_wildcard_allows_any_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_SAMPLE_FORMATION_EXPLORATION_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_REQUIRE_INSUFFICIENT_SAMPLES", "1"
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SAMPLE_FORMATION_SYMBOLS", "*")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_MAX_EVENTS_PER_WINDOW", "3"
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SAMPLE_FORMATION_MAX_EVENTS_PER_SYMBOL_PER_WINDOW", "2"
    )
    monkeypatch.setattr(
        engine,
        "_execution_quality_context",
        lambda: {
            "enabled": True,
            "state": "insufficient_samples",
            "scale": 1.0,
            "pause_active": False,
            "pause_remaining_s": 0.0,
        },
    )
    monkeypatch.setattr(lt, "monotonic_time", lambda: 80_000.0)

    action, context = (
        engine._maybe_override_passive_fill_low_prob_action_for_sample_formation(
            symbol="QCOM",
            action_token="skip",
            fill_probability=0.14,
            threshold=0.27,
        )
    )
    assert action == "ioc"
    assert context["applied"] is True
    assert context["allowlist_mode"] == "all"
    assert context["allowlist_size"] == 0


def test_record_cycle_outcome_records_live_submit_outcome_edge_telemetry(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )
    monkeypatch.setattr(engine, "_update_edge_realism_feedback", lambda **_kwargs: None)

    engine._record_cycle_order_outcome(
        symbol="AAPL",
        side="buy",
        status="filled",
        fill_source="live",
        expected_net_edge_bps=8.5,
        realized_net_edge_bps=2.0,
        turnover_notional=1500.0,
        ack_timed_out=False,
        model_id="ml-main",
        model_version="2026-04-07",
        config_snapshot_hash="cfg-123",
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["event"] == "submit_outcome"
    assert payload["status"] == "filled"
    assert payload["symbol"] == "AAPL"
    assert payload["side"] == "buy"
    assert payload["expected_net_edge_bps"] == pytest.approx(8.5)
    assert payload["realized_net_edge_bps"] == pytest.approx(2.0)
    assert payload["realization_gap_bps"] == pytest.approx(-6.5)
    assert payload["model_id"] == "ml-main"
    assert payload["model_version"] == "2026-04-07"
    assert payload["config_snapshot_hash"] == "cfg-123"


def test_record_cycle_outcome_treats_broker_reconcile_fill_source_as_live(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []
    edge_updates: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )
    monkeypatch.setattr(
        engine,
        "_update_edge_realism_feedback",
        lambda **kwargs: edge_updates.append(dict(kwargs)),
    )

    engine._record_cycle_order_outcome(
        symbol="MSFT",
        side="sell",
        status="filled",
        fill_source="broker_reconcile",
        expected_net_edge_bps=10.0,
        realized_net_edge_bps=4.0,
        turnover_notional=2000.0,
        ack_timed_out=False,
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["event"] == "submit_outcome"
    assert payload["status"] == "filled"
    assert payload["fill_source"] == "live"
    assert payload["expected_net_edge_bps"] == pytest.approx(10.0)
    assert payload["realized_net_edge_bps"] == pytest.approx(4.0)
    assert edge_updates


def test_record_cycle_outcome_adds_liquidity_role_and_venue_session(monkeypatch):
    engine = _engine_stub()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine,
        "_append_runtime_jsonl",
        lambda **kwargs: captured.append(dict(kwargs)),
    )
    monkeypatch.setattr(engine, "_update_edge_realism_feedback", lambda **_kwargs: None)

    engine._record_cycle_order_outcome(
        symbol="AAPL",
        side="buy",
        status="filled",
        fill_source="live",
        expected_net_edge_bps=8.0,
        realized_net_edge_bps=2.0,
        fill_price=101.0,
        bid=100.0,
        ask=101.0,
        order_type="limit",
        time_in_force="day",
        venue="XNYS",
        session_regime="opening",
    )

    quality_rows = [
        row
        for row in captured
        if row.get("env_key") == "AI_TRADING_EXEC_QUALITY_EVENTS_PATH"
    ]
    assert quality_rows
    payload = quality_rows[-1]["payload"]
    assert payload["liquidity_role"] in {"taker", "maker", "mixed"}
    assert payload["venue"] == "XNYS"
    assert payload["venue_session"] == "XNYS:opening"


def test_execution_kpi_snapshot_and_alerts(monkeypatch, caplog):
    engine = _engine_stub()
    now_dt = datetime.now(UTC)
    engine._cycle_order_outcomes = [
        {"status": "pending_new", "duration_s": 12.0, "ack_timed_out": True},
        {"status": "canceled", "duration_s": 20.0, "ack_timed_out": False},
    ]
    engine._broker_sync = SimpleNamespace(
        open_orders=(SimpleNamespace(status="pending_new", created_at=now_dt - timedelta(seconds=180)),),
        timestamp=lt.monotonic_time(), fresh=True, open_orders_fresh=True,
    )
    engine._list_open_orders_snapshot = lambda: pytest.fail("KPI reporting must not rescan broker history")

    monkeypatch.setenv("AI_TRADING_EXEC_KPI_ALERTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_KPI_MIN_FILL_RATIO", "0.90")
    monkeypatch.setenv("AI_TRADING_KPI_MAX_CANCEL_RATIO", "0.10")
    monkeypatch.setenv("AI_TRADING_KPI_MAX_CANCEL_NEW_RATIO", "0.10")
    monkeypatch.setenv("AI_TRADING_KPI_MAX_MEDIAN_PENDING_SEC", "5")
    monkeypatch.setenv("AI_TRADING_KPI_PENDING_AGE_ALERT_SEC", "60")
    monkeypatch.setenv("AI_TRADING_KPI_LOW_FILL_MIN_SUBMITTED", "1")

    emitted: list[str] = []
    import ai_trading.monitoring.alerts as alerts_mod

    def _emit_runtime_alert(event: str, **kwargs):
        del kwargs
        emitted.append(event)

    monkeypatch.setattr(alerts_mod, "emit_runtime_alert", _emit_runtime_alert)

    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()

    snapshots = [
        record for record in caplog.records
        if record.message == "EXECUTION_KPI_SNAPSHOT"
    ]
    assert snapshots
    assert snapshots[-1].open_orders_snapshot_ms >= 0
    assert snapshots[-1].open_orders_snapshot_source == "broker_sync"
    assert snapshots[-1].open_orders_snapshot_available is True
    assert snapshots[-1].open_pending_count == 1
    assert "ALERT_EXEC_KPI_LOW_FILL_RATIO" in emitted
    assert "ALERT_EXEC_KPI_HIGH_CANCEL_RATIO" in emitted
    assert "ALERT_EXEC_KPI_HIGH_CANCEL_NEW_RATIO" in emitted
    assert "ALERT_EXEC_KPI_MEDIAN_PENDING_HIGH" in emitted
    assert "ALERT_EXEC_KPI_OPEN_PENDING_AGED" in emitted


@pytest.mark.parametrize("failure", ["missing", "stale", "failed", "future", "unknown"])
def test_execution_kpi_unavailable_inventory_is_unknown_without_broker_read(failure, caplog):
    engine = _engine_stub()
    engine._cycle_order_outcomes = [{"status": "skipped", "reason": "precheck"}]
    engine._list_open_orders_snapshot = lambda: pytest.fail("reporting caused a broker read")
    engine._broker_sync = None if failure == "missing" else SimpleNamespace(
        open_orders=(), fresh=failure != "failed", open_orders_fresh=True,
        timestamp=lt.monotonic_time() + (1 if failure == "future" else -61 if failure == "stale" else 0),
    )
    engine._broker_open_orders_unknown = failure == "unknown"
    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()
    snapshot = next(r for r in caplog.records if r.message == "EXECUTION_KPI_SNAPSHOT")
    assert snapshot.open_orders_snapshot_available is False
    assert snapshot.open_pending_count is None
    assert snapshot.oldest_pending_s is None


def test_execution_kpi_counts_pending_order_with_unknown_age(caplog):
    engine = _engine_stub()
    engine._cycle_order_outcomes = [{"status": "skipped", "reason": "precheck"}]
    engine._broker_sync = SimpleNamespace(
        open_orders=(SimpleNamespace(status="accepted"),),
        timestamp=lt.monotonic_time(), fresh=True, open_orders_fresh=True,
    )
    engine._order_age_seconds = lambda order, now: None
    engine._list_open_orders_snapshot = lambda: pytest.fail("reporting caused a broker read")
    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()
    snapshot = next(r for r in caplog.records if r.message == "EXECUTION_KPI_SNAPSHOT")
    assert snapshot.open_orders_snapshot_available is True
    assert snapshot.open_pending_count == 1
    assert snapshot.pending_age_unknown_count == 1
    assert snapshot.oldest_pending_s is None


def test_execution_kpi_low_fill_alert_respects_min_submitted(monkeypatch) -> None:
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {"status": "canceled", "duration_s": 8.0, "ack_timed_out": False},
    ]
    engine._list_open_orders_snapshot = lambda: []

    monkeypatch.setenv("AI_TRADING_EXEC_KPI_ALERTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_KPI_MIN_FILL_RATIO", "0.90")
    monkeypatch.setenv("AI_TRADING_KPI_LOW_FILL_MIN_SUBMITTED", "2")
    monkeypatch.setenv("AI_TRADING_KPI_MAX_CANCEL_RATIO", "1.0")
    monkeypatch.setenv("AI_TRADING_KPI_MAX_CANCEL_NEW_RATIO", "1.0")

    emitted: list[str] = []
    import ai_trading.monitoring.alerts as alerts_mod

    def _emit_runtime_alert(event: str, **kwargs):
        del kwargs
        emitted.append(event)

    monkeypatch.setattr(alerts_mod, "emit_runtime_alert", _emit_runtime_alert)
    engine._emit_cycle_execution_kpis()

    assert "ALERT_EXEC_KPI_LOW_FILL_RATIO" not in emitted


def test_execution_kpi_alerts_precheck_failure_spike(monkeypatch) -> None:
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "pre_execution_order_checks_failed", "duration_s": 0.1},
        {"status": "skipped", "reason": "order_pacing_cap", "duration_s": 0.1},
        {"status": "filled", "duration_s": 0.3, "ack_timed_out": False},
    ]
    engine._list_open_orders_snapshot = lambda: []

    monkeypatch.setenv("AI_TRADING_EXEC_KPI_ALERTS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_KPI_PRECHECK_FAIL_SPIKE_MIN_COUNT", "6")
    monkeypatch.setenv("AI_TRADING_KPI_PRECHECK_FAIL_SPIKE_MIN_RATIO", "0.70")
    monkeypatch.setenv("AI_TRADING_KPI_PRECHECK_FAIL_SPIKE_MIN_SKIPPED", "8")

    emitted: list[str] = []
    import ai_trading.monitoring.alerts as alerts_mod

    def _emit_runtime_alert(event: str, **kwargs):
        del kwargs
        emitted.append(event)

    monkeypatch.setattr(alerts_mod, "emit_runtime_alert", _emit_runtime_alert)
    engine._emit_cycle_execution_kpis()

    assert "ALERT_EXEC_KPI_PRECHECK_FAILURE_SPIKE" in emitted


def test_execution_kpi_snapshot_includes_lockout_and_skip_reasons(monkeypatch, caplog):
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {"status": "skipped", "reason": "broker_lock", "duration_s": 0.1, "ack_timed_out": False},
        {"status": "failed", "reason": "submit_exception", "duration_s": 0.2, "ack_timed_out": False},
        {"status": "filled", "duration_s": 0.3, "ack_timed_out": False},
    ]
    engine._list_open_orders_snapshot = lambda: []
    engine._broker_lock_reason = "unauthorized"
    engine._broker_locked_until = 160.0
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)

    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()

    record = next(rec for rec in caplog.records if rec.message == "EXECUTION_KPI_SNAPSHOT")
    assert record.submitted == 1
    assert record.failed == 1
    assert record.skipped == 1
    assert record.skip_reason_counts == {"broker_lock": 1}
    assert record.broker_lock_active is True
    assert record.broker_lock_reason == "unauthorized"
    assert record.broker_lock_ttl_s == pytest.approx(60.0, abs=0.1)


def test_execution_kpi_snapshot_records_slo_metrics(monkeypatch):
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {
            "status": "filled",
            "duration_s": 0.3,
            "ack_timed_out": False,
            "execution_drift_bps": 7.5,
            "realized_slippage_bps": 6.25,
        },
        {"status": "failed", "duration_s": 0.2, "ack_timed_out": False},
    ]
    engine._list_open_orders_snapshot = lambda: []

    import ai_trading.monitoring.slo as slo_mod

    reject_rate_samples: list[float] = []
    drift_samples: list[float] = []
    slippage_samples: list[float] = []
    pacing_cap_hit_rate_samples: list[float] = []
    monkeypatch.setattr(
        slo_mod,
        "record_order_reject_rate",
        lambda value: reject_rate_samples.append(float(value)),
    )
    monkeypatch.setattr(
        slo_mod,
        "record_execution_drift",
        lambda value: drift_samples.append(float(value)),
    )
    monkeypatch.setattr(
        slo_mod,
        "record_realized_slippage",
        lambda value: slippage_samples.append(float(value)),
    )
    monkeypatch.setattr(
        slo_mod,
        "record_order_pacing_cap_hit_rate",
        lambda value: pacing_cap_hit_rate_samples.append(float(value)),
    )

    engine._emit_cycle_execution_kpis()

    assert reject_rate_samples == pytest.approx([50.0])
    assert drift_samples == pytest.approx([7.5])
    assert slippage_samples == pytest.approx([6.25])
    assert pacing_cap_hit_rate_samples == pytest.approx([0.0])


def test_execution_kpi_snapshot_updates_skip_pressure_context() -> None:
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {"status": "skipped", "reason": "passive_fill_probability_low", "duration_s": 0.1},
        {"status": "skipped", "reason": "passive_fill_probability_low", "duration_s": 0.1},
        {"status": "failed", "reason": "submit_no_result", "duration_s": 0.1},
        {
            "status": "filled",
            "duration_s": 0.1,
            "fill_source": "live",
            "realized_net_edge_bps": -2.5,
            "expected_net_edge_bps": 5.0,
        },
    ]
    engine._list_open_orders_snapshot = lambda: []

    engine._emit_cycle_execution_kpis()

    context = getattr(engine, "_execution_skip_pressure_context", {})
    assert context["decision_count"] == 4
    assert context["skipped"] == 2
    assert context["failed"] == 1
    assert context["passive_fill_probability_low_skip_count"] == 2
    assert context["passive_fill_probability_low_skip_share"] == pytest.approx(1.0)
    assert context["submit_no_result_count"] == 1
    assert context["live_realized_net_edge_bps"] == pytest.approx(-2.5)
    assert context["live_expected_net_edge_bps"] == pytest.approx(5.0)
    assert context["live_edge_capture_ratio"] == pytest.approx(-0.5)
    assert context["live_realized_net_edge_samples"] == 1


def test_execution_kpi_snapshot_tracks_precheck_detail_reason(caplog) -> None:
    engine = _engine_stub()
    engine._runtime_exec_event_persistence_enabled = lambda: False
    engine._skip_submit(
        symbol="AAPL",
        side="buy",
        reason="pre_execution_order_checks_failed",
        order_type="limit",
        detail="runtime_gonogo_gate",
        context={"reason": "runtime_gonogo_gate"},
    )
    engine._list_open_orders_snapshot = lambda: []

    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()

    record = next(rec for rec in caplog.records if rec.message == "EXECUTION_KPI_SNAPSHOT")
    assert record.precheck_detail_counts == {"runtime_gonogo_gate": 1}


def test_execution_kpi_snapshot_includes_submit_no_result_fingerprint_and_rolling_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_REALIZED_BPS_ROLLING_WINDOW_SEC", "1800")
    now = {"value": 10_000.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(now["value"]))
    engine._record_cycle_order_outcome(
        symbol="AAPL",
        side="buy",
        status="filled",
        fill_source="live",
        realized_net_edge_bps=3.5,
    )
    engine._cycle_order_outcomes = [
        {
            "status": "failed",
            "reason": "submit_no_result",
            "submit_no_result_failure": True,
            "submit_no_result_error_fingerprint": "504:no_broker_response",
            "symbol": "AAPL",
            "duration_s": 0.1,
        },
        {
            "status": "filled",
            "duration_s": 0.1,
            "fill_source": "live",
            "realized_net_edge_bps": 3.5,
            "expected_net_edge_bps": 5.0,
        },
    ]
    engine._list_open_orders_snapshot = lambda: []

    engine._emit_cycle_execution_kpis()

    context = getattr(engine, "_execution_skip_pressure_context", {})
    assert context["submit_no_result_failure_count"] == 1
    assert context["submit_no_result_error_fingerprint_counts"] == {
        "504:no_broker_response": 1
    }
    assert context["submit_no_result_symbol_fingerprint_counts"] == {
        "AAPL|504:no_broker_response": 1
    }
    assert context["sum_realized_bps_30m"] == pytest.approx(3.5)
    assert context["sum_realized_bps_30m_samples"] == 1


def test_passive_fill_min_probability_relaxed_applies_under_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._execution_skip_pressure_context = {
        "updated_at_mono": 100.0,
        "decision_count": 60,
        "skipped": 30,
        "passive_fill_probability_low_skip_count": 24,
        "submit_no_result_count": 5,
        "live_realized_net_edge_bps": -2.0,
    }
    monkeypatch.setattr(lt, "monotonic_time", lambda: 120.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_PASSIVE_FILL_DYNAMIC_RELAX_REQUIRE_MARKET_OPEN", "0")

    threshold, context = engine._passive_fill_min_probability_relaxed(
        base_threshold=0.35,
        symbol="AAPL",
        side="buy",
    )

    assert threshold < 0.35
    assert context["applied"] is True
    assert context["reason"] == "applied"
    assert context["symbol"] == "AAPL"
    assert context["side"] == "buy"
    assert context["submit_no_result_count"] == 5
    assert context["passive_fill_probability_low_skip_share"] == pytest.approx(0.8)


def test_passive_fill_min_probability_relaxed_respects_realized_edge_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._execution_skip_pressure_context = {
        "updated_at_mono": 100.0,
        "decision_count": 60,
        "skipped": 30,
        "passive_fill_probability_low_skip_count": 24,
        "submit_no_result_count": 5,
        "live_realized_net_edge_bps": -20.0,
    }
    monkeypatch.setattr(lt, "monotonic_time", lambda: 120.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_PASSIVE_FILL_DYNAMIC_RELAX_REQUIRE_MARKET_OPEN", "0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PASSIVE_FILL_DYNAMIC_RELAX_MIN_REALIZED_EDGE_BPS",
        "-6.0",
    )

    threshold, context = engine._passive_fill_min_probability_relaxed(
        base_threshold=0.35,
        symbol="AAPL",
        side="buy",
    )

    assert threshold == pytest.approx(0.35)
    assert context["applied"] is False
    assert context["reason"] == "realized_edge_guardrail"


def test_update_markout_feedback_tracks_only_live_sources(monkeypatch):
    engine = _engine_stub()
    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: False,
    )

    engine._update_markout_feedback(
        symbol="AAPL",
        side="buy",
        status="filled",
        realized_net_edge_bps=-5.0,
        realized_slippage_bps=4.0,
        fill_source="reconcile_backfill",
    )
    assert len(engine._markout_feedback_bps) == 0
    assert len(engine._slippage_feedback_bps) == 1

    engine._update_markout_feedback(
        symbol="AAPL",
        side="buy",
        status="filled",
        realized_net_edge_bps=-6.0,
        realized_slippage_bps=5.0,
        fill_source="live",
    )
    assert len(engine._markout_feedback_bps) == 1
    assert engine._markout_feedback_last_context["sample_count"] == 1


def test_execution_adverse_selection_gate_uses_robust_markout_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_MIN_SAMPLES", "20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_SYMBOL_MIN_SAMPLES", "8")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_MAX_RISK_BPS", "4.0")
    monkeypatch.setenv("AI_TRADING_MARKOUT_FEEDBACK_ROBUST_MEAN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_MARKOUT_FEEDBACK_ROBUST_MIN_SAMPLES", "12")
    monkeypatch.setenv("AI_TRADING_MARKOUT_FEEDBACK_ROBUST_LOWER_Q", "0.10")
    monkeypatch.setenv("AI_TRADING_MARKOUT_FEEDBACK_ROBUST_UPPER_Q", "0.90")

    for _ in range(25):
        engine._update_markout_feedback(
            symbol="AAPL",
            side="buy",
            status="filled",
            realized_net_edge_bps=-1.0,
            realized_slippage_bps=0.5,
            fill_source="live",
        )
    engine._update_markout_feedback(
        symbol="AAPL",
        side="buy",
        status="filled",
        realized_net_edge_bps=-175.0,
        realized_slippage_bps=1.0,
        fill_source="live",
    )

    context = engine._observe_markout_feedback()
    assert context["sample_count"] == 26
    assert context["robust_mean_applied"] is True
    assert context["mean_bps_raw"] < -7.0
    assert context["mean_bps"] > -2.0

    allowed, adverse_context = engine._execution_adverse_selection_risk_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is True
    assert adverse_context["global_markout_mean_bps"] > -2.0
    assert adverse_context["global_markout_mean_bps_raw"] < -7.0


def test_execution_kpi_snapshot_includes_markout_feedback_fields(caplog):
    engine = _engine_stub()
    engine._cycle_order_outcomes = [
        {"status": "filled", "duration_s": 0.3, "ack_timed_out": False},
    ]
    engine._list_open_orders_snapshot = lambda: []
    engine._markout_feedback_last_context = {
        "sample_count": 8,
        "mean_bps": -3.25,
        "toxic": True,
        "threshold_bps": -4.0,
        "min_samples": 6,
    }
    engine._slippage_feedback_bps = deque([1.0, 3.0, 5.0, 7.0], maxlen=512)

    caplog.set_level(logging.INFO)
    engine._emit_cycle_execution_kpis()

    record = next(rec for rec in caplog.records if rec.message == "EXECUTION_KPI_SNAPSHOT")
    assert record.markout_sample_count == 8
    assert record.markout_toxic is True
    assert record.markout_mean_bps == pytest.approx(-3.25)
    assert record.slippage_volatility_bps > 0.0


def test_resolve_smart_order_route_applies_ioc_recommendation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()

    class _Router:
        @staticmethod
        def create_order_request(**_kwargs: Any) -> dict[str, Any]:
            return {
                "type": "ioc",
                "time_in_force": "IOC",
                "limit_price": 101.25,
            }

    monkeypatch.setattr(lt, "get_smart_router", lambda: _Router())
    context = engine._resolve_smart_order_route(
        symbol="AAPL",
        side="buy",
        quantity=5,
        order_type="limit",
        limit_price=100.9,
        bid=100.8,
        ask=101.0,
        quote_age_ms=300.0,
        degrade_active=False,
        markout_context={"toxic": False},
        manual_limit_requested=False,
    )

    assert context["enabled"] is True
    assert context["applied"] is True
    assert context["resolved_order_type"] == "limit"
    assert context["resolved_time_in_force"] == "ioc"


def test_resolve_smart_order_route_passes_execution_learning_to_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_MIN_SAMPLES", "5")
    captured: dict[str, Any] = {}
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-04-27T00:00:00+00:00",
        "global": {
            "samples": 20,
            "fills": 8,
            "fill_rate": 0.4,
            "slippage_samples": 20,
            "mean_slippage_bps": 2.0,
            "edge_samples": 20,
            "mean_net_edge_bps": 1.0,
        },
        "buckets": {},
        "symbol_buckets": {},
    }

    class _Router:
        @staticmethod
        def create_order_request(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "type": "marketable_limit",
                "time_in_force": "DAY",
                "limit_price": 100.95,
                "execution_edge_routing": {
                    "enabled": True,
                    "applied": True,
                    "reason": "low_fill_rate_guarded_offset",
                },
            }

    monkeypatch.setattr(lt, "get_smart_router", lambda: _Router())

    context = engine._resolve_smart_order_route(
        symbol="AAPL",
        side="buy",
        quantity=5,
        order_type="limit",
        limit_price=100.9,
        bid=100.8,
        ask=101.0,
        quote_age_ms=300.0,
        degrade_active=False,
        markout_context={"toxic": False},
        manual_limit_requested=False,
    )

    execution_context = captured["execution_context"]
    assert execution_context["active"] is True
    assert execution_context["fill_rate"] == pytest.approx(0.4)
    assert context["execution_edge_routing"]["applied"] is True
    assert context["resolved_limit_price"] == pytest.approx(100.95)


def test_apply_execution_policy_router_prefers_passive_when_conditions_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_ROUTER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MIN_FILL_PROB_PASSIVE", "0.6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_PASSIVE", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_BALANCED", "5.0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_POLICY_MIN_SYMBOL_EXPECTANCY_BPS_PASSIVE",
        "-1.0",
    )
    engine._symbol_live_edge_bps_history = {"AAPL": deque([1.2, 0.8, 0.9], maxlen=64)}

    order_type, tif, limit_price, context = engine._apply_execution_policy_router(
        symbol="AAPL",
        side="buy",
        order_type="limit",
        limit_price=100.5,
        bid=100.4,
        ask=100.6,
        fill_probability=0.78,
        markout_context={"mean_bps": -0.4, "toxic": False},
    )

    assert order_type == "limit"
    assert tif == "day"
    assert limit_price == pytest.approx(100.5)
    assert context["policy"] == "passive_limit"
    assert context["reason"] == "high_fill_prob_low_adverse"
    assert context["applied"] is True


def test_apply_execution_policy_router_uses_aggressive_mode_on_high_adverse_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_ROUTER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_PASSIVE", "1.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_BALANCED", "4.0")

    order_type, tif, limit_price, context = engine._apply_execution_policy_router(
        symbol="AAPL",
        side="buy",
        order_type="limit",
        limit_price=100.5,
        bid=100.4,
        ask=100.9,
        fill_probability=0.4,
        markout_context={"mean_bps": -8.0, "toxic": True},
    )

    assert order_type == "limit"
    assert tif == "ioc"
    assert limit_price == pytest.approx(100.9)
    assert context["policy"] == "aggressive_limit"
    assert context["reason"] == "elevated_adverse_selection"
    assert context["adverse_selection_risk_bps"] > context["max_adverse_bps_balanced"]


def test_apply_execution_policy_router_blocks_ioc_when_ioc_guard_trips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_ROUTER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_PASSIVE", "1.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_BALANCED", "4.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_MIN_SAMPLES", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_MEAN_SLIPPAGE_BPS", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_P90_SLIPPAGE_BPS", "3.0")
    engine._slippage_feedback_bps = deque([12.0], maxlen=512)

    order_type, tif, limit_price, context = engine._apply_execution_policy_router(
        symbol="AAPL",
        side="buy",
        order_type="limit",
        limit_price=100.5,
        bid=100.4,
        ask=100.9,
        fill_probability=0.4,
        markout_context={"mean_bps": -8.0, "toxic": True},
    )

    assert order_type == "limit"
    assert tif == "day"
    assert limit_price == pytest.approx(100.5)
    assert context["policy"] == "balanced_limit"
    assert context["reason"] == "elevated_adverse_selection_ioc_guard_blocked"
    assert context["ioc_guard"]["allow_ioc"] is False


def test_execution_ioc_guard_uses_autotune_thresholds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    autotune_path = tmp_path / "execution_autotune.json"
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_PATH", str(autotune_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_MAX_AGE_HOURS", "240")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_IOC_GUARD_MIN_SAMPLES", "1")
    autotune_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-04-08T00:00:00+00:00",
                "enabled": True,
                "active": True,
                "profile_bias": "protective",
                "ioc_guard_mean_slippage_bps": 2.0,
                "ioc_guard_p90_slippage_bps": 3.0,
                "ioc_guard_quantile": 0.9,
            }
        ),
        encoding="utf-8",
    )
    engine._slippage_feedback_bps = deque([8.0, 7.0, 6.0], maxlen=512)

    context = engine._execution_ioc_guard_context()

    assert context["autotune_override_active"] is True
    assert context["autotune_profile_bias"] == "protective"
    assert context["mean_slippage_ceiling_bps"] == pytest.approx(2.0)
    assert context["p90_slippage_ceiling_bps"] == pytest.approx(3.0)
    assert context["allow_ioc"] is False


def test_apply_execution_policy_router_reduces_raw_expected_edge_when_capture_is_weak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_ROUTER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MIN_FILL_PROB_PASSIVE", "0.6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_PASSIVE", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_POLICY_MAX_ADVERSE_BPS_BALANCED", "5.0")

    _order_type, _tif, _limit_price, context = engine._apply_execution_policy_router(
        symbol="AAPL",
        side="buy",
        order_type="limit",
        limit_price=100.5,
        bid=100.0,
        ask=101.4,
        fill_probability=0.72,
        expected_net_edge_bps=35.0,
        quote_age_ms=4500.0,
        markout_context={"mean_bps": -3.0, "toxic": True},
    )

    assert context["expected_net_edge_bps"] == pytest.approx(35.0)
    assert context["expected_capture_bps"] < context["expected_net_edge_bps"]
    assert context["policy"] != "passive_limit"


def test_estimate_passive_fill_probability_penalizes_toxic_markout() -> None:
    engine = _engine_stub()
    baseline_prob, _ = engine._estimate_passive_fill_probability(
        side="buy",
        bid=100.0,
        ask=100.2,
        quote_age_ms=400.0,
        spread_bps_hint=None,
        degrade_active=False,
        gap_ratio=0.01,
        markout_context={"toxic": False, "mean_bps": 1.0},
    )
    toxic_prob, context = engine._estimate_passive_fill_probability(
        side="buy",
        bid=100.0,
        ask=100.2,
        quote_age_ms=400.0,
        spread_bps_hint=None,
        degrade_active=False,
        gap_ratio=0.01,
        markout_context={"toxic": True, "mean_bps": -12.0},
    )

    assert toxic_prob < baseline_prob
    components = context["components"]
    assert components["markout_toxicity"] > 0.0


def test_execution_profile_context_applies_time_of_day_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {
            "session_regime": "closing",
            "profile_stress_add": 0.1,
            "urgency_bias_add": 1,
            "passive_penalty_add": 0.05,
        },
    )
    monkeypatch.setattr(engine, "_execution_slippage_mean_bps", lambda: 3.0)
    monkeypatch.setattr(engine, "_execution_slippage_volatility_bps", lambda: 2.0)

    context = engine._execution_profile_context(
        quote_age_ms=250.0,
        spread_bps=4.0,
        degrade_active=False,
        markout_context={"toxic": False, "mean_bps": 0.0},
    )

    assert context["session_regime"] == "closing"
    assert context["session_profile_stress_add"] == pytest.approx(0.1)
    assert context["session_urgency_bias_add"] == 1


def test_estimate_passive_fill_probability_penalizes_queue_pressure() -> None:
    engine = _engine_stub()
    low_prob, _ = engine._estimate_passive_fill_probability(
        symbol="AAPL",
        side="buy",
        bid=100.0,
        ask=100.2,
        quote_age_ms=300.0,
        spread_bps_hint=None,
        degrade_active=False,
        gap_ratio=0.01,
        markout_context={"toxic": False, "mean_bps": 0.0},
        queue_pressure_context={"pressure_score": 0.05, "pressure_level": "low"},
    )
    high_prob, context = engine._estimate_passive_fill_probability(
        symbol="AAPL",
        side="buy",
        bid=100.0,
        ask=100.2,
        quote_age_ms=300.0,
        spread_bps_hint=None,
        degrade_active=False,
        gap_ratio=0.01,
        markout_context={"toxic": False, "mean_bps": 0.0},
        queue_pressure_context={"pressure_score": 0.9, "pressure_level": "extreme"},
    )

    assert high_prob < low_prob
    assert context["components"]["queue_pressure"] > 0.0
    assert context["queue_pressure"]["pressure_level"] == "extreme"


def test_update_execution_learning_feedback_updates_bucket_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "0")

    engine._update_execution_learning_feedback(
        symbol="AAPL",
        side="buy",
        status="filled",
        fill_source="live",
        realized_net_edge_bps=6.0,
        realized_slippage_bps=3.0,
        execution_profile_context={"profile": "balanced", "session_regime": "midday"},
    )
    engine._update_execution_learning_feedback(
        symbol="AAPL",
        side="buy",
        status="rejected",
        fill_source="live",
        realized_net_edge_bps=None,
        realized_slippage_bps=None,
        execution_profile_context={"profile": "balanced", "session_regime": "midday"},
    )

    state = engine._execution_learning_state
    assert state["global"]["samples"] == 2
    assert state["global"]["fills"] == 1
    assert state["global"]["fill_rate"] == pytest.approx(0.5)
    bucket = state["buckets"]["midday:balanced:buy"]
    assert bucket["samples"] == 2
    assert bucket["fills"] == 1
    assert bucket["fill_rate"] == pytest.approx(0.5)


def test_update_execution_learning_feedback_credits_partial_fill_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "0")

    engine._update_execution_learning_feedback(
        symbol="AAPL",
        side="sell_short",
        status="partially_filled",
        fill_source="live",
        fill_success_ratio=0.01,
        execution_profile_context={"profile": "balanced", "session_regime": "midday"},
    )

    state = engine._execution_learning_state
    assert state["global"]["fills"] == pytest.approx(0.01)
    assert state["global"]["fill_rate"] == pytest.approx(0.01)
    bucket = state["buckets"]["midday:balanced:sell_short"]
    assert bucket["fills"] == pytest.approx(0.01)
    assert bucket["fill_rate"] == pytest.approx(0.01)


def test_update_execution_learning_feedback_tracks_realization_and_symbol_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "0")

    engine._update_execution_learning_feedback(
        symbol="AAPL",
        side="buy",
        status="filled",
        fill_source="live",
        expected_net_edge_bps=20.0,
        realized_net_edge_bps=5.0,
        realized_slippage_bps=2.0,
        passive_fill_probability=0.4,
        adverse_selection_risk_bps=3.0,
        market_regime="trend",
        execution_profile_context={"profile": "balanced", "session_regime": "opening"},
    )

    state = engine._execution_learning_state
    symbol_bucket = state["symbol_buckets"]["AAPL:opening:trend:balanced:buy"]
    assert symbol_bucket["samples"] == 1
    assert symbol_bucket["realization_samples"] == 1
    assert symbol_bucket["mean_realization_ratio"] == pytest.approx(0.25)
    assert symbol_bucket["mean_fill_probability"] == pytest.approx(0.4)
    assert symbol_bucket["mean_adverse_selection_risk_bps"] == pytest.approx(3.0)


def test_execution_learning_route_adjustment_active_with_samples() -> None:
    engine = _engine_stub()
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-26T00:00:00+00:00",
        "global": {
            "samples": 120,
            "fills": 48,
            "fill_rate": 0.4,
            "slippage_samples": 120,
            "mean_slippage_bps": 9.0,
            "edge_samples": 120,
            "mean_net_edge_bps": -1.0,
        },
        "buckets": {},
    }

    adjustment = engine._execution_learning_route_adjustment(
        side="buy",
        execution_profile_context={"profile": "balanced", "session_regime": "midday"},
    )

    assert adjustment["active"] is True
    assert adjustment["source"] == "global"
    assert adjustment["passive_fill_min_prob_add"] > 0.0
    assert adjustment["replace_max_per_cycle_scale"] < 1.0


def test_execution_learning_route_adjustment_prefers_symbol_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_MIN_SAMPLES", "20")
    engine._execution_learning_state = {
        "version": 2,
        "updated_at": "2026-04-08T00:00:00+00:00",
        "global": {
            "samples": 120,
            "fills": 90,
            "fill_rate": 0.75,
            "slippage_samples": 120,
            "mean_slippage_bps": 3.0,
            "edge_samples": 120,
            "mean_net_edge_bps": 6.0,
            "realization_samples": 120,
            "mean_realization_ratio": 1.0,
            "fill_prob_samples": 120,
            "mean_fill_probability": 0.75,
            "adverse_samples": 120,
            "mean_adverse_selection_risk_bps": 0.6,
        },
        "buckets": {},
        "symbol_buckets": {
            "AAPL:opening:trend:balanced:buy": {
                "samples": 40,
                "fills": 10,
                "fill_rate": 0.25,
                "slippage_samples": 40,
                "mean_slippage_bps": 9.0,
                "edge_samples": 40,
                "mean_net_edge_bps": -1.5,
                "realization_samples": 40,
                "mean_realization_ratio": 0.25,
                "fill_prob_samples": 40,
                "mean_fill_probability": 0.30,
                "adverse_samples": 40,
                "mean_adverse_selection_risk_bps": 5.0,
            }
        },
    }

    adjustment = engine._execution_learning_route_adjustment(
        symbol="AAPL",
        side="buy",
        expected_net_edge_bps=25.0,
        passive_fill_probability=0.4,
        adverse_selection_risk_bps=4.0,
        market_regime="trend",
        execution_profile_context={"profile": "balanced", "session_regime": "opening"},
    )

    assert adjustment["active"] is True
    assert adjustment["source"] == "symbol_bucket"
    assert adjustment["capture_gap_bps"] > 0.0
    assert adjustment["passive_fill_min_prob_add"] > 0.0


def test_execution_edge_realism_gate_blocks_unrealistic_expected_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SAMPLES", "20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MARGIN_BPS", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE", "0.3")
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-30T00:00:00+00:00",
        "global": {
            "samples": 80,
            "fills": 40,
            "fill_rate": 0.5,
            "slippage_samples": 80,
            "mean_slippage_bps": 5.0,
            "edge_samples": 80,
            "mean_net_edge_bps": 0.5,
        },
        "buckets": {},
    }

    allowed, context = engine._execution_edge_realism_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 8.0}
    )

    assert allowed is False
    assert context["reason"] == "edge_realism_gate"
    assert context["edge_realism_score"] < context["required_edge_realism_score"]


def test_execution_edge_realism_gate_uses_market_threshold_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SAMPLES", "10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MARGIN_BPS", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE", "0.3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE_MARKET", "0.6")
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "opening"},
    )
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-30T00:00:00+00:00",
        "global": {
            "samples": 80,
            "fills": 40,
            "fill_rate": 0.5,
            "slippage_samples": 80,
            "mean_slippage_bps": 5.0,
            "edge_samples": 80,
            "mean_net_edge_bps": 3.0,
        },
        "buckets": {},
    }

    allowed, context = engine._execution_edge_realism_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 8.0}
    )

    assert allowed is False
    assert context["required_edge_realism_score"] == pytest.approx(0.6)
    assert context["edge_realism_score_threshold_source"] == "market_override"
    assert context["session_regime"] == "opening"


def test_execution_edge_realism_gate_relaxes_under_pressure_with_expected_edge_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SAMPLES", "20")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MARGIN_BPS", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE", "0.35")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE_MARKET", "0.45")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE_RELAX_SCALE",
        "0.7",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE_SEVERE_RELAX_SCALE",
        "0.35",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SCORE_RELAX_FLOOR",
        "0.12",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_EXPECTED_EDGE_CLIP_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_EXPECTED_EDGE_CAP_MULTIPLIER",
        "0.75",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_EXPECTED_EDGE_MIN_CAP_BPS",
        "6.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_EXPECTED_EDGE_MAX_CAP_BPS",
        "35.0",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "opening"},
    )
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-30T00:00:00+00:00",
        "global": {
            "samples": 80,
            "fills": 40,
            "fill_rate": 0.5,
            "slippage_samples": 80,
            "mean_slippage_bps": 5.0,
            "edge_samples": 80,
            "mean_net_edge_bps": 2.5,
        },
        "buckets": {},
    }
    engine._edge_realism_state = {
        "version": 1,
        "updated_at": "2026-03-30T00:00:00+00:00",
        "global": {
            "samples": 90,
            "mean_realized_to_expected_ratio": 0.12,
            "mean_realized_net_edge_bps": 2.4,
            "mean_expected_net_edge_bps": 20.0,
        },
        "buckets": {},
    }
    engine._precheck_failure_pressure_context = {
        "updated_at_mono": 95.0,
        "precheck_failure_count": 60,
        "precheck_detail_counts": {"edge_realism_gate": 54},
    }
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)

    allowed, context = engine._execution_edge_realism_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 16.0}
    )

    assert allowed is True
    assert context["expected_edge_clipped"] is True
    assert context["expected_edge_bps_for_score"] < context["expected_edge_bps"]
    assert (
        context["required_edge_realism_score"]
        < context["required_edge_realism_score_base"]
    )
    assert context["edge_realism_min_score_relax_applied"] < 1.0
    assert context["edge_realism_score"] >= context["required_edge_realism_score"]


def test_execution_edge_realism_provisional_guard_blocks_low_bucket_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_MIN_SAMPLES", "40")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_PROVISIONAL_GUARD_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_PROVISIONAL_MIN_SAMPLES", "6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_PROVISIONAL_MIN_RATIO", "0.10")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EDGE_REALISM_PROVISIONAL_EXPECTED_EDGE_MIN_BPS",
        "8.0",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-30T00:00:00+00:00",
        "global": {
            "samples": 10,
            "fills": 6,
            "fill_rate": 0.6,
            "slippage_samples": 10,
            "mean_slippage_bps": 5.0,
            "edge_samples": 10,
            "mean_net_edge_bps": 1.0,
        },
        "buckets": {},
    }
    monkeypatch.setattr(
        engine,
        "_edge_realism_ratio_snapshot",
        lambda **_kwargs: {
            "source": "bucket",
            "ratio": 0.06,
            "samples": 8,
            "bucket": {},
            "bucket_samples": 8,
            "global_samples": 100,
            "mean_expected_net_edge_bps": 13.0,
            "mean_realized_net_edge_bps": 0.8,
        },
    )

    allowed, context = engine._execution_edge_realism_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 14.0}
    )

    assert allowed is False
    assert context["reason"] == "edge_realism_provisional_gate"
    assert context["provisional_ratio"] < context["provisional_min_ratio"]
    assert context["provisional_ratio_source"] == "bucket"


def test_expected_edge_calibration_severe_guard_caps_symbol_expectancy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_MIN_SAMPLES",
        "6",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_RATIO_FLOOR",
        "0.15",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_GUARD_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_MIN_SAMPLES",
        "6",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_RATIO_THRESHOLD",
        "0.10",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_RATIO_FLOOR",
        "0.03",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_CAP_MULTIPLIER",
        "1.25",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    monkeypatch.setattr(
        engine,
        "_edge_realism_ratio_snapshot",
        lambda **_kwargs: {
            "source": "bucket",
            "ratio": 0.05,
            "samples": 9,
            "bucket": {},
            "bucket_samples": 9,
            "global_samples": 100,
            "mean_expected_net_edge_bps": 24.0,
            "mean_realized_net_edge_bps": 1.2,
        },
    )

    calibrated = engine._calibrate_expected_edge_bps(
        order={"symbol": "AAPL", "side": "buy"},
        expected_edge_bps=40.0,
    )
    calibration_context = dict(getattr(engine, "_last_expected_edge_calibration", {}))

    assert calibrated <= 6.0  # lower than base floor-only calibration (40 * 0.15)
    assert calibration_context.get("severe_guard_triggered") is True
    assert calibration_context.get("severe_cap_bps") == pytest.approx(1.5)


def test_execution_expected_edge_confidence_gate_blocks_overstated_expectancy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MIN_SAMPLES", "12")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_WINDOW_FILLS", "32")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_LEVEL", "0.95")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MAX_RATIO", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MARGIN_BPS", "0.5")
    engine._symbol_live_edge_bps_history = {
        "AAPL": deque([1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.3, 1.1, 0.7, 1.0, 0.9, 1.1], maxlen=256)
    }

    allowed, context = engine._execution_expected_edge_confidence_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 8.0}
    )

    assert allowed is False
    assert context["reason"] == "expected_edge_confidence_gate"
    assert context["expected_to_confidence_ratio"] > context["max_expected_to_confidence_ratio"]


def test_calibrate_expected_edge_applies_slippage_and_symbol_multipliers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_RATIO_FLOOR", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_RATIO_CAP", "1.0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_REALISM_CALIBRATION_SEVERE_GUARD_ENABLED",
        "0",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_SLIPPAGE_PENALTY_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SLIPPAGE_PENALTY_MIN_SAMPLES",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_SLIPPAGE_TARGET_BPS", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_SLIPPAGE_PENALTY_SLOPE", "0.1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_SLIPPAGE_PENALTY_FLOOR", "0.2")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SYMBOL_CALIBRATION_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SYMBOL_CALIBRATION_MIN_SAMPLES",
        "4",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SYMBOL_CALIBRATION_REQUIRE_SESSION_MATCH",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SYMBOL_CALIBRATION_RATIO_FLOOR",
        "0.1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_SYMBOL_CALIBRATION_RATIO_CAP",
        "1.0",
    )
    monkeypatch.setattr(
        engine,
        "_edge_realism_ratio_snapshot",
        lambda **_kwargs: {
            "source": "global",
            "ratio": 1.0,
            "samples": 200,
            "bucket": {},
            "bucket_samples": 0,
            "global_samples": 200,
        },
    )
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": None,
        "global": {
            "samples": 200,
            "fills": 200,
            "fill_rate": 1.0,
            "slippage_samples": 200,
            "mean_slippage_bps": 8.0,
            "edge_samples": 200,
            "mean_net_edge_bps": 1.0,
        },
        "buckets": {},
    }
    engine._symbol_live_edge_bps_history = {
        "AAPL": deque([1.0, 1.2, 0.9, 1.1, 1.0], maxlen=256)
    }

    calibrated = engine._calibrate_expected_edge_bps(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 20.0},
        expected_edge_bps=20.0,
    )
    calibration_context = dict(getattr(engine, "_last_expected_edge_calibration", {}))

    assert calibrated == pytest.approx(0.8)
    assert calibration_context["slippage_penalty_multiplier"] == pytest.approx(0.4)
    assert calibration_context["symbol_expectancy_multiplier"] == pytest.approx(0.1)


def test_execution_expected_edge_confidence_gate_allows_when_lcb_supports_expectancy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MIN_SAMPLES", "10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MAX_RATIO", "2.5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MARGIN_BPS", "0.5")
    engine._symbol_live_edge_bps_history = {
        "AAPL": deque([5.1, 4.9, 5.4, 5.0, 5.3, 5.2, 4.8, 5.5, 5.1, 5.0, 5.2, 5.3], maxlen=256)
    }

    allowed, context = engine._execution_expected_edge_confidence_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 8.0}
    )

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["lcb_passes"] is True
    assert context["ratio_passes"] is True


def test_execution_expected_edge_confidence_gate_uses_symbol_session_regime_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MIN_SAMPLES", "6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MAX_RATIO", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MARGIN_BPS", "0.5")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_REQUIRE_REGIME_MATCH",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_ALLOW_SESSION_FALLBACK",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_ALLOW_SYMBOL_FALLBACK",
        "0",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([5.0, 5.2, 5.1, 4.9, 5.0, 5.1], maxlen=256),
    }
    engine._symbol_session_regime_live_edge_bps_history = {
        "AAPL:midday:trend": deque([0.8, 0.9, 1.0, 0.7, 0.9, 0.8], maxlen=256),
    }

    allowed, context = engine._execution_expected_edge_confidence_allows_opening(
        order={
            "symbol": "AAPL",
            "side": "buy",
            "expected_net_edge_bps": 4.0,
            "metadata": {"market_regime": "trend"},
        }
    )

    assert allowed is False
    assert context["reason"] == "expected_edge_confidence_gate"
    assert context["source"] == "symbol_session_regime"
    assert context["market_regime"] == "trend"


def test_execution_expected_edge_confidence_gate_bayesian_method_blocks_low_positive_prob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_GATE_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_METHOD",
        "bayesian",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_MIN_SAMPLES", "10")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_BAYES_POSITIVE_PROB_MIN",
        "0.80",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_EXPECTED_EDGE_CONFIDENCE_BAYES_STD_PROXY_BPS",
        "6.0",
    )
    engine._symbol_live_edge_bps_history = {
        "AAPL": deque(
            [-0.4, 0.1, -0.2, -0.3, 0.2, -0.1, -0.3, 0.0, -0.2, -0.1],
            maxlen=256,
        )
    }

    allowed, context = engine._execution_expected_edge_confidence_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "expected_net_edge_bps": 1.0}
    )

    assert allowed is False
    assert context["reason"] == "expected_edge_confidence_gate"
    assert context["confidence_method"] == "bayesian"
    assert context["bayesian_passes"] is False
    assert context["bayesian_positive_edge_prob"] < context["bayesian_positive_prob_min"]


def test_execution_prediction_uncertainty_gate_blocks_high_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_UNCERTAINTY_GATE_ENABLED",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREDICTION_MIN_CONFIDENCE", "0.6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREDICTION_MAX_UNCERTAINTY", "0.4")

    allowed, context = engine._execution_prediction_uncertainty_allows_opening(
        order={
            "symbol": "AAPL",
            "metadata": {
                "prediction_confidence": 0.31,
                "prediction_uncertainty": 0.72,
            },
        }
    )

    assert allowed is False
    assert context["reason"] == "prediction_uncertainty_gate"
    assert "low_confidence" in context["violations"]
    assert "high_uncertainty" in context["violations"]


def test_execution_prediction_uncertainty_requires_scores_in_live_strict_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_UNCERTAINTY_GATE_ENABLED",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_REQUIRE_CRITICAL_CONTEXT", "1")
    monkeypatch.delenv("AI_TRADING_EXECUTION_PREDICTION_REQUIRE_SCORES", raising=False)

    allowed, context = engine._execution_prediction_uncertainty_allows_opening(
        order={"symbol": "AAPL", "metadata": {}}
    )

    assert allowed is False
    assert context["reason"] == "prediction_scores_required_missing"
    assert context["required"] is True


def test_execution_meta_label_gate_blocks_low_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_MIN_SCORE", "0.6")

    allowed, context = engine._execution_meta_label_allows_opening(
        order={
            "symbol": "AAPL",
            "metadata": {"meta_label_probability": 0.42},
        }
    )

    assert allowed is False
    assert context["reason"] == "meta_label_veto_gate"
    assert context["meta_label_score"] == pytest.approx(0.42)
    assert context["min_meta_label_score"] == pytest.approx(0.6)


def test_execution_meta_label_gate_can_require_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_REQUIRE_SCORE", "1")

    allowed, context = engine._execution_meta_label_allows_opening(
        order={"symbol": "AAPL", "metadata": {}}
    )

    assert allowed is False
    assert context["reason"] == "meta_label_score_required_missing"
    assert context["required"] is True


def test_execution_prediction_uncertainty_gate_uses_after_hours_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREDICTION_UNCERTAINTY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREDICTION_MIN_CONFIDENCE", "0.6")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREDICTION_MAX_UNCERTAINTY", "0.4")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_MIN_CONFIDENCE_AFTER_HOURS",
        "0.5",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_MAX_UNCERTAINTY_AFTER_HOURS",
        "0.5",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "offhours"},
    )

    allowed, context = engine._execution_prediction_uncertainty_allows_opening(
        order={
            "symbol": "AAPL",
            "metadata": {
                "prediction_confidence": 0.55,
                "prediction_uncertainty": 0.45,
            },
        }
    )

    assert allowed is True
    assert context["min_confidence"] == pytest.approx(0.5)
    assert context["max_uncertainty"] == pytest.approx(0.5)
    assert context["min_confidence_threshold_source"] == "after_hours_override"
    assert context["max_uncertainty_threshold_source"] == "after_hours_override"
    assert context["session_regime"] == "offhours"


def test_pre_execution_order_checks_meta_label_gate_stops_opening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._enforce_opposite_side_policy = lambda *_, **__: (True, None)
    engine._resolve_exposure_normalization_settings = lambda: {"block_openings": False}
    engine._runtime_gonogo_openings_allowed = lambda: (True, {"reason": "ok"})
    engine._apply_runtime_execution_capture_derisk = (
        lambda order, gonogo_context: (True, {"reason": "none"})
    )
    engine._execution_quality_allows_openings = lambda: (True, {"reason": "ok"})
    engine._execution_entry_edge_budget_allows_opening = (
        lambda order: (True, {"reason": "ok"})
    )
    engine._execution_edge_realism_allows_opening = (
        lambda order: (True, {"reason": "ok"})
    )
    engine._execution_prediction_uncertainty_allows_opening = (
        lambda order: (True, {"reason": "ok"})
    )
    engine._execution_fill_probability_score_allows_opening = (
        lambda order: (True, {"reason": "ok"})
    )
    engine._execution_symbol_live_expectancy_allows_opening = (
        lambda order: (True, {"reason": "ok"})
    )
    engine._symbol_reentry_cooldown_allows_opening = lambda **_: (True, {})
    engine._symbol_slippage_budget_allows_opening = lambda **_: (True, {})
    engine._opening_min_notional_dollars = lambda **_: 0.0
    engine._capacity_precheck = (
        lambda **_: lt.CapacityCheck(can_submit=True, suggested_qty=1, reason="")
    )
    engine._get_account_snapshot = lambda: {"buying_power": "100000"}

    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_META_LABEL_MIN_SCORE", "0.7")

    allowed = engine._pre_execution_order_checks(
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 2,
            "price_hint": 100.0,
            "asset_class": "equity",
            "metadata": {"meta_label_probability": 0.2},
            "account_snapshot": {"buying_power": "100000"},
        }
    )

    assert allowed is False
    assert engine._last_pre_execution_order_check_failure["reason"] == "meta_label_veto_gate"


def test_execution_fill_probability_score_gate_blocks_low_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_GATE_ENABLED",
        "1",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_MIN", "0.4")

    allowed, context = engine._execution_fill_probability_score_allows_opening(
        order={
            "symbol": "AAPL",
            "annotations": {"fill_probability_score": 0.2},
        }
    )

    assert allowed is False
    assert context["reason"] == "fill_probability_score_gate"
    assert context["fill_probability_score"] == pytest.approx(0.2)


def test_execution_fill_probability_score_gate_uses_market_threshold_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_MIN", "0.35")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_MIN_MARKET",
        "0.6",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )

    allowed, context = engine._execution_fill_probability_score_allows_opening(
        order={"symbol": "AAPL", "annotations": {"fill_probability_score": 0.5}}
    )

    assert allowed is False
    assert context["min_fill_probability_score"] == pytest.approx(0.6)
    assert context["fill_probability_score_threshold_source"] == "market_override"
    assert context["session_regime"] == "midday"


def test_execution_symbol_live_expectancy_gate_blocks_negative_symbol_session_expectancy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_BPS", "0.0")
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([0.2, -0.6, -0.4], maxlen=256)
    }

    allowed, context = engine._execution_symbol_live_expectancy_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is False
    assert context["reason"] == "symbol_live_expectancy_gate"
    assert context["source"] == "symbol_session"
    assert context["symbol_live_expectancy_bps"] < 0.0


def test_execution_symbol_live_expectancy_gate_uses_symbol_session_regime_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_BPS", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_REQUIRE_REGIME_MATCH", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ALLOW_SESSION_FALLBACK",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ALLOW_SYMBOL_FALLBACK",
        "0",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([2.5, 2.8, 2.6], maxlen=256),
    }
    engine._symbol_session_regime_live_edge_bps_history = {
        "AAPL:midday:trend": deque([-0.1, -0.2, -0.4], maxlen=256),
    }

    allowed, context = engine._execution_symbol_live_expectancy_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "metadata": {"market_regime": "trend"}}
    )

    assert allowed is False
    assert context["reason"] == "symbol_live_expectancy_gate"
    assert context["source"] == "symbol_session_regime"
    assert context["market_regime"] == "trend"


def test_execution_symbol_live_expectancy_gate_allows_with_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_BPS", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_TOLERANCE_BPS", "1.0")
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([0.2, -0.6, -0.4], maxlen=256)
    }

    allowed, context = engine._execution_symbol_live_expectancy_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is True
    assert context["reason"] == "within_tolerance_allow"
    assert context["tolerance_expectancy_bps"] == pytest.approx(1.0)
    assert context["effective_required_expectancy_bps"] == pytest.approx(-1.0)


def test_execution_symbol_live_expectancy_gate_adaptive_floor_blocks_when_markout_degrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_BPS", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_TOLERANCE_BPS", "0.0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ADAPTIVE_FLOOR_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ADAPTIVE_FLOOR_MIN_GLOBAL_SAMPLES",
        "10",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ADAPTIVE_FLOOR_GLOBAL_MARKOUT_WEIGHT",
        "1.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ADAPTIVE_FLOOR_MAX_ADD_BPS",
        "5.0",
    )
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([0.2, 0.4, 0.6], maxlen=256)
    }
    engine._markout_feedback_last_context = {
        "sample_count": 40,
        "mean_bps": -2.5,
        "toxic": False,
        "threshold_bps": -4.0,
        "min_samples": 12,
    }

    allowed, context = engine._execution_symbol_live_expectancy_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is False
    assert context["reason"] == "symbol_live_expectancy_gate"
    assert context["adaptive_required_expectancy_add_bps"] == pytest.approx(2.5)
    assert context["required_expectancy_bps_effective"] == pytest.approx(2.5)
    assert context["symbol_live_expectancy_bps"] == pytest.approx(0.4)


def test_execution_symbol_live_expectancy_gate_adaptive_floor_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    original_resolve_bool_env = lt._resolve_bool_env
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setattr(
        lt,
        "_resolve_bool_env",
        lambda name: (
            False
            if name == "AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_ADAPTIVE_FLOOR_ENABLED"
            else original_resolve_bool_env(name)
        ),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_MIN_BPS", "0.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LIVE_EXPECTANCY_TOLERANCE_BPS", "0.0")
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    engine._symbol_session_live_edge_bps_history = {
        "AAPL:midday": deque([0.2, 0.4, 0.6], maxlen=256)
    }
    engine._markout_feedback_last_context = {
        "sample_count": 40,
        "mean_bps": -2.5,
        "toxic": False,
        "threshold_bps": -4.0,
        "min_samples": 12,
    }

    allowed, context = engine._execution_symbol_live_expectancy_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is True
    assert context["reason"] == "ok"
    assert context["adaptive_required_expectancy_add_bps"] == pytest.approx(0.0)
    assert context["required_expectancy_bps_effective"] == pytest.approx(0.0)


def test_execution_adverse_selection_gate_blocks_elevated_risk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_MIN_SAMPLES", "10")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_SYMBOL_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_SYMBOL_WEIGHT", "0.8")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ADVERSE_SELECTION_MAX_RISK_BPS", "2.0")
    engine._markout_feedback_last_context = {
        "sample_count": 40,
        "mean_bps": -1.0,
        "toxic": False,
        "threshold_bps": -4.0,
        "min_samples": 12,
    }
    engine._symbol_markout_feedback_bps = {
        "AAPL": deque([-4.0, -5.0, -6.0], maxlen=256)
    }

    allowed, context = engine._execution_adverse_selection_risk_allows_opening(
        order={"symbol": "AAPL", "side": "buy"}
    )

    assert allowed is False
    assert context["reason"] == "adverse_selection_risk_gate"
    assert context["adverse_selection_risk_bps"] > context["max_adverse_selection_risk_bps"]


def test_execution_regime_stability_gate_blocks_unstable_transitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_REGIME_STABILITY_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REGIME_STABILITY_LOOKBACK_SECONDS", "600")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REGIME_STABILITY_MIN_SAMPLES", "5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REGIME_STABILITY_MIN_SCORE", "0.8")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REGIME_STABILITY_SPREAD_JUMP_BPS", "1.0")
    monkeypatch.setattr(
        engine,
        "_execution_time_of_day_regime",
        lambda: {"session_regime": "midday"},
    )
    state = {"t": 0.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(state["t"]))

    allowed = True
    context: dict[str, Any] = {}
    for idx in range(6):
        state["t"] = float(idx)
        allowed, context = engine._execution_regime_stability_allows_opening(
            order={
                "symbol": "AAPL",
                "side": "buy",
                "metadata": {
                    "market_regime": "trend" if idx % 2 == 0 else "mean_reversion",
                    "volatility_regime": "high" if idx % 2 else "low",
                },
                "spread_bps": 1.0 if idx % 2 == 0 else 5.0,
            }
        )

    assert allowed is False
    assert context["reason"] == "regime_stability_gate"
    assert context["regime_stability_score"] < context["required_regime_stability_score"]


def test_execution_entry_edge_budget_cost_shock_raises_required_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_ENTRY_EDGE_BUDGET_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_ENTRY_EDGE_BUDGET_MIN_BPS", "2.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_AWARE_ADAPTIVE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RAMP_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_AWARE_MIN_EDGE_TO_COST_RATIO", "1.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_MIN_SAMPLES", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_LOOKBACK_SECONDS", "1200")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_SPREAD_MULTIPLIER", "1.2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_SPREAD_ABS_BPS", "0.2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_COST_SHOCK_EDGE_TO_COST_RATIO_ADD", "1.0")
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)

    for _ in range(3):
        _allowed_baseline, _ = engine._execution_entry_edge_budget_allows_opening(
            order={
                "symbol": "AAPL",
                "side": "buy",
                "expected_net_edge_bps": 10.0,
                "spread_bps": 1.0,
            }
        )
    allowed, context = engine._execution_entry_edge_budget_allows_opening(
        order={
            "symbol": "AAPL",
            "side": "buy",
            "expected_net_edge_bps": 4.0,
            "spread_bps": 5.0,
        }
    )

    assert allowed is False
    assert context["reason"] == "edge_budget_gate"
    assert context["cost_shock"]["active"] is True
    assert context["ratio_required_edge_bps"] > context["base_min_edge_bps"]


def test_execution_portfolio_overlap_risk_gate_blocks_concentrated_same_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(
        lt,
        "_config_get_env",
        lambda name, default=None, **_kwargs: os.getenv(name, default),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PORTFOLIO_OVERLAP_RISK_GATE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PORTFOLIO_OVERLAP_RISK_MAX_SCORE", "0.2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PORTFOLIO_OVERLAP_MAX_SAME_SIDE_POSITIONS", "2")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PORTFOLIO_OVERLAP_MAX_SIDE_EXPOSURE_TO_EQUITY", "0.5")
    monkeypatch.setattr(lt, "monotonic_time", lambda: 10.0)
    engine._broker_sync = lt.BrokerSyncResult(
        open_orders=(),
        positions=(
            SimpleNamespace(symbol="AAPL", qty="5", side="buy", market_value="600"),
            SimpleNamespace(symbol="MSFT", qty="4", side="buy", market_value="600"),
        ),
        open_buy_by_symbol={},
        open_sell_by_symbol={},
        timestamp=10.0,
    )
    engine._symbol_repeat_loss_blocklist_until = {"AAPL": 999.0}
    engine._symbol_loss_cooldown_until = {}
    monkeypatch.setattr(engine, "synchronize_broker_state", lambda: engine._broker_sync)

    allowed, context = engine._execution_portfolio_overlap_risk_allows_opening(
        order={
            "symbol": "NVDA",
            "side": "buy",
            "account_snapshot": {"equity": 1000.0},
        }
    )

    assert allowed is False
    assert context["reason"] == "portfolio_overlap_risk_gate"
    assert context["portfolio_overlap_risk"] > context["max_portfolio_overlap_risk"]


def test_pre_execution_order_checks_blocks_openings_for_repeat_loss_blocklist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_UNCERTAINTY_GATE_ENABLED",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_GATE_ENABLED",
        "0",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_ENABLED", "1")
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_apply_runtime_execution_capture_derisk",
        lambda **_kwargs: (True, {"reason": "inactive"}),
    )
    monkeypatch.setattr(
        engine,
        "_execution_quality_allows_openings",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_execution_entry_edge_budget_allows_opening",
        lambda **_kwargs: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        engine,
        "_symbol_intraday_slippage_budget_allows_opening",
        lambda **_kwargs: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_symbol_reentry_cooldown_allows_opening",
        lambda **_kwargs: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_opening_min_notional_allows_order",
        lambda _order, **_kwargs: (True, {"enabled": False}),
    )

    engine._symbol_repeat_loss_blocklist_until = {"AAPL": 250.0}
    engine._symbol_repeat_loss_blocklist_reason = {"AAPL": "repeat_realized_losses"}

    allowed = engine._pre_execution_order_checks(
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 1,
            "client_order_id": "cid-1",
            "price_hint": "100.0",
            "order_type": "limit",
            "closing_position": False,
            "account_snapshot": {},
        }
    )

    assert allowed is False
    assert engine.stats["capacity_skips"] == 1
    assert engine.stats["skipped_orders"] == 1


def test_refresh_execution_daily_autotune_writes_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    output_path = tmp_path / "execution_autotune.json"
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_MIN_SAMPLES", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_PATH", str(output_path))
    engine._execution_learning_state = {
        "version": 1,
        "updated_at": "2026-03-26T00:00:00+00:00",
        "global": {
            "samples": 100,
            "fills": 45,
            "fill_rate": 0.45,
            "slippage_samples": 100,
            "mean_slippage_bps": 8.5,
            "edge_samples": 100,
            "mean_net_edge_bps": -0.5,
        },
        "buckets": {},
    }

    engine._refresh_execution_daily_autotune(force=True)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["enabled"] is True
    assert payload["sample_count"] == 100
    assert "passive_fill_min_prob_add" in payload
    assert payload["ioc_guard_mean_slippage_bps"] >= 1.5
    assert payload["ioc_guard_p90_slippage_bps"] >= payload["ioc_guard_mean_slippage_bps"]
    assert payload["ioc_guard_fallback_action"] in {"none", "ioc"}
    assert payload["passive_fill_low_prob_moderate_action"] in {"none", "ioc"}
    assert payload["passive_fill_low_prob_severe_action"] == "none"
    override = engine._current_execution_autotune_override()
    assert override["active"] is True
    assert override["ioc_guard_mean_slippage_bps"] == pytest.approx(
        payload["ioc_guard_mean_slippage_bps"]
    )
    assert override["ioc_guard_fallback_action"] in {"none", "ioc"}
    assert override["passive_fill_low_prob_moderate_action"] in {"none", "ioc"}


def test_resolve_smart_order_route_includes_learning_and_queue_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()

    class _Router:
        @staticmethod
        def create_order_request(**_kwargs: Any) -> dict[str, Any]:
            return {
                "type": "limit",
                "time_in_force": "day",
                "limit_price": 101.0,
            }

    monkeypatch.setattr(lt, "get_smart_router", lambda: _Router())
    monkeypatch.setattr(
        engine,
        "_execution_learning_route_adjustment",
        lambda **_kwargs: {
            "enabled": True,
            "active": True,
            "router_aggressiveness_add": 1.4,
            "passive_fill_min_prob_add": 0.12,
            "replace_max_per_cycle_scale": 0.8,
            "profile_bias": "protective",
        },
    )
    context = engine._resolve_smart_order_route(
        symbol="AAPL",
        side="buy",
        quantity=5,
        order_type="limit",
        limit_price=100.9,
        bid=100.8,
        ask=101.0,
        quote_age_ms=300.0,
        degrade_active=False,
        markout_context={"toxic": False},
        execution_profile_context={"profile": "balanced", "session_regime": "midday"},
        queue_pressure_context={"pressure_score": 0.9, "pressure_level": "extreme"},
        manual_limit_requested=False,
    )

    assert context["enabled"] is True
    assert context["execution_learning_adjustment"]["active"] is True
    assert context["queue_pressure_context"]["pressure_level"] == "extreme"
    assert context["router_aggressiveness_add"] >= 1.4


def test_execution_learning_bootstrap_writes_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    learning_path = tmp_path / "execution_learning_state.json"
    autotune_path = tmp_path / "execution_autotune.json"
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_BOOTSTRAP_WRITE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_STATE_PATH", str(learning_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_PATH", str(autotune_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_MIN_SAMPLES", "25")

    engine._ensure_execution_learning_bootstrap_artifacts()

    assert learning_path.exists()
    assert autotune_path.exists()
    payload = json.loads(autotune_path.read_text(encoding="utf-8"))
    assert payload["active"] is False
    assert payload["reason"] == "insufficient_samples"
    assert payload["sample_count"] == 0


def test_execution_learning_live_edge_histories_survive_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    learning_path = tmp_path / "execution_learning_state.json"
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_STATE_PATH", str(learning_path))
    writer = _engine_stub()
    writer._execution_learning_state = writer._default_execution_learning_state()
    writer._execution_learning_updates_since_persist = 1
    writer._execution_learning_last_persist_mono = 0.0
    writer._symbol_live_edge_bps_history = {"AAPL": deque([-2.0, 1.0], maxlen=256)}
    writer._symbol_session_live_edge_bps_history = {
        "AAPL:opening": deque([-2.0, -1.0], maxlen=256)
    }
    writer._symbol_session_regime_live_edge_bps_history = {
        "AAPL:opening:downtrend": deque([-2.0], maxlen=256)
    }

    writer._persist_execution_learning_state(force=True)
    reader = _engine_stub()
    reader._execution_learning_state = reader._default_execution_learning_state()
    reader._symbol_live_edge_bps_history = {}
    reader._symbol_session_live_edge_bps_history = {}
    reader._symbol_session_regime_live_edge_bps_history = {}
    reader._load_execution_learning_state()

    assert list(reader._symbol_live_edge_bps_history["AAPL"]) == [-2.0, 1.0]
    assert list(reader._symbol_session_live_edge_bps_history["AAPL:opening"]) == [-2.0, -1.0]
    assert list(
        reader._symbol_session_regime_live_edge_bps_history[
            "AAPL:opening:downtrend"
        ]
    ) == [-2.0]
    assert reader._execution_learning_state["version"] == 3


def test_apply_runtime_execution_capture_derisk_scales_quantity(monkeypatch) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(engine, "_position_quantity", lambda _symbol: 0)
    order = {"symbol": "AAPL", "side": "buy", "quantity": 10, "order_type": "limit"}
    allowed, context = engine._apply_runtime_execution_capture_derisk(
        order=order,
        gonogo_context={
            "execution_capture_guard": {
                "enabled": True,
                "active": True,
                "order_qty_scale": 0.4,
                "passive_only": True,
                "block_new_symbols": False,
            },
            "symbol_tca_guard": {"enabled": True, "active": False},
        },
    )

    assert allowed is True
    assert context["reason"] == "applied"
    assert order["quantity"] == 4
    assert order["qty"] == 4


def test_apply_runtime_execution_capture_derisk_blocks_tca_symbol(monkeypatch) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(engine, "_position_quantity", lambda _symbol: 0)
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_CAPTURE_GUARD_ALLOW_EXPLICIT_SYMBOL_BLOCKS",
        "1",
    )
    order = {"symbol": "MSFT", "side": "buy", "quantity": 8, "order_type": "limit"}
    allowed, context = engine._apply_runtime_execution_capture_derisk(
        order=order,
        gonogo_context={
            "execution_capture_guard": {
                "enabled": True,
                "active": False,
            },
            "symbol_tca_guard": {
                "enabled": True,
                "active": True,
                "blocked_symbols": ["MSFT"],
                "only_new_symbols": True,
            },
        },
    )

    assert allowed is False
    assert context["reason"] == "symbol_tca_guard_block"


def test_metrics_improvement_control_blocks_weak_symbol(monkeypatch) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AMZN": {
                "action": "shadow",
                "qty_scale": 0.0,
                "required_edge_bps": 8.0,
                "reasons": ["capture_ratio_hard_breach"],
            }
        },
        "exploration_budget": {"window_minutes": 390, "max_orders_per_window": 2},
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AMZN", "side": "buy", "quantity": 5, "expected_edge_bps": 20.0}
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_shadow"
    assert context["symbol"] == "AMZN"


def test_metrics_improvement_control_blocks_inverted_side_without_blocking_closes(
    monkeypatch,
) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "allow",
                "qty_scale": 1.0,
                "required_edge_bps": 0.25,
                "reasons": ["metrics_ok"],
            }
        },
        "by_side": {
            "sell": {
                "action": "shadow",
                "qty_scale": 0.0,
                "required_edge_bps": 1.75,
                "reasons": ["side_capture_ratio_hard_breach"],
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "MSFT", "side": "sell", "quantity": 3, "expected_edge_bps": 10.0}
    )
    closing_allowed, closing_context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "MSFT",
            "side": "sell",
            "quantity": 3,
            "expected_edge_bps": -10.0,
            "closing_position": True,
        }
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_side_shadow"
    assert context["side"] == "sell"
    assert closing_allowed is True
    assert closing_context["reason"] == "not_applicable_closing_position"


def test_metrics_improvement_control_allows_budgeted_paper_side_recovery_sample(
    monkeypatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "allow",
                "qty_scale": 1.0,
                "required_edge_bps": 0.25,
                "reasons": ["metrics_ok"],
            }
        },
        "by_side": {
            "buy": {
                "action": "shadow",
                "qty_scale": 0.0,
                "samples": 10,
                "required_edge_bps": 1.75,
                "reasons": ["side_capture_ratio_hard_breach"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 1,
            "qty_scale": 0.5,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    order = {
        "symbol": "MSFT",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 5.0,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
    }
    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["action"] == "paper_side_recovery_explore"
    assert context["reason"] == "applied"
    assert context["edge_requirement_relaxed"] is False
    assert order["quantity"] == 1
    assert order["_metrics_improvement_exploration_pending"]["symbol"] == "MSFT"
    assert context["control"]["side_recovery_original_action"] == "shadow"
    assert "paper_side_recovery_sample" in context["control"]["reasons"]


def test_metrics_improvement_control_keeps_live_side_shadow_strict(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "QQQ": {
                "action": "allow",
                "qty_scale": 1.0,
                "required_edge_bps": 0.25,
                "reasons": ["metrics_ok"],
            }
        },
        "by_side": {
            "buy": {
                "action": "shadow",
                "qty_scale": 0.0,
                "samples": 10,
                "required_edge_bps": 1.75,
                "reasons": ["side_capture_ratio_hard_breach"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 1,
            "qty_scale": 0.5,
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "QQQ", "side": "buy", "quantity": 2, "expected_edge_bps": 5.0}
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_side_shadow"
    assert context["side"] == "buy"


def test_metrics_improvement_control_blocks_live_when_artifact_missing(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: {})

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "quantity": 2, "expected_edge_bps": 5.0}
    )

    assert allowed is False
    assert context["reason"] == "artifact_missing"
    assert context["execution_mode"] == "live"
    assert context["require_fresh_artifact"] is True


def test_metrics_improvement_control_blocks_canary_when_artifact_stale(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live_canary"
    payload = {
        "generated_at": (
            datetime.now(UTC) - timedelta(days=10)
        ).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 1.0,
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "quantity": 2, "expected_edge_bps": 5.0}
    )

    assert allowed is False
    assert context["reason"] == "artifact_not_fresh"
    assert context["execution_mode"] == "live_canary"
    assert context["freshness"]["reason"] == "stale"


def test_metrics_improvement_control_allows_paper_when_artifact_stale(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": (
            datetime.now(UTC) - timedelta(days=10)
        ).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 1.0,
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "quantity": 2, "expected_edge_bps": 5.0}
    )

    assert allowed is True
    assert context["reason"] == "artifact_not_fresh"
    assert context["freshness"]["reason"] == "stale"


def test_metrics_improvement_control_caps_paper_side_recovery_budget(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "allow",
                "qty_scale": 1.0,
                "required_edge_bps": 0.25,
                "reasons": ["metrics_ok"],
            }
        },
        "by_side": {
            "buy": {
                "action": "shadow",
                "qty_scale": 0.0,
                "samples": 10,
                "required_edge_bps": 1.75,
                "reasons": ["side_capture_ratio_hard_breach"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 1,
            "max_orders_per_symbol_per_window": 1,
            "qty_scale": 0.5,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    first_order = {
        "symbol": "MSFT",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 5.0,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
    }
    first_allowed, first_context = engine._metrics_improvement_control_allows_opening(
        order=first_order
    )
    recorded, record_context = engine._record_metrics_improvement_exploration_order(
        order=first_order
    )
    second_allowed, second_context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "MSFT",
            "side": "buy",
            "quantity": 2,
            "expected_edge_bps": 5.0,
            "quote_age_ms": 100.0,
            "spread_bps": 2.0,
        }
    )

    assert first_allowed is True
    assert first_context["action"] == "paper_side_recovery_explore"
    assert recorded is True
    assert record_context["reason"] == "recorded"
    assert second_allowed is True
    assert second_context["exploration_contract"]["reason"] == "applied"
    assert second_context["action"] == "paper_side_recovery_explore"


def test_metrics_improvement_control_side_downscale_is_conservative(monkeypatch) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "allow",
                "qty_scale": 1.0,
                "required_edge_bps": 0.25,
                "unknown_quote_metadata_edge_add_bps": 0.0,
                "reasons": ["metrics_ok"],
            }
        },
        "by_side": {
            "buy": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 2.0,
                "unknown_quote_metadata_edge_add_bps": 0.0,
                "reasons": ["side_capture_ratio_below_floor"],
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 6,
        "expected_edge_bps": 3.0,
        "spread_bps": 1.0,
        "quote_age_ms": 100.0,
    }

    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["reason"] == "applied"
    assert context["action"] == "downscale"
    assert context["required_edge_bps"] == pytest.approx(2.0)
    assert order["quantity"] == 3
    assert context["control"]["side_control"]["action"] == "downscale"


def test_metrics_improvement_control_downscales_and_requires_cost_edge(monkeypatch) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.4,
                "required_edge_bps": 6.0,
                "unknown_quote_metadata_edge_add_bps": 1.0,
                "reasons": ["capture_ratio_below_floor"],
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 10,
        "expected_edge_bps": 8.0,
        "spread_bps": 2.0,
        "quote_age_ms": 200.0,
    }

    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["reason"] == "applied"
    assert order["quantity"] == 4
    assert order["qty"] == 4
    assert context["required_edge_bps"] == pytest.approx(6.0)


def test_metrics_improvement_control_uses_nested_net_target_expected_edge(
    monkeypatch,
) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "QQQ": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 6.0,
                "reasons": ["adverse_selection_pressure"],
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    order = {
        "symbol": "QQQ",
        "side": "buy",
        "quantity": 2,
        "spread_bps": 2.0,
        "quote_age_ms": 200.0,
        "metadata": {
            "net_target": {
                "proposals": [
                    {
                        "debug": {
                            "expected_net_edge_bps": 8.0,
                            "strict_expected_net_edge_bps": 8.0,
                        }
                    }
                ]
            }
        },
    }

    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["reason"] == "applied"
    assert context["expected_edge_bps"] == pytest.approx(8.0)
    assert order["quantity"] == 1


def test_metrics_improvement_control_blocks_when_edge_cannot_cover_unknown_quote_add(
    monkeypatch,
) -> None:
    engine = _engine_stub()
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 6.0,
                "unknown_quote_metadata_edge_add_bps": 2.0,
            }
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "quantity": 10, "expected_edge_bps": 7.0}
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_expected_edge_floor"
    assert context["required_edge_bps"] == pytest.approx(8.0)


def test_metrics_improvement_control_treats_memory_budget_as_advisory(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "explore",
                "qty_scale": 0.5,
                "required_edge_bps": 1.0,
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 1,
            "max_orders_per_symbol_per_window": 1,
            "qty_scale": 0.5,
        },
        "control_policy": {"base_min_edge_bps": 1.0},
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    monkeypatch.setenv("AI_TRADING_METRICS_IMPROVEMENT_REQUIRE_EXPECTED_EDGE", "0")

    first_order = {
        "symbol": "MSFT",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 1.0,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
    }
    first_allowed, first_context = engine._metrics_improvement_control_allows_opening(
        order=first_order
    )
    peek_allowed, peek_context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "MSFT",
            "side": "buy",
            "quantity": 2,
            "expected_edge_bps": 1.0,
            "quote_age_ms": 100.0,
            "spread_bps": 2.0,
        }
    )
    record_allowed, record_context = engine._record_metrics_improvement_exploration_order(
        order=first_order
    )
    second_allowed, second_context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "MSFT",
            "side": "buy",
            "quantity": 2,
            "expected_edge_bps": 1.0,
            "quote_age_ms": 100.0,
            "spread_bps": 2.0,
        }
    )

    assert first_allowed is True
    assert first_context["action"] == "explore"
    assert first_order["quantity"] == 1
    assert peek_allowed is True
    assert peek_context["action"] == "explore"
    assert record_allowed is True
    assert record_context["reason"] == "recorded"
    assert second_allowed is True
    assert second_context["action"] == "explore"
    assert second_context["exploration_contract"]["reason"] == "applied"


def test_metrics_improvement_control_relaxes_exploration_edge_in_paper(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "explore",
                "qty_scale": 0.5,
                "required_edge_bps": 2.0,
                "reasons": ["insufficient_symbol_samples"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 2,
            "qty_scale": 0.5,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    monkeypatch.delenv("AI_TRADING_METRICS_IMPROVEMENT_REQUIRE_EXPECTED_EDGE", raising=False)
    monkeypatch.delenv(
        "AI_TRADING_METRICS_IMPROVEMENT_EXPLORATION_REQUIRE_EXPECTED_EDGE",
        raising=False,
    )

    order = {
        "symbol": "MSFT",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 0.25,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
        "correlation_id": "decision-quote-order-fill-exit-1",
    }
    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["action"] == "explore"
    assert context["edge_requirement_relaxed"] is True
    assert order["quantity"] == 1
    assert order["qty"] == 1
    assert order["order_type"] == "limit"
    assert order["paper_sampling_policy"] == "passive_only"
    assert order["correlation_id"] == "decision-quote-order-fill-exit-1"


@pytest.mark.parametrize(
    ("order_update", "reason"),
    [
        ({"expected_edge_bps": -0.01}, "metrics_control_exploration_expected_edge_floor"),
        ({"expected_edge_bps": float("nan")}, "metrics_control_exploration_expected_edge_missing"),
        ({"quote_age_ms": 1_751.0}, "metrics_control_exploration_quote_age_block"),
        ({"quote_age_ms": None}, "metrics_control_exploration_quote_age_block"),
        ({"spread_bps": 12.51}, "metrics_control_exploration_spread_block"),
        ({"spread_bps": None}, "metrics_control_exploration_spread_block"),
    ],
)
def test_metrics_improvement_exploration_contract_blocks_invalid_probe(
    monkeypatch: pytest.MonkeyPatch,
    order_update: dict[str, Any],
    reason: str,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "explore",
                "qty_scale": 0.5,
                "required_edge_bps": 0.0,
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 2,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    order = {
        "symbol": "MSFT",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 1.0,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
    }
    order.update(order_update)

    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is False
    assert context["reason"] == reason


def test_metrics_improvement_exploration_contract_blocks_non_governed_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "GOOGL": {"action": "explore", "qty_scale": 0.5, "required_edge_bps": 0.0}
        },
        "exploration_budget": {},
        "exploration_contract": _exploration_contract(
            governed_universe=["AAPL", "AMZN", "MSFT", "GOOGL"],
            actionable_symbols=["AAPL", "AMZN", "MSFT", "GOOGL"],
        ),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "GOOGL",
            "side": "buy",
            "quantity": 1,
            "expected_edge_bps": 1.0,
            "quote_age_ms": 100.0,
            "spread_bps": 2.0,
        }
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_exploration_symbol_block"


def test_metrics_improvement_control_keeps_live_exploration_edge_required(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "explore",
                "qty_scale": 0.5,
                "required_edge_bps": 2.0,
                "reasons": ["insufficient_symbol_samples"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 2,
            "qty_scale": 0.5,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    monkeypatch.delenv("AI_TRADING_METRICS_IMPROVEMENT_REQUIRE_EXPECTED_EDGE", raising=False)
    monkeypatch.delenv(
        "AI_TRADING_METRICS_IMPROVEMENT_EXPLORATION_REQUIRE_EXPECTED_EDGE",
        raising=False,
    )

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "MSFT", "side": "buy", "quantity": 2, "expected_edge_bps": 0.25}
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_expected_edge_floor"
    assert context["action"] == "explore"


def test_metrics_improvement_control_blocks_live_exploration_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "MSFT": {
                "action": "explore",
                "qty_scale": 0.5,
                "required_edge_bps": 0.0,
            }
        },
        "exploration_budget": {},
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={
            "symbol": "MSFT",
            "side": "buy",
            "quantity": 2,
            "expected_edge_bps": 5.0,
            "quote_age_ms": 100.0,
            "spread_bps": 2.0,
        }
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_exploration_paper_only"


def test_metrics_improvement_control_allows_budgeted_paper_recovery_sample(
    monkeypatch,
) -> None:
    engine = _engine_stub()
    engine.execution_mode = "paper"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 6.0,
                "unknown_quote_metadata_edge_add_bps": 2.0,
                "reasons": ["capture_ratio_below_floor"],
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 2,
            "qty_scale": 0.5,
        },
        "exploration_contract": _exploration_contract(),
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    monkeypatch.delenv("AI_TRADING_METRICS_IMPROVEMENT_REQUIRE_EXPECTED_EDGE", raising=False)
    monkeypatch.setenv("AI_TRADING_METRICS_IMPROVEMENT_PAPER_RECOVERY_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_METRICS_IMPROVEMENT_PAPER_RECOVERY_MIN_EDGE_BPS", "0.10")

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 2,
        "expected_edge_bps": 1.0,
        "quote_age_ms": 100.0,
        "spread_bps": 2.0,
    }
    allowed, context = engine._metrics_improvement_control_allows_opening(order=order)

    assert allowed is True
    assert context["action"] == "paper_recovery_explore"
    assert context["edge_requirement_relaxed"] is True
    assert order["quantity"] == 1
    assert order["_metrics_improvement_exploration_pending"]["symbol"] == "AAPL"


def test_metrics_improvement_control_keeps_live_recovery_strict(monkeypatch) -> None:
    engine = _engine_stub()
    engine.execution_mode = "live"
    payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "runtime_safety_control": True,
        "authority_increase_allowed": False,
        "by_symbol": {
            "AAPL": {
                "action": "downscale",
                "qty_scale": 0.5,
                "required_edge_bps": 6.0,
                "unknown_quote_metadata_edge_add_bps": 2.0,
            }
        },
        "exploration_budget": {
            "window_minutes": 390,
            "max_orders_per_window": 2,
            "max_orders_per_symbol_per_window": 2,
            "qty_scale": 0.5,
        },
    }
    monkeypatch.setattr(engine, "_load_metrics_improvement_control", lambda: payload)
    monkeypatch.delenv("AI_TRADING_METRICS_IMPROVEMENT_REQUIRE_EXPECTED_EDGE", raising=False)
    monkeypatch.setenv("AI_TRADING_METRICS_IMPROVEMENT_PAPER_RECOVERY_ENABLED", "1")

    allowed, context = engine._metrics_improvement_control_allows_opening(
        order={"symbol": "AAPL", "side": "buy", "quantity": 2, "expected_edge_bps": 1.0}
    )

    assert allowed is False
    assert context["reason"] == "metrics_control_expected_edge_floor"
    assert context["action"] == "downscale"


def test_pre_execution_order_checks_blocks_when_reconciliation_freeze_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": True, "reason": "ok"}),
    )
    monkeypatch.setattr(
        engine,
        "_reconciliation_openings_guard_allows_openings",
        lambda: (False, {"enabled": True, "reason": "reconciliation_openings_freeze"}),
    )

    allowed = engine._pre_execution_order_checks(
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 5,
            "client_order_id": "cid-recon-freeze",
            "closing_position": False,
            "account_snapshot": {
                "equity": 100000,
                "buying_power": 20000,
                "long_market_value": 20000,
                "short_market_value": 0,
            },
        }
    )

    assert allowed is False
    failure = dict(engine._last_pre_execution_order_check_failure)
    assert failure["reason"] == "reconciliation_openings_freeze"


def test_apply_symbol_slippage_budget_derisk_scales_quantity(monkeypatch) -> None:
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_FACTOR",
        "0.5",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_MAX_BREACH_RATIO",
        "2.0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_PASSIVE_ONLY",
        "1",
    )
    order = {"symbol": "AAPL", "side": "buy", "quantity": 10, "order_type": "market"}
    allowed, context = engine._apply_symbol_slippage_budget_derisk(
        order=order,
        slippage_context={"breach_severity": "hard", "breach_ratio_vs_base": 1.2},
    )

    assert allowed is True
    assert context["reason"] == "applied"
    assert order["quantity"] == 5
    assert order["qty"] == 5
    assert order["order_type"] == "limit"


def test_apply_symbol_slippage_budget_derisk_scales_elevated_breach(monkeypatch) -> None:
    engine = _engine_stub()
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_ALLOW_ELEVATED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_FACTOR_ELEVATED",
        "0.75",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_PASSIVE_ONLY_ELEVATED",
        "1",
    )
    order = {"symbol": "AAPL", "side": "buy", "quantity": 10, "order_type": "market"}
    allowed, context = engine._apply_symbol_slippage_budget_derisk(
        order=order,
        slippage_context={"breach_severity": "elevated", "breach_ratio_vs_base": 1.2},
    )

    assert allowed is True
    assert context["reason"] == "applied"
    assert context["breach_severity"] == "elevated"
    assert order["quantity"] == 7
    assert order["qty"] == 7
    assert order["order_type"] == "limit"


def test_pre_execution_order_checks_derisks_hard_symbol_slippage_breach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    monkeypatch.setenv("AI_TRADING_EXECUTION_EDGE_REALISM_GATE_ENABLED", "0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREDICTION_UNCERTAINTY_GATE_ENABLED",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_FILL_PROBABILITY_SCORE_GATE_ENABLED",
        "0",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_LOSS_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_REPEAT_LOSER_BLOCKLIST_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_SYMBOL_REENTRY_COOLDOWN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_MIN_NOTIONAL", "0")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_SYMBOL_INTRADAY_SLIPPAGE_BUDGET_SIZE_DOWN_FACTOR",
        "0.5",
    )
    monkeypatch.setattr(
        engine,
        "_enforce_opposite_side_policy",
        lambda *_args, **_kwargs: (True, None),
    )
    monkeypatch.setattr(
        engine,
        "_runtime_gonogo_openings_allowed",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_apply_runtime_execution_capture_derisk",
        lambda **_kwargs: (True, {"reason": "inactive"}),
    )
    monkeypatch.setattr(
        engine,
        "_execution_quality_allows_openings",
        lambda: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_execution_entry_edge_budget_allows_opening",
        lambda **_kwargs: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_resolve_exposure_normalization_settings",
        lambda: {"block_openings": False},
    )
    monkeypatch.setattr(engine, "_exposure_normalization_context", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        engine,
        "_symbol_intraday_slippage_budget_allows_opening",
        lambda **_kwargs: (
            False,
            {
                "enabled": True,
                "reason": "symbol_intraday_slippage_drag_breach",
                "breach_severity": "hard",
                "breach_ratio_vs_base": 1.4,
            },
        ),
    )
    monkeypatch.setattr(
        engine,
        "_symbol_reentry_cooldown_allows_opening",
        lambda **_kwargs: (True, {"enabled": False}),
    )
    monkeypatch.setattr(
        engine,
        "_opening_min_notional_allows_order",
        lambda _order, **_kwargs: (True, {"enabled": False}),
    )

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 10,
        "client_order_id": "cid-derisk-1",
        "price_hint": "100.0",
        "order_type": "market",
        "closing_position": False,
        "account_snapshot": {},
    }
    allowed = engine._pre_execution_order_checks(order)

    assert allowed is True
    assert order["quantity"] == 5
    assert order["qty"] == 5
    assert order["order_type"] == "limit"
    assert engine.stats.get("capacity_skips", 0) == 0


def test_opening_recovery_regime_blocks_on_criteria(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_REGIME_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_REGIME_FORCE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MAX_SPREAD_BPS", "10.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MAX_QUOTE_AGE_MS", "500")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MIN_EXPECTED_EDGE_BPS", "3.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MIN_EDGE_TO_SPREAD_RATIO", "0.7")

    allowed, context = engine._opening_recovery_regime_allows_opening(
        order={
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 10,
            "spread_bps": 16.0,
            "quote_age_ms": 100.0,
            "expected_net_edge_bps": 12.0,
        },
        gonogo_context={"gate_passed": False, "failed_checks": ["slippage_drag_bps"]},
    )

    assert allowed is False
    assert context["reason"] == "opening_recovery_regime_gate"
    assert context["block_reason"] == "spread_bps_too_wide"


def test_opening_recovery_regime_auto_relaxes_after_pass_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    clock = {"mono": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: clock["mono"])
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_REGIME_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_REGIME_FORCE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_PASS_STREAK_TO_RELAX", "3")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_RELAX_SECONDS", "60")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MAX_SPREAD_BPS", "15.0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_OPENING_RECOVERY_MAX_QUOTE_AGE_MS", "1000")

    order = {
        "symbol": "AAPL",
        "side": "buy",
        "quantity": 10,
        "spread_bps": 3.0,
        "quote_age_ms": 100.0,
        "expected_net_edge_bps": 12.0,
    }
    allowed1, context1 = engine._opening_recovery_regime_allows_opening(order=order)
    allowed2, context2 = engine._opening_recovery_regime_allows_opening(order=order)
    allowed3, context3 = engine._opening_recovery_regime_allows_opening(order=order)
    clock["mono"] = 101.0
    allowed4, context4 = engine._opening_recovery_regime_allows_opening(order=order)

    assert allowed1 is True
    assert context1["reason"] == "ok"
    assert allowed2 is True
    assert context2["reason"] == "ok"
    assert allowed3 is True
    assert context3["reason"] == "opening_recovery_regime_auto_relaxed"
    assert allowed4 is True
    assert context4["reason"] == "auto_relaxed"


def test_runtime_preopen_readiness_blocks_when_broker_unready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "unknown", "connected": None},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert context["reason"] == "preopen_readiness_failed"
    assert "broker_not_ready" in context["failed_checks"]


def test_runtime_preopen_readiness_requests_primary_probe_and_fails_closed_on_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_PRIMARY_RECOVERY_PROBE_ENABLED", "1")
    monkeypatch.setattr(lt, "monotonic_time", lambda: 100.0)
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {
            "status": "degraded",
            "using_backup": True,
            "active": "yahoo",
            "data_status": "ready",
        },
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )
    from ai_trading.data import fetch as data_fetch

    requested: list[list[str]] = []
    monkeypatch.setattr(
        data_fetch,
        "request_primary_recovery_probe",
        lambda symbols: requested.append(list(symbols)) or len(symbols),
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert context["provider_ready"] is False
    assert context["primary_probe_requested"] is True
    assert context["primary_probe_symbols"] == ["AAPL", "AMZN", "MSFT"]
    assert requested == [["AAPL", "AMZN", "MSFT"]]


def test_runtime_preopen_readiness_blocks_on_stale_runtime_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_PREOPEN_READINESS_ARTIFACT_MAX_AGE_SEC",
        "60",
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    trade_path = tmp_path / "trade_history.parquet"
    gate_path = tmp_path / "gate_effectiveness_summary.json"
    trade_path.write_text("x", encoding="utf-8")
    gate_path.write_text("{}", encoding="utf-8")
    open_window_now = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York")).astimezone(
        UTC
    )
    stale_epoch = max(open_window_now.timestamp() - 600.0, 0.0)
    os.utime(trade_path, (stale_epoch, stale_epoch))
    os.utime(gate_path, (stale_epoch, stale_epoch))

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={
            "trade_history": {"path": str(trade_path)},
            "gate_effectiveness": {"path": str(gate_path)},
            "execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0},
        },
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert "artifact_freshness" in context["failed_checks"]
    freshness = context["artifact_freshness"]
    assert freshness["stale_labels"]


def test_runtime_preopen_readiness_requires_learning_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_LEARNING_ARTIFACTS", "1")
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    trade_path = tmp_path / "trade_history.parquet"
    gate_path = tmp_path / "gate_effectiveness_summary.json"
    trade_path.write_text("x", encoding="utf-8")
    gate_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        engine,
        "_runtime_preopen_artifact_write_readiness_context",
        lambda: {"artifacts": [], "all_writable": True, "unwritable_labels": []},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={
            "trade_history": {"path": str(trade_path)},
            "gate_effectiveness": {"path": str(gate_path)},
            "execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0},
        },
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert "learning_artifacts_missing" in context["failed_checks"]
    assert "counterfactual_learning" in context["learning_missing_labels"]
    assert "policy_ablation" in context["learning_missing_labels"]
    assert "policy_runtime_toggles" in context["learning_missing_labels"]


def test_runtime_preopen_readiness_blocks_unexpected_non_flat_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._broker_sync = SimpleNamespace(
        open_orders=(),
        positions=(SimpleNamespace(symbol="AAPL", qty="7"),),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_FLAT_START", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_LEARNING_ARTIFACTS", "0")
    monkeypatch.setattr(
        engine,
        "_runtime_preopen_artifact_write_readiness_context",
        lambda: {"artifacts": [], "all_writable": True, "unwritable_labels": []},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert context["reason"] == "preopen_readiness_failed"
    assert "preopen_non_flat_positions" in context["failed_checks"]
    assert context["flat_start"]["reason"] == "preopen_non_flat_positions"
    assert context["flat_start"]["unexpected_positions_count"] == 1


def test_runtime_preopen_readiness_blocks_open_orders_when_flat_start_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._broker_sync = SimpleNamespace(
        open_orders=(SimpleNamespace(symbol="MSFT", side="buy", qty="3"),),
        positions=(),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_FLAT_START", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_LEARNING_ARTIFACTS", "0")
    monkeypatch.setattr(
        engine,
        "_runtime_preopen_artifact_write_readiness_context",
        lambda: {"artifacts": [], "all_writable": True, "unwritable_labels": []},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is False
    assert "preopen_open_orders" in context["failed_checks"]
    assert context["flat_start"]["reason"] == "preopen_open_orders"
    assert context["flat_start"]["open_orders_count"] == 1


def test_runtime_preopen_readiness_allows_configured_expected_swing_holding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._broker_sync = SimpleNamespace(
        open_orders=(),
        positions=(SimpleNamespace(symbol="AAPL", qty="7"),),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_FLAT_START", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_EXPECTED_SWING_SYMBOLS", "AAPL")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_LEARNING_ARTIFACTS", "0")
    monkeypatch.setattr(
        engine,
        "_runtime_preopen_artifact_write_readiness_context",
        lambda: {"artifacts": [], "all_writable": True, "unwritable_labels": []},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is True
    assert context["flat_start"]["reason"] == "ok"
    assert context["flat_start"]["expected_positions_count"] == 1
    assert context["flat_start"]["unexpected_positions_count"] == 0


def test_runtime_preopen_readiness_keeps_non_flat_monitor_only_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_stub()
    engine._broker_sync = SimpleNamespace(
        open_orders=(),
        positions=(SimpleNamespace(symbol="AAPL", qty="7"),),
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_READINESS_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PREOPEN_REQUIRE_LEARNING_ARTIFACTS", "0")
    monkeypatch.setattr(
        engine,
        "_runtime_preopen_artifact_write_readiness_context",
        lambda: {"artifacts": [], "all_writable": True, "unwritable_labels": []},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False, "data_status": "ready"},
    )
    monkeypatch.setattr(
        runtime_state,
        "observe_broker_status",
        lambda: {"status": "connected", "connected": True},
    )

    class _OpenWindowDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            base = datetime(2026, 3, 30, 9, 20, tzinfo=ZoneInfo("America/New_York"))
            if tz is None:
                return base.astimezone(UTC).replace(tzinfo=None)
            return base.astimezone(tz)

    monkeypatch.setattr(lt, "datetime", _OpenWindowDateTime)
    allowed, context = engine._runtime_preopen_readiness_allows_openings(
        report={"execution_vs_alpha": {"execution_capture_ratio": 0.2, "slippage_drag_bps": 5.0}},
        thresholds={"min_execution_capture_ratio": 0.08, "max_slippage_drag_bps": 18.0},
    )

    assert allowed is True
    assert context["flat_start"] == {"enabled": False, "reason": "disabled"}


def test_duplicate_client_order_id_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_CLIENT_ORDER_ID_DEDUPE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_CLIENT_ORDER_ID_DEDUPE_WINDOW_SEC", "900")
    clock = {"mono": 100.0}
    monkeypatch.setattr(lt, "monotonic_time", lambda: float(clock["mono"]))

    engine._record_client_order_id_submission("dup-1")
    assert (
        engine._should_suppress_duplicate_client_order_id(
            client_order_id="dup-1",
            symbol="AAPL",
            side="buy",
        )
        is True
    )

    clock["mono"] = 1200.0
    assert (
        engine._should_suppress_duplicate_client_order_id(
            client_order_id="dup-1",
            symbol="AAPL",
            side="buy",
        )
        is False
    )


def test_runtime_gonogo_execution_vs_alpha_alert_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = _engine_stub()
    monkeypatch.setenv("AI_TRADING_EXECUTION_VS_ALPHA_ALERT_COOLDOWN_SEC", "0")
    caplog.set_level(logging.INFO)

    engine._emit_execution_vs_alpha_alerts(
        report={
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.01,
                "slippage_drag_bps": 30.0,
            }
        },
        thresholds={
            "min_execution_capture_ratio": 0.08,
            "max_slippage_drag_bps": 10.0,
        },
        gate_passed=False,
    )
    engine._emit_execution_vs_alpha_alerts(
        report={
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.2,
                "slippage_drag_bps": 4.0,
            }
        },
        thresholds={
            "min_execution_capture_ratio": 0.08,
            "max_slippage_drag_bps": 10.0,
        },
        gate_passed=True,
    )

    assert any(record.message == "EXECUTION_VS_ALPHA_ALERT" for record in caplog.records)
    assert any(
        record.message == "EXECUTION_VS_ALPHA_ALERT_RECOVERED"
        for record in caplog.records
    )


def test_close_session_execution_artifact_maintenance_writes_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = _engine_stub()
    learning_path = tmp_path / "execution_learning_state.json"
    autotune_path = tmp_path / "execution_autotune.json"
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_LEARNING_STATE_PATH", str(learning_path))
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_AUTO_WRITE", "1")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_MIN_SAMPLES", "25")
    monkeypatch.setenv("AI_TRADING_EXECUTION_AUTOTUNE_PATH", str(autotune_path))
    monkeypatch.setattr(lt, "_market_is_open_now", lambda *_args, **_kwargs: False)

    engine._ensure_close_session_execution_artifacts()

    assert learning_path.exists()
    assert autotune_path.exists()
    assert engine._execution_learning_eod_force_date
