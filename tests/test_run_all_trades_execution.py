from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from ai_trading.config.management import get_trading_config
from ai_trading.core import bot_engine
from ai_trading.core import run_all_trades_execution as execution_module
from ai_trading.core.run_all_trades_execution import execute_run_all_trades_cycle


def _clear_parity_cache() -> None:
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["updated_mono"] = 0.0
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["gate"] = None


def test_execute_run_all_trades_cycle_reaches_pending_boundary_on_required_replay_failure(
    monkeypatch,
) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")

    updates: list[dict[str, object]] = []
    provider_updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"primary": "alpaca", "active": "alpaca", "using_backup": False},
    )
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_data_provider_state",
        lambda **kwargs: provider_updates.append(kwargs),
    )
    listed: list[object] = []
    monkeypatch.setattr(
        bot_engine,
        "list_open_orders",
        lambda api: listed.append(api) or [],
    )
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda *_a: True)
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "global")
    monkeypatch.setattr(
        "ai_trading.tools.runtime_performance_report.summarize_oms_lifecycle_parity",
        lambda: {"enabled": True, "available": True, "ok": True, "total_violations": 0},
    )
    monkeypatch.setattr(
        "ai_trading.governance.replay_live_parity.summarize_replay_live_parity_gate",
        lambda **_k: {
            "enabled": True,
            "available": True,
            "ok": False,
            "status": "fail",
            "reason": "replay_violations",
            "failed_checks": ["replay_violations"],
        },
    )

    class NativeOrdersOnly:
        def get_orders(self, **_kwargs):
            return []

    api = NativeOrdersOnly()
    engine = SimpleNamespace(execution_mode="live")
    state = SimpleNamespace()
    runtime = SimpleNamespace(execution_engine=engine)

    execute_run_all_trades_cycle(
        state=state,
        runtime=runtime,
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-1",
        loop_start=0.0,
        api=api,
    )

    assert state.replay_live_parity_gate["ok"] is False
    assert runtime.replay_live_parity_gate["reason"] == "replay_violations"
    assert state.replay_live_entry_control["status"] == "blocked"
    assert runtime.replay_live_entry_control["block_exposure_increasing"] is True
    assert engine.replay_live_entry_control["reason"] == "REPLAY_LIVE_PARITY_GATE_FAILED"
    assert listed == [api]
    assert updates == [
        {"status": "degraded", "reason": "replay_live_parity_gate_failed"}
    ]
    assert provider_updates == []


def test_execute_run_all_trades_cycle_requires_replay_live_parity_by_default_outside_pytest(
    monkeypatch,
) -> None:
    _clear_parity_cache()
    updates: list[dict[str, object]] = []
    provider_updates: list[dict[str, object]] = []

    def _fake_get_env(key, default=None, cast=None, **_kwargs):
        if key == "PYTEST_CURRENT_TEST":
            return ""
        if key == "PYTEST_RUNNING":
            return False
        return default

    monkeypatch.setattr(
        "ai_trading.core.run_all_trades_execution.get_env",
        _fake_get_env,
    )
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"primary": "alpaca", "active": "alpaca", "using_backup": False},
    )
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_data_provider_state",
        lambda **kwargs: provider_updates.append(kwargs),
    )
    listed: list[object] = []
    monkeypatch.setattr(
        bot_engine,
        "list_open_orders",
        lambda api: listed.append(api) or [],
    )
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda *_a: True)
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "global")
    monkeypatch.setattr(
        "ai_trading.tools.runtime_performance_report.summarize_oms_lifecycle_parity",
        lambda: {"enabled": True, "available": True, "ok": True, "total_violations": 0},
    )
    monkeypatch.setattr(
        "ai_trading.governance.replay_live_parity.summarize_replay_live_parity_gate",
        lambda **_k: {
            "enabled": True,
            "available": True,
            "ok": False,
            "status": "fail",
            "reason": "replay_violations",
            "failed_checks": ["replay_violations"],
        },
    )

    class NativeOrdersOnly:
        def get_orders(self, **_kwargs):
            return []

    api = NativeOrdersOnly()
    engine = SimpleNamespace(execution_mode="live")
    state = SimpleNamespace()
    runtime = SimpleNamespace(execution_engine=engine)

    execute_run_all_trades_cycle(
        state=state,
        runtime=runtime,
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-2",
        loop_start=0.0,
        api=api,
    )

    assert state.replay_live_parity_gate["ok"] is False
    assert runtime.replay_live_parity_gate["reason"] == "replay_violations"
    assert runtime.replay_live_entry_control["status"] == "blocked"
    assert listed == [api]
    assert updates == [
        {"status": "degraded", "reason": "replay_live_parity_gate_failed"}
    ]
    assert provider_updates == []


def test_replay_live_parity_gate_degrades_when_oms_summary_unavailable(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")

    updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )
    monkeypatch.setattr(
        "ai_trading.tools.runtime_performance_report.summarize_oms_lifecycle_parity",
        lambda: (_ for _ in ()).throw(TimeoutError("pool exhausted")),
    )

    state = SimpleNamespace()
    runtime = SimpleNamespace()

    execution_module._evaluate_replay_live_parity_gate(
        state=state,
        runtime=runtime,
        be=bot_engine,
    )

    assert state.replay_live_parity_gate["ok"] is False
    assert state.replay_live_parity_gate["available"] is False
    assert state.replay_live_parity_gate["reason"] == "replay_live_parity_gate_error"
    assert updates == [
        {"status": "degraded", "reason": "replay_live_parity_gate_failed"}
    ]


def test_replay_live_parity_gate_unavailable_result_is_not_cached(monkeypatch) -> None:
    _clear_parity_cache()
    assert (
        execution_module._cacheable_replay_live_parity_gate(
            {
                "enabled": True,
                "available": False,
                "ok": False,
                "status": "fail",
                "reason": "replay_live_parity_gate_error",
            }
        )
        is False
    )


def test_replay_live_parity_gate_cache_still_marks_required_failure_degraded(
    monkeypatch,
) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_CYCLE_TTL_SEC", "300")
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["updated_mono"] = (
        execution_module.time.monotonic()
    )
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["gate"] = {
        "enabled": True,
        "available": True,
        "ok": False,
        "status": "fail",
        "reason": "replay_violations",
        "failed_checks": ["replay_violations"],
    }

    updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )
    monkeypatch.setattr(
        "ai_trading.tools.runtime_performance_report.summarize_oms_lifecycle_parity",
        lambda: (_ for _ in ()).throw(AssertionError("cache should be used")),
    )

    state = SimpleNamespace()
    runtime = SimpleNamespace()

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=state,
        runtime=runtime,
        be=bot_engine,
    )

    assert gate["reason"] == "replay_violations"
    assert "cache_age_s" in gate
    assert updates == [
        {"status": "degraded", "reason": "replay_live_parity_gate_failed"}
    ]


def test_timeout_hold_failure_still_ends_started_cycle(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    events = []
    engine = SimpleNamespace(
        start_cycle=lambda: events.append("start"), end_cycle=lambda: events.append("end"),
    )
    monkeypatch.setattr(bot_engine, "list_open_orders", lambda api: [])
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda orders, runtime: False)
    monkeypatch.setattr(bot_engine, "_run_netting_cycle", lambda *args: pytest.fail("unexpected netting"))

    def fail_hold(runtime):
        raise RuntimeError("hold failed")

    monkeypatch.setattr(execution_module, "hold_engine_timeout_cancels", fail_hold)
    with pytest.raises(RuntimeError, match="hold failed"):
        execute_run_all_trades_cycle(
            state=SimpleNamespace(), runtime=SimpleNamespace(execution_engine=engine),
            cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
            loop_id="hold-failure", loop_start=0.0, api=SimpleNamespace(get_orders=lambda: []),
        )
    assert events == ["start", "end"]


def test_execute_run_all_trades_cycle_accepts_native_get_orders(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    listed: list[object] = []
    handled: list[list[object]] = []

    monkeypatch.setattr(
        bot_engine,
        "list_open_orders",
        lambda api: listed.append(api) or [SimpleNamespace(id="ord-1")],
    )
    monkeypatch.setattr(
        bot_engine,
        "_handle_pending_orders",
        lambda open_orders, _runtime: handled.append(list(open_orders)) or True,
    )
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "global")

    class NativeOrdersOnly:
        def get_orders(self, **_kwargs):
            return []

    api = NativeOrdersOnly()

    execute_run_all_trades_cycle(
        state=SimpleNamespace(),
        runtime=SimpleNamespace(),
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-get-orders",
        loop_start=0.0,
        api=api,
    )

    assert listed == [api]
    assert handled == [[SimpleNamespace(id="ord-1")]]


def test_replay_live_parity_gate_disabled_when_not_required(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=SimpleNamespace(),
        runtime=SimpleNamespace(),
        be=bot_engine,
    )

    assert gate == {
        "enabled": False,
        "available": False,
        "ok": True,
        "status": "disabled",
    }


@pytest.mark.parametrize(
    ("raw_ttl", "expected"),
    [
        ("-1", 0.0),
        ("1200", 900.0),
        ("45.5", 45.5),
    ],
)
def test_replay_live_parity_gate_ttl_is_clamped(
    monkeypatch,
    raw_ttl: str,
    expected: float,
) -> None:
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_CYCLE_TTL_SEC", raw_ttl)

    assert execution_module._replay_live_parity_gate_cache_ttl_seconds() == expected


def test_execute_cycle_missing_list_orders_degrades_to_pending_skip(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    handled: list[object] = []
    monkeypatch.setattr(
        bot_engine,
        "_handle_pending_orders",
        lambda orders, runtime: handled.append(list(orders)) or True,
    )
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "account")
    breaker_failures: list[tuple[str, object]] = []
    handled_errors: list[object] = []
    breaker_info = {"dependency": "broker_open_orders", "kind": "missing_capability"}
    monkeypatch.setattr(
        bot_engine,
        "classify_exception",
        lambda exc, dependency: breaker_info,
    )
    monkeypatch.setattr(
        bot_engine,
        "_dependency_breakers",
        lambda _state: SimpleNamespace(
            record_failure=lambda dependency, info: breaker_failures.append((dependency, info))
        ),
    )
    monkeypatch.setattr(
        bot_engine,
        "_handle_error",
        lambda info, **_kwargs: handled_errors.append(info),
    )

    state = SimpleNamespace()

    execute_run_all_trades_cycle(
        state=state,
        runtime=SimpleNamespace(),
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-missing-orders",
        loop_start=0.0,
        api=object(),
    )

    assert state._warned_missing_list_orders is True
    assert breaker_failures == [("broker_open_orders", breaker_info)]
    assert handled_errors == [breaker_info]
    assert handled == []


def test_execute_cycle_open_order_failure_records_dependency_breaker(monkeypatch) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    monkeypatch.setattr(
        bot_engine,
        "list_open_orders",
        lambda _api: (_ for _ in ()).throw(TimeoutError("broker slow")),
    )
    handled: list[object] = []
    monkeypatch.setattr(
        bot_engine,
        "_handle_pending_orders",
        lambda orders, runtime: handled.append(list(orders)) or True,
    )
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "account")

    breaker_failures: list[tuple[str, object]] = []
    handled_errors: list[object] = []
    breaker_info = {"dependency": "broker_open_orders", "kind": "timeout"}
    monkeypatch.setattr(
        bot_engine,
        "classify_exception",
        lambda exc, dependency: breaker_info,
    )
    monkeypatch.setattr(
        bot_engine,
        "_dependency_breakers",
        lambda _state: SimpleNamespace(
            record_failure=lambda dependency, info: breaker_failures.append((dependency, info))
        ),
    )
    monkeypatch.setattr(
        bot_engine,
        "_handle_error",
        lambda info, **_kwargs: handled_errors.append(info),
    )

    class _Api:
        @staticmethod
        def list_orders() -> list[object]:
            return []

    execute_run_all_trades_cycle(
        state=SimpleNamespace(),
        runtime=SimpleNamespace(),
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-open-order-failure",
        loop_start=0.0,
        api=_Api(),
    )

    assert breaker_failures == [("broker_open_orders", breaker_info)]
    assert handled_errors == [breaker_info]
    assert handled == []


def test_execute_cycle_logs_symbol_scoped_pending_block_then_runs_netting(
    monkeypatch,
) -> None:
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    monkeypatch.setattr(bot_engine, "list_open_orders", lambda _api: [])
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda orders, runtime: True)
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "symbol")
    monkeypatch.setattr(bot_engine, "_resolve_runtime_info_log_ttl_seconds", lambda *_args, **_kwargs: 1.0)
    monkeypatch.setattr(bot_engine, "_should_emit_runtime_info_log", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(bot_engine, "_run_netting_cycle", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bot_engine, "is_safe_mode_active", lambda: False)
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False},
    )
    data_provider_updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_data_provider_state",
        lambda **kwargs: data_provider_updates.append(kwargs),
    )
    emitted: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine,
        "log_throttled_event",
        lambda _logger, _event, **kwargs: emitted.append(kwargs),
    )

    runtime = SimpleNamespace()
    setattr(runtime, bot_engine._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR, {"msft", "aapl"})

    execute_run_all_trades_cycle(
        state=SimpleNamespace(),
        runtime=runtime,
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-symbol-pending",
        loop_start=0.0,
        api=SimpleNamespace(list_orders=lambda: []),
    )

    assert emitted
    assert emitted[0]["message"] == "PENDING_ORDERS_SYMBOL_BLOCK_ACTIVE"
    extra = cast(dict[str, Any], emitted[0]["extra"])
    assert extra["blocked_symbols_count"] == 2
    assert extra["blocked_symbols"] == ["AAPL", "MSFT"]
    assert data_provider_updates[0]["status"] == "healthy"


def test_execute_cycle_blocks_symbol_cancelled_by_start_cycle_timeout_policy(
    monkeypatch,
) -> None:
    """start_cycle runs the engine's timeout policy after the pending-order
    handler; a symbol it cancels is in the blocked set when netting runs."""

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    monkeypatch.setattr(bot_engine, "list_open_orders", lambda _api: [])
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda orders, runtime: True)
    monkeypatch.setattr(bot_engine, "_pending_orders_block_scope", lambda: "symbol")
    monkeypatch.setattr(bot_engine, "_resolve_runtime_info_log_ttl_seconds", lambda *_a, **_k: 1.0)
    monkeypatch.setattr(bot_engine, "_should_emit_runtime_info_log", lambda *_a, **_k: False)
    monkeypatch.setattr(bot_engine, "is_safe_mode_active", lambda: False)
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False},
    )
    monkeypatch.setattr(bot_engine.runtime_state, "update_data_provider_state", lambda **_k: None)
    seen_at_netting: list[set[str]] = []
    monkeypatch.setattr(
        bot_engine,
        "_run_netting_cycle",
        lambda _state, runtime, *_a, **_k: seen_at_netting.append(
            set(getattr(runtime, bot_engine._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR))
        ),
    )
    cancelled_exit = SimpleNamespace(id="exit-1", symbol="NVDA", side="sell", status="accepted")
    engine = SimpleNamespace(_pending_new_cancelled_orders=[])

    def _start_cycle() -> None:
        engine._pending_new_cancelled_orders.append(cancelled_exit)

    engine.start_cycle = _start_cycle
    runtime = SimpleNamespace(state={}, execution_engine=engine)
    setattr(runtime, bot_engine._PENDING_ORDER_BLOCKED_SYMBOLS_ATTR, ("MSFT",))

    execute_run_all_trades_cycle(
        state=SimpleNamespace(),
        runtime=runtime,
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-timeout-cancel",
        loop_start=0.0,
        api=SimpleNamespace(list_orders=lambda: []),
    )

    assert seen_at_netting == [{"MSFT", "NVDA"}]
    assert engine._pending_new_cancelled_orders == []


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        pytest.param(
            SimpleNamespace(halt_trading=True, halt_reason="DAILY_RISK_BUDGET_HARD_STOP"),
            (True, "DAILY_RISK_BUDGET_HARD_STOP"),
            id="halted",
        ),
        pytest.param(SimpleNamespace(halt_trading=False, halt_reason=None), (False, None), id="running"),
        pytest.param(SimpleNamespace(), (False, None), id="unset"),
    ],
)
def test_execute_cycle_hands_the_worker_halt_to_the_engine_before_its_timeout_policy(
    monkeypatch, state, expected
) -> None:
    """The pending-order handler and start_cycle run the engine's timeout
    policy, which re-posts sampling bids; both see the worker's halt state,
    and the engine holds it only for the cycle."""

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    monkeypatch.setattr(bot_engine, "list_open_orders", lambda _api: [])
    seen: list[tuple[str, object]] = []
    engine = SimpleNamespace()
    monkeypatch.setattr(
        bot_engine,
        "_handle_pending_orders",
        lambda orders, runtime: seen.append(
            ("pending_orders", getattr(engine, "_worker_halt_this_cycle", "missing"))
        )
        or False,
    )
    monkeypatch.setattr(bot_engine, "is_safe_mode_active", lambda: False)
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False},
    )
    monkeypatch.setattr(bot_engine.runtime_state, "update_data_provider_state", lambda **_k: None)
    monkeypatch.setattr(
        bot_engine,
        "_run_netting_cycle",
        lambda *_a, **_k: seen.append(("netting", "ran")),
    )
    engine.start_cycle = lambda: seen.append(
        ("start_cycle", getattr(engine, "_worker_halt_this_cycle", "missing"))
    )
    runtime = SimpleNamespace(state={}, execution_engine=engine)

    execute_run_all_trades_cycle(
        state=state,
        runtime=runtime,
        cfg_runtime=SimpleNamespace(post_submit_broker_sync=False),
        loop_id="loop-worker-halt",
        loop_start=0.0,
        api=SimpleNamespace(list_orders=lambda: []),
    )

    assert seen == [
        ("pending_orders", expected),
        ("start_cycle", expected),
        ("netting", "ran"),
    ]
    assert engine._worker_halt_this_cycle is None


def test_execute_cycle_runs_netting_when_config_disables_it(monkeypatch) -> None:
    """The cycle has one route; the retired ``AI_TRADING_NETTING_ENABLED=0`` is ignored."""
    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")
    monkeypatch.setenv("AI_TRADING_NETTING_ENABLED", "0")
    disabled_cfg = get_trading_config()
    assert not hasattr(disabled_cfg, "netting_enabled")
    monkeypatch.setattr(bot_engine, "_decision_log_runtime_path", lambda: "runtime/test-decisions.jsonl")
    monkeypatch.setattr(bot_engine, "list_open_orders", lambda _api: [])
    monkeypatch.setattr(bot_engine, "_handle_pending_orders", lambda _orders, _runtime: False)
    monkeypatch.setattr(bot_engine, "is_safe_mode_active", lambda: False)
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "observe_data_provider_state",
        lambda: {"status": "healthy", "using_backup": False},
    )
    monkeypatch.setattr(bot_engine.runtime_state, "update_data_provider_state", lambda **_kwargs: None)
    netting_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(bot_engine, "_run_netting_cycle", lambda *args: netting_calls.append(args))

    state = SimpleNamespace()
    runtime = SimpleNamespace(cfg=disabled_cfg)
    execute_run_all_trades_cycle(
        state=state,
        runtime=runtime,
        cfg_runtime=disabled_cfg,
        loop_id="loop-netting-only",
        loop_start=12.5,
        api=SimpleNamespace(list_orders=lambda: []),
    )

    assert netting_calls == [(state, runtime, "loop-netting-only", 12.5)]
    for legacy_entry in (
        "_netting_pipeline_enabled",
        "run_multi_strategy",
        "_prepare_run",
        "_process_symbols",
    ):
        assert not hasattr(bot_engine, legacy_entry), legacy_entry



@pytest.mark.parametrize(
    ("required", "cached_gate", "expected_reason"),
    [
        (
            True,
            {
                "enabled": True,
                "available": True,
                "ok": False,
                "reason": "replay_contract",
                "failed_checks": ["replay_contract", "replay_counterfactual"],
            },
            "replay_live_parity_gate_failed",
        ),
        (
            False,
            {
                "enabled": True,
                "available": True,
                "ok": False,
                "reason": "replay_counterfactual",
                "failed_checks": ["replay_counterfactual"],
            },
            None,
        ),
        (
            True,
            {"enabled": True, "available": True, "ok": True, "reason": "ok", "failed_checks": []},
            None,
        ),
    ],
)
def test_replay_live_parity_gate_publishes_runtime_record_without_changing_status(
    monkeypatch, required, cached_gate, expected_reason
) -> None:
    from ai_trading.telemetry import runtime_state

    _clear_parity_cache()
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1" if required else "0"
    )
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_CYCLE_TTL_SEC", "300")
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["updated_mono"] = (
        execution_module.time.monotonic()
    )
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["gate"] = dict(cached_gate)
    monkeypatch.setattr(runtime_state, "_replay_live_parity_runtime_gate", None)
    service_before = runtime_state.observe_service_status()
    updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=SimpleNamespace(),
        runtime=SimpleNamespace(),
        be=bot_engine,
    )

    record = runtime_state.observe_replay_live_parity_runtime_gate()
    assert record is not None
    assert record["failed_checks"] == cached_gate["failed_checks"]
    assert record["available"] is True
    assert record["ok"] is cached_gate["ok"]
    assert record["required"] is required
    assert record["service_reason"] == expected_reason
    assert record["error"] is None
    assert record["evaluated_at"]
    # The service status updates and the returned gate are exactly as before.
    expected_updates = (
        [{"status": "degraded", "reason": "replay_live_parity_gate_failed"}]
        if expected_reason
        else []
    )
    assert updates == expected_updates
    assert gate["failed_checks"] == cached_gate["failed_checks"]
    assert runtime_state.observe_service_status() == service_before


def test_replay_live_parity_gate_error_publishes_unavailable_runtime_record(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")
    monkeypatch.setattr(runtime_state, "_replay_live_parity_runtime_gate", None)
    monkeypatch.setattr(
        bot_engine.runtime_state, "update_service_status", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        "ai_trading.tools.runtime_performance_report.summarize_oms_lifecycle_parity",
        lambda: (_ for _ in ()).throw(TimeoutError("pool exhausted")),
    )

    execution_module._evaluate_replay_live_parity_gate(
        state=SimpleNamespace(), runtime=SimpleNamespace(), be=bot_engine
    )

    record = runtime_state.observe_replay_live_parity_runtime_gate()
    assert record is not None
    assert record["available"] is False
    assert record["error"] == "pool exhausted"
    assert record["service_reason"] == "replay_live_parity_gate_failed"


def test_reset_all_states_clears_runtime_replay_gate_record(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    for name in (
        "_provider_state",
        "_quote_status",
        "_quote_status_by_symbol",
        "_broker_status",
        "_service_status",
    ):
        monkeypatch.setattr(runtime_state, name, getattr(runtime_state, name))
    monkeypatch.setattr(runtime_state, "_replay_live_parity_runtime_gate", None)
    runtime_state.update_replay_live_parity_runtime_gate(
        gate={"enabled": True, "available": True, "ok": True, "failed_checks": []},
        required=True,
        service_reason=None,
    )
    assert runtime_state.observe_replay_live_parity_runtime_gate() is not None
    service_before = runtime_state.observe_service_status()
    assert "replay_live_parity_runtime_gate" not in service_before
    runtime_state.reset_all_states()
    assert runtime_state.observe_replay_live_parity_runtime_gate() is None


def test_cached_replay_gate_record_keeps_original_evaluation_time(monkeypatch) -> None:
    from datetime import UTC, datetime

    from ai_trading.telemetry import runtime_state

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_CYCLE_TTL_SEC", "300")
    monkeypatch.setattr(runtime_state, "_replay_live_parity_runtime_gate", None)
    monkeypatch.setattr(
        bot_engine.runtime_state, "update_service_status", lambda **_kwargs: None
    )
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["updated_mono"] = (
        execution_module.time.monotonic() - 120.0
    )
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["gate"] = {
        "enabled": True,
        "available": True,
        "ok": False,
        "reason": "replay_counterfactual",
        "failed_checks": ["replay_counterfactual"],
        "thresholds": {"expected_policy_hash": "hash-a"},
        "observed": {"replay_policy_hash": "hash-a"},
        "replay_governance": {"path": "/replay/a.json", "ts": "2026-11-25T21:00:00+00:00"},
    }

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=SimpleNamespace(effective_policy_hash="hash-a"),
        runtime=SimpleNamespace(),
        be=bot_engine,
    )

    assert gate["cache_age_s"] >= 120.0
    record = runtime_state.observe_replay_live_parity_runtime_gate()
    assert record is not None
    evaluated = datetime.fromisoformat(record["evaluated_at"].replace("Z", "+00:00"))
    published = datetime.fromisoformat(record["published_at"].replace("Z", "+00:00"))
    assert 115.0 <= (published - evaluated).total_seconds() <= 130.0
    assert (datetime.now(UTC) - published).total_seconds() < 30.0
    assert record["expected_policy_hash"] == "hash-a"
    assert record["replay_policy_hash"] == "hash-a"
    assert record["replay_artifact_path"] == "/replay/a.json"
    assert record["replay_artifact_ts"] == "2026-11-25T21:00:00+00:00"


def test_raising_runtime_gate_publish_does_not_change_the_cycle(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "1")
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_CYCLE_TTL_SEC", "300")
    cached_gate = {
        "enabled": True,
        "available": True,
        "ok": False,
        "status": "fail",
        "reason": "replay_violations",
        "failed_checks": ["replay_violations"],
    }
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["updated_mono"] = (
        execution_module.time.monotonic()
    )
    execution_module._REPLAY_LIVE_PARITY_GATE_CACHE["gate"] = dict(cached_gate)

    def _raise(**_kwargs):
        raise RuntimeError("publish failed")

    monkeypatch.setattr(runtime_state, "update_replay_live_parity_runtime_gate", _raise)
    updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        bot_engine.runtime_state,
        "update_service_status",
        lambda **kwargs: updates.append(kwargs),
    )
    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        bot_engine,
        "logger",
        SimpleNamespace(
            warning=lambda msg, *args, **kwargs: warnings.append((msg, kwargs.get("extra", {}))),
            debug=lambda *args, **kwargs: None,
            info=lambda *args, **kwargs: None,
        ),
    )
    state = SimpleNamespace()

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=state, runtime=SimpleNamespace(), be=bot_engine
    )

    assert {key: gate[key] for key in cached_gate} == cached_gate
    assert state.replay_live_parity_gate == gate
    assert updates == [
        {"status": "degraded", "reason": "replay_live_parity_gate_failed"}
    ]
    assert [msg for msg, _extra in warnings] == [
        "REPLAY_PARITY_RUNTIME_GATE_PUBLISH_FAILED",
        "REPLAY_LIVE_PARITY_GATE_BLOCKED",
    ]
    assert warnings[0][1] == {"error": "publish failed", "error_type": "RuntimeError"}
    assert warnings[1][1] == {
        "reason": "replay_violations",
        "failed_checks": ["replay_violations"],
    }


def test_raising_disabled_path_publish_returns_disabled_gate(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    _clear_parity_cache()
    monkeypatch.setenv("AI_TRADING_REPLAY_LIVE_PARITY_GATE_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE", "0")

    def _raise(**_kwargs):
        raise RuntimeError("publish failed")

    monkeypatch.setattr(runtime_state, "update_replay_live_parity_runtime_gate", _raise)
    warnings: list[str] = []
    monkeypatch.setattr(
        bot_engine,
        "logger",
        SimpleNamespace(warning=lambda msg, *args, **kwargs: warnings.append(msg)),
    )

    gate = execution_module._evaluate_replay_live_parity_gate(
        state=SimpleNamespace(), runtime=SimpleNamespace(), be=bot_engine
    )

    assert gate == {"enabled": False, "available": False, "ok": True, "status": "disabled"}
    assert warnings == ["REPLAY_PARITY_RUNTIME_GATE_PUBLISH_FAILED"]


def _stub_policy_compiler(monkeypatch, policy_hash: str) -> object:
    policy = SimpleNamespace(
        policy_hash=policy_hash,
        trading_mode="paper",
        objective=SimpleNamespace(objective_name="demo"),
    )
    monkeypatch.setattr(bot_engine, "compile_effective_policy", lambda _cfg: policy)
    monkeypatch.setattr(bot_engine, "startup_policy_diff", lambda _policy: [])
    return policy


def test_policy_compile_publishes_running_policy_hash(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    monkeypatch.setattr(runtime_state, "_running_effective_policy", None)
    policy = _stub_policy_compiler(monkeypatch, "hash-a")
    state = SimpleNamespace()

    result = bot_engine._compile_effective_policy_runtime(
        SimpleNamespace(), state, config_hash="config-hash"
    )

    assert result is policy
    assert state.effective_policy_hash == "hash-a"
    record = runtime_state.observe_running_effective_policy_hash()
    assert record is not None
    assert record["policy_hash"] == "hash-a"
    assert record["published_at"]
    assert isinstance(record["published_monotonic"], float)
    for name in (
        "_provider_state",
        "_quote_status",
        "_quote_status_by_symbol",
        "_broker_status",
        "_service_status",
        "_replay_live_parity_runtime_gate",
    ):
        monkeypatch.setattr(runtime_state, name, getattr(runtime_state, name))
    runtime_state.reset_all_states()
    assert runtime_state.observe_running_effective_policy_hash() is None


def test_raising_running_policy_hash_publish_does_not_change_compile(monkeypatch) -> None:
    from ai_trading.telemetry import runtime_state

    policy = _stub_policy_compiler(monkeypatch, "hash-a")

    def _raise(_policy_hash):
        raise RuntimeError("publish failed")

    monkeypatch.setattr(runtime_state, "update_running_effective_policy_hash", _raise)
    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        bot_engine,
        "logger",
        SimpleNamespace(
            warning=lambda msg, *args, **kwargs: warnings.append((msg, kwargs.get("extra", {}))),
            info=lambda *args, **kwargs: None,
        ),
    )
    state = SimpleNamespace()

    result = bot_engine._compile_effective_policy_runtime(
        SimpleNamespace(), state, config_hash="config-hash"
    )

    assert result is policy
    assert state._effective_policy is policy
    assert state.effective_policy_hash == "hash-a"
    assert state.effective_policy_config_hash == "config-hash"
    assert warnings == [
        (
            "EFFECTIVE_POLICY_HASH_PUBLISH_FAILED",
            {"error": "publish failed", "error_type": "RuntimeError"},
        )
    ]
