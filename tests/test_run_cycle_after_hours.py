from __future__ import annotations

import sys
import types
from datetime import datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

from ai_trading import main
from ai_trading.alpaca_api import AlpacaAuthenticationError, is_alpaca_service_available


def test_run_cycle_skips_when_market_closed(monkeypatch):
    """run_cycle should short-circuit on closed sessions and broker-sync once."""

    monkeypatch.setattr(main, "_is_market_open_base", lambda: False)
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "0")
    sync_calls = {"count": 0}
    broker_status_updates: list[dict[str, object]] = []
    provider_status_updates: list[dict[str, object]] = []

    def _capture_broker_status(**kwargs: object) -> None:
        broker_status_updates.append(dict(kwargs))

    def _capture_provider_status(**kwargs: object) -> None:
        provider_status_updates.append(dict(kwargs))

    monkeypatch.setattr(main.runtime_state, "update_broker_status", _capture_broker_status)
    monkeypatch.setattr(main.runtime_state, "update_data_provider_state", _capture_provider_status)

    class _StubExecutionEngine:
        def synchronize_broker_state(self):
            sync_calls["count"] += 1
            return types.SimpleNamespace(open_orders=[], positions=[])

    runtime_obj = types.SimpleNamespace(execution_engine=_StubExecutionEngine())
    stub_bot_engine = cast(Any, types.ModuleType("ai_trading.core.bot_engine"))

    class _StubBotState:
        pass

    stub_bot_engine.BotState = _StubBotState
    stub_bot_engine.get_ctx = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ai_trading.core.bot_engine", stub_bot_engine)

    stub_runtime = cast(Any, types.ModuleType("ai_trading.core.runtime"))
    stub_runtime.build_runtime = lambda _cfg: runtime_obj
    stub_runtime.enhance_runtime_with_context = lambda runtime, _ctx: runtime
    monkeypatch.setitem(sys.modules, "ai_trading.core.runtime", stub_runtime)
    monkeypatch.setattr(
        main,
        "_resolve_cached_context",
        lambda _cfg, state_cls, runtime_builder: (state_cls(), runtime_builder(_cfg), "test-hash"),
    )

    main.run_cycle()

    assert sync_calls["count"] == 1
    assert broker_status_updates
    assert broker_status_updates[-1]["status"] == "connected"
    assert broker_status_updates[-1]["connected"] is True
    assert provider_status_updates
    assert provider_status_updates[-1]["status"] == "warming_up"
    assert provider_status_updates[-1]["data_status"] == "warming_up"


def test_run_cycle_checks_eod_positions_when_market_closed(monkeypatch):
    """Cycles stop at the close, so the closed-market path runs the EOD check."""

    from ai_trading.core import execution_flow

    monkeypatch.setattr(main, "_is_market_open_base", lambda: False)
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "0")
    monkeypatch.setattr(main.runtime_state, "update_broker_status", lambda **_kw: None)
    monkeypatch.setattr(main.runtime_state, "update_data_provider_state", lambda **_kw: None)

    class _StubExecutionEngine:
        def synchronize_broker_state(self):
            return types.SimpleNamespace(open_orders=[], positions=[])

    runtime_obj = types.SimpleNamespace(execution_engine=_StubExecutionEngine())
    stub_bot_engine = cast(Any, types.ModuleType("ai_trading.core.bot_engine"))
    stub_bot_engine.BotState = type("_StubBotState", (), {})
    stub_bot_engine.get_ctx = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ai_trading.core.bot_engine", stub_bot_engine)
    stub_runtime = cast(Any, types.ModuleType("ai_trading.core.runtime"))
    stub_runtime.build_runtime = lambda _cfg: runtime_obj
    stub_runtime.enhance_runtime_with_context = lambda runtime, _ctx: runtime
    monkeypatch.setitem(sys.modules, "ai_trading.core.runtime", stub_runtime)
    monkeypatch.setattr(
        main,
        "_resolve_cached_context",
        lambda _cfg, state_cls, runtime_builder: (state_cls(), runtime_builder(_cfg), "test-hash"),
    )
    checked: list[Any] = []
    monkeypatch.setattr(execution_flow, "check_eod_positions_after_close", checked.append)

    main.run_cycle()

    assert checked == [runtime_obj]


def test_run_cycle_reports_cached_broker_snapshot_degraded(monkeypatch):
    monkeypatch.setattr(main, "_is_market_open_base", lambda: False)
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "0")
    broker_status_updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        main.runtime_state,
        "update_broker_status",
        lambda **kwargs: broker_status_updates.append(dict(kwargs)),
    )

    class _StubExecutionEngine:
        def synchronize_broker_state(self):
            return types.SimpleNamespace(
                open_orders=["cached-order"],
                positions=["cached-position"],
                fresh=False,
                open_orders_fresh=False,
                positions_fresh=True,
                last_error="http_500",
                failed_components=("open_orders",),
                consecutive_failures=2,
                stale_age_s=60.0,
            )

    runtime_obj = types.SimpleNamespace(execution_engine=_StubExecutionEngine())
    stub_bot_engine = cast(Any, types.ModuleType("ai_trading.core.bot_engine"))
    stub_bot_engine.BotState = type("_StubBotState", (), {})
    stub_bot_engine.get_ctx = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ai_trading.core.bot_engine", stub_bot_engine)
    stub_runtime = cast(Any, types.ModuleType("ai_trading.core.runtime"))
    stub_runtime.build_runtime = lambda _cfg: runtime_obj
    stub_runtime.enhance_runtime_with_context = lambda runtime, _ctx: runtime
    monkeypatch.setitem(sys.modules, "ai_trading.core.runtime", stub_runtime)
    monkeypatch.setattr(
        main,
        "_resolve_cached_context",
        lambda _cfg, state_cls, runtime_builder: (
            state_cls(),
            runtime_builder(_cfg),
            "test-hash",
        ),
    )

    main.run_cycle()

    latest = broker_status_updates[-1]
    assert latest["connected"] is False
    assert latest["fresh"] is False
    assert latest["status"] == "degraded"
    assert latest["open_orders_count"] == 1
    assert latest["positions_count"] == 1
    assert latest["failed_components"] == ("open_orders",)


def test_run_cycle_calls_market_close_helper_when_closed(monkeypatch):
    """run_cycle should call market-close helper before returning on closed sessions."""

    monkeypatch.setattr(main, "_is_market_open_base", lambda: False)
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "0")
    monkeypatch.setenv("EXECUTION_MODE", "sim")
    calls = {"count": 0}
    monkeypatch.setattr(
        main,
        "_maybe_trigger_market_close_training",
        lambda *_args, **_kwargs: calls.__setitem__("count", calls["count"] + 1),
    )

    main.run_cycle()

    assert calls["count"] == 1


def test_market_close_training_triggers_once_per_day(monkeypatch):
    """Market-close training helper should run only once per New York date."""

    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", "0")
    monkeypatch.setattr(
        main,
        "_LAST_MARKET_CLOSE_TRAINING_DATE",
        None,
        raising=False,
    )
    calls = {"count": 0}
    monkeypatch.setattr(
        main,
        "_invoke_market_close_training",
        lambda: calls.__setitem__("count", calls["count"] + 1),
    )
    now_est = datetime(2026, 1, 6, 16, 5, tzinfo=ZoneInfo("America/New_York"))

    main._maybe_trigger_market_close_training(now_est)
    main._maybe_trigger_market_close_training(now_est)

    assert calls["count"] == 1


def test_market_close_training_triggers_overnight_catchup_once_per_session(monkeypatch):
    """Overnight catch-up should map to the previous business session key."""

    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_CATCHUP_ENABLED", "1")
    monkeypatch.setattr(
        main,
        "_LAST_MARKET_CLOSE_TRAINING_DATE",
        None,
        raising=False,
    )
    calls = {"count": 0}
    monkeypatch.setattr(
        main,
        "_invoke_market_close_training",
        lambda: calls.__setitem__("count", calls["count"] + 1),
    )
    now_est = datetime(2026, 1, 7, 0, 10, tzinfo=ZoneInfo("America/New_York"))

    main._maybe_trigger_market_close_training(now_est)
    main._maybe_trigger_market_close_training(now_est)

    assert calls["count"] == 1
    assert main._LAST_MARKET_CLOSE_TRAINING_DATE == "2026-01-06"


def test_market_close_training_skips_when_stop_requested_before_claim(monkeypatch):
    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", "0")
    monkeypatch.setattr(main, "should_stop", lambda: True)
    calls = {"claim": 0, "invoke": 0}
    def _claim(*_args, **_kwargs) -> bool:
        calls["claim"] += 1
        return True

    def _invoke() -> None:
        calls["invoke"] += 1

    monkeypatch.setattr(
        main,
        "_claim_market_close_training",
        _claim,
    )
    monkeypatch.setattr(
        main,
        "_invoke_market_close_training",
        _invoke,
    )
    now_est = datetime(2026, 1, 6, 16, 5, tzinfo=ZoneInfo("America/New_York"))

    main._maybe_trigger_market_close_training(now_est)

    assert calls["claim"] == 0
    assert calls["invoke"] == 0


def test_market_close_training_releases_claim_when_stop_requested_after_claim(monkeypatch):
    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", "0")
    stop_checks = {"count": 0}

    def _should_stop() -> bool:
        stop_checks["count"] += 1
        return stop_checks["count"] >= 2

    released: list[str] = []
    invoked = {"count": 0}
    monkeypatch.setattr(main, "should_stop", _should_stop)
    monkeypatch.setattr(main, "_claim_market_close_training", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(main, "_release_market_close_training", lambda date_key: released.append(date_key))
    monkeypatch.setattr(
        main,
        "_invoke_market_close_training",
        lambda: invoked.__setitem__("count", invoked["count"] + 1),
    )
    now_est = datetime(2026, 1, 6, 16, 5, tzinfo=ZoneInfo("America/New_York"))

    main._maybe_trigger_market_close_training(now_est)

    assert invoked["count"] == 0
    assert released == ["2026-01-06"]


def test_market_close_training_skips_overnight_when_catchup_disabled(monkeypatch):
    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_AFTER_HOURS_TRAINING_CATCHUP_ENABLED", "0")
    monkeypatch.setattr(
        main,
        "_LAST_MARKET_CLOSE_TRAINING_DATE",
        None,
        raising=False,
    )
    calls = {"count": 0}
    monkeypatch.setattr(
        main,
        "_invoke_market_close_training",
        lambda: calls.__setitem__("count", calls["count"] + 1),
    )
    now_est = datetime(2026, 1, 7, 0, 10, tzinfo=ZoneInfo("America/New_York"))

    main._maybe_trigger_market_close_training(now_est)

    assert calls["count"] == 0


def test_run_cycle_aborts_on_alpaca_auth_failure(monkeypatch, caplog):
    sys.modules.pop("ai_trading.core.bot_engine", None)
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "1")
    monkeypatch.setattr(main, "_is_market_open_base", lambda: True)

    import ai_trading.alpaca_api as alpaca_api

    monkeypatch.setattr(alpaca_api, "_ALPACA_SERVICE_AVAILABLE", True)

    def raise_auth(*_a, **_k):
        monkeypatch.setattr(alpaca_api, "_ALPACA_SERVICE_AVAILABLE", False)
        raise AlpacaAuthenticationError("Unauthorized")

    monkeypatch.setattr(alpaca_api, "alpaca_get", raise_auth)

    with caplog.at_level("CRITICAL"):
        main.run_cycle()

    assert "ALPACA_AUTH_PREFLIGHT_FAILED" in caplog.text
    assert "ai_trading.core.bot_engine" not in sys.modules
    assert not is_alpaca_service_available()


def test_run_cycle_retries_transient_preflight_after_backoff(monkeypatch, caplog):
    import ai_trading.alpaca_api as alpaca_api

    clock = {"value": 100.0}
    calls = {"count": 0}
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "1")
    monkeypatch.setenv("AI_TRADING_ALPACA_PREFLIGHT_RETRY_BASE_SEC", "5")
    monkeypatch.setenv("AI_TRADING_ALPACA_PREFLIGHT_RETRY_MAX_SEC", "30")
    monkeypatch.setattr(main, "_is_market_open_base", lambda: True)
    monkeypatch.setattr(main, "alpaca_credential_status", lambda: (True, True))
    monkeypatch.setattr(alpaca_api, "monotonic_time", lambda: clock["value"])
    alpaca_api._set_alpaca_service_available(True)

    def raise_timeout(*_args, **_kwargs):
        calls["count"] += 1
        raise TimeoutError("account preflight timed out")

    monkeypatch.setattr(alpaca_api, "alpaca_get", raise_timeout)

    with caplog.at_level("WARNING"):
        main.run_cycle()
        main.run_cycle()
        clock["value"] = 105.0
        main.run_cycle()

    status = alpaca_api.get_alpaca_service_status()
    assert calls["count"] == 2
    assert status["failure_kind"] == "transient"
    assert status["consecutive_failures"] == 2
    assert "ALPACA_PREFLIGHT_TRANSIENT_FAILURE" in caplog.text
    assert "ALPACA_PREFLIGHT_BACKOFF" in caplog.text
    alpaca_api._set_alpaca_service_available(True)
