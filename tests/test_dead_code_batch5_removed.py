"""The callerless bot_engine job, server and optimizer helpers stay removed."""

from __future__ import annotations

from ai_trading.core import bot_engine


def test_callerless_bot_engine_helpers_are_gone() -> None:
    for name in (
        "update_bot_mode",
        "_adaptive_mode_switch_enabled",
        "_average_reward",
        "check_disaster_halt",
        "daily_summary",
        "daily_reset",
        "run_meta_learning_weight_optimizer",
        "run_bayesian_meta_learning_optimizer",
        "start_metrics_server",
        "start_healthcheck",
        "init_runtime_config",
        "validate_open_orders",
        "_emit_periodic_metrics",
        "_update_risk_engine_exposure",
        "_get_runtime_context_or_none",
        "in_trading_hours",
        "is_holiday",
        "META_MODEL_PATH",
    ):
        assert not hasattr(bot_engine, name), name


def test_live_neighbours_remain() -> None:
    # ai_trading.main reads this by name through getattr.
    assert callable(bot_engine._current_drawdown)
