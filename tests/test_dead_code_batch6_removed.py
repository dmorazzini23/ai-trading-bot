"""The callerless bot_engine order, halt, readiness and calendar helpers stay removed."""

from __future__ import annotations

from ai_trading.core import bot_engine


def test_callerless_bot_engine_helpers_are_gone() -> None:
    for name in (
        "pov_submit",
        "vwap_pegged_submit",
        "SliceConfig",
        "DEFAULT_SLICE_CFG",
        "audit_positions",
        "_position_audit_remediation_enabled",
        "set_halt_flag",
        "is_runtime_ready",
        "_is_market_open_now",
        "_load_mcal",
        "get_market_schedule",
        "get_market_calendar",
        "_MARKET_SCHEDULE",
        "NY",
        "SIGNAL_WEIGHTS_FILE",
    ):
        assert not hasattr(bot_engine, name), name


def test_live_neighbours_remain() -> None:
    # The halt flag is still read each cycle, and the parsed local positions
    # still feed the trade-log tests.
    assert callable(bot_engine.check_halt_flag)
    assert callable(bot_engine._parse_local_positions)
