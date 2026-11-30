"""The callerless bot_engine order, halt, readiness, calendar and constant helpers stay removed."""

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


def test_callerless_bot_engine_constants_are_gone() -> None:
    for name in (
        "prepare_indicators_simple",
        "_MAX_PRICE_DEVIATION",
        "_TRANSIENT_FALLBACK_REASONS",
        "get_sec_headlines",
        "init_alpaca_clients",
        "finnhub_breaker",
        "data_breaker",
        "PACIFIC",
        "RF_MIN_SAMPLES_LEAF",
        "RF_MAX_DEPTH",
        "RF_ESTIMATORS",
        "ORDER_TYPE",
        "SECONDARY_TRAIL_FACTOR",
        "INACTIVE_FEATURES_FILE",
        "FEATURE_PERF_FILE",
        "_finbert_model",
        "_finbert_tokenizer",
        "RUN_HEALTH",
        "finnhub_client",
        "_FULL_DATETIME_RANGE",
        "_CACHE_CYCLE_FALLBACK_FEED_CANONICAL",
        "_TERMINAL_FALLBACK_PRICE_SOURCES",
        "_FEATURE_CACHE_LIMIT",
        "_finbert_logged",
        "_PENDING_ORDER_ERROR_SEC_DEFAULT",
        "_PENDING_ORDER_WARN_SEC_DEFAULT",
    ):
        assert not hasattr(bot_engine, name), name
