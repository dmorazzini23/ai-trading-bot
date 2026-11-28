"""The callerless sentiment, volatility, entry and legacy ``main`` code stays removed.

Live neighbours that share names or state with the removed code are pinned
here as well, so the cleanup cannot drift into live behaviour.
"""

from __future__ import annotations

from ai_trading.core import bot_engine, execution_flow, startup_runtime


def test_callerless_bot_engine_names_are_gone() -> None:
    for name in (
        "fetch_sentiment",
        "_legacy_sentiment_session_fallback",
        "_sync_legacy_sentiment_state",
        "_cache_sentiment_score",
        "_SENTIMENT_CACHE",
        "_SENTIMENT_FAILURES",
        "_SENTIMENT_CALL_TIMES",
        "SENTIMENT_SUCCESS_TTL_SEC",
        "SENTIMENT_MAX_RETRIES",
        "SENTIMENT_MAX_CALLS_PER_MIN",
        "SENTIMENT_API_KEY",
        "SENTIMENT_API_URL",
        "sentiment_lock",
        "is_high_vol_regime",
        "is_high_vol_thr_spy",
        "_VOL_STATS",
        "vol_lock",
        "ATR_LENGTH",
        "execute_entry",
        "get_take_profit_factor",
        "scaled_atr_stop",
        "SLICE_THRESHOLD",
        "regime_model",
        "REGIME_MODEL_PATH",
        "main",
        "adaptive_risk_scaling",
    ):
        assert not hasattr(bot_engine, name), name
        assert name not in bot_engine.__all__, name


def test_callerless_execution_and_startup_helpers_are_gone() -> None:
    assert not hasattr(execution_flow, "execute_entry")
    for name in (
        "configure_main_runtime_jobs",
        "run_main_startup_runtime",
        "initial_rebalance_runtime",
        "schedule_run_all_trades_runtime",
        "_run_trade_updates_stream",
    ):
        assert not hasattr(startup_runtime, name), name


def test_live_neighbours_remain() -> None:
    # ai_trading.main starts the shadow trade-updates stream through this helper.
    assert startup_runtime.__all__ == ["start_shadow_trade_updates_stream_thread"]
    assert callable(startup_runtime.start_shadow_trade_updates_stream_thread)
    # ai_trading.main calls these directly.
    for name in ("run_all_trades_worker", "on_market_close"):
        assert callable(getattr(bot_engine, name)), name
