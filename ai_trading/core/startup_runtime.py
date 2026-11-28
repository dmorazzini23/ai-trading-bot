"""Shadow-mode trade-updates stream thread started by ``ai_trading.main``."""

from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

import asyncio
from threading import Thread
from typing import Any


def _run_shadow_trade_updates_stream(running: Any) -> None:
    from ai_trading.alpaca_api import start_trade_updates_stream
    from ai_trading.logging import get_logger

    try:
        asyncio.run(start_trade_updates_stream(running=running))
    except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
        get_logger(__name__).warning(
            "TRADE_UPDATES_STREAM_FAILED",
            extra={"error_type": exc.__class__.__name__, "detail": str(exc)},
        )


def start_shadow_trade_updates_stream_thread(running: Any) -> Thread | None:
    """Start the shadow trade-updates stream in a daemon thread.

    Shadow mode records broker-pushed updates to their own artifact only, so
    a failure here never changes service status.  Clearing ``running``
    (``threading.Event``) stops the stream.
    """

    from ai_trading.telemetry.trade_updates_stream import trade_updates_stream_enabled

    if not trade_updates_stream_enabled():
        return None
    thread = Thread(
        target=_run_shadow_trade_updates_stream,
        args=(running,),
        name="trade-updates-stream",
        daemon=True,
    )
    thread.start()
    return thread


__all__ = [
    "start_shadow_trade_updates_stream_thread",
]
