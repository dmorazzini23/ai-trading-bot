"""Per-attempt validation of the approved passive paper limit's pricing evidence."""

from __future__ import annotations

from concurrent.futures import Future
from copy import copy
from dataclasses import dataclass, field
from datetime import UTC, datetime
import math
from threading import BoundedSemaphore, Thread
import time
from typing import Any, Callable, Mapping


_lookup_slot = BoundedSemaphore(1)


def single_attempt_submit(client: Any) -> Callable[..., Any]:
    """Keep retry ownership in the engine so each attempt checks expiry."""
    from alpaca.trading.client import TradingClient

    submit: Callable[..., Any] = client.submit_order
    owner = getattr(submit, "__self__", None)
    if isinstance(owner, TradingClient):
        sender = copy(owner)
        sender._retry = 0
        return sender.submit_order
    return submit


def latest_quote(client: Any, symbol: str) -> Any:
    """Bound the caller's wait and allow at most one outstanding read."""
    from alpaca.common.exceptions import APIError
    from alpaca.data.requests import StockLatestQuoteRequest
    from requests import Session  # type: ignore[import-untyped]

    result: Future[Any] = Future()

    class QuoteSession(Session):
        def request(self, *args: Any, **kwargs: Any) -> Any:
            kwargs.update(timeout=(0.3, 0.5), allow_redirects=False)
            return super().request(*args, **kwargs)

    def read() -> None:
        try:
            with QuoteSession() as session:
                # The bot adapter delegates this method to the actual SDK owner.
                owner = getattr(client.get_stock_latest_quote, "__self__", client)
                reader = copy(owner)
                if reader is owner:
                    raise RuntimeError("cannot isolate quote client")
                reader._session = session
                reader._retry = 0
                request = StockLatestQuoteRequest(symbol_or_symbols=[symbol])
                quote = reader.get_stock_latest_quote(request)[symbol]
        except (APIError, OSError, RuntimeError, AttributeError, LookupError, ValueError, TypeError):
            result.set_exception(RuntimeError("quote unavailable"))
        else:
            result.set_result(quote)
        finally:
            _lookup_slot.release()

    worker = Thread(target=read, daemon=True, name="passive-quote")
    if not _lookup_slot.acquire(blocking=False):
        raise RuntimeError("quote lookup busy")
    try:
        worker.start()
    except RuntimeError:
        _lookup_slot.release()
        raise
    return result.result(timeout=1.0)


def quote_time(value: Any) -> datetime | None:
    """Only timezone-aware evidence identifies an actual instant."""
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.strip())
        if not isinstance(value, datetime) or value.utcoffset() is None:
            return None
        instant = value.astimezone(UTC)
        return instant if math.isfinite(instant.timestamp()) else None
    except (ValueError, OverflowError, OSError, TypeError):
        return None


def _book(quote: Mapping[str, Any]) -> tuple[float, float] | None:
    try:
        bid, ask = float(quote["bid"]), float(quote["ask"])
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if not 0 < bid < ask or not math.isfinite(ask):
        return None
    details = quote.get("details")
    if isinstance(details, Mapping) and details.get("synthetic"):
        return None
    if quote.get("synthetic") or quote.get("provider", quote.get("source")) not in (
        "broker_nbbo", "alpaca",
    ):
        return None
    return bid, ask


@dataclass
class PassiveQuoteCheck:
    """One refresh budget per logical order, including broker retries."""

    symbol: str
    bid: float
    ask: float
    timestamp: datetime
    max_age_ms: float
    started: float
    refreshed: bool = False
    retrieval_ms: float = 0.0
    send_age_ms: float | None = None
    stages_ms: dict[str, float] = field(default_factory=dict)
    refresh_age_ms: float | None = None
    baseline: tuple[dict[str, float], float | None] | None = None
    baseline_started: float | None = None
    needs_baseline: bool = False

    def mark(self, stage: str, started: float) -> None:
        self.stages_ms[stage] = (time.monotonic() - started) * 1000

    @classmethod
    def from_quote(
        cls, symbol: str, quote: Mapping[str, Any], max_age_ms: float
    ) -> PassiveQuoteCheck | None:
        if not isinstance(quote, Mapping):
            return None
        try:
            max_age_ms = min(max_age_ms, float(quote.get("approved_max_age_ms", max_age_ms)))
        except (TypeError, ValueError, OverflowError):
            return None
        book = _book(quote)
        stamp = quote_time(quote.get("ts") or quote.get("timestamp") or quote.get("t"))
        if (book is None or stamp is None or not math.isfinite(max_age_ms)
                or max_age_ms < 0 or quote.get("symbol", symbol) != symbol):
            return None
        return cls(symbol, *book, stamp, max_age_ms, time.monotonic())

    def age_ms(self) -> float:
        return (datetime.now(UTC) - self.timestamp).total_seconds() * 1000

    def timing(self, reason: str | None) -> dict[str, Any]:
        return {
            "symbol": self.symbol, "refreshed": self.refreshed,
            "refresh_ms": self.retrieval_ms, "age_ms": self.age_ms(),
            "processing_ms": (time.monotonic() - self.started) * 1000 - self.retrieval_ms,
            "reason": reason,
            "max_age_ms": self.max_age_ms,
            "refresh_age_ms": self.refresh_age_ms,
            "stages_ms": dict(self.stages_ms),
        }

    def validate(self, fetch: Callable[[], Mapping[str, Any]]) -> str | None:
        age = self.age_ms()
        if age < 0:
            return "future_quote"
        if age <= self.max_age_ms:
            return None
        if self.refreshed:
            return "refresh_expired"
        self.refreshed = True
        start = time.monotonic()
        try:
            replacement = fetch()
        except (OSError, RuntimeError, AttributeError, LookupError, ValueError, TypeError):
            # A failed SDK lookup must never authorize sending the old limit.
            return "refresh_failed"
        finally:
            self.retrieval_ms = (time.monotonic() - start) * 1000
        fresh = self.from_quote(self.symbol, replacement, self.max_age_ms)
        if fresh is None or fresh.timestamp <= self.timestamp:
            return "invalid_refresh"
        self.refresh_age_ms = fresh.age_ms()
        if (fresh.bid, fresh.ask) != (self.bid, self.ask):
            return "book_changed"
        if not 0 <= fresh.age_ms() <= self.max_age_ms:
            return "refresh_stale"
        self.timestamp = fresh.timestamp
        return None
