"""Persistent OMS ledger for idempotent client order IDs."""
from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

from ai_trading.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LedgerEntry:
    """One ledger row.

    ``qty`` and ``limit_price`` describe the order as sent to the broker
    (``None`` when unknown or, for ``limit_price``, when no limit was sent).
    ``requested_qty`` is the quantity asked for before any submit-time clamp.
    ``limit_price_source`` says where ``limit_price`` came from:
    ``"broker_order"`` (the broker's record of the sent order) or ``"intent"``
    (the limit the submit path was told to send). Rows written before
    2026-11-30 lack both keys; their ``limit_price`` is the decision bar
    close (or the urgent-exit limit) and their ``qty`` may be pre-clamp.
    """

    client_order_id: str
    symbol: str
    bar_ts: str
    qty: float | None
    side: str
    limit_price: float | None
    ts: str
    broker_order_id: str | None = None
    status: str | None = None
    requested_qty: float | None = None
    limit_price_source: str | None = None


class OrderLedger:
    """Append-only JSONL ledger for client order idempotency."""

    def __init__(self, path: str, lookback_hours: float = 24.0) -> None:
        self._path = Path(path)
        self._lock = Lock()
        self._seen: set[str] = set()
        self._load_recent(lookback_hours)

    def _load_recent(self, lookback_hours: float) -> None:
        if not self._path.exists():
            return
        cutoff = datetime.now(UTC) - timedelta(hours=max(0.0, float(lookback_hours)))
        try:
            with self._path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    client_order_id = entry.get("client_order_id")
                    ts_raw = entry.get("ts")
                    if not client_order_id or not ts_raw:
                        continue
                    try:
                        ts = datetime.fromisoformat(str(ts_raw))
                    except ValueError:
                        continue
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC)
                    if ts < cutoff:
                        continue
                    self._seen.add(str(client_order_id))
        except FileNotFoundError:
            return
        except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
            logger.warning("LEDGER_LOAD_FAILED", extra={"error": str(exc)})

    def seen_client_order_id(self, client_order_id: str) -> bool:
        return client_order_id in self._seen

    def record(self, entry: LedgerEntry) -> None:
        payload = {
            "client_order_id": entry.client_order_id,
            "symbol": entry.symbol,
            "bar_ts": entry.bar_ts,
            "qty": entry.qty,
            "side": entry.side,
            "limit_price": entry.limit_price,
            "ts": entry.ts,
            "broker_order_id": entry.broker_order_id,
            "status": entry.status,
            "requested_qty": entry.requested_qty,
            "limit_price_source": entry.limit_price_source,
        }
        with self._lock:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, sort_keys=True))
                    fh.write("\n")
            except OSError as exc:
                logger.warning(
                    "LEDGER_RECORD_FAILED",
                    extra={"path": str(self._path), "error": str(exc)},
                )
                return
            self._seen.add(entry.client_order_id)


def deterministic_client_order_id(
    *,
    salt: str,
    symbol: str,
    bar_ts: str,
    side: str,
    qty: float,
    limit_price: float | None,
    length: int = 16,
) -> str:
    price_bucket = 0 if limit_price is None else int(round(float(limit_price) * 100))
    payload = f"{salt}|{symbol}|{bar_ts}|{side}|{abs(qty)}|{price_bucket}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
