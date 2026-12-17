"""Report-only paper accounting. Never replace inventory or inputs to risk controls."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ai_trading.analytics.fee_schedule import is_broker_verified_fee
from ai_trading.analytics.portfolio_history import fill_event_from_row, same_day_round_trips
from ai_trading.utils.market_calendar import session_info

_ET = ZoneInfo("America/New_York")
_WINDOW = timedelta(minutes=15)
Row = dict[str, Any]


def _timestamp(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError("Missing time zone")
    return parsed.astimezone(UTC)


def _rows(path: Path) -> Iterable[Row]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Invalid evidence row")
            yield row


def _flat(row: Row, account: str) -> bool:
    return (
        row.get("account_id") == account
        and row.get("trading_mode") == "paper"
        and row.get("identity_verified") is True
        and row.get("positions_complete") is True
        and row.get("positions_read_verified") is True
        and row.get("source") == "broker_sync"
        and row.get("invalid_positions") == 0
        and row.get("positions") == {}
    )


def paper_session_accounting(
    *,
    fills: Path,
    boundaries: Path,
    history: Iterable[Row],
    broker_account: str | None,
    only_day: str | None = None,
    expected_account_hash: str | None = None,
) -> tuple[dict[str, Row], dict[str, str]]:
    """Match paper sessions independently, requiring explicit evidence at both ends.

    Missing, ambiguous and overnight sessions never imply a zero opening inventory.
    The historical inventory and cost model stay available for reconciliation.
    """
    if fills.suffix != ".jsonl" or not boundaries.is_file():
        return {}, {"source": "session_evidence_unavailable"}
    grouped: dict[date, list[tuple[datetime, Row]]] = defaultdict(list)
    snapshots: dict[date, list[tuple[datetime, Row]]] = defaultdict(list)
    try:
        for row in _rows(fills):
            ts = _timestamp(row.get("ts"))
            day = ts.astimezone(_ET).date()
            if only_day is None or day.isoformat() == only_day:
                grouped[day].append((ts, row))
        for row in _rows(boundaries):
            ts = _timestamp(row.get("timestamp"))
            day = ts.astimezone(_ET).date()
            if day in grouped:
                snapshots[day].append((ts, row))
    except (OSError, ValueError, OverflowError):
        return {}, {"source": "unreadable_session_evidence"}

    # Match the unscoped execution ledger, including exact fractional amounts.
    # Trade-history qty can be a rounded compatibility field.
    ledger: dict[date, list[Row]] = defaultdict(list)
    for row in history:
        try:
            day = _timestamp(row.get("ts") or row.get("entry_time")).astimezone(_ET).date()
        except (ValueError, OverflowError):
            if row.get("trading_mode") == "paper":
                return {}, {"source": "invalid_history_timestamp"}
            continue
        if only_day == day.isoformat() and day not in grouped:
            return {}, {only_day: "history_without_fills"}
        if day in grouped:
            ledger[day].append(row)

    reports: dict[str, Row] = {}
    skipped: dict[str, str] = {}
    for day, rows in grouped.items():
        key = day.isoformat()
        if not snapshots[day]:
            skipped[key] = "missing_boundaries"
            continue
        try:
            session = session_info(day)
        except ValueError:
            skipped[key] = "unknown_session"
            continue
        start, end = session.start_utc, session.end_utc
        rows.sort(key=lambda pair: pair[0])
        account = rows[0][1].get("account_id")
        if (
            not isinstance(account, str)
            or not account.strip()
            or (broker_account and account != broker_account)
            or (expected_account_hash and hashlib.sha256(account.encode()).hexdigest() != expected_account_hash)
            or any(
                r.get("account_id") != account
                or r.get("trading_mode") != "paper"
                or r.get("promotion_eligible") is False
                or r.get("fill_based_evidence") is False
                for _, r in rows
            )
        ):
            skipped[key] = "ambiguous_account"
            continue
        opening = [(t, r) for t, r in snapshots[day] if start - _WINDOW <= t <= start]
        closing = [(t, r) for t, r in snapshots[day] if end <= t <= end + _WINDOW]
        if opening and not closing and all(_flat(r, account) for _, r in opening):
            skipped[key] = "awaiting_close_observation"
            continue
        if (
            not opening
            or not closing
            or not all(_flat(r, account) for _, r in opening + closing)
            or rows[0][0] < start
            or rows[-1][0] > end
            or max(t for t, _ in opening) >= rows[0][0]
            or min(t for t, _ in closing) <= rows[-1][0]
        ):
            skipped[key] = "flat_boundaries_unproven"
            continue
        if any(
            isinstance(r.get(k), bool) or (k in r and r[k] == 0)
            for _, r in rows
            for k in ("fill_qty", "fill_price", "qty", "price")
        ):
            skipped[key] = "invalid_fill"
            continue
        parsed = [fill_event_from_row(r) for _, r in rows]
        events = [item[1] for item in parsed if item is not None]
        if len(events) != len(rows) or not all(
            math.isfinite(e["qty"]) and math.isfinite(e["price"]) for e in events
        ):
            skipped[key] = "invalid_fill"
            continue
        economics = [(e["symbol"], e["side"], e["qty"], e["price"]) for e in events]
        fill_ids = [r.get("fill_id") for _, r in rows]
        if any(not isinstance(i, str) or not i.strip() for i in fill_ids) or len(
            set(fill_ids)
        ) != len(fill_ids):
            skipped[key] = "missing_or_duplicate_fill_id"
            continue
        if len(ledger[day]) != len(rows) or any(
            r.get("account_id") != account
            or r.get("trading_mode") != "paper"
            or not isinstance(r.get("fill_id"), str)
            or r.get("promotion_eligible") is False
            or r.get("fill_based_evidence") is False
            for r in ledger[day]
        ):
            skipped[key] = "history_identity_unverified"
            continue
        historical = [fill_event_from_row(r) for r in ledger[day]]
        if any(item is None for item in historical) or Counter(
            (
                r["fill_id"],
                item[0],
                item[1]["symbol"],
                item[1]["side"],
                item[1]["qty"],
                item[1]["price"],
            )
            for r, item in zip(ledger[day], historical, strict=True)
            if item is not None
        ) != Counter(
            (r["fill_id"], ts, *econ) for (ts, r), econ in zip(rows, economics, strict=True)
        ):
            skipped[key] = "trade_history_disagrees"
            continue
        totals = same_day_round_trips(events)
        balances: dict[str, Decimal] = defaultdict(Decimal)
        for symbol, side, qty, _price in economics:
            balances[symbol] += Decimal(str(qty)) * (1 if side == "buy" else -1)
        if totals["open_qty_by_symbol"] or any(balances.values()):
            skipped[key] = "unmatched_fills"
            continue
        # Execution prices already include slippage. Only independently documented
        # per-fill fees reduce cash P&L. Missing fees are never treated as zero.
        gross = sum(
            (
                Decimal(str(q)) * Decimal(str(p)) * (1 if side == "sell" else -1)
                for _, side, q, p in economics
            ),
            Decimal(0),
        )
        fees = (
            sum((Decimal(str(r["fee_amount"])) for _, r in rows), Decimal(0))
            if all(is_broker_verified_fee(r) for _, r in rows)
            else None
        )
        canonical = sorted(
            (ts.isoformat(), *event) for (ts, _), event in zip(rows, economics, strict=True)
        )
        reports[key] = {
            "basis": "verified_flat_open",
            "positions_flat": True,
            "close_observed_at": min(t for t, _ in closing).isoformat(),
            "last_fill_at": rows[-1][0].isoformat(),
            "fill_count": len(rows),
            "fill_digest": hashlib.sha256(
                json.dumps(canonical, separators=(",", ":")).encode()
            ).hexdigest(),
            "closed_trades": totals["closed_trades"],
            "gross_pnl": float(gross),
            "fee_cost": float(fees) if fees is not None else None,
            "net_pnl": float(gross - fees) if fees is not None else None,
        }
    return reports, skipped
