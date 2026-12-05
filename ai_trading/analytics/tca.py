"""Transaction Cost Analysis (TCA) primitives."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from ai_trading.logging import get_logger

logger = get_logger(__name__)


def _safe_float(value: Any) -> float | None:
    """Return ``value`` as float when possible."""

    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _explicit_utc_datetime(value: Any) -> datetime | None:
    """Require an actual offset for retrospective causal recovery evidence."""
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def _coerce_utc_datetime(value: Any) -> datetime | None:
    """Parse datetimes from runtime payloads into UTC."""

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _collect_row_identifiers(row: Mapping[str, Any]) -> set[str]:
    """Return normalized identifier tokens from a runtime record."""

    tokens: set[str] = set()
    for key in (
        "client_order_id",
        "order_id",
        "broker_order_id",
        "alpaca_order_id",
        "fill_id",
        "execution_id",
        "id",
    ):
        value = row.get(key)
        if value in (None, ""):
            continue
        token = str(value).strip()
        if token:
            tokens.add(token)
    return tokens


def _reprice_chain_root(
    client_order_id: Any,
    explicit_root: Any,
    reprice_root_of: Callable[[str], str | None] | None,
) -> str | None:
    """Return the reprice chain root of a fill from a child order, else ``None``.

    A passive reprice child (client id ``<root>-prN``) belongs to the order
    whose client id is the root. The fill's explicit root key wins; otherwise
    *reprice_root_of* (``passive_reprice_root_client_order_id``) parses the
    child id. A root equal to the fill's own client id is not a child.
    """

    client_token = str(client_order_id or "").strip()
    root = str(explicit_root or "").strip()
    if not root and client_token and reprice_root_of is not None:
        root = str(reprice_root_of(client_token) or "").strip()
    if not root or root == client_token:
        return None
    return root


def _reprice_generation(client_order_id: Any, root: str | None) -> int | None:
    """Return N for a fill from the reprice child ``<root>-prN``, else ``None``."""

    if root is None:
        return None
    prefix = f"{root}-pr"
    token = str(client_order_id or "").strip()
    if not token.startswith(prefix):
        return None
    suffix = token[len(prefix):]
    if not (suffix.isascii() and suffix.isdigit()) or int(suffix) < 1:
        return None
    return int(suffix)


def _filled_reprice_child_fields(
    fill_row: Mapping[str, Any] | None,
    *,
    side: Any,
    fill_price: float,
    fill_ts: datetime | None,
) -> dict[str, Any]:
    """Return the filling reprice child's own send facts for a root's TCA row.

    *fill_row* is the child's fill record. Its ``paper_sampling_child_*``
    keys come from the child's pending entry, written when the child was sent:
    the engine clock read just before the broker submit call, the limit sent
    and the quote that limit was priced from. Each output field is written
    only when its input is present, so a row without them stays as before.
    """

    if not isinstance(fill_row, Mapping):
        return {}
    fields: dict[str, Any] = {}
    child_submit_ts = _coerce_utc_datetime(fill_row.get("paper_sampling_child_submit_ts"))
    if child_submit_ts is not None:
        fields["filled_by_submit_ts"] = child_submit_ts.isoformat()
        if fill_ts is not None:
            fields["filled_by_submit_to_fill_ms"] = fill_latency_ms(child_submit_ts, fill_ts)
    limit_price = _safe_float(fill_row.get("paper_sampling_child_limit_price"))
    if limit_price is not None and limit_price > 0.0:
        fields["filled_by_limit_price"] = float(limit_price)
    bid = _safe_float(fill_row.get("paper_sampling_child_bid"))
    ask = _safe_float(fill_row.get("paper_sampling_child_ask"))
    if bid is not None and bid > 0.0:
        fields["filled_by_bid_at_submit"] = float(bid)
    if ask is not None and ask > 0.0:
        fields["filled_by_ask_at_submit"] = float(ask)
    if bid is not None and ask is not None and 0.0 < bid <= ask:
        fields["filled_by_spread_paid_bps"] = spread_paid_bps(
            str(side or ""), (float(bid) + float(ask)) / 2.0, float(fill_price)
        )
    return fields


def _row_is_reprice_root(
    row: Mapping[str, Any], root: str | None, symbol_token: str, side_token: str
) -> bool:
    """Return whether *row* is the root order of the reprice chain *root*."""

    if root is None or str(row.get("client_order_id") or "").strip() != root:
        return False
    row_symbol = str(row.get("symbol") or "").strip().upper()
    row_side = _normalize_order_side(row.get("order_side") or row.get("side"))
    if symbol_token and row_symbol and row_symbol != symbol_token:
        return False
    if side_token and row_side and row_side != side_token:
        return False
    return True


def _normalize_order_side(side: Any) -> str:
    token = str(side or "").strip().lower().replace("-", "_").replace(" ", "_")
    if token in {"short", "sellshort", "entry_short", "open_short", "short_sell"}:
        return "sell_short"
    if token in {"buy_to_cover", "cover", "covered_buy", "short_cover", "cover_short"}:
        return "buy"
    if token in {"buy", "sell", "sell_short"}:
        return token
    return ""


@dataclass
class ExecutionBenchmark:
    """Prices and times an execution is measured against.

    ``decision_ts`` is when the decision for this order was made and
    ``submit_ts`` this order's submit time. ``submit_ts_source`` says where
    ``submit_ts`` came from: ``engine_broker_send`` (local clock read just
    before the broker submit call) or ``submit_path_entry`` (read before the
    submit path ran, also kept as ``submit_attempt_ts``). Live rows without
    it but with ``cycle_ts`` hold the submit path entry time; replay-engine
    rows never carry it and set ``submit_ts`` to the replayed event time.
    ``bar_ts`` is
    the decision bar's open time and ``cycle_ts`` the trading cycle's shared
    clock reading. ``fill_latency_ms`` is measured from ``cycle_ts`` when it is
    set, so runtime consumers of that figure keep their established basis;
    rows written before 2026-11-30 carried the cycle clock as ``submit_ts``
    and the bar open as ``decision_ts`` and have no ``cycle_ts``/``bar_ts``.
    """

    arrival_price: float
    mid_at_arrival: float | None = None
    bid_at_arrival: float | None = None
    ask_at_arrival: float | None = None
    bar_close_price: float | None = None
    decision_ts: datetime | None = None
    submit_ts: datetime | None = None
    first_fill_ts: datetime | None = None
    bar_ts: datetime | None = None
    cycle_ts: datetime | None = None
    submit_ts_source: str | None = None
    submit_attempt_ts: datetime | None = None


@dataclass
class FillSummary:
    fill_vwap: float | None
    total_qty: float
    fees: float
    status: str
    partial_fill: bool = False


def implementation_shortfall_bps(
    side: str,
    arrival_price: float | None = None,
    fill_vwap: float | None = None,
    fees: float = 0.0,
    qty: float = 0.0,
    decision_price: float | None = None,
) -> float:
    """Return implementation shortfall in bps using signed direction.

    Appendix AA canonical formula:
    IS_bps = sign * (fill_price - decision_price) / decision_price * 10_000
    """

    reference = decision_price if decision_price is not None else arrival_price
    if reference is None:
        raise ValueError("decision_price is required")
    base = float(reference)
    if fill_vwap is None:
        raise ValueError("fill_vwap is required")
    fill = float(fill_vwap)
    if base <= 0:
        return 0.0
    side_token = _normalize_order_side(side)
    sign = 1.0 if side_token == "buy" else -1.0
    is_bps = sign * (fill - base) / base * 10_000.0
    qty_abs = abs(float(qty))
    if qty_abs > 0 and fees:
        fee_bps = (float(fees) / (qty_abs * base)) * 10_000.0
        is_bps += fee_bps
    return float(is_bps)


def spread_paid_bps(side: str, mid_at_arrival: float, fill_vwap: float) -> float:
    mid = float(mid_at_arrival)
    fill = float(fill_vwap)
    if mid <= 0:
        return 0.0
    side_token = _normalize_order_side(side)
    if side_token == "buy":
        return max(0.0, (fill - mid) / mid * 10_000.0)
    return max(0.0, (mid - fill) / mid * 10_000.0)


def fill_latency_ms(submit_ts: datetime, first_fill_ts: datetime) -> int:
    submit_utc = submit_ts if submit_ts.tzinfo else submit_ts.replace(tzinfo=UTC)
    fill_utc = first_fill_ts if first_fill_ts.tzinfo else first_fill_ts.replace(tzinfo=UTC)
    return int(max(0.0, (fill_utc - submit_utc).total_seconds() * 1000.0))


def build_tca_record(
    *,
    client_order_id: str,
    symbol: str,
    side: str,
    benchmark: ExecutionBenchmark,
    fill: FillSummary,
    sleeve: str | None = None,
    regime_profile: str | None = None,
    provider: str | None = None,
    order_type: str | None = None,
    quote_proxy: bool = False,
    generated_ts: datetime | None = None,
    model_id: str | None = None,
    model_version: str | None = None,
    config_snapshot_hash: str | None = None,
    rank_reason: str | None = None,
    rank_reasons: list[str] | tuple[str, ...] | None = None,
    broker_order_id: str | None = None,
    time_in_force: str | None = None,
    session: str | None = None,
    decision_quote_age_ms: float | None = None,
    decision_spread_bps: float | None = None,
    market_regime: str | None = None,
    volatility_regime: str | None = None,
    trend_regime: str | None = None,
    execution_profile: str | None = None,
    correlation_id: str | None = None,
    decision_trace_id: str | None = None,
    source_timestamp: datetime | str | None = None,
    quote_timestamp: datetime | str | None = None,
    paper_sampling_reservation_token: str | None = None,
    evidence_type: str | None = None,
    fill_based_evidence: bool | None = None,
    promotion_eligible: bool | None = None,
) -> dict[str, Any]:
    side_token = _normalize_order_side(side) or str(side or "").strip().lower()
    arrival = float(benchmark.arrival_price)
    fill_vwap = float(fill.fill_vwap) if fill.fill_vwap is not None else arrival
    is_bps = implementation_shortfall_bps(
        side=side_token,
        arrival_price=arrival,
        fill_vwap=fill_vwap,
        fees=float(fill.fees),
        qty=float(fill.total_qty),
    )
    spread_bps = None
    if benchmark.mid_at_arrival is not None:
        spread_bps = spread_paid_bps(side_token, benchmark.mid_at_arrival, fill_vwap)

    latency = None
    latency_basis_ts = (
        benchmark.cycle_ts if benchmark.cycle_ts is not None else benchmark.submit_ts
    )
    if latency_basis_ts is not None and benchmark.first_fill_ts is not None:
        latency = fill_latency_ms(latency_basis_ts, benchmark.first_fill_ts)

    has_fill_evidence = fill.fill_vwap is not None and float(fill.total_qty) > 0.0
    benchmark_payload: dict[str, Any] = {
        "mid_at_arrival": benchmark.mid_at_arrival,
        "bid_at_arrival": benchmark.bid_at_arrival,
        "ask_at_arrival": benchmark.ask_at_arrival,
        "bar_close_price": benchmark.bar_close_price,
        "decision_ts": benchmark.decision_ts.isoformat() if benchmark.decision_ts else None,
        "submit_ts": benchmark.submit_ts.isoformat() if benchmark.submit_ts else None,
        "first_fill_ts": benchmark.first_fill_ts.isoformat() if benchmark.first_fill_ts else None,
    }
    for key, value in (
        ("bar_ts", benchmark.bar_ts),
        ("cycle_ts", benchmark.cycle_ts),
        ("submit_attempt_ts", benchmark.submit_attempt_ts),
    ):
        if value is not None:
            benchmark_payload[key] = value.isoformat()
    if benchmark.submit_ts_source:
        benchmark_payload["submit_ts_source"] = str(benchmark.submit_ts_source)
    record = {
        "ts": (generated_ts if generated_ts is not None else datetime.now(UTC)).isoformat(),
        "correlation_id": str(correlation_id or "").strip() or None,
        "decision_trace_id": str(decision_trace_id or "").strip() or None,
        "client_order_id": client_order_id,
        "order_id": broker_order_id,
        "broker_order_id": broker_order_id,
        "symbol": symbol,
        "side": side_token,
        "order_side": side_token,
        "sleeve": sleeve,
        "model_id": model_id,
        "model_version": model_version,
        "config_snapshot_hash": config_snapshot_hash,
        "rank_reason": rank_reason,
        "rank_reasons": list(rank_reasons or []),
        "regime_profile": regime_profile,
        "execution_profile": execution_profile,
        "market_regime": market_regime,
        "volatility_regime": volatility_regime,
        "trend_regime": trend_regime,
        "session": session,
        "session_regime": session,
        "provider": provider,
        "order_type": order_type,
        "time_in_force": time_in_force,
        "decision_quote_age_ms": decision_quote_age_ms,
        "quote_age_ms": decision_quote_age_ms,
        "decision_spread_bps": decision_spread_bps,
        "spread_bps": decision_spread_bps,
        "source_timestamp": (
            parsed_source.isoformat()
            if (parsed_source := _coerce_utc_datetime(source_timestamp)) is not None
            else None
        ),
        "quote_timestamp": (
            parsed_quote.isoformat()
            if (parsed_quote := _coerce_utc_datetime(quote_timestamp)) is not None
            else None
        ),
        "paper_sampling_reservation_token": (
            str(paper_sampling_reservation_token).strip()
            if paper_sampling_reservation_token not in (None, "")
            else None
        ),
        "evidence_type": str(evidence_type or "").strip()
        or ("fill_execution" if has_fill_evidence else "order_execution"),
        "fill_based_evidence": (
            bool(fill_based_evidence)
            if fill_based_evidence is not None
            else has_fill_evidence
        ),
        "promotion_eligible": (
            bool(promotion_eligible)
            if promotion_eligible is not None
            else has_fill_evidence
        ),
        "decision_price": arrival,
        "submit_price_reference": (
            float(benchmark.mid_at_arrival) if benchmark.mid_at_arrival is not None else arrival
        ),
        "fill_price": fill_vwap,
        "arrival_price": arrival,
        "fill_vwap": fill_vwap,
        "qty": float(fill.total_qty),
        "fees": float(fill.fees),
        "status": fill.status,
        "partial_fill": bool(fill.partial_fill),
        "is_bps": is_bps,
        "spread_paid_bps": spread_bps,
        "fill_latency_ms": latency,
        "quote_proxy": bool(quote_proxy),
        "benchmark": benchmark_payload,
    }
    return record


def write_tca_record(path: str, record: Mapping[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), sort_keys=True))
        handle.write("\n")
    logger.info(
        "TCA_RECORD_WRITTEN",
        extra={"path": str(dest), "client_order_id": record.get("client_order_id")},
    )


def resolve_pending_tca_from_fill(
    *,
    pending_record: Mapping[str, Any],
    fill_price: float,
    fill_qty: float,
    status: str,
    fill_ts: datetime | None = None,
    fee_amount: float | None = None,
    generated_ts: datetime | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Return a resolved TCA payload from a pending TCA record and fill details."""

    fill_price_value = _safe_float(fill_price)
    fill_qty_value = _safe_float(fill_qty)
    if fill_price_value is None or fill_price_value <= 0.0:
        raise ValueError("fill_price must be positive")
    if fill_qty_value is None or fill_qty_value <= 0.0:
        raise ValueError("fill_qty must be positive")

    benchmark_raw = pending_record.get("benchmark")
    benchmark = dict(benchmark_raw) if isinstance(benchmark_raw, Mapping) else {}
    decision_price = _safe_float(pending_record.get("decision_price"))
    if decision_price is None:
        decision_price = _safe_float(pending_record.get("arrival_price"))
    if decision_price is None:
        decision_price = _safe_float(pending_record.get("submit_price_reference"))
    if decision_price is None or decision_price <= 0.0:
        if (
            pending_record.get("evidence_type") == "operational_exit_request"
            and pending_record.get("promotion_eligible") is False
            and pending_record.get("decision_ts_basis") == "runtime_eod_flatten_trigger"
        ):
            # Resolve the observed execution without inventing an arrival
            # benchmark, verified fee total, or modeled implementation cost.
            fill_timestamp = _coerce_utc_datetime(fill_ts)
            if fill_timestamp is None:
                raise ValueError("operational_exit_fill_timestamp_missing")
            fee_value = _safe_float(fee_amount)
            resolved = dict(pending_record)
            resolved.update({
                "ts": (generated_ts or datetime.now(UTC)).isoformat(),
                "status": str(status or "filled").strip().lower(),
                "order_status": str(status or "filled").strip().lower(),
                "fill_price": float(fill_price_value), "fill_vwap": float(fill_price_value),
                "resolved_fill_price": float(fill_price_value), "resolved_fill_qty": float(fill_qty_value),
                "qty": float(fill_qty_value), "fees": abs(fee_value) if fee_value is not None else None,
                "total_fee_verified": False,
                "pending_event": False, "pending_resolved": True,
                "pending_resolved_ts": fill_timestamp.isoformat(),
                "pending_resolved_source": source,
                "fill_based_evidence": True,
                "evidence_type": "operational_exit_fill", "promotion_eligible": False,
                "decision_price": None, "arrival_price": None, "submit_price_reference": None,
                "is_bps": None, "spread_paid_bps": None, "fill_latency_ms": None,
                "partial_fill": str(status).strip().lower() == "partially_filled",
            })
            return resolved
        raise ValueError("pending_record_missing_decision_price")

    status_token = str(status or pending_record.get("status") or "filled").strip().lower() or "filled"
    side_token = _normalize_order_side(pending_record.get("side") or pending_record.get("order_side")) or "buy"
    submit_ts = _coerce_utc_datetime(benchmark.get("submit_ts"))
    # Rows from 2026-11-30 keep the cycle clock separately; older rows stored
    # it as submit_ts. Either way fill_latency_ms keeps the same basis.
    latency_basis_ts = _coerce_utc_datetime(benchmark.get("cycle_ts")) or submit_ts
    fill_timestamp = _coerce_utc_datetime(fill_ts) or datetime.now(UTC)

    fee_value = _safe_float(fee_amount)
    if fee_value is None:
        fee_value = _safe_float(pending_record.get("fees"))
    fees = abs(float(fee_value or 0.0))
    requested_qty = _safe_float(pending_record.get("qty"))
    partial_fill = status_token == "partially_filled"
    if (
        not partial_fill
        and requested_qty is not None
        and requested_qty > 0.0
        and fill_qty_value < requested_qty
    ):
        partial_fill = True

    is_bps_value = implementation_shortfall_bps(
        side=side_token,
        decision_price=float(decision_price),
        fill_vwap=float(fill_price_value),
        fees=fees,
        qty=float(fill_qty_value),
    )
    mid_at_arrival = _safe_float(benchmark.get("mid_at_arrival"))
    spread_value = (
        spread_paid_bps(side_token, float(mid_at_arrival), float(fill_price_value))
        if mid_at_arrival is not None
        else None
    )
    latency_value = (
        fill_latency_ms(latency_basis_ts, fill_timestamp)
        if latency_basis_ts is not None
        else None
    )

    output_ts = _coerce_utc_datetime(generated_ts) or fill_timestamp
    resolved = dict(pending_record)
    resolved.update(
        {
            "ts": output_ts.isoformat(),
            "status": status_token,
            "order_status": status_token,
            "decision_price": float(decision_price),
            "arrival_price": float(decision_price),
            "submit_price_reference": (
                float(mid_at_arrival) if mid_at_arrival is not None else float(decision_price)
            ),
            "fill_price": float(fill_price_value),
            "fill_vwap": float(fill_price_value),
            "resolved_fill_price": float(fill_price_value),
            "resolved_fill_qty": float(fill_qty_value),
            "qty": float(fill_qty_value),
            "fees": float(fees),
            "partial_fill": bool(partial_fill),
            "is_bps": float(is_bps_value),
            "spread_paid_bps": spread_value,
            "fill_latency_ms": latency_value,
            "pending_event": False,
            "pending_resolved": True,
            "pending_resolved_ts": fill_timestamp.isoformat(),
            "evidence_type": "fill_execution",
            "fill_based_evidence": True,
            "promotion_eligible": True,
        }
    )
    if source not in (None, ""):
        resolved["pending_resolved_source"] = str(source)

    benchmark["first_fill_ts"] = fill_timestamp.isoformat()
    if submit_ts is not None:
        benchmark["submit_ts"] = submit_ts.isoformat()
    resolved["benchmark"] = benchmark
    return resolved


def reconcile_pending_tca_with_fill(
    path: str,
    *,
    client_order_id: str | None,
    order_id: str | None = None,
    fallback_identifiers: list[str] | tuple[str, ...] | set[str] | None = None,
    symbol: str | None = None,
    side: str | None = None,
    fill_price: float,
    fill_qty: float,
    status: str,
    fill_ts: datetime | None = None,
    fee_amount: float | None = None,
    source: str | None = None,
    correlation_id: str | None = None,
    account_id: str | None = None,
    trading_mode: str | None = None,
    fee_provenance: Mapping[str, Any] | None = None,
    root_client_order_id: str | None = None,
    reprice_root_of: Callable[[str], str | None] | None = None,
    fill_row: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Append a resolved TCA row for a previously pending TCA order when available.

    A fill resolves a pending row only through order identity (client order
    id, broker order id or another native order/fill id). A matching symbol,
    side, size or correlation id alone is never identity: it can belong to a
    different order, so such a fill leaves the pending row untouched.

    A passive reprice child writes no TCA row of its own; its fill resolves
    the root order's row when the chain root (``root_client_order_id``, or
    the child id parsed by ``reprice_root_of``) equals that row's client
    order id and symbol and side agree. The resolved row keeps the root's
    ids and records the filling child under ``filled_by_client_order_id`` /
    ``filled_by_order_id``, its re-post count N (child ``<root>-prN``) as
    ``passive_reprice_count`` and, from the child's fill record *fill_row*
    when it carries them, the child's own broker send time, limit and quote
    (``filled_by_submit_ts``, ``filled_by_limit_price``,
    ``filled_by_bid_at_submit`` / ``filled_by_ask_at_submit``) with
    ``filled_by_submit_to_fill_ms`` and ``filled_by_spread_paid_bps``
    measured from them. The row's own benchmark, ``is_bps``,
    ``spread_paid_bps`` and ``fill_latency_ms`` stay the chain root's: its
    decision quote, first broker send and cycle clock.

    ``fee_provenance`` carries declared-schedule labels (``fee_source``,
    ``fee_basis``, ``fee_schedule_hash`` ...) so a declared fee is never read
    downstream as an unlabeled or broker-verified fee.
    """

    identifiers: set[str] = set()
    if client_order_id not in (None, ""):
        identifiers.add(str(client_order_id))
    if order_id not in (None, ""):
        identifiers.add(str(order_id))
    if fallback_identifiers:
        for value in fallback_identifiers:
            if value in (None, ""):
                continue
            token = str(value).strip()
            if token:
                identifiers.add(token)
    correlation_token = str(correlation_id or "").strip()

    fill_qty_value = _safe_float(fill_qty)
    if (_safe_float(fill_price) or 0.0) <= 0.0 or (fill_qty_value or 0.0) <= 0.0:
        return False, "invalid_fill_payload"

    symbol_token = str(symbol or "").strip().upper()
    side_token = _normalize_order_side(side)
    if not identifiers:
        return False, "missing_identifiers"
    reprice_root = _reprice_chain_root(client_order_id, root_client_order_id, reprice_root_of)
    latest_pending_by_root = False

    fill_ts_utc = _coerce_utc_datetime(fill_ts)

    target = Path(path)
    if not target.exists():
        return False, "tca_path_missing"

    latest_pending: dict[str, Any] | None = None
    latest_pending_ts_epoch: float | None = None
    already_resolved = False
    try:
        with target.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping):
                    continue

                row_identifiers = _collect_row_identifiers(row)
                # The chain root is the reprice child's identity link to the
                # root order's row; the root's own ids differ from the child's.
                root_matched = _row_is_reprice_root(row, reprice_root, symbol_token, side_token)
                if not root_matched:
                    if any(
                        supplied and row.get(field) not in (None, "", supplied)
                        for field, supplied in (("order_id", order_id), ("client_order_id", client_order_id))
                    ):
                        continue
                    row_correlation = str(row.get("correlation_id") or "").strip()
                    if correlation_token and row_correlation != correlation_token:
                        continue
                    if not identifiers.intersection(row_identifiers):
                        continue

                # Older maintenance could mark an unfilled request resolved on
                # a fuzzy match. Recover only against observed causal fill facts
                # with explicit matching native identities and account/mode.
                compacted_request = bool(
                    row.get("pending_compacted") is True
                    and (_safe_float(row.get("fill_price")) or 0.0) <= 0.0
                    and (_safe_float(row.get("fill_vwap")) or 0.0) <= 0.0
                    and row.get("pending_terminal_nonfill") is False
                    and account_id and row.get("account_id") == account_id
                    and trading_mode in {"paper", "live"}
                    and row.get("trading_mode") in (None, trading_mode)
                    and order_id and str(row.get("order_id") or row.get("broker_order_id") or "") == str(order_id)
                    and row.get("broker_order_id") in (None, "", order_id)
                    and client_order_id and str(row.get("client_order_id") or "") == str(client_order_id)
                    and symbol_token == str(row.get("symbol") or "").strip().upper()
                    and side_token == _normalize_order_side(row.get("order_side") or row.get("side"))
                    and fill_ts_utc is not None
                    and _explicit_utc_datetime(fill_ts) is not None
                    and (request_ts := _explicit_utc_datetime(row.get("ts"))) is not None
                    and request_ts <= fill_ts_utc
                    and (requested_qty := _safe_float(row.get("requested_qty") or row.get("qty"))) is not None
                    and fill_qty_value is not None
                    and 0.0 < float(fill_qty_value) <= requested_qty
                )
                if bool(row.get("pending_event")) or compacted_request:
                    row_ts = _coerce_utc_datetime(row.get("ts"))
                    row_ts_epoch = float(row_ts.timestamp()) if row_ts is not None else 0.0
                    if latest_pending_ts_epoch is None or row_ts_epoch > latest_pending_ts_epoch:
                        latest_pending_ts_epoch = row_ts_epoch
                        latest_pending = dict(row)
                        latest_pending_by_root = root_matched
                    continue

                resolved_fill = _safe_float(row.get("fill_price"))
                if resolved_fill is None:
                    resolved_fill = _safe_float(row.get("fill_vwap"))
                resolved_status = str(row.get("status") or row.get("order_status") or "").strip().lower()
                if (
                    resolved_fill is not None
                    and resolved_fill > 0.0
                    and resolved_status in {"filled", "partially_filled"}
                ):
                    resolved_qty = _safe_float(row.get("resolved_fill_qty"))
                    resolved_ts = _coerce_utc_datetime(row.get("pending_resolved_ts"))
                    if (
                        row.get("evidence_type") == "operational_exit_fill"
                        and row.get("promotion_eligible") is False
                        and resolved_status == "partially_filled"
                        and str(status).lower() in {"filled", "partially_filled"}
                        and resolved_qty is not None
                        and fill_qty_value is not None
                        and fill_qty_value >= resolved_qty
                        and (fill_qty_value > resolved_qty or str(status).lower() == "filled")
                        and resolved_ts is not None
                        and fill_ts_utc is not None
                        and fill_ts_utc >= resolved_ts
                    ):
                        # Append newer cumulative execution facts; the original
                        # request and earlier partial fill remain immutable.
                        continue
                    already_resolved = True
    except OSError:
        return False, "tca_path_unreadable"

    if already_resolved:
        return False, "already_resolved"
    if latest_pending is None:
        return False, "pending_record_missing"

    try:
        resolved = resolve_pending_tca_from_fill(
            pending_record=latest_pending,
            fill_price=float(fill_price),
            fill_qty=float(fill_qty_value),
            status=status,
            fill_ts=fill_ts,
            fee_amount=fee_amount,
            generated_ts=datetime.now(UTC),
            source=source,
        )
    except ValueError as exc:
        return False, f"invalid_pending_record:{exc}"

    if latest_pending.get("pending_compacted") is True:
        resolved["compacted_request_recovered"] = True
        resolved["total_fee_verified"] = False
        resolved["fee_amount"] = fee_amount
        resolved["trading_mode"] = trading_mode
        resolved["promotion_eligible"] = False
        resolved["fill_ts"] = fill_ts_utc.isoformat() if fill_ts_utc is not None else None
        resolved["recorded_at"] = datetime.now(UTC).isoformat()
        # Recovery has observed fill time but no independently verified broker
        # submission-time basis; do not certify latency from old request fields.
        resolved["fill_latency_ms"] = None
    if fee_provenance and fee_amount is not None:
        resolved.update({str(key): value for key, value in fee_provenance.items()})
        resolved["total_fee_verified"] = False
    if latest_pending_by_root:
        # The root order's ids stay on the row; the child that filled is
        # recorded beside them, never in place of them.
        resolved["fill_identity_basis"] = "passive_reprice_root"
        resolved["paper_sampling_reservation_root"] = reprice_root
        resolved["filled_by_client_order_id"] = (
            str(client_order_id).strip() if client_order_id not in (None, "") else None
        )
        resolved["filled_by_order_id"] = (
            str(order_id).strip() if order_id not in (None, "") else None
        )
        reprice_count = _reprice_generation(client_order_id, reprice_root)
        if reprice_count is not None:
            resolved["passive_reprice_count"] = reprice_count
        resolved.update(
            _filled_reprice_child_fields(
                fill_row,
                side=resolved.get("side") or resolved.get("order_side"),
                fill_price=float(fill_price),
                fill_ts=fill_ts_utc,
            )
        )
    write_tca_record(path, resolved)
    return True, "reconciled"


def finalize_stale_pending_tca(
    path: str,
    *,
    stale_after_seconds: float,
    now: datetime | None = None,
    max_records: int = 500,
    source: str | None = "maintenance_stale_nonfill",
    fill_events_path: str | None = None,
    fill_events_max_records: int = 200000,
    compact_matched_pending: bool = False,
    reprice_root_of: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Finalize stale pending TCA rows as terminal non-fill events.

    The function rewrites stale pending rows in place (rather than appending
    extra rows) so simple ``pending_event=true`` counts decrease over time.

    When ``fill_events_path`` is provided, pending rows are not finalized if a
    fill for the same order (matched by order identity only) is present in
    canonical fill events. A fill of the same symbol, side and size from a
    different order is not evidence about this order and never keeps it
    pending. A fill of a passive reprice child counts for the root order's
    row (see :func:`reconcile_pending_tca_with_fill`). When
    ``compact_matched_pending`` is true, matched pending rows are rewritten
    in-place as resolved superseded entries so pending backlog counters track
    truly unmatched rows.
    """

    target = Path(path)
    if not target.exists():
        return {
            "ok": False,
            "reason": "tca_path_missing",
            "path": str(target),
            "scanned_pending": 0,
            "finalized": 0,
        }

    stale_after = _safe_float(stale_after_seconds)
    if stale_after is None or stale_after <= 0.0:
        return {
            "ok": False,
            "reason": "invalid_stale_after_seconds",
            "path": str(target),
            "scanned_pending": 0,
            "finalized": 0,
        }
    max_finalize = int(max(max_records, 0))
    if max_finalize <= 0:
        return {
            "ok": True,
            "reason": "max_records_zero",
            "path": str(target),
            "scanned_pending": 0,
            "finalized": 0,
        }

    now_utc = _coerce_utc_datetime(now) or datetime.now(UTC)
    resolved_ids: set[str] = set()
    entries: list[tuple[str, Any]] = []
    malformed = 0
    scanned_pending = 0

    try:
        with target.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    entries.append(("raw", raw_line.rstrip("\n")))
                    continue
                if not isinstance(row, Mapping):
                    entries.append(("raw", raw_line.rstrip("\n")))
                    continue
                row_dict = dict(row)
                entries.append(("json", row_dict))
                if bool(row.get("pending_event")):
                    scanned_pending += 1
                    continue
                identifiers = _collect_row_identifiers(row)
                if not identifiers:
                    continue

                status_token = str(row.get("status") or row.get("order_status") or "").strip().lower()
                fill_price = _safe_float(row.get("fill_price"))
                if fill_price is None:
                    fill_price = _safe_float(row.get("fill_vwap"))
                if (
                    fill_price is not None
                    and fill_price > 0.0
                    and status_token in {"filled", "partially_filled"}
                ):
                    resolved_ids.update(identifiers)
    except OSError:
        return {
            "ok": False,
            "reason": "tca_path_unreadable",
            "path": str(target),
            "scanned_pending": 0,
            "finalized": 0,
        }

    fill_event_ids: set[str] = set()
    fill_event_reprice_roots: set[tuple[str, str, str]] = set()
    fill_events_scanned = 0
    fill_events_considered = 0
    if fill_events_path not in (None, ""):
        fill_path = Path(str(fill_events_path))
        if fill_path.exists():
            try:
                max_fill_rows = int(max(fill_events_max_records, 0))
            except (TypeError, ValueError):
                max_fill_rows = 200000
            max_fill_rows = max(1, min(max_fill_rows, 1_000_000))
            ring: deque[str] = deque(maxlen=max_fill_rows)
            try:
                with fill_path.open("r", encoding="utf-8", errors="ignore") as handle:
                    for line in handle:
                        ring.append(line)
            except OSError:
                ring = deque()
            for raw_line in ring:
                payload = raw_line.strip()
                if not payload:
                    continue
                try:
                    row = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping):
                    continue
                fill_events_scanned += 1
                if str(row.get("event") or "").strip().lower() != "fill_recorded":
                    continue
                fill_price = _safe_float(row.get("fill_price"))
                fill_qty = _safe_float(row.get("fill_qty"))
                if fill_price is None:
                    fill_price = _safe_float(row.get("entry_price"))
                if fill_qty is None:
                    fill_qty = _safe_float(row.get("qty"))
                if (fill_price or 0.0) <= 0.0 or (fill_qty or 0.0) <= 0.0:
                    continue
                fill_events_considered += 1
                fill_event_ids.update(_collect_row_identifiers(row))
                fill_root = _reprice_chain_root(
                    row.get("client_order_id"),
                    row.get("paper_sampling_reservation_root") or row.get("root_client_order_id"),
                    reprice_root_of,
                )
                if fill_root is not None:
                    fill_event_reprice_roots.add(
                        (
                            fill_root,
                            str(row.get("symbol") or "").strip().upper(),
                            _normalize_order_side(row.get("side") or row.get("order_side")),
                        )
                    )

    finalized_count = 0
    compacted_resolved_matches = 0
    compacted_fill_event_matches = 0
    skipped_not_stale = 0
    skipped_already_resolved = 0
    skipped_fill_event_match = 0
    skipped_already_finalized = 0
    compact_enabled = bool(compact_matched_pending)

    def _build_compacted_row(row: dict[str, Any], *, kind: str) -> dict[str, Any]:
        compacted = dict(row)
        compacted["pending_event"] = False
        compacted["pending_resolved"] = True
        compacted["pending_resolved_ts"] = now_utc.isoformat()
        compacted["pending_compacted"] = True
        compacted["pending_compaction_kind"] = kind
        compacted["pending_terminal_nonfill"] = False
        if source not in (None, ""):
            compacted["pending_resolved_source"] = str(source)
        status_token = str(compacted.get("order_status") or compacted.get("status") or "").strip()
        if not status_token:
            status_token = "matched_fill_compacted"
        compacted["status"] = status_token
        compacted["order_status"] = status_token
        requested_qty = _safe_float(compacted.get("requested_qty"))
        row_qty = _safe_float(compacted.get("qty"))
        if requested_qty in (None, 0.0) and row_qty not in (None, 0.0):
            compacted["requested_qty"] = float(row_qty)
        return compacted

    for index, (entry_kind, entry_payload) in enumerate(entries):
        if entry_kind != "json":
            continue
        if not isinstance(entry_payload, dict):
            continue
        pending_row = entry_payload
        if not bool(pending_row.get("pending_event")):
            continue
        identifiers = _collect_row_identifiers(pending_row)
        changes_count = finalized_count + compacted_resolved_matches + compacted_fill_event_matches
        if changes_count >= max_finalize:
            break
        if identifiers and identifiers.intersection(resolved_ids):
            if compact_enabled:
                entries[index] = ("json", _build_compacted_row(pending_row, kind="resolved_fill_match"))
                compacted_resolved_matches += 1
                continue
            skipped_already_resolved += 1
            continue
        if identifiers and identifiers.intersection(fill_event_ids):
            if compact_enabled:
                entries[index] = ("json", _build_compacted_row(pending_row, kind="fill_event_id_match"))
                compacted_fill_event_matches += 1
                continue
            skipped_fill_event_match += 1
            continue
        if any(
            _row_is_reprice_root(pending_row, root, root_symbol, root_side)
            for root, root_symbol, root_side in fill_event_reprice_roots
        ):
            if compact_enabled:
                entries[index] = (
                    "json",
                    _build_compacted_row(pending_row, kind="fill_event_reprice_root_match"),
                )
                compacted_fill_event_matches += 1
                continue
            skipped_fill_event_match += 1
            continue
        pending_ts = _coerce_utc_datetime(pending_row.get("ts"))
        if pending_ts is None:
            skipped_not_stale += 1
            continue
        age_seconds = max(0.0, (now_utc - pending_ts).total_seconds())
        if age_seconds < float(stale_after):
            skipped_not_stale += 1
            continue

        terminal_status = str(
            pending_row.get("order_status") or pending_row.get("pending_reason") or "no_fill"
        ).strip().lower() or "no_fill"
        requested_qty = _safe_float(pending_row.get("qty"))
        terminal_row = dict(pending_row)
        terminal_row.update(
            {
                "ts": now_utc.isoformat(),
                "status": terminal_status,
                "order_status": terminal_status,
                "pending_event": False,
                "pending_resolved": True,
                "pending_resolved_ts": now_utc.isoformat(),
                "pending_terminal_nonfill": True,
                "tca_finalization_kind": "nonfill_terminal",
                "fill_price": None,
                "fill_vwap": None,
                "resolved_fill_price": None,
                "resolved_fill_qty": 0.0,
                "qty": 0.0,
                "is_bps": None,
                "spread_paid_bps": None,
                "fill_latency_ms": None,
                "partial_fill": False,
            }
        )
        if requested_qty is not None and requested_qty > 0.0:
            terminal_row["requested_qty"] = float(requested_qty)
        if source not in (None, ""):
            terminal_row["pending_resolved_source"] = str(source)
        entries[index] = ("json", terminal_row)
        finalized_count += 1

    pending_remaining = 0
    for entry_kind, entry_payload in entries:
        if entry_kind == "json" and isinstance(entry_payload, Mapping):
            if bool(entry_payload.get("pending_event")):
                pending_remaining += 1

    if finalized_count > 0 or compacted_resolved_matches > 0 or compacted_fill_event_matches > 0:
        try:
            tmp_path = target.with_suffix(f"{target.suffix}.tmp")
            with tmp_path.open("w", encoding="utf-8") as handle:
                for entry_kind, entry_payload in entries:
                    if entry_kind == "json" and isinstance(entry_payload, dict):
                        handle.write(json.dumps(entry_payload, sort_keys=True, default=str))
                    else:
                        handle.write(str(entry_payload))
                    handle.write("\n")
            tmp_path.replace(target)
        except OSError:
            return {
                "ok": False,
                "reason": "tca_path_unwritable",
                "path": str(target),
                "scanned_pending": int(scanned_pending),
                "finalized": 0,
                "compacted_resolved_matches": int(compacted_resolved_matches),
                "compacted_fill_event_matches": int(compacted_fill_event_matches),
                "pending_remaining": int(pending_remaining),
            }
        log_extra = {
            "path": str(target),
            "stale_after_seconds": float(stale_after),
            "scanned_pending": int(scanned_pending),
            "finalized": int(finalized_count),
            "compacted_resolved_matches": int(compacted_resolved_matches),
            "compacted_fill_event_matches": int(compacted_fill_event_matches),
            "skipped_not_stale": int(skipped_not_stale),
            "skipped_already_resolved": int(skipped_already_resolved),
            "skipped_fill_event_match": int(skipped_fill_event_match),
            "skipped_already_finalized": int(skipped_already_finalized),
            "fill_events_scanned": int(fill_events_scanned),
            "fill_events_considered": int(fill_events_considered),
            "max_records": int(max_finalize),
            "pending_remaining": int(pending_remaining),
        }
        if finalized_count > 0:
            logger.info("TCA_PENDING_NONFILL_FINALIZED", extra=log_extra)
        if compacted_resolved_matches > 0 or compacted_fill_event_matches > 0:
            logger.info("TCA_PENDING_MATCHED_COMPACTED", extra=log_extra)

    return {
        "ok": True,
        "reason": "processed",
        "path": str(target),
        "stale_after_seconds": float(stale_after),
        "scanned_pending": int(scanned_pending),
        "finalized": int(finalized_count),
        "compacted_resolved_matches": int(compacted_resolved_matches),
        "compacted_fill_event_matches": int(compacted_fill_event_matches),
        "skipped_not_stale": int(skipped_not_stale),
        "skipped_already_resolved": int(skipped_already_resolved),
        "skipped_fill_event_match": int(skipped_fill_event_match),
        "skipped_already_finalized": int(skipped_already_finalized),
        "fill_events_scanned": int(fill_events_scanned),
        "fill_events_considered": int(fill_events_considered),
        "malformed_rows": int(malformed),
        "max_records": int(max_finalize),
        "pending_remaining": int(pending_remaining),
    }
