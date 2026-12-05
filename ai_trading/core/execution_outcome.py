"""Helpers for normalizing broker submission outcomes and post-submit telemetry."""
from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from ai_trading.analytics.tca import ExecutionBenchmark, FillSummary
from ai_trading.config.management import get_env
from ai_trading.core.evidence_lineage import normalize_evidence_timestamp
from ai_trading.oms.ledger import LedgerEntry


@dataclass(frozen=True, slots=True)
class SubmittedOrderState:
    status_text: str
    status_token: str
    broker_order_id: str | None
    filled_qty: float
    requested_qty: float
    fill_price: float | None
    fill_timestamp: datetime | None
    fill_fees: float
    persistable_fill: bool
    submitted_qty: float | None = None
    submitted_limit_price: float | None = None


def normalize_submitted_order(
    order: Any,
    *,
    delta_shares: int,
    extract_order_value: Callable[..., Any],
    extract_order_fill_timestamp: Callable[[Any], datetime | None],
    normalize_order_status_token: Callable[[Any], str],
    safe_float: Callable[[Any], float | None],
    has_persistable_fill: Callable[..., bool],
) -> SubmittedOrderState:
    """Normalize broker order payload into stable post-submit fields."""
    order_status = extract_order_value(order, "status") if order is not None else None
    status_value = getattr(order_status, "value", order_status)
    status_text = str(status_value).strip() if status_value not in (None, "") else "submitted"
    status_token = normalize_order_status_token(status_value)
    broker_order_id_raw = (
        extract_order_value(order, "id", "order_id")
        if order is not None
        else None
    )
    broker_order_id = str(broker_order_id_raw) if broker_order_id_raw is not None else None
    filled_qty = safe_float(extract_order_value(order, "filled_quantity", "filled_qty"))
    if filled_qty is None:
        filled_qty = 0.0
    requested_qty = safe_float(
        extract_order_value(order, "requested_quantity", "qty", "quantity")
    )
    if requested_qty is None:
        requested_qty = float(abs(delta_shares))
    submitted_qty = safe_float(extract_order_value(order, "qty", "quantity"))
    # The broker's record of the limit actually sent (None for a market order).
    submitted_limit_price = safe_float(extract_order_value(order, "limit_price"))
    fill_price = safe_float(
        extract_order_value(
            order,
            "filled_avg_price",
            "fill_price",
            "average_fill_price",
            "average_price",
        )
    )
    fill_timestamp = extract_order_fill_timestamp(order)
    raw_fees = safe_float(
        extract_order_value(
            order,
            "fees",
            "fee",
            "commission",
            "filled_fee",
            "filled_fees",
            "total_fees",
        )
    )
    fill_fees = abs(float(raw_fees)) if raw_fees is not None else 0.0
    persistable_fill = has_persistable_fill(
        status_token=status_token,
        filled_qty=float(filled_qty),
        fill_price=fill_price,
    )
    return SubmittedOrderState(
        status_text=status_text,
        status_token=status_token,
        broker_order_id=broker_order_id,
        filled_qty=float(filled_qty),
        requested_qty=float(requested_qty),
        fill_price=fill_price,
        fill_timestamp=fill_timestamp,
        fill_fees=float(fill_fees),
        persistable_fill=bool(persistable_fill),
        submitted_qty=submitted_qty,
        submitted_limit_price=submitted_limit_price,
    )


def record_successful_submission(
    *,
    ledger: Any,
    state: Any,
    symbol: str,
    client_order_id: str,
    bar_ts: datetime,
    delta_shares: int,
    side: str,
    price: float,
    now: datetime,
    order_state: SubmittedOrderState,
    proposals: Sequence[Any],
    intended_limit_price: float | None = None,
) -> None:
    """Persist ledger/runtime state for a submitted order.

    The ledger row records the order as the broker accepted it: the sent
    quantity and limit price from the broker's order, never the decision bar
    close (``price``) or the pre-clamp request (kept as ``requested_qty``).
    When the broker reply carries no limit (a dict reply loses it in
    normalization), the limit this caller asked for (``intended_limit_price``,
    set only for an urgent exit) is recorded with source ``"intent"``;
    otherwise the limit is null. ``price`` still prices the turnover
    bookkeeping below, as before.
    """
    if ledger is not None:
        sent_limit_price = order_state.submitted_limit_price
        limit_price_source: str | None = (
            "broker_order" if sent_limit_price is not None else None
        )
        if sent_limit_price is None and intended_limit_price is not None:
            sent_limit_price = float(intended_limit_price)
            limit_price_source = "intent"
        ledger.record(
            LedgerEntry(
                client_order_id=client_order_id,
                symbol=symbol,
                bar_ts=bar_ts.isoformat(),
                qty=order_state.submitted_qty,
                side=side,
                limit_price=sent_limit_price,
                ts=now.isoformat(),
                broker_order_id=order_state.broker_order_id,
                status=order_state.status_text or None,
                requested_qty=float(abs(delta_shares)),
                limit_price_source=limit_price_source,
            )
        )
    state.last_order_bar_ts[symbol] = bar_ts
    state.last_order_client_id[symbol] = client_order_id

    total_target = sum(abs(float(getattr(p, "target_dollars", 0.0) or 0.0)) for p in proposals)
    if total_target > 0:
        trade_notional = abs(delta_shares) * price
        for proposal in proposals:
            ratio = abs(float(getattr(proposal, "target_dollars", 0.0) or 0.0)) / total_target
            turnover_key = (now.date(), getattr(proposal, "sleeve", ""), symbol)
            state.turnover_dollars[turnover_key] = (
                state.turnover_dollars.get(turnover_key, 0.0) + trade_notional * ratio
            )


def _quoted_spread_bps(
    bid: float | None, ask: float | None, mid: float | None
) -> float | None:
    """Return the quoted bid/ask spread in bps, or ``None`` without a quote."""
    if bid is None or ask is None or float(ask) < float(bid):
        return None
    midpoint = float(mid) if mid is not None else (float(bid) + float(ask)) / 2.0
    if midpoint <= 0.0:
        return None
    return (float(ask) - float(bid)) / midpoint * 10_000.0


def build_order_metrics_and_tca(
    *,
    symbol: str,
    side: str,
    price: float,
    delta_shares: int,
    now: datetime,
    net_target: Any,
    order: Any,
    order_state: SubmittedOrderState,
    submit_arrival_price: float | None,
    submit_bid_at_arrival: float | None,
    submit_ask_at_arrival: float | None,
    submit_mid_at_arrival: float | None,
    submit_quote_source: str | None,
    candidate_expected_net_edge: Mapping[str, Any],
    candidate_expected_capture: Mapping[str, Any],
    get_regime_signal_profile_func: Callable[[], str],
    normalize_quote_source_token_func: Callable[[Any], str | None],
    resolve_quote_proxy_source_func: Callable[..., str | None],
    resolved_tca_path_func: Callable[[], Any],
    write_tca_record_func: Callable[[str, Mapping[str, Any]], None],
    session_bucket_from_ts_func: Callable[[datetime], str],
    compute_attribution_metrics_func: Callable[..., dict[str, Any]],
    safe_float: Callable[[Any], float | None],
    logger: Any,
    order_lineage_metadata: Mapping[str, Any] | None = None,
    submit_ts: datetime | None = None,
    submit_ts_source: str | None = None,
    submit_attempt_ts: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build attribution metrics and TCA payload for a submitted order.

    ``now`` is the cycle's shared clock reading; ``submit_ts`` is this
    order's submit time, labelled by ``submit_ts_source``, and
    ``submit_attempt_ts`` when it was handed to the submit path. The TCA
    benchmark records the order's own decision time (lineage
    ``decision_ts``) and submit time, and keeps the bar open (``bar_ts``) and cycle clock (``cycle_ts``) under
    their own names; ``fill_latency_ms`` stays measured from the cycle clock.
    """
    metrics: dict[str, Any] = {}
    tca_record: dict[str, Any] | None = None
    persistable_fill = bool(order_state.persistable_fill)
    fill_price = order_state.fill_price
    arrival_price_for_metrics = (
        float(submit_arrival_price) if submit_arrival_price is not None else float(price)
    )
    try:
        metrics = compute_attribution_metrics_func(
            arrival_price=arrival_price_for_metrics,
            fill_price=float(fill_price) if fill_price is not None else None,
            side=side,
            bid=submit_bid_at_arrival,
            ask=submit_ask_at_arrival,
            order_ts=now,
            fill_ts=order_state.fill_timestamp if persistable_fill else None,
        )
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        metrics = {}
        fill_price = None
        persistable_fill = False

    lineage = dict(order_lineage_metadata or {})
    for key in (
        "account_id",
        "account_id_source",
        "correlation_id",
        "decision_trace_id",
        "source_timestamp",
        "decision_ts",
        "quote_timestamp",
        "client_order_id",
        "broker_order_id",
        "order_id",
        "order_type",
        "time_in_force",
        "session",
        "session_regime",
        "decision_quote_age_ms",
        "quote_age_ms",
        "market_regime",
        "volatility_regime",
        "trend_regime",
        "execution_profile",
        "paper_sampling_reservation_token",
        "evidence_partition",
        "research_only",
        "model_authority",
        "runtime_authority",
        "promotion_authority",
        "live_money_authority",
    ):
        value = lineage.get(key)
        if value not in (None, ""):
            metrics.setdefault(key, value)
    # The record's spread fields are the quoted bid/ask spread at decision
    # time. The lineage's spread_bps is the bar high-low range the liquidity
    # checks use (and its decision_spread_bps falls back to that range without
    # a quote), so neither is copied here; with no quote both stay unset.
    quoted_spread_bps = _quoted_spread_bps(
        submit_bid_at_arrival, submit_ask_at_arrival, submit_mid_at_arrival
    )
    if quoted_spread_bps is not None:
        metrics.setdefault("decision_spread_bps", quoted_spread_bps)
        metrics.setdefault("spread_bps", quoted_spread_bps)
    metrics["evidence_type"] = (
        "fill_execution" if persistable_fill else "order_execution"
    )
    metrics["fill_based_evidence"] = bool(persistable_fill)
    research_only = bool(lineage.get("research_only"))
    metrics["promotion_eligible"] = bool(persistable_fill and not research_only)

    if not bool(get_env("AI_TRADING_TCA_ENABLED", False, cast=bool)):
        return metrics, None

    fill_vwap = float(fill_price) if fill_price is not None else None
    # The arrival price is always the quote observed when this order's
    # decision was made (the netting prelude's arrival quote), so the label is
    # fixed. AI_TRADING_TCA_ARRIVAL_BENCHMARK only ever moved decision_ts and
    # is no longer read.
    arrival_benchmark = "decision"
    allow_proxy_quotes = bool(get_env("AI_TRADING_TCA_ALLOW_PROXY_QUOTES", True, cast=bool))
    order_decision_ts = normalize_evidence_timestamp(lineage.get("decision_ts"))
    first_fill_ts = order_state.fill_timestamp if persistable_fill else None
    if first_fill_ts is None and persistable_fill:
        first_fill_ts = now
    partial_fill = order_state.status_token == "partially_filled"
    if (
        not partial_fill
        and persistable_fill
        and float(order_state.requested_qty) > 0
        and float(order_state.filled_qty) < float(order_state.requested_qty)
    ):
        partial_fill = True
    # An unfilled row records the size sent to the broker (as the ledger
    # does); the pre-clamp request is kept as pre_clamp_requested_qty.
    sent_qty = safe_float(getattr(order_state, "submitted_qty", None))
    if persistable_fill and order_state.filled_qty > 0:
        tca_qty = float(order_state.filled_qty)
    elif sent_qty is not None and sent_qty > 0:
        tca_qty = float(abs(sent_qty))
    else:
        tca_qty = float(abs(delta_shares))
    mid_at_arrival = submit_mid_at_arrival
    if mid_at_arrival is None and allow_proxy_quotes:
        mid_at_arrival = float(arrival_price_for_metrics)
    benchmark = ExecutionBenchmark(
        arrival_price=float(arrival_price_for_metrics),
        mid_at_arrival=mid_at_arrival if allow_proxy_quotes else None,
        bid_at_arrival=submit_bid_at_arrival,
        ask_at_arrival=submit_ask_at_arrival,
        bar_close_price=float(price),
        decision_ts=order_decision_ts,
        submit_ts=submit_ts,
        first_fill_ts=first_fill_ts,
        bar_ts=normalize_evidence_timestamp(net_target.bar_ts),
        cycle_ts=now,
        submit_ts_source=submit_ts_source,
        submit_attempt_ts=submit_attempt_ts,
    )
    fill_summary = FillSummary(
        fill_vwap=fill_vwap,
        total_qty=tca_qty,
        fees=float(order_state.fill_fees) if persistable_fill else 0.0,
        status=order_state.status_text,
        partial_fill=partial_fill,
    )
    from ai_trading.analytics.tca import build_tca_record

    for key in ("model_id", "model_version", "config_snapshot_hash"):
        if lineage.get(key) in (None, ""):
            value = getattr(order, key, None)
            if value not in (None, ""):
                lineage[key] = value
    rank_reasons = [
        str(reason).strip()
        for reason in list(getattr(net_target, "reasons", []) or [])
        if str(reason).strip()
    ]
    lineage_rank_reasons = lineage.get("rank_reasons")
    if isinstance(lineage_rank_reasons, (list, tuple)):
        rank_reasons.extend(str(reason).strip() for reason in lineage_rank_reasons if str(reason).strip())
    rank_reason = str(lineage.get("rank_reason") or "").strip()
    if rank_reason:
        rank_reasons.insert(0, rank_reason)
    rank_reasons = list(dict.fromkeys(rank_reasons))
    rank_reason = rank_reasons[0] if rank_reasons else None
    client_order_id = str(
        lineage.get("client_order_id")
        or getattr(order, "client_order_id", None)
        or ""
    ).strip()
    broker_order_id = str(
        lineage.get("broker_order_id")
        or lineage.get("order_id")
        or order_state.broker_order_id
        or getattr(order, "id", None)
        or ""
    ).strip()
    order_type_raw = (
        lineage.get("order_type")
        or getattr(order, "order_type", None)
        or getattr(order, "type", None)
    )
    order_type = str(
        getattr(order_type_raw, "value", order_type_raw) or ""
    ).strip().lower() or None
    time_in_force_raw = (
        lineage.get("time_in_force")
        or lineage.get("tif")
        or getattr(order, "time_in_force", None)
    )
    time_in_force = str(
        getattr(time_in_force_raw, "value", time_in_force_raw) or ""
    ).strip().lower() or None
    session_token = str(
        lineage.get("session")
        or lineage.get("session_regime")
        or session_bucket_from_ts_func(now)
        or ""
    ).strip().lower() or None
    decision_quote_age_ms = safe_float(
        lineage.get("decision_quote_age_ms", lineage.get("quote_age_ms"))
    )
    decision_spread_bps = safe_float(
        lineage.get("decision_spread_bps", lineage.get("spread_bps"))
    )
    if (
        decision_spread_bps is None
        and submit_bid_at_arrival is not None
        and submit_ask_at_arrival is not None
    ):
        spread_mid = submit_mid_at_arrival
        if spread_mid is None:
            spread_mid = (float(submit_bid_at_arrival) + float(submit_ask_at_arrival)) / 2.0
        if spread_mid > 0.0 and submit_ask_at_arrival >= submit_bid_at_arrival:
            decision_spread_bps = (
                (float(submit_ask_at_arrival) - float(submit_bid_at_arrival))
                / float(spread_mid)
                * 10_000.0
            )
    regime_profile = str(get_regime_signal_profile_func() or "").strip() or None
    execution_profile = str(
        lineage.get("execution_profile") or regime_profile or ""
    ).strip() or None
    tca_record = build_tca_record(
        client_order_id=client_order_id,
        symbol=symbol,
        side=side,
        benchmark=benchmark,
        fill=fill_summary,
        sleeve=net_target.proposals[0].sleeve if net_target.proposals else None,
        model_id=str(lineage.get("model_id") or "") or None,
        model_version=str(lineage.get("model_version") or "") or None,
        config_snapshot_hash=str(lineage.get("config_snapshot_hash") or "") or None,
        rank_reason=rank_reason,
        rank_reasons=rank_reasons,
        regime_profile=regime_profile,
        provider="alpaca",
        order_type=order_type,
        quote_proxy=allow_proxy_quotes,
        broker_order_id=broker_order_id or None,
        time_in_force=time_in_force,
        session=session_token,
        decision_quote_age_ms=decision_quote_age_ms,
        decision_spread_bps=decision_spread_bps,
        market_regime=str(lineage.get("market_regime") or "").strip().lower() or None,
        volatility_regime=(
            str(lineage.get("volatility_regime") or "").strip().lower() or None
        ),
        trend_regime=str(lineage.get("trend_regime") or "").strip().lower() or None,
        execution_profile=execution_profile,
        correlation_id=str(lineage.get("correlation_id") or "").strip() or None,
        decision_trace_id=(
            str(lineage.get("decision_trace_id") or "").strip() or None
        ),
        source_timestamp=(
            lineage.get("source_timestamp")
            or lineage.get("source_ts")
            or net_target.bar_ts
        ),
        quote_timestamp=(
            lineage.get("quote_timestamp") or lineage.get("quote_ts")
        ),
        paper_sampling_reservation_token=(
            str(lineage.get("paper_sampling_reservation_token") or "").strip()
            or None
        ),
        evidence_type=(
            "fill_execution" if persistable_fill else "order_execution"
        ),
        fill_based_evidence=bool(persistable_fill),
        promotion_eligible=bool(persistable_fill and not research_only),
    )
    session_regime_token = session_token or session_bucket_from_ts_func(now)
    spread_paid_for_role = safe_float(tca_record.get("spread_paid_bps"))
    liquidity_role_token = "maker"
    if str(side).strip().lower() in {"buy", "sell"} and spread_paid_for_role is not None:
        if float(spread_paid_for_role) >= 0.75:
            liquidity_role_token = "taker"
        elif float(spread_paid_for_role) > 0.05:
            liquidity_role_token = "mixed"
    venue_token = str(
        lineage.get("venue")
        or getattr(order, "exchange", None)
        or getattr(order, "venue", None)
        or "ALPACA"
    ).strip().upper() or "ALPACA"
    tca_record["liquidity_role"] = str(liquidity_role_token)
    for key in ("account_id", "account_id_source"):
        if lineage.get(key) not in (None, ""):
            tca_record[key] = lineage[key]
    tca_record["venue"] = str(venue_token)
    tca_record["session_regime"] = str(session_regime_token)
    tca_record["session"] = str(session_regime_token)
    tca_record["venue_session"] = f"{venue_token}:{session_regime_token}"
    expected_edge_for_tca = safe_float(candidate_expected_net_edge.get(symbol))
    if expected_edge_for_tca is not None:
        tca_record["expected_net_edge_bps"] = float(expected_edge_for_tca)
    expected_capture_for_tca = safe_float(candidate_expected_capture.get(symbol))
    if expected_capture_for_tca is not None:
        tca_record["expected_capture_bps"] = float(expected_capture_for_tca)
    if not persistable_fill:
        tca_record["fill_price"] = None
        tca_record["fill_vwap"] = None
        tca_record["is_bps"] = None
        tca_record["spread_paid_bps"] = None
        tca_record["fill_latency_ms"] = None
    if delta_shares:
        # The ledger's requested_qty. Not written as requested_qty here: on TCA
        # rows that name is the order's own size (the stale-pending finalizer
        # and fill-ratio readers derive and read it that way).
        tca_record["pre_clamp_requested_qty"] = float(abs(delta_shares))
    tca_record["arrival_benchmark"] = arrival_benchmark
    # A passive paper sample's limit is priced from the submit path's quote;
    # bid_at_arrival / ask_at_arrival stay the decision quote. The quote's
    # age when the engine built the order is recorded only, never gated on.
    for key in (
        "paper_sampling_bid_at_submit",
        "paper_sampling_ask_at_submit",
        "paper_sampling_quote_age_ms_at_submit",
    ):
        quote_value = safe_float(lineage.get(key))
        if quote_value is not None:
            tca_record[key] = float(quote_value)
    tca_record["pending_write_sec"] = int(get_env("AI_TRADING_TCA_PENDING_WRITE_SEC", 60, cast=int))
    if allow_proxy_quotes:
        resolved_proxy_source = normalize_quote_source_token_func(submit_quote_source)
        if resolved_proxy_source is not None:
            tca_record["quote_proxy_source"] = resolved_proxy_source
        else:
            proxy_default = str(get_env("AI_TRADING_TCA_PROXY_MID_SOURCE", "last_trade"))
            tca_record["quote_proxy_source"] = resolve_quote_proxy_source_func(
                order,
                symbol=symbol,
                default_source=proxy_default,
            )
    metrics["tca"] = {
        "is_bps": tca_record.get("is_bps"),
        "spread_paid_bps": tca_record.get("spread_paid_bps"),
        "fill_latency_ms": tca_record.get("fill_latency_ms"),
    }
    tca_update_on_fill = bool(get_env("AI_TRADING_TCA_UPDATE_ON_FILL", True, cast=bool))
    tca_write_pending = bool(get_env("AI_TRADING_TCA_WRITE_PENDING_EVENTS", True, cast=bool))
    terminal_nonfill = bool(
        (not persistable_fill)
        and order_state.status_token
        in {"rejected", "canceled", "cancelled", "expired", "done_for_day"}
    )
    should_write_tca = bool(
        (tca_update_on_fill and persistable_fill)
        or (tca_write_pending and not persistable_fill)
    )
    if should_write_tca:
        resolved_tca_path = str(get_env("AI_TRADING_TCA_PATH", "runtime/tca_records.jsonl"))
        try:
            resolved_tca_path = str(resolved_tca_path_func())
            tca_payload = dict(tca_record)
            if terminal_nonfill:
                tca_payload["pending_event"] = False
                tca_payload["pending_terminal_nonfill"] = True
                tca_payload["pending_reason"] = order_state.status_token
                tca_payload["order_status"] = order_state.status_text
            elif not persistable_fill:
                tca_payload["pending_event"] = True
                tca_payload["pending_reason"] = order_state.status_token or "no_fill"
                tca_payload["order_status"] = order_state.status_text
            write_tca_record_func(resolved_tca_path, tca_payload)
        except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
            logger.warning(
                "TCA_WRITE_FAILED path=%s error=%s",
                resolved_tca_path,
                str(exc),
                extra={"error": str(exc), "path": resolved_tca_path},
            )
    return metrics, tca_record
