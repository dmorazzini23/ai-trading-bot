"""Broker submit outcome handling for the live netting cycle."""
from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Callable, Mapping

from ai_trading.config.management import get_env
from ai_trading.core.errors import ErrorCategory

_NON_ACCEPTED_ORDER_STATUSES = frozenset(
    {
        "rejected",
        "canceled",
        "cancelled",
        "expired",
        "done_for_day",
        "skipped",
        "failed",
        "error",
    }
)


def _is_short_reducing_buy(side: str, delta_shares: int, net_target: Any) -> bool:
    side_token = str(side or "").strip().lower()
    if side_token in {"cover", "buy_to_cover", "buy-to-cover", "buy to cover"}:
        return True
    if side_token != "buy" or int(delta_shares) <= 0:
        return False
    target_shares = getattr(net_target, "target_shares", None)
    if target_shares is None:
        return False
    try:
        return int(target_shares) <= 0
    except (TypeError, ValueError):
        return False


def _is_long_reducing_sell(side: str, delta_shares: int, net_target: Any) -> bool:
    side_token = str(side or "").strip().lower()
    if side_token not in {"sell", "exit"} or int(delta_shares) >= 0:
        return False
    target_shares = getattr(net_target, "target_shares", None)
    if target_shares is None:
        return True
    try:
        return int(target_shares) >= 0
    except (TypeError, ValueError):
        return True


def _intent_contract(
    intent: Any,
    lineage: Mapping[str, Any],
    *,
    decision_trace_id: str | None,
) -> Any:
    contract = intent.to_contract()
    if isinstance(contract, Mapping):
        return contract
    metadata = dict(getattr(contract, "metadata", {}) or {})
    for key, value in lineage.items():
        if value not in (None, ""):
            metadata.setdefault(key, value)
    return replace(
        contract,
        decision_trace_id=(
            str(decision_trace_id).strip()
            if decision_trace_id not in (None, "")
            else getattr(contract, "decision_trace_id", None)
        ),
        correlation_id=(
            str(lineage.get("correlation_id")).strip()
            if lineage.get("correlation_id") not in (None, "")
            else getattr(contract, "correlation_id", None)
        ),
        metadata=metadata,
    )


@dataclass(frozen=True, slots=True)
class NettingSubmitExecutionResult:
    status: str
    gates_added: tuple[str, ...]
    attempted_increment: int
    submitted_increment: int
    metrics: dict[str, Any] | None
    tca_record: dict[str, Any] | None
    order_payload: dict[str, Any] | None
    decision_trace_id: str | None
    order_intent_contract: Any | None
    terminal_stage: str
    terminal_reason: str
    terminal_detail: str | None
    terminal_context: dict[str, Any]


def _last_submit_outcome(runtime: Any) -> dict[str, Any]:
    exec_engine = getattr(runtime, "execution_engine", None) or getattr(
        runtime,
        "exec_engine",
        None,
    )
    outcome = getattr(exec_engine, "_last_submit_outcome", None)
    return dict(outcome) if isinstance(outcome, Mapping) else {}


def _terminal_context_from_outcome(outcome: Mapping[str, Any]) -> dict[str, Any]:
    context = outcome.get("context")
    terminal_context = dict(context) if isinstance(context, Mapping) else {}
    for key in (
        "status",
        "phase",
        "error_code",
        "status_code",
        "trace_id",
        "client_order_id",
        "paper_sampling",
    ):
        value = outcome.get(key)
        if value not in (None, ""):
            terminal_context.setdefault(key, value)
    return terminal_context


SUBMIT_TS_SOURCE_BROKER_SEND = "engine_broker_send"
SUBMIT_TS_SOURCE_PATH_ENTRY = "submit_path_entry"


def _order_submit_time(order: Any, submit_attempt_ts: datetime) -> tuple[datetime, str]:
    """Return this order's TCA submit time and where it came from.

    ``engine_broker_send``: the engine's local clock read just before the
    broker submit call that produced ``order``. ``submit_path_entry``: the
    clock read before the submit path ran (pretrade checks, quote
    resolution, routing), used when the engine recorded no usable broker
    send time.
    """

    broker_send_ts = getattr(order, "broker_submit_ts", None)
    if (
        isinstance(broker_send_ts, datetime)
        and broker_send_ts.tzinfo is not None
        and broker_send_ts >= submit_attempt_ts
    ):
        return broker_send_ts, SUBMIT_TS_SOURCE_BROKER_SEND
    return submit_attempt_ts, SUBMIT_TS_SOURCE_PATH_ENTRY


def execute_netting_submission(
    *,
    runtime: Any,
    state: Any,
    symbol: str,
    side: str,
    price: float,
    delta_shares: int,
    now: datetime,
    net_target: Any,
    approval: Any,
    intent: Any,
    client_order_id: str,
    decision_trace_id_for_order: str | None,
    model_id_for_order: str,
    model_version_for_order: str,
    config_snapshot_hash_for_order: str,
    dataset_hash_for_order: str,
    feature_version_for_order: str,
    model_artifact_hash_for_order: str,
    policy_hash_for_order: str,
    order_annotations: Mapping[str, Any],
    order_lineage_metadata: Mapping[str, Any],
    submit_arrival_price: float | None,
    submit_bid_at_arrival: float | None,
    submit_ask_at_arrival: float | None,
    submit_mid_at_arrival: float | None,
    submit_quote_source: str | None,
    candidate_expected_net_edge: Mapping[str, Any],
    candidate_expected_capture: Mapping[str, Any],
    ledger: Any,
    quarantine_enabled: bool,
    quarantine_manager: Any,
    extract_order_value_func: Callable[..., Any],
    extract_order_fill_timestamp_func: Callable[[Any], datetime | None],
    normalize_order_status_token_func: Callable[[Any], str],
    safe_float: Callable[[Any], float | None],
    has_persistable_fill_func: Callable[..., bool],
    normalize_submitted_order_func: Callable[..., Any],
    record_successful_submission_func: Callable[..., None],
    build_order_metrics_and_tca_func: Callable[..., tuple[dict[str, Any], dict[str, Any] | None]],
    submit_order_func: Callable[..., Any],
    classify_exception_func: Callable[..., Any],
    handle_error_func: Callable[..., None],
    trigger_quarantine_func: Callable[..., None],
    cancel_all_open_orders_oms_func: Callable[[Any], Any],
    resolve_submit_none_reason_func: Callable[[Any], str],
    record_auth_forbidden_cooldown_func: Callable[..., None],
    get_regime_signal_profile_func: Callable[[], str],
    normalize_quote_source_token_func: Callable[[Any], str | None],
    resolve_quote_proxy_source_func: Callable[..., str | None],
    resolved_tca_path_func: Callable[[], Any],
    write_tca_record_func: Callable[[str, Mapping[str, Any]], None],
    session_bucket_from_ts_func: Callable[[datetime], str],
    compute_attribution_metrics_func: Callable[..., dict[str, Any]],
    logger: Any,
    breakers: Any,
    limit_price: float | None = None,
    urgent_exit: bool = False,
    protective_exit: bool = False,
) -> NettingSubmitExecutionResult:
    """Submit one netting order and shape its outcome.

    ``price`` is the decision (bar close) price used for TCA and the ledger;
    ``limit_price``, set only for an urgent exit, is the marketable limit the
    order is sent at. ``urgent_exit``/``protective_exit`` are the cycle's
    decision, carried to the submit-time pretrade check.
    """
    closing_short = _is_short_reducing_buy(side, int(delta_shares), net_target)
    closing_long = _is_long_reducing_sell(side, int(delta_shares), net_target)
    submit_extra: dict[str, Any] = {}
    if closing_short or closing_long:
        submit_extra["closing_position"] = True
        submit_extra["reduce_only"] = True
    # The prelude's account reading, so the submit check judges the same one;
    # without a reading the submit check reads the account itself.
    account_risk = {
        key: getattr(intent, key, None)
        for key in ("daily_loss_pct", "daily_loss_abs", "intraday_drawdown")
    }
    if any(value is not None for value in account_risk.values()):
        submit_extra["account_risk"] = account_risk
    if urgent_exit:
        submit_extra["urgent_exit"] = True
        submit_extra["protective_exit"] = bool(protective_exit)
        submit_extra["exit_reference_price"] = float(price)
    order_price = float(limit_price) if limit_price is not None else price
    expected_net_edge_bps = float(approval.expected_net_edge_bps)
    submit_annotations = dict(order_annotations)
    submit_annotations.setdefault("expected_net_edge_bps", expected_net_edge_bps)
    submit_metadata = dict(order_lineage_metadata)
    proposals = net_target.proposals
    if proposals:
        primary = max(proposals, key=lambda proposal: abs(float(getattr(proposal, "score", 0.0) or 0.0)))
        strategy_id = str(getattr(primary, "sleeve", "") or "").strip()
        if strategy_id:
            submit_metadata["strategy_id"] = strategy_id
    submit_metadata.setdefault("expected_net_edge_bps", expected_net_edge_bps)
    quote_context = submit_annotations.get("quote")
    if isinstance(quote_context, Mapping):
        quote_age_ms = safe_float(quote_context.get("quote_age_ms"))
        if quote_age_ms is not None:
            submit_metadata["decision_quote_age_ms"] = float(quote_age_ms)
        for source_key, destination_key in (
            ("bid", "decision_bid"),
            ("ask", "decision_ask"),
            ("midpoint", "decision_mid"),
        ):
            quote_value = safe_float(quote_context.get(source_key))
            if quote_value is not None:
                submit_metadata[destination_key] = float(quote_value)
    if submit_bid_at_arrival is not None:
        submit_metadata["decision_bid"] = float(submit_bid_at_arrival)
    if submit_ask_at_arrival is not None:
        submit_metadata["decision_ask"] = float(submit_ask_at_arrival)
    if submit_mid_at_arrival is not None:
        submit_metadata["decision_mid"] = float(submit_mid_at_arrival)
    if (
        submit_bid_at_arrival is not None
        and submit_ask_at_arrival is not None
        and submit_ask_at_arrival >= submit_bid_at_arrival
    ):
        spread_mid = submit_mid_at_arrival
        if spread_mid is None:
            spread_mid = (float(submit_bid_at_arrival) + float(submit_ask_at_arrival)) / 2.0
        if spread_mid > 0.0:
            submit_metadata["decision_spread_bps"] = (
                (float(submit_ask_at_arrival) - float(submit_bid_at_arrival))
                / float(spread_mid)
                * 10_000.0
            )
    intent_contract = _intent_contract(
        intent,
        submit_metadata,
        decision_trace_id=decision_trace_id_for_order,
    )
    # Read before the submit path runs; TCA submit_ts falls back to it when
    # the engine reports no broker send time. ``now`` is the cycle clock
    # shared by every order of the cycle.
    submit_attempt_ts = datetime.now(UTC)
    try:
        order = submit_order_func(
            runtime,
            symbol,
            abs(delta_shares),
            side,
            price=order_price,
            client_order_id=client_order_id,
            expected_net_edge_bps=expected_net_edge_bps,
            model_id=model_id_for_order or None,
            model_version=model_version_for_order or None,
            config_snapshot_hash=config_snapshot_hash_for_order or None,
            dataset_hash=dataset_hash_for_order or None,
            feature_version=feature_version_for_order or None,
            model_artifact_hash=model_artifact_hash_for_order or None,
            policy_hash=policy_hash_for_order or None,
            decision_trace_id=decision_trace_id_for_order or None,
            annotations=(submit_annotations or None),
            price_hint=float(submit_arrival_price) if submit_arrival_price is not None else float(price),
            metadata=(submit_metadata or None),
            **submit_extra,
        )
    except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
        error_info = classify_exception_func(exc, dependency="broker_submit", symbol=symbol)
        breakers.record_failure("broker_submit", error_info)
        handle_error_func(error_info, state=state, ctx=runtime, symbol=symbol)
        submit_open_reason = breakers.open_reason("broker_submit")
        if quarantine_enabled and quarantine_manager is not None:
            reject_counts = getattr(state, "_quarantine_reject_counts", None)
            if not isinstance(reject_counts, dict):
                reject_counts = {}
                setattr(state, "_quarantine_reject_counts", reject_counts)
            if error_info.category is ErrorCategory.ORDER_REJECTED:
                reject_counts[symbol] = int(reject_counts.get(symbol, 0)) + 1
                reject_trigger = float(get_env("AI_TRADING_QUARANTINE_REJECT_RATE_TRIGGER", 0.15, cast=float))
                min_trades = int(get_env("AI_TRADING_QUARANTINE_MIN_TRADES", 12, cast=int))
                reject_threshold = max(1, int(round(reject_trigger * min_trades)))
                if reject_counts[symbol] >= reject_threshold:
                    trigger_quarantine_func(
                        manager=quarantine_manager,
                        symbol=symbol,
                        sleeve=net_target.proposals[0].sleeve if net_target.proposals else None,
                        reason="ORDER_REJECT_RATE",
                        metrics_snapshot={
                            "reject_count": reject_counts[symbol],
                            "threshold": reject_threshold,
                            "trigger": reject_trigger,
                        },
                    )
            breaker_threshold = int(get_env("AI_TRADING_QUARANTINE_BREAKER_OPEN_COUNT", 2, cast=int))
            if submit_open_reason and breaker_threshold > 0:
                breaker_counts = getattr(state, "_quarantine_breaker_open_counts", None)
                if not isinstance(breaker_counts, dict):
                    breaker_counts = {}
                    setattr(state, "_quarantine_breaker_open_counts", breaker_counts)
                breaker_counts[symbol] = int(breaker_counts.get(symbol, 0)) + 1
                if breaker_counts[symbol] >= breaker_threshold:
                    trigger_quarantine_func(
                        manager=quarantine_manager,
                        symbol=symbol,
                        sleeve=net_target.proposals[0].sleeve if net_target.proposals else None,
                        reason="BREAKER_OPEN_COUNT",
                        metrics_snapshot={
                            "breaker_open_count": breaker_counts[symbol],
                            "threshold": breaker_threshold,
                            "breaker_reason": submit_open_reason,
                        },
                    )
        if submit_open_reason and bool(get_env("AI_TRADING_CANCEL_ALL_ON_SUBMIT_BREAKER", False, cast=bool)):
            cancel_result = cancel_all_open_orders_oms_func(runtime)
            logger.warning(
                "CANCEL_ALL_TRIGGERED",
                extra={
                    "reason_code": submit_open_reason,
                    "cancelled": cancel_result.cancelled,
                    "failed": cancel_result.failed,
                },
            )
        reason_code = str(error_info.reason_code)
        record_auth_forbidden_cooldown_func(
            state,
            symbol=symbol,
            side=side,
            reason=reason_code,
            now=now,
        )
        return NettingSubmitExecutionResult(
            status="blocked",
            gates_added=(reason_code,),
            attempted_increment=1,
            submitted_increment=0,
            metrics=None,
            tca_record=None,
            order_payload=None,
            decision_trace_id=None,
            order_intent_contract=intent_contract,
            terminal_stage="broker_submit",
            terminal_reason=reason_code,
            terminal_detail=str(exc),
            terminal_context={
                "error_category": str(getattr(error_info.category, "value", error_info.category)),
                "breaker_open_reason": submit_open_reason,
            },
        )

    if order is None:
        submit_outcome = _last_submit_outcome(runtime)
        submit_none_reason = resolve_submit_none_reason_func(runtime)
        record_auth_forbidden_cooldown_func(
            state,
            symbol=symbol,
            side=side,
            reason=submit_none_reason,
            now=now,
        )
        attempted_increment = 0 if submit_none_reason in {"CYCLE_DUPLICATE_INTENT", "DUPLICATE_INTENT"} else 1
        return NettingSubmitExecutionResult(
            status="blocked",
            gates_added=(submit_none_reason,),
            attempted_increment=attempted_increment,
            submitted_increment=0,
            metrics=None,
            tca_record=None,
            order_payload=None,
            decision_trace_id=None,
            order_intent_contract=intent_contract,
            terminal_stage="submit_runtime",
            terminal_reason=submit_none_reason,
            terminal_detail=(
                str(submit_outcome.get("detail"))
                if submit_outcome.get("detail") not in (None, "")
                else None
            ),
            terminal_context=_terminal_context_from_outcome(submit_outcome),
        )

    order_submit_ts, order_submit_ts_source = _order_submit_time(order, submit_attempt_ts)
    order_state = normalize_submitted_order_func(
        order,
        delta_shares=int(delta_shares),
        extract_order_value=extract_order_value_func,
        extract_order_fill_timestamp=extract_order_fill_timestamp_func,
        normalize_order_status_token=normalize_order_status_token_func,
        safe_float=safe_float,
        has_persistable_fill=has_persistable_fill_func,
    )
    execution_metadata = dict(submit_metadata)
    execution_metadata["client_order_id"] = str(
        extract_order_value_func(order, "client_order_id") or client_order_id
    )
    broker_order_id = getattr(order_state, "broker_order_id", None)
    if broker_order_id in (None, ""):
        broker_order_id = extract_order_value_func(
            order,
            "id",
            "order_id",
            "broker_order_id",
        )
    if broker_order_id not in (None, ""):
        execution_metadata["broker_order_id"] = str(broker_order_id)
        execution_metadata["order_id"] = str(broker_order_id)
    intent_contract = _intent_contract(
        intent,
        execution_metadata,
        decision_trace_id=decision_trace_id_for_order,
    )
    for destination_key, source_keys in (
        ("order_type", ("type", "order_type")),
        ("time_in_force", ("time_in_force", "tif")),
        ("venue", ("exchange", "venue", "route")),
    ):
        value = extract_order_value_func(order, *source_keys)
        if value not in (None, ""):
            execution_metadata[destination_key] = str(
                getattr(value, "value", value)
            ).strip()
    # A passive paper sample is priced from the submit path's own quote, which
    # can differ from this order's arrival quote; its TCA row names both.
    quote_at_submit = _last_submit_outcome(runtime).get("paper_sampling_quote_at_submit")
    if (
        isinstance(quote_at_submit, Mapping)
        and quote_at_submit.get("client_order_id") == client_order_id
    ):
        for source_key, destination_key in (
            ("bid", "paper_sampling_bid_at_submit"),
            ("ask", "paper_sampling_ask_at_submit"),
            ("quote_age_ms", "paper_sampling_quote_age_ms_at_submit"),
        ):
            quote_value = safe_float(quote_at_submit.get(source_key))
            if quote_value is not None:
                execution_metadata[destination_key] = float(quote_value)
    status_token = str(getattr(order_state, "status_token", "") or "").strip().lower()
    if status_token in _NON_ACCEPTED_ORDER_STATUSES:
        reason_code = f"BROKER_ORDER_{status_token.upper()}".replace("CANCELLED", "CANCELED")
        record_auth_forbidden_cooldown_func(
            state,
            symbol=symbol,
            side=side,
            reason=reason_code,
            now=now,
        )
        metrics, tca_record = build_order_metrics_and_tca_func(
            symbol=symbol,
            side=side,
            price=float(price),
            delta_shares=int(delta_shares),
            now=now,
            net_target=net_target,
            order=order,
            order_state=order_state,
            submit_arrival_price=submit_arrival_price,
            submit_bid_at_arrival=submit_bid_at_arrival,
            submit_ask_at_arrival=submit_ask_at_arrival,
            submit_mid_at_arrival=submit_mid_at_arrival,
            submit_quote_source=submit_quote_source,
            candidate_expected_net_edge=candidate_expected_net_edge,
            candidate_expected_capture=candidate_expected_capture,
            get_regime_signal_profile_func=get_regime_signal_profile_func,
            normalize_quote_source_token_func=normalize_quote_source_token_func,
            resolve_quote_proxy_source_func=resolve_quote_proxy_source_func,
            resolved_tca_path_func=resolved_tca_path_func,
            write_tca_record_func=write_tca_record_func,
            session_bucket_from_ts_func=session_bucket_from_ts_func,
            compute_attribution_metrics_func=compute_attribution_metrics_func,
            safe_float=safe_float,
            logger=logger,
            order_lineage_metadata=execution_metadata,
            submit_ts=order_submit_ts,
            submit_ts_source=order_submit_ts_source,
            submit_attempt_ts=submit_attempt_ts,
        )
        return NettingSubmitExecutionResult(
            status=status_token,
            gates_added=(reason_code,),
            attempted_increment=1,
            submitted_increment=0,
            metrics=metrics,
            tca_record=tca_record,
            order_payload={
                "client_order_id": client_order_id,
                "broker_order_id": execution_metadata.get("broker_order_id"),
                "correlation_id": execution_metadata.get("correlation_id"),
                "decision_trace_id": decision_trace_id_for_order,
                "side": side,
                "qty": getattr(order_state, "submitted_qty", None),
                "requested_qty": abs(delta_shares),
                "submitted_qty": getattr(order_state, "submitted_qty", None),
                "filled_qty": getattr(order_state, "filled_qty", None),
                "price": price,
                "order_type": execution_metadata.get("order_type"),
                "session_regime": execution_metadata.get("session_regime"),
                "status": getattr(order_state, "status_text", status_token) or status_token,
            },
            decision_trace_id=decision_trace_id_for_order,
            order_intent_contract=intent_contract,
            terminal_stage="broker_response",
            terminal_reason=reason_code,
            terminal_detail=str(
                getattr(order_state, "status_text", status_token) or status_token
            ),
            terminal_context={"broker_status": status_token},
        )
    breakers.record_success("broker_submit")
    record_successful_submission_func(
        ledger=ledger,
        state=state,
        symbol=symbol,
        client_order_id=client_order_id,
        bar_ts=net_target.bar_ts,
        delta_shares=int(delta_shares),
        side=side,
        price=float(price),
        now=now,
        order_state=order_state,
        proposals=net_target.proposals,
        intended_limit_price=limit_price,
    )
    metrics, tca_record = build_order_metrics_and_tca_func(
        symbol=symbol,
        side=side,
        price=float(price),
        delta_shares=int(delta_shares),
        now=now,
        net_target=net_target,
        order=order,
        order_state=order_state,
        submit_arrival_price=submit_arrival_price,
        submit_bid_at_arrival=submit_bid_at_arrival,
        submit_ask_at_arrival=submit_ask_at_arrival,
        submit_mid_at_arrival=submit_mid_at_arrival,
        submit_quote_source=submit_quote_source,
        candidate_expected_net_edge=candidate_expected_net_edge,
        candidate_expected_capture=candidate_expected_capture,
        get_regime_signal_profile_func=get_regime_signal_profile_func,
        normalize_quote_source_token_func=normalize_quote_source_token_func,
        resolve_quote_proxy_source_func=resolve_quote_proxy_source_func,
        resolved_tca_path_func=resolved_tca_path_func,
        write_tca_record_func=write_tca_record_func,
        session_bucket_from_ts_func=session_bucket_from_ts_func,
        compute_attribution_metrics_func=compute_attribution_metrics_func,
        safe_float=safe_float,
        logger=logger,
        order_lineage_metadata=execution_metadata,
        submit_ts=order_submit_ts,
        submit_ts_source=order_submit_ts_source,
        submit_attempt_ts=submit_attempt_ts,
    )
    return NettingSubmitExecutionResult(
        status="submitted",
        gates_added=("OK_TRADE",),
        attempted_increment=1,
        submitted_increment=1,
        metrics=metrics,
        tca_record=tca_record,
        order_payload={
            "client_order_id": client_order_id,
            "broker_order_id": execution_metadata.get("broker_order_id"),
            "correlation_id": execution_metadata.get("correlation_id"),
            "decision_trace_id": decision_trace_id_for_order,
            "side": side,
            "qty": getattr(order_state, "submitted_qty", None),
            "requested_qty": abs(delta_shares),
            "submitted_qty": getattr(order_state, "submitted_qty", None),
            "filled_qty": getattr(order_state, "filled_qty", None),
            "price": price,
            "order_type": execution_metadata.get("order_type"),
            "session_regime": execution_metadata.get("session_regime"),
            "status": order_state.status_text if order_state.status_text else None,
        },
        decision_trace_id=decision_trace_id_for_order,
        order_intent_contract=intent_contract,
        terminal_stage="submitted",
        terminal_reason="OK_TRADE",
        terminal_detail=None,
        terminal_context={"broker_status": str(order_state.status_text or "")},
    )
