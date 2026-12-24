"""Non-netting submit runtime used by the execution service facade."""

from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

import importlib
import math
import types
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Mapping

from ai_trading.core.execution_guards import account_risk_metrics, build_pretrade_validation_cfg
from ai_trading.core.execution_intent import (
    ExecutionIntentContext,
    build_execution_intent_context,
)
from ai_trading.core.evidence_lineage import normalize_evidence_timestamp
from ai_trading.oms.ledger import LedgerEntry, OrderLedger
from ai_trading.oms.pretrade import safe_validate_pretrade
from ai_trading.runtime.artifacts import resolve_runtime_artifact_path
from ai_trading.runtime.paper_sampling import (
    evaluate_paper_sampling_order,
    release_paper_sampling_order,
    reserve_paper_sampling_order,
)

# Max gap (bps of the arrival bid) between arrival and submit-time bids for a passive sample.
_PASSIVE_SAMPLING_ARRIVAL_BID_TOLERANCE_BPS = 10.0


def _mapping_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return {}
    try:
        return dict(value)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        return {}


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return float(parsed)


def _canonical_intent_side(side: str) -> str | None:
    normalized = str(side or "").strip().lower()
    if normalized in {"sell_short", "short"}:
        return "sell_short"
    if normalized in {"sell", "exit"}:
        return "sell"
    if normalized in {"buy", "long", "buy_to_cover", "cover"}:
        return "buy"
    return None


def _is_opening_trade(*, side: str, current_qty: int) -> bool:
    normalized = str(side or "").strip().lower()
    if normalized in {"sell_short", "short"}:
        return True
    if normalized in {"buy_to_cover", "cover"}:
        return False
    if normalized in {"sell", "exit"}:
        return int(current_qty) <= 0
    return int(current_qty) >= 0


def _is_reducing_trade(*, side: str, current_qty: int, exec_kwargs: Mapping[str, Any]) -> bool:
    if bool(exec_kwargs.get("closing_position") or exec_kwargs.get("reduce_only")):
        return True
    normalized = str(side or "").strip().lower()
    if normalized in {"sell", "exit"}:
        return int(current_qty) > 0
    if normalized in {"buy_to_cover", "cover"}:
        return int(current_qty) < 0
    if normalized == "buy":
        return int(current_qty) < 0
    return False


def _quote_spread_bps(
    *,
    bid: float | None,
    ask: float | None,
    reference_price: float,
) -> float:
    if bid is None or ask is None or reference_price <= 0.0:
        return 0.0
    spread = float(ask) - float(bid)
    if spread <= 0.0:
        return 0.0
    return max((spread / float(reference_price)) * 10_000.0, 0.0)


def _first_execution_value(exec_kwargs: Mapping[str, Any], *keys: str) -> Any:
    sources = (
        exec_kwargs,
        _mapping_dict(exec_kwargs.get("metadata")),
        _mapping_dict(exec_kwargs.get("annotations")),
    )
    for source in sources:
        for key in keys:
            value = source.get(key)
            if value not in (None, ""):
                return value
    return None


def _resolve_execution_lineage(exec_kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    execution_model_lineage = {
        "model_id": exec_kwargs.get("model_id"),
        "model_version": exec_kwargs.get("model_version"),
        "dataset_hash": exec_kwargs.get("dataset_hash"),
        "feature_version": exec_kwargs.get("feature_version"),
        "model_artifact_hash": exec_kwargs.get("model_artifact_hash"),
    }
    config_snapshot = {
        "config_snapshot_hash": exec_kwargs.get("config_snapshot_hash"),
        "effective_policy_hash": exec_kwargs.get("policy_hash"),
    }
    for key in (
        "strategy_id",
        "opportunity_key",
        "session_regime",
        "session_bucket",
        "market_regime",
        "regime_profile",
        "volatility_regime",
        "trend_regime",
        "execution_profile",
    ):
        value = _first_execution_value(exec_kwargs, key)
        if value not in (None, ""):
            config_snapshot[key] = value
    return execution_model_lineage, config_snapshot


def _resolve_order_ledger(be: Any, cfg: Any) -> Any:
    execution_mode = str(getattr(cfg, "execution_mode", "sim") or "sim").strip().lower()
    if execution_mode == "live":
        if getattr(be.state, "_oms_ledger", None) is not None:
            setattr(be.state, "_oms_ledger", None)
        be.emit_once(
            be.logger,
            "OMS_LEDGER_DISABLED_LIVE",
            "info",
            "Live execution disables JSONL OMS ledger side paths; intent store is authoritative",
        )
        return None
    if not bool(getattr(cfg, "ledger_enabled", False)):
        if getattr(be.state, "_oms_ledger", None) is not None:
            setattr(be.state, "_oms_ledger", None)
        return None
    ledger = getattr(be.state, "_oms_ledger", None)
    if ledger is not None:
        return ledger
    ledger_path = resolve_runtime_artifact_path(
        str(getattr(cfg, "ledger_path", "runtime/oms_ledger.jsonl")),
        default_relative=str(getattr(cfg, "ledger_path", "runtime/oms_ledger.jsonl")),
    )
    ledger = OrderLedger(
        str(ledger_path),
        float(getattr(cfg, "ledger_lookback_hours", 24.0)),
    )
    setattr(be.state, "_oms_ledger", ledger)
    return ledger


def _record_skip_submit(
    be: Any,
    *,
    symbol: str,
    side: str,
    reason: str,
    detail: str | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    skip_handler = getattr(be._exec_engine, "_skip_submit", None)
    if not callable(skip_handler):
        return
    try:
        skip_handler(
            symbol=symbol,
            side=side,
            reason=reason,
            detail=detail,
            context=dict(context or {}),
        )
        outcome = getattr(be._exec_engine, "_last_submit_outcome", None)
        if isinstance(outcome, dict) and context:
            outcome["context"] = dict(context)
            paper_sampling = context.get("paper_sampling")
            if isinstance(paper_sampling, Mapping):
                outcome["paper_sampling"] = dict(paper_sampling)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        be.logger.debug("SUBMIT_SKIP_HANDLER_FAILED", exc_info=True)


def _attach_paper_sampling_outcome(
    be: Any,
    telemetry: Mapping[str, Any],
) -> None:
    outcome = getattr(be._exec_engine, "_last_submit_outcome", None)
    if not isinstance(outcome, dict):
        return
    outcome["paper_sampling"] = dict(telemetry)
    context = outcome.get("context")
    merged_context = dict(context) if isinstance(context, Mapping) else {}
    merged_context["paper_sampling"] = dict(telemetry)
    outcome["context"] = merged_context


def _attach_passive_quote_at_submit(be: Any, quote: Mapping[str, Any]) -> None:
    """Name the quote an admitted passive sample was priced from.

    The netting submit path copies it to the order's TCA row beside the
    arrival quote when its ``client_order_id`` is that order's. The engine
    reports the age at broker submission as ``quote_age_ms``.
    """
    outcome = getattr(be._exec_engine, "_last_submit_outcome", None)
    if isinstance(outcome, dict):
        quote_at_submit = dict(quote)
        quote_age_ms = _safe_float(outcome.get("recorded_quote_age_ms"))
        if quote_age_ms is not None:
            quote_at_submit["quote_age_ms"] = quote_age_ms
        outcome["paper_sampling_quote_at_submit"] = quote_at_submit


def _resolved_submit_runtime(be: Any, ctx: Any) -> Any:
    if hasattr(ctx, "execution_engine") or hasattr(ctx, "exec_engine"):
        return ctx
    return types.SimpleNamespace(execution_engine=be._exec_engine, exec_engine=be._exec_engine)


def _attach_order_identity(order: Any, *, client_order_id: str) -> None:
    if isinstance(order, dict):
        order.setdefault("client_order_id", client_order_id)
        return
    try:
        current = getattr(order, "client_order_id", None)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        current = None
    if current not in (None, "", 0):
        return
    try:
        setattr(order, "client_order_id", client_order_id)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        pass


def _attach_order_evidence(order: Any, evidence: Mapping[str, Any]) -> None:
    for key, value in evidence.items():
        if value in (None, ""):
            continue
        if isinstance(order, dict):
            order.setdefault(key, value)
            continue
        try:
            current = getattr(order, key, None)
            if current in (None, ""):
                setattr(order, key, value)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            continue


def _order_field(order: Any, name: str) -> Any:
    """Return ``name`` from the order, else from the broker order it wraps."""

    for candidate in (order, getattr(order, "order", None)):
        if candidate is None:
            continue
        if isinstance(candidate, dict):
            value = candidate.get(name)
        else:
            value = getattr(candidate, name, None)
        if value not in (None, ""):
            return value
    return None


def _record_order_ledger_submission(
    ledger: Any,
    *,
    intent_context: ExecutionIntentContext,
    order: Any,
    qty: int,
    requested_qty: int,
    intended_limit_price: float | None,
    now: datetime,
) -> None:
    """Record the order as sent: the broker's quantity and limit price.

    Falls back to the quantity handed to the execution engine and to the
    limit the submit path was told to send; with neither, ``limit_price`` is
    ``None``. The intent's reference price (often the decision bar close) is
    never recorded as the limit price.
    """
    if ledger is None:
        return
    broker_order_id_raw = _order_field(order, "id")
    broker_status_raw = _order_field(order, "status")
    sent_qty = _safe_float(_order_field(order, "qty"))
    sent_limit_price = _safe_float(_order_field(order, "limit_price"))
    limit_price_source: str | None = "broker_order" if sent_limit_price is not None else None
    if sent_limit_price is None and intended_limit_price is not None:
        sent_limit_price = float(intended_limit_price)
        limit_price_source = "intent"
    try:
        ledger.record(
            LedgerEntry(
                client_order_id=intent_context.client_order_id,
                symbol=str(intent_context.pretrade_intent.symbol),
                bar_ts=intent_context.pretrade_intent.bar_ts.isoformat(),
                qty=sent_qty if sent_qty is not None else float(qty),
                side=str(intent_context.pretrade_intent.side),
                limit_price=sent_limit_price,
                ts=now.isoformat(),
                broker_order_id=(
                    str(broker_order_id_raw).strip()
                    if broker_order_id_raw not in (None, "")
                    else None
                ),
                status=(
                    str(broker_status_raw).strip()
                    if broker_status_raw not in (None, "")
                    else None
                ),
                requested_qty=float(requested_qty),
                limit_price_source=limit_price_source,
            )
        )
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        be_logger = importlib.import_module("ai_trading.core.bot_engine").logger
        be_logger.debug("ORDER_LEDGER_RECORD_FAILED", exc_info=True)


def _resolve_execution_intent_context(
    be: Any,
    *,
    ctx: Any,
    cfg: Any,
    symbol: str,
    qty: int,
    side_norm: str,
    price: float,
    exec_kwargs: Mapping[str, Any],
    urgent_exit: bool = False,
    protective_exit: bool = False,
    exit_reference_price: float | None = None,
    prepare_passive_entry: bool = False,
) -> tuple[ExecutionIntentContext, dict[str, Any], dict[str, Any]]:
    now = datetime.now(UTC)
    current_qty = int(be._current_qty(ctx, symbol))
    opening_trade = _is_opening_trade(side=side_norm, current_qty=current_qty)
    paper_entry = (
        opening_trade and not urgent_exit and not protective_exit
        and str(getattr(cfg, "execution_mode", "")).lower() == "paper"
        and bool(getattr(cfg, "paper_sampling_enabled", False))
    )
    auth_forbidden_retry_after = be._auth_forbidden_cooldown_remaining_seconds(
        be.state,
        symbol=symbol,
        side=side_norm,
        now=now,
    )
    breakers = be._dependency_breakers(be.state)
    broker_submit_allowed = bool(breakers.allow("broker_submit"))
    if (
        prepare_passive_entry and paper_entry and current_qty == 0
        and broker_submit_allowed and auth_forbidden_retry_after <= 0.0
    ):
        # The engine still checks the gate and its expiry after pricing.
        prepare = getattr(be._exec_engine, "prepare_paper_entry_report", None)
        if callable(prepare):
            prepare(symbol)
            # Historical parsing can take seconds. Recheck broker readiness.
            auth_forbidden_retry_after = be._auth_forbidden_cooldown_remaining_seconds(
                be.state, symbol=symbol, side=side_norm, now=datetime.now(UTC),
            )
            broker_submit_allowed = bool(breakers.allow("broker_submit"))
    broker_ready = broker_submit_allowed and auth_forbidden_retry_after <= 0.0
    broker_ready_reason: str | None = None
    broker_cooldown_remaining_sec: float | None = None
    if auth_forbidden_retry_after > 0.0:
        broker_ready_reason = "AUTH_BROKER_HALT_FORBIDDEN_COOLDOWN"
        broker_cooldown_remaining_sec = float(auth_forbidden_retry_after)
    elif not broker_submit_allowed:
        broker_ready_reason = (
            breakers.open_reason("broker_submit") or "CIRCUIT_OPEN_broker_submit"
        )

    (
        submit_quote_source,
        submit_bid_at_arrival,
        submit_ask_at_arrival,
        submit_mid_at_arrival,
        submit_arrival_price,
        submit_quote_ts,
    ) = be._resolve_order_quote_basis(
        ctx,
        **({"strict_timestamp": True} if paper_entry else {}),
        symbol=symbol,
        side=side_norm,
        fallback_price=price,
    )
    execution_model_lineage, config_snapshot = _resolve_execution_lineage(exec_kwargs)
    explicit_client_order_id = str(exec_kwargs.get("client_order_id") or "").strip() or None
    explicit_decision_trace_id = (
        str(exec_kwargs.get("decision_trace_id") or "").strip() or None
    )
    explicit_correlation_id = str(
        _first_execution_value(exec_kwargs, "correlation_id") or ""
    ).strip() or None
    source_timestamp = normalize_evidence_timestamp(
        _first_execution_value(
            exec_kwargs,
            "source_timestamp",
            "source_ts",
            "bar_ts",
        )
    ) or now
    decision_timestamp = normalize_evidence_timestamp(
        _first_execution_value(exec_kwargs, "decision_ts", "decision_timestamp")
    ) or source_timestamp
    resolved_order_type = str(
        _first_execution_value(exec_kwargs, "order_type", "submitted_order_type")
        or ""
    ).strip().lower() or None
    execution_profile = str(
        _first_execution_value(exec_kwargs, "execution_profile", "regime_profile")
        or ""
    ).strip() or None
    intent_side = _canonical_intent_side(side_norm)
    if intent_side is None:
        raise ValueError(f"invalid order side: {side_norm!r}")
    delta_shares = int(qty) if intent_side == "buy" else -int(qty)
    reference_price = float(submit_arrival_price) if submit_arrival_price is not None else float(price)
    spread_bps = _quote_spread_bps(
        bid=submit_bid_at_arrival,
        ask=submit_ask_at_arrival,
        reference_price=reference_price,
    )
    execution_mode = str(
        getattr(ctx, "execution_mode", be.get_env("EXECUTION_MODE", "paper", cast=str))
        or "paper"
    ).strip().lower()
    require_realtime_nbbo_default = execution_mode == "live"
    try:
        require_realtime_nbbo = bool(
            getattr(cfg, "execution_require_realtime_nbbo", require_realtime_nbbo_default)
        )
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        require_realtime_nbbo = require_realtime_nbbo_default
    require_realtime_nbbo = bool(
        require_realtime_nbbo
        and be.get_env("AI_TRADING_ENFORCE_NBBO_FOR_OPENINGS", True, cast=bool)
    )
    kill_switch_active, kill_switch_reason = be._kill_switch_active(cfg)
    quote_fields = (
        submit_bid_at_arrival,
        submit_ask_at_arrival,
        submit_mid_at_arrival,
    )
    quote_quality_ok: bool | None
    if all(value is None for value in quote_fields):
        quote_quality_ok = None
    else:
        quote_quality_ok = all(value is not None for value in quote_fields)
    intent_context = build_execution_intent_context(
        # The lookup can finish after the original snapshot of the clock.
        now=datetime.now(UTC) if paper_entry else now,
        salt=str(getattr(cfg, "seed", "seed")),
        symbol=symbol,
        side=intent_side,
        delta_shares=int(delta_shares),
        price=float(price),
        bar_ts=source_timestamp,
        spread_bps=float(spread_bps),
        liquidity_bucket="NORMAL",
        quote_quality_ok=quote_quality_ok,
        sector=None,
        event_risk=False,
        slo_derisk_details={"rolling_volume": 0.0},
        config_snapshot=config_snapshot,
        execution_model_lineage=execution_model_lineage,
        submit_quote_source=submit_quote_source,
        submit_bid_at_arrival=submit_bid_at_arrival,
        submit_ask_at_arrival=submit_ask_at_arrival,
        submit_mid_at_arrival=submit_mid_at_arrival,
        submit_quote_ts=submit_quote_ts,
        opening_trade=bool(opening_trade),
        require_realtime_nbbo=bool(require_realtime_nbbo),
        kill_switch_active=bool(kill_switch_active),
        kill_switch_reason=kill_switch_reason,
        broker_ready=bool(broker_ready),
        broker_ready_reason=broker_ready_reason,
        broker_cooldown_remaining_sec=broker_cooldown_remaining_sec,
        correlation_id=explicit_correlation_id,
        decision_timestamp=decision_timestamp,
        source_timestamp=source_timestamp,
        order_type=resolved_order_type,
        execution_profile=execution_profile,
    )
    resolved_client_order_id = explicit_client_order_id or intent_context.client_order_id
    resolved_decision_trace_id = (
        explicit_decision_trace_id or intent_context.decision_trace_id
    )
    pretrade_intent = replace(
        intent_context.pretrade_intent,
        position_qty=float(current_qty),
        urgent_exit=bool(urgent_exit),
        protective_exit=bool(urgent_exit and protective_exit),
        exit_reference_price=exit_reference_price if urgent_exit else None,
    )
    if resolved_client_order_id != intent_context.client_order_id:
        pretrade_intent = replace(
            pretrade_intent,
            client_order_id=resolved_client_order_id,
        )
    order_lineage_metadata = dict(intent_context.order_lineage_metadata)
    order_annotations = dict(intent_context.order_annotations)
    if resolved_decision_trace_id:
        order_lineage_metadata["decision_trace_id"] = resolved_decision_trace_id
        order_annotations["decision_trace_id"] = resolved_decision_trace_id
    if resolved_client_order_id:
        order_annotations.setdefault("client_order_id", resolved_client_order_id)
    order_lineage_metadata["correlation_id"] = intent_context.correlation_id
    order_annotations["correlation_id"] = intent_context.correlation_id
    return (
        ExecutionIntentContext(
            client_order_id=resolved_client_order_id,
            decision_trace_id=resolved_decision_trace_id,
            correlation_id=intent_context.correlation_id,
            decision_timestamp=intent_context.decision_timestamp,
            source_timestamp=intent_context.source_timestamp,
            quote_timestamp=intent_context.quote_timestamp,
            pretrade_intent=pretrade_intent,
            order_lineage_metadata=order_lineage_metadata,
            order_annotations=order_annotations,
        ),
        {
            "submit_arrival_price": submit_arrival_price,
            "submit_quote_source": submit_quote_source,
            "submit_bid_at_arrival": submit_bid_at_arrival,
            "submit_ask_at_arrival": submit_ask_at_arrival,
        },
        {
            "auth_forbidden_retry_after_sec": broker_cooldown_remaining_sec,
            "broker_ready_reason": broker_ready_reason,
        },
    )


def submit_order_runtime(
    ctx: Any,
    symbol: str,
    qty: int,
    side: str,
    *,
    price: float | None = None,
    **exec_kwargs: Any,
) -> Any | None:
    """Submit a non-netting order through shared runtime controls."""

    be = importlib.import_module("ai_trading.core.bot_engine")
    exec_kwargs = dict(exec_kwargs)
    # The netting cycle's urgent-exit decision (protective exit or full close).
    # It reaches the pretrade intent and, for an order that reduces the
    # position, the broker call as the ``urgent_exit`` annotation.
    urgent_exit_requested = bool(exec_kwargs.pop("urgent_exit", False))
    protective_exit_requested = bool(exec_kwargs.pop("protective_exit", False))
    exit_reference_price = _safe_float(exec_kwargs.pop("exit_reference_price", None))
    # The netting prelude's account reading for this order (never sent on).
    supplied_account_risk = exec_kwargs.pop("account_risk", None)

    try:
        validated_qty = int(qty)
    except (TypeError, ValueError):
        be.logger.warning(
            "INVALID_QTY_BLOCK",
            extra={"symbol": symbol, "qty": qty, "side": side},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=str(side).lower(),
            reason="INVALID_QTY_BLOCK",
            detail=str(qty),
        )
        return None
    if validated_qty <= 0:
        be.logger.warning(
            "INVALID_QTY_BLOCK",
            extra={"symbol": symbol, "qty": qty, "side": side},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=str(side).lower(),
            reason="INVALID_QTY_BLOCK",
            detail=str(qty),
        )
        return None
    qty = validated_qty
    # The quantity asked for, before the paper-sampling clamp below.
    requested_qty = validated_qty

    annotations = _mapping_dict(exec_kwargs.get("annotations"))
    metadata = _mapping_dict(exec_kwargs.get("metadata"))

    annotation_price_source = (
        annotations.get("price_source")
        or annotations.get("quote_source")
        or annotations.get("fallback_source")
    )
    price_source_label = annotation_price_source
    if price_source_label in (None, ""):
        try:
            price_source_label = be.get_price_source(symbol)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            price_source_label = None
    if annotation_price_source in (None, "") and price_source_label not in (None, ""):
        annotations["price_source"] = price_source_label

    fallback_flag = bool(
        exec_kwargs.get("using_fallback_price")
        or annotations.get("using_fallback_price")
    )
    normalized_price_source = be._normalize_quote_source_token(price_source_label)
    if not fallback_flag and normalized_price_source is not None:
        try:
            fallback_flag = not be._is_primary_price_source(normalized_price_source)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            be.logger.debug("PRICE_SOURCE_FALLBACK_FLAG_PARSE_FAILED", exc_info=True)
    if fallback_flag:
        annotations["using_fallback_price"] = True
        exec_kwargs["using_fallback_price"] = True

    if exec_kwargs.get("expected_net_edge_bps") is None:
        for candidate_key in (
            "expected_net_edge_bps",
            "expected_edge_bps",
            "edge_bps",
            "alpha_edge_bps",
        ):
            candidate = annotations.get(candidate_key)
            parsed = _safe_float(candidate)
            if parsed is not None:
                exec_kwargs["expected_net_edge_bps"] = float(parsed)
                break
    expected_net_edge_for_submit = _safe_float(exec_kwargs.get("expected_net_edge_bps"))
    if expected_net_edge_for_submit is not None:
        annotations.setdefault("expected_net_edge_bps", float(expected_net_edge_for_submit))
        metadata.setdefault("expected_net_edge_bps", float(expected_net_edge_for_submit))

    if exec_kwargs.get("price_hint") is None and price is not None:
        exec_kwargs["price_hint"] = price

    cfg = be._resolve_trading_config(ctx)
    kill_switch, kill_reason = be._kill_switch_active(cfg)
    if kill_switch:
        be.logger.warning(
            "KILL_SWITCH_BLOCK",
            extra={"symbol": symbol, "reason": kill_reason or "kill_switch"},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=str(side).lower(),
            reason="KILL_SWITCH_BLOCK",
            detail=str(kill_reason or "kill_switch"),
        )
        return None

    rth_only = bool(getattr(cfg, "rth_only", True))
    allow_extended = bool(getattr(cfg, "allow_extended", False))
    if (rth_only or not allow_extended) and not be.market_is_open():
        be.logger.warning(
            "MARKET_CLOSED_ORDER_SKIP",
            extra={"symbol": symbol, "reason": "MARKET_CLOSED_BLOCK"},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=str(side).lower(),
            reason="MARKET_HOURS_BLOCK",
            detail="MARKET_CLOSED_BLOCK",
        )
        return None

    if be._exec_engine is None:
        be.logger.error(
            "EXEC_ENGINE_NOT_INITIALIZED",
            extra={"symbol": symbol, "qty": qty, "side": side},
        )
        raise RuntimeError("Execution engine not initialized. Cannot execute orders.")

    if hasattr(be.S, "liquidity_checks_enabled") and be.CFG.liquidity_checks_enabled:
        try:
            from ai_trading.execution.liquidity import LiquidityManager

            lm = LiquidityManager()
            lm.pre_trade_check(
                {"symbol": symbol, "qty": qty, "side": side},
                getattr(ctx, "market_data", None),
            )
        except (
            FileNotFoundError,
            PermissionError,
            IsADirectoryError,
            be.JSONDecodeError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as exc:
            execution_mode = str(getattr(cfg, "execution_mode", "sim") or "sim").lower()
            if execution_mode in {"paper", "live"} and not bool(
                be.get_env("PYTEST_RUNNING", "0", cast=bool)
            ):
                be.logger.error(
                    "LIQUIDITY_PRECHECK_FAILED_BLOCK",
                    extra={
                        "symbol": symbol,
                        "qty": qty,
                        "side": side,
                        "mode": execution_mode,
                        "error": str(exc),
                    },
                )
                _record_skip_submit(
                    be,
                    symbol=symbol,
                    side=str(side).lower(),
                    reason="LIQUIDITY_PRECHECK_FAILED_BLOCK",
                    detail=str(exc),
                )
                return None
            be.logger.warning("Liquidity checks failed open-loop: %s", exc)

    side_norm = str(side).lower().strip()
    intent_side = _canonical_intent_side(side_norm)
    if intent_side is None:
        be.logger.warning(
            "INVALID_ORDER_SIDE_BLOCK",
            extra={"symbol": symbol, "qty": qty, "side": side},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=side_norm or "unknown",
            reason="INVALID_ORDER_SIDE_BLOCK",
            detail=str(side),
        )
        return None
    if side_norm in ("sell_short", "short"):
        core_side = be.CoreOrderSide.SELL_SHORT
    elif side_norm in ("sell", "exit"):
        core_side = be.CoreOrderSide.SELL
    else:
        core_side = be.CoreOrderSide.BUY

    cycle_intent_compaction_enabled = bool(
        be.get_env("AI_TRADING_CYCLE_INTENT_COMPACTION_ENABLED", True, cast=bool)
    )
    if cycle_intent_compaction_enabled and bool(getattr(be.state, "running", False)):
        if not be._reserve_cycle_submit_intent(
            be.state,
            symbol=symbol,
            side=side_norm,
        ):
            normalized_side = be._normalize_submit_side(side_norm) or side_norm
            compaction = getattr(be.state, "cycle_submit_compaction", None)
            reserved_count = len(compaction) if isinstance(compaction, set) else 0
            _record_skip_submit(
                be,
                symbol=symbol,
                side=normalized_side,
                reason="cycle_duplicate_intent",
                context={
                    "source": "bot_cycle_compaction",
                    "reserved_intents": int(reserved_count),
                },
            )
            return None

    if price is None:
        price = be.get_latest_price(symbol)
        if not isinstance(price, (int, float)) or price <= 0:
            market_data = getattr(ctx, "market_data", None)
            price = be.get_latest_close(market_data) if market_data is not None else 0.0
    price_value = _safe_float(price)
    if price_value is None or price_value <= 0.0:
        be.logger.warning(
            "INVALID_PRICE_BLOCK",
            extra={"symbol": symbol, "side": side, "price": price},
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=str(side).lower(),
            reason="INVALID_PRICE_BLOCK",
            detail=str(price),
        )
        return None
    price = float(price_value)

    current_qty = int(be._current_qty(ctx, symbol))
    reducing_trade = _is_reducing_trade(
        side=side_norm,
        current_qty=current_qty,
        exec_kwargs=exec_kwargs,
    )
    consumes_sampling_slot = not reducing_trade
    if reducing_trade:
        exec_kwargs.setdefault("closing_position", True)
        exec_kwargs.setdefault("reduce_only", True)
        annotations.setdefault("closing_position", True)
        annotations.setdefault("reduce_only", True)
        if urgent_exit_requested:
            # The broker call sends an urgent exit at its urgent-exit limit
            # (the price passed here), not at the arrival touch.
            annotations["urgent_exit"] = True

    sampling_decision = evaluate_paper_sampling_order(
        cfg,
        symbol=symbol,
        side=side_norm,
        qty=int(max(qty, 0)),
        price=price,
        consumes_daily_slot=consumes_sampling_slot,
    )
    sampling_telemetry: dict[str, Any] = {
        "evaluated": True,
        "enabled": bool(sampling_decision.enabled),
        "allowed": bool(sampling_decision.allowed),
        "evaluation_reason": str(sampling_decision.reason),
        "reserved": False,
        "admitted": False,
        "released": False,
        "consumes_daily_slot": bool(consumes_sampling_slot),
        "requested_qty": int(max(qty, 0)),
        "adjusted_qty": int(sampling_decision.qty),
    }
    rule_paper_sampling = (
        str(metadata.get("evidence_partition") or "").strip().lower()
        == "rule_paper_sampling"
    )
    if rule_paper_sampling and not sampling_decision.enabled:
        _record_skip_submit(
            be,
            symbol=symbol,
            side=side_norm,
            reason="RULE_SAMPLER_REQUIRES_PAPER_SAMPLING",
            detail=str(sampling_decision.reason),
            context={"paper_sampling": sampling_telemetry},
        )
        return None
    if rule_paper_sampling:
        evidence_firewall = {
            "evidence_partition": "rule_paper_sampling",
            "research_only": True,
            "promotion_eligible": False,
            "model_authority": False,
            "runtime_authority": False,
            "promotion_authority": False,
            "live_money_authority": False,
        }
        annotations.update(evidence_firewall)
        metadata.update(evidence_firewall)
    if sampling_decision.enabled:
        if not sampling_decision.allowed:
            be.logger.warning(
                sampling_decision.reason,
                extra=sampling_decision.details,
            )
            _record_skip_submit(
                be,
                symbol=symbol,
                side=side_norm,
                reason=sampling_decision.reason,
                detail=str(sampling_decision.details.get("reason") or sampling_decision.reason),
                context={
                    **sampling_decision.details,
                    "paper_sampling": sampling_telemetry,
                },
            )
            return None
        qty = int(sampling_decision.qty)
        annotations["paper_sampling"] = True
        annotations["paper_sampling_consumes_daily_slot"] = bool(consumes_sampling_slot)
        annotations["paper_sampling_requested_qty"] = int(
            sampling_decision.details.get("requested_qty", qty)
        )
        annotations["paper_sampling_adjusted_qty"] = qty

    intent_context, submit_snapshot, broker_snapshot = _resolve_execution_intent_context(
        be,
        ctx=ctx,
        cfg=cfg,
        symbol=symbol,
        qty=int(max(qty, 0)),
        side_norm=side_norm,
        price=float(price),
        exec_kwargs=exec_kwargs,
        # Exit relaxations apply only to an order that reduces the position.
        urgent_exit=urgent_exit_requested and reducing_trade,
        protective_exit=protective_exit_requested and reducing_trade,
        exit_reference_price=exit_reference_price,
        prepare_passive_entry=bool(
            sampling_decision.enabled and consumes_sampling_slot
            and intent_side == "buy" and getattr(cfg, "paper_sampling_passive_only", True)
            and not urgent_exit_requested and not protective_exit_requested
        ),
    )
    ledger = _resolve_order_ledger(be, cfg)
    rate_limiter = be._pretrade_rate_limiter(be.state)
    pretrade_cfg, _, _ = build_pretrade_validation_cfg(cfg, thin_liquidity=False)
    # A netting order was measured once, at its prelude check; this check
    # judges the same reading instead of asking the broker again.
    account_risk = (
        dict(supplied_account_risk)
        if isinstance(supplied_account_risk, Mapping)
        else account_risk_metrics(be, ctx, now=datetime.now(UTC))
    )
    allowed, pretrade_reason, pretrade_details = safe_validate_pretrade(
        replace(
            intent_context.pretrade_intent,
            daily_loss_pct=account_risk.get("daily_loss_pct"),
            daily_loss_abs=account_risk.get("daily_loss_abs"),
            intraday_drawdown=account_risk.get("intraday_drawdown"),
        ),
        cfg=pretrade_cfg,
        ledger=ledger,
        rate_limiter=rate_limiter,
    )
    if not allowed:
        be.logger.warning(
            pretrade_reason,
            extra={
                "symbol": symbol,
                "side": side_norm,
                **pretrade_details,
            },
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=side_norm,
            reason=pretrade_reason,
            detail=str(pretrade_details.get("reason") or pretrade_reason),
            context={
                **pretrade_details,
                "paper_sampling": sampling_telemetry,
            },
        )
        return None

    passive_sampling_limit: float | None = None
    passive_sampling_quote: dict[str, Any] | None = None
    passive_sampling_required = bool(
        sampling_decision.enabled
        and consumes_sampling_slot
        and getattr(cfg, "paper_sampling_passive_only", True)
    )
    if passive_sampling_required:
        if intent_side != "buy":
            details: dict[str, Any] = {
                "symbol": str(symbol).strip().upper(),
                "side": side_norm,
                "policy": "passive_only",
            }
            be.logger.warning("PAPER_SAMPLING_SHORT_BLOCK", extra=details)
            _record_skip_submit(
                be,
                symbol=symbol,
                side=side_norm,
                reason="PAPER_SAMPLING_SHORT_BLOCK",
                detail="opening paper samples must be long-only",
                context={**details, "paper_sampling": sampling_telemetry},
            )
            return None
        passive_bid = _safe_float(submit_snapshot.get("submit_bid_at_arrival"))
        passive_ask = _safe_float(submit_snapshot.get("submit_ask_at_arrival"))
        if (
            passive_bid is None
            or passive_ask is None
            or passive_bid <= 0.0
            or passive_ask <= passive_bid
        ):
            details = {
                "symbol": str(symbol).strip().upper(),
                "side": side_norm,
                "quote_source": submit_snapshot.get("submit_quote_source"),
                "bid": passive_bid,
                "ask": passive_ask,
                "policy": "passive_only",
            }
            be.logger.warning("PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK", extra=details)
            _record_skip_submit(
                be,
                symbol=symbol,
                side=side_norm,
                reason="PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK",
                detail="valid unlocked bid/ask required for passive sampling",
                context={**details, "paper_sampling": sampling_telemetry},
            )
            return None
        # The caller's arrival quote (the netting prelude's) is the one its
        # annotations and TCA row carry; a submit-time quote that disagrees
        # with it is not priced from.
        arrival_quote = _mapping_dict(annotations.get("quote"))
        arrival_bid = _safe_float(arrival_quote.get("bid"))
        arrival_ask = _safe_float(arrival_quote.get("ask"))
        if (
            arrival_bid is not None
            and arrival_ask is not None
            and arrival_bid > 0.0
            and arrival_ask > arrival_bid
        ):
            # Rounded so a gap of exactly the tolerance is not lost to float noise.
            pricing_bid_vs_arrival_bps = round(
                (passive_bid - arrival_bid) / arrival_bid * 10_000.0, 6
            )
            if abs(pricing_bid_vs_arrival_bps) > _PASSIVE_SAMPLING_ARRIVAL_BID_TOLERANCE_BPS:
                details = {
                    "symbol": str(symbol).strip().upper(),
                    "side": side_norm,
                    "quote_check": "quote_disagrees_with_arrival",
                    "quote_source": submit_snapshot.get("submit_quote_source"),
                    "pricing_bid": passive_bid,
                    "pricing_ask": passive_ask,
                    "arrival_bid": arrival_bid,
                    "arrival_ask": arrival_ask,
                    "pricing_bid_vs_arrival_bps": pricing_bid_vs_arrival_bps,
                    "tolerance_bps": _PASSIVE_SAMPLING_ARRIVAL_BID_TOLERANCE_BPS,
                    "policy": "passive_only",
                }
                be.logger.warning("PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK", extra=details)
                _record_skip_submit(
                    be,
                    symbol=symbol,
                    side=side_norm,
                    reason="PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK",
                    detail="quote_disagrees_with_arrival",
                    context={**details, "paper_sampling": sampling_telemetry},
                )
                return None
        passive_sampling_limit = float(passive_bid)
        # The engine reads annotations["quote"] as this order's quote; it is
        # the quote the limit is priced from, not the caller's arrival quote.
        pricing_quote = _mapping_dict(intent_context.order_annotations.get("quote"))
        pricing_quote.update({"bid": float(passive_bid), "ask": float(passive_ask)})
        if "approved_max_age_ms" in pretrade_details:
            pricing_quote["approved_max_age_ms"] = pretrade_details["approved_max_age_ms"]
        annotations["quote"] = pricing_quote
        passive_sampling_quote = {
            "client_order_id": intent_context.client_order_id,
            "bid": float(passive_bid),
            "ask": float(passive_ask),
        }
        annotations.update(
            {
                "paper_sampling_policy": "passive_only",
                "paper_sampling_order_type": "limit",
                "paper_sampling_time_in_force": "day",
                "paper_sampling_limit_price": passive_sampling_limit,
                "paper_sampling_quote_source": submit_snapshot.get(
                    "submit_quote_source"
                ),
            }
        )

    sampling_reservation = reserve_paper_sampling_order(
        cfg,
        symbol=symbol,
        side=side_norm,
        qty=int(qty),
        price=price,
        consumes_daily_slot=consumes_sampling_slot,
        regime=str(
            annotations.get("market_regime")
            or submit_snapshot.get("market_regime")
            or "unknown"
        ),
    )
    if sampling_reservation.enabled and not sampling_reservation.allowed:
        sampling_telemetry["reservation_reason"] = str(sampling_reservation.reason)
        be.logger.warning(
            sampling_reservation.reason,
            extra=sampling_reservation.details,
        )
        _record_skip_submit(
            be,
            symbol=symbol,
            side=side_norm,
            reason=sampling_reservation.reason,
            detail=str(sampling_reservation.details.get("reason") or sampling_reservation.reason),
            context={
                **sampling_reservation.details,
                "paper_sampling": sampling_telemetry,
            },
        )
        return None
    sampling_reservation_token = str(
        sampling_reservation.details.get("reservation_token") or ""
    ).strip() or None
    if sampling_reservation_token is not None:
        sampling_telemetry.update(
            {
                "reserved": True,
                "reservation_reason": str(sampling_reservation.reason),
                "reservation_token": sampling_reservation_token,
            }
        )
        annotations["paper_sampling_reservation_token"] = sampling_reservation_token
        metadata["paper_sampling_reservation_token"] = sampling_reservation_token
    annotations["paper_sampling_state"] = dict(sampling_telemetry)
    metadata["paper_sampling_state"] = dict(sampling_telemetry)

    merged_annotations = dict(intent_context.order_annotations)
    merged_annotations.update(annotations)
    if fallback_flag:
        merged_annotations["using_fallback_price"] = True

    merged_metadata = dict(intent_context.order_lineage_metadata)
    merged_metadata.update(metadata)
    merged_metadata["correlation_id"] = intent_context.correlation_id
    merged_annotations["correlation_id"] = intent_context.correlation_id
    if passive_sampling_limit is not None:
        merged_metadata["order_type"] = "limit"
        merged_annotations["order_type"] = "limit"

    engine_kwargs = dict(exec_kwargs)
    engine_kwargs["annotations"] = merged_annotations
    if merged_metadata:
        engine_kwargs["metadata"] = merged_metadata
    else:
        engine_kwargs.pop("metadata", None)
    engine_kwargs.setdefault("client_order_id", intent_context.client_order_id)
    engine_kwargs.setdefault("decision_trace_id", intent_context.decision_trace_id)
    engine_kwargs.setdefault("correlation_id", intent_context.correlation_id)
    engine_kwargs.setdefault(
        "source_timestamp",
        intent_context.source_timestamp.isoformat(),
    )
    engine_kwargs.setdefault(
        "decision_ts",
        intent_context.decision_timestamp.isoformat(),
    )
    if intent_context.quote_timestamp is not None:
        engine_kwargs.setdefault(
            "quote_timestamp",
            intent_context.quote_timestamp.isoformat(),
        )
    if sampling_reservation_token is not None:
        engine_kwargs["paper_sampling_reservation_token"] = sampling_reservation_token
    engine_kwargs.setdefault(
        "price_hint",
        float(submit_snapshot.get("submit_arrival_price") or price),
    )
    if passive_sampling_limit is not None:
        # Only the submit quote priced this limit.
        if "quote" in engine_kwargs:
            engine_kwargs["quote"] = merged_annotations["quote"]
        engine_kwargs["order_type"] = "limit"
        engine_kwargs["limit_price"] = float(passive_sampling_limit)
        engine_kwargs["time_in_force"] = "day"

    for lineage_key in (
        "model_id",
        "model_version",
        "config_snapshot_hash",
        "dataset_hash",
        "feature_version",
        "model_artifact_hash",
        "policy_hash",
    ):
        lineage_value = merged_metadata.get(lineage_key)
        if lineage_value not in (None, ""):
            engine_kwargs.setdefault(lineage_key, lineage_value)

    timing_meta = {"symbol": symbol, "side": side_norm, "qty": int(max(qty, 0))}
    runtime_like = _resolved_submit_runtime(be, ctx)
    with be.execution_span(None, **timing_meta):
        order = be._exec_engine.execute_order(
            symbol,
            core_side,
            qty,
            price=price,
            **engine_kwargs,
        )

    if order is None:
        release_paper_sampling_order(
            cfg,
            symbol=symbol,
            side=side_norm,
            consumes_daily_slot=consumes_sampling_slot,
            reservation_token=sampling_reservation_token,
        )
        sampling_telemetry["released"] = bool(sampling_reservation_token)
        sampling_telemetry["release_reason"] = "submit_not_accepted"
        _attach_paper_sampling_outcome(be, sampling_telemetry)
        submit_none_reason = be._resolve_submit_none_reason(runtime_like)
        be._record_auth_forbidden_cooldown(
            be.state,
            symbol=symbol,
            side=side_norm,
            reason=submit_none_reason,
            now=datetime.now(UTC),
        )
        return None

    status_token = be._normalize_order_status_token(
        be._extract_order_value(order, "status")
    )
    if status_token in {"rejected", "canceled", "cancelled", "expired", "done_for_day", "skipped"}:
        release_paper_sampling_order(
            cfg,
            symbol=symbol,
            side=side_norm,
            consumes_daily_slot=consumes_sampling_slot,
            reservation_token=sampling_reservation_token,
        )
        sampling_telemetry["released"] = bool(sampling_reservation_token)
        sampling_telemetry["release_reason"] = f"broker_status:{status_token}"
        _attach_paper_sampling_outcome(be, sampling_telemetry)
        reason_code = f"BROKER_ORDER_{status_token.upper()}".replace("CANCELLED", "CANCELED")
        be._record_auth_forbidden_cooldown(
            be.state,
            symbol=symbol,
            side=side_norm,
            reason=reason_code,
            now=datetime.now(UTC),
        )
        be.logger.warning(
            "BROKER_ORDER_NOT_ACCEPTED",
            extra={"symbol": symbol, "side": side_norm, "status": status_token},
        )
        return None

    sampling_telemetry["admitted"] = True
    merged_annotations["paper_sampling_state"] = dict(sampling_telemetry)
    merged_metadata["paper_sampling_state"] = dict(sampling_telemetry)
    _attach_paper_sampling_outcome(be, sampling_telemetry)
    if passive_sampling_quote is not None:
        _attach_passive_quote_at_submit(be, passive_sampling_quote)
    _attach_order_identity(order, client_order_id=intent_context.client_order_id)
    _attach_order_evidence(
        order,
        {
            **merged_metadata,
            "decision_trace_id": intent_context.decision_trace_id,
            "paper_sampling_reservation_token": sampling_reservation_token,
        },
    )
    _record_order_ledger_submission(
        ledger,
        intent_context=intent_context,
        order=order,
        qty=int(qty),
        requested_qty=int(requested_qty),
        intended_limit_price=_safe_float(engine_kwargs.get("limit_price")),
        now=datetime.now(UTC),
    )
    broker_ready_reason = broker_snapshot.get("broker_ready_reason")
    if broker_ready_reason not in (None, ""):
        be.logger.info(
            "SUBMIT_BROKER_READY_CONTEXT",
            extra={
                "symbol": symbol,
                "side": side_norm,
                "broker_ready_reason": broker_ready_reason,
                "auth_forbidden_retry_after_sec": broker_snapshot.get(
                    "auth_forbidden_retry_after_sec"
                ),
            },
        )
    return order


__all__ = ["submit_order_runtime"]
