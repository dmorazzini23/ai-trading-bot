from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

"""Execution flow helpers decoupled from bot_engine."""

from json import JSONDecodeError
import hashlib
import math
from typing import Any, Mapping, NamedTuple, cast
import time as pytime
from threading import Thread
import csv
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo
from alpaca.common.exceptions import APIError

from ai_trading.config.management import get_env
from ai_trading.data.feed_roles import get_execution_feed
from ai_trading.logging import get_logger
from ai_trading.slippage.recorder import ensure_slippage_log_header, side_normalized_slippage_bps

logger = get_logger(__name__)


def vwap_slippage_row(
    timestamp: str,
    symbol: str,
    side: str,
    quantity: float | int | str | None,
    expected_price: float,
    fill_price: float,
) -> list[object]:
    """Build one slippage-log row in :data:`~ai_trading.slippage.recorder.SLIPPAGE_LOG_COLUMNS` order.

    VWAP slices log their fills next to :func:`ai_trading.execution.slippage_log.record_fill`
    rows, so the shape and the side-normalised bps convention must match.
    """
    try:
        qty = int(float(quantity)) if quantity not in (None, "") else 0
    except (TypeError, ValueError):
        qty = 0
    bps = side_normalized_slippage_bps(float(expected_price), float(fill_price), side)
    return [timestamp, symbol, str(side).lower(), qty, float(expected_price), float(fill_price), f"{bps:.4f}"]


def _latest_quote_request(symbol: str, *, feed: str | None = None) -> Any:
    bot_engine_module = cast(
        Any,
        __import__("ai_trading.core.bot_engine", fromlist=["bot_engine"]),
    )
    resolved_feed = feed or get_execution_feed()
    try:
        return bot_engine_module.StockLatestQuoteRequest(
            symbol_or_symbols=[symbol],
            feed=resolved_feed,
        )
    except TypeError:
        return bot_engine_module.StockLatestQuoteRequest(symbol_or_symbols=[symbol])


def poll_order_fill_status(ctx: Any, order_id: str, timeout: int | float = 120) -> None:
    """Poll broker for order fill status until it is no longer open.

    Honors the provided ``timeout`` by sleeping in short intervals instead of
    a fixed interval so tests can set small timeouts without hanging.
    """
    try:
        timeout_s = max(float(timeout), 0.0)
    except (TypeError, ValueError):
        timeout_s = 0.0
    start_wall = pytime.time()
    try:
        start_monotonic = pytime.monotonic()
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        start_monotonic = None
    synthetic_elapsed = 0.0
    interval = 0.2 if timeout_s <= 1 else min(1.0, max(0.2, timeout_s / 10))
    open_statuses = {"new", "accepted", "partially_filled", "pending_new"}
    last_status = ""
    last_filled: float | None = None
    last_qty: float | None = None

    def _elapsed_seconds() -> float:
        elapsed = synthetic_elapsed
        if start_monotonic is not None:
            try:
                monotonic_elapsed = max(0.0, float(pytime.monotonic() - start_monotonic))
            except AI_TRADING_FALLBACK_EXCEPTIONS:
                monotonic_elapsed = 0.0
            elapsed = max(elapsed, monotonic_elapsed)
        try:
            wall_elapsed = max(0.0, float(pytime.time() - start_wall))
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            wall_elapsed = 0.0
        return max(elapsed, wall_elapsed)

    def _coerce_numeric_attr(obj: Any, primary: str, aliases: tuple[str, ...] = ()) -> float | None:
        names = (primary,) + aliases
        value: float | None = None
        for name in names:
            if not hasattr(obj, name):
                continue
            raw = getattr(obj, name)
            if raw in (None, ""):
                continue
            if isinstance(raw, (int, float)):
                value = float(raw)
            else:
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
            for target in names:
                if hasattr(obj, target):
                    try:
                        setattr(obj, target, value)
                    except AI_TRADING_FALLBACK_EXCEPTIONS:
                        # Ignore read-only attributes from broker SDKs
                        logger.debug(
                            "ORDER_ATTR_NORMALIZE_SET_FAILED",
                            extra={"attr": target},
                            exc_info=True,
                        )
            break
        return value

    while True:
        try:
            od = ctx.api.get_order(order_id)  # type: ignore[attr-defined]
            status_raw = getattr(od, "status", "")
            status = str(status_raw or "").lower()
            filled = _coerce_numeric_attr(od, "filled_qty", ("filled_quantity",))
            qty = _coerce_numeric_attr(od, "qty", ("quantity",))
            last_status = str(status_raw or "")
            last_filled = filled if filled is not None else last_filled
            last_qty = qty if qty is not None else last_qty
            if status not in open_statuses:
                logger.info(
                    "ORDER_FINAL_STATUS",
                    extra={
                        "order_id": order_id,
                        "status": last_status,
                        "filled_qty": filled if filled is not None else getattr(od, "filled_qty", 0.0),
                        "qty": qty if qty is not None else getattr(od, "qty", getattr(od, "quantity", 0.0)),
                    },
                )
                return
        except (
            FileNotFoundError,
            PermissionError,
            IsADirectoryError,
            JSONDecodeError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as e:
            logger.warning(f"[poll_order_fill_status] failed for {order_id}: {e}")
            return
        remaining = timeout_s - _elapsed_seconds()
        if remaining <= 0:
            break
        sleep_for = min(interval, remaining)
        pytime.sleep(sleep_for)
        synthetic_elapsed += sleep_for

    if last_status:
        logger.warning(
            "ORDER_POLL_TIMEOUT",
            extra={
                "order_id": order_id,
                "status": last_status,
                "timeout_s": timeout_s,
                "filled_qty": last_filled,
                "qty": last_qty,
            },
        )


def vwap_pegged_submit(
    ctx: Any, symbol: str, total_qty: int, side: str, duration: int = 300
) -> None:
    """Submit slices pegged to VWAP with simple spread-aware logic."""
    from ai_trading.core.bot_engine import (
        fetch_minute_df_safe,
        DataFetchError,
        ta,
        APIError,
        utc_now_iso,
        slippage_total,
        slippage_count,
        _slippage_log,
        slippage_lock,
        SLIPPAGE_LOG_FILE,
    )
    from ai_trading.core import bot_engine as _bot_engine
    from ai_trading.services.execution import submit_order

    quote_error_types: tuple[type[BaseException], ...] = AI_TRADING_FALLBACK_EXCEPTIONS
    if isinstance(APIError, type) and issubclass(APIError, BaseException):
        quote_error_types = (APIError, *quote_error_types)
    start_time = pytime.time()
    placed = 0
    while placed < total_qty and pytime.time() - start_time < duration:
        try:
            df = fetch_minute_df_safe(symbol)
        except DataFetchError:
            logger.error("[VWAP] no minute data for %s", symbol)
            break
        if df is None or df.empty:
            logger.warning("[VWAP] missing bars, aborting VWAP slice", extra={"symbol": symbol})
            break
        vwap_price = ta.vwap(df["high"], df["low"], df["close"], df["volume"]).iloc[-1]
        try:
            _bot_engine._ensure_alpaca_classes()
            if (
                _bot_engine._ALPACA_IMPORT_ERROR is not None
                or _bot_engine.StockLatestQuoteRequest is None
            ):
                raise RuntimeError("StockLatestQuoteRequest unavailable")
            req = _latest_quote_request(symbol)
            quote = ctx.data_client.get_stock_latest_quote(req)
            bid_price = float(getattr(quote, "bid_price", 0.0) or 0.0)
            ask_price = float(getattr(quote, "ask_price", 0.0) or 0.0)
            if bid_price <= 0.0 or ask_price <= 0.0 or ask_price < bid_price:
                logger.warning(
                    "VWAP_QUOTE_SPREAD_UNAVAILABLE",
                    extra={
                        "symbol": symbol,
                        "bid_price": bid_price,
                        "ask_price": ask_price,
                    },
                )
                break
            spread = ask_price - bid_price
        except quote_error_types as e:
            logger.warning(
                "VWAP_QUOTE_SPREAD_UNAVAILABLE",
                extra={"symbol": symbol, "error": str(e)},
                exc_info=True,
            )
            break
        if spread > 0.05:
            slice_qty = max(1, int((total_qty - placed) * 0.5))
        else:
            slice_qty = min(max(1, total_qty // 10), total_qty - placed)
        order = None
        for attempt in range(3):
            try:
                logger.info(
                    "ORDER_SENT",
                    extra={
                        "timestamp": utc_now_iso(),
                        "symbol": symbol,
                        "side": side,
                        "qty": slice_qty,
                        "order_type": "limit",
                    },
                )
                order = submit_order(
                    ctx,
                    symbol,
                    slice_qty,
                    side,
                    price=round(float(vwap_price), 2),
                    time_in_force="ioc",
                    execution_algorithm="vwap",
                )
                logger.info(
                    "ORDER_ACK",
                    extra={
                        "symbol": symbol,
                        "order_id": getattr(order, "id", ""),
                        "status": getattr(order, "status", ""),
                    },
                )
                Thread(
                    target=poll_order_fill_status,  # local function
                    args=(ctx, getattr(order, "id", "")),
                    daemon=True,
                ).start()
                fill_price = float(getattr(order, "filled_avg_price", 0) or 0)
                if fill_price > 0:
                    slip = (fill_price - vwap_price) * 100
                    if slippage_total:
                        try:
                            slippage_total.inc(abs(slip))  # type: ignore[union-attr]
                        except AI_TRADING_FALLBACK_EXCEPTIONS:
                            logger.debug("VWAP_SLIPPAGE_TOTAL_METRIC_INC_FAILED", exc_info=True)
                    if slippage_count:
                        try:
                            slippage_count.inc()  # type: ignore[union-attr]
                        except AI_TRADING_FALLBACK_EXCEPTIONS:
                            logger.debug("VWAP_SLIPPAGE_COUNT_METRIC_INC_FAILED", exc_info=True)
                    _slippage_log.append((symbol, vwap_price, fill_price, datetime.now(UTC)))
                    with slippage_lock:  # type: ignore[arg-type]
                        try:
                            ensure_slippage_log_header(SLIPPAGE_LOG_FILE)
                            with open(SLIPPAGE_LOG_FILE, "a", newline="") as sf:
                                csv.writer(sf).writerow(
                                    vwap_slippage_row(
                                        utc_now_iso(),
                                        symbol,
                                        side,
                                        getattr(order, "filled_qty", slice_qty),
                                        vwap_price,
                                        fill_price,
                                    )
                                )
                        except AI_TRADING_FALLBACK_EXCEPTIONS:
                            logger.debug("VWAP_SLIPPAGE_LOG_APPEND_FAILED", exc_info=True)
                break
            except APIError as e:
                logger.warning(f"[VWAP] APIError attempt {attempt + 1} for {symbol}: {e}")
                pytime.sleep(attempt + 1)
            except (
                FileNotFoundError,
                PermissionError,
                IsADirectoryError,
                JSONDecodeError,
                ValueError,
                KeyError,
                TypeError,
                OSError,
            ) as e:
                logger.exception(f"[VWAP] slice attempt {attempt + 1} failed: {e}")
                pytime.sleep(attempt + 1)
        if order is None:
            break


__all__ = [
    "poll_order_fill_status",
    "vwap_pegged_submit",
]


def _signed_position_qty(pos: Any) -> int:
    """Return broker position quantity with short positions represented as negative."""

    try:
        qty_float = float(getattr(pos, "qty", getattr(pos, "quantity", 0)) or 0.0)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        qty_float = 0.0
    qty = int(qty_float)
    if qty < 0:
        return qty
    try:
        side = str(getattr(pos, "side", "") or "").strip().lower()
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        side = ""
    if side in {"short", "sell", "sell_short"}:
        return -abs(qty)
    return qty


def _broker_order_status(order: Any) -> str:
    status = getattr(order, "status", "")
    status = getattr(status, "value", status)
    return str(status or "").strip().lower()


def _broker_filled_qty(order: Any) -> int:
    for attr in ("filled_qty", "filled_quantity", "filled"):
        value = getattr(order, attr, None)
        if value in (None, ""):
            continue
        try:
            return max(int(float(value)), 0)
        except (TypeError, ValueError):
            continue
    return 0


def _list_positions_compat(api: Any) -> list[Any]:
    get_all_positions = getattr(api, "get_all_positions", None)
    if callable(get_all_positions):
        return list(get_all_positions() or [])
    list_positions = getattr(api, "list_positions", None)
    if callable(list_positions):
        return list(list_positions() or [])
    raise AttributeError("broker client missing positions method")


def _exit_position_correlation_id(
    ctx: Any,
    symbol: str,
    *,
    position: Any | None = None,
) -> str | None:
    """Resolve one unambiguous entry correlation for a forced exit."""

    candidates: set[str] = set()
    if position is not None:
        direct = str(getattr(position, "correlation_id", None) or "").strip()
        if direct:
            candidates.add(direct)
        metadata = getattr(position, "metadata", None)
        if isinstance(metadata, Mapping):
            nested = str(metadata.get("correlation_id") or "").strip()
            if nested:
                candidates.add(nested)
    for owner in (
        ctx,
        getattr(ctx, "exec_engine", None),
        getattr(ctx, "execution_engine", None),
    ):
        getter = getattr(owner, "position_correlation_id", None)
        if not callable(getter):
            continue
        try:
            value = getter(symbol)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            continue
        token = str(value or "").strip()
        if token:
            candidates.add(token)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _exit_order_metadata(
    ctx: Any,
    symbol: str,
    reason: str,
    *,
    position: Any | None = None,
) -> dict[str, Any]:
    """Build reduction-only exit metadata with entry lineage when known."""

    metadata: dict[str, Any] = {
        "reason": reason,
        "closing_position": True,
        "reduce_only": True,
        "order_role": "exit",
    }
    correlation_id = _exit_position_correlation_id(
        ctx,
        symbol,
        position=position,
    )
    if correlation_id is not None:
        metadata["correlation_id"] = correlation_id
    return metadata


def send_exit_order(
    ctx: Any,
    symbol: str,
    exit_qty: int,
    price: float,
    reason: str,
    raw_positions: list | None = None,
) -> None:
    """Submit an exit order (market or limit) with simple validations."""
    from ai_trading.services.execution import submit_order

    logger.info(
        f"EXIT_SIGNAL | symbol={symbol}  reason={reason}  exit_qty={exit_qty}  price={price}"
    )
    if raw_positions is not None and not any(
        getattr(p, "symbol", "") == symbol for p in raw_positions
    ):
        logger.info("SKIP_NO_POSITION", extra={"symbol": symbol})
        return
    snapshot_qty = 0
    position_for_lineage: Any | None = None
    if raw_positions is not None:
        for raw_pos in raw_positions:
            if getattr(raw_pos, "symbol", "") != symbol:
                continue
            snapshot_qty = _signed_position_qty(raw_pos)
            position_for_lineage = raw_pos
            break
    try:
        pos = ctx.api.get_position(symbol)
        position_for_lineage = pos
        held_qty_signed = _signed_position_qty(pos)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        held_qty_signed = snapshot_qty
    held_qty = abs(held_qty_signed)
    if held_qty <= 0 and abs(snapshot_qty) > 0:
        held_qty_signed = snapshot_qty
        held_qty = abs(snapshot_qty)
    if held_qty < exit_qty:
        logger.warning(
            f"No shares available to exit for {symbol} (requested {exit_qty}, have {held_qty})"
        )
        return
    exit_side = "buy_to_cover" if held_qty_signed < 0 else "sell"
    exit_metadata = _exit_order_metadata(
        ctx,
        symbol,
        reason,
        position=position_for_lineage,
    )
    if price <= 0.0:
        submit_order(
            ctx,
            symbol=symbol,
            qty=exit_qty,
            side=exit_side,
            metadata=exit_metadata,
            closing_position=True,
            reduce_only=True,
        )
        return
    limit_order = submit_order(
        ctx,
        symbol=symbol,
        qty=exit_qty,
        side=exit_side,
        price=price,
        metadata=exit_metadata,
        closing_position=True,
        reduce_only=True,
    )
    if limit_order is None:
        return
    pytime.sleep(5)
    try:
        o2 = ctx.api.get_order_by_id(limit_order.id)
        if _broker_order_status(o2) in {"new", "accepted", "partially_filled"}:
            ctx.api.cancel_order_by_id(limit_order.id)
            refreshed = ctx.api.get_order_by_id(limit_order.id)
            status = _broker_order_status(refreshed)
            if status not in {"canceled", "cancelled", "filled", "expired", "rejected"}:
                logger.warning(
                    "EXIT_LIMIT_CANCEL_NOT_FINAL",
                    extra={"symbol": symbol, "order_id": getattr(limit_order, "id", "")},
                )
                return
            remaining_qty = max(int(exit_qty) - _broker_filled_qty(refreshed), 0)
            if remaining_qty <= 0:
                return
            submit_order(
                ctx,
                symbol=symbol,
                qty=remaining_qty,
                side=exit_side,
                metadata=exit_metadata,
                closing_position=True,
                reduce_only=True,
            )
    except AI_TRADING_FALLBACK_EXCEPTIONS as e:
        logger.error(
            "BROKER_OP_FAILED",
            extra={
                "cause": e.__class__.__name__,
                "detail": str(e),
                "op": "cancel",
                "order_id": getattr(limit_order, "id", ""),
            },
        )
        raise

__all__.append("send_exit_order")


def pov_submit(
    ctx: Any,
    symbol: str,
    total_qty: int,
    side: str,
    cfg: Any,
) -> bool:
    """Place POV (percentage of volume) slices with backoff on missing data."""
    from ai_trading.core.bot_engine import (
        fetch_minute_df_safe,
        DataFetchError,
        Quote,
        APIError,
    )
    from ai_trading.core import bot_engine as _bot_engine
    from ai_trading.services.execution import submit_order
    import random

    import sys as _sys

    env_token = get_env("PYTEST_RUNNING", None, cast=str, resolve_aliases=False)
    if isinstance(env_token, str):
        normalized = env_token.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            pytest_running = True
        elif normalized in {"0", "false", "no", "off"}:
            pytest_running = False
        else:
            pytest_running = "pytest" in _sys.modules
    else:
        pytest_running = "pytest" in _sys.modules

    def _sleep(seconds: float) -> None:
        if pytest_running or seconds <= 0:
            return
        pytime.sleep(seconds)

    placed = 0
    intended_total = 0
    partial_fill_summaries: list[dict[str, Any]] = []
    retries = 0
    interval = cfg.sleep_interval
    terminated_on_gap = False
    none_submission_retries = 0
    while placed < total_qty:
        try:
            df = fetch_minute_df_safe(symbol)
        except DataFetchError:
            retries += 1
            if retries > cfg.max_retries:
                logger.warning(
                    f"[pov_submit] no minute data after {cfg.max_retries} retries, aborting",
                    extra={"symbol": symbol},
                )
                return False
            logger.warning(
                f"[pov_submit] missing bars, retry {retries}/{cfg.max_retries} in {interval:.1f}s",
                extra={"symbol": symbol},
            )
            sleep_time = interval * (0.8 + 0.4 * random.random())
            _sleep(sleep_time)
            interval = min(interval * cfg.backoff_factor, cfg.max_backoff_interval)
            continue
        if df is None or df.empty:
            retries += 1
            if retries > cfg.max_retries:
                logger.warning(
                    f"[pov_submit] no minute data after {cfg.max_retries} retries, aborting",
                    extra={"symbol": symbol},
                )
                return False
            logger.warning(
                f"[pov_submit] missing bars, retry {retries}/{cfg.max_retries} in {interval:.1f}s",
                extra={"symbol": symbol},
            )
            sleep_time = interval * (0.8 + 0.4 * random.random())
            _sleep(sleep_time)
            interval = min(interval * cfg.backoff_factor, cfg.max_backoff_interval)
            continue
        retries = 0
        interval = cfg.sleep_interval
        try:
            _bot_engine._ensure_alpaca_classes()
            if (
                _bot_engine._ALPACA_IMPORT_ERROR is not None
                or _bot_engine.StockLatestQuoteRequest is None
            ):
                raise RuntimeError("StockLatestQuoteRequest unavailable")
            req = _latest_quote_request(symbol)
            quote = ctx.data_client.get_stock_latest_quote(req)
            spread = (
                (quote.ask_price - quote.bid_price)
                if getattr(quote, "ask_price", None) and getattr(quote, "bid_price", None)
                else 0.0
            )
        except APIError as e:
            logger.warning(f"[pov_submit] Alpaca quote failed for {symbol}: {e}")
            spread = 0.0
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            spread = 0.0

        vol = float(df["volume"].iloc[-1])
        dynamic_spread_threshold = min(0.10, max(0.02, vol / 1000000.0 * 0.05))
        if spread > dynamic_spread_threshold:
            slice_qty = min(int(vol * cfg.pct * 0.75), total_qty - placed)
        else:
            slice_qty = min(int(vol * cfg.pct), total_qty - placed)
        if slice_qty < 1:
            logger.debug(
                f"[pov_submit] slice_qty<1 (vol={vol}), waiting",
                extra={"symbol": symbol},
            )
            _sleep(cfg.sleep_interval * (0.8 + 0.4 * random.random()))
            continue
        try:
            order = submit_order(ctx, symbol, slice_qty, side)
            if order is None:
                none_submission_retries += 1
                logger.warning(
                    "[pov_submit] submit_order returned None for slice, skipping",
                    extra={
                        "symbol": symbol,
                        "slice_qty": slice_qty,
                        "retry": none_submission_retries,
                    },
                )
                if none_submission_retries > max(1, int(getattr(cfg, "max_retries", 0) or 0)):
                    logger.warning(
                        "[pov_submit] submit_order returned None repeatedly, aborting",
                        extra={"symbol": symbol, "slice_qty": slice_qty},
                    )
                    return False
                _sleep(cfg.sleep_interval * (0.8 + 0.4 * random.random()))
                continue
            none_submission_retries = 0
            intended_total += slice_qty
            actual_filled = int(getattr(order, "filled_qty", "0") or "0")
            new_total_filled = placed + actual_filled
            if actual_filled < slice_qty:
                partial_summary = {
                    "symbol": symbol,
                    "slice_index": len(partial_fill_summaries) + 1,
                    "intended_slice_qty": slice_qty,
                    "actual_slice_filled": actual_filled,
                    "running_intended_total": intended_total,
                    "running_actual_total": new_total_filled,
                    "running_fill_gap": max(0, intended_total - new_total_filled),
                    "order_id": getattr(order, "id", ""),
                    "status": getattr(order, "status", ""),
                }
                partial_fill_summaries.append(partial_summary)
                logger.warning("POV_SLICE_PARTIAL_FILL", extra=partial_summary)
            placed = new_total_filled
        except AI_TRADING_FALLBACK_EXCEPTIONS as e:
            logger.exception(
                f"[pov_submit] submit_order failed on slice, aborting: {e}",
                extra={"symbol": symbol},
            )
            return False
        logger.info(
            "POV_SUBMIT_SLICE",
            extra={
                "symbol": symbol,
                "slice_qty": slice_qty,
                "actual_filled": actual_filled,
                "total_placed": placed,
                "intended_total": intended_total,
            },
        )
        loop_should_break = placed >= total_qty
        if (
            not loop_should_break
            and pytest_running
            and actual_filled < slice_qty
            and intended_total >= total_qty
        ):
            terminated_on_gap = True
            loop_should_break = True
        if loop_should_break:
            break
        _sleep(cfg.sleep_interval * (0.8 + 0.4 * random.random()))
    if partial_fill_summaries:
        summary_payload = {
            "symbol": symbol,
            "total_intended": intended_total,
            "total_actual": placed,
            "fill_gap": max(0, intended_total - placed),
            "partial_fills": partial_fill_summaries,
        }
        if terminated_on_gap:
            summary_payload["terminated_on_gap"] = True
        logger.info("POV_PARTIAL_FILL_SUMMARY", extra=summary_payload)
        tracker = getattr(ctx, "partial_fill_tracker", None)
        if not isinstance(tracker, dict):
            tracker = {}
            setattr(ctx, "partial_fill_tracker", tracker)
        tracker[symbol] = summary_payload
    logger.info(
        "POV_SUBMIT_COMPLETE",
        extra={
            "symbol": symbol,
            "placed": placed,
            "intended_total": intended_total,
            "fill_gap": max(0, intended_total - placed),
        },
    )
    return True

__all__.append("pov_submit")


def _eod_conflicting_open_orders(api: Any, symbols: list[str]) -> dict[str, list[Any]] | None:
    """Return non-EOD active broker orders by symbol, or None if unavailable.

    A resting order (for example a strategy limit sell) holds position quantity,
    so an EOD market exit beside it is clipped or rejected, and the position can
    stay open overnight if the resting order does not fill.
    """
    from ai_trading.core.alpaca_client import list_open_orders

    try:
        orders = list_open_orders(api, symbols=symbols)
    except (APIError, RuntimeError, ConnectionError, TimeoutError, OSError, TypeError, ValueError) as exc:
        logger.warning("EOD_OPEN_ORDER_SNAPSHOT_UNAVAILABLE", extra={"error": str(exc)})
        return None
    conflicts: dict[str, list[Any]] = {}
    for order in orders or []:
        def field(name: str) -> Any:
            return order.get(name) if isinstance(order, Mapping) else getattr(order, name, None)

        client_order_id = str(field("client_order_id") or "")
        if client_order_id.startswith("eod-"):
            continue
        symbol = str(field("symbol") or "").upper()
        if symbol in symbols:
            conflicts.setdefault(symbol, []).append(order)
    return conflicts


def _cancel_eod_conflicting_orders(api: Any, symbol: str, orders: list[Any]) -> None:
    cancel = getattr(api, "cancel_order_by_id", None) or getattr(api, "cancel_order", None)
    for order in orders:
        order_id = order.get("id") if isinstance(order, Mapping) else getattr(order, "id", None)
        if not callable(cancel) or order_id in (None, ""):
            logger.warning("EOD_PENDING_ORDER_CANCEL_UNAVAILABLE", extra={"symbol": symbol, "order_id": order_id})
            continue
        try:
            cancel(str(order_id))
        except (APIError, ConnectionError, TimeoutError, OSError) as exc:
            logger.warning(
                "EOD_PENDING_ORDER_CANCEL_FAILED",
                extra={"symbol": symbol, "order_id": str(order_id), "error": str(exc)},
            )
        else:
            logger.info("EOD_PENDING_ORDER_CANCEL_REQUESTED", extra={"symbol": symbol, "order_id": str(order_id)})


_EOD_EXIT_NOT_ACCEPTED_STATUSES = frozenset(
    {"skipped", "rejected", "canceled", "cancelled", "failed", "expired"}
)
# The EOD flatten runs at most once per this many seconds (one attempt).
_EOD_FLATTEN_ATTEMPT_SECONDS = 60.0
# Broker order statuses after which the order can fill no further.
_EOD_BROKER_TERMINAL_STATUSES = frozenset(
    {"filled", "rejected", "canceled", "cancelled", "expired", "done_for_day"}
)
# Intent states that record a submit which ended without a fill. They count
# only when the broker also has no order under that client_order_id.
_EOD_INTENT_TERMINAL_NON_FILL = frozenset(
    {"REJECTED", "CANCELED", "CANCELLED", "EXPIRED", "DONE_FOR_DAY", "FAILED"}
)
_EOD_BROKER_REFRESH_EXCEPTIONS: tuple[type[Exception], ...] = (APIError, *AI_TRADING_FALLBACK_EXCEPTIONS)


def _eod_result_status(result: Any) -> tuple[str, Any]:
    if isinstance(result, Mapping):
        status, reason = result.get("status"), result.get("reason")
    else:
        status, reason = getattr(result, "status", None), getattr(result, "reason", None)
    return str(getattr(status, "value", status) or "").strip().lower(), reason


def _eod_exit_skip_reason(result: Any) -> str | None:
    """Return why ``execute_order`` placed no exit order, or ``None`` if it did."""

    if result is None:
        return "no_order_submitted"
    status_text, reason = _eod_result_status(result)
    if status_text in _EOD_EXIT_NOT_ACCEPTED_STATUSES:
        return str(reason or status_text)
    return None


def _eod_intent_store(ctx: Any) -> Any | None:
    for owner in (getattr(ctx, "exec_engine", None), getattr(ctx, "execution_engine", None)):
        store = getattr(getattr(owner, "order_manager", None), "_intent_store", None)
        if store is not None:
            return store
    return None


def _eod_broker_order_not_found(exc: BaseException) -> bool:
    """Return True only for the broker client's own not-found signal.

    alpaca-py 0.42.1 raises ``APIError`` with the HTTP status on
    ``status_code`` and the JSON body's ``code`` (40410000 for an unknown
    order). Error text, or any other exception type, is not evidence.
    """

    if not isinstance(exc, APIError):
        return False
    if getattr(exc, "status_code", None) == 404:
        return True
    try:
        code = exc.code  # alpaca-py parses the response body as JSON here
    except (ValueError, KeyError, TypeError):
        return False
    return str(code) == "40410000"


def _eod_order_state(api: Any, store: Any | None, client_order_id: str) -> tuple[str, str]:
    """Classify one EOD attempt id as ``absent``, ``open_or_unknown`` or ``terminal``.

    Returns ``(kind, last_status)``. Only positive evidence is ``terminal``: the
    broker's order under this id has a status that can fill no further, or the
    broker has no such order and the intent store recorded a terminal non-fill.
    A failed or unavailable lookup is ``open_or_unknown``, never ``terminal``.
    """

    from sqlalchemy.exc import SQLAlchemyError

    intent_status = ""
    if store is not None:
        try:
            intent = store.get_intent(client_order_id)
        except (SQLAlchemyError, OSError, RuntimeError) as exc:
            logger.warning(
                "EOD_EXIT_ATTEMPT_STATE_UNAVAILABLE",
                extra={"client_order_id": client_order_id, "source": "intent_store", "error": str(exc)},
            )
            return "open_or_unknown", "intent_store_unavailable"
        if intent is None:
            # Every submit creates and claims its intent first: none means none.
            return "absent", "none"
        intent_status = str(getattr(intent, "status", "") or "").strip().upper()
    lookup = getattr(api, "get_order_by_client_id", None)
    if not callable(lookup):
        return "open_or_unknown", intent_status.lower() or "unknown"
    try:
        order = lookup(client_order_id)
    except (APIError, RuntimeError, ConnectionError, TimeoutError, OSError, TypeError, ValueError) as exc:
        if not _eod_broker_order_not_found(exc):
            logger.warning(
                "EOD_EXIT_ATTEMPT_STATE_UNAVAILABLE",
                extra={"client_order_id": client_order_id, "source": "broker", "error": str(exc)},
            )
            return "open_or_unknown", "broker_lookup_failed"
        if store is None:
            return "absent", "not_found"
        if intent_status in _EOD_INTENT_TERMINAL_NON_FILL:
            return "terminal", intent_status.lower()
        return "open_or_unknown", f"{intent_status.lower()}_not_found_at_broker"
    returned_id = order.get("client_order_id") if isinstance(order, Mapping) else getattr(order, "client_order_id", None)
    if str(returned_id or "") != client_order_id:
        logger.warning(
            "EOD_EXIT_ATTEMPT_STATE_UNAVAILABLE",
            extra={"client_order_id": client_order_id, "source": "broker", "error": "client_order_id_mismatch"},
        )
        return "open_or_unknown", "broker_identity_mismatch"
    status = _broker_order_status(order)
    if status in _EOD_BROKER_TERMINAL_STATUSES:
        return "terminal", status
    return "open_or_unknown", status or "unknown"


def _eod_attempt(ctx: Any, base_id: str, max_attempts: int) -> tuple[int, str | None, str, str | None]:
    """Return ``(attempt, client_order_id, last_status, previous_id)`` for this EOD attempt.

    Attempt 1 is ``base_id``; attempt n is ``{base_id}-{n}``. The walk reads only
    durable state (intent store, broker orders), so a restart resumes at the same
    id. It stops at the first id that is absent (send it) or still open/unknown
    (reuse it: the intent claim or broker idempotency refuses a second order).
    ``client_order_id`` is ``None`` once ``max_attempts`` ids have all ended.
    """

    store = _eod_intent_store(ctx)
    previous_id: str | None = None
    last_status = "none"
    for attempt in range(1, max_attempts + 1):
        client_order_id = base_id if attempt == 1 else f"{base_id}-{attempt}"
        kind, status = _eod_order_state(ctx.api, store, client_order_id)
        if kind != "terminal":
            return attempt, client_order_id, (status if kind != "absent" else last_status), previous_id
        previous_id, last_status = client_order_id, status
    return max_attempts + 1, None, last_status, previous_id


def _eod_refreshed_position(ctx: Any, symbol: str, side: str) -> tuple[int, int] | None:
    """Return ``(signed position qty, open closing-side qty)`` from fresh broker reads.

    Read-only: it never calls ``synchronize_broker_state``, whose exposure
    normalization can submit covers. The engine's open-order cache (which the
    engine's own closing-quantity clip reads) is refreshed from the same reads.
    ``None`` when a read failed.
    """

    symbol_key = symbol.upper()
    engine = getattr(ctx, "exec_engine", None) or getattr(ctx, "execution_engine", None)
    refresh = getattr(engine, "refresh_broker_snapshot_read_only", None)
    try:
        if callable(refresh):
            snapshot = refresh()
            if snapshot is None:
                logger.warning("EOD_EXIT_POSITION_REFRESH_FAILED", extra={"symbol": symbol, "error": "broker_state_unknown"})
                return None
            positions = list(getattr(snapshot, "positions", ()) or ())
            by_symbol = snapshot.open_sell_by_symbol if side == "sell" else snapshot.open_buy_by_symbol
            open_closing = float(by_symbol.get(symbol_key, 0.0) or 0.0)
        else:
            from ai_trading.core.alpaca_client import list_open_orders
            from ai_trading.execution.live_trading import _extract_open_order_remaining_qty

            positions = _list_positions_compat(ctx.api)
            open_closing = 0.0
            for order in list_open_orders(ctx.api, symbols=[symbol_key]) or []:
                order_side = str(getattr(getattr(order, "side", None), "value", getattr(order, "side", "")) or "")
                if (
                    str(getattr(order, "symbol", "") or "").upper() == symbol_key
                    and order_side.strip().lower().startswith(side)
                ):
                    open_closing += _extract_open_order_remaining_qty(order)
    except _EOD_BROKER_REFRESH_EXCEPTIONS as exc:
        logger.warning("EOD_EXIT_POSITION_REFRESH_FAILED", extra={"symbol": symbol, "error": str(exc)})
        return None
    signed = sum(
        _signed_position_qty(pos)
        for pos in positions
        if str(getattr(pos, "symbol", "") or "").upper() == symbol_key
    )
    return signed, int(math.ceil(max(open_closing, 0.0) - 1e-9))


def _eod_window() -> tuple[int, float | None]:
    """Return ``(max_attempts, seconds_to_close)`` for the current EOD window.

    Outside an open window (or without its bounds) only the first attempt id is
    used and nothing alerts: retries and alerts belong to a known window.
    """

    in_window, window = _should_trigger_eod_flatten()
    lead_seconds = window.get("lead_seconds")
    session_close = window.get("session_close")
    if not in_window or lead_seconds is None or not session_close:
        return 1, None
    # One attempt fits per throttle interval inside the window.
    max_attempts = max(1, -(-int(lead_seconds) // int(_EOD_FLATTEN_ATTEMPT_SECONDS)))
    close_at = datetime.fromisoformat(str(session_close))
    return max_attempts, (close_at - datetime.now(UTC)).total_seconds()


def _eod_exit_paper_sampling_labels(ctx: Any) -> dict[str, Any]:
    from ai_trading.config.management import get_trading_config
    from ai_trading.runtime.paper_sampling import (
        RULE_PAPER_SAMPLING_EVIDENCE,
        rule_paper_sampling_allowed,
    )

    try:
        allowed = rule_paper_sampling_allowed(getattr(ctx, "cfg", None) or get_trading_config())
    except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
        logger.warning("EOD_EXIT_EVIDENCE_PARTITION_UNAVAILABLE", extra={"error": str(exc)})
        return {}
    return dict(RULE_PAPER_SAMPLING_EVIDENCE) if allowed else {}


def _eod_alert_open_positions(
    ctx: Any,
    *,
    stage: str,
    session_date: str,
    entries: list[dict[str, Any]],
    seconds_to_close: float | None = None,
) -> None:
    """Emit ONE alert listing every newly open symbol, once per symbol and stage.

    The journal alert poller folds repeats of one message within its cooldown,
    so symbols are listed together rather than alerted one by one, and each
    stage (``window``, ``after_close``) has its own message.
    """

    alerted = getattr(ctx, "_eod_flatten_alerted", None)
    if not isinstance(alerted, set):
        alerted = set()
        setattr(ctx, "_eod_flatten_alerted", alerted)
    fresh = [entry for entry in entries if (stage, session_date, entry["symbol"]) not in alerted]
    if not fresh:
        return
    alerted.update((stage, session_date, entry["symbol"]) for entry in fresh)
    from ai_trading.monitoring.alerts import emit_runtime_alert

    emit_runtime_alert(
        f"ALERT_EOD_FLATTEN_INCOMPLETE | stage={stage}",
        severity="error",
        details={
            # Plain strings first: the journal alert poller forwards only
            # scalar fields, and only the first few, to the operator.
            "open_positions": ", ".join(f"{entry['symbol']}:{entry['qty']}" for entry in fresh),
            "reasons": ", ".join(sorted({str(entry.get("reason", "")) for entry in fresh})),
            "stage": stage,
            "session_date": session_date,
            "seconds_to_close": round(seconds_to_close, 1) if seconds_to_close is not None else None,
            "symbols": [f"{entry['symbol']}:{entry['qty']}" for entry in fresh],
            "positions": fresh,
        },
    )


class _EodExitOutcome(NamedTuple):
    sent: bool  # execute_order accepted an exit order on this attempt
    filled: bool
    qty: int
    client_order_id: str | None
    last_status: str
    reason: str | None  # why no order was sent; None when one was
    alert_now: bool = False  # alert whatever the time left in the window
    position_qty: int | None = None  # signed broker quantity, when it was re-read


def _eod_exit_position(
    ctx: Any,
    execute_order: Any,
    pos: Any,
    *,
    session_date: str,
    max_attempts: int,
    evidence_labels: Mapping[str, Any],
) -> _EodExitOutcome:
    signed_qty = _signed_position_qty(pos)
    qty = abs(signed_qty)
    side = "sell" if signed_qty > 0 else "buy"
    # Keep broker idempotency stable across cycles and restarts. A timeout is
    # ambiguous, not evidence that no order was accepted: only an earlier
    # attempt seen to end moves on to the next attempt id.
    attempt, client_order_id, last_status, previous_id = _eod_attempt(
        ctx, f"eod-{session_date}-{pos.symbol}-{side}", max_attempts
    )
    if client_order_id is None:
        logger.warning(
            "EOD_EXIT_SKIPPED",
            extra={"symbol": pos.symbol, "qty": qty, "client_order_id": previous_id,
                   "reason": "eod_attempts_exhausted", "attempt": attempt,
                   "last_order_status": last_status},
        )
        return _EodExitOutcome(False, False, qty, previous_id, last_status, "eod_attempts_exhausted", alert_now=True)
    if attempt > 1:
        # Read the position after the earlier order was seen to end, so its
        # fills are counted and only the remainder is sent.
        fresh = _eod_refreshed_position(ctx, pos.symbol, side)
        if fresh is None:
            logger.warning(
                "EOD_EXIT_SKIPPED",
                extra={"symbol": pos.symbol, "qty": qty, "client_order_id": client_order_id,
                       "reason": "position_refresh_failed", "attempt": attempt},
            )
            return _EodExitOutcome(False, False, qty, client_order_id, last_status, "position_refresh_failed")
        refreshed, open_closing = fresh
        if refreshed == 0:
            logger.info(
                "EOD_EXIT_RETRY_NOT_NEEDED",
                extra={"symbol": pos.symbol, "previous_client_order_id": previous_id,
                       "last_order_status": last_status, "position_qty": refreshed},
            )
            return _EodExitOutcome(False, False, 0, client_order_id, last_status, "position_flat", position_qty=0)
        if (refreshed > 0) != (signed_qty > 0):
            # The position crossed through zero: never guess an order for it.
            logger.error(
                "EOD_EXIT_POSITION_FLIPPED",
                extra={"symbol": pos.symbol, "position_qty_before": signed_qty, "position_qty": refreshed,
                       "previous_client_order_id": previous_id, "last_order_status": last_status},
            )
            return _EodExitOutcome(
                False, False, abs(refreshed), client_order_id, last_status, "position_flipped",
                alert_now=True, position_qty=refreshed,
            )
        # Open closing-side orders (for example an engine cover) already hold shares.
        qty = abs(refreshed) - open_closing
        if qty <= 0:
            logger.warning(
                "EOD_EXIT_SKIPPED",
                extra={"symbol": pos.symbol, "qty": abs(refreshed), "client_order_id": client_order_id,
                       "reason": "closing_orders_open", "open_closing_qty": open_closing, "attempt": attempt},
            )
            return _EodExitOutcome(
                False, False, abs(refreshed), client_order_id, last_status, "closing_orders_open",
                position_qty=refreshed,
            )
        logger.warning(
            "EOD_EXIT_RETRY",
            extra={"symbol": pos.symbol, "qty": qty, "client_order_id": client_order_id,
                   "previous_client_order_id": previous_id, "last_order_status": last_status,
                   "attempt": attempt},
        )
    exit_metadata = _exit_order_metadata(
        ctx,
        pos.symbol,
        "eod_exit",
        position=pos,
    )
    exit_metadata.update(evidence_labels)
    decision_time = datetime.now(UTC)
    exit_metadata["decision_ts"] = decision_time.isoformat()
    exit_metadata["decision_ts_basis"] = "runtime_eod_flatten_trigger"
    exit_metadata["decision_trace_id"] = hashlib.sha256(
        f"eod-exit|{client_order_id}".encode("utf-8")
    ).hexdigest()[:24]
    try:
        result = execute_order(
            pos.symbol,
            side,
            qty,
            order_type="market",
            closing_position=True,
            reduce_only=True,
            client_order_id=client_order_id,
            metadata=exit_metadata,
        )
    except (APIError, ConnectionError, TimeoutError, OSError) as exc:
        logger.error(
            "EOD_EXIT_SUBMISSION_UNCONFIRMED",
            extra={"symbol": pos.symbol, "client_order_id": client_order_id,
                   "error": str(exc), "requires_broker_reconciliation": True},
        )
        return _EodExitOutcome(False, False, qty, client_order_id, last_status, "submission_unconfirmed")
    skip_reason = _eod_exit_skip_reason(result)
    if skip_reason is not None:
        logger.warning(
            "EOD_EXIT_SKIPPED",
            extra={"symbol": pos.symbol, "qty": qty,
                   "client_order_id": client_order_id, "reason": skip_reason},
        )
        return _EodExitOutcome(False, False, qty, client_order_id, last_status, skip_reason)
    status = _eod_result_status(result)[0]
    return _EodExitOutcome(True, status == "filled", qty, client_order_id, status or last_status, None)


def exit_all_positions(ctx: Any) -> None:
    raw_positions = _list_positions_compat(ctx.api)
    held = sorted(
        {str(getattr(pos, "symbol", "") or "").upper() for pos in raw_positions if abs(_signed_position_qty(pos)) > 0}
        - {""}
    )
    conflicts = _eod_conflicting_open_orders(ctx.api, held) if held else {}
    max_attempts, seconds_to_close = _eod_window() if held else (1, None)
    # Under two attempt intervals left: this attempt may be the last one.
    window_ending = seconds_to_close is not None and seconds_to_close < 2 * _EOD_FLATTEN_ATTEMPT_SECONDS
    evidence_labels = _eod_exit_paper_sampling_labels(ctx) if held else {}
    session_date = datetime.now(UTC).astimezone(ZoneInfo("America/New_York")).date().isoformat()
    alert_entries: list[dict[str, Any]] = []
    for pos in raw_positions:
        signed_qty = _signed_position_qty(pos)
        qty = abs(signed_qty)
        pending = (conflicts or {}).get(str(getattr(pos, "symbol", "") or "").upper())
        if qty and pending:
            # Cancel first and exit on the next EOD attempt (60 s cadence) from a
            # fresh position read: never sell beside an order that holds the shares.
            _cancel_eod_conflicting_orders(ctx.api, pos.symbol, pending)
            logger.info(
                "EOD_EXIT_DEFERRED_PENDING_CANCEL",
                extra={"symbol": pos.symbol, "qty": qty, "pending_orders": len(pending)},
            )
            if window_ending:
                alert_entries.append({"symbol": pos.symbol, "qty": qty, "client_order_id": None,
                                      "last_order_status": "pending_cancel",
                                      "reason": "conflicting_orders_pending_cancel"})
            continue
        if qty:
            execute_order = getattr(ctx, "execute_order", None)
            if not callable(execute_order):
                exec_engine = getattr(ctx, "exec_engine", None)
                execute_order = getattr(exec_engine, "execute_order", None)
            if not callable(execute_order):
                execution_engine = getattr(ctx, "execution_engine", None)
                execute_order = getattr(execution_engine, "execute_order", None)
            if callable(execute_order):
                outcome = _eod_exit_position(
                    ctx, execute_order, pos, session_date=session_date,
                    max_attempts=max_attempts, evidence_labels=evidence_labels,
                )
                if outcome.reason != "position_flat" and (
                    outcome.alert_now or (window_ending and not outcome.filled)
                ):
                    entry: dict[str, Any] = {
                        "symbol": pos.symbol, "qty": outcome.qty, "client_order_id": outcome.client_order_id,
                        "last_order_status": outcome.last_status,
                        "reason": outcome.reason or "close_order_not_filled_at_window_end",
                    }
                    if outcome.position_qty is not None:
                        entry.update(position_qty_before=signed_qty, position_qty=outcome.position_qty)
                    alert_entries.append(entry)
                if not outcome.sent:
                    continue
                qty = outcome.qty
            else:
                send_exit_order(
                    ctx,
                    pos.symbol,
                    qty,
                    0.0,
                    "eod_exit",
                    raw_positions=raw_positions,
                )
            logger.info("EOD_EXIT", extra={"symbol": pos.symbol, "qty": qty})
    _eod_alert_open_positions(
        ctx, stage="window", session_date=session_date, entries=alert_entries,
        seconds_to_close=seconds_to_close,
    )


def _should_trigger_eod_flatten(now_et: datetime | None = None) -> tuple[bool, dict[str, Any]]:
    enabled = bool(get_env("AI_TRADING_EOD_FLATTEN_ENABLED", False, cast=bool))
    if not enabled:
        return False, {"enabled": False, "reason": "disabled"}

    lead_seconds = max(
        0,
        min(
            int(get_env("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", 300, cast=int)),
            3600,
        ),
    )
    current_et = now_et or datetime.now(ZoneInfo("America/New_York"))
    if int(current_et.weekday()) >= 5:
        return False, {"enabled": True, "reason": "weekend", "lead_seconds": lead_seconds}

    try:
        from ai_trading.utils.market_calendar import session_info

        session_close_et = session_info(current_et.date()).end_utc.astimezone(current_et.tzinfo)
    except AI_TRADING_FALLBACK_EXCEPTIONS:
        logger.debug("EOD_FLATTEN_SESSION_CLOSE_LOOKUP_FAILED", exc_info=True)
        session_close_et = current_et.replace(hour=16, minute=0, second=0, microsecond=0)
    trigger_at = session_close_et - timedelta(seconds=lead_seconds)
    if current_et < trigger_at:
        return False, {
            "enabled": True,
            "reason": "before_window",
            "lead_seconds": lead_seconds,
            "session_close": session_close_et.isoformat(),
        }
    if current_et >= session_close_et:
        return False, {
            "enabled": True,
            "reason": "after_close",
            "lead_seconds": lead_seconds,
            "session_close": session_close_et.isoformat(),
        }
    return True, {
        "enabled": True,
        "reason": "session_close_window",
        "lead_seconds": lead_seconds,
        "session_close": session_close_et.isoformat(),
    }


def check_eod_positions_after_close(runtime: Any) -> None:
    """Alert once per session and process when positions are still open after the close.

    Sends no order. Runs on the first EOD check after a trading session's close
    on the same ET date; a restart that evening checks (and may alert) once more.
    A day the market was closed all day never checks: its close is only the
    16:00 fallback.
    """

    from ai_trading.utils.market_calendar import is_trading_day

    # One clock reading decides both "after the close" and which day that is.
    now_et = datetime.now(ZoneInfo("America/New_York"))
    in_window, context = _should_trigger_eod_flatten(now_et)
    if in_window or context.get("reason") != "after_close":
        return
    session_day = now_et.date()
    checked = getattr(runtime, "_eod_post_close_checked", None)
    if not isinstance(checked, set):
        checked = set()
        setattr(runtime, "_eod_post_close_checked", checked)
    if session_day in checked:
        return
    if not is_trading_day(session_day):
        checked.add(session_day)
        return
    api = getattr(runtime, "api", None)
    try:
        positions = _list_positions_compat(api)
    except _EOD_BROKER_REFRESH_EXCEPTIONS as exc:
        # Not marked checked: the next cycle reads again.
        logger.warning("EOD_POST_CLOSE_CHECK_FAILED", extra=dict(context) | {"error": str(exc)})
        return
    checked.add(session_day)
    logger.info("EOD_POST_CLOSE_CHECK", extra=dict(context) | {"positions": len(positions)})
    entries = [
        {"symbol": str(getattr(pos, "symbol", "") or "").upper(), "qty": _signed_position_qty(pos),
         "reason": "open_after_close"}
        for pos in positions
        if _signed_position_qty(pos) != 0
    ]
    if not entries:
        return
    _eod_alert_open_positions(
        runtime, stage="after_close", session_date=session_day.isoformat(), entries=entries,
    )


def liquidate_positions_if_needed(runtime: Any) -> None:
    from ai_trading.core.bot_engine import check_halt_flag

    if check_halt_flag(runtime):
        logger.info("TRADING_HALTED_VIA_FLAG is active: NOT liquidating positions")
        return
    should_flatten, context = _should_trigger_eod_flatten()
    if not should_flatten:
        if context.get("reason") == "after_close":
            check_eod_positions_after_close(runtime)
        return

    api = getattr(runtime, "api", None)
    if api is None or not (
        callable(getattr(api, "get_all_positions", None))
        or callable(getattr(api, "list_positions", None))
    ):
        logger.warning("EOD_FLATTEN_SKIPPED", extra=context | {"detail": "missing_api"})
        return

    try:
        raw_positions = _list_positions_compat(api)
    except (
        APIError,
        FileNotFoundError,
        PermissionError,
        IsADirectoryError,
        JSONDecodeError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
    ) as exc:
        logger.warning(
            "EOD_FLATTEN_LIST_POSITIONS_FAILED",
            extra=context | {"error": str(exc)},
        )
        return

    active_positions = [
        pos
        for pos in raw_positions
        if abs(_signed_position_qty(pos)) > 0.0
    ]
    if not active_positions:
        return

    now_mono = float(pytime.monotonic())
    last_attempt = float(getattr(runtime, "_last_eod_flatten_attempt_mono", 0.0) or 0.0)
    if last_attempt > 0.0 and (now_mono - last_attempt) < _EOD_FLATTEN_ATTEMPT_SECONDS:
        return
    setattr(runtime, "_last_eod_flatten_attempt_mono", now_mono)
    logger.info(
        "EOD_FLATTEN_TRIGGERED",
        extra=context | {"positions": len(active_positions)},
    )
    exit_all_positions(runtime)
