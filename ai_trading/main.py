from __future__ import annotations
import argparse
from collections import deque
import copy
import hashlib
import json
import os
import threading
import time
import logging
from threading import Thread
import errno
import socket
import signal
import sys
from datetime import date as dt_date, datetime, UTC, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import importlib.util
from typing import Any, Callable, Mapping, Tuple, cast
from types import SimpleNamespace

import ai_trading.logging as _logging
from ai_trading.runtime.shutdown import register_signal_handlers, request_stop, should_stop, stop_event
from ai_trading.utils.datetime import ensure_datetime

MAIN_FALLBACK_EXC: tuple[type[Exception], ...] = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    ConnectionError,
    EOFError,
    ImportError,
    KeyError,
    LookupError,
    NameError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)

_MANAGED_GET_ENV_READY = False
_MANAGED_GET_ENV: Callable[..., Any] | None = None
_SHUTDOWN_FORCE_EXIT_TIMER: threading.Timer | None = None
_SHUTDOWN_FORCE_EXIT_LOCK = threading.Lock()
_RUNTIME_ENVIRONMENT_INITIALIZED = False
_RUNTIME_ENVIRONMENT_LOCK = threading.Lock()


def ensure_dotenv_loaded(*args: Any, **kwargs: Any) -> None:
    """Load dotenv only from explicit runtime startup paths."""

    from ai_trading.env import ensure_dotenv_loaded as _ensure_dotenv_loaded

    _ensure_dotenv_loaded(*args, **kwargs)


def resolve_runtime_artifact_path(*args: Any, **kwargs: Any) -> Path:
    from ai_trading.runtime.artifacts import resolve_runtime_artifact_path as _resolve

    return cast(Path, _resolve(*args, **kwargs))


def _managed_env(name: str, default: Any = None) -> Any:
    """Read env via config-management helpers only."""

    global _MANAGED_GET_ENV_READY, _MANAGED_GET_ENV
    if not _MANAGED_GET_ENV_READY:
        try:
            from ai_trading.config.management import get_env as _cfg_get_env
        except (ImportError, RuntimeError):
            _MANAGED_GET_ENV = None
        else:
            _MANAGED_GET_ENV = _cfg_get_env
        _MANAGED_GET_ENV_READY = True

    if _MANAGED_GET_ENV is not None:
        try:
            return _MANAGED_GET_ENV(name, default)
        except (TypeError, ValueError, RuntimeError):
            return default
    return default


def _raw_env(name: str, default: Any = None) -> Any:
    """Return raw process env value without config-layer defaults."""

    global _MANAGED_GET_ENV_READY, _MANAGED_GET_ENV
    if not _MANAGED_GET_ENV_READY:
        _managed_env("__bootstrap__", None)
    if _MANAGED_GET_ENV is None:
        return default
    try:
        value = _MANAGED_GET_ENV(name, None, resolve_aliases=False)
    except TypeError:
        value = _MANAGED_GET_ENV(name, None)
    except MAIN_FALLBACK_EXC:
        return default
    if value is None:
        return default
    return value


def _resolve_log_file() -> str:
    """Resolve the bot log path from environment or defaults."""

    explicit = _managed_env("BOT_LOG_FILE")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            raise SystemExit("BOT_LOG_FILE must be an absolute path when set")
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    from ai_trading.paths import LOG_DIR, ensure_runtime_paths

    ensure_runtime_paths()
    log_path = (LOG_DIR / "bot.log").resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return str(log_path)


LOG_FILE: str | None = None

class _LazyModuleLogger:
    """Delay structured logger setup until runtime code actually logs."""

    @property
    def name(self) -> str:
        return __name__

    @property
    def logger(self) -> logging.Logger:
        return cast(logging.Logger, _logging.get_logger(__name__).logger)

    def __getattr__(self, name: str) -> Any:
        return getattr(_logging.get_logger(__name__), name)


# Module logger
logger = _LazyModuleLogger()
_AUTH_PREFLIGHT_LOGGED = False
_TEST_ALPACA_CREDS_BACKFILLED = False

_STARTUP_PENDING_RECONCILED = False
_RUNTIME_CACHE_LOCK = threading.Lock()
_STATE_CACHE: Any | None = None
_RUNTIME_CACHE: Any | None = None
_RUNTIME_CFG_SNAPSHOT: dict[str, Any] | None = None
_MARKET_CLOSE_TRAINING_LOCK = threading.Lock()
_LAST_MARKET_CLOSE_TRAINING_DATE: str | None = None
_LAST_EXECUTION_PHASE: str | None = None
_INFO_LOG_TTL_LOCK = threading.Lock()
_INFO_LOG_TTL_TRACKER: dict[str, float] = {}
_PROMOTION_KPI_GUARD_LOCK = threading.Lock()
_LAST_PROMOTION_KPI_GUARD_TS = 0.0
_PROMOTION_KPI_STREAK_LOCK = threading.Lock()
_PROMOTION_KPI_BREACH_STREAKS: dict[str, int] = {}
_BAD_SESSION_REPLAY_LOCK = threading.Lock()
_LAST_BAD_SESSION_REPLAY_TS = 0.0
_PRIMARY_FALLBACK_STREAK_SINCE_TS: float | None = None
_PRIMARY_FALLBACK_LAST_ALERT_TS = 0.0
_PROVIDER_TELEMETRY_STALE_LAST_ALERT_TS = 0.0
_EXECUTION_QUALITY_LAST_ALERT_TS = 0.0


def initialize_runtime_environment() -> None:
    """Load runtime env and configure file logging on explicit startup paths."""

    global LOG_FILE, _RUNTIME_ENVIRONMENT_INITIALIZED
    if _RUNTIME_ENVIRONMENT_INITIALIZED:
        return
    with _RUNTIME_ENVIRONMENT_LOCK:
        if _RUNTIME_ENVIRONMENT_INITIALIZED:
            return
        ensure_dotenv_loaded()
        LOG_FILE = _resolve_log_file()
        _logging.configure_logging(log_file=LOG_FILE)
        _RUNTIME_ENVIRONMENT_INITIALIZED = True


def _runtime_trading_exceptions() -> tuple[type[Exception], ...]:
    """Resolve trading exception classes only when runtime error handling needs them."""

    from ai_trading.data.fetch import DataFetchError, EmptyBarsError
    from ai_trading.execution.live_trading import APIError, NonRetryableBrokerError

    return (EmptyBarsError, DataFetchError, NonRetryableBrokerError, APIError)


def _reset_execution_cycle_timing() -> None:
    from ai_trading.execution import timing as execution_timing

    execution_timing.reset_cycle()


def _execution_cycle_seconds() -> float:
    from ai_trading.execution import timing as execution_timing

    return float(execution_timing.cycle_seconds())


def _claim_market_close_training(date_key: str) -> bool:
    """Return ``True`` once per date key, else ``False`` for duplicate triggers."""

    global _LAST_MARKET_CLOSE_TRAINING_DATE
    with _MARKET_CLOSE_TRAINING_LOCK:
        if _LAST_MARKET_CLOSE_TRAINING_DATE == date_key:
            return False
        _LAST_MARKET_CLOSE_TRAINING_DATE = date_key
        return True


def _release_market_close_training(date_key: str) -> None:
    """Release the training claim when trigger execution fails."""

    global _LAST_MARKET_CLOSE_TRAINING_DATE
    with _MARKET_CLOSE_TRAINING_LOCK:
        if _LAST_MARKET_CLOSE_TRAINING_DATE == date_key:
            _LAST_MARKET_CLOSE_TRAINING_DATE = None


def _resolve_info_log_ttl_seconds(env_name: str, default_seconds: float) -> float:
    """Resolve INFO log TTL from managed env config."""

    try:
        ttl = float(get_env(env_name, default_seconds, cast=float))
    except MAIN_FALLBACK_EXC:
        ttl = float(default_seconds)
    if ttl < 0.0:
        return 0.0
    return min(ttl, 3600.0)


def _should_emit_info_log(key: str, *, ttl_seconds: float) -> bool:
    """Return True when ``key`` should emit based on monotonic TTL coalescing."""

    ttl = max(float(ttl_seconds), 0.0)
    if ttl <= 0.0:
        return True
    now_mono = float(time.monotonic())
    with _INFO_LOG_TTL_LOCK:
        last = float(_INFO_LOG_TTL_TRACKER.get(key, 0.0) or 0.0)
        if last <= 0.0 or now_mono - last >= ttl:
            _INFO_LOG_TTL_TRACKER[key] = now_mono
            return True
    return False


def _check_broker_account_configuration(*candidates: Any) -> None:
    """Run the read-only broker account-configuration check; never raises."""

    client = next((item for item in candidates if item is not None), None)
    try:
        from ai_trading.broker.account_configuration import (
            run_startup_account_configuration_check,
        )

        run_startup_account_configuration_check(client)
    except MAIN_FALLBACK_EXC:
        logger.warning("BROKER_ACCOUNT_CONFIGURATION_CHECK_FAILED", exc_info=True)


def _invoke_market_close_training() -> None:
    """Invoke the market-close training hook from the core engine."""

    from ai_trading.core import bot_engine

    bot_engine.on_market_close()


def _previous_business_day(d: dt_date) -> dt_date:
    """Return previous weekday date (Mon->Fri, Sun->Fri, Sat->Fri)."""

    wd = d.weekday()
    if wd == 0:
        return d - timedelta(days=3)
    if wd == 6:
        return d - timedelta(days=2)
    if wd == 5:
        return d - timedelta(days=1)
    return d - timedelta(days=1)


def _resolve_market_close_training_date_key(now_local: datetime) -> str | None:
    """Return session key eligible for market-close training trigger."""

    if now_local.tzinfo is None:
        now_local = now_local.replace(tzinfo=ZoneInfo("America/New_York"))
    minutes = (int(now_local.hour) * 60) + int(now_local.minute)
    try:
        from ai_trading.utils.market_calendar import session_info

        session_close = session_info(now_local.date()).end_utc.astimezone(now_local.tzinfo)
        close_minutes = (int(session_close.hour) * 60) + int(session_close.minute)
    except MAIN_FALLBACK_EXC:
        logger.debug("MARKET_CLOSE_TRAINING_CLOSE_LOOKUP_FAILED", exc_info=True)
        close_minutes = 16 * 60
    catchup_end_minutes = (9 * 60) + 30
    if minutes >= close_minutes:
        return now_local.date().isoformat()
    catchup_enabled = bool(
        get_env("AI_TRADING_AFTER_HOURS_TRAINING_CATCHUP_ENABLED", True, cast=bool)
    )
    if catchup_enabled and minutes < catchup_end_minutes:
        return _previous_business_day(now_local.date()).isoformat()
    return None


def _maybe_trigger_market_close_training(now_est: datetime | None = None) -> None:
    """Trigger after-hours/legacy retraining once per eligible session window."""

    after_hours_enabled = bool(
        get_env("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", False, cast=bool)
    )
    legacy_enabled = bool(
        get_env("AI_TRADING_LEGACY_DAILY_RETRAIN_ENABLED", False, cast=bool)
    )
    if not (after_hours_enabled or legacy_enabled):
        return
    if should_stop():
        logger.info(
            "MARKET_CLOSE_TRAINING_SKIPPED",
            extra={"reason": "shutdown_requested", "stage": "pre_claim"},
        )
        return

    now_local = now_est or datetime.now(ZoneInfo("America/New_York"))
    if now_local.tzinfo is None:
        now_local = now_local.replace(tzinfo=ZoneInfo("America/New_York"))
    from ai_trading.config.research_policy import training_block_reason

    block_reason = training_block_reason(now_local)
    if block_reason:
        logger.info("MARKET_CLOSE_TRAINING_SKIPPED", extra={"reason": block_reason})
        return
    date_key = _resolve_market_close_training_date_key(now_local)
    if not date_key:
        return

    if not _claim_market_close_training(date_key):
        return
    try:
        if should_stop():
            logger.info(
                "MARKET_CLOSE_TRAINING_SKIPPED",
                extra={
                    "reason": "shutdown_requested",
                    "stage": "post_claim",
                    "date": date_key,
                },
            )
            _release_market_close_training(date_key)
            return
        _invoke_market_close_training()
    except MAIN_FALLBACK_EXC as exc:  # pragma: no cover - defensive fail-open
        _release_market_close_training(date_key)
        logger.exception(
            "MARKET_CLOSE_TRAINING_TRIGGER_FAILED",
            extra={"error": str(exc), "date": date_key},
        )


def _http_profile_logging_enabled() -> bool:
    truthy = {"1", "true", "yes", "on"}
    try:
        value = get_env("HTTP_PROFILE_LOG_ENABLED", "0", cast=bool)
    except MAIN_FALLBACK_EXC:
        raw = str(_managed_env("HTTP_PROFILE_LOG_ENABLED", "") or "").strip().lower()
        return raw in truthy
    if isinstance(value, str):
        return value.strip().lower() in truthy
    if isinstance(value, bool):
        return value
    try:
        return bool(int(value))
    except MAIN_FALLBACK_EXC:
        logger.debug(
            "HTTP_PROFILE_LOG_ENABLED_PARSE_FALLBACK",
            extra={"raw_value": value},
            exc_info=True,
        )
        return bool(value)

# Detect runtime Alpaca SDK availability without importing heavy modules
def _safe_find_spec(module_name: str):
    try:
        return importlib.util.find_spec(module_name)
    except (ValueError, ImportError, ModuleNotFoundError):
        return None


ALPACA_AVAILABLE = _safe_find_spec("alpaca.trading.client") is not None
if not ALPACA_AVAILABLE:
    if sys.modules.get("alpaca.trading.client") is not None or sys.modules.get("alpaca") is not None:
        ALPACA_AVAILABLE = True

from ai_trading.utils.prof import StageTimer, SoftBudget
from ai_trading.utils.time import monotonic_time

try:  # prefer modern budget context
    from ai_trading.core.budget import set_cycle_budget_context
except MAIN_FALLBACK_EXC:  # pragma: no cover - fallback when budget module unavailable
    from contextlib import nullcontext

    def set_cycle_budget_context(*args, **kwargs):  # type: ignore[override]
        return nullcontext()

def emit_cycle_budget_summary(logger: logging.Logger) -> None:
    """Emit bot-engine cycle budget summary without importing engine at module load."""

    try:
        from ai_trading.core.bot_engine import emit_cycle_budget_summary as _emit
    except MAIN_FALLBACK_EXC:  # pragma: no cover - fallback when bot engine unavailable
        return None
    return _emit(logger)


def clear_cycle_budget_context() -> None:
    """Clear bot-engine cycle budget context without importing engine at module load."""

    try:
        from ai_trading.core.bot_engine import clear_cycle_budget_context as _clear
    except MAIN_FALLBACK_EXC:  # pragma: no cover - fallback when bot engine unavailable
        return None
    return _clear()
from ai_trading.telemetry import runtime_state


def get_seed_int() -> int:
    from ai_trading.settings import get_seed_int as _get_seed_int

    return int(_get_seed_int())


def get_settings() -> Any:
    from ai_trading.config import get_settings as _get_settings

    return _get_settings()


def get_pid_on_port(port: int) -> int | None:
    from ai_trading.utils import get_pid_on_port as _get_pid_on_port

    return _get_pid_on_port(port)


def _redact(value: Mapping[str, Any]) -> dict[str, Any]:
    from ai_trading.logging.redact import redact

    return cast(dict[str, Any], redact(value))


def redact_config_env(value: Mapping[str, Any]) -> dict[str, Any]:
    from ai_trading.env.config_redaction import redact_config_env as _redact_config_env

    return cast(dict[str, Any], _redact_config_env(value))


def build_retrying_session(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.net.http import build_retrying_session as _build_retrying_session

    return _build_retrying_session(*args, **kwargs)


def set_global_session(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.net.http import set_global_session as _set_global_session

    return _set_global_session(*args, **kwargs)


def mount_host_retry_profile(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.net.http import mount_host_retry_profile as _mount_host_retry_profile

    return _mount_host_retry_profile(*args, **kwargs)


def clamp_request_timeout(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.utils.http import clamp_request_timeout as _clamp_request_timeout

    return _clamp_request_timeout(*args, **kwargs)


def _is_market_open_base(*args: Any, **kwargs: Any) -> bool:
    from ai_trading.utils.base import is_market_open as _is_market_open

    return bool(_is_market_open(*args, **kwargs))


def next_market_open(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.utils.base import next_market_open as _next_market_open

    return _next_market_open(*args, **kwargs)


def resolve_max_position_size(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.position_sizing import resolve_max_position_size as _resolve_max_position_size

    return _resolve_max_position_size(*args, **kwargs)


def _get_equity_from_alpaca(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.position_sizing import _get_equity_from_alpaca as _get_equity

    return _get_equity(*args, **kwargs)


class _PositionSizingCacheProxy:
    def _target(self) -> Any:
        from ai_trading.position_sizing import _CACHE as _position_cache

        return _position_cache

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_target":
            object.__setattr__(self, name, value)
            return
        setattr(self._target(), name, value)


_CACHE = _PositionSizingCacheProxy()


def get_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import get_env as _get_env

    return _get_env(*args, **kwargs)


def validate_required_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import validate_required_env as _validate_required_env

    return _validate_required_env(*args, **kwargs)


def validate_no_deprecated_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import validate_no_deprecated_env as _validate_no_deprecated_env

    return _validate_no_deprecated_env(*args, **kwargs)


def reload_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import reload_env as _reload_env

    return _reload_env(*args, **kwargs)


def _resolve_alpaca_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import _resolve_alpaca_env as _resolve

    return _resolve(*args, **kwargs)


def _trading_config_from_env(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import TradingConfig

    return TradingConfig.from_env(*args, **kwargs)


def config_snapshot_hash(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import config_snapshot_hash as _config_snapshot_hash

    return _config_snapshot_hash(*args, **kwargs)


def enforce_alpaca_feed_policy(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import enforce_alpaca_feed_policy as _enforce

    return _enforce(*args, **kwargs)


def get_trading_config(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import get_trading_config as _get_trading_config

    return _get_trading_config(*args, **kwargs)


def set_runtime_env_override(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import set_runtime_env_override as _set_runtime_env_override

    return _set_runtime_env_override(*args, **kwargs)


def clear_runtime_env_override(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import clear_runtime_env_override as _clear_runtime_env_override

    return _clear_runtime_env_override(*args, **kwargs)


def clear_runtime_env_overrides(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.config.management import clear_runtime_env_overrides as _clear_runtime_env_overrides

    return _clear_runtime_env_overrides(*args, **kwargs)


def get_histogram(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.metrics import get_histogram as _get_histogram

    return _get_histogram(*args, **kwargs)


def get_counter(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.metrics import get_counter as _get_counter

    return _get_counter(*args, **kwargs)


def emit_runtime_alert(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.monitoring.alerts import emit_runtime_alert as _emit_runtime_alert

    return _emit_runtime_alert(*args, **kwargs)


def check_model_liveness(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.monitoring.model_liveness import check_model_liveness as _check

    return _check(*args, **kwargs)


def get_model_liveness_snapshot(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.monitoring.model_liveness import get_model_liveness_snapshot as _snapshot

    return _snapshot(*args, **kwargs)


def maybe_trigger_canary_auto_rollback(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.monitoring.model_liveness import maybe_trigger_canary_auto_rollback as _rollback

    return _rollback(*args, **kwargs)


def alpaca_credential_status(*args: Any, **kwargs: Any) -> Any:
    from ai_trading.utils.env import alpaca_credential_status as _alpaca_credential_status

    return _alpaca_credential_status(*args, **kwargs)


def _config_snapshot(cfg: Any) -> dict[str, Any]:
    """Return a deep-copied snapshot of config values for cache comparison."""

    try:
        return copy.deepcopy(cfg.to_dict())
    except MAIN_FALLBACK_EXC:  # pragma: no cover - defensive fallback
        logger.debug("CONFIG_SNAPSHOT_DEEPCOPY_FAILED", exc_info=True)
        return {"__repr__": repr(cfg)}


def _resolve_cached_context(
    cfg: Any,
    state_factory: Callable[[], Any],
    runtime_builder: Callable[[Any], Any],
) -> Tuple[Any, Any, bool]:
    """Return cached bot state/runtime or rebuild them when config changes."""

    global _STATE_CACHE, _RUNTIME_CACHE, _RUNTIME_CFG_SNAPSHOT

    snapshot = _config_snapshot(cfg)

    with _RUNTIME_CACHE_LOCK:
        cached_state = _STATE_CACHE
        cached_runtime = _RUNTIME_CACHE
        if (
            cached_state is None
            or cached_runtime is None
            or _RUNTIME_CFG_SNAPSHOT != snapshot
        ):
            state = state_factory()
            runtime = runtime_builder(cfg)
            try:
                runtime.cfg = cfg
            except MAIN_FALLBACK_EXC:  # pragma: no cover - runtime without cfg attribute
                logger.debug("RUNTIME_CFG_ASSIGN_FAILED_REBUILD", exc_info=True)
            _STATE_CACHE = state
            _RUNTIME_CACHE = runtime
            _RUNTIME_CFG_SNAPSHOT = snapshot
            reused = False
        else:
            state = cached_state
            runtime = cached_runtime
            try:
                runtime.cfg = cfg
            except MAIN_FALLBACK_EXC:  # pragma: no cover - runtime without cfg attribute
                logger.debug("RUNTIME_CFG_ASSIGN_FAILED_REUSE", exc_info=True)
            reused = True

    return state, runtime, reused


def _reset_warmup_cooldown_timestamp() -> None:
    """Clear the cached state's cooldown after a warm-up cycle."""

    with _RUNTIME_CACHE_LOCK:
        state = _STATE_CACHE
        if state is None:
            return
        try:
            if hasattr(state, "last_run_at"):
                setattr(state, "last_run_at", None)
        except MAIN_FALLBACK_EXC:
            logger.debug("WARMUP_COOLDOWN_RESET_FAILED", exc_info=True)
            return


def _normalize_execution_phase(value: Any) -> str:
    token = str(value or "").strip().lower()
    if not token:
        return "unknown"
    return token


def _current_service_snapshot() -> dict[str, Any]:
    try:
        snapshot = runtime_state.observe_service_status()
    except MAIN_FALLBACK_EXC:
        logger.debug("SERVICE_STATUS_OBSERVE_FAILED", exc_info=True)
        return {}
    if not isinstance(snapshot, dict):
        return {}
    return snapshot


def _current_execution_phase() -> str:
    snapshot = _current_service_snapshot()
    return _normalize_execution_phase(snapshot.get("phase"))


def _set_execution_phase(
    phase: str,
    *,
    status: str | None = None,
    reason: str | None = None,
    cycle_index: int | None = None,
) -> None:
    global _LAST_EXECUTION_PHASE
    phase_token = _normalize_execution_phase(phase)
    snapshot = _current_service_snapshot()
    previous_phase = _normalize_execution_phase(snapshot.get("phase"))
    current_status = str(snapshot.get("status") or "").strip().lower() or "unknown"
    resolved_status = status or current_status
    if not resolved_status or resolved_status == "unknown":
        resolved_status = (
            "warming_up"
            if phase_token in {"bootstrap", "warmup", "reconcile", "active", "runtime"}
            else "unknown"
        )
    try:
        runtime_state.update_service_status(
            status=resolved_status,
            reason=reason,
            phase=phase_token,
            cycle_index=cycle_index,
        )
    except MAIN_FALLBACK_EXC:
        logger.debug("SERVICE_STATUS_PHASE_UPDATE_FAILED", exc_info=True)
        return
    if _LAST_EXECUTION_PHASE != phase_token or previous_phase != phase_token:
        logger.info(
            "EXECUTION_PHASE_TRANSITION",
            extra={
                "from_phase": previous_phase,
                "to_phase": phase_token,
                "status": resolved_status,
                "reason": reason,
                "cycle_index": cycle_index,
            },
        )
        _LAST_EXECUTION_PHASE = phase_token


def _resolve_active_service_status(
    *,
    provider_state: Mapping[str, Any] | None = None,
    broker_state: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Return ``(status, reason)`` for active runtime service readiness."""

    provider = provider_state if isinstance(provider_state, Mapping) else {}
    broker = broker_state if isinstance(broker_state, Mapping) else {}

    provider_status = str(provider.get("status") or "").strip().lower()
    provider_reason = str(provider.get("reason") or "").strip()
    provider_reason_token = provider_reason.strip().lower()
    provider_reason_code = str(provider.get("reason_code") or "").strip().lower()
    data_status = str(provider.get("data_status") or "").strip().lower()
    using_backup = bool(provider.get("using_backup"))

    broker_status = str(broker.get("status") or "").strip().lower()

    provider_down = provider_status in {"down", "disabled", "failed", "unreachable"}
    provider_ready = (
        provider_status in {"healthy", "ready"}
        and not using_backup
        and data_status not in {"degraded", "empty"}
    )
    broker_down = broker_status in {"down", "failed", "unreachable"}
    broker_ready = broker_status in {"reachable", "ready", "connected"}

    if provider_down:
        return ("degraded", provider_reason or "provider_down")
    if broker_down:
        return ("degraded", "broker_unreachable")
    if data_status in {"degraded", "empty"}:
        return ("degraded", "data_unavailable")
    if using_backup:
        return ("degraded", provider_reason or "provider_fallback_active")
    if broker_ready and (
        provider_reason_token == "market_closed"
        or provider_reason_code == "market_closed"
    ):
        return ("ready", "market_closed")
    if provider_ready and broker_ready:
        return ("ready", "runtime_health_ok")
    if provider_status in {"", "unknown"}:
        return ("warming_up", "provider_status_unknown")
    if broker_status in {"", "unknown"}:
        return ("warming_up", "broker_status_unknown")
    return ("warming_up", "runtime_health_pending")


def _refresh_active_service_status(
    *,
    cycle_index: int,
    provider_state: Mapping[str, Any] | None = None,
    broker_state: Mapping[str, Any] | None = None,
) -> None:
    """Refresh service status for the active phase using runtime provider/broker telemetry."""

    provider = provider_state
    broker = broker_state
    if provider is None:
        try:
            observed_provider = runtime_state.observe_data_provider_state()
        except MAIN_FALLBACK_EXC:
            observed_provider = {}
        provider = observed_provider if isinstance(observed_provider, Mapping) else {}
    if broker is None:
        try:
            observed_broker = runtime_state.observe_broker_status()
        except MAIN_FALLBACK_EXC:
            observed_broker = {}
        broker = observed_broker if isinstance(observed_broker, Mapping) else {}

    status, reason = _resolve_active_service_status(
        provider_state=provider,
        broker_state=broker,
    )
    _set_execution_phase(
        "active",
        status=status,
        reason=reason,
        cycle_index=cycle_index,
    )


def _timestamp_age_seconds(raw_value: Any) -> float | None:
    if raw_value in (None, ""):
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)
    age = (datetime.now(UTC) - parsed).total_seconds()
    return max(age, 0.0)


def _load_recent_execution_quality_metrics(
    *,
    decision_path: Path,
    window_seconds: float,
    max_rows: int,
    max_scan_bytes: int,
) -> dict[str, float]:
    """Return dup/ok gate rates for records inside the recent decision window."""

    if window_seconds <= 0.0 or max_rows <= 0 or max_scan_bytes <= 0:
        return {"rows": 0.0, "dup_rate": 0.0, "ok_rate": 0.0}

    # Read only the trailing budget so SLO checks do not rescan large decision logs every cycle.
    tail_rows: deque[str] = deque(maxlen=max_rows)
    try:
        file_size = decision_path.stat().st_size
        if file_size <= 0:
            return {"rows": 0.0, "dup_rate": 0.0, "ok_rate": 0.0}
        target_bytes = min(file_size, max_scan_bytes)
        read_size = min(128 * 1024, target_bytes)
        bytes_read = 0
        newline_count = 0
        chunks: list[bytes] = []
        with decision_path.open("rb") as handle:
            cursor = file_size
            while cursor > 0 and bytes_read < target_bytes:
                step = min(read_size, cursor, target_bytes - bytes_read)
                if step <= 0:
                    break
                cursor -= step
                handle.seek(cursor)
                chunk = handle.read(step)
                if not chunk:
                    break
                chunks.append(chunk)
                bytes_read += len(chunk)
                newline_count += chunk.count(b"\n")
                if newline_count >= (max_rows + 1):
                    break
        if not chunks:
            return {"rows": 0.0, "dup_rate": 0.0, "ok_rate": 0.0}
        for line in b"".join(reversed(chunks)).decode("utf-8", errors="ignore").splitlines():
            text = line.strip()
            if text:
                tail_rows.append(text)
    except OSError:
        return {"rows": 0.0, "dup_rate": 0.0, "ok_rate": 0.0}

    rows = 0
    dup_rows = 0
    ok_rows = 0
    for line in tail_rows:
        try:
            payload = json.loads(line)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping):
            continue
        record_ts = payload.get("bar_ts") or payload.get("ts") or payload.get("timestamp")
        age_seconds = _timestamp_age_seconds(record_ts)
        if age_seconds is None or age_seconds > window_seconds:
            continue

        gates_raw = payload.get("gates")
        if isinstance(gates_raw, (str, bytes, bytearray)):
            gate_items = [gates_raw]
        elif isinstance(gates_raw, list | tuple):
            gate_items = list(gates_raw)
        else:
            gate_items = []
        gate_tokens = {
            str(item).strip().upper()
            for item in gate_items
            if str(item).strip()
        }
        rows += 1
        if "CYCLE_DUPLICATE_INTENT" in gate_tokens:
            dup_rows += 1
        if "OK_TRADE" in gate_tokens:
            ok_rows += 1

    if rows <= 0:
        return {"rows": 0.0, "dup_rate": 0.0, "ok_rate": 0.0}
    denominator = float(rows)
    return {
        "rows": denominator,
        "dup_rate": float(dup_rows) / denominator,
        "ok_rate": float(ok_rows) / denominator,
    }


def _emit_execution_quality_alert(*, cycle_index: int, closed: bool) -> None:
    """Emit critical alerts when duplicate-intent dominates live execution windows."""

    global _EXECUTION_QUALITY_LAST_ALERT_TS
    enabled = bool(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_ALERT_ENABLED", True, cast=bool))
    if not enabled:
        return

    include_closed = bool(
        get_env("AI_TRADING_SLO_EXECUTION_QUALITY_INCLUDE_CLOSED", False, cast=bool)
    )
    if closed and not include_closed:
        _EXECUTION_QUALITY_LAST_ALERT_TS = 0.0
        return

    window_minutes = int(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_WINDOW_MINUTES", 30, cast=int))
    window_minutes = max(5, min(window_minutes, 240))
    window_seconds = float(window_minutes) * 60.0
    max_rows = int(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_MAX_ROWS", 5000, cast=int))
    max_rows = max(100, min(max_rows, 50000))
    max_scan_bytes = int(
        get_env(
            "AI_TRADING_SLO_EXECUTION_QUALITY_MAX_SCAN_BYTES",
            16 * 1024 * 1024,
            cast=int,
        )
    )
    max_scan_bytes = max(512 * 1024, min(max_scan_bytes, 256 * 1024 * 1024))
    min_rows = int(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_MIN_ROWS", 100, cast=int))
    min_rows = max(1, min(min_rows, max_rows))
    dup_rate_max = float(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_DUP_RATE_MAX", 0.70, cast=float))
    ok_rate_min = float(get_env("AI_TRADING_SLO_EXECUTION_QUALITY_OK_RATE_MIN", 0.02, cast=float))
    cooldown_seconds = float(
        get_env("AI_TRADING_SLO_EXECUTION_QUALITY_ALERT_COOLDOWN_SEC", 300.0, cast=float)
    )
    cooldown_seconds = max(0.0, min(cooldown_seconds, 86400.0))
    decision_log_raw = str(
        get_env("AI_TRADING_DECISION_LOG_PATH", "runtime/decision_records.jsonl", cast=str)
        or "runtime/decision_records.jsonl"
    )
    decision_path = resolve_runtime_artifact_path(
        decision_log_raw,
        default_relative="runtime/decision_records.jsonl",
    )
    metrics = _load_recent_execution_quality_metrics(
        decision_path=decision_path,
        window_seconds=window_seconds,
        max_rows=max_rows,
        max_scan_bytes=max_scan_bytes,
    )
    rows = int(metrics.get("rows", 0.0))
    if rows < min_rows:
        return

    dup_rate = float(metrics.get("dup_rate", 0.0))
    ok_rate = float(metrics.get("ok_rate", 0.0))
    breached = dup_rate > dup_rate_max and ok_rate < ok_rate_min
    if not breached:
        _EXECUTION_QUALITY_LAST_ALERT_TS = 0.0
        return

    now_wall_ts = float(time.time())
    if (
        cooldown_seconds > 0.0
        and _EXECUTION_QUALITY_LAST_ALERT_TS > 0.0
        and (now_wall_ts - float(_EXECUTION_QUALITY_LAST_ALERT_TS)) < cooldown_seconds
    ):
        return

    emit_runtime_alert(
        "ALERT_EXECUTION_QUALITY_DEGRADED",
        severity="critical",
        details={
            "cycle_index": int(cycle_index),
            "window_minutes": int(window_minutes),
            "rows": rows,
            "dup_rate": round(float(dup_rate), 6),
            "ok_rate": round(float(ok_rate), 6),
            "dup_rate_max": round(float(dup_rate_max), 6),
            "ok_rate_min": round(float(ok_rate_min), 6),
            "decision_path": str(decision_path),
            "market_closed": bool(closed),
        },
    )
    _EXECUTION_QUALITY_LAST_ALERT_TS = now_wall_ts


def _provider_fallback_active_for_timeframes(
    provider_state: Mapping[str, Any] | None,
    *,
    include_daily: bool,
) -> bool:
    """Return ``True`` when provider telemetry indicates fallback for selected frames."""

    if not isinstance(provider_state, Mapping):
        return False
    timeframe_state = provider_state.get("timeframes")
    if isinstance(timeframe_state, Mapping):
        for tf_key, tf_active in timeframe_state.items():
            try:
                tf_token = str(tf_key).strip().lower()
            except MAIN_FALLBACK_EXC:
                tf_token = str(tf_key)
            if not tf_token:
                continue
            is_minute = (
                tf_token.endswith("min")
                or "minute" in tf_token
                or tf_token in {"1m", "1min", "intraday"}
            )
            is_daily = tf_token.endswith("day") or tf_token in {"1d", "1day", "daily"}
            if is_minute or (include_daily and is_daily):
                try:
                    if bool(tf_active):
                        return True
                except MAIN_FALLBACK_EXC:
                    continue
        return False
    return bool(provider_state.get("using_backup"))


def _provider_family_token(raw_name: Any) -> str:
    """Collapse provider aliases into a stable family token for comparisons."""

    token = str(raw_name or "").strip().lower().replace("_", "-")
    if not token:
        return ""
    if token.startswith("alpaca"):
        return "alpaca"
    if token == "yfinance":
        return "yahoo"
    return token


def _emit_cycle_market_snapshot(*, cycle_index: int, closed: bool, interval_s: int) -> None:
    cadence_open = int(get_env("AI_TRADING_MARKET_SNAPSHOT_EVERY_N_CYCLES", 1, cast=int))
    cadence_open = max(1, cadence_open)
    cadence_closed = int(
        get_env(
            "AI_TRADING_MARKET_SNAPSHOT_EVERY_N_CYCLES_CLOSED",
            max(cadence_open, 5),
            cast=int,
        )
    )
    cadence_closed = max(1, cadence_closed)
    cadence = cadence_closed if closed else cadence_open
    if cycle_index % cadence != 0:
        return
    try:
        provider_state = runtime_state.observe_data_provider_state()
    except MAIN_FALLBACK_EXC:
        provider_state = {}
    try:
        quote_state = runtime_state.observe_quote_status()
    except MAIN_FALLBACK_EXC:
        quote_state = {}
    quote_allowed_raw: Any = None
    quote_status_token = ""
    if isinstance(quote_state, Mapping):
        quote_allowed_raw = quote_state.get("allowed")
        try:
            quote_status_token = str(quote_state.get("status") or "").strip().lower()
        except MAIN_FALLBACK_EXC:
            quote_status_token = ""
    quote_allowed_value: bool | None
    if quote_status_token in {"", "unknown"}:
        quote_allowed_value = None
    elif isinstance(quote_allowed_raw, bool):
        quote_allowed_value = quote_allowed_raw
    else:
        quote_allowed_value = None
    try:
        broker_state = runtime_state.observe_broker_status()
    except MAIN_FALLBACK_EXC:
        broker_state = {}
    try:
        service_state = runtime_state.observe_service_status()
    except MAIN_FALLBACK_EXC:
        service_state = {}
    provider_age_s = _timestamp_age_seconds(provider_state.get("updated"))
    logger.info(
        "CYCLE_MARKET_SNAPSHOT",
        extra={
            "cycle_index": cycle_index,
            "closed": bool(closed),
            "interval_s": int(max(interval_s, 0)),
            "service_status": service_state.get("status"),
            "service_phase": service_state.get("phase"),
            "provider_status": provider_state.get("status"),
            "provider_active": provider_state.get("active"),
            "provider_reason": provider_state.get("reason"),
            "provider_safe_mode": bool(provider_state.get("safe_mode")),
            "provider_age_s": provider_age_s,
            "quote_status": quote_state.get("status"),
            "quote_allowed": quote_allowed_value,
            "broker_status": broker_state.get("status"),
            "broker_connected": bool(broker_state.get("connected")),
            "broker_last_error": broker_state.get("last_error"),
        },
    )


def _emit_cycle_slo_alerts(
    *,
    cycle_index: int,
    compute_ms: float,
    closed: bool,
) -> None:
    global _PROVIDER_TELEMETRY_STALE_LAST_ALERT_TS
    global _PRIMARY_FALLBACK_STREAK_SINCE_TS, _PRIMARY_FALLBACK_LAST_ALERT_TS
    enabled = bool(get_env("AI_TRADING_CYCLE_SLO_ALERTS_ENABLED", True, cast=bool))
    if not enabled:
        return
    warn_ms = float(get_env("AI_TRADING_SLO_CYCLE_COMPUTE_WARN_MS", 30000, cast=float))
    crit_ms = float(get_env("AI_TRADING_SLO_CYCLE_COMPUTE_CRIT_MS", 60000, cast=float))
    if closed:
        warn_ms = float(
            get_env(
                "AI_TRADING_SLO_CYCLE_COMPUTE_WARN_MS_CLOSED",
                max(warn_ms, 120000.0),
                cast=float,
            )
        )
        crit_ms = float(
            get_env(
                "AI_TRADING_SLO_CYCLE_COMPUTE_CRIT_MS_CLOSED",
                max(crit_ms, warn_ms * 2.0),
                cast=float,
            )
        )
    warn_ms = max(0.0, warn_ms)
    crit_ms = max(warn_ms, crit_ms)
    if compute_ms >= crit_ms:
        emit_runtime_alert(
            "ALERT_CYCLE_COMPUTE_CRITICAL",
            severity="critical",
            details={
                "cycle_index": cycle_index,
                "compute_ms": round(float(compute_ms), 3),
                "threshold_ms": round(float(crit_ms), 3),
                "market_closed": bool(closed),
            },
        )
    elif compute_ms >= warn_ms:
        emit_runtime_alert(
            "ALERT_CYCLE_COMPUTE_WARNING",
            severity="warning",
            details={
                "cycle_index": cycle_index,
                "compute_ms": round(float(compute_ms), 3),
                "threshold_ms": round(float(warn_ms), 3),
                "market_closed": bool(closed),
            },
        )

    try:
        provider_state = runtime_state.observe_data_provider_state()
    except MAIN_FALLBACK_EXC:
        provider_state = {}
    provider_age_s = _timestamp_age_seconds(provider_state.get("updated"))
    stale_warn_s = float(get_env("AI_TRADING_SLO_PROVIDER_TELEMETRY_STALE_WARN_SEC", 300, cast=float))
    stale_warn_s = max(0.0, stale_warn_s)
    provider_status = str(provider_state.get("status") or "").strip().lower()
    primary_name = _provider_family_token(provider_state.get("primary"))
    active_name = _provider_family_token(provider_state.get("active"))
    using_backup = bool(provider_state.get("using_backup"))
    provider_primary_steady = (
        not using_backup
        and (not primary_name or not active_name or primary_name == active_name)
        and provider_status in {"", "unknown", "healthy", "ready"}
    )
    provider_state_stale = bool(
        provider_age_s is not None
        and stale_warn_s > 0.0
        and provider_age_s >= stale_warn_s
        and not provider_primary_steady
    )
    if provider_state_stale:
        stale_alert_cooldown_s = float(
            get_env("AI_TRADING_SLO_PROVIDER_TELEMETRY_STALE_ALERT_COOLDOWN_SEC", 120, cast=float)
        )
        stale_alert_cooldown_s = max(0.0, stale_alert_cooldown_s)
        now_wall_ts = float(time.time())
        should_emit_stale = (
            stale_alert_cooldown_s <= 0.0
            or _PROVIDER_TELEMETRY_STALE_LAST_ALERT_TS <= 0.0
            or (now_wall_ts - float(_PROVIDER_TELEMETRY_STALE_LAST_ALERT_TS)) >= stale_alert_cooldown_s
        )
        if should_emit_stale:
            severity = "critical" if provider_age_s >= (stale_warn_s * 2.0) else "warning"
            emit_runtime_alert(
                "ALERT_PROVIDER_TELEMETRY_STALE",
                severity=severity,
                details={
                    "cycle_index": cycle_index,
                    "provider_age_s": round(float(provider_age_s), 3),
                    "threshold_s": round(float(stale_warn_s), 3),
                    "provider_active": provider_state.get("active"),
                    "provider_status": provider_state.get("status"),
                },
            )
            _PROVIDER_TELEMETRY_STALE_LAST_ALERT_TS = now_wall_ts

    _emit_execution_quality_alert(cycle_index=cycle_index, closed=closed)

    fallback_alerts_enabled = bool(
        get_env("AI_TRADING_SLO_PRIMARY_FALLBACK_ALERT_ENABLED", True, cast=bool)
    )
    if not fallback_alerts_enabled:
        return
    # A backup historical provider is expected while the market is closed and
    # cannot affect execution.  Do not carry that off-hours streak into the
    # next session or page operators for an intentionally dormant primary.
    if closed:
        _PRIMARY_FALLBACK_STREAK_SINCE_TS = None
        _PRIMARY_FALLBACK_LAST_ALERT_TS = 0.0
        return
    # Fallback severity should only be evaluated when provider telemetry is fresh.
    if provider_state_stale:
        _PRIMARY_FALLBACK_STREAK_SINCE_TS = None
        _PRIMARY_FALLBACK_LAST_ALERT_TS = 0.0
        return

    include_daily_fallback = bool(
        get_env("AI_TRADING_SLO_PRIMARY_FALLBACK_INCLUDE_DAILY", False, cast=bool)
    )
    fallback_active = _provider_fallback_active_for_timeframes(
        provider_state,
        include_daily=include_daily_fallback,
    )
    now_wall_ts = float(time.time())
    if not fallback_active:
        _PRIMARY_FALLBACK_STREAK_SINCE_TS = None
        _PRIMARY_FALLBACK_LAST_ALERT_TS = 0.0
        return

    if _PRIMARY_FALLBACK_STREAK_SINCE_TS is None:
        _PRIMARY_FALLBACK_STREAK_SINCE_TS = now_wall_ts
        _PRIMARY_FALLBACK_LAST_ALERT_TS = 0.0

    fallback_duration_s = max(now_wall_ts - float(_PRIMARY_FALLBACK_STREAK_SINCE_TS), 0.0)
    fallback_warn_s = float(get_env("AI_TRADING_SLO_PRIMARY_FALLBACK_WARN_SEC", 300, cast=float))
    fallback_warn_s = max(0.0, fallback_warn_s)
    fallback_crit_s = float(
        get_env(
            "AI_TRADING_SLO_PRIMARY_FALLBACK_CRIT_SEC",
            max(fallback_warn_s * 2.0, 600.0),
            cast=float,
        )
    )
    fallback_crit_s = max(fallback_warn_s, fallback_crit_s)
    fallback_alert_cooldown_s = float(
        get_env("AI_TRADING_SLO_PRIMARY_FALLBACK_ALERT_COOLDOWN_SEC", 120, cast=float)
    )
    fallback_alert_cooldown_s = max(0.0, fallback_alert_cooldown_s)

    if fallback_warn_s <= 0.0 or fallback_duration_s < fallback_warn_s:
        return
    if (
        fallback_alert_cooldown_s > 0.0
        and _PRIMARY_FALLBACK_LAST_ALERT_TS > 0.0
        and (now_wall_ts - float(_PRIMARY_FALLBACK_LAST_ALERT_TS)) < fallback_alert_cooldown_s
    ):
        return

    severity = "critical" if fallback_duration_s >= fallback_crit_s else "warning"
    emit_runtime_alert(
        "ALERT_PRIMARY_FEED_FALLBACK_PROLONGED",
        severity=severity,
        details={
            "cycle_index": cycle_index,
            "fallback_duration_s": round(float(fallback_duration_s), 3),
            "warn_threshold_s": round(float(fallback_warn_s), 3),
            "critical_threshold_s": round(float(fallback_crit_s), 3),
            "provider_active": provider_state.get("active"),
            "provider_status": provider_state.get("status"),
            "provider_reason": provider_state.get("reason"),
            "include_daily_fallback": bool(include_daily_fallback),
        },
    )
    _PRIMARY_FALLBACK_LAST_ALERT_TS = now_wall_ts


def _maybe_build_bad_session_replay_dataset(
    *,
    trigger: str,
    detail: Mapping[str, Any] | None = None,
) -> None:
    enabled = bool(get_env("AI_TRADING_BAD_SESSION_REPLAY_ON_CRITICAL_ENABLED", True, cast=bool))
    if not enabled:
        return

    cooldown_s = max(
        0.0,
        float(get_env("AI_TRADING_BAD_SESSION_REPLAY_COOLDOWN_SEC", 300.0, cast=float)),
    )
    now_mono = float(time.monotonic())
    global _LAST_BAD_SESSION_REPLAY_TS
    with _BAD_SESSION_REPLAY_LOCK:
        if cooldown_s > 0.0 and (now_mono - _LAST_BAD_SESSION_REPLAY_TS) < cooldown_s:
            return
        _LAST_BAD_SESSION_REPLAY_TS = now_mono

    source_default = str(get_env("AI_TRADING_TCA_PATH", "runtime/tca_records.jsonl", cast=str))
    source_raw = str(
        get_env("AI_TRADING_BAD_SESSION_REPLAY_SOURCE_PATH", source_default, cast=str)
        or source_default
    )
    output_raw = str(
        get_env(
            "AI_TRADING_BAD_SESSION_REPLAY_OUTPUT_DIR",
            "runtime/replay_bad_session",
            cast=str,
        )
        or "runtime/replay_bad_session"
    )
    source_path = resolve_runtime_artifact_path(
        source_raw,
        default_relative=source_default or "runtime/tca_records.jsonl",
    )
    output_dir = resolve_runtime_artifact_path(
        output_raw,
        default_relative="runtime/replay_bad_session",
    )
    if not source_path.exists():
        logger.info(
            "BAD_SESSION_REPLAY_SOURCE_MISSING",
            extra={"trigger": trigger, "source_path": str(source_path)},
        )
        return

    try:
        from ai_trading.replay.bad_session import build_replay_dataset_from_bad_session
    except MAIN_FALLBACK_EXC:
        logger.debug("BAD_SESSION_REPLAY_IMPORT_FAILED", exc_info=True)
        return

    seed = int(get_env("AI_TRADING_BAD_SESSION_REPLAY_SEED", 42, cast=int))
    try:
        report = build_replay_dataset_from_bad_session(
            source_path,
            output_dir=output_dir,
            seed=seed,
        )
    except MAIN_FALLBACK_EXC as exc:
        logger.warning(
            "BAD_SESSION_REPLAY_BUILD_FAILED",
            extra={
                "trigger": trigger,
                "source_path": str(source_path),
                "output_dir": str(output_dir),
                "error": str(exc),
            },
        )
        return

    files = report.get("files", {}) if isinstance(report, Mapping) else {}
    file_count = len(files) if isinstance(files, Mapping) else 0
    bundle = report.get("bundle", {}) if isinstance(report, Mapping) else {}
    bundle_counts = bundle.get("counts", {}) if isinstance(bundle, Mapping) else {}
    bundle_event_count = 0
    if isinstance(bundle_counts, Mapping):
        for value in bundle_counts.values():
            try:
                bundle_event_count += max(int(value), 0)
            except (TypeError, ValueError):
                continue
    payload: dict[str, Any] = {
        "trigger": trigger,
        "source_path": str(source_path),
        "output_dir": str(output_dir),
        "manifest": report.get("manifest") if isinstance(report, Mapping) else None,
        "fingerprint": report.get("fingerprint") if isinstance(report, Mapping) else None,
        "file_count": file_count,
        "bundle_event_count": int(bundle_event_count),
    }
    if detail:
        payload["detail"] = dict(detail)
    if file_count <= 0 and bundle_event_count <= 0:
        logger.warning("BAD_SESSION_REPLAY_DATASET_EMPTY", extra=payload)
        return
    logger.info("BAD_SESSION_REPLAY_DATASET_BUILT", extra=payload)


def _collect_live_kpi_snapshot() -> tuple[dict[str, float], dict[str, Any]]:
    observation_sources: dict[str, Any] = {}
    drawdown = 0.0
    reject_rate_pct = 0.0
    execution_drift_bps = 0.0
    realized_slippage_bps = 0.0
    live_calibration_ece = 0.0
    live_calibration_brier = 0.0
    drift_psi = 0.0
    label_drift_psi = 0.0
    residual_drift_psi = 0.0
    order_pacing_cap_hit_rate_pct = 0.0
    pending_oldest_age_sec = 0.0
    reject_samples = 0
    drift_samples = 0
    slippage_samples = 0
    calibration_ece_samples = 0
    calibration_brier_samples = 0
    drift_psi_samples = 0
    label_drift_samples = 0
    residual_drift_samples = 0
    pacing_samples = 0
    pending_samples = 0

    try:
        from ai_trading.monitoring.slo import get_slo_monitor

        monitor = get_slo_monitor()
        reject_status = monitor.get_slo_status("order_reject_rate_pct")
        drift_status = monitor.get_slo_status("execution_drift_bps")
        slippage_status = monitor.get_slo_status("realized_slippage_bps")
        calibration_ece_status = monitor.get_slo_status("live_calibration_ece")
        calibration_brier_status = monitor.get_slo_status("live_calibration_brier")
        drift_psi_status = monitor.get_slo_status("drift_psi")
        label_drift_status = monitor.get_slo_status("label_drift_psi")
        residual_drift_status = monitor.get_slo_status("residual_drift_psi")
        pacing_status = monitor.get_slo_status("order_pacing_cap_hit_rate_pct")
        pending_status = monitor.get_slo_status("pending_oldest_age_sec")
        observation_sources = {
            key: value.get('last_observation_at') if isinstance(value, Mapping) else None
            for key, value in {'reject': reject_status, 'execution_drift': drift_status,
                               'ece': calibration_ece_status, 'brier': calibration_brier_status,
                               'psi': drift_psi_status}.items()
        }

        def _extract_metric(status: Any) -> tuple[float, int]:
            if not isinstance(status, Mapping):
                return (0.0, 0)
            try:
                value = float(status.get("current_value") or 0.0)
            except (TypeError, ValueError):
                value = 0.0
            try:
                samples = int(status.get("sample_count") or 0)
            except (TypeError, ValueError):
                samples = 0
            return (value, max(samples, 0))

        reject_rate_pct, reject_samples = _extract_metric(reject_status)
        execution_drift_bps, drift_samples = _extract_metric(drift_status)
        realized_slippage_bps, slippage_samples = _extract_metric(slippage_status)
        live_calibration_ece, calibration_ece_samples = _extract_metric(calibration_ece_status)
        live_calibration_brier, calibration_brier_samples = _extract_metric(calibration_brier_status)
        drift_psi, drift_psi_samples = _extract_metric(drift_psi_status)
        label_drift_psi, label_drift_samples = _extract_metric(label_drift_status)
        residual_drift_psi, residual_drift_samples = _extract_metric(residual_drift_status)
        order_pacing_cap_hit_rate_pct, pacing_samples = _extract_metric(pacing_status)
        pending_oldest_age_sec, pending_samples = _extract_metric(pending_status)
    except MAIN_FALLBACK_EXC:
        logger.debug("LIVE_KPI_SLO_SNAPSHOT_FAILED", exc_info=True)

    try:
        bot_engine_module = sys.modules.get("ai_trading.core.bot_engine")
        current_drawdown = getattr(bot_engine_module, "_current_drawdown", None)
        if callable(current_drawdown):
            drawdown = float(current_drawdown() or 0.0)
    except MAIN_FALLBACK_EXC:
        logger.debug("LIVE_KPI_DRAWDOWN_SNAPSHOT_FAILED", exc_info=True)

    live_kpis = {
        "max_drawdown": max(0.0, drawdown),
        "reject_rate": max(0.0, reject_rate_pct) / 100.0,
        "execution_drift_bps": max(0.0, execution_drift_bps),
        "realized_slippage_bps": max(0.0, realized_slippage_bps),
        "live_calibration_ece": max(0.0, live_calibration_ece),
        "live_calibration_brier": max(0.0, live_calibration_brier),
        "drift_psi": max(0.0, drift_psi),
        "label_drift_psi": max(0.0, label_drift_psi),
        "residual_drift_psi": max(0.0, residual_drift_psi),
        "order_pacing_cap_hit_rate_pct": max(0.0, order_pacing_cap_hit_rate_pct),
        "pending_oldest_age_sec": max(0.0, pending_oldest_age_sec),
    }
    insufficient_data_metrics: list[str] = []
    sample_mapping = {
        "reject_rate": reject_samples,
        "execution_drift_bps": drift_samples,
        "realized_slippage_bps": slippage_samples,
        "live_calibration_ece": calibration_ece_samples,
        "live_calibration_brier": calibration_brier_samples,
        "drift_psi": drift_psi_samples,
        "label_drift_psi": label_drift_samples,
        "residual_drift_psi": residual_drift_samples,
        "order_pacing_cap_hit_rate_pct": pacing_samples,
        "pending_oldest_age_sec": pending_samples,
    }
    for metric_name, samples in sample_mapping.items():
        if int(max(samples, 0)) <= 0:
            insufficient_data_metrics.append(metric_name)

    diagnostics = {
        "observation_id": hashlib.sha256(json.dumps(
            {"sources": observation_sources, "drawdown": drawdown}, sort_keys=True
        ).encode()).hexdigest() if any(observation_sources.values()) else None,
        "reject_rate_pct": reject_rate_pct if reject_samples > 0 else None,
        "execution_drift_bps": execution_drift_bps if drift_samples > 0 else None,
        "realized_slippage_bps": realized_slippage_bps if slippage_samples > 0 else None,
        "live_calibration_ece": live_calibration_ece if calibration_ece_samples > 0 else None,
        "live_calibration_brier": (
            live_calibration_brier if calibration_brier_samples > 0 else None
        ),
        "drift_psi": drift_psi if drift_psi_samples > 0 else None,
        "label_drift_psi": label_drift_psi if label_drift_samples > 0 else None,
        "residual_drift_psi": (
            residual_drift_psi if residual_drift_samples > 0 else None
        ),
        "order_pacing_cap_hit_rate_pct": (
            order_pacing_cap_hit_rate_pct if pacing_samples > 0 else None
        ),
        "pending_oldest_age_sec": pending_oldest_age_sec if pending_samples > 0 else None,
        "reject_samples": reject_samples,
        "drift_samples": drift_samples,
        "slippage_samples": slippage_samples,
        "calibration_ece_samples": calibration_ece_samples,
        "calibration_brier_samples": calibration_brier_samples,
        "drift_psi_samples": drift_psi_samples,
        "label_drift_samples": label_drift_samples,
        "residual_drift_samples": residual_drift_samples,
        "pacing_samples": pacing_samples,
        "pending_samples": pending_samples,
        "insufficient_data_metrics": sorted(insufficient_data_metrics),
    }
    return live_kpis, diagnostics


def _resolve_runtime_promotion_strategies(promotion_manager: Any) -> list[str]:
    raw = str(get_env("AI_TRADING_PROMOTION_RUNTIME_STRATEGIES", "", cast=str) or "").strip()
    if not raw:
        raw = str(get_env("AI_TRADING_PROMOTION_RUNTIME_STRATEGY", "", cast=str) or "").strip()

    tokens = [token.strip() for token in raw.split(",") if token and token.strip()]
    if tokens:
        return sorted(set(tokens))

    strategies: set[str] = set()
    try:
        registry = getattr(promotion_manager, "registry", None)
        model_index = getattr(registry, "model_index", {})
        if isinstance(model_index, Mapping):
            for info in model_index.values():
                if not isinstance(info, Mapping):
                    continue
                governance = info.get("governance", {})
                if not isinstance(governance, Mapping):
                    continue
                if str(governance.get("status") or "").strip().lower() != "production":
                    continue
                strategy = str(info.get("strategy") or "").strip()
                if strategy:
                    strategies.add(strategy)
    except MAIN_FALLBACK_EXC:
        logger.debug("PROMOTION_RUNTIME_STRATEGY_DISCOVERY_FAILED", exc_info=True)

    if not strategies:
        strategies.add("ml_edge")
    return sorted(strategies)


def _maybe_evaluate_live_kpi_control_band_rollbacks(*, cycle_index: int) -> None:
    enabled = bool(get_env("AI_TRADING_PROMOTION_LIVE_KPI_GUARD_ENABLED", True, cast=bool))
    if not enabled:
        return

    interval_s = max(
        0.0,
        float(get_env("AI_TRADING_PROMOTION_LIVE_KPI_GUARD_INTERVAL_SEC", 60.0, cast=float)),
    )
    now_mono = float(time.monotonic())
    global _LAST_PROMOTION_KPI_GUARD_TS
    with _PROMOTION_KPI_GUARD_LOCK:
        if interval_s > 0.0 and (now_mono - _LAST_PROMOTION_KPI_GUARD_TS) < interval_s:
            return
        _LAST_PROMOTION_KPI_GUARD_TS = now_mono

    try:
        from ai_trading.governance.promotion import get_promotion_manager
    except MAIN_FALLBACK_EXC:
        logger.debug("LIVE_KPI_PROMOTION_IMPORT_FAILED", exc_info=True)
        return

    promotion_manager = get_promotion_manager()
    strategies = _resolve_runtime_promotion_strategies(promotion_manager)
    if not strategies:
        return
    consecutive_required = max(
        1,
        int(
            get_env(
                "AI_TRADING_PROMOTION_LIVE_KPI_BREACH_CONSECUTIVE_REQUIRED",
                1,
                cast=int,
            )
        ),
    )
    live_kpis, diagnostics = _collect_live_kpi_snapshot()
    identified_kpis = dict(live_kpis, observation_id=diagnostics.get('observation_id'))

    triggered: list[dict[str, Any]] = []
    for strategy in strategies:
        try:
            result = promotion_manager.evaluate_live_kpis_and_maybe_rollback(
                strategy=str(strategy),
                live_kpis=identified_kpis,
                force=True,
                allow_rollback=False,
            )
        except MAIN_FALLBACK_EXC:
            logger.debug(
                "LIVE_KPI_CONTROL_BAND_EVAL_FAILED",
                extra={"strategy": strategy},
                exc_info=True,
            )
            continue
        breached = bool(result.get("breached"))
        if breached:
            with _PROMOTION_KPI_STREAK_LOCK:
                try:
                    streak = int(result.get("consecutive_breach_count", 0) or 0)
                except (TypeError, ValueError):
                    streak = 0
                _PROMOTION_KPI_BREACH_STREAKS[strategy] = streak
        else:
            with _PROMOTION_KPI_STREAK_LOCK:
                _PROMOTION_KPI_BREACH_STREAKS.pop(strategy, None)
            continue

        if streak < consecutive_required:
            logger.warning(
                "LIVE_KPI_CONTROL_BAND_BREACH_PENDING",
                extra={
                    "strategy": strategy,
                    "breaches": result.get("breaches", {}),
                    "consecutive_breach_count": streak,
                    "required_consecutive_breaches": consecutive_required,
                },
            )
            continue

        try:
            result = promotion_manager.evaluate_live_kpis_and_maybe_rollback(
                strategy=str(strategy),
                live_kpis=identified_kpis,
                force=True,
                allow_rollback=True,
            )
        except MAIN_FALLBACK_EXC:
            logger.debug(
                "LIVE_KPI_CONTROL_BAND_ROLLBACK_EVAL_FAILED",
                extra={"strategy": strategy},
                exc_info=True,
            )
            continue
        result["consecutive_breach_count"] = streak
        result["required_consecutive_breaches"] = consecutive_required
        if bool(result.get("triggered")):
            with _PROMOTION_KPI_STREAK_LOCK:
                _PROMOTION_KPI_BREACH_STREAKS.pop(strategy, None)
            payload = dict(result)
            payload["strategy"] = strategy
            triggered.append(payload)
            emit_runtime_alert(
                "ALERT_PROMOTION_CONTROL_BAND_ROLLBACK_TRIGGERED",
                severity="error",
                details=payload,
            )
        else:
            logger.warning("LIVE_KPI_CONTROL_BAND_BREACH", extra=result)

    log_live_kpis = dict(live_kpis)
    for metric_name in diagnostics.get("insufficient_data_metrics", []):
        if metric_name in log_live_kpis:
            log_live_kpis[metric_name] = None

    logger.info(
        "LIVE_KPI_CONTROL_BAND_EVALUATED",
        extra={
            "cycle_index": int(max(cycle_index, 0)),
            "strategies": strategies,
            "required_consecutive_breaches": consecutive_required,
            "live_kpis": log_live_kpis,
            "diagnostics": diagnostics,
            "rollbacks_triggered": len(triggered),
        },
    )


def _emit_data_config_log(settings: Any, cfg_obj: Any) -> None:
    """Log the resolved feed/provider configuration after any fallbacks."""

    provider_for_log = (
        getattr(cfg_obj, "data_provider", None)
        or _managed_env("DATA_PROVIDER")
        or "unknown"
    )
    feed_for_log = getattr(settings, "alpaca_data_feed", "")
    adjustment_for_log = getattr(settings, "alpaca_adjustment", "")
    try:
        trading_cfg = get_trading_config()
    except MAIN_FALLBACK_EXC:
        logger.debug("TRADING_CONFIG_LOG_SNAPSHOT_UNAVAILABLE", exc_info=True)
        trading_cfg = None
    if trading_cfg is not None:
        provider_candidate = getattr(trading_cfg, "data_provider", None)
        if provider_candidate:
            provider_for_log = provider_candidate
        feed_candidate = getattr(trading_cfg, "alpaca_data_feed", None)
        if feed_candidate:
            feed_for_log = feed_candidate
        adj_candidate = getattr(trading_cfg, "alpaca_adjustment", None)
        if adj_candidate:
            adjustment_for_log = adj_candidate
    provider_normalized = str(provider_for_log or "unknown").strip().lower()
    feed_normalized = str(feed_for_log or "").strip().lower()
    mismatch_detected = False
    if trading_cfg is not None:
        mismatch_detected = bool(getattr(trading_cfg, "alpaca_feed_ignored", False))
    if not mismatch_detected and feed_normalized in {"iex", "sip"}:
        mismatch_detected = provider_normalized not in {"alpaca", "alpaca_iex", "alpaca_sip"}
    note_msg = None
    if mismatch_detected:
        note_msg = "feed only used with alpaca* providers"
    log_message = "DATA_CONFIG feed=%s adjustment=%s timeframe=1Day/1Min provider=%s" % (
        str(feed_for_log or ""),
        str(adjustment_for_log or ""),
        str(provider_for_log or "unknown"),
    )
    if note_msg:
        log_message = f"{log_message} note={note_msg}"
    log_extra = {
        "feed": str(feed_for_log or ""),
        "adjustment": str(adjustment_for_log or ""),
        "provider": str(provider_for_log or "unknown"),
    }
    if note_msg:
        log_extra["note"] = note_msg
    logger.info(log_message, extra=log_extra)
    # Seed provider runtime telemetry at startup so health surfaces have a
    # concrete freshness timestamp even before the first fetch cycle.
    runtime_provider = provider_normalized or "unknown"
    if runtime_provider.startswith("alpaca"):
        runtime_provider = "alpaca"
    runtime_state.update_data_provider_state(
        primary=runtime_provider,
        active=runtime_provider,
        using_backup=False,
        timeframe="1Min",
        reason="startup_config_resolved",
        status="warming_up",
        data_status="warming_up",
    )


def _log_config_effective_summary(cfg: Any) -> None:
    """Emit a redacted startup config summary with deterministic snapshot hash."""

    try:
        snapshot_fn = getattr(cfg, "snapshot_sanitized", None)
        if callable(snapshot_fn):
            snapshot = dict(snapshot_fn())
        else:
            to_dict_fn = getattr(cfg, "to_dict", None)
            snapshot = dict(to_dict_fn()) if callable(to_dict_fn) else {}
        snapshot_hash = config_snapshot_hash(cfg)
        include_snapshot = bool(
            get_env("AI_TRADING_STARTUP_CONFIG_VERBOSE", False, cast=bool)
        )
        extra_payload: dict[str, Any] = {
            "config_snapshot_hash": snapshot_hash,
            "config_snapshot_fields": int(len(snapshot)),
        }
        if include_snapshot:
            extra_payload["config_snapshot"] = snapshot
        logger.info(
            "CONFIG_EFFECTIVE_SUMMARY",
            extra=extra_payload,
        )
    except MAIN_FALLBACK_EXC:
        debug_log = getattr(logger, "debug", None)
        if callable(debug_log):
            debug_log("CONFIG_EFFECTIVE_SUMMARY_FAILED", exc_info=True)


def _is_truthy_env(name: str) -> bool:
    """Return ``True`` when environment variable ``name`` is truthy."""

    value = str(_managed_env(name, "") or "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _is_test_mode() -> bool:
    """Detect whether the process is running under automated tests."""

    def _flag_enabled(flag: str) -> bool:
        raw = _managed_env(flag)
        if raw is None:
            return False
        candidate = str(raw).strip()
        if not candidate:
            return False
        return candidate.lower() not in {"0", "false", "no", "off"}

    return (
        any(_flag_enabled(flag) for flag in ("PYTEST_RUNNING", "TESTING"))
        or bool(str(_managed_env("PYTEST_CURRENT_TEST", "") or "").strip())
        or "pytest" in sys.modules
    )


def preflight_import_health() -> bool:
    """Run best-effort import checks returning ``True`` when all succeed."""

    import importlib

    if _is_truthy_env("IMPORT_PREFLIGHT_DISABLED"):
        logger.info("IMPORT_PREFLIGHT_SKIPPED", extra={"reason": "env_override"})
        return True

    feed_validation_failed = False
    core_modules = [
        "ai_trading.core.bot_engine",
        "ai_trading.risk.engine",
        "ai_trading.rl_trading",
        "ai_trading.telemetry.metrics_logger",
        "alpaca.trading.client",
    ]
    failures: list[dict[str, str]] = []
    for mod in core_modules:
        try:
            importlib.import_module(mod)
        except (ImportError, RuntimeError) as exc:  # pragma: no cover - surface import issues
            info = {
                "module_name": mod,
                "error": repr(exc),
                "exc_type": exc.__class__.__name__,
            }
            failures.append(info)
            logger.error("IMPORT_PREFLIGHT_FAILED", extra=info)

    if failures:
        logger.warning(
            "IMPORT_PREFLIGHT_DEGRADED",
            extra={"failed_modules": [f["module_name"] for f in failures]},
        )
    else:
        logger.info("IMPORT_PREFLIGHT_OK")
        feed_snapshot = enforce_alpaca_feed_policy()
        if feed_snapshot:
            status = feed_snapshot.get("status")
            log_fn = logger.info
            if status == "fallback":
                log_fn = logger.warning
            log_extra = dict(feed_snapshot)
            if log_fn is logger.warning or status == "fallback":
                context_extra: dict[str, Any] = {}
                candidate_cfg = None
                try:
                    candidate_cfg = get_trading_config()
                except MAIN_FALLBACK_EXC:
                    candidate_cfg = None
                settings_obj = None
                try:
                    settings_obj = get_settings()
                except MAIN_FALLBACK_EXC:
                    settings_obj = None
                for attr in ("paper", "alpaca_base_url", "alpaca_has_sip", "alpaca_allow_sip"):
                    value = None
                    if candidate_cfg is not None and hasattr(candidate_cfg, attr):
                        value = getattr(candidate_cfg, attr)
                    if value is None and settings_obj is not None and hasattr(settings_obj, attr):
                        value = getattr(settings_obj, attr)
                    if value is not None:
                        context_extra[attr] = value
                if context_extra:
                    log_extra.update(context_extra)
            log_fn("ALPACA_PROVIDER_PREFLIGHT", extra=log_extra)

    ensure_trade_log_path()
    return not failures and not feed_validation_failed


def should_enforce_strict_import_preflight() -> bool:
    """Return ``True`` when import preflight failures should abort startup."""

    if _is_truthy_env("IMPORT_PREFLIGHT_STRICT"):
        return True

    if _is_truthy_env("IMPORT_PREFLIGHT_DISABLED"):
        return False

    if any(
        _is_truthy_env(flag)
        for flag in ("AI_TRADING_SYSTEMD_COMPAT", "SYSTEMD_COMPAT", "SYSTEMD_COMPAT_MODE")
    ):
        logger.info("IMPORT_PREFLIGHT_COMPAT_MODE", extra={"mode": "systemd"})
        return False

    if _is_truthy_env("PYTEST_RUNNING"):
        logger.info("IMPORT_PREFLIGHT_RELAXED", extra={"reason": "pytest_running"})
        return False

    if str(_managed_env("PYTEST_CURRENT_TEST", "") or "").strip():
        has_key, has_secret = alpaca_credential_status()
        if not (has_key and has_secret):
            logger.info(
                "IMPORT_PREFLIGHT_RELAXED",
                extra={"reason": "pytest_missing_credentials"},
            )
            return False

    return True


def _check_alpaca_sdk() -> None:
    """Ensure the Alpaca SDK is installed before continuing."""

    if ALPACA_AVAILABLE:
        return

    if not should_enforce_strict_import_preflight():
        logger.warning(
            "ALPACA_SDK_CHECK_SKIPPED_UNDER_TEST",
            extra={"reason": "import_preflight_relaxed"},
        )
        return

    logger.error("ALPACA_SDK_REQUIRED: pip install alpaca-py==0.42.1 is required")
    raise SystemExit(1)


def run_cycle() -> None:
    """Execute a single trading cycle using the core bot engine."""

    global _STARTUP_PENDING_RECONCILED

    if should_stop():
        logger.info("CYCLE_STOP_REQUESTED", extra={"stage": "start"})
        return

    import ai_trading.alpaca_api as alpaca_api

    alpaca_namespace = vars(alpaca_api)
    alpaca_get = alpaca_namespace.get("alpaca_get")
    if not callable(alpaca_get):
        alpaca_get = getattr(alpaca_api, "alpaca_get", None)
    is_service_available = alpaca_namespace.get("is_alpaca_service_available")
    if not callable(is_service_available):
        is_service_available = getattr(alpaca_api, "is_alpaca_service_available", None)
    set_service_available = alpaca_namespace.get("_set_alpaca_service_available")
    if not callable(set_service_available):
        set_service_available = getattr(alpaca_api, "_set_alpaca_service_available", None)
    auth_error_type = alpaca_namespace.get("AlpacaAuthenticationError")
    if not isinstance(auth_error_type, type):
        auth_error_type = getattr(alpaca_api, "AlpacaAuthenticationError", None)
    get_service_status = alpaca_namespace.get("get_alpaca_service_status")
    retry_ready = alpaca_namespace.get("alpaca_preflight_retry_ready")
    record_preflight_failure = alpaca_namespace.get("record_alpaca_preflight_failure")

    def _set_alpaca_service_state(value: bool) -> None:
        if callable(set_service_available):
            try:
                set_service_available(bool(value))
                return
            except MAIN_FALLBACK_EXC:
                pass
        alpaca_namespace["_ALPACA_SERVICE_AVAILABLE"] = bool(value)

    def _alpaca_service_available() -> bool:
        if callable(is_service_available):
            try:
                return bool(is_service_available())
            except MAIN_FALLBACK_EXC:
                pass
        return bool(alpaca_namespace.get("_ALPACA_SERVICE_AVAILABLE", True))

    execution_mode = str(get_env("EXECUTION_MODE", "sim", cast=str) or "sim").lower()
    warmup_mode = str(_managed_env("AI_TRADING_WARMUP_MODE", "") or "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if warmup_mode:
        _set_execution_phase(
            "warmup",
            status="warming_up",
            reason="warmup_cycle",
        )
    elif _STARTUP_PENDING_RECONCILED:
        _set_execution_phase("active")
    if execution_mode == "disabled":
        _set_alpaca_service_state(False)
        _log_auth_preflight_failure(
            detail="Execution mode is disabled",
            action="Set AI_TRADING_EXECUTION_MODE to paper or live",
        )
        return

    if execution_mode in {"paper", "live"}:
        has_key, has_secret = alpaca_credential_status()
        if not (has_key and has_secret):
            _set_alpaca_service_state(False)
            _log_auth_preflight_failure(
                detail="Missing Alpaca API credentials",
                action="Verify ALPACA_API_KEY/ALPACA_SECRET_KEY",
            )
            return

    cfg = None
    try:
        cfg = get_trading_config()
        rth_only = bool(getattr(cfg, "rth_only", True))
        allow_extended = bool(getattr(cfg, "allow_extended", False))
    except MAIN_FALLBACK_EXC:
        rth_only = True
        allow_extended = False
    allow_after_hours = bool(get_env("ALLOW_AFTER_HOURS", "0", cast=bool))
    allow_extended = allow_extended or allow_after_hours
    if (rth_only or not allow_extended):
        try:
            if not _is_market_open_base():
                _maybe_trigger_market_close_training()
                closed_skip_ttl_s = _resolve_info_log_ttl_seconds(
                    "AI_TRADING_MARKET_CLOSED_SKIP_LOG_TTL_SEC",
                    300.0,
                )
                if _should_emit_info_log(
                    "MARKET_CLOSED_SKIP_CYCLE",
                    ttl_seconds=closed_skip_ttl_s,
                ):
                    logger.info("MARKET_CLOSED_SKIP_CYCLE")
                try:
                    runtime_state.update_data_provider_state(
                        status="warming_up",
                        data_status="warming_up",
                        reason="market_closed",
                        timeframe="1Min",
                    )
                except MAIN_FALLBACK_EXC:
                    logger.debug(
                        "MARKET_CLOSED_PROVIDER_RUNTIME_STATE_UPDATE_FAILED",
                        exc_info=True,
                    )
                try:
                    post_sync_enabled = bool(getattr(cfg, "post_submit_broker_sync", True))
                except (TypeError, ValueError):
                    post_sync_enabled = True
                if post_sync_enabled and cfg is not None:
                    try:
                        from ai_trading.core.bot_engine import BotState, get_ctx
                        from ai_trading.core.execution_flow import check_eod_positions_after_close
                        from ai_trading.core.runtime import build_runtime, enhance_runtime_with_context
                    except MAIN_FALLBACK_EXC:
                        if _should_emit_info_log(
                            "MARKET_CLOSED_BROKER_SYNC_IMPORT_FAILED",
                            ttl_seconds=300.0,
                        ):
                            logger.warning(
                                "MARKET_CLOSED_BROKER_SYNC_IMPORT_FAILED",
                                exc_info=True,
                            )
                    else:
                        try:
                            _state, runtime_obj, _ = _resolve_cached_context(cfg, BotState, build_runtime)
                            runtime_obj = enhance_runtime_with_context(runtime_obj, get_ctx())
                            engine_obj = getattr(runtime_obj, "execution_engine", None)
                            if engine_obj is None or not hasattr(engine_obj, "synchronize_broker_state"):
                                if _should_emit_info_log(
                                    "MARKET_CLOSED_BROKER_SYNC_SKIPPED_NO_ENGINE",
                                    ttl_seconds=300.0,
                                ):
                                    logger.info(
                                        "MARKET_CLOSED_BROKER_SYNC_SKIPPED",
                                        extra={"reason": "no_execution_engine"},
                                    )
                            else:
                                snapshot = engine_obj.synchronize_broker_state()
                                snapshot_fresh = bool(
                                    getattr(snapshot, "fresh", True)
                                )
                                open_orders_fresh = bool(
                                    getattr(snapshot, "open_orders_fresh", snapshot_fresh)
                                )
                                positions_fresh = bool(
                                    getattr(snapshot, "positions_fresh", snapshot_fresh)
                                )
                                failed_components = tuple(
                                    getattr(snapshot, "failed_components", ()) or ()
                                )
                                snapshot_error = getattr(snapshot, "last_error", None)
                                try:
                                    open_orders_count = len(getattr(snapshot, "open_orders", ()) or ())
                                except MAIN_FALLBACK_EXC:
                                    open_orders_count = 0
                                try:
                                    positions_count = len(getattr(snapshot, "positions", ()) or ())
                                except MAIN_FALLBACK_EXC:
                                    positions_count = 0
                                try:
                                    runtime_state.update_broker_status(
                                        connected=bool(snapshot is not None and snapshot_fresh),
                                        fresh=snapshot_fresh,
                                        open_orders_fresh=open_orders_fresh,
                                        positions_fresh=positions_fresh,
                                        last_error=(
                                            None
                                            if snapshot_fresh
                                            else str(
                                                snapshot_error
                                                or "broker_sync_unavailable"
                                            )
                                        ),
                                        failed_components=failed_components,
                                        consecutive_failures=int(
                                            getattr(
                                                snapshot,
                                                "consecutive_failures",
                                                0,
                                            )
                                            or 0
                                        ),
                                        stale_age_s=getattr(
                                            snapshot,
                                            "stale_age_s",
                                            None,
                                        ),
                                        status=(
                                            "connected"
                                            if snapshot_fresh
                                            else "degraded"
                                        ),
                                        open_orders_count=int(open_orders_count),
                                        positions_count=int(positions_count),
                                    )
                                except MAIN_FALLBACK_EXC:
                                    logger.debug(
                                        "MARKET_CLOSED_BROKER_SYNC_RUNTIME_STATE_UPDATE_FAILED",
                                        exc_info=True,
                                    )
                                logger.info(
                                    "BROKER_SYNC",
                                    extra={
                                        "open_orders": int(open_orders_count),
                                        "positions": int(positions_count),
                                        "fresh": snapshot_fresh,
                                        "failed_components": list(
                                            failed_components
                                        ),
                                    },
                                )
                                _check_broker_account_configuration(
                                    getattr(engine_obj, "trading_client", None),
                                    getattr(runtime_obj, "api", None),
                                )
                            # Cycles stop at the close, so the EOD finalizer never
                            # sees a position that was left open: check it here.
                            check_eod_positions_after_close(runtime_obj)
                        except MAIN_FALLBACK_EXC:
                            if _should_emit_info_log(
                                "MARKET_CLOSED_BROKER_SYNC_FAILED",
                                ttl_seconds=300.0,
                            ):
                                logger.warning(
                                    "MARKET_CLOSED_BROKER_SYNC_FAILED",
                                    exc_info=True,
                                )
                return
        except MAIN_FALLBACK_EXC:
            logger.debug("MARKET_OPEN_CHECK_FAILED", exc_info=True)

    service_status = get_service_status() if callable(get_service_status) else {}
    failure_kind = str(service_status.get("failure_kind") or "").strip().lower()
    transient_retry_due = bool(
        failure_kind == "transient"
        and callable(retry_ready)
        and retry_ready()
    )
    if not _alpaca_service_available() and not transient_retry_due:
        if failure_kind == "transient":
            runtime_state.update_service_status(
                status="degraded",
                reason="alpaca_preflight_backoff",
                phase="active",
            )
            if _should_emit_info_log(
                "ALPACA_PREFLIGHT_BACKOFF",
                ttl_seconds=60.0,
            ):
                logger.warning(
                    "ALPACA_PREFLIGHT_BACKOFF",
                    extra={
                        "retry_in_seconds": service_status.get("retry_in_seconds"),
                        "consecutive_failures": service_status.get(
                            "consecutive_failures"
                        ),
                    },
                )
            return
        _log_auth_preflight_failure(
            detail=str(
                service_status.get("last_error")
                or "Alpaca authentication previously marked unavailable"
            ),
            action="Verify ALPACA_API_KEY/ALPACA_SECRET_KEY",
        )
        runtime_state.update_service_status(
            status="failed",
            reason="alpaca_preflight_unavailable",
            phase="active",
        )
        return

    if not callable(alpaca_get):
        _set_alpaca_service_state(False)
        _log_auth_preflight_failure(
            detail="Alpaca API client is unavailable",
            action="Verify Alpaca SDK/runtime initialization",
        )
        return

    try:
        alpaca_get("/v2/account/configurations", timeout=5)
    except MAIN_FALLBACK_EXC as exc:  # pragma: no cover - defensive
        # Handle stale-module exception identity mismatches during reload-heavy
        # test flows by matching the canonical auth exception name as fallback.
        is_auth_failure = (
            isinstance(auth_error_type, type)
            and isinstance(exc, auth_error_type)
        ) or exc.__class__.__name__ == "AlpacaAuthenticationError"
        if is_auth_failure:
            if callable(record_preflight_failure):
                record_preflight_failure(
                    str(exc),
                    failure_kind="authentication",
                )
            else:
                _set_alpaca_service_state(False)
            _log_auth_preflight_failure(
                detail=str(exc),
                action="Verify ALPACA_API_KEY/ALPACA_SECRET_KEY",
            )
            runtime_state.update_service_status(
                status="failed",
                reason="alpaca_preflight_authentication_failed",
                phase="active",
            )
            return
        retry_base_seconds = max(
            1.0,
            float(
                get_env(
                    "AI_TRADING_ALPACA_PREFLIGHT_RETRY_BASE_SEC",
                    5.0,
                    cast=float,
                )
            ),
        )
        retry_max_seconds = max(
            retry_base_seconds,
            float(
                get_env(
                    "AI_TRADING_ALPACA_PREFLIGHT_RETRY_MAX_SEC",
                    300.0,
                    cast=float,
                )
            ),
        )
        if callable(record_preflight_failure):
            failure_status = record_preflight_failure(
                str(exc),
                failure_kind="transient",
                retry_base_seconds=retry_base_seconds,
                retry_max_seconds=retry_max_seconds,
            )
        else:
            _set_alpaca_service_state(False)
            failure_status = {}
        runtime_state.update_service_status(
            status="degraded",
            reason="alpaca_preflight_backoff",
            phase="active",
        )
        logger.warning(
            "ALPACA_PREFLIGHT_TRANSIENT_FAILURE",
            extra={
                "detail": str(exc),
                "retry_at": failure_status.get("retry_at"),
                "retry_in_seconds": failure_status.get("retry_in_seconds"),
                "consecutive_failures": failure_status.get("consecutive_failures"),
            },
        )
        return

    recovered_from_failure = bool(failure_kind)
    _set_alpaca_service_state(True)
    if recovered_from_failure:
        runtime_state.update_service_status(
            status="ready",
            reason="alpaca_preflight_recovered",
            phase="active",
        )
        logger.info(
            "ALPACA_PREFLIGHT_RECOVERED",
            extra={"previous_failure_kind": failure_kind},
        )

    from ai_trading.core.bot_engine import (
        BotState,
        run_all_trades_worker,
        get_ctx,
        get_trade_logger,
        ensure_alpaca_attached,
        list_open_orders,
        cancel_all_open_orders,
        get_confirmed_pending_orders,
        set_cycle_budget_context,
        emit_cycle_budget_summary,
        clear_cycle_budget_context,
        _safe_mode_blocks_trading,
        _failsoft_mode_active,
    )
    from ai_trading.core.runtime import (
        build_runtime,
        REQUIRED_PARAM_DEFAULTS,
        enhance_runtime_with_context,
    )
    from ai_trading.config.management import TradingConfig
    from ai_trading.data import fetch as data_fetcher_module
    from ai_trading.data import provider_monitor
    from ai_trading.data.provider_monitor import safe_mode_reason

    # Ensure trade log file exists before any trade-log reads occur. The
    # ``get_trade_logger`` helper lazily creates the log and writes the header on
    # first use so downstream components can safely read from it during startup.
    get_trade_logger()

    cfg = TradingConfig.from_env()

    skip_compute_when_disabled = bool(getattr(cfg, "skip_compute_when_provider_disabled", False))
    provider_disabled = False
    provider_reason = "provider_disabled"
    provider_check = getattr(data_fetcher_module, "is_primary_provider_enabled", None)
    if callable(provider_check):
        try:
            provider_disabled = not bool(provider_check())
        except MAIN_FALLBACK_EXC as exc:  # pragma: no cover - defensive logging
            logger.warning(
                "PRIMARY_PROVIDER_STATUS_ERROR",
                extra={"detail": str(exc), "exc_type": exc.__class__.__name__},
            )
            provider_disabled = False
    failsoft_guard = _failsoft_mode_active()
    if warmup_mode:
        warmup_skip_reason: str | None = None
        if provider_monitor.is_safe_mode_active():
            warmup_skip_reason = safe_mode_reason() or "provider_safe_mode"
        elif provider_disabled:
            warmup_skip_reason = provider_reason
        else:
            try:
                provider_state_snapshot = runtime_state.observe_data_provider_state()
            except MAIN_FALLBACK_EXC:
                provider_state_snapshot = {}
            if isinstance(provider_state_snapshot, Mapping):
                status_token = str(provider_state_snapshot.get("status") or "").lower()
                if status_token in {"degraded", "disabled", "down", "offline"}:
                    warmup_skip_reason = status_token or "provider_degraded"
        if warmup_skip_reason:
            logger.warning(
                "WARMUP_DEGRADED_SKIP",
                extra={
                    "reason": warmup_skip_reason,
                    "safe_mode": provider_monitor.is_safe_mode_active(),
                },
            )
            _interruptible_sleep(5.0)
            return
    if provider_disabled and skip_compute_when_disabled and not failsoft_guard and _safe_mode_blocks_trading():
        log_extra = {
            "reason": provider_reason,
            "skip_compute_when_provider_disabled": skip_compute_when_disabled,
            "degraded_feed_mode": str(getattr(cfg, "degraded_feed_mode", "block")),
        }
        logger.info("PRIMARY_PROVIDER_DISABLED_CYCLE_SKIP", extra=log_extra)
        cycle_getter = getattr(data_fetcher_module, "_get_cycle_id", None)
        logged_cycles = getattr(data_fetcher_module, "_SAFE_MODE_LOGGED", None)
        if callable(cycle_getter) and isinstance(logged_cycles, set):
            try:
                logged_cycles.add(str(cycle_getter()))
            except MAIN_FALLBACK_EXC:  # pragma: no cover - best effort dedupe
                logger.debug("SAFE_MODE_LOG_DEDUPE_UPDATE_FAILED", exc_info=True)
        _interruptible_sleep(5.0)
        return

    try:
        logger.info(
            "EXEC_CONFIG_RESOLVED",
            extra={
                "execution_require_realtime_nbbo": bool(getattr(cfg, "execution_require_realtime_nbbo", True)),
                "degraded_feed_mode": str(getattr(cfg, "degraded_feed_mode", "widen")),
                "execution_market_on_degraded": bool(getattr(cfg, "execution_market_on_degraded", False)),
                "min_quote_freshness_ms": int(getattr(cfg, "min_quote_freshness_ms", 1500)),
            },
        )
    except MAIN_FALLBACK_EXC:
        logger.debug("EXEC_CONFIG_RESOLVED_LOG_FAILED", exc_info=True)

    state, runtime, _ = _resolve_cached_context(cfg, BotState, build_runtime)

    lazy_ctx = get_ctx()
    if hasattr(state, "ctx") and getattr(state, "ctx", None) is None:
        state.ctx = lazy_ctx
    runtime = enhance_runtime_with_context(runtime, lazy_ctx)

    if not isinstance(getattr(runtime, "state", None), dict):
        try:
            runtime.state = {}
        except MAIN_FALLBACK_EXC:
            logger.debug("RUNTIME_STATE_DICT_INIT_FAILED", exc_info=True)
    runtime_state_map = getattr(runtime, "state", None)
    if isinstance(runtime_state_map, dict):
        runtime_state_map["service_phase"] = _current_execution_phase()
        runtime_state_map["warmup_mode"] = bool(warmup_mode)
        runtime_state_map["startup_pending_reconciled"] = bool(_STARTUP_PENDING_RECONCILED)

    if not _STARTUP_PENDING_RECONCILED:
        _set_execution_phase(
            "reconcile",
            status="warming_up",
            reason="startup_pending_reconcile",
        )
        try:
            ensure_alpaca_attached(runtime)
            api = getattr(runtime, "api", None)
            if api is None:
                raise RuntimeError("runtime.api missing")
            open_orders = list_open_orders(api)
            pending_orders = get_confirmed_pending_orders(
                api,
                open_orders,
                require_confirmation=True,
            )
        except MAIN_FALLBACK_EXC:
            logger.warning("STARTUP_PENDING_RECONCILE_FAILED", exc_info=True)
            return
        else:
            now_dt = datetime.now(UTC)
            pending_ids: list[str] = []
            pending_ages: list[int | None] = []
            for order in pending_orders:
                status_raw = getattr(order, "status", "")
                status_val = getattr(status_raw, "value", status_raw)
                try:
                    status = str(status_val).lower()
                except MAIN_FALLBACK_EXC:
                    status = ""
                if status not in {"new", "pending_new"}:
                    continue
                pending_ids.append(str(getattr(order, "id", "?")))
                age_s: int | None = None
                for attr in ("updated_at", "submitted_at", "created_at"):
                    raw_ts = getattr(order, attr, None)
                    if not raw_ts:
                        continue
                    try:
                        submitted = ensure_datetime(raw_ts)
                    except MAIN_FALLBACK_EXC:
                        continue
                    age_s = int(max(0.0, (now_dt - submitted).total_seconds()))
                    break
                pending_ages.append(age_s)

            try:
                cleanup_after = float(getattr(cfg, "order_stale_cleanup_interval", 120))
            except (TypeError, ValueError):
                cleanup_after = 120.0
            cleanup_after = max(10.0, min(cleanup_after, 3600.0))
            cleanup_after_int = int(cleanup_after)

            if pending_ids:
                numeric_ages = [age for age in pending_ages if age is not None]
                should_cancel = False
                if numeric_ages:
                    max_age = max(numeric_ages)
                    should_cancel = max_age >= cleanup_after
                else:
                    should_cancel = True
                if should_cancel:
                    try:
                        cancel_all_open_orders(runtime)
                    except MAIN_FALLBACK_EXC as exc:
                        extra = {
                            "canceled_ids": pending_ids[:20],
                            "cleanup_after_s": cleanup_after_int,
                            "detail": str(exc),
                        }
                        if numeric_ages:
                            extra["max_age_s"] = max_age
                        logger.warning(
                            "PENDING_ORDERS_STARTUP_CLEANUP_FAILED",
                            extra=extra,
                            exc_info=True,
                        )
                        return
                    else:
                        extra = {
                            "canceled_ids": pending_ids[:20],
                            "cleanup_after_s": cleanup_after_int,
                        }
                        if numeric_ages:
                            extra["max_age_s"] = max_age
                        logger.info(
                            "PENDING_ORDERS_STARTUP_CLEANUP",
                            extra=extra,
                        )
            _STARTUP_PENDING_RECONCILED = True
            _check_broker_account_configuration(api)
        finally:
            _set_execution_phase(
                ("warmup" if warmup_mode else "active") if _STARTUP_PENDING_RECONCILED else "reconcile",
                status="warming_up",
                reason=("startup_pending_reconcile_complete" if _STARTUP_PENDING_RECONCILED
                        else "startup_pending_reconcile_failed"),
            )
            runtime_state_map = getattr(runtime, "state", None)
            if isinstance(runtime_state_map, dict):
                runtime_state_map["service_phase"] = _current_execution_phase()
                runtime_state_map["startup_pending_reconciled"] = bool(_STARTUP_PENDING_RECONCILED)

    missing = [k for k in REQUIRED_PARAM_DEFAULTS if k not in runtime.params]
    if missing:
        logger.error(
            "PARAMS_VALIDATE: missing keys in runtime.params; defaults will be applied",
            extra={"missing": missing},
        )

    try:
        run_all_trades_worker(state, runtime)
    except _runtime_trading_exceptions() as exc:
        logger.warning(
            "WARMUP_SYMBOL_ERRORS_TOLERATED",
            extra={"error": str(exc), "exc_type": exc.__class__.__name__},
        )
        return


class _NullOptimizer:
    """No-op memory optimizer placeholder."""

    def __call__(self) -> None:
        return None

    def enable_low_memory_mode(self) -> None:  # pragma: no cover - simple no-op
        return None


_NULL_MEMORY_OPTIMIZER = _NullOptimizer()


def get_memory_optimizer():
    from ai_trading.config import safe_settings

    settings = safe_settings()
    if not bool(getattr(settings, "enable_memory_optimization", False)):
        return _NULL_MEMORY_OPTIMIZER
    try:
        from ai_trading.utils import memory_optimizer
    except MAIN_FALLBACK_EXC:
        logger.debug("MEMORY_OPTIMIZER_IMPORT_FAILED", exc_info=True)
        return _NULL_MEMORY_OPTIMIZER

    return memory_optimizer


def optimize_memory():
    from ai_trading.config import safe_settings

    settings = safe_settings()
    if not bool(getattr(settings, "enable_memory_optimization", False)):
        return {}
    from ai_trading.utils import memory_optimizer

    return memory_optimizer.report_memory_use()


class PortInUseError(RuntimeError):
    """Raised when the API server cannot bind to the requested port."""

    def __init__(self, port: int, pid: int | None = None, *, message: str | None = None):
        self.port = port
        self.pid = pid
        if message is not None:
            resolved = message
        elif pid is not None:
            resolved = f"port {port} in use by pid {pid}"
        else:
            resolved = f"port {port} in use"
        super().__init__(resolved)


class ExistingApiDetected(PortInUseError):
    """Raised when another healthy ai-trading API instance owns the port."""

    def __init__(self, port: int):
        super().__init__(port, pid=None, message=f"healthy API already on {port}")


def _get_wait_window(settings: Any) -> float:
    """Resolve the API port wait window from multiple settings aliases."""

    for attr in (
        "wait_window",
        "api_port_wait_window",
        "api_port_retry_window",
        "port_retry_window_secs",
        "startup_wait_window",
        "api_port_wait_seconds",
    ):
        value = getattr(settings, attr, None)
        if value is None:
            continue
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return 0.0

config: Any | None = None
register_signal_handlers()


def _get_int_env(var: str, default: int | None = None) -> int | None:
    """Parse integer from environment. Return default on missing/invalid."""
    val = get_env(var)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        logger.warning("Invalid integer for %s=%r; using default %r", var, val, default)
        return default


def _as_float(val, default: float = 0.0) -> float:
    """Best-effort float conversion that tolerates None/str."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _shutdown_force_exit_seconds() -> float:
    try:
        seconds = float(
            _managed_env("AI_TRADING_SHUTDOWN_FORCE_EXIT_SECONDS", 45.0) or 45.0
        )
    except (TypeError, ValueError):
        seconds = 45.0
    return max(5.0, min(seconds, 240.0))


def _shutdown_runtime_resources(*, wait: bool) -> None:
    try:
        from ai_trading.core import executors as core_executors

        core_executors.cleanup_executors(wait=wait)
    except MAIN_FALLBACK_EXC:
        logger.debug("CORE_EXECUTOR_SHUTDOWN_FAILED", exc_info=True)
    try:
        from ai_trading.utils import workers

        workers.shutdown_all(wait=wait)
    except MAIN_FALLBACK_EXC:
        logger.debug("BACKGROUND_WORKER_SHUTDOWN_FAILED", exc_info=True)
    try:
        shutdown_queue_listener = getattr(_logging, "shutdown_queue_listener", None)
        if callable(shutdown_queue_listener):
            shutdown_queue_listener(timeout=1.0)
    except MAIN_FALLBACK_EXC:
        logger.debug("LOGGING_QUEUE_SHUTDOWN_FAILED", exc_info=True)


def _force_exit_after_shutdown(signame: str) -> None:
    try:
        logger.critical(
            "SERVICE_SHUTDOWN_FORCE_EXIT",
            extra={"signal": signame, "reason": "shutdown_grace_expired"},
        )
        _shutdown_runtime_resources(wait=False)
        _logging.flush_log_throttle_summaries()
    except MAIN_FALLBACK_EXC:
        pass
    try:
        logging.shutdown()
    finally:
        os._exit(0)


def _arm_shutdown_force_exit(signame: str) -> None:
    global _SHUTDOWN_FORCE_EXIT_TIMER
    if _is_test_mode():
        return
    with _SHUTDOWN_FORCE_EXIT_LOCK:
        if _SHUTDOWN_FORCE_EXIT_TIMER is not None:
            return
        seconds = _shutdown_force_exit_seconds()
        timer = threading.Timer(seconds, _force_exit_after_shutdown, args=(signame,))
        timer.daemon = True
        _SHUTDOWN_FORCE_EXIT_TIMER = timer
        timer.start()
        logger.info(
            "SERVICE_SHUTDOWN_FORCE_EXIT_ARMED",
            extra={"signal": signame, "seconds": seconds},
        )


def _install_signal_handlers() -> None:
    """Install signal handlers that log and request cooperative shutdown."""

    def _handler(signum, frame):  # pragma: no cover - exercised via unit tests
        try:
            signame = signal.Signals(signum).name
        except MAIN_FALLBACK_EXC:
            signame = str(signum)
        stop_event.set()
        _arm_shutdown_force_exit(signame)
        try:
            logger.info("SERVICE_SIGNAL", extra={"signal": signame})
        except MAIN_FALLBACK_EXC:
            pass
        request_stop(f"signal:{signame}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError) as exc:
            logger.warning(
                "SIGNAL_HANDLER_INSTALL_FAILED",
                extra={"signal": sig, "error": str(exc)},
            )


def _fail_fast_env() -> None:
    """Reload and validate mandatory environment variables early."""

    global _TEST_ALPACA_CREDS_BACKFILLED
    clear_runtime_env_overrides(
        (
            "ALPACA_API_KEY",
            "ALPACA_SECRET_KEY",
            "ALPACA_DATA_FEED",
            "WEBHOOK_SECRET",
            "AI_TRADING_CAPITAL_CAP",
            "DOLLAR_RISK_LIMIT",
            "ALPACA_TRADING_BASE_URL",
            "ALPACA_DATA_BASE_URL",
        )
    )
    _TEST_ALPACA_CREDS_BACKFILLED = False
    test_mode = _is_test_mode()
    allow_missing_alpaca = (
        test_mode
        or _is_truthy_env("RUN_HEALTHCHECK")
        or _is_truthy_env("SHADOW_MODE")
    )
    risk_default: str | None = None
    backfilled_alpaca: list[str] = []
    alpaca_backfilled_during_failfast = False
    if test_mode:
        defaults = {
            "ALPACA_API_KEY": "test-key",
            "ALPACA_SECRET_KEY": "test-secret",
            "ALPACA_DATA_FEED": "iex",
            "WEBHOOK_SECRET": "test-webhook",
            "AI_TRADING_CAPITAL_CAP": "0.25",
            "DOLLAR_RISK_LIMIT": "0.05",
            "ALPACA_TRADING_BASE_URL": "https://paper-api.alpaca.markets",
            "ALPACA_DATA_BASE_URL": "https://data.alpaca.markets",
        }
        risk_default = defaults.pop("DOLLAR_RISK_LIMIT")
        for key, value in defaults.items():
            if not str(_raw_env(key, "") or "").strip():
                set_runtime_env_override(key, value)
                if key in {"ALPACA_API_KEY", "ALPACA_SECRET_KEY"}:
                    backfilled_alpaca.append(key)
                    alpaca_backfilled_during_failfast = True

    alias_backfilled = False
    alias_risk_limit = str(_raw_env("AI_TRADING_DAILY_LOSS_LIMIT", "") or "").strip()
    canonical_risk_limit = str(_raw_env("DOLLAR_RISK_LIMIT", "") or "").strip()
    if canonical_risk_limit == "" and alias_risk_limit != "":
        set_runtime_env_override("DOLLAR_RISK_LIMIT", alias_risk_limit)
        alias_backfilled = True
    elif test_mode and canonical_risk_limit == "":
        if risk_default is not None:
            set_runtime_env_override("DOLLAR_RISK_LIMIT", risk_default)

    required = [
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
        "ALPACA_DATA_FEED",
        "WEBHOOK_SECRET",
        "AI_TRADING_CAPITAL_CAP",
        "DOLLAR_RISK_LIMIT",
    ]
    if allow_missing_alpaca:
        required = [
            key
            for key in required
            if key not in {"ALPACA_API_KEY", "ALPACA_SECRET_KEY"}
        ]
    loaded = reload_env(override=False)
    try:
        from ai_trading.config.managed_secrets import hydrate_managed_secrets

        hydrate_managed_secrets(required_keys=required)
    except RuntimeError as exc:
        logger.critical("MANAGED_SECRETS_HYDRATION_FAILED", extra={"error": str(exc)})
        raise SystemExit(1) from exc
    try:
        validate_no_deprecated_env()
    except RuntimeError as exc:
        logger.critical("ENV_VALIDATION_FAILED", extra={"error": str(exc)})
        raise SystemExit(1) from exc
    allow_missing_drawdown = test_mode or _is_truthy_env("RUN_HEALTHCHECK")
    if allow_missing_drawdown and "DOLLAR_RISK_LIMIT" in required:
        required.remove("DOLLAR_RISK_LIMIT")
    required_tuple = tuple(required)
    try:
        trading_cfg = _trading_config_from_env(
            allow_missing_drawdown=allow_missing_drawdown
        )
    except (RuntimeError, ValueError) as e:
        logger.critical("ENV_VALIDATION_FAILED", extra={"error": str(e)})
        raise SystemExit(1) from e
    _log_config_effective_summary(trading_cfg)

    credential_warning_logged = False
    try:
        validate_required_env(required_tuple)
    except RuntimeError as exc:
        message = str(exc)
        _, _, tail = message.partition(":")
        missing = tuple(sorted(part.strip() for part in tail.split(",") if part.strip()))
        if not missing:
            logger.critical("ENV_VALIDATION_FAILED", extra={"error": message})
            raise SystemExit(1) from exc
        alpaca_fields = {"ALPACA_API_KEY", "ALPACA_SECRET_KEY"}
        non_alpaca_missing = tuple(name for name in missing if name not in alpaca_fields)
        if non_alpaca_missing:
            logger.critical("ENV_VALIDATION_FAILED", extra={"error": message})
            raise SystemExit(1) from exc
        missing_alpaca = tuple(name for name in missing if name in alpaca_fields)
        if missing_alpaca:
            if not allow_missing_alpaca:
                logger.critical("ENV_VALIDATION_FAILED", extra={"error": message})
                raise SystemExit(1) from exc
            logger.warning(
                "ALPACA_CREDENTIALS_MISSING",
                extra={"missing": missing_alpaca},
            )
            backfilled_alpaca.clear()
            credential_warning_logged = True

    if backfilled_alpaca and not credential_warning_logged:
        logger.warning(
            "ALPACA_CREDENTIALS_MISSING",
            extra={"missing": tuple(sorted(backfilled_alpaca))},
        )
    if test_mode:
        _TEST_ALPACA_CREDS_BACKFILLED = alpaca_backfilled_during_failfast

    snapshot = {k: get_env(k, "") or "" for k in required_tuple}
    _, _, base_url = _resolve_alpaca_env()
    if not base_url:
        error = "Missing required environment variable: ALPACA_TRADING_BASE_URL"
        logger.critical("ENV_VALIDATION_FAILED", extra={"error": error})
        raise SystemExit(1)
    snapshot["ALPACA_TRADING_BASE_URL"] = base_url
    logger.info(
        "ENV_CONFIG_LOADED",
        extra={"dotenv_path": loaded, **redact_config_env(snapshot)},
    )
    _preflight_rl_runtime_model_path_permissions()

    if str(_managed_env("RUN_HEALTHCHECK", "") or "").strip() == "1":
        from ai_trading.settings import get_settings

        settings = get_settings()
        health_port = int(getattr(settings, "healthcheck_port", 0) or 0)
        api_port = int(getattr(settings, "api_port", 0) or 0)
        if health_port == api_port:
            message = (
                "RUN_HEALTHCHECK=1 requires HEALTHCHECK_PORT to differ from API_PORT; "
                f"both are set to {api_port}."
            )
            logger.critical(
                "HEALTHCHECK_PORT_CONFLICT",
                extra={"api_port": api_port, "healthcheck_port": health_port},
            )
            raise SystemExit(message)

    raw_risk_limit = get_env("DOLLAR_RISK_LIMIT")
    cfg_risk_limit = getattr(trading_cfg, "dollar_risk_limit", None)
    alias_raw = get_env("AI_TRADING_DAILY_LOSS_LIMIT")
    canonical_env_value = _raw_env("DOLLAR_RISK_LIMIT")
    if alias_backfilled:
        logger.warning(
            "DOLLAR_RISK_LIMIT_ALIAS_OVERRIDE",
            extra={
                "env_value": alias_raw,
                "canonical_env_value": canonical_env_value,
                "trading_config_value": cfg_risk_limit,
            },
        )
    elif raw_risk_limit not in (None, "") and cfg_risk_limit is not None:
        mismatch = False
        try:
            raw_risk_as_float = float(raw_risk_limit)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raw_risk_as_float = None
        try:
            cfg_risk_as_float = float(cfg_risk_limit)
        except (TypeError, ValueError):
            cfg_risk_as_float = None

        if raw_risk_as_float is not None and cfg_risk_as_float is not None:
            mismatch = raw_risk_as_float != cfg_risk_as_float
        else:
            mismatch = str(cfg_risk_limit) != str(raw_risk_limit)

        if mismatch:
            logger.warning(
                "DOLLAR_RISK_LIMIT_ALIAS_OVERRIDE",
                extra={
                    "env_value": raw_risk_limit,
                    "trading_config_value": cfg_risk_limit,
                },
            )


def _validate_runtime_config(cfg, tcfg) -> None:
    """Fail-fast runtime config checks."""
    errors = []
    mode = getattr(cfg, "trading_mode", "balanced")
    if mode not in {"aggressive", "balanced", "conservative"}:
        errors.append(f"AI_TRADING_TRADING_MODE invalid: {mode}")
    cap = _as_float(getattr(tcfg, "capital_cap", 0.0), 0.0)
    risk = _as_float(getattr(tcfg, "dollar_risk_limit", 0.0), 0.0)
    if not 0.0 < cap <= 1.0:
        errors.append(f"AI_TRADING_CAPITAL_CAP out of range: {cap}")
    if not 0.0 < risk <= 1.0:
        errors.append(f"DOLLAR_RISK_LIMIT out of range: {risk}")
    prev_eq = _CACHE.equity
    raw_eq = _get_equity_from_alpaca(cfg)
    eq: float | None
    if raw_eq is None:
        eq = None
    else:
        try:
            eq = float(raw_eq)
        except (TypeError, ValueError):
            logger.warning("ACCOUNT_EQUITY_INVALID", extra={"equity": raw_eq})
            eq = None
    targets = (cfg,) if cfg is tcfg else (cfg, tcfg)
    resolved_eq = eq if eq is not None and eq > 0 else None
    if resolved_eq is not None:
        for obj in targets:
            try:
                setattr(obj, "equity", resolved_eq)
            except MAIN_FALLBACK_EXC:
                try:
                    object.__setattr__(obj, "equity", resolved_eq)
                except MAIN_FALLBACK_EXC:  # pragma: no cover - defensive
                    logger.debug("ACCOUNT_EQUITY_ASSIGN_FAILED", exc_info=True)
    else:
        logger.warning(
            "ACCOUNT_EQUITY_MISSING",
            extra={"equity": eq if eq is not None else raw_eq},
        )
        for obj in targets:
            try:
                setattr(obj, "equity", None)
            except MAIN_FALLBACK_EXC:
                try:
                    object.__setattr__(obj, "equity", None)
                except MAIN_FALLBACK_EXC:  # pragma: no cover - defensive
                    logger.debug("ACCOUNT_EQUITY_CLEAR_FAILED", exc_info=True)
    try:
        force = (_CACHE.value is None) or (eq != prev_eq)
        # Use full Settings for equity/credentials; mode is read from Settings
        resolved, _meta = resolve_max_position_size(cfg, tcfg, force_refresh=force)
        if hasattr(tcfg, "max_position_size"):
            tcfg.max_position_size = float(resolved)
        else:
            set_runtime_env_override(
                "AI_TRADING_SIGNAL_MAX_POSITION_SIZE",
                str(float(resolved)),
            )
    except ValueError as e:
        errors.append(str(e))
    base_url = str(getattr(cfg, "alpaca_base_url", ""))
    paper = bool(getattr(cfg, "paper", True))
    if paper and "paper" not in base_url:
        errors.append(
            f"ALPACA_TRADING_BASE_URL should be a paper endpoint when PAPER=True: {base_url}"
        )
    if not paper and "paper" in base_url:
        errors.append(
            f"ALPACA_TRADING_BASE_URL should be a live endpoint when PAPER=False: {base_url}"
        )
    if errors:
        raise ValueError("; ".join(errors))


def _interruptible_sleep(total_seconds: float) -> None:
    """Sleep in slices while honoring shutdown requests."""

    remaining = max(float(total_seconds), 0.0)
    if remaining <= 0:
        return
    if _is_test_mode():
        time.sleep(remaining)
        return
    step = 0.25
    while remaining > 0 and (not should_stop()):
        slice_seconds = min(step, remaining)
        time.sleep(max(0.0, slice_seconds))
        remaining -= slice_seconds


# Open-session wakes land just after each five-minute decision bar closes.
_DECISION_BAR_SECONDS = 300
# Day-sleeve bar finality grace (AI_TRADING_DAY_SLEEVE_BAR_FINALITY_GRACE_SECONDS,
# default 2 s) plus 1 s for host clock jitter and the 0.25 s sleep slices. The
# provider returned the just-closed bar in 36 of 36 requests made 0-5 s after a
# close (Nov 9-27, 2026), and the bar fetch starts about 2 s into the cycle.
_BAR_ALIGNED_WAKE_OFFSET_SECONDS = 3.0
# A wake point closer than this is reached with this sleep instead: the loop never
# sleeps zero, and the wake still falls after the bar close plus the grace.
_BAR_ALIGNED_MIN_SLEEP_SECONDS = 1.0
# Margin over the trading run's own spacing guard (bot_engine.RUN_INTERVAL_SECONDS,
# 60 s: a run starting sooner after the previous run is skipped with
# RUN_ALL_TRADES_SKIPPED_RECENT). The guard compares the times each run's prelude
# reads the clock, 0.25-6.1 s after the loop's cycle start (journal, Nov 9-27,
# 2026, 3,324 open cycles); 10 s covers that spread with room to spare.
_BAR_ALIGNED_RUN_SPACING_MARGIN_SECONDS = 10.0


def _bar_aligned_min_spacing_seconds() -> float:
    """Return the minimum loop start spacing: the run guard plus the margin."""

    from ai_trading.core.bot_engine import RUN_INTERVAL_SECONDS

    return float(RUN_INTERVAL_SECONDS) + _BAR_ALIGNED_RUN_SPACING_MARGIN_SECONDS


# Final stretch (after the last bar-aligned cycle, at close - 297 s, which opens
# the 300 s end-of-day exit window): the end-of-day exit runs in the trading
# run's finalizer, a cycle's duration after its start (journal, Nov 9-27, 2026,
# 3,324 open cycles: min 5.85 s, median 8.8 s, p99 26.6 s, max 54.7 s). Later
# cycles start at these leads before the close, interval-independent:
# - 210 s: between the window-open cycle and the next target (87 s and 86 s gaps).
# - 124 s: its exit call (start + at least 5.85 s) is inside the final 120 s
#   (window_ending in exit_all_positions).
# - 32 s: its exit call is before the close for cycles up to 27 s (p99), and
#   92 s after the 124 s start keeps the two calls 60 s apart (the end-of-day
#   attempt throttle) when their durations differ by up to 32 s.
_SESSION_END_START_LEADS_SECONDS = (210.0, 124.0, 32.0)
# A start comes at least this long after the sleep decision: the previous
# cycle's exit call was before then, so the next call (at least 5 s after its
# start; 5.85 s measured) is 60 s or more after it and is not dropped by the
# end-of-day attempt throttle (60 s). A target that is too early is delayed to
# this point, not skipped.
_SESSION_END_ATTEMPT_GAP_SECONDS = 55.0
# No final-stretch start later than this before the close: its exit call (median
# 8.8 s after the start) still comes before the close for a typical cycle; a
# later start would mostly be a wasted cycle.
_SESSION_END_LAST_START_LEAD_SECONDS = 10.0
_SESSION_CLOSE_CACHE: dict[dt_date, datetime | None] = {}


def _loop_session_close_utc(now: datetime) -> datetime | None:
    """Return the regular-session close for ``now``'s New York date, or ``None``.

    Uses the market calendar's ``session_info`` (early closes included), as the
    end-of-day exit logic does. When it cannot say, logs once per date and
    returns ``None``: the loop then sleeps the plain interval.
    """

    session_date = now.astimezone(ZoneInfo("America/New_York")).date()
    if session_date in _SESSION_CLOSE_CACHE:
        return _SESSION_CLOSE_CACHE[session_date]
    from ai_trading.utils.market_calendar import session_info

    close: datetime | None
    try:
        close = session_info(session_date).end_utc
    except (ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning(
            "LOOP_SESSION_CLOSE_UNAVAILABLE",
            extra={"session_date": session_date.isoformat(), "error": str(exc)},
        )
        close = None
    _SESSION_CLOSE_CACHE[session_date] = close
    return close


def _loop_wall_clock() -> datetime:
    """Return the wall clock the decision loop uses (the market-open check's clock)."""

    return datetime.now(UTC)


def _bar_aligned_sleep_seconds(
    interval_s: float,
    *,
    now: datetime,
    cycle_started_at: datetime,
    min_spacing_s: float,
    session_close: datetime | None,
) -> tuple[float, str]:
    """Return ``(sleep_s, reason)`` for an open-session loop sleep.

    ``W`` is the next wake point (a five-minute bar close plus the wake offset),
    ``r = now + interval_s`` the regular wake, ``s = cycle_started_at`` the start
    of the cycle that just ended and ``G = min_spacing_s``:

    - ``r >= W``: wake at ``max(W, s + G)`` (``bar_close``, or
      ``bar_close_min_spacing`` when ``s + G`` is later); the sleep is at most
      ``interval_s``.
    - ``W - G < r < W``: skip that in-between cycle and wake at ``W``
      (``bar_close_skip_regular``); the sleep exceeds ``interval_s`` by less
      than ``G``.
    - otherwise sleep ``interval_s`` (``interval``).

    Every wake is therefore at least ``G`` after the previous cycle start, so
    the trading run's spacing guard never skips the run, and the cycle at ``W``
    always runs. With ``interval_s >= 300`` every sleep is a bar-close sleep
    (one cycle per bar). With ``interval_s < G`` alignment is off and the plain
    interval applies, as before. Every sleep is at least the minimum sleep.

    No alignment targets a wake point at or after ``session_close``. In the
    final stretch (next wake point at or after the close) the next start is the
    first of ``close - 210 s``, ``close - 124 s`` and ``close - 32 s`` later than
    ``s``, delayed if needed to ``max(s + G, now + 55 s)``
    (``session_end_target``), unless that is later than ``close - 10 s``; then,
    or with no target left, the loop waits for ``max(close + offset, s + G)``
    (``session_end_wait_close``). This schedule does not depend on
    ``interval_s``; its sleeps can exceed it, by at most a few seconds at an
    85 s interval (longest about 87 s, from a ``close - 124 s`` start to
    ``close - 32 s``). ``session_close`` of ``None``
    (calendar unavailable) means the plain interval
    (``interval_session_close_unknown``).
    Five-minute boundaries are taken on the UTC epoch: New York's UTC offset is
    whole hours, so they fall on the exchange's :00, :05, ... minutes,
    including the session open and close.
    """

    interval = max(1.0, float(interval_s))
    spacing = max(0.0, float(min_spacing_s))
    if interval < spacing:
        return interval, "interval"
    if session_close is None:
        return interval, "interval_session_close_unknown"
    epoch_s = now.astimezone(UTC).timestamp()
    started_s = cycle_started_at.astimezone(UTC).timestamp()
    close_s = session_close.astimezone(UTC).timestamp()
    wake_at = (epoch_s // _DECISION_BAR_SECONDS) * _DECISION_BAR_SECONDS + _BAR_ALIGNED_WAKE_OFFSET_SECONDS
    if wake_at <= epoch_s:
        wake_at += _DECISION_BAR_SECONDS
    regular_at = epoch_s + interval
    if wake_at >= close_s:
        earliest = max(started_s + spacing, epoch_s + _SESSION_END_ATTEMPT_GAP_SECONDS)
        for lead_s in _SESSION_END_START_LEADS_SECONDS:
            if close_s - lead_s > started_s:
                start_at = max(close_s - lead_s, earliest)
                if start_at <= close_s - _SESSION_END_LAST_START_LEAD_SECONDS:
                    return start_at - epoch_s, "session_end_target"
                break
        wait_until = max(
            close_s + _BAR_ALIGNED_WAKE_OFFSET_SECONDS,
            started_s + spacing,
            epoch_s + _BAR_ALIGNED_MIN_SLEEP_SECONDS,
        )
        return wait_until - epoch_s, "session_end_wait_close"
    if regular_at >= wake_at:
        reason = "bar_close"
        target = wake_at
        if started_s + spacing > target:
            target, reason = started_s + spacing, "bar_close_min_spacing"
        return max(target - epoch_s, _BAR_ALIGNED_MIN_SLEEP_SECONDS), reason
    if regular_at > wake_at - spacing:
        return max(wake_at - epoch_s, _BAR_ALIGNED_MIN_SLEEP_SECONDS), "bar_close_skip_regular"
    return interval, "interval"


_TRADE_LOG_INITIALIZED = False


def ensure_trade_log_path() -> None:
    """Initialize trade log and verify the path is writable."""
    from ai_trading.core.bot_engine import get_trade_logger

    global _TRADE_LOG_INITIALIZED

    if _TRADE_LOG_INITIALIZED:
        return

    tl = get_trade_logger()
    path = Path(tl.path)
    parent = path.parent
    if parent.exists() and not os.access(parent, os.W_OK | os.X_OK):
        logger.warning(
            "TRADE_LOGGER_FALLBACK_ACTIVE",
            extra={"reason": "log_dir_not_writable", "path": str(parent)},
        )
        raise SystemExit(1)
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a"):
            pass
    except OSError as exc:  # pragma: no cover - fail fast on unwritable path
        logger.critical(
            "TRADE_LOG_PATH_UNWRITABLE",
            extra={"path": str(path), "error": str(exc)},
        )
        raise SystemExit(1) from exc
    else:
        logger.info(
            "TRADE_LOG_PATH_READY",
            extra={"path": str(path)},
        )
        _TRADE_LOG_INITIALIZED = True


def _resolve_rl_runtime_model_target_path() -> Path | None:
    """Resolve the effective RL runtime artifact destination path."""

    rl_model_path_raw = str(get_env("AI_TRADING_RL_MODEL_PATH", "") or "").strip()
    if not rl_model_path_raw:
        rl_model_path_raw = str(
            get_env(
                "AI_TRADING_AFTER_HOURS_RUNTIME_RL_MODEL_PATH",
                "models/runtime/rl_agent.zip",
                cast=str,
            )
            or ""
        ).strip()
    if not rl_model_path_raw:
        return None
    return cast(
        Path,
        resolve_runtime_artifact_path(
            rl_model_path_raw,
            default_relative="models/runtime/rl_agent.zip",
        ),
    )


def _is_writable_file_target(path: Path) -> tuple[bool, str]:
    """Return writability status for a target file path."""

    try:
        if path.exists():
            if path.is_dir():
                return False, "target_is_directory"
            if os.access(path, os.W_OK):
                return True, "ok_existing_file"
            return False, "target_not_writable"

        probe = path.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not probe.exists():
            return False, "no_existing_parent"
        if os.access(probe, os.W_OK | os.X_OK):
            return True, "ok_parent_writable"
        return False, "parent_not_writable"
    except OSError as exc:
        return False, f"os_error_{exc.__class__.__name__}"


def _preflight_rl_runtime_model_path_permissions() -> bool:
    """Warn when RL promotion target path is not writable at startup."""

    after_hours_enabled = bool(
        get_env("AI_TRADING_AFTER_HOURS_TRAINING_ENABLED", False, cast=bool)
    )
    rl_overlay_enabled = bool(
        get_env("AI_TRADING_AFTER_HOURS_RL_OVERLAY_ENABLED", False, cast=bool)
    )
    promote_enabled = bool(
        get_env("AI_TRADING_AFTER_HOURS_PROMOTE_RL_PATH", True, cast=bool)
    )
    if not (after_hours_enabled and rl_overlay_enabled and promote_enabled):
        return True

    target = _resolve_rl_runtime_model_target_path()
    if target is None:
        return True
    writable, reason = _is_writable_file_target(target)
    if writable:
        return True
    logger.warning(
        "RL_RUNTIME_MODEL_PATH_PERMISSION_WARNING",
        extra={
            "path": str(target),
            "reason": reason,
            "after_hours_training_enabled": after_hours_enabled,
            "rl_overlay_enabled": rl_overlay_enabled,
            "promote_enabled": promote_enabled,
        },
    )
    return False


def run_flask_app(
    port: int = 9001,
    ready_signal: threading.Event | None = None,
    **run_kwargs,
) -> None:
    """Launch Flask API on the configured port or raise if unavailable."""

    from ai_trading import app

    application = app.create_app()
    suppress_startup_noise = getattr(app, "suppress_flask_startup_noise", None)
    if callable(suppress_startup_noise):
        try:
            suppress_startup_noise()
        except MAIN_FALLBACK_EXC:
            logger.debug("FLASK_STARTUP_BANNER_SUPPRESS_FAILED", exc_info=True)

    def _mask_identifier(value: str | None, keep: int = 4) -> str:
        if not value:
            return ""
        prefix = str(value)[: max(keep, 0)]
        if not prefix:
            return "***"
        return f"{prefix}***"

    def _broker_snapshot() -> dict[str, Any]:
        snapshot: dict[str, Any] = {"available": False}
        try:
            from ai_trading.core import bot_engine as _bot_engine
        except MAIN_FALLBACK_EXC:
            logger.debug("BROKER_DIAG_IMPORT_FAILED", exc_info=True)
            return snapshot

        client = getattr(_bot_engine, "trading_client", None)
        if client is None:
            return snapshot

        snapshot["available"] = True

        try:
            orders = _bot_engine.list_open_orders(client)
            if orders is None:
                snapshot["open_orders"] = 0
            else:
                orders_list = list(orders)
                snapshot["open_orders"] = len(orders_list)
        except MAIN_FALLBACK_EXC:
            logger.debug("BROKER_DIAG_OPEN_ORDERS_FAILED", exc_info=True)

        try:
            list_positions = getattr(client, "list_positions", None)
            if callable(list_positions):
                positions = list_positions()
                if positions is None:
                    snapshot["positions"] = 0
                else:
                    positions_list = list(positions)
                    snapshot["positions"] = len(positions_list)
        except MAIN_FALLBACK_EXC:
            logger.debug("BROKER_DIAG_POSITIONS_FAILED", exc_info=True)

        try:
            get_account = getattr(client, "get_account", None)
            if callable(get_account):
                account = get_account()
                if account is not None:
                    acct_payload: dict[str, Any] = {
                        "status": getattr(account, "status", None),
                        "trading_blocked": getattr(account, "trading_blocked", None),
                    }
                    identifier = getattr(account, "id", None) or getattr(
                        account, "account_number", None
                    )
                    if identifier:
                        acct_payload["id_masked"] = _mask_identifier(str(identifier))
                    snapshot["account"] = acct_payload
        except MAIN_FALLBACK_EXC:
            logger.debug("BROKER_DIAG_ACCOUNT_FAILED", exc_info=True)

        return snapshot

    config_obj = getattr(application, "config", None)
    if isinstance(config_obj, dict):
        config_obj.setdefault("broker_snapshot_fn", _broker_snapshot)
    elif hasattr(application, "config"):
        try:
            application.config = {"broker_snapshot_fn": _broker_snapshot}
        except MAIN_FALLBACK_EXC:
            logger.debug("APP_CONFIG_ASSIGN_FALLBACK_FAILED", exc_info=True)
    debug = run_kwargs.pop("debug", False)
    run_kwargs.setdefault("use_reloader", False)

    def _port_available(candidate: int) -> bool:
        families = [(socket.AF_INET, ("0.0.0.0", candidate))]
        if socket.has_ipv6:
            families.append((socket.AF_INET6, ("::", candidate)))

        for family, addr in families:
            try:
                with socket.socket(family, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    if family == socket.AF_INET6 and hasattr(socket, "IPPROTO_IPV6"):
                        try:
                            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                        except (OSError, AttributeError):
                            pass
                    sock.bind(addr)
            except OSError as bind_exc:
                if bind_exc.errno == errno.EADDRINUSE:
                    return False
        return True

    run_kwargs.pop("max_attempts", None)

    def _signal_ready_when_serving(
        serving_port: int,
    ) -> tuple[threading.Event, threading.Thread] | None:
        if ready_signal is None:
            return None
        stop_probe = threading.Event()

        def _probe_until_ready() -> None:
            for _ in range(100):
                if stop_probe.is_set() or ready_signal.is_set():
                    return
                if _probe_local_api_socket(serving_port):
                    ready_signal.set()
                    logger.info(
                        "API_READY_CONFIRMED",
                        extra={"port": serving_port, "check": "tcp_accept"},
                    )
                    return
                time.sleep(0.1)

        probe_thread = threading.Thread(
            target=_probe_until_ready,
            name=f"api-ready-probe-{serving_port}",
            daemon=True,
        )
        probe_thread.start()
        return stop_probe, probe_thread

    pid = get_pid_on_port(port)
    available = _port_available(port)

    if not available:
        logger.warning("API_PORT_UNAVAILABLE", extra={"port": port, "reason": "socket_bound"})
        raise PortInUseError(port, pid)

    if pid:
        logger.error("API_PORT_OCCUPIED", extra={"port": port, "pid": pid})
        raise PortInUseError(port, pid)

    probe_probe = _signal_ready_when_serving(port)
    try:
        logger.info("Starting Flask app on 0.0.0.0:%s", port)
        application.run(host="0.0.0.0", port=port, debug=debug, **run_kwargs)
        return
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            logger.warning("API_PORT_BOUND_DURING_START", extra={"port": port})
            raise PortInUseError(port, get_pid_on_port(port)) from exc
        raise
    finally:
        if probe_probe is not None:
            probe_stop, probe_thread = probe_probe
            probe_stop.set()
            probe_thread.join(timeout=1.0)


def _probe_local_api_health(port: int, *, require_healthy: bool = True) -> bool:
    """Return ``True`` when the ai-trading API responds on ``port``."""

    try:
        import http.client as _http
        import json as _json
    except ImportError:  # pragma: no cover - stdlib import failures are unexpected
        logger.debug("LOCAL_API_HEALTH_PROBE_IMPORT_FAILED", exc_info=True)
        return False

    conn = None
    resp = None
    try:
        conn = _http.HTTPConnection("127.0.0.1", port, timeout=1.5)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        payload = resp.read()  # must consume response before closing
    except (OSError, RuntimeError, TimeoutError, _http.HTTPException):
        logger.debug("LOCAL_API_HEALTH_PROBE_REQUEST_FAILED", extra={"port": port}, exc_info=True)
        return False
    finally:
        if resp is not None:
            try:
                resp.close()
            except OSError:
                logger.debug("LOCAL_API_PROBE_RESPONSE_CLOSE_FAILED", exc_info=True)
        try:
            if conn is not None:
                conn.close()
        except OSError:
            logger.debug("LOCAL_API_PROBE_CONN_CLOSE_FAILED", exc_info=True)

    if resp is None:
        return False
    if require_healthy and resp.status != 200:
        return False
    try:
        data = _json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, _json.JSONDecodeError):
        logger.debug("LOCAL_API_HEALTH_PROBE_DECODE_FAILED", extra={"port": port}, exc_info=True)
        return False
    if not (bool(data) and data.get("service") == "ai-trading"):
        return False
    if require_healthy:
        return bool(data.get("ok", True))
    return True


def _probe_local_api_socket(port: int, *, timeout: float = 0.5) -> bool:
    """Return ``True`` once the local API socket accepts connections.

    Startup readiness is a server-lifecycle signal, not a health verdict.  The
    canonical health payload can legitimately take longer to construct while
    runtime state is warming up, so using it here can deadlock main startup.
    """

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except (OSError, TimeoutError):
        return False


def _preflight_bind_server_port(host: str, port: int) -> None:
    """Raise when a startup server port cannot be bound."""

    probe: socket.socket | None = None
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    finally:
        if probe is not None:
            probe.close()


def start_api(ready_signal: threading.Event | None = None) -> None:
    """Spin up the Flask API server or raise if the port is unavailable."""

    initialize_runtime_environment()
    settings = get_settings()
    port = int(getattr(settings, "api_port", 9001) or 9001)
    wait_window = _get_wait_window(settings)
    if wait_window <= 0:
        wait_window = 1.0
    start_time = time.monotonic()
    truthy_env = {"1", "true", "yes", "on"}
    is_pytest = (
        str(_managed_env("PYTEST_RUNNING", "") or "").strip().lower() in truthy_env
        or "pytest" in sys.modules
    )

    # ── Aux health server on HEALTHCHECK_PORT (non-blocking, separate Flask app)
    try:
        from ai_trading.app import build_standalone_healthcheck_app, run_standalone_healthcheck_app

        health_port = int(getattr(settings, "healthcheck_port", 8081) or 8081)
        if int(port) != int(health_port):
            health_host = "0.0.0.0"
            try:
                _preflight_bind_server_port(health_host, health_port)
            except OSError as exc:
                logger.critical(
                    "HEALTHCHECK_PORT_CONFLICT",
                    extra={"host": health_host, "port": health_port, "error": str(exc)},
                )
                raise
            health_app = build_standalone_healthcheck_app(fail_fast_env=True)
            health_start_failed = threading.Event()
            health_bound = threading.Event()

            def _run_aux_health_server() -> None:
                try:
                    run_standalone_healthcheck_app(
                        app=health_app,
                        host=health_host,
                        port=health_port,
                        logger=logger,
                        raise_on_bind_error=True,
                        on_bound=health_bound.set,
                    )
                except SystemExit as exc:
                    logger.critical(
                        "HEALTH_SERVER_START_FAILED",
                        extra={
                            "host": health_host,
                            "port": health_port,
                            "exit_code": exc.code,
                        },
                    )
                    health_start_failed.set()
                except MAIN_FALLBACK_EXC as exc:
                    logger.critical(
                        "HEALTH_SERVER_START_FAILED",
                        extra={"host": health_host, "port": health_port, "error": str(exc)},
                    )
                    health_start_failed.set()

            th = threading.Thread(
                target=_run_aux_health_server,
                name="health-server",
                daemon=True,
            )
            th.start()
            try:
                health_start_timeout_s = float(
                    _managed_env("AI_TRADING_HEALTH_SERVER_START_TIMEOUT_SECONDS", 2.0)
                    or 2.0
                )
            except (TypeError, ValueError):
                health_start_timeout_s = 2.0
            health_start_timeout_s = max(0.1, min(health_start_timeout_s, 30.0))
            health_bound.wait(timeout=health_start_timeout_s)
            if health_start_failed.is_set():
                logger.critical("HEALTH_SERVER_START_ABORTED", extra={"port": health_port})
                raise OSError("Health server failed to start")
            elif not health_bound.is_set():
                logger.critical(
                    "HEALTH_SERVER_START_TIMEOUT",
                    extra={"port": health_port, "timeout_s": health_start_timeout_s},
                )
                raise OSError("Health server did not confirm bind before startup timeout")
            else:
                logger.info("HEALTH_SERVER_STARTED", extra={"port": health_port})
        else:
            logger.info("HEALTH_SERVER_PORT_SHARED", extra={"port": port})
    except OSError:
        raise
    except MAIN_FALLBACK_EXC as _exc:  # pragma: no cover - defensive
        logger.warning("HEALTH_SERVER_START_FAILED", extra={"error": str(_exc)})

    retry_budget = max(wait_window, 0.0)
    retry_deadline = start_time + retry_budget
    retry_attempts = 0

    while True:
        probe: socket.socket | None = None
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                if probe is not None:
                    probe.close()
                raise
            now_monotonic = time.monotonic()
            elapsed = now_monotonic - start_time
            pid = get_pid_on_port(port)
            conflict_extra = {"port": port}
            if pid:
                conflict_extra["pid"] = pid
                logger.warning("HEALTHCHECK_PORT_CONFLICT", extra=conflict_extra)
                logger.info(
                    "API_STARTUP_ABORTED",
                    extra={"port": port, "reason": "port_in_use", "pid": pid},
                )
                raise PortInUseError(port, pid) from exc
            elif _probe_local_api_health(port, require_healthy=False):
                logger.warning("HEALTHCHECK_PORT_CONFLICT", extra=conflict_extra)
                logger.info(
                    "API_STARTUP_ABORTED",
                    extra={"port": port, "reason": "existing_api"},
                )
                raise ExistingApiDetected(port) from exc

            if now_monotonic >= retry_deadline:
                logger.warning("HEALTHCHECK_PORT_CONFLICT", extra=conflict_extra)
                logger.info(
                    "API_STARTUP_ABORTED",
                    extra={"port": port, "reason": "port_timeout"},
                )
                raise PortInUseError(
                    port,
                    message=f"port {port} busy (transient) after {wait_window}s",
                ) from exc

            retry_attempts += 1
            sleep_window = min(0.5, 0.05 * retry_attempts)
            remaining = retry_deadline - now_monotonic
            if remaining <= 0:
                remaining = 0
            time.sleep(min(sleep_window, remaining) if remaining > 0 else 0.05)
            if not is_pytest and should_stop():
                logger.info("API_STARTUP_ABORTED", extra={"reason": "shutdown"})
                if ready_signal is not None:
                    ready_signal.set()
                return
            continue
        else:
            break
        finally:
            if probe is not None:
                try:
                    probe.close()
                except OSError:
                    pass

    if not is_pytest and should_stop():
        logger.info("API_STARTUP_ABORTED", extra={"reason": "shutdown"})
        if ready_signal is not None:
            ready_signal.set()
        return

    run_flask_app(port, ready_signal)
    return


def _assert_singleton_api(settings) -> None:
    """Ensure we are the only ai-trading API instance before trading warm-up."""

    env_label = str(getattr(settings, "env", "")).strip().lower()
    if (
        str(_managed_env("PYTEST_RUNNING", "") or "").strip().lower() in {"1", "true", "yes"}
        or env_label == "test"
        or "pytest" in sys.modules
    ):
        return
    port = int(getattr(settings, "api_port", 9001) or 9001)
    pid = get_pid_on_port(port)
    if pid:
        logger.critical(
            "API_PORT_OCCUPIED_BEFORE_START",
            extra={"port": port, "pid": pid},
        )
        raise PortInUseError(port, pid)
    if _probe_local_api_health(port, require_healthy=False):
        logger.critical(
            "API_PORT_HEALTHY_ELSEWHERE",
            extra={"port": port},
        )
        raise ExistingApiDetected(port)


def start_api_with_signal(api_ready: threading.Event, api_error: threading.Event) -> None:
    """Start API server and signal readiness/errors."""
    if should_stop():
        api_ready.set()
        return
    try:
        start_api(api_ready)
    except MAIN_FALLBACK_EXC as exc:  # noqa: BLE001
        logger.error("Failed to start API", exc_info=True)
        try:
            setattr(api_error, "exception", exc)
        except MAIN_FALLBACK_EXC:
            logger.debug("API_ERROR_EXCEPTION_ATTR_SET_FAILED", exc_info=True)
        api_error.set()


def _wait_for_api_startup(
    api_ready: threading.Event,
    api_error: threading.Event,
    api_thread: Thread,
    *,
    initial_wait_seconds: float = 5.0,
    minimum_wait_seconds: float | None = None,
) -> None:
    """Wait for API readiness or failure before entering runtime cycles."""

    if api_error.wait(timeout=2):
        raise getattr(api_error, "exception", RuntimeError("API failed to start"))
    initial_wait = max(float(initial_wait_seconds), 0.0)
    if api_ready.wait(timeout=initial_wait):
        return
    if not api_thread.is_alive():
        raise RuntimeError("API thread terminated unexpectedly during startup")
    logger.warning(
        "API_STARTUP_LAGGING",
        extra={"note": "health endpoints may remain warming_up during warm-up"},
    )
    wait_seconds_raw = get_env("AI_TRADING_API_STARTUP_WAIT_SECONDS", 120.0, cast=float)
    try:
        wait_seconds = float(wait_seconds_raw)
    except (TypeError, ValueError):
        wait_seconds = 120.0
    if wait_seconds != wait_seconds or wait_seconds < 0.0:
        wait_seconds = 120.0
    if minimum_wait_seconds is not None:
        try:
            minimum_wait = float(minimum_wait_seconds)
        except (TypeError, ValueError):
            minimum_wait = 0.0
        if minimum_wait == minimum_wait and minimum_wait > 0.0:
            wait_seconds = max(wait_seconds, minimum_wait)
    remaining = max(wait_seconds - initial_wait, 0.0)
    deadline = time.monotonic() + remaining
    while remaining > 0.0:
        if api_error.wait(timeout=min(0.25, remaining)):
            raise getattr(api_error, "exception", RuntimeError("API failed to start"))
        if api_ready.is_set():
            return
        if not api_thread.is_alive():
            raise RuntimeError("API thread terminated unexpectedly during startup")
        remaining = deadline - time.monotonic()
    if api_ready.is_set():
        return
    raise TimeoutError("API did not become ready before startup timeout")


def _timeout_seconds(value: float | tuple[float, float]) -> float:
    if isinstance(value, tuple):
        return float(value[0])
    return float(value)


def _init_http_session(cfg, retries: int = 3, delay: float = 1.0) -> bool:
    """Initialize the global HTTP client session with retry logic."""
    for attempt in range(1, retries + 1):
        if should_stop():
            logger.info("HTTP_SESSION_INIT_ABORT", extra={"attempt": attempt})
            return False
        try:
            connect_timeout = _timeout_seconds(clamp_request_timeout(
                float(getattr(cfg, "http_connect_timeout", 5.0))
            ))
            read_timeout = _timeout_seconds(clamp_request_timeout(
                float(getattr(cfg, "http_read_timeout", 10.0))
            ))
            session = build_retrying_session(
                pool_maxsize=int(getattr(cfg, "http_pool_maxsize", 32)),
                total_retries=int(getattr(cfg, "http_total_retries", 3)),
                backoff_factor=float(getattr(cfg, "http_backoff_factor", 0.3)),
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            )
            # Apply host-specific retry profile for Alpaca if configured
            try:
                from urllib.parse import urlparse as _urlparse

                host = _urlparse(str(getattr(cfg, "alpaca_base_url", ""))).netloc
                if host:
                    # ENV override pattern: HTTP_RETRIES_<host> (dots → underscores), HTTP_BACKOFF_<host>
                    key = host.replace(".", "_")
                    _retries = int(_managed_env(f"HTTP_RETRIES_{key}", "2") or "2")
                    _bof = float(_managed_env(f"HTTP_BACKOFF_{key}", "0.2") or "0.2")
                    mount_host_retry_profile(session, host, total_retries=_retries, backoff_factor=_bof, pool_maxsize=int(getattr(cfg, "http_pool_maxsize", 32)))
            except MAIN_FALLBACK_EXC:
                logger.debug("HTTP_HOST_RETRY_PROFILE_INIT_FAILED", exc_info=True)
            set_global_session(session)
            logger.info(
                "REQUESTS_POOL_STATS",
                extra={
                    "transport": "requests",
                    "pool_maxsize": getattr(cfg, "http_pool_maxsize", 32),
                    "retries": getattr(cfg, "http_total_retries", 3),
                    "backoff_factor": getattr(cfg, "http_backoff_factor", 0.3),
                    "connect_timeout": connect_timeout,
                    "read_timeout": read_timeout,
                },
            )
            return True
        except MAIN_FALLBACK_EXC as exc:  # noqa: BLE001
            logger.error(
                "HTTP_SESSION_INIT_FAILED",
                extra={"attempt": attempt, "error": str(exc)},
            )
            if attempt < retries:
                _interruptible_sleep(delay)
    logger.critical("HTTP session initialization failed after %s attempts", retries)
    return False


def parse_cli(argv: list[str] | None = None):
    """Parse CLI arguments, tolerating unknown flags."""
    parser = argparse.ArgumentParser(description="AI Trading Bot")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--interval", type=float)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _coerce_int_like(raw_value: Any, default: int) -> int:
    """Parse integer-like values including float-encoded strings."""

    try:
        return int(raw_value)
    except (TypeError, ValueError):
        pass
    try:
        return int(float(raw_value))
    except (TypeError, ValueError):
        return int(default)


def _resolve_interval_autotune_settings(*, base_interval: int) -> dict[str, Any]:
    """Resolve scheduler interval autotune settings from managed env."""

    enabled = bool(get_env("AI_TRADING_INTERVAL_AUTOTUNE_ENABLED", False, cast=bool))
    only_when_open = bool(
        get_env("AI_TRADING_INTERVAL_AUTOTUNE_ONLY_WHEN_OPEN", True, cast=bool)
    )
    min_interval_s = max(
        1,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_MIN_INTERVAL_S", base_interval, cast=int),
            base_interval,
        ),
    )
    max_interval_default = max(min_interval_s, max(base_interval, 120))
    max_interval_s = max(
        min_interval_s,
        _coerce_int_like(
            get_env(
                "AI_TRADING_INTERVAL_AUTOTUNE_MAX_INTERVAL_S",
                max_interval_default,
                cast=int,
            ),
            max_interval_default,
        ),
    )
    step_up_s = max(
        1,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_STEP_UP_S", 5, cast=int),
            5,
        ),
    )
    step_down_s = max(
        1,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_STEP_DOWN_S", 5, cast=int),
            5,
        ),
    )
    over_streak_cycles = max(
        1,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_OVER_STREAK_CYCLES", 2, cast=int),
            2,
        ),
    )
    under_streak_cycles = max(
        1,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_UNDER_STREAK_CYCLES", 6, cast=int),
            6,
        ),
    )
    cooldown_cycles = max(
        0,
        _coerce_int_like(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_COOLDOWN_CYCLES", 2, cast=int),
            2,
        ),
    )
    try:
        over_utilization = float(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_OVER_UTILIZATION", 0.95, cast=float)
        )
    except MAIN_FALLBACK_EXC:
        over_utilization = 0.95
    try:
        under_utilization = float(
            get_env("AI_TRADING_INTERVAL_AUTOTUNE_UNDER_UTILIZATION", 0.65, cast=float)
        )
    except MAIN_FALLBACK_EXC:
        under_utilization = 0.65
    over_utilization = max(0.1, min(over_utilization, 2.0))
    under_utilization = max(0.0, min(under_utilization, over_utilization))
    return {
        "enabled": bool(enabled),
        "only_when_open": bool(only_when_open),
        "min_interval_s": int(min_interval_s),
        "max_interval_s": int(max_interval_s),
        "step_up_s": int(step_up_s),
        "step_down_s": int(step_down_s),
        "over_streak_cycles": int(over_streak_cycles),
        "under_streak_cycles": int(under_streak_cycles),
        "cooldown_cycles": int(cooldown_cycles),
        "over_utilization": float(over_utilization),
        "under_utilization": float(under_utilization),
    }


def _init_interval_autotune_state(*, base_interval: int) -> dict[str, Any]:
    """Initialize mutable state for scheduler interval autotune."""

    return {
        "active_interval_s": int(max(1, base_interval)),
        "over_streak": 0,
        "under_streak": 0,
        "cooldown_cycles_remaining": 0,
    }


def _update_interval_autotune_state(
    *,
    settings: Mapping[str, Any],
    state: dict[str, Any],
    closed: bool,
    elapsed_ms: float | None,
    budget_ms: float | None,
    over_budget: bool,
    cycle_index: int,
) -> tuple[int, dict[str, Any] | None]:
    """Update interval autotune state and return (interval, optional event)."""

    min_interval_s = max(1, _coerce_int_like(settings.get("min_interval_s"), 1))
    max_interval_s = max(min_interval_s, _coerce_int_like(settings.get("max_interval_s"), min_interval_s))
    current_interval_s = max(
        min_interval_s,
        min(
            max_interval_s,
            _coerce_int_like(state.get("active_interval_s"), min_interval_s),
        ),
    )
    state["active_interval_s"] = int(current_interval_s)
    if not bool(settings.get("enabled", False)):
        return int(current_interval_s), None
    if bool(settings.get("only_when_open", True)) and bool(closed):
        return int(current_interval_s), None
    if elapsed_ms is None or budget_ms is None or float(budget_ms) <= 0.0:
        return int(current_interval_s), None

    utilization = max(0.0, float(elapsed_ms) / max(float(budget_ms), 1.0))
    over_utilization = max(0.1, float(settings.get("over_utilization", 0.95)))
    under_utilization = max(
        0.0,
        min(float(settings.get("under_utilization", 0.65)), over_utilization),
    )
    is_over = bool(over_budget) or utilization >= over_utilization
    is_under = (not bool(over_budget)) and utilization <= under_utilization

    over_streak = max(0, _coerce_int_like(state.get("over_streak"), 0))
    under_streak = max(0, _coerce_int_like(state.get("under_streak"), 0))
    if is_over:
        over_streak += 1
        under_streak = 0
    elif is_under:
        under_streak += 1
        over_streak = 0
    else:
        over_streak = 0
        under_streak = 0

    cooldown_remaining = max(
        0,
        _coerce_int_like(state.get("cooldown_cycles_remaining"), 0),
    )
    if cooldown_remaining > 0:
        state["over_streak"] = int(over_streak)
        state["under_streak"] = int(under_streak)
        state["cooldown_cycles_remaining"] = int(cooldown_remaining - 1)
        return int(current_interval_s), None

    over_trigger = max(1, _coerce_int_like(settings.get("over_streak_cycles"), 2))
    under_trigger = max(1, _coerce_int_like(settings.get("under_streak_cycles"), 6))
    step_up_s = max(1, _coerce_int_like(settings.get("step_up_s"), 5))
    step_down_s = max(1, _coerce_int_like(settings.get("step_down_s"), 5))
    cooldown_cycles = max(0, _coerce_int_like(settings.get("cooldown_cycles"), 2))

    action = "hold"
    next_interval_s = int(current_interval_s)
    trigger = None
    if over_streak >= over_trigger and current_interval_s < max_interval_s:
        next_interval_s = min(max_interval_s, current_interval_s + step_up_s)
        action = "raise"
        trigger = "over_budget_or_high_utilization"
    elif under_streak >= under_trigger and current_interval_s > min_interval_s:
        next_interval_s = max(min_interval_s, current_interval_s - step_down_s)
        action = "lower"
        trigger = "sustained_low_utilization"

    state["active_interval_s"] = int(next_interval_s)
    state["over_streak"] = int(0 if action != "hold" else over_streak)
    state["under_streak"] = int(0 if action != "hold" else under_streak)
    state["cooldown_cycles_remaining"] = int(cooldown_cycles if action != "hold" else 0)
    if action == "hold":
        return int(next_interval_s), None
    return int(next_interval_s), {
        "cycle_index": int(cycle_index),
        "action": action,
        "trigger": trigger,
        "closed": bool(closed),
        "over_budget": bool(over_budget),
        "utilization": round(float(utilization), 4),
        "elapsed_ms": round(float(elapsed_ms), 3),
        "budget_ms": round(float(budget_ms), 3),
        "previous_interval_s": int(current_interval_s),
        "next_interval_s": int(next_interval_s),
        "min_interval_s": int(min_interval_s),
        "max_interval_s": int(max_interval_s),
        "over_streak": int(over_streak),
        "under_streak": int(under_streak),
        "over_trigger": int(over_trigger),
        "under_trigger": int(under_trigger),
        "over_utilization": float(over_utilization),
        "under_utilization": float(under_utilization),
        "cooldown_cycles": int(cooldown_cycles),
    }


def main(argv: list[str] | None = None) -> None:
    """Start the API thread and repeatedly run trading cycles."""
    initialize_runtime_environment()
    _check_alpaca_sdk()
    _fail_fast_env()
    args = parse_cli(argv)
    global config
    config = S = get_settings()
    try:
        _set_execution_phase(
            "bootstrap",
            status="warming_up",
            reason="startup",
            cycle_index=0,
        )
    except MAIN_FALLBACK_EXC:
        logger.debug("SERVICE_STATUS_WARMUP_INIT_FAILED", exc_info=True)
    # Initialize TradingConfig-backed overrides (import-safe)
    try:
        from ai_trading.core import bot_engine as _be

        _be.initialize_runtime_config()
    except MAIN_FALLBACK_EXC:  # pragma: no cover - defensive
        logger.debug("RUNTIME_CONFIG_INIT_SKIPPED", exc_info=True)
    try:
        _assert_singleton_api(S)
    except PortInUseError as exc:
        logger.critical(
            "API_PORT_CONFLICT_FATAL",
            extra={"port": exc.port, "pid": exc.pid},
        )
        if str(_managed_env("PYTEST_RUNNING", "") or "").strip():
            logger.warning("API_PORT_CONFLICT_IGNORED_UNDER_TEST")
        else:
            raise SystemExit(errno.EADDRINUSE) from exc
    api_ready = threading.Event()
    api_error = threading.Event()
    api_thread = Thread(target=start_api_with_signal, args=(api_ready, api_error), daemon=True)
    api_thread.start()
    try:
        _wait_for_api_startup(
            api_ready,
            api_error,
            api_thread,
            minimum_wait_seconds=max(_get_wait_window(S) + 15.0, 0.0),
        )
    except PortInUseError as exc:
        logger.critical(
            "API_PORT_CONFLICT_FATAL",
            extra={"port": exc.port, "pid": exc.pid},
        )
        if _is_test_mode():
            logger.warning("API_PORT_CONFLICT_IGNORED_UNDER_TEST")
        else:
            raise SystemExit(errno.EADDRINUSE) from exc
    except (RuntimeError, TimeoutError, OSError) as exc:
        logger.error("API_STARTUP_DEGRADED", exc_info=exc)
        api_error.set()
        try:
            _set_execution_phase(
                "bootstrap",
                status="degraded",
                reason="api_start_failed",
                cycle_index=0,
            )
        except MAIN_FALLBACK_EXC:
            logger.debug("SERVICE_STATUS_API_DEGRADED_UPDATE_FAILED", exc_info=True)
        allow_headless_api = bool(
            get_env("AI_TRADING_ALLOW_HEADLESS_API_DEGRADED", False, cast=bool)
        )
        if not _is_test_mode() and not allow_headless_api:
            raise SystemExit("API startup failed; refusing to trade without health/API surface") from exc
    allow_after_hours = bool(get_env("ALLOW_AFTER_HOURS", "0", cast=bool))
    try:
        if not _is_market_open_base():
            now = datetime.now(ZoneInfo("America/New_York"))
            if allow_after_hours:
                logger.warning(
                    "STARTUP_OUTSIDE_MARKET_HOURS",
                    extra={"now": now.isoformat(), "override": True},
                )
            else:
                try:
                    nxt = next_market_open(now)
                except MAIN_FALLBACK_EXC:
                    logger.error("NEXT_MARKET_OPEN_FAILED", exc_info=True)
                    raise SystemExit(1)
                wait = max((nxt - now).total_seconds(), 0.0)
                cap_raw = getattr(S, "interval_when_closed", 300)
                try:
                    cap = float(cap_raw)
                except (TypeError, ValueError):
                    cap = 300.0
                if cap != cap:  # NaN guard without importing math
                    cap = 300.0
                cap = max(cap, 0.0)
                sleep_for = min(wait, cap) if cap > 0 else 0.0
                logger.info(
                    "MARKET_CLOSED_SLEEP",
                    extra={
                        "now": now.isoformat(),
                        "next_open": nxt.isoformat(),
                        "sleep_s": int(sleep_for),
                        "sleep_original_s": int(wait),
                        "sleep_cap_s": int(cap),
                    },
                )
                if sleep_for > 0:
                    _interruptible_sleep(sleep_for)
    except MAIN_FALLBACK_EXC:
        logger.debug("MARKET_OPEN_CHECK_FAILED", exc_info=True)
    # Align Settings.capital_cap with canonical env when provided.
    if not _is_test_mode():
        _cap_env = _raw_env("AI_TRADING_CAPITAL_CAP")
        if _cap_env:
            try:
                _cap_val = float(_cap_env)
                try:
                    setattr(S, "capital_cap", _cap_val)
                except MAIN_FALLBACK_EXC:
                    try:
                        object.__setattr__(S, "capital_cap", _cap_val)
                    except MAIN_FALLBACK_EXC:
                        logger.debug("SETTINGS_CAPITAL_CAP_ASSIGN_FAILED", exc_info=True)
                try:
                    setattr(config, "capital_cap", _cap_val)
                except MAIN_FALLBACK_EXC:
                    try:
                        object.__setattr__(config, "capital_cap", _cap_val)
                    except MAIN_FALLBACK_EXC:
                        logger.debug("CONFIG_CAPITAL_CAP_ASSIGN_FAILED", exc_info=True)
            except MAIN_FALLBACK_EXC:
                logger.debug("AI_TRADING_CAPITAL_CAP_ENV_PARSE_FAILED", extra={"raw_value": _cap_env}, exc_info=True)
    if config is None:
        logger.critical(
            "SETTINGS_UNAVAILABLE",  # AI-AGENT-REF: clearer startup failure
            extra={
                "hint": "ensure configuration is accessible or run ai_trading.config.management.reload_env",
            },
        )
        raise SystemExit(1)
    _emit_data_config_log(S, config)
    # Metrics for cycle timing and budget overruns (labels are no-op when metrics unavailable)
    # Labeled stage timings: fetch/compute/execute
    _cycle_stage_seconds = get_histogram("cycle_stage_seconds", "Cycle stage duration seconds", ["stage"])  # type: ignore[arg-type]
    _cycle_budget_over_total = get_counter("cycle_budget_over_total", "Budget-over events", ["stage"])  # type: ignore[arg-type]

    try:
        _validate_runtime_config(config, S)
    except ValueError as e:
        logger.critical("RUNTIME_CONFIG_INVALID", extra={"error": str(e)})
        raise
    if should_stop():
        logger.info("SERVICE_SHUTDOWN", extra={"reason": "preflight-stop"})
        return
    if not _init_http_session(config):
        return
    banner = {
        "mode": getattr(config, "trading_mode", "balanced"),
        "paper": getattr(config, "paper", True),
        "alpaca_base_url": getattr(config, "alpaca_base_url", ""),
        "capital_cap": _as_float(getattr(S, "capital_cap", 0.0), 0.0),
        "dollar_risk_limit": _as_float(getattr(S, "dollar_risk_limit", 0.0), 0.0),
        "max_position_mode": str(
            getattr(S, "max_position_mode", getattr(config, "max_position_mode", "STATIC"))
        ).upper(),
        "max_position_size": _as_float(getattr(S, "max_position_size", None), 0.0),
    }
    logger.info("STARTUP_BANNER", extra=_redact(banner))
    _install_signal_handlers()
    ensure_trade_log_path()
    warmup_ok = True
    test_mode = _is_test_mode()
    run_warmup = not test_mode
    if test_mode and not run_warmup:
        run_warmup = args.iterations is not None or _TEST_ALPACA_CREDS_BACKFILLED
    if test_mode and not run_warmup:
        try:
            key, secret, _ = _resolve_alpaca_env()
        except MAIN_FALLBACK_EXC:
            key = _managed_env("ALPACA_API_KEY")
            secret = _managed_env("ALPACA_SECRET_KEY")
        run_warmup = not (key and secret)
    if run_warmup:
        set_runtime_env_override("AI_TRADING_WARMUP_MODE", "1")
        _set_execution_phase(
            "warmup",
            status="warming_up",
            reason="warmup_cycle",
            cycle_index=0,
        )
        try:
            run_cycle()
        except (TypeError, ValueError) as e:
            _maybe_build_bad_session_replay_dataset(
                trigger="warmup_run_cycle_failure",
                detail={"error": str(e), "exc_type": e.__class__.__name__},
            )
            logger.critical(
                "Warm-up run_cycle failed during trading initialization; shutting down",
                exc_info=e,
            )
            raise SystemExit(1) from e
        except SystemExit as e:
            logger.error(
                "Warm-up run_cycle triggered SystemExit; shutting down",
                exc_info=e,
            )
            raise
        except _runtime_trading_exceptions() + (ConnectionError, TimeoutError) as e:
            warmup_ok = False
            logger.warning(
                "WARMUP_RECOVERED",
                extra={"error": str(e), "exc_type": e.__class__.__name__},
            )
        except MAIN_FALLBACK_EXC as e:  # noqa: BLE001
            _maybe_build_bad_session_replay_dataset(
                trigger="warmup_run_cycle_unexpected_failure",
                detail={"error": str(e), "exc_type": e.__class__.__name__},
            )
            logger.exception(
                "Warm-up run_cycle failed unexpectedly; shutting down",
                exc_info=e,
            )
            raise SystemExit(1) from e
        else:
            logger.info("Warm-up run_cycle completed")
        finally:
            clear_runtime_env_override("AI_TRADING_WARMUP_MODE")
        if not warmup_ok:
            logger.info("Warm-up run_cycle completed with recovery")
    else:
        clear_runtime_env_override("AI_TRADING_WARMUP_MODE")
    _reset_warmup_cooldown_timestamp()
    try:
        if api_error.is_set():
            reason = "api_start_failed"
            if not warmup_ok:
                reason = "warmup_recovered_api_failed"
            _set_execution_phase(
                "active",
                status="degraded",
                reason=reason,
                cycle_index=0,
            )
        elif warmup_ok:
            _set_execution_phase(
                "active",
                status="warming_up",
                reason="startup_complete_pending_runtime_health",
                cycle_index=0,
            )
        else:
            _set_execution_phase(
                "active",
                status="warming_up",
                reason="warmup_recovered_pending_runtime_health",
                cycle_index=0,
            )
    except MAIN_FALLBACK_EXC:
        logger.debug("SERVICE_STATUS_ACTIVE_UPDATE_FAILED", exc_info=True)
    S = get_settings()
    raw_tick = get_env("HEALTH_TICK_SECONDS") or getattr(S, "health_tick_seconds", 300)
    recommended_health_tick = 30
    try:
        health_tick_seconds = int(raw_tick)
    except (ValueError, TypeError):
        health_tick_seconds = int(getattr(S, "health_tick_seconds", 300))
    if health_tick_seconds < recommended_health_tick:
        logger.warning(
            "HEALTH_TICK_INTERVAL_MINIMUM_ENFORCED",
            extra={
                "configured": health_tick_seconds,
                "normalized": recommended_health_tick,
            },
        )
        health_tick_seconds = recommended_health_tick
    health_tick_runtime = health_tick_seconds
    last_health = monotonic_time()
    env_iter = _get_int_env("SCHEDULER_ITERATIONS")
    raw_iter = (
        args.iterations
        if args.iterations is not None
        else (
            env_iter
            if env_iter is not None
            else getattr(S, "iterations", None) or getattr(S, "scheduler_iterations", 0)
        )
    )
    iterations = _coerce_int_like(raw_iter, 0)
    raw_interval = args.interval if args.interval is not None else getattr(S, "interval", 60)
    interval = max(1, _coerce_int_like(raw_interval, 60))
    closed_interval = max(1, _coerce_int_like(getattr(S, "interval_when_closed", 300), 300))
    interval_autotune_settings = _resolve_interval_autotune_settings(base_interval=interval)
    interval_autotune_state = _init_interval_autotune_state(base_interval=interval)
    seed = get_seed_int()
    logger.info("Runtime defaults resolved", extra={"iterations": iterations, "interval": interval, "seed": seed})
    if bool(interval_autotune_settings.get("enabled", False)):
        logger.info("INTERVAL_AUTOTUNE_ENABLED", extra=dict(interval_autotune_settings))
    # Shadow-only broker trade-updates stream: records to its own artifact,
    # never to the OMS or fill record, and never feeds a decision.
    trade_updates_running = threading.Event()
    trade_updates_running.set()
    if not test_mode:
        try:
            from ai_trading.core.startup_runtime import (
                start_shadow_trade_updates_stream_thread,
            )

            start_shadow_trade_updates_stream_thread(trade_updates_running)
        except MAIN_FALLBACK_EXC:
            logger.warning("TRADE_UPDATES_STREAM_START_FAILED", exc_info=True)
    # Alert-only stall watchdog: its own thread checks that this loop keeps
    # finishing iterations during the regular session; it never halts trading.
    # If it cannot load, the loop still trades with progress notes skipped.
    note_loop_progress: Callable[..., None] | None = None
    stop_loop_watchdog: Callable[[], None] | None = None
    try:
        from ai_trading.monitoring.decision_loop_watchdog import (
            note_decision_loop_progress,
            start_decision_loop_watchdog,
            stop_decision_loop_watchdog,
        )
    except MAIN_FALLBACK_EXC:
        logger.error("DECISION_LOOP_WATCHDOG_UNAVAILABLE", exc_info=True)
    else:
        note_loop_progress = note_decision_loop_progress
        stop_loop_watchdog = stop_decision_loop_watchdog
        if not test_mode:
            autotune_max_s = (
                _coerce_int_like(interval_autotune_settings.get("max_interval_s"), interval)
                if bool(interval_autotune_settings.get("enabled", False))
                else interval
            )
            try:
                start_decision_loop_watchdog(
                    loop_interval_seconds=float(max(interval, closed_interval, autotune_max_s)),
                )
            except MAIN_FALLBACK_EXC:
                logger.warning("DECISION_LOOP_WATCHDOG_START_FAILED", exc_info=True)
    count = 0
    # Track HTTP profile to reduce retries when market is closed
    _http_closed_profile = None  # None=unknown, True=closed, False=open
    memory_check_interval = 10
    # The sleep that preceded the current cycle, reported in its CYCLE_TIMING.
    bar_aligned_min_spacing_s = _bar_aligned_min_spacing_seconds()
    prior_sleep_s: float | None = None
    prior_sleep_reason: str | None = None
    try:
        while iterations <= 0 or count < iterations:
            try:
                closed = not _is_market_open_base()
            except MAIN_FALLBACK_EXC:
                closed = False
            # Toggle HTTP session profile only when state changes
            if _http_closed_profile is None or closed != _http_closed_profile:
                try:
                    if closed:
                        connect_timeout = _timeout_seconds(clamp_request_timeout(float(getattr(S, "http_connect_timeout_closed", getattr(S, "http_connect_timeout", 5.0)) or getattr(S, "http_connect_timeout", 5.0))))
                        read_timeout = _timeout_seconds(clamp_request_timeout(float(getattr(S, "http_read_timeout_closed", getattr(S, "http_read_timeout", 10.0)) or getattr(S, "http_read_timeout", 10.0))))
                        # Optional hint for executors to downsize when closed
                        try:
                            _ewc = _managed_env("EXEC_WORKERS_WHEN_CLOSED")
                            if _ewc:
                                set_runtime_env_override("AI_TRADING_EXEC_WORKERS", _ewc)
                                set_runtime_env_override("AI_TRADING_PRED_WORKERS", _ewc)
                        except MAIN_FALLBACK_EXC:
                            logger.debug("EXEC_WORKERS_CLOSED_HINT_SET_FAILED", exc_info=True)
                        session = build_retrying_session(
                            pool_maxsize=int(getattr(S, "http_pool_maxsize", 32)),
                            total_retries=1,
                            backoff_factor=0.1,
                            connect_timeout=connect_timeout,
                            read_timeout=read_timeout,
                        )
                        try:
                            from urllib.parse import urlparse as _urlparse
                            host = _urlparse(str(getattr(S, "alpaca_base_url", ""))).netloc
                            if host:
                                mount_host_retry_profile(session, host, total_retries=1, backoff_factor=0.1, pool_maxsize=int(getattr(S, "http_pool_maxsize", 32)))
                        except MAIN_FALLBACK_EXC:
                            logger.debug("HTTP_PROFILE_CLOSED_HOST_MOUNT_FAILED", exc_info=True)
                        set_global_session(session)
                        if _http_profile_logging_enabled():
                            logger.info(
                                "HTTP_PROFILE_CLOSED",
                                extra={
                                    "retries": 1,
                                    "backoff_factor": 0.1,
                                    "connect_timeout": connect_timeout,
                                    "read_timeout": read_timeout,
                                },
                            )
                    else:
                        # Restore configured profile
                        connect_timeout = _timeout_seconds(clamp_request_timeout(float(getattr(S, "http_connect_timeout", 5.0))))
                        read_timeout = _timeout_seconds(clamp_request_timeout(float(getattr(S, "http_read_timeout", 10.0))))
                        try:
                            if _managed_env("EXEC_WORKERS_WHEN_CLOSED"):
                                # Clear only process-local closed-session hints.
                                clear_runtime_env_override("AI_TRADING_EXEC_WORKERS")
                                clear_runtime_env_override("AI_TRADING_PRED_WORKERS")
                        except MAIN_FALLBACK_EXC:
                            logger.debug("EXEC_WORKERS_CLOSED_HINT_CLEAR_FAILED", exc_info=True)
                        session = build_retrying_session(
                            pool_maxsize=int(getattr(S, "http_pool_maxsize", 32)),
                            total_retries=int(getattr(S, "http_total_retries", 3)),
                            backoff_factor=float(getattr(S, "http_backoff_factor", 0.3)),
                            connect_timeout=connect_timeout,
                            read_timeout=read_timeout,
                        )
                        try:
                            from urllib.parse import urlparse as _urlparse
                            host = _urlparse(str(getattr(S, "alpaca_base_url", ""))).netloc
                            if host:
                                _retries = int(
                                    _managed_env(host.replace('.', '_').join(["HTTP_RETRIES_", ""]))
                                    or getattr(S, "http_total_retries", 3)
                                )
                                _bof = float(
                                    _managed_env(host.replace('.', '_').join(["HTTP_BACKOFF_", ""]))
                                    or getattr(S, "http_backoff_factor", 0.3)
                                )
                                mount_host_retry_profile(session, host, total_retries=int(_retries), backoff_factor=float(_bof), pool_maxsize=int(getattr(S, "http_pool_maxsize", 32)))
                        except MAIN_FALLBACK_EXC:
                            logger.debug("HTTP_PROFILE_OPEN_HOST_MOUNT_FAILED", exc_info=True)
                        set_global_session(session)
                        if _http_profile_logging_enabled():
                            logger.info(
                                "HTTP_PROFILE_OPEN",
                                extra={
                                    "retries": getattr(S, "http_total_retries", 3),
                                    "backoff_factor": getattr(S, "http_backoff_factor", 0.3),
                                    "connect_timeout": connect_timeout,
                                    "read_timeout": read_timeout,
                                },
                            )
                    _http_closed_profile = closed
                except MAIN_FALLBACK_EXC:
                    logger.debug("HTTP_PROFILE_SWITCH_FAILED", exc_info=True)
            raw_fraction = get_env(
                "CYCLE_COMPUTE_BUDGET",
                get_env("CYCLE_BUDGET_FRACTION", 0.9),
            )
            try:
                fraction = float(raw_fraction)
            except (TypeError, ValueError):
                fraction = 0.9
            # Dynamic interval: slow down when closed
            active_interval = int(
                max(
                    1,
                    _coerce_int_like(
                        interval_autotune_state.get("active_interval_s"),
                        interval,
                    ),
                )
            )
            effective_interval = int(closed_interval if closed else active_interval)
            cycle_started_at = _loop_wall_clock()
            cycle_index = int(count + 1)
            _set_execution_phase("active", cycle_index=cycle_index)
            _emit_cycle_market_snapshot(
                cycle_index=cycle_index,
                closed=closed,
                interval_s=effective_interval,
            )
            budget = None
            compute_elapsed_ms = 0.0
            budget_elapsed_ms: float | None = None
            budget_limit_ms: float | None = None
            budget_overrun = False
            try:
                interval_ms = max(0.0, float(effective_interval)) * 1000.0
                fraction_clamped = max(0.0, min(1.0, float(fraction)))
                budget = SoftBudget(int(interval_ms * fraction_clamped))
                _reset_execution_cycle_timing()
                try:
                    _t0 = monotonic_time()
                    with StageTimer(logger, "CYCLE_FETCH"):
                        if count % memory_check_interval == 0:
                            gc_result = optimize_memory()
                            if gc_result.get("objects_collected", 0) > 100:
                                logger.info(
                                    "CYCLE_FETCH_GC",
                                    extra={
                                        "cycle_index": cycle_index,
                                        "objects_collected": gc_result["objects_collected"],
                                    },
                                )
                    try:
                        _cycle_stage_seconds.labels(stage="fetch").observe(max(0.0, monotonic_time() - _t0))  # type: ignore[call-arg]
                    except MAIN_FALLBACK_EXC:
                        logger.debug("CYCLE_STAGE_METRIC_OBSERVE_FETCH_FAILED", exc_info=True)
                    if budget.over_budget():
                        logger.warning("BUDGET_OVER", extra={"stage": "CYCLE_FETCH"})
                        try:
                            _cycle_budget_over_total.labels(stage="fetch").inc()  # type: ignore[call-arg]
                        except MAIN_FALLBACK_EXC:
                            logger.debug("CYCLE_BUDGET_COUNTER_INC_FETCH_FAILED", exc_info=True)
                    _t1 = monotonic_time()
                    if budget is not None:
                        set_cycle_budget_context(
                            budget,
                            interval_s=float(effective_interval),
                            fraction=fraction_clamped,
                        )
                    try:
                        with StageTimer(logger, "CYCLE_COMPUTE"):
                            run_cycle()
                    finally:
                        if budget is not None:
                            emit_cycle_budget_summary(cast(logging.Logger, logger))
                            clear_cycle_budget_context()
                    compute_elapsed_ms = max(0.0, (monotonic_time() - _t1) * 1000.0)
                    try:
                        _cycle_stage_seconds.labels(stage="compute").observe(compute_elapsed_ms / 1000.0)  # type: ignore[call-arg]
                    except MAIN_FALLBACK_EXC:
                        logger.debug("CYCLE_STAGE_METRIC_OBSERVE_COMPUTE_FAILED", exc_info=True)
                    if budget.over_budget():
                        logger.warning("BUDGET_OVER", extra={"stage": "CYCLE_COMPUTE"})
                        try:
                            _cycle_budget_over_total.labels(stage="compute").inc()  # type: ignore[call-arg]
                        except MAIN_FALLBACK_EXC:
                            logger.debug("CYCLE_BUDGET_COUNTER_INC_COMPUTE_FAILED", exc_info=True)
                    try:
                        phase = _current_execution_phase()
                        warmup_complete = phase not in {"bootstrap", "warmup", "reconcile"}
                        execution_gate_open = phase in {"active", "runtime", "ready"}
                        try:
                            provider_state = runtime_state.observe_data_provider_state()
                        except MAIN_FALLBACK_EXC:
                            provider_state = {}
                        try:
                            broker_state = runtime_state.observe_broker_status()
                        except MAIN_FALLBACK_EXC:
                            broker_state = {}
                        _refresh_active_service_status(
                            cycle_index=cycle_index,
                            provider_state=(
                                provider_state if isinstance(provider_state, Mapping) else {}
                            ),
                            broker_state=(
                                broker_state if isinstance(broker_state, Mapping) else {}
                            ),
                        )
                        try:
                            service_state = runtime_state.observe_service_status()
                        except MAIN_FALLBACK_EXC:
                            service_state = {}
                        service_reason = str(
                            service_state.get("reason")
                            if isinstance(service_state, Mapping)
                            else ""
                        ).strip().lower()
                        provider_reason = str(
                            provider_state.get("reason")
                            if isinstance(provider_state, Mapping)
                            else ""
                        ).strip().lower()
                        cycle_blocked_before_signals = (
                            service_reason == "replay_live_parity_gate_failed"
                            or provider_reason == "replay_live_parity_gate_failed"
                        )
                        provider_safe_mode = bool(
                            provider_state.get("safe_mode")
                            if isinstance(provider_state, Mapping)
                            else False
                        )
                        broker_status = str(
                            broker_state.get("status")
                            if isinstance(broker_state, Mapping)
                            else ""
                        ).strip().lower()
                        broker_execution_blocked = broker_status in {"unreachable", "down", "failed"}
                        signals_expected_now = (
                            (not closed)
                            and bool(warmup_complete)
                            and bool(execution_gate_open)
                            and not bool(cycle_blocked_before_signals)
                            and not provider_safe_mode
                            and not broker_execution_blocked
                        )
                        bot_engine_module = sys.modules.get("ai_trading.core.bot_engine")
                        rl_expected = False
                        if bot_engine_module is not None:
                            rl_expected = bool(getattr(bot_engine_module, "RL_AGENT", None))
                        if not rl_expected:
                            try:
                                rl_expected = bool(get_env("USE_RL_AGENT", False, cast=bool))
                            except MAIN_FALLBACK_EXC:
                                rl_expected = False
                        liveness_breaches = check_model_liveness(
                            market_open=not closed,
                            signals_expected_now=signals_expected_now,
                            phase=phase,
                            execution_gate_open=execution_gate_open,
                            warmup_complete=warmup_complete,
                            rl_expected=rl_expected,
                        )
                        for breach in liveness_breaches:
                            emit_runtime_alert(
                                "ALERT_MODEL_LIVENESS",
                                severity=str(breach.get("severity") or "warning"),
                                details=breach,
                            )
                        rollback_result = maybe_trigger_canary_auto_rollback(liveness_breaches)
                        if rollback_result:
                            if bool(rollback_result.get("triggered")):
                                emit_runtime_alert(
                                    "ALERT_CANARY_AUTO_ROLLBACK_TRIGGERED",
                                    severity="error",
                                    details=rollback_result,
                                )
                            elif str(rollback_result.get("status") or "") == "cooldown":
                                logger.info("CANARY_AUTO_ROLLBACK_COOLDOWN", extra=rollback_result)
                        try:
                            _maybe_evaluate_live_kpi_control_band_rollbacks(
                                cycle_index=cycle_index
                            )
                        except MAIN_FALLBACK_EXC:
                            logger.debug("LIVE_KPI_CONTROL_BAND_EVALUATION_FAILED", exc_info=True)
                    except MAIN_FALLBACK_EXC:
                        logger.debug("MODEL_LIVENESS_EVALUATION_FAILED", exc_info=True)
                    execute_seconds = _execution_cycle_seconds()
                    with StageTimer(
                        logger,
                        "CYCLE_EXECUTE",
                        override_ms=execute_seconds * 1000.0,
                    ):
                        pass
                    try:
                        _cycle_stage_seconds.labels(stage="execute").observe(max(0.0, execute_seconds))  # type: ignore[call-arg]
                    except MAIN_FALLBACK_EXC:
                        logger.debug("CYCLE_STAGE_METRIC_OBSERVE_EXECUTE_FAILED", exc_info=True)
                    if budget.over_budget():
                        logger.warning("BUDGET_OVER", extra={"stage": "CYCLE_EXECUTE"})
                        try:
                            _cycle_budget_over_total.labels(stage="execute").inc()  # type: ignore[call-arg]
                        except MAIN_FALLBACK_EXC:
                            logger.debug("CYCLE_BUDGET_COUNTER_INC_EXECUTE_FAILED", exc_info=True)
                    if budget is not None:
                        try:
                            elapsed_ms = int(max(0.0, budget.elapsed_ms()))
                            budget_ms = int(max(0.0, budget.ms))
                        except MAIN_FALLBACK_EXC:
                            elapsed_ms = None
                            budget_ms = None
                        if elapsed_ms is not None and budget_ms is not None:
                            closed_cycle_detail_ttl_s = _resolve_info_log_ttl_seconds(
                                "AI_TRADING_CLOSED_CYCLE_DETAIL_LOG_TTL_SEC",
                                300.0,
                            )
                            should_emit_budget_log = (not closed) or _should_emit_info_log(
                                "CYCLE_COMPUTE_BUDGET_CLOSED",
                                ttl_seconds=closed_cycle_detail_ttl_s,
                            )
                            if should_emit_budget_log:
                                logger.info(
                                    "CYCLE_COMPUTE_BUDGET",
                                    extra={
                                        "cycle_index": cycle_index,
                                        "elapsed_ms": elapsed_ms,
                                        "budget_ms": budget_ms,
                                        "status": "OVER" if budget.over_budget() else "OK",
                                    },
                                )
                except (ValueError, TypeError):
                    logger.exception("run_cycle failed")
            except MAIN_FALLBACK_EXC as exc:
                logger.error(
                    "SCHEDULER_RUN_CYCLE_EXCEPTION",
                    extra={"cycle_index": cycle_index, "iteration": cycle_index},
                    exc_info=True,
                )
                _maybe_build_bad_session_replay_dataset(
                    trigger="scheduler_run_cycle_exception",
                    detail={
                        "cycle_index": int(cycle_index),
                        "iteration": int(cycle_index),
                        "error": str(exc),
                        "exc_type": exc.__class__.__name__,
                    },
                )
                count = cycle_index
                if note_loop_progress is not None:
                    note_loop_progress(cycle_index=cycle_index)
                try:
                    backoff_seconds = int(effective_interval)
                except MAIN_FALLBACK_EXC:
                    backoff_seconds = interval
                backoff_seconds = max(1, min(30, backoff_seconds))
                prior_sleep_s, prior_sleep_reason = float(backoff_seconds), "error_backoff"
                _interruptible_sleep(backoff_seconds)
                _logging.flush_log_throttle_summaries()
                if should_stop():
                    logger.info("SERVICE_SHUTDOWN", extra={"reason": "signal"})
                    break
                continue
            if budget is None:
                continue
            count = cycle_index
            if note_loop_progress is not None:
                note_loop_progress(cycle_index=cycle_index)
            try:
                budget_elapsed_ms = float(max(0.0, budget.elapsed_ms()))
                budget_limit_ms = float(max(0.0, budget.ms))
                budget_overrun = bool(budget.over_budget())
            except MAIN_FALLBACK_EXC:
                budget_elapsed_ms = None
                budget_limit_ms = None
                budget_overrun = False
            closed_cycle_detail_ttl_s = _resolve_info_log_ttl_seconds(
                "AI_TRADING_CLOSED_CYCLE_DETAIL_LOG_TTL_SEC",
                300.0,
            )
            should_emit_cycle_timing = (not closed) or _should_emit_info_log(
                "CYCLE_TIMING_CLOSED",
                ttl_seconds=closed_cycle_detail_ttl_s,
            )
            if should_emit_cycle_timing:
                logger.info(
                    "CYCLE_TIMING",
                    extra={
                        "cycle_index": cycle_index,
                        "elapsed_ms": budget.elapsed_ms(),
                        "within_budget": not budget.over_budget(),
                        "prior_sleep_s": (
                            None if prior_sleep_s is None else round(prior_sleep_s, 3)
                        ),
                        "prior_sleep_reason": prior_sleep_reason,
                    },
                )
            _emit_cycle_slo_alerts(
                cycle_index=cycle_index,
                compute_ms=compute_elapsed_ms,
                closed=closed,
            )
            _logging.flush_log_throttle_summaries()
            now_mono = monotonic_time()
            if now_mono - last_health >= health_tick_runtime:
                liveness_snapshot: dict[str, Any] | None = None
                memory_snapshot: dict[str, Any] | None = None
                try:
                    liveness_snapshot = get_model_liveness_snapshot()
                except MAIN_FALLBACK_EXC:
                    logger.debug("MODEL_LIVENESS_SNAPSHOT_FAILED", exc_info=True)
                try:
                    from ai_trading.utils.memory_optimizer import report_memory_use

                    memory_snapshot = report_memory_use(
                        cycle_index=cycle_index,
                        closed=closed,
                        interval_s=float(effective_interval),
                        write_sample=True,
                    )
                except MAIN_FALLBACK_EXC:
                    logger.debug("MEMORY_TELEMETRY_SAMPLE_FAILED", exc_info=True)
                logger.info(
                    "HEALTH_TICK",
                    extra={
                        "cycle_index": cycle_index,
                        "iteration": cycle_index,
                        "interval": effective_interval,
                        "closed": closed,
                        "model_liveness": liveness_snapshot,
                        "memory": memory_snapshot,
                    },
                )
                if isinstance(memory_snapshot, dict) and str(
                    memory_snapshot.get("level") or "normal"
                ) in {"warning", "critical"}:
                    logger.warning(
                        "MEMORY_TELEMETRY_THRESHOLD",
                        extra={
                            "cycle_index": cycle_index,
                            "level": memory_snapshot.get("level"),
                            "rss_mb": memory_snapshot.get("rss_mb"),
                            "maxrss_mb": memory_snapshot.get("maxrss_mb"),
                            "sample_path": memory_snapshot.get("sample_path"),
                        },
                    )
                last_health = now_mono
            try:
                # Resolve mode directly from env to honor MAX_POSITION_MODE without relying on Settings
                _mode_env = _raw_env("MAX_POSITION_MODE") or _raw_env(
                    "AI_TRADING_MAX_POSITION_MODE",
                )
                mode_now = str(
                    _mode_env
                    if _mode_env is not None
                    else getattr(S, "max_position_mode", getattr(config, "max_position_mode", "STATIC"))
                ).upper()
                if mode_now == "AUTO":
                    resolved_size, meta = resolve_max_position_size(config, S, force_refresh=False)
                    if float(getattr(S, "max_position_size", 0.0)) != resolved_size:
                        try:
                            setattr(S, "max_position_size", float(resolved_size))
                        except (AttributeError, TypeError):
                            pass
                        logger.info("POSITION_SIZING_REFRESHED", extra={**meta, "resolved": resolved_size})
            except (ValueError, KeyError, TypeError) as e:
                logger.warning("RUNTIME_SIZING_UPDATE_FAILED", exc_info=e)
            active_interval_s, interval_adjustment = _update_interval_autotune_state(
                settings=interval_autotune_settings,
                state=interval_autotune_state,
                closed=closed,
                elapsed_ms=budget_elapsed_ms,
                budget_ms=budget_limit_ms,
                over_budget=budget_overrun,
                cycle_index=cycle_index,
            )
            if interval_adjustment is not None:
                if str(interval_adjustment.get("action")) == "raise":
                    logger.warning("INTERVAL_AUTOTUNE_ADJUSTED", extra=interval_adjustment)
                else:
                    logger.info("INTERVAL_AUTOTUNE_ADJUSTED", extra=interval_adjustment)
            if not closed:
                effective_interval = int(max(1, active_interval_s))
                sleep_chosen_at = _loop_wall_clock()
                prior_sleep_s, prior_sleep_reason = _bar_aligned_sleep_seconds(
                    effective_interval,
                    now=sleep_chosen_at,
                    cycle_started_at=cycle_started_at,
                    min_spacing_s=bar_aligned_min_spacing_s,
                    session_close=_loop_session_close_utc(sleep_chosen_at),
                )
                _interruptible_sleep(prior_sleep_s)
            else:
                prior_sleep_s = float(max(1, effective_interval))
                prior_sleep_reason = "market_closed"
                _interruptible_sleep(int(max(1, effective_interval)))
            if should_stop():
                logger.info("SERVICE_SHUTDOWN", extra={"reason": "signal"})
                break
    except KeyboardInterrupt:
        request_stop("keyboard-interrupt")
        logger.info("KeyboardInterrupt received — shutting down gracefully")
        return
    finally:
        trade_updates_running.clear()
        if stop_loop_watchdog is not None:
            try:
                stop_loop_watchdog()
            except MAIN_FALLBACK_EXC:
                logger.warning("DECISION_LOOP_WATCHDOG_STOP_FAILED", exc_info=True)
        if should_stop():
            try:
                logger.info("SERVICE_SHUTDOWN_CLEANUP_START")
                _shutdown_runtime_resources(wait=False)
                _logging.flush_log_throttle_summaries()
                logger.info("SERVICE_SHUTDOWN_CLEANUP_DONE")
            except MAIN_FALLBACK_EXC:
                logger.debug("SERVICE_SHUTDOWN_CLEANUP_FAILED", exc_info=True)
            if not _is_test_mode():
                try:
                    logging.shutdown()
                finally:
                    os._exit(0)
    # If a finite number of iterations was requested, exit promptly so tests
    # and batch runs do not hang. Production runs use infinite iterations.
    if iterations > 0:
        logger.info("SCHEDULER_COMPLETE", extra={"iterations": count})
        return

def _log_auth_preflight_failure(detail: str, action: str) -> None:
    """Emit a single critical log for Alpaca auth preflight failures."""

    global _AUTH_PREFLIGHT_LOGGED
    test_mode = (
        str(_managed_env("PYTEST_RUNNING", "") or "").strip().lower() in {"1", "true", "yes"}
        or "pytest" in sys.modules
    )
    if _AUTH_PREFLIGHT_LOGGED:
        if test_mode:
            logger.critical(
                "ALPACA_AUTH_PREFLIGHT_FAILED",
                extra={"detail": detail, "action": action},
            )
        _emit_capture_handler_record(detail, action)
        return
    _AUTH_PREFLIGHT_LOGGED = True
    logger.critical(
        "ALPACA_AUTH_PREFLIGHT_FAILED",
        extra={"detail": detail, "action": action},
    )
    _emit_capture_handler_record(detail, action)


def _emit_capture_handler_record(detail: str, action: str) -> None:
    """Forward the auth failure to pytest log capture handlers when present."""

    handler_refs = getattr(logging, "_handlerList", None)
    if not handler_refs:
        return
    try:
        base_logger = logger.logger  # type: ignore[attr-defined]
    except AttributeError:
        base_logger = cast(Any, logger)
    for handler_ref in list(handler_refs):
        handler = handler_ref() if callable(handler_ref) else handler_ref
        if handler is None:
            continue
        if handler.__class__.__name__ != "LogCaptureHandler":
            continue
        record = base_logger.makeRecord(
            base_logger.name,
            logging.CRITICAL,
            __file__,
            _log_auth_preflight_failure.__code__.co_firstlineno,
            "ALPACA_AUTH_PREFLIGHT_FAILED",
            args=(),
            exc_info=None,
        )
        record.detail = detail
        record.action = action
        try:
            handler.emit(record)
        except MAIN_FALLBACK_EXC:  # pragma: no cover - defensive guard for custom handlers
            continue


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0:
            logger.error("SERVICE_EXIT", extra={"code": code})
        raise
    except MAIN_FALLBACK_EXC as exc:
        _maybe_build_bad_session_replay_dataset(
            trigger="service_crash",
            detail={"error": str(exc), "exc_type": exc.__class__.__name__},
        )
        logger.exception("SERVICE_CRASH")
        sys.exit(1)
    else:
        sys.exit(0)
