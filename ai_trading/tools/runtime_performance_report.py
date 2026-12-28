from __future__ import annotations
from ai_trading.exception_family import AI_TRADING_FALLBACK_EXCEPTIONS

"""Summarize realized trade and decision-gate performance from runtime artifacts."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
from statistics import median
import sys
import threading
from typing import Any, Mapping, Sequence, cast
from zoneinfo import ZoneInfo

from ai_trading.config.management import get_env, is_test_runtime
from ai_trading.contracts import position_snapshot_from_position
from ai_trading.env import ensure_dotenv_loaded
from ai_trading.governance.replay_live_parity import summarize_replay_live_parity_gate
from ai_trading.runtime.artifacts import resolve_runtime_artifact_path
from ai_trading.analytics.fee_schedule import FEE_PROVENANCE_DECLARED, is_declared_schedule_fee
from ai_trading.analytics.paper_session_accounting import paper_session_accounting, prepare_paper_session_accounting
from ai_trading.telemetry import paper_pretrade
from ai_trading.tools._incremental_jsonl import IncrementalJsonlFold

try:
    from sqlalchemy.exc import SQLAlchemyError as _SQLAlchemyError
except ImportError:  # pragma: no cover - sqlalchemy is a runtime dependency
    _SQLALCHEMY_FALLBACK_EXC: tuple[type[Exception], ...] = ()
else:
    _SQLALCHEMY_FALLBACK_EXC = (_SQLAlchemyError,)

_RUNTIME_REPORT_FALLBACK_EXC: tuple[type[Exception], ...] = (
    AI_TRADING_FALLBACK_EXCEPTIONS + _SQLALCHEMY_FALLBACK_EXC
)

_DEFAULT_TRADE_HISTORY_PATH = "runtime/trade_history.parquet"
_DEFAULT_GATE_SUMMARY_PATH = "runtime/gate_effectiveness_summary.json"
_DEFAULT_GATE_LOG_PATH = "runtime/gate_effectiveness.jsonl"
_DEFAULT_TCA_PATH = "runtime/tca_records.jsonl"
_DEFAULT_FILL_EVENTS_PATH = "runtime/fill_events.jsonl"
_DEFAULT_EDGE_REALISM_STATE_PATH = "runtime/edge_realism_state.json"
_DEFAULT_POLICY_ABLATION_STATE_PATH = "runtime/policy_ablation_state.json"
_DEFAULT_POLICY_RUNTIME_TOGGLES_PATH = "runtime/policy_runtime_toggles.json"
_DEFAULT_UNCERTAINTY_CAPITAL_STATE_PATH = "runtime/uncertainty_capital_state.json"
_DEFAULT_COUNTERFACTUAL_STATE_PATH = "runtime/counterfactual_learning_state.json"
_PROMOTION_EXECUTION_EVIDENCE_TYPES = frozenset(
    {
        "paper_fill",
        "live_fill",
        "executed_paper_fill",
        "executed_live_fill",
        "broker_fill",
        "runtime_fill",
        "fill_execution",
    }
)
_PROMOTION_EXCLUDED_EVIDENCE_TYPES = frozenset(
    {"historical_research", "shadow_counterfactual"}
)
_NON_BLOCKING_REJECTION_GATES = frozenset(
    {
        "OK_TRADE",
        "EXPECTED_CAPTURE_MODEL_LEARNED",
        "EXPECTED_CAPTURE_OPTIMIZER",
        "EXECUTION_LEARNING_DEWEIGHT",
        "REJECTION_CONCENTRATION_DEWEIGHT",
        "PORTFOLIO_LOG_GROWTH",
        "COUNTERFACTUAL_DR",
        "COUNTERFACTUAL_DR_SHADOW",
        "EDGE_MODEL_V2",
        "EDGE_MODEL_V2_REGIME_BLEND",
        "REPLAY_QUALITY_UPLIFT",
        "REPLAY_QUALITY_DEWEIGHT",
        "RANK_DOWNSIDE_OVERLAP_CAP",
        "SAFETY_TIER_ATTACK_SCALE",
        "SAFETY_TIER_ATTACK_SCALE_RELAXED",
        "DERISK_PRIMARY_FEED_SCALE",
        "DERISK_PRIMARY_FEED_SCALE_RELAXED",
        "DERISK_SECONDARY_FEED_SCALE",
        "DERISK_SECONDARY_FEED_SCALE_RELAXED",
        "CAPACITY_THROTTLE_SCALE",
        "CAPACITY_THROTTLE_SCALE_RELAXED",
        "RISK_FACTOR_SOFT_THROTTLE",
        "RISK_SYMBOL_SOFT_THROTTLE",
        "RISK_PORTFOLIO_SOFT_THROTTLE",
        "UNCERTAINTY_CAPITAL_SCALE",
        "UNCERTAINTY_CAPITAL_SCALE_RELAXED",
    }
)
_NON_BLOCKING_REJECTION_PREFIXES = (
    "BANDIT_",
    "SAFETY_TIER_ATTACK_SCALE",
    "DERISK_PRIMARY_FEED_SCALE",
    "DERISK_SECONDARY_FEED_SCALE",
    "CAPACITY_THROTTLE_SCALE",
    "RISK_FACTOR_SOFT_THROTTLE",
    "RISK_SYMBOL_SOFT_THROTTLE",
    "RISK_PORTFOLIO_SOFT_THROTTLE",
    "UNCERTAINTY_CAPITAL_SCALE",
)

_NY_TZ = ZoneInfo("America/New_York")


def _default_fail_closed_outside_tests() -> bool:
    return not bool(
        str(get_env("PYTEST_CURRENT_TEST", "", cast=str) or "").strip()
        or bool(get_env("PYTEST_RUNNING", False, cast=bool))
    )


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed in {float("inf"), float("-inf")}:
        return None
    return parsed


def _as_int(value: Any) -> int | None:
    parsed = _as_float(value)
    if parsed is None:
        return None
    try:
        return int(parsed)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def _is_non_blocking_rejection_gate(gate_name: str) -> bool:
    token = str(gate_name or "").strip().upper()
    if not token:
        return False
    if token in _NON_BLOCKING_REJECTION_GATES:
        return True
    return any(token.startswith(prefix) for prefix in _NON_BLOCKING_REJECTION_PREFIXES)


def _confidence_z_from_level(level: float | None) -> float | None:
    """Approximate z-score for common one-sided confidence levels."""

    if level is None:
        return None
    if not math.isfinite(float(level)):
        return None
    clipped = max(0.0, min(float(level), 0.9999))
    if clipped <= 0.0:
        return 0.0
    anchors = (
        (0.80, 1.2816),
        (0.85, 1.4395),
        (0.90, 1.6449),
        (0.95, 1.9600),
        (0.975, 2.2414),
        (0.99, 2.5758),
    )
    _, best_z = anchors[0]
    best_distance = abs(clipped - float(anchors[0][0]))
    for level_anchor, z_anchor in anchors[1:]:
        distance = abs(clipped - float(level_anchor))
        if distance < best_distance:
            best_z = z_anchor
            best_distance = distance
    if clipped >= 0.995:
        return 2.807
    if clipped <= 0.55:
        return 0.126
    return float(best_z)


def _wilson_lower_bound(successes: int, trials: int, z_score: float) -> float | None:
    """Return Wilson-score lower bound for a Bernoulli proportion."""

    if trials <= 0:
        return None
    z = float(max(z_score, 0.0))
    if z <= 0.0:
        return None
    s = max(0, min(int(successes), int(trials)))
    n = float(trials)
    p_hat = float(s) / n
    z_sq = z * z
    denom = 1.0 + (z_sq / n)
    center = p_hat + (z_sq / (2.0 * n))
    spread = z * math.sqrt((p_hat * (1.0 - p_hat) + (z_sq / (4.0 * n))) / n)
    lower = (center - spread) / denom
    return max(0.0, min(1.0, float(lower)))


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return linear-interpolated percentile for finite numeric values."""

    ordered = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    )
    if not ordered:
        return None
    q = max(0.0, min(1.0, float(quantile)))
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * float(len(ordered) - 1)
    lower_idx = int(math.floor(position))
    upper_idx = int(math.ceil(position))
    lower_value = float(ordered[lower_idx])
    upper_value = float(ordered[upper_idx])
    if lower_idx == upper_idx:
        return lower_value
    weight = position - float(lower_idx)
    return float(lower_value + ((upper_value - lower_value) * weight))


def _env_text(name: str, default: str) -> str:
    value = str(get_env(name, default, cast=str) or "").strip()
    return value or default


def _normalise_cli_path(value: str | None) -> str | None:
    text = str(value or "").strip()
    return text or None


@lru_cache(maxsize=1)
def _runtime_fee_bps_fallback() -> float:
    """Resolve fee-bps fallback used when fee fields are unavailable."""

    for env_name, default in (
        ("AI_TRADING_RUNTIME_PERF_FEE_BPS_FALLBACK", None),
        ("AI_TRADING_ESTIMATED_FEE_BPS", None),
        ("AI_TRADING_POLICY_FEE_BPS", 0.0),
    ):
        value = _as_float(get_env(env_name, default, cast=float))
        if value is not None and value > 0.0:
            return float(value)
    return 0.0


def _expected_edge_clip_config() -> dict[str, float]:
    """Resolve expected-edge clipping controls for execution-vs-alpha attribution."""

    lower_q = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_CLIP_LOWER_Q",
            0.05,
            cast=float,
        )
    )
    if lower_q is None:
        lower_q = 0.05
    lower_q = max(0.0, min(float(lower_q), 0.49))

    upper_q = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_CLIP_UPPER_Q",
            0.95,
            cast=float,
        )
    )
    if upper_q is None:
        upper_q = 0.95
    upper_q = max(float(lower_q) + 0.01, min(float(upper_q), 1.0))

    min_samples = _as_int(
        get_env(
            "AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_CLIP_MIN_SAMPLES",
            8,
            cast=int,
        )
    )
    if min_samples is None:
        min_samples = 8
    min_samples = max(3, min(int(min_samples), 1000))

    abs_cap_bps = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_ABS_CAP_BPS",
            250.0,
            cast=float,
        )
    )
    if abs_cap_bps is None:
        abs_cap_bps = 250.0
    abs_cap_bps = max(5.0, min(float(abs_cap_bps), 10_000.0))

    return {
        "lower_q": float(lower_q),
        "upper_q": float(upper_q),
        "min_samples": float(min_samples),
        "abs_cap_bps": float(abs_cap_bps),
    }


def resolve_runtime_report_paths(
    *,
    trade_history_path: str | None = None,
    gate_summary_path: str | None = None,
    gate_log_path: str | None = None,
    tca_path: str | None = None,
    fill_events_path: str | None = None,
    edge_realism_state_path: str | None = None,
    policy_ablation_state_path: str | None = None,
    policy_runtime_toggles_path: str | None = None,
    uncertainty_capital_state_path: str | None = None,
    counterfactual_state_path: str | None = None,
) -> dict[str, Path | None]:
    """Resolve runtime report paths with env/runtime-root parity."""

    default_trade_history = _env_text(
        "AI_TRADING_TRADE_HISTORY_PATH",
        _DEFAULT_TRADE_HISTORY_PATH,
    )
    configured_trade_history = _env_text(
        "AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH",
        default_trade_history,
    )
    configured_gate_summary = _env_text(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        _DEFAULT_GATE_SUMMARY_PATH,
    )
    configured_gate_log = str(
        get_env("AI_TRADING_RUNTIME_PERF_GATE_LOG_PATH", "", cast=str) or ""
    ).strip()
    configured_tca = _env_text(
        "AI_TRADING_RUNTIME_PERF_TCA_PATH",
        _env_text("AI_TRADING_TCA_PATH", _DEFAULT_TCA_PATH),
    )
    configured_fill_events = _env_text(
        "AI_TRADING_RUNTIME_PERF_FILL_EVENTS_PATH",
        _env_text("AI_TRADING_FILL_EVENTS_PATH", _DEFAULT_FILL_EVENTS_PATH),
    )
    configured_edge_realism_state = _env_text(
        "AI_TRADING_RUNTIME_PERF_EDGE_REALISM_STATE_PATH",
        _env_text(
            "AI_TRADING_EDGE_REALISM_STATE_PATH",
            _DEFAULT_EDGE_REALISM_STATE_PATH,
        ),
    )
    configured_policy_ablation_state = _env_text(
        "AI_TRADING_RUNTIME_PERF_POLICY_ABLATION_STATE_PATH",
        _env_text(
            "AI_TRADING_POLICY_ABLATION_STATE_PATH",
            _DEFAULT_POLICY_ABLATION_STATE_PATH,
        ),
    )
    configured_policy_runtime_toggles = _env_text(
        "AI_TRADING_RUNTIME_PERF_POLICY_RUNTIME_TOGGLES_PATH",
        _env_text(
            "AI_TRADING_POLICY_RUNTIME_TOGGLES_PATH",
            _DEFAULT_POLICY_RUNTIME_TOGGLES_PATH,
        ),
    )
    configured_uncertainty_capital_state = _env_text(
        "AI_TRADING_RUNTIME_PERF_UNCERTAINTY_CAPITAL_STATE_PATH",
        _env_text(
            "AI_TRADING_UNCERTAINTY_CAPITAL_STATE_PATH",
            _DEFAULT_UNCERTAINTY_CAPITAL_STATE_PATH,
        ),
    )
    configured_counterfactual_state = _env_text(
        "AI_TRADING_RUNTIME_PERF_COUNTERFACTUAL_STATE_PATH",
        _env_text(
            "AI_TRADING_COUNTERFACTUAL_STATE_PATH",
            _DEFAULT_COUNTERFACTUAL_STATE_PATH,
        ),
    )

    trade_history_raw = (
        _normalise_cli_path(trade_history_path)
        or configured_trade_history
        or default_trade_history
    )
    gate_summary_raw = (
        _normalise_cli_path(gate_summary_path)
        or configured_gate_summary
        or _DEFAULT_GATE_SUMMARY_PATH
    )
    gate_log_raw = _normalise_cli_path(gate_log_path)
    if gate_log_raw is None:
        gate_log_raw = configured_gate_log or ""
    tca_raw = _normalise_cli_path(tca_path)
    if tca_raw is None:
        tca_raw = configured_tca
    fill_events_raw = _normalise_cli_path(fill_events_path)
    if fill_events_raw is None:
        fill_events_raw = configured_fill_events
    edge_realism_state_raw = _normalise_cli_path(edge_realism_state_path)
    if edge_realism_state_raw is None:
        edge_realism_state_raw = configured_edge_realism_state
    policy_ablation_state_raw = _normalise_cli_path(policy_ablation_state_path)
    if policy_ablation_state_raw is None:
        policy_ablation_state_raw = configured_policy_ablation_state
    policy_runtime_toggles_raw = _normalise_cli_path(policy_runtime_toggles_path)
    if policy_runtime_toggles_raw is None:
        policy_runtime_toggles_raw = configured_policy_runtime_toggles
    uncertainty_capital_state_raw = _normalise_cli_path(
        uncertainty_capital_state_path
    )
    if uncertainty_capital_state_raw is None:
        uncertainty_capital_state_raw = configured_uncertainty_capital_state
    counterfactual_state_raw = _normalise_cli_path(counterfactual_state_path)
    if counterfactual_state_raw is None:
        counterfactual_state_raw = configured_counterfactual_state

    resolved_gate_log: Path | None = None
    if gate_log_raw:
        resolved_gate_log = resolve_runtime_artifact_path(
            gate_log_raw,
            default_relative=_DEFAULT_GATE_LOG_PATH,
        )
    resolved_tca: Path | None = None
    if tca_raw:
        resolved_tca = resolve_runtime_artifact_path(
            tca_raw,
            default_relative=_DEFAULT_TCA_PATH,
        )
    resolved_fill_events: Path | None = None
    if fill_events_raw:
        resolved_fill_events = resolve_runtime_artifact_path(
            fill_events_raw,
            default_relative=_DEFAULT_FILL_EVENTS_PATH,
        )
    resolved_edge_realism_state: Path | None = None
    if edge_realism_state_raw:
        resolved_edge_realism_state = resolve_runtime_artifact_path(
            edge_realism_state_raw,
            default_relative=_DEFAULT_EDGE_REALISM_STATE_PATH,
        )
    resolved_policy_ablation_state: Path | None = None
    if policy_ablation_state_raw:
        resolved_policy_ablation_state = resolve_runtime_artifact_path(
            policy_ablation_state_raw,
            default_relative=_DEFAULT_POLICY_ABLATION_STATE_PATH,
        )
    resolved_policy_runtime_toggles: Path | None = None
    if policy_runtime_toggles_raw:
        resolved_policy_runtime_toggles = resolve_runtime_artifact_path(
            policy_runtime_toggles_raw,
            default_relative=_DEFAULT_POLICY_RUNTIME_TOGGLES_PATH,
        )
    resolved_uncertainty_capital_state: Path | None = None
    if uncertainty_capital_state_raw:
        resolved_uncertainty_capital_state = resolve_runtime_artifact_path(
            uncertainty_capital_state_raw,
            default_relative=_DEFAULT_UNCERTAINTY_CAPITAL_STATE_PATH,
        )
    resolved_counterfactual_state: Path | None = None
    if counterfactual_state_raw:
        resolved_counterfactual_state = resolve_runtime_artifact_path(
            counterfactual_state_raw,
            default_relative=_DEFAULT_COUNTERFACTUAL_STATE_PATH,
        )

    return {
        "trade_history": resolve_runtime_artifact_path(
            trade_history_raw,
            default_relative=default_trade_history,
        ),
        "gate_summary": resolve_runtime_artifact_path(
            gate_summary_raw,
            default_relative=_DEFAULT_GATE_SUMMARY_PATH,
        ),
        "gate_log": resolved_gate_log,
        "tca": resolved_tca,
        "fill_events": resolved_fill_events,
        "edge_realism_state": resolved_edge_realism_state,
        "policy_ablation_state": resolved_policy_ablation_state,
        "policy_runtime_toggles": resolved_policy_runtime_toggles,
        "uncertainty_capital_state": resolved_uncertainty_capital_state,
        "counterfactual_state": resolved_counterfactual_state,
    }


def resolve_runtime_gonogo_thresholds() -> dict[str, Any]:
    """Resolve go/no-go defaults from runtime env with execution-prefix precedence."""

    min_closed_trades = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_CLOSED_TRADES",
            None,
            cast=int,
        )
    )
    if min_closed_trades is None:
        min_closed_trades = _as_int(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_CLOSED_TRADES", 50, cast=int)
        )
    min_profit_factor = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_PROFIT_FACTOR",
            None,
            cast=float,
        )
    )
    if min_profit_factor is None:
        min_profit_factor = _as_float(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_PROFIT_FACTOR", 1.0, cast=float)
        )
    profit_factor_min_losses = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_PROFIT_FACTOR_MIN_LOSSES",
            None,
            cast=int,
        )
    )
    if profit_factor_min_losses is None:
        profit_factor_min_losses = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_PROFIT_FACTOR_MIN_LOSSES",
                0,
                cast=int,
            )
        )
    profit_factor_min_gross_loss_pnl = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_PROFIT_FACTOR_MIN_GROSS_LOSS_PNL",
            None,
            cast=float,
        )
    )
    if profit_factor_min_gross_loss_pnl is None:
        profit_factor_min_gross_loss_pnl = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_PROFIT_FACTOR_MIN_GROSS_LOSS_PNL",
                0.0,
                cast=float,
            )
        )
    min_win_rate = _as_float(
        get_env("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE", None, cast=float)
    )
    if min_win_rate is None:
        min_win_rate = _as_float(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_WIN_RATE", 0.52, cast=float)
        )
    min_win_rate_confidence_floor = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE_CONFIDENCE_FLOOR",
            None,
            cast=float,
        )
    )
    if min_win_rate_confidence_floor is None:
        min_win_rate_confidence_floor = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_WIN_RATE_CONFIDENCE_FLOOR",
                0.0,
                cast=float,
            )
        )
    win_rate_confidence_z = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_Z",
            None,
            cast=float,
        )
    )
    if win_rate_confidence_z is None:
        win_rate_confidence_z = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_Z",
                0.0,
                cast=float,
            )
        )
    win_rate_confidence_level = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_LEVEL",
            None,
            cast=float,
        )
    )
    if win_rate_confidence_level is None:
        win_rate_confidence_level = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_LEVEL",
                0.0,
                cast=float,
            )
        )
    win_rate_confidence_min_trades = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_MIN_TRADES",
            None,
            cast=int,
        )
    )
    if win_rate_confidence_min_trades is None:
        win_rate_confidence_min_trades = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_WIN_RATE_CONFIDENCE_MIN_TRADES",
                0,
                cast=int,
            )
        )
    min_net_pnl = _as_float(
        get_env("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_NET_PNL", None, cast=float)
    )
    if min_net_pnl is None:
        min_net_pnl = _as_float(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_NET_PNL", 0.0, cast=float)
        )
    min_acceptance_rate = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE",
            None,
            cast=float,
        )
    )
    if min_acceptance_rate is None:
        min_acceptance_rate = _as_float(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE", 0.02, cast=float)
        )
    min_expected_net_edge_bps = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EXPECTED_NET_EDGE_BPS",
            None,
            cast=float,
        )
    )
    if min_expected_net_edge_bps is None:
        min_expected_net_edge_bps = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_EXPECTED_NET_EDGE_BPS",
                -50.0,
                cast=float,
            )
        )
    lookback_days = _as_int(
        get_env("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOOKBACK_DAYS", None, cast=int)
    )
    if lookback_days is None:
        lookback_days = _as_int(
            get_env("AI_TRADING_RUNTIME_GONOGO_LOOKBACK_DAYS", 5, cast=int)
        )
    min_used_days = _as_int(
        get_env("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_USED_DAYS", None, cast=int)
    )
    if min_used_days is None:
        min_used_days = _as_int(
            get_env("AI_TRADING_RUNTIME_GONOGO_MIN_USED_DAYS", 4, cast=int)
        )
    require_pnl_available = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE",
        None,
        cast=bool,
    )
    if require_pnl_available is None:
        require_pnl_available = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE",
                True,
                cast=bool,
            )
        )
    require_profit_factor_gate = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PROFIT_FACTOR_GATE",
        None,
        cast=bool,
    )
    if require_profit_factor_gate is None:
        require_profit_factor_gate = get_env(
            "AI_TRADING_RUNTIME_GONOGO_REQUIRE_PROFIT_FACTOR_GATE",
            False,
            cast=bool,
        )
    require_profit_factor_gate = bool(require_profit_factor_gate)
    require_gate_valid = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_GATE_VALID",
        None,
        cast=bool,
    )
    if require_gate_valid is None:
        require_gate_valid = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_GATE_VALID",
                True,
                cast=bool,
            )
        )
    trade_fill_source = str(
        (
            get_env(
                "AI_TRADING_EXECUTION_RUNTIME_GONOGO_TRADE_FILL_SOURCE",
                None,
                cast=str,
            )
            or get_env(
                "AI_TRADING_RUNTIME_GONOGO_TRADE_FILL_SOURCE",
                "auto_live",
                cast=str,
            )
            or "auto_live"
        )
    ).strip() or "auto_live"
    auto_live_min_closed_trades = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AUTO_LIVE_MIN_CLOSED_TRADES",
            None,
            cast=int,
        )
    )
    if auto_live_min_closed_trades is None:
        auto_live_min_closed_trades = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_AUTO_LIVE_MIN_CLOSED_TRADES",
                None,
                cast=int,
            )
        )
    auto_live_min_used_days = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AUTO_LIVE_MIN_USED_DAYS",
            None,
            cast=int,
        )
    )
    if auto_live_min_used_days is None:
        auto_live_min_used_days = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_AUTO_LIVE_MIN_USED_DAYS",
                None,
                cast=int,
            )
        )
    auto_live_min_available_days = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AUTO_LIVE_MIN_AVAILABLE_DAYS",
            None,
            cast=int,
        )
    )
    if auto_live_min_available_days is None:
        auto_live_min_available_days = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_AUTO_LIVE_MIN_AVAILABLE_DAYS",
                None,
                cast=int,
            )
        )
    auto_live_fail_closed = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AUTO_LIVE_FAIL_CLOSED",
        None,
        cast=bool,
    )
    if auto_live_fail_closed is None:
        auto_live_fail_closed = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_AUTO_LIVE_FAIL_CLOSED",
                True,
                cast=bool,
            )
        )
    exclude_reconcile_backfill_from_metrics = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_EXCLUDE_RECONCILE_BACKFILL_FROM_METRICS",
        None,
        cast=bool,
    )
    if exclude_reconcile_backfill_from_metrics is None:
        exclude_reconcile_backfill_from_metrics = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_EXCLUDE_RECONCILE_BACKFILL_FROM_METRICS",
                True,
                cast=bool,
            )
        )
    require_open_position_reconciliation = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION",
        None,
        cast=bool,
    )
    if require_open_position_reconciliation is None:
        require_open_position_reconciliation = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION",
                True,
                cast=bool,
            )
        )
    max_open_position_delta_ratio = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OPEN_POSITION_DELTA_RATIO",
            None,
            cast=float,
        )
    )
    if max_open_position_delta_ratio is None:
        max_open_position_delta_ratio = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OPEN_POSITION_DELTA_RATIO",
                0.2,
                cast=float,
            )
        )
    max_open_position_mismatch_count = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OPEN_POSITION_MISMATCH_COUNT",
            None,
            cast=int,
        )
    )
    if max_open_position_mismatch_count is None:
        max_open_position_mismatch_count = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OPEN_POSITION_MISMATCH_COUNT",
                25,
                cast=int,
            )
        )
    max_open_position_abs_delta_qty = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OPEN_POSITION_ABS_DELTA_QTY",
            None,
            cast=float,
        )
    )
    if max_open_position_abs_delta_qty is None:
        max_open_position_abs_delta_qty = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OPEN_POSITION_ABS_DELTA_QTY",
                50.0,
                cast=float,
            )
        )
    max_open_position_delta_ratio_hard = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OPEN_POSITION_DELTA_RATIO_HARD",
            None,
            cast=float,
        )
    )
    if max_open_position_delta_ratio_hard is None:
        max_open_position_delta_ratio_hard = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OPEN_POSITION_DELTA_RATIO_HARD",
                None,
                cast=float,
            )
        )
    if max_open_position_delta_ratio_hard is None:
        ratio_soft_default = float(
            max(
                0.0,
                max_open_position_delta_ratio
                if max_open_position_delta_ratio is not None
                else 0.2,
            )
        )
        max_open_position_delta_ratio_hard = max(
            0.5,
            ratio_soft_default * 1.5,
        )
    max_slippage_drag_bps = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_SLIPPAGE_DRAG_BPS",
            None,
            cast=float,
        )
    )
    if max_slippage_drag_bps is None:
        max_slippage_drag_bps = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_SLIPPAGE_DRAG_BPS",
                18.0,
                cast=float,
            )
        )
    min_execution_capture_ratio = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EXECUTION_CAPTURE_RATIO",
            None,
            cast=float,
        )
    )
    if min_execution_capture_ratio is None:
        min_execution_capture_ratio = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_EXECUTION_CAPTURE_RATIO",
                0.08,
                cast=float,
            )
        )
    require_oms_invariants = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OMS_INVARIANTS",
        None,
        cast=bool,
    )
    if require_oms_invariants is None:
        require_oms_invariants = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_OMS_INVARIANTS",
                _default_fail_closed_outside_tests(),
                cast=bool,
            )
        )
    max_oms_invariant_violations = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OMS_INVARIANT_VIOLATIONS",
            None,
            cast=int,
        )
    )
    if max_oms_invariant_violations is None:
        max_oms_invariant_violations = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OMS_INVARIANT_VIOLATIONS",
                0,
                cast=int,
            )
        )
    require_oms_lifecycle_parity = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OMS_LIFECYCLE_PARITY",
        None,
        cast=bool,
    )
    if require_oms_lifecycle_parity is None:
        require_oms_lifecycle_parity = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_OMS_LIFECYCLE_PARITY",
                _default_fail_closed_outside_tests(),
                cast=bool,
            )
        )
    max_oms_lifecycle_parity_violations = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_OMS_LIFECYCLE_PARITY_VIOLATIONS",
            None,
            cast=int,
        )
    )
    if max_oms_lifecycle_parity_violations is None:
        max_oms_lifecycle_parity_violations = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_OMS_LIFECYCLE_PARITY_VIOLATIONS",
                0,
                cast=int,
            )
        )
    require_oms_event_tca = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OMS_EVENT_TCA",
        None,
        cast=bool,
    )
    if require_oms_event_tca is None:
        require_oms_event_tca = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_OMS_EVENT_TCA",
                False,
                cast=bool,
            )
        )
    min_event_tca_filled_events = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EVENT_TCA_FILLED_EVENTS",
            None,
            cast=int,
        )
    )
    if min_event_tca_filled_events is None:
        min_event_tca_filled_events = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_EVENT_TCA_FILLED_EVENTS",
                25,
                cast=int,
            )
        )
    require_replay_live_parity_gate = get_env(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE",
        None,
        cast=bool,
    )
    if require_replay_live_parity_gate is None:
        require_replay_live_parity_gate = bool(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_REQUIRE_REPLAY_LIVE_PARITY_GATE",
                _default_fail_closed_outside_tests(),
                cast=bool,
            )
        )
    max_event_tca_submit_reject_rate_pct = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_EVENT_TCA_SUBMIT_REJECT_RATE_PCT",
            None,
            cast=float,
        )
    )
    if max_event_tca_submit_reject_rate_pct is None:
        max_event_tca_submit_reject_rate_pct = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_EVENT_TCA_SUBMIT_REJECT_RATE_PCT",
                5.0,
                cast=float,
            )
        )
    max_event_tca_p90_slippage_bps = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_EVENT_TCA_P90_SLIPPAGE_BPS",
            None,
            cast=float,
        )
    )
    if max_event_tca_p90_slippage_bps is None:
        max_event_tca_p90_slippage_bps = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_EVENT_TCA_P90_SLIPPAGE_BPS",
                25.0,
                cast=float,
            )
        )
    min_event_tca_parent_summary_events = _as_int(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EVENT_TCA_PARENT_SUMMARY_EVENTS",
            None,
            cast=int,
        )
    )
    if min_event_tca_parent_summary_events is None:
        min_event_tca_parent_summary_events = _as_int(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_EVENT_TCA_PARENT_SUMMARY_EVENTS",
                0,
                cast=int,
            )
        )
    max_event_tca_parent_retry_per_order = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_RETRY_PER_ORDER",
            None,
            cast=float,
        )
    )
    if max_event_tca_parent_retry_per_order is None:
        max_event_tca_parent_retry_per_order = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_RETRY_PER_ORDER",
                3.0,
                cast=float,
            )
        )
    max_event_tca_parent_failed_slices_per_order = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_FAILED_SLICES_PER_ORDER",
            None,
            cast=float,
        )
    )
    if max_event_tca_parent_failed_slices_per_order is None:
        max_event_tca_parent_failed_slices_per_order = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_FAILED_SLICES_PER_ORDER",
                1.0,
                cast=float,
            )
        )
    min_event_tca_parent_avg_success_ratio = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EVENT_TCA_PARENT_AVG_SUCCESS_RATIO",
            None,
            cast=float,
        )
    )
    if min_event_tca_parent_avg_success_ratio is None:
        min_event_tca_parent_avg_success_ratio = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MIN_EVENT_TCA_PARENT_AVG_SUCCESS_RATIO",
                0.7,
                cast=float,
            )
        )
    max_event_tca_parent_avg_arrival_slippage_bps = _as_float(
        get_env(
            "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_AVG_ARRIVAL_SLIPPAGE_BPS",
            None,
            cast=float,
        )
    )
    if max_event_tca_parent_avg_arrival_slippage_bps is None:
        max_event_tca_parent_avg_arrival_slippage_bps = _as_float(
            get_env(
                "AI_TRADING_RUNTIME_GONOGO_MAX_EVENT_TCA_PARENT_AVG_ARRIVAL_SLIPPAGE_BPS",
                25.0,
                cast=float,
            )
        )
    return {
        "min_closed_trades": int(max(0, min_closed_trades or 50)),
        "min_profit_factor": float(min_profit_factor if min_profit_factor is not None else 1.0),
        "profit_factor_min_losses": int(max(0, profit_factor_min_losses or 0)),
        "profit_factor_min_gross_loss_pnl": float(
            max(0.0, profit_factor_min_gross_loss_pnl or 0.0)
        ),
        "min_win_rate": float(max(0.0, min(1.0, min_win_rate if min_win_rate is not None else 0.52))),
        "min_win_rate_confidence_floor": float(
            max(
                0.0,
                min(
                    1.0,
                    (
                        min_win_rate_confidence_floor
                        if min_win_rate_confidence_floor is not None
                        else 0.0
                    ),
                ),
            )
        ),
        "win_rate_confidence_z": float(
            max(0.0, win_rate_confidence_z if win_rate_confidence_z is not None else 0.0)
        ),
        "win_rate_confidence_level": float(
            max(
                0.0,
                min(
                    1.0,
                    win_rate_confidence_level if win_rate_confidence_level is not None else 0.0,
                ),
            )
        ),
        "win_rate_confidence_min_trades": int(
            max(0, win_rate_confidence_min_trades if win_rate_confidence_min_trades is not None else 0)
        ),
        "min_net_pnl": float(min_net_pnl if min_net_pnl is not None else 0.0),
        "min_acceptance_rate": float(
            max(0.0, min(1.0, min_acceptance_rate if min_acceptance_rate is not None else 0.02))
        ),
        "min_expected_net_edge_bps": float(
            min_expected_net_edge_bps if min_expected_net_edge_bps is not None else -50.0
        ),
        "min_used_days": int(
            max(0, min_used_days if min_used_days is not None else 4)
        ),
        "lookback_days": int(
            max(0, lookback_days if lookback_days is not None else 5)
        ),
        "trade_fill_source": trade_fill_source,
        "auto_live_min_closed_trades": int(
            max(1, auto_live_min_closed_trades or 150)
        ),
        "auto_live_min_used_days": int(
            max(1, auto_live_min_used_days or min_used_days or 4)
        ),
        "auto_live_min_available_days": int(
            max(
                1,
                auto_live_min_available_days
                or auto_live_min_used_days
                or min_used_days
                or 4,
            )
        ),
        "auto_live_fail_closed": bool(auto_live_fail_closed),
        "exclude_reconcile_backfill_from_metrics": bool(
            exclude_reconcile_backfill_from_metrics
        ),
        "require_pnl_available": bool(require_pnl_available),
        "require_profit_factor_gate": bool(require_profit_factor_gate),
        "require_gate_valid": bool(require_gate_valid),
        "require_open_position_reconciliation": bool(require_open_position_reconciliation),
        "max_open_position_delta_ratio": float(
            max(0.0, max_open_position_delta_ratio if max_open_position_delta_ratio is not None else 0.2)
        ),
        "max_open_position_delta_ratio_hard": float(
            max(
                0.0,
                max_open_position_delta_ratio_hard
                if max_open_position_delta_ratio_hard is not None
                else 0.5,
            )
        ),
        "max_open_position_mismatch_count": int(
            max(0, max_open_position_mismatch_count if max_open_position_mismatch_count is not None else 25)
        ),
        "max_open_position_abs_delta_qty": float(
            max(0.0, max_open_position_abs_delta_qty if max_open_position_abs_delta_qty is not None else 50.0)
        ),
        "max_slippage_drag_bps": float(
            max(0.0, max_slippage_drag_bps if max_slippage_drag_bps is not None else 18.0)
        ),
        "min_execution_capture_ratio": float(
            max(
                0.0,
                min(
                    1.0,
                    min_execution_capture_ratio if min_execution_capture_ratio is not None else 0.08,
                ),
            )
        ),
        "require_oms_invariants": bool(require_oms_invariants),
        "max_oms_invariant_violations": int(
            max(
                0,
                (
                    max_oms_invariant_violations
                    if max_oms_invariant_violations is not None
                    else 0
                ),
            )
        ),
        "require_oms_lifecycle_parity": bool(require_oms_lifecycle_parity),
        "max_oms_lifecycle_parity_violations": int(
            max(
                0,
                (
                    max_oms_lifecycle_parity_violations
                    if max_oms_lifecycle_parity_violations is not None
                    else 0
                ),
            )
        ),
        "require_oms_event_tca": bool(require_oms_event_tca),
        "require_replay_live_parity_gate": bool(require_replay_live_parity_gate),
        "min_event_tca_filled_events": int(
            max(
                0,
                (
                    min_event_tca_filled_events
                    if min_event_tca_filled_events is not None
                    else 25
                ),
            )
        ),
        "max_event_tca_submit_reject_rate_pct": float(
            max(
                0.0,
                (
                    max_event_tca_submit_reject_rate_pct
                    if max_event_tca_submit_reject_rate_pct is not None
                    else 5.0
                ),
            )
        ),
        "max_event_tca_p90_slippage_bps": float(
            max(
                0.0,
                (
                    max_event_tca_p90_slippage_bps
                    if max_event_tca_p90_slippage_bps is not None
                    else 25.0
                ),
            )
        ),
        "min_event_tca_parent_summary_events": int(
            max(
                0,
                (
                    min_event_tca_parent_summary_events
                    if min_event_tca_parent_summary_events is not None
                    else 0
                ),
            )
        ),
        "max_event_tca_parent_retry_per_order": float(
            max(
                0.0,
                (
                    max_event_tca_parent_retry_per_order
                    if max_event_tca_parent_retry_per_order is not None
                    else 3.0
                ),
            )
        ),
        "max_event_tca_parent_failed_slices_per_order": float(
            max(
                0.0,
                (
                    max_event_tca_parent_failed_slices_per_order
                    if max_event_tca_parent_failed_slices_per_order is not None
                    else 1.0
                ),
            )
        ),
        "min_event_tca_parent_avg_success_ratio": float(
            max(
                0.0,
                min(
                    1.0,
                    (
                        min_event_tca_parent_avg_success_ratio
                        if min_event_tca_parent_avg_success_ratio is not None
                        else 0.7
                    ),
                ),
            )
        ),
        "max_event_tca_parent_avg_arrival_slippage_bps": float(
            max(
                0.0,
                (
                    max_event_tca_parent_avg_arrival_slippage_bps
                    if max_event_tca_parent_avg_arrival_slippage_bps is not None
                    else 25.0
                ),
            )
        ),
    }


def _broker_open_positions_unavailable(reason: str) -> dict[str, Any]:
    return {
        "broker_open_positions_available": False,
        "broker_account_id": None,
        "broker_positions_observed_at": None,
        "broker_open_position_count": 0,
        "broker_open_positions": {},
        "broker_open_position_snapshots": {},
        "broker_open_positions_error": reason,
    }


def _bounded_runtime_report_call(
    *,
    fn: Any,
    timeout_seconds: float,
) -> tuple[bool, Any]:
    result_queue: Queue[Any] = Queue(maxsize=1)

    def _worker() -> None:
        try:
            result_queue.put(fn())
        except _RUNTIME_REPORT_FALLBACK_EXC as exc:  # pragma: no cover - exercised via result path
            result_queue.put(exc)

    worker = threading.Thread(
        target=_worker,
        name="runtime-report-bounded-call",
        daemon=True,
    )
    worker.start()
    worker.join(float(timeout_seconds))
    if worker.is_alive():
        return False, None
    try:
        return True, result_queue.get_nowait()
    except Empty:
        return True, RuntimeError("runtime_report_bounded_call_no_result")


def _hydrate_runtime_report_broker_credentials() -> None:
    """Hydrate process-local broker credentials for offline report commands."""

    enabled = get_env(
        "AI_TRADING_RUNTIME_PERF_HYDRATE_MANAGED_SECRETS",
        True,
        cast=bool,
        resolve_aliases=False,
    )
    if not bool(enabled):
        return
    # Inside the running bot the credentials were hydrated at startup; fetching
    # them again on every go/no-go evaluation cost about 1.5 s on the order path.
    # Presence only: the values are never read past this check.
    if all(
        str(get_env(key, "", cast=str, resolve_aliases=False) or "").strip()
        for key in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY")
    ):
        return

    from ai_trading.config.managed_secrets import hydrate_managed_secrets

    hydrate_managed_secrets(
        required_keys=(
            "ALPACA_API_KEY",
            "ALPACA_SECRET_KEY",
        )
    )


def _fetch_broker_open_positions_snapshot() -> dict[str, Any]:
    _hydrate_runtime_report_broker_credentials()

    from ai_trading.alpaca_api import _get_rest

    client = _get_rest(bars=False)
    account = client.get_account() if hasattr(client, "get_account") else None
    account_id = str(getattr(account, "id", "") or "")
    positions_raw: Any
    if hasattr(client, "get_all_positions"):
        positions_raw = client.get_all_positions() or []
    elif hasattr(client, "list_positions"):
        positions_raw = client.list_positions() or []
    else:
        return {
            "broker_open_positions_available": False,
            "broker_open_position_count": 0,
            "broker_open_positions": {},
            "broker_open_position_snapshots": {},
            "broker_open_positions_error": "positions_method_unavailable",
        }

    broker_positions: dict[str, float] = {}
    broker_position_snapshots: dict[str, dict[str, Any]] = {}
    for row in positions_raw:
        snapshot = position_snapshot_from_position(row, provider="alpaca")
        if snapshot is None or snapshot.symbol in broker_positions:
            raise ValueError("invalid or duplicate broker position")
        broker_positions[snapshot.symbol] = float(snapshot.qty)
        broker_position_snapshots[snapshot.symbol] = snapshot.to_dict()

    broker_positions = dict(sorted(broker_positions.items()))
    broker_position_snapshots = dict(sorted(broker_position_snapshots.items()))
    return {
        "broker_open_positions_available": True,
        "broker_account_id": account_id or None,
        "broker_positions_observed_at": datetime.now(UTC).isoformat(),
        "broker_open_position_count": len(broker_positions),
        "broker_open_positions": broker_positions,
        "broker_open_position_snapshots": broker_position_snapshots,
        "broker_open_positions_error": None,
    }


def _summarize_broker_open_positions() -> dict[str, Any]:
    """Best-effort broker snapshot for current open positions."""

    if is_test_runtime(include_pytest_module=True):
        return _broker_open_positions_unavailable("disabled_in_test_runtime")

    timeout_seconds = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_BROKER_OPEN_POSITIONS_TIMEOUT_SECONDS",
            5.0,
            cast=float,
        )
    )
    if timeout_seconds is None or timeout_seconds <= 0.0:
        timeout_seconds = 5.0

    completed, result = _bounded_runtime_report_call(
        fn=_fetch_broker_open_positions_snapshot,
        timeout_seconds=float(timeout_seconds),
    )
    if not completed:
        return _broker_open_positions_unavailable(
            f"broker_open_positions_timeout_after_{float(timeout_seconds):.3f}s"
        )

    if isinstance(result, Exception):
        return _broker_open_positions_unavailable(str(result))
    return cast(dict[str, Any], result)


def _normalise_iso_date(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        return None


def _select_recent_daily_rows(
    rows: Any,
    *,
    lookback_days: int,
) -> tuple[list[dict[str, Any]], int]:
    if lookback_days <= 0 or not isinstance(rows, list):
        return [], 0
    by_day: dict[str, dict[str, Any]] = {}
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        day = _normalise_iso_date(raw.get("date"))
        if not day:
            continue
        by_day[day] = dict(raw)
    days = sorted(by_day.keys())
    if not days:
        return [], 0
    selected_days = days[-int(lookback_days) :]
    return [by_day[day] for day in selected_days], len(days)


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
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


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_json_lines(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)
    return rows


def _normalise_fill_source(value: Any) -> str:
    token = str(value or "").strip().lower()
    if not token:
        return "unknown"
    if token in {"unknown", "none", "null", "nan"}:
        return "unknown"
    if token in {"live", "reconcile_backfill", "mixed"}:
        return token
    if token in {"broker_reconcile", "reconcile", "backfill"}:
        return "reconcile_backfill"
    if token.startswith("broker_reconcile"):
        return "reconcile_backfill"
    if token in {"live", "initial", "poll", "final", "manual_probe"}:
        return "live"
    if "reconcile" in token:
        return "reconcile_backfill"
    return "live"


def _normalise_token(value: Any, *, default: str = "unknown") -> str:
    token = str(value or "").strip().lower()
    if not token:
        return str(default)
    return token


def _session_bucket_from_timestamp(ts: datetime | None) -> str:
    if ts is None:
        return "unknown"
    local_ts = ts.astimezone(_NY_TZ)
    minutes = int(local_ts.hour * 60 + local_ts.minute)
    market_open = (9 * 60) + 30
    market_close = 16 * 60
    if minutes < market_open or minutes >= market_close:
        return "offhours"
    if minutes < (11 * 60):
        return "opening"
    if minutes >= (15 * 60):
        return "closing"
    return "midday"


def _trade_session_bucket(row: Mapping[str, Any]) -> str:
    explicit = _normalise_token(row.get("session_regime"), default="")
    if explicit:
        return explicit
    exit_ts = _parse_timestamp(row.get("exit_time"))
    entry_ts = _parse_timestamp(row.get("entry_time"))
    return _session_bucket_from_timestamp(exit_ts or entry_ts)


def _trade_regime_bucket(row: Mapping[str, Any]) -> str:
    market = _normalise_token(row.get("market_regime"), default="")
    volatility = _normalise_token(row.get("volatility_regime"), default="")
    if market and volatility:
        return f"{market}:{volatility}"
    if market:
        return market
    if volatility:
        return volatility
    return "unknown"


def _fill_source_priority(value: Any) -> int:
    source = _normalise_fill_source(value)
    if source == "live":
        return 2
    if source == "reconcile_backfill":
        return 1
    return 0


def _normalise_trade_fill_source(value: Any) -> str:
    """Normalize go/no-go fill-source selector tokens."""

    token = str(value or "").strip().lower()
    if token in {"", "all", "any", "*", "overall"}:
        return "all"
    if token in {
        "auto_live",
        "auto-live",
        "live_if_sufficient",
        "live-when-sufficient",
        "prefer_live",
    }:
        return "auto_live"
    if token in {"reconcile", "backfill", "broker_reconcile"}:
        return "reconcile_backfill"
    if token in {"live", "reconcile_backfill", "unknown", "mixed"}:
        return token
    if token in {"initial", "final", "poll", "manual_probe"}:
        return "live"
    return "all"


def _runtime_gonogo_symbol_scope() -> set[str]:
    raw = str(
        get_env(
            "AI_TRADING_RUNTIME_GONOGO_SYMBOLS",
            "",
            cast=str,
            resolve_aliases=False,
        )
        or ""
    ).strip()
    if not raw:
        raw = str(
            get_env(
                "AI_TRADING_CANARY_SYMBOLS",
                "",
                cast=str,
                resolve_aliases=False,
            )
            or ""
        ).strip()
    if not raw or raw.lower() in {"all", "*", "none", "disabled"}:
        return set()
    return {
        token.strip().upper()
        for token in raw.replace(";", ",").split(",")
        if token.strip()
    }


def _filter_rows_by_symbol(
    rows: list[dict[str, Any]],
    symbols: set[str],
) -> list[dict[str, Any]]:
    if not symbols:
        return rows
    return [
        row
        for row in rows
        if str(row.get("symbol") or "").strip().upper() in symbols
    ]


def _evidence_token(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _explicit_evidence_type(row: Mapping[str, Any]) -> str:
    direct = _evidence_token(row.get("evidence_type"))
    if direct:
        return direct
    for container_name in ("evidence", "authority", "metadata"):
        container = row.get(container_name)
        if not isinstance(container, Mapping):
            continue
        nested = _evidence_token(container.get("evidence_type"))
        if nested:
            return nested
    return ""


def _has_realized_pnl(row: Mapping[str, Any]) -> bool:
    return any(
        _as_float(row.get(key)) is not None
        for key in ("pnl", "net_pnl", "realized_pnl", "reward")
    )


def _has_executed_fill_shape(row: dict[str, Any]) -> bool:
    if not str(row.get("symbol") or "").strip():
        return False
    if _normalise_side(row.get("side")) is None:
        return False
    if _resolve_qty(row) is None:
        return False
    if _resolve_price(
        row,
        "entry_price",
        "price",
        "fill_price",
        "filled_avg_price",
        "average_price",
    ) is None:
        return False
    status = _normalise_status_token(row.get("status"))
    if status:
        return status in {"filled", "partially_filled"}
    if any(
        row.get(key) not in (None, "")
        for key in ("fill_id", "trade_id", "execution_id", "filled_at", "executed_at")
    ):
        return True
    if row.get("entry_time") not in (None, ""):
        return True
    if row.get("order_id") not in (None, "") and any(
        row.get(key) not in (None, "") for key in ("timestamp", "ts", "updated_at")
    ):
        return True
    return any(row.get(key) not in (None, "") for key in ("timestamp", "ts"))


def _promotion_evidence_diagnosis(
    row: dict[str, Any],
) -> tuple[bool, str, str]:
    evidence_type = _explicit_evidence_type(row)
    if evidence_type in _PROMOTION_EXCLUDED_EVIDENCE_TYPES:
        return False, "explicit_non_execution_evidence", evidence_type
    has_execution = _has_realized_pnl(row) or _has_executed_fill_shape(row)
    if evidence_type:
        if evidence_type not in _PROMOTION_EXECUTION_EVIDENCE_TYPES:
            return False, "evidence_type_not_allowlisted", evidence_type
        if not has_execution:
            return False, "allowlisted_type_without_execution", evidence_type
        return True, "allowlisted_executed_fill", evidence_type
    if _has_realized_pnl(row):
        return True, "legacy_realized_pnl_row", "legacy_unspecified"
    if _has_executed_fill_shape(row):
        return True, "legacy_fill_event_shape", "legacy_unspecified"
    return False, "missing_executed_fill_evidence", "unspecified"


def _partition_promotion_execution_rows(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    eligible_by_reason: dict[str, int] = defaultdict(int)
    excluded_by_reason: dict[str, int] = defaultdict(int)
    excluded_by_evidence_type: dict[str, int] = defaultdict(int)
    for row in rows:
        allowed, reason, evidence_type = _promotion_evidence_diagnosis(row)
        if allowed:
            eligible.append(row)
            eligible_by_reason[reason] += 1
        else:
            excluded_by_reason[reason] += 1
            excluded_by_evidence_type[evidence_type] += 1
    legacy_count = sum(
        eligible_by_reason.get(reason, 0)
        for reason in ("legacy_realized_pnl_row", "legacy_fill_event_shape")
    )
    return eligible, {
        "policy_version": "executed_fill_positive_allowlist_v1",
        "input_records": int(len(rows)),
        "eligible_records": int(len(eligible)),
        "excluded_records": int(len(rows) - len(eligible)),
        "eligible_by_reason": dict(sorted(eligible_by_reason.items())),
        "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
        "excluded_by_evidence_type": dict(
            sorted(excluded_by_evidence_type.items())
        ),
        "legacy_compatibility_count": int(legacy_count),
    }


def _merge_promotion_evidence_diagnostics(
    *diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "policy_version": "executed_fill_positive_allowlist_v1",
        "input_records": 0,
        "eligible_records": 0,
        "excluded_records": 0,
        "legacy_compatibility_count": 0,
    }
    for key in (
        "input_records",
        "eligible_records",
        "excluded_records",
        "legacy_compatibility_count",
    ):
        merged[key] = sum(max(0, _as_int(item.get(key)) or 0) for item in diagnostics)
    for bucket_name in (
        "eligible_by_reason",
        "excluded_by_reason",
        "excluded_by_evidence_type",
    ):
        bucket: dict[str, int] = defaultdict(int)
        for item in diagnostics:
            values = item.get(bucket_name)
            if not isinstance(values, Mapping):
                continue
            for key, value in values.items():
                bucket[str(key)] += max(0, _as_int(value) or 0)
        merged[bucket_name] = dict(sorted(bucket.items()))
    return merged


def _aggregate_trade_metric_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate closed-trade metrics from daily trade-stat rows."""

    closed_trades = sum(max(0, _as_int(row.get("trades")) or 0) for row in rows)
    wins = sum(max(0, _as_int(row.get("wins")) or 0) for row in rows)
    losses = sum(max(0, _as_int(row.get("losses")) or 0) for row in rows)
    if losses <= 0 and closed_trades >= wins:
        losses = int(closed_trades - wins)
    net_pnl = sum(_as_float(row.get("net_pnl")) or 0.0 for row in rows)
    gross_win_pnl = sum(
        max(0.0, _as_float(row.get("gross_win_pnl")) or 0.0)
        for row in rows
    )
    gross_loss_pnl = sum(
        max(0.0, _as_float(row.get("gross_loss_pnl")) or 0.0)
        for row in rows
    )
    return {
        "closed_trades": int(closed_trades),
        "wins": int(wins),
        "losses": int(losses),
        "gross_loss_pnl": float(gross_loss_pnl),
        "net_pnl": float(net_pnl),
        "win_rate": (wins / closed_trades) if closed_trades > 0 else 0.0,
        "profit_factor": (
            (gross_win_pnl / gross_loss_pnl)
            if gross_loss_pnl > 0
            else None
        ),
    }


def _fold_order_source(
    selected: dict[str, tuple[int, str, str]], line: str
) -> None:
    payload = line.strip()
    if not payload:
        return
    try:
        row = json.loads(payload)
    except json.JSONDecodeError:
        return
    if not isinstance(row, dict):
        return
    order_id = str(row.get("order_id") or "").strip()
    if not order_id:
        return
    ts = str(row.get("ts") or "")
    source = _normalise_fill_source(row.get("source"))
    priority = _fill_source_priority(source)
    previous = selected.get(order_id)
    if (
        previous is None
        or priority > previous[0]
        or (priority == previous[0] and ts >= previous[1])
    ):
        selected[order_id] = (priority, ts, source)


_ORDER_SOURCE_FOLD = IncrementalJsonlFold(_fold_order_source)


def prepare_order_history(path: Path) -> None:
    """Parse the historical ledger without creating a report or decision."""
    _ORDER_SOURCE_FOLD.read(path)


def _build_order_source_lookup(path: Path) -> dict[str, str]:
    return {
        order_id: source
        for order_id, (_priority, _ts, source) in _ORDER_SOURCE_FOLD.read(path).items()
    }


def _assert_trusted_pickle_allowed(path: Path, *, allow_trusted_pickle: bool) -> None:
    if allow_trusted_pickle:
        return
    raise RuntimeError(
        f"Refusing to read pickle trade artifact {path} without explicit trust. "
        "Pass allow_trusted_pickle=True or use --allow-trusted-pickle-read only "
        "for artifacts from a trusted source."
    )


def _load_trade_rows(
    path: Path,
    *,
    allow_trusted_pickle: bool = False,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _load_json_lines(path)
    if suffix == ".json":
        payload = _load_json(path)
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict):
            candidate = payload.get("trades")
            if isinstance(candidate, list):
                return [row for row in candidate if isinstance(row, dict)]
        return []
    try:
        import pandas as pd
    except ImportError:
        return []

    frame = None
    if suffix in {".parquet", ".pq"}:
        try:
            frame = pd.read_parquet(path)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            _assert_trusted_pickle_allowed(
                path,
                allow_trusted_pickle=allow_trusted_pickle,
            )
            try:
                frame = pd.read_pickle(path)
            except AI_TRADING_FALLBACK_EXCEPTIONS:
                frame = None
    elif suffix in {".pkl", ".pickle"}:
        _assert_trusted_pickle_allowed(
            path,
            allow_trusted_pickle=allow_trusted_pickle,
        )
        try:
            frame = pd.read_pickle(path)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            frame = None
    elif suffix == ".csv":
        try:
            frame = pd.read_csv(path)
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            frame = None
    if frame is None:
        return []
    return [row for row in frame.to_dict(orient="records") if isinstance(row, dict)]


def _normalise_side(value: Any) -> str | None:
    side = str(value or "").strip().lower()
    if side in {"buy", "long", "b"}:
        return "buy"
    if side in {"sell", "short", "s"}:
        return "sell"
    return None


def _normalise_status_token(value: Any) -> str:
    token = str(value or "").strip().lower()
    if not token:
        return ""
    token = token.replace("-", "_").replace(" ", "_")
    if "." in token:
        token = token.rsplit(".", 1)[-1]
    if token in {"partial_fill", "partiallyfilled"}:
        return "partially_filled"
    return token


def _resolve_qty(row: dict[str, Any]) -> float | None:
    for key in ("qty", "quantity", "filled_qty"):
        qty = _as_float(row.get(key))
        if qty is not None and qty > 0:
            return qty
    return None


def _resolve_price(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        price = _as_float(row.get(key))
        if price is not None and price > 0:
            return price
    return None


def _resolve_fee_amount_with_source(
    row: dict[str, Any],
    qty: float,
    price: float,
) -> tuple[float, str | None]:
    for key in ("fee_amount", "fee", "fees", "commission", "commission_amount"):
        fee = _as_float(row.get(key))
        if fee is not None:
            return abs(fee), key
    fee_bps = _as_float(row.get("fee_bps"))
    if fee_bps is not None and fee_bps > 0:
        return abs(qty * price * (fee_bps / 10000.0)), "fee_bps"
    fallback_fee_bps = _runtime_fee_bps_fallback()
    if fallback_fee_bps > 0:
        return abs(qty * price * (fallback_fee_bps / 10000.0)), "env_fee_bps_fallback"
    return 0.0, None


def _resolve_fee_amount(row: dict[str, Any], qty: float, price: float) -> float:
    return _resolve_fee_amount_with_source(row, qty, price)[0]


def _resolve_slippage_bps_with_source(
    row: dict[str, Any],
    side: str,
    price: float,
) -> tuple[float, str | None]:
    for key in (
        "slippage_bps",
        "is_bps",
        "implementation_shortfall_bps",
        "spread_paid_bps",
    ):
        slippage_bps = _as_float(row.get(key))
        if slippage_bps is not None:
            return slippage_bps, key

    expected = _resolve_price(row, "expected_price")
    if expected is None or expected <= 0:
        return 0.0, None
    if side == "buy":
        return ((price - expected) / expected) * 10000.0, "expected_price"
    return ((expected - price) / expected) * 10000.0, "expected_price"


def _resolve_slippage_bps(row: dict[str, Any], side: str, price: float) -> float:
    return _resolve_slippage_bps_with_source(row, side, price)[0]


def _resolve_slippage_cost_with_source(
    row: dict[str, Any],
    *,
    qty: float,
    side: str,
    price: float,
) -> tuple[float, str | None]:
    for key in (
        "slippage_cost",
        "slippage",
        "slippage_amount",
        "implementation_shortfall_cost",
    ):
        value = _as_float(row.get(key))
        if value is not None:
            return abs(value), key
    slippage_bps, source = _resolve_slippage_bps_with_source(row, side, price)
    if source is None:
        return 0.0, None
    return abs(qty * price * (slippage_bps / 10000.0)), source


@dataclass
class _FillEvent:
    symbol: str
    side: str
    qty: float
    price: float
    timestamp: datetime | None
    strategy: str
    signal_tags: str
    fee_per_share: float
    slippage_per_share: float
    order_id: str | None
    fill_source: str
    session_regime: str
    market_regime: str
    volatility_regime: str
    venue: str | None
    correlation_id: str | None
    reservation_root: str | None


@dataclass
class _OpenLot:
    side: str
    qty: float
    price: float
    timestamp: datetime | None
    strategy: str
    signal_tags: str
    fee_per_share: float
    slippage_per_share: float
    fill_source: str
    session_regime: str
    market_regime: str
    volatility_regime: str
    venue: str | None
    correlation_id: str | None
    reservation_root: str | None


@dataclass
class _TCALegEvent:
    symbol: str
    side: str
    qty: float
    price: float
    timestamp: datetime
    fee_cost: float
    fee_evidence: str
    slippage_cost: float


def _as_fill_event(
    row: dict[str, Any],
    *,
    order_source_lookup: Mapping[str, str] | None = None,
) -> _FillEvent | None:
    symbol = str(row.get("symbol", "") or "").strip().upper()
    if not symbol:
        return None
    side = _normalise_side(row.get("side"))
    if side is None:
        return None
    qty = _resolve_qty(row)
    price = _resolve_price(
        row,
        "entry_price",
        "price",
        "fill_price",
        "filled_avg_price",
        "average_price",
    )
    if qty is None or price is None:
        return None
    order_id_raw = row.get("order_id")
    order_id = None if order_id_raw in (None, "") else str(order_id_raw)
    source_hint = _normalise_fill_source(row.get("source"))
    if order_id and order_source_lookup:
        lookup_source = _normalise_fill_source(order_source_lookup.get(order_id))
        if _fill_source_priority(lookup_source) > _fill_source_priority(source_hint):
            source_hint = lookup_source
    fill_source = _normalise_fill_source(source_hint)
    correlation_id = str(row.get("position_entry_correlation_id") or row.get("correlation_id") or "").strip() or None
    reservation_root = str(row.get("paper_sampling_reservation_root") or row.get("root_client_order_id") or "").strip() or None
    fee_amount = _resolve_fee_amount(row, qty, price)
    slippage_bps = _resolve_slippage_bps(row, side, price)
    return _FillEvent(
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        timestamp=_parse_timestamp(
            row.get("entry_time")
            or row.get("timestamp")
            or row.get("filled_at")
            or row.get("executed_at")
            or row.get("updated_at")
            or row.get("ts")
        ),
        strategy=str(row.get("strategy", "") or row.get("strategy_id", "") or ""),
        signal_tags=str(row.get("signal_tags", "") or ""),
        fee_per_share=(fee_amount / qty) if qty > 0 else 0.0,
        slippage_per_share=price * (slippage_bps / 10000.0),
        order_id=order_id,
        fill_source=fill_source,
        session_regime=_normalise_token(row.get("session_regime"), default="unknown"),
        market_regime=_normalise_token(row.get("market_regime"), default="unknown"),
        volatility_regime=_normalise_token(
            row.get("volatility_regime"),
            default="unknown",
        ),
        venue=(
            str(row.get("venue") or "").strip().upper() or None
            if row.get("venue") not in (None, "")
            else None
        ),
        correlation_id=correlation_id,
        reservation_root=reservation_root,
    )


def _extract_fill_events(
    records: list[dict[str, Any]],
    *,
    order_source_lookup: Mapping[str, str] | None = None,
) -> list[_FillEvent]:
    events: list[tuple[datetime, int, _FillEvent]] = []
    for index, row in enumerate(records):
        event = _as_fill_event(row, order_source_lookup=order_source_lookup)
        if event is None:
            continue
        event_ts = event.timestamp or datetime.max.replace(tzinfo=UTC)
        events.append((event_ts, index, event))
    events.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in events]


def _closed_trade_record(
    *,
    symbol: str,
    side: str,
    qty: float,
    entry_price: float,
    exit_price: float,
    entry_time: datetime | None,
    exit_time: datetime | None,
    strategy: str,
    signal_tags: str,
    gross_pnl: float,
    fee_cost: float,
    slippage_cost: float,
    fill_source: str | None = None,
    session_regime: str | None = None,
    market_regime: str | None = None,
    volatility_regime: str | None = None,
    venue: str | None = None,
) -> dict[str, Any]:
    entry_notional = abs(entry_price * qty)
    net_pnl = gross_pnl - fee_cost - slippage_cost
    net_edge_bps = (net_pnl / entry_notional * 10000.0) if entry_notional > 0 else None
    holding_seconds = None
    if entry_time is not None and exit_time is not None:
        holding_seconds = max(0.0, (exit_time - entry_time).total_seconds())
    return {
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "entry_time": entry_time.isoformat() if entry_time is not None else None,
        "exit_time": exit_time.isoformat() if exit_time is not None else None,
        "strategy": strategy,
        "signal_tags": signal_tags,
        "entry_notional": entry_notional,
        "gross_pnl": gross_pnl,
        "fee_cost": fee_cost,
        "slippage_cost": slippage_cost,
        "net_pnl": net_pnl,
        "net_edge_bps": net_edge_bps,
        "holding_seconds": holding_seconds,
        "fill_source": _normalise_fill_source(fill_source),
        "session_regime": _normalise_token(session_regime, default="unknown"),
        "market_regime": _normalise_token(market_regime, default="unknown"),
        "volatility_regime": _normalise_token(
            volatility_regime,
            default="unknown",
        ),
        "venue": (
            str(venue).strip().upper()
            if venue not in (None, "")
            else None
        ),
    }


def _direct_closed_trades(
    records: list[dict[str, Any]],
    *,
    order_source_lookup: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    for row in records:
        pnl = None
        for key in ("pnl", "net_pnl", "realized_pnl", "reward"):
            pnl = _as_float(row.get(key))
            if pnl is not None:
                break
        if pnl is None:
            continue
        side = _normalise_side(row.get("side"))
        if side is None:
            side = "buy"
        qty = _resolve_qty(row) or 1.0
        entry_price = _resolve_price(row, "entry_price", "price")
        exit_price = _resolve_price(row, "exit_price") or entry_price
        if entry_price is None:
            entry_price = 1.0
        if exit_price is None:
            exit_price = entry_price
        fee_cost, fee_source = _resolve_fee_amount_with_source(row, qty, entry_price)
        slippage_cost, slippage_source = _resolve_slippage_cost_with_source(
            row,
            qty=qty,
            side=side,
            price=entry_price,
        )
        order_id_raw = row.get("order_id")
        order_id = None if order_id_raw in (None, "") else str(order_id_raw)
        source_hint = row.get("source")
        if source_hint in (None, "") and order_id and order_source_lookup:
            source_hint = order_source_lookup.get(order_id)
        trade = _closed_trade_record(
            symbol=str(row.get("symbol", "") or "").strip().upper() or "UNKNOWN",
            side="long" if side == "buy" else "short",
            qty=qty,
            entry_price=entry_price,
            exit_price=exit_price,
            entry_time=_parse_timestamp(row.get("entry_time") or row.get("timestamp")),
            exit_time=_parse_timestamp(row.get("exit_time") or row.get("timestamp")),
            strategy=str(row.get("strategy", "") or ""),
            signal_tags=str(row.get("signal_tags", "") or ""),
            gross_pnl=pnl,
            fee_cost=fee_cost,
            slippage_cost=slippage_cost,
            fill_source=None if source_hint in (None, "") else str(source_hint),
            session_regime=str(row.get("session_regime") or ""),
            market_regime=str(row.get("market_regime") or ""),
            volatility_regime=str(row.get("volatility_regime") or ""),
            venue=(
                str(row.get("venue")).strip().upper()
                if row.get("venue") not in (None, "")
                else None
            ),
        )
        trade["_fee_source"] = fee_source
        trade["_slippage_source"] = slippage_source
        trades.append(trade)
    return trades


def _as_tca_leg_event(row: dict[str, Any]) -> _TCALegEvent | None:
    symbol = str(row.get("symbol", "") or "").strip().upper()
    if not symbol:
        return None
    side = _normalise_side(row.get("side"))
    if side is None:
        return None
    qty = _resolve_qty(row)
    price = _resolve_price(
        row,
        "fill_price",
        "fill_vwap",
        "price",
        "entry_price",
        "submit_price_reference",
    )
    timestamp = _parse_timestamp(
        row.get("first_fill_ts")
        or row.get("filled_at")
        or row.get("executed_at")
        or row.get("ts")
        or row.get("submit_ts")
    )
    if qty is None or price is None or timestamp is None:
        return None
    status = _normalise_status_token(row.get("status"))
    if status in {"rejected", "canceled", "cancelled", "expired", "done_for_day"}:
        return None
    if status and status not in {"filled", "partially_filled"}:
        return None
    fee_cost, fee_source = _resolve_fee_amount_with_source(row, qty, price)
    declared_source = str(row.get("fee_source") or "").strip().lower()
    verified_fee = (
        declared_source in {"broker_payload", "broker_activity"}
        and row.get("fee_basis") == "per_fill_total"
        and row.get("fee_currency") == "USD"
        and fee_source is not None
    )
    if verified_fee:
        fee_evidence = "verified"
    elif fee_source is not None and is_declared_schedule_fee(row):
        # Owner-declared schedule: usable for net-cost reporting, labeled
        # separately, never promoted to broker-verified evidence.
        fee_evidence = FEE_PROVENANCE_DECLARED
    elif fee_source is None or fee_cost == 0.0:
        # TCA generation can write fees=0 when no fee was supplied. That is
        # an unknown fee, not broker evidence of a zero charge.
        fee_evidence = "unknown"
    else:
        fee_evidence = "estimated"
    slippage_cost, _ = _resolve_slippage_cost_with_source(
        row,
        qty=qty,
        side=side,
        price=price,
    )
    return _TCALegEvent(
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        timestamp=timestamp,
        fee_cost=fee_cost,
        fee_evidence=fee_evidence,
        slippage_cost=slippage_cost,
    )


def _pick_tca_event(
    events: list[_TCALegEvent],
    *,
    target_ts: datetime | None,
    qty: float,
    price: float,
    max_delta_seconds: float = 300.0,
) -> _TCALegEvent | None:
    if target_ts is None or not events:
        return None
    best_idx: int | None = None
    best_score: tuple[float, float, float, int] | None = None
    for idx, event in enumerate(events):
        delta = abs((event.timestamp - target_ts).total_seconds())
        if delta > max_delta_seconds:
            continue
        score = (delta, abs(event.qty - qty), abs(event.price - price), idx)
        if best_score is None or score < best_score:
            best_idx = idx
            best_score = score
    if best_idx is None:
        return None
    return events.pop(best_idx)


def _enrich_direct_trades_with_tca_costs(
    direct_trades: list[dict[str, Any]],
    *,
    tca_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    buckets: dict[tuple[str, str], list[_TCALegEvent]] = defaultdict(list)
    for row in tca_records:
        event = _as_tca_leg_event(row)
        if event is None:
            continue
        buckets[(event.symbol, event.side)].append(event)
    for events in buckets.values():
        events.sort(key=lambda item: item.timestamp)

    matched_entry_legs = 0
    matched_exit_legs = 0
    enriched_trades = 0
    trades_with_fee = 0
    trades_with_slippage = 0
    trades_with_unknown_fee = 0
    for trade in direct_trades:
        symbol = str(trade.get("symbol", "") or "").strip().upper()
        side = str(trade.get("side", "") or "").strip().lower()
        if not symbol or side not in {"long", "short"}:
            continue
        qty = abs(float(trade.get("qty", 0.0) or 0.0))
        entry_price = abs(float(trade.get("entry_price", 0.0) or 0.0))
        exit_price = abs(float(trade.get("exit_price", 0.0) or 0.0))
        entry_ts = _parse_timestamp(trade.get("entry_time"))
        exit_ts = _parse_timestamp(trade.get("exit_time"))
        if qty <= 0 or entry_price <= 0:
            continue

        entry_side = "buy" if side == "long" else "sell"
        exit_side = "sell" if entry_side == "buy" else "buy"
        entry_event = _pick_tca_event(
            buckets.get((symbol, entry_side), []),
            target_ts=entry_ts,
            qty=qty,
            price=entry_price,
        )
        exit_event = _pick_tca_event(
            buckets.get((symbol, exit_side), []),
            target_ts=exit_ts,
            qty=qty,
            price=exit_price if exit_price > 0 else entry_price,
        )

        fee_add = 0.0
        slippage_add = 0.0
        if entry_event is not None:
            matched_entry_legs += 1
            scale = min(1.0, qty / entry_event.qty) if entry_event.qty > 0 else 1.0
            fee_add += entry_event.fee_cost * scale
            slippage_add += entry_event.slippage_cost * scale
        if exit_event is not None:
            matched_exit_legs += 1
            scale = min(1.0, qty / exit_event.qty) if exit_event.qty > 0 else 1.0
            fee_add += exit_event.fee_cost * scale
            slippage_add += exit_event.slippage_cost * scale
        if entry_event is None and exit_event is None:
            continue

        fee_events = [event for event in (entry_event, exit_event) if event is not None]
        direct_fee_source = trade.get("_fee_source")
        if len(fee_events) < 2 or any(
            event.fee_evidence == "unknown" for event in fee_events
        ):
            fee_evidence = "unknown"
        elif all(event.fee_evidence == "verified" for event in fee_events):
            fee_evidence = "verified"
        elif all(
            event.fee_evidence in {"verified", FEE_PROVENANCE_DECLARED}
            for event in fee_events
        ):
            fee_evidence = FEE_PROVENANCE_DECLARED
        else:
            fee_evidence = "estimated"

        trade["fee_cost"] = abs(float(trade.get("fee_cost", 0.0) or 0.0)) + abs(fee_add)
        trade["slippage_cost"] = abs(float(trade.get("slippage_cost", 0.0) or 0.0)) + abs(slippage_add)
        trade["_fee_source"] = (
            "tca_matched" if fee_evidence != "unknown" else direct_fee_source
        )
        trade["_fee_evidence"] = fee_evidence
        trade["_slippage_source"] = "tca_matched"
        gross_pnl = float(trade.get("gross_pnl", 0.0) or 0.0)
        net_pnl = gross_pnl - float(trade.get("fee_cost", 0.0) or 0.0) - float(
            trade.get("slippage_cost", 0.0) or 0.0
        )
        trade["net_pnl"] = net_pnl
        entry_notional = abs(float(trade.get("entry_notional", 0.0) or 0.0))
        trade["net_edge_bps"] = (net_pnl / entry_notional * 10000.0) if entry_notional > 0 else None
        enriched_trades += 1
        if fee_evidence == "unknown":
            trades_with_unknown_fee += 1
        if float(trade.get("fee_cost", 0.0) or 0.0) > 0:
            trades_with_fee += 1
        if float(trade.get("slippage_cost", 0.0) or 0.0) > 0:
            trades_with_slippage += 1

    total_events = sum(len(events) for events in buckets.values()) + matched_entry_legs + matched_exit_legs
    return direct_trades, {
        "enabled": True,
        "source": "tca",
        "records": int(len(tca_records)),
        "events_considered": int(total_events),
        "matched_entry_legs": int(matched_entry_legs),
        "matched_exit_legs": int(matched_exit_legs),
        "matched_legs": int(matched_entry_legs + matched_exit_legs),
        "enriched_trades": int(enriched_trades),
        "trades_with_unknown_fee": int(trades_with_unknown_fee),
        "trades_with_nonzero_fee": int(trades_with_fee),
        "trades_with_nonzero_slippage": int(trades_with_slippage),
    }


def _reconstruct_closed_trades(
    events: list[_FillEvent],
) -> tuple[list[dict[str, Any]], dict[str, float], int]:
    lineage_sides: dict[tuple[str, str], set[str]] = defaultdict(set)
    for event in events:
        lineage = event.correlation_id or event.reservation_root
        if lineage:
            lineage_sides[(event.symbol, lineage)].add(event.side)
    linked_lineages = {
        key for key, sides in lineage_sides.items() if "buy" in sides and "sell" in sides
    }
    books: dict[tuple[str, str | None], list[_OpenLot]] = defaultdict(list)
    closed: list[dict[str, Any]] = []
    for event in events:
        remaining = event.qty
        lineage = event.correlation_id or event.reservation_root
        book_key = (
            event.symbol,
            lineage if lineage and (event.symbol, lineage) in linked_lineages else None,
        )
        book = books[book_key]
        while remaining > 0 and book and book[0].side != event.side:
            lot = book[0]
            close_qty = min(remaining, lot.qty)
            if lot.side == "buy" and event.side == "sell":
                gross_pnl = (event.price - lot.price) * close_qty
                trade_side = "long"
            else:
                gross_pnl = (lot.price - event.price) * close_qty
                trade_side = "short"
            fill_source = lot.fill_source
            if fill_source != event.fill_source:
                if "reconcile_backfill" in {fill_source, event.fill_source}:
                    fill_source = "reconcile_backfill"
                elif fill_source == "unknown":
                    fill_source = event.fill_source
                elif event.fill_source == "unknown":
                    fill_source = fill_source
                else:
                    fill_source = "mixed"
            entry_fee = lot.fee_per_share * close_qty
            exit_fee = event.fee_per_share * close_qty
            entry_slippage = lot.slippage_per_share * close_qty
            exit_slippage = event.slippage_per_share * close_qty
            closed.append(
                _closed_trade_record(
                    symbol=event.symbol,
                    side=trade_side,
                    qty=close_qty,
                    entry_price=lot.price,
                    exit_price=event.price,
                    entry_time=lot.timestamp,
                    exit_time=event.timestamp,
                    strategy=lot.strategy or event.strategy,
                    signal_tags=lot.signal_tags or event.signal_tags,
                    gross_pnl=gross_pnl,
                    fee_cost=entry_fee + exit_fee,
                    slippage_cost=entry_slippage + exit_slippage,
                    fill_source=fill_source,
                    session_regime=(
                        lot.session_regime
                        if lot.session_regime not in {"", "unknown"}
                        else event.session_regime
                    ),
                    market_regime=(
                        lot.market_regime
                        if lot.market_regime not in {"", "unknown"}
                        else event.market_regime
                    ),
                    volatility_regime=(
                        lot.volatility_regime
                        if lot.volatility_regime not in {"", "unknown"}
                        else event.volatility_regime
                    ),
                    venue=(lot.venue or event.venue),
                )
            )
            closed[-1]["_fee_source"] = "fifo_reconstructed"
            closed[-1]["_slippage_source"] = "fifo_reconstructed"
            closed[-1]["correlation_id"] = lot.correlation_id or event.correlation_id
            closed[-1]["paper_sampling_reservation_root"] = lot.reservation_root or event.reservation_root
            lot.qty -= close_qty
            remaining -= close_qty
            if lot.qty <= 0:
                book.pop(0)

        if remaining > 0:
            book.append(
                _OpenLot(
                    side=event.side,
                    qty=remaining,
                    price=event.price,
                    timestamp=event.timestamp,
                    strategy=event.strategy,
                    signal_tags=event.signal_tags,
                    fee_per_share=event.fee_per_share,
                    slippage_per_share=event.slippage_per_share,
                    fill_source=event.fill_source,
                    session_regime=event.session_regime,
                    market_regime=event.market_regime,
                    volatility_regime=event.volatility_regime,
                    venue=event.venue,
                    correlation_id=event.correlation_id,
                    reservation_root=event.reservation_root,
                )
            )

    open_by_symbol: dict[str, float] = {}
    open_lot_count = 0
    for (symbol, _lineage), lots in books.items():
        net_qty = 0.0
        for lot in lots:
            open_lot_count += 1
            qty = lot.qty if lot.side == "buy" else -lot.qty
            net_qty += qty
        if net_qty != 0:
            open_by_symbol[symbol] = open_by_symbol.get(symbol, 0.0) + net_qty
    open_by_symbol = {symbol: qty for symbol, qty in open_by_symbol.items() if qty != 0}
    return closed, open_by_symbol, open_lot_count


def _aggregate_closed_trades(
    *,
    records_count: int,
    source: str,
    closed_trades: list[dict[str, Any]],
    open_positions: dict[str, float],
    open_lot_count: int,
    broker_open_positions: Mapping[str, Any] | None = None,
    broker_open_positions_available: bool = False,
    reconciliation_open_positions: Mapping[str, Any] | None = None,
    reconciliation_source: str = "trade_history",
    verified_position_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reconstructed_open_positions = dict(sorted(open_positions.items()))
    if isinstance(reconciliation_open_positions, Mapping):
        reconciliation_positions = {
            str(symbol).strip().upper(): float(qty)
            for symbol, qty in reconciliation_open_positions.items()
            if str(symbol).strip() and _as_float(qty) is not None
        }
    else:
        reconciliation_positions = dict(reconstructed_open_positions)

    def _build_open_position_reconciliation() -> dict[str, Any]:
        if not broker_open_positions_available or not isinstance(broker_open_positions, Mapping):
            return {
                "available": False,
                "reason": "broker_positions_unavailable",
            }
        broker_positions = {
            str(symbol).strip().upper(): float(qty)
            for symbol, qty in broker_open_positions.items()
            if str(symbol).strip() and _as_float(qty) is not None
        }
        mismatches: list[dict[str, Any]] = []
        only_reconstructed: list[str] = []
        only_broker: list[str] = []
        tolerance = 1e-6
        for symbol in sorted(set(reconciliation_positions) | set(broker_positions)):
            reconstructed_qty = reconciliation_positions.get(symbol)
            broker_qty = broker_positions.get(symbol)
            if reconstructed_qty is None:
                only_broker.append(symbol)
                mismatches.append(
                    {
                        "symbol": symbol,
                        "reconstructed_qty": 0.0,
                        "broker_qty": float(broker_qty or 0.0),
                        "delta_qty": float(-(broker_qty or 0.0)),
                        "reason": "missing_in_reconstructed",
                    }
                )
                continue
            if broker_qty is None:
                only_reconstructed.append(symbol)
                mismatches.append(
                    {
                        "symbol": symbol,
                        "reconstructed_qty": float(reconstructed_qty),
                        "broker_qty": 0.0,
                        "delta_qty": float(reconstructed_qty),
                        "reason": "missing_in_broker",
                    }
                )
                continue
            delta_qty = float(reconstructed_qty) - float(broker_qty)
            if abs(delta_qty) > tolerance:
                mismatches.append(
                    {
                        "symbol": symbol,
                        "reconstructed_qty": float(reconstructed_qty),
                        "broker_qty": float(broker_qty),
                        "delta_qty": float(delta_qty),
                        "reason": "quantity_mismatch",
                    }
                )
        max_abs_delta = max((abs(float(item["delta_qty"])) for item in mismatches), default=0.0)
        total_abs_delta_qty = float(
            sum(abs(float(item.get("delta_qty", 0.0) or 0.0)) for item in mismatches)
        )
        total_reconstructed_abs_qty = float(
            sum(abs(float(value)) for value in reconciliation_positions.values())
        )
        total_broker_abs_qty = float(
            sum(abs(float(value)) for value in broker_positions.values())
        )
        dominant_total_abs_qty = max(total_reconstructed_abs_qty, total_broker_abs_qty)
        abs_delta_ratio = (
            float(total_abs_delta_qty / dominant_total_abs_qty)
            if dominant_total_abs_qty > 0.0
            else 0.0
        )
        return {
            "available": True,
            "source": str(reconciliation_source or "trade_history"),
            "symbol_mismatch_count": int(len(mismatches)),
            "matched_symbol_count": int(
                max(
                    len(set(reconciliation_positions) | set(broker_positions))
                    - len(mismatches),
                    0,
                )
            ),
            "only_reconstructed_count": int(len(only_reconstructed)),
            "only_broker_count": int(len(only_broker)),
            "max_abs_delta_qty": float(max_abs_delta),
            "total_abs_delta_qty": float(total_abs_delta_qty),
            "total_reconstructed_abs_qty": float(total_reconstructed_abs_qty),
            "total_broker_abs_qty": float(total_broker_abs_qty),
            "abs_delta_ratio": float(abs_delta_ratio),
            "top_mismatches": sorted(
                mismatches,
                key=lambda item: abs(float(item.get("delta_qty", 0.0))),
                reverse=True,
            )[:10],
        }

    diagnostic_reconciliation = _build_open_position_reconciliation()
    verified_applied = bool(verified_position_scope and verified_position_scope.get("available"))
    if verified_applied and verified_position_scope is not None:
        reconciliation_positions = dict(verified_position_scope["reconstructed_positions"])
        broker_open_positions = dict(verified_position_scope["broker_positions"])
        broker_open_positions_available = True
        reconciliation_source = "verified_broker_quantity_ledger"
        gate_reconciliation = _build_open_position_reconciliation()
    else:
        gate_reconciliation = {
            "available": False,
            "reason": (
                str(verified_position_scope.get("reason"))
                if verified_position_scope is not None
                else "verified_broker_position_evidence_missing"
            ),
        }

    summary: dict[str, Any] = {
        "records": records_count,
        "pnl_source": source,
        "pnl_records": len(closed_trades),
        "closed_trades": len(closed_trades),
        "reconstructed_open_lot_count": int(open_lot_count),
        "reconstructed_open_position_count": int(len(reconstructed_open_positions)),
        "reconstructed_open_positions": reconstructed_open_positions,
        "open_lot_count": int(open_lot_count),
        "open_positions": dict(sorted(reconciliation_positions.items())),
        "open_positions_basis": str(reconciliation_source or "trade_history"),
        # Local history remains a diagnostic even when a separate broker
        # interval supplies the position gate.
        "reconstructed_open_positions_authority": "diagnostic_only",
        "reconciliation_evidence_scope": (
            "bounded_broker_activity_interval" if verified_applied else "unbounded_local_events"
        ),
        "verified_broker_ledger_applied": verified_applied,
        "verified_broker_ledger": dict(verified_position_scope or {}),
        "reconciliation_open_positions_source": str(
            reconciliation_source or "trade_history"
        ),
        "reconciliation_open_position_count": int(len(reconciliation_positions)),
        "open_position_reconciliation": gate_reconciliation,
        "diagnostic_open_position_reconciliation": diagnostic_reconciliation,
    }
    if not closed_trades:
        summary["pnl_available"] = False
        return summary

    pnl_values = [float(row.get("net_pnl", 0.0) or 0.0) for row in closed_trades]
    wins = [value for value in pnl_values if value > 0]
    losses = [value for value in pnl_values if value < 0]
    profit_factor = sum(wins) / abs(sum(losses)) if losses else None

    side_totals: dict[str, float] = {}
    symbol_totals: dict[str, float] = defaultdict(float)
    strategy_totals: dict[str, float] = defaultdict(float)
    daily: dict[str, dict[str, Any]] = {}
    daily_by_fill_source: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    closed_trades_by_fill_source: dict[str, int] = defaultdict(int)
    pnl_by_fill_source: dict[str, float] = defaultdict(float)
    total_fee_cost = 0.0
    total_slippage_cost = 0.0
    fee_attributed_trades = 0
    slippage_attributed_trades = 0
    nonzero_fee_trades = 0
    nonzero_slippage_trades = 0
    fee_sources: dict[str, int] = defaultdict(int)
    fee_evidence_counts: dict[str, int] = defaultdict(int)
    slippage_sources: dict[str, int] = defaultdict(int)
    total_entry_notional = 0.0
    slippage_by_symbol: dict[str, dict[str, Any]] = {}
    slippage_by_session: dict[str, dict[str, Any]] = {}
    slippage_by_regime: dict[str, dict[str, Any]] = {}
    slippage_by_symbol_session: dict[str, dict[str, Any]] = {}

    def _update_slippage_bucket(
        container: dict[str, dict[str, Any]],
        key: str,
        *,
        net_pnl: float,
        slippage_cost: float,
        entry_notional: float,
    ) -> None:
        bucket = container.setdefault(
            key,
            {
                "trades": 0,
                "net_pnl": 0.0,
                "slippage_cost": 0.0,
                "entry_notional": 0.0,
            },
        )
        bucket["trades"] += 1
        bucket["net_pnl"] += float(net_pnl)
        bucket["slippage_cost"] += float(slippage_cost)
        bucket["entry_notional"] += float(entry_notional)

    for row in closed_trades:
        side = str(row.get("side", "unknown") or "unknown").strip().lower()
        symbol = str(row.get("symbol", "UNKNOWN") or "UNKNOWN").strip().upper()
        strategy = str(row.get("strategy", "") or "")
        net_pnl = float(row.get("net_pnl", 0.0) or 0.0)
        gross_pnl = float(row.get("gross_pnl", 0.0) or 0.0)
        fee_cost = abs(float(row.get("fee_cost", 0.0) or 0.0))
        slippage_cost = float(row.get("slippage_cost", 0.0) or 0.0)
        fee_source = row.get("_fee_source")
        fee_evidence = str(row.get("_fee_evidence") or "not_assessed")
        fee_evidence_counts[fee_evidence] += 1
        slippage_source = row.get("_slippage_source")
        notional = abs(float(row.get("entry_notional", 0.0) or 0.0))
        fill_source = _normalise_fill_source(
            row.get("fill_source") or row.get("_fill_source")
        )
        side_totals[side] = side_totals.get(side, 0.0) + net_pnl
        symbol_totals[symbol] += net_pnl
        strategy_totals[strategy] += net_pnl
        closed_trades_by_fill_source[fill_source] += 1
        pnl_by_fill_source[fill_source] += net_pnl
        total_fee_cost += fee_cost
        total_slippage_cost += slippage_cost
        total_entry_notional += notional
        if fee_source:
            key = str(fee_source)
            fee_attributed_trades += 1
            fee_sources[key] += 1
        if slippage_source:
            key = str(slippage_source)
            slippage_attributed_trades += 1
            slippage_sources[key] += 1
        if fee_cost > 0:
            nonzero_fee_trades += 1
        if abs(slippage_cost) > 0:
            nonzero_slippage_trades += 1
        session_bucket = _trade_session_bucket(row)
        regime_bucket = _trade_regime_bucket(row)
        symbol_session_bucket = f"{symbol}:{session_bucket}"
        _update_slippage_bucket(
            slippage_by_symbol,
            symbol,
            net_pnl=net_pnl,
            slippage_cost=slippage_cost,
            entry_notional=notional,
        )
        _update_slippage_bucket(
            slippage_by_session,
            session_bucket,
            net_pnl=net_pnl,
            slippage_cost=slippage_cost,
            entry_notional=notional,
        )
        _update_slippage_bucket(
            slippage_by_regime,
            regime_bucket,
            net_pnl=net_pnl,
            slippage_cost=slippage_cost,
            entry_notional=notional,
        )
        _update_slippage_bucket(
            slippage_by_symbol_session,
            symbol_session_bucket,
            net_pnl=net_pnl,
            slippage_cost=slippage_cost,
            entry_notional=notional,
        )

        day = "unknown"
        exit_ts = _parse_timestamp(row.get("exit_time"))
        entry_ts = _parse_timestamp(row.get("entry_time"))
        if exit_ts is not None:
            day = exit_ts.date().isoformat()
        elif entry_ts is not None:
            day = entry_ts.date().isoformat()
        bucket = daily.setdefault(
            day,
            {
                "date": day,
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "gross_win_pnl": 0.0,
                "gross_loss_pnl": 0.0,
                "gross_pnl": 0.0,
                "net_pnl": 0.0,
                "fee_cost": 0.0,
                "slippage_cost": 0.0,
                "entry_notional": 0.0,
            },
        )
        bucket["trades"] += 1
        bucket["gross_pnl"] += gross_pnl
        bucket["net_pnl"] += net_pnl
        bucket["fee_cost"] += fee_cost
        bucket["slippage_cost"] += slippage_cost
        bucket["entry_notional"] += notional
        if net_pnl > 0:
            bucket["wins"] += 1
            bucket["gross_win_pnl"] += net_pnl
        elif net_pnl < 0:
            bucket["losses"] += 1
            bucket["gross_loss_pnl"] += abs(net_pnl)

        source_daily = daily_by_fill_source[fill_source]
        source_bucket = source_daily.setdefault(
            day,
            {
                "date": day,
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "gross_win_pnl": 0.0,
                "gross_loss_pnl": 0.0,
                "gross_pnl": 0.0,
                "net_pnl": 0.0,
                "fee_cost": 0.0,
                "slippage_cost": 0.0,
                "entry_notional": 0.0,
            },
        )
        source_bucket["trades"] += 1
        source_bucket["gross_pnl"] += gross_pnl
        source_bucket["net_pnl"] += net_pnl
        source_bucket["fee_cost"] += fee_cost
        source_bucket["slippage_cost"] += slippage_cost
        source_bucket["entry_notional"] += notional
        if net_pnl > 0:
            source_bucket["wins"] += 1
            source_bucket["gross_win_pnl"] += net_pnl
        elif net_pnl < 0:
            source_bucket["losses"] += 1
            source_bucket["gross_loss_pnl"] += abs(net_pnl)

    def _daily_expectancy_from_buckets(payload: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key in sorted(payload):
            bucket = payload[key]
            trades = int(bucket["trades"])
            avg_net = bucket["net_pnl"] / trades if trades > 0 else 0.0
            entry_notional = float(bucket["entry_notional"])
            net_edge_bps = (
                (bucket["net_pnl"] / entry_notional * 10000.0)
                if entry_notional > 0
                else None
            )
            out.append(
                {
                    "date": key,
                    "trades": trades,
                    "gross_pnl": bucket["gross_pnl"],
                    "net_pnl": bucket["net_pnl"],
                    "avg_net_pnl": avg_net,
                    "fee_cost": bucket["fee_cost"],
                    "slippage_cost": bucket["slippage_cost"],
                    "entry_notional": entry_notional,
                    "net_edge_bps": net_edge_bps,
                }
            )
        return out

    daily_expectancy = _daily_expectancy_from_buckets(daily)
    daily_expectancy_by_fill_source = {
        source_key: _daily_expectancy_from_buckets(buckets)
        for source_key, buckets in sorted(daily_by_fill_source.items())
    }

    def _daily_trade_stats_from_buckets(
        payload: Mapping[str, Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key in sorted(payload):
            bucket = payload[key]
            trades = int(bucket["trades"])
            wins = int(bucket.get("wins", 0))
            losses = int(bucket.get("losses", 0))
            gross_win_pnl = float(bucket.get("gross_win_pnl", 0.0) or 0.0)
            gross_loss_pnl = float(bucket.get("gross_loss_pnl", 0.0) or 0.0)
            win_rate = (wins / trades) if trades > 0 else 0.0
            profit_factor = (
                gross_win_pnl / gross_loss_pnl
                if gross_loss_pnl > 0
                else None
            )
            out.append(
                {
                    "date": key,
                    "trades": trades,
                    "wins": wins,
                    "losses": losses,
                    "gross_win_pnl": gross_win_pnl,
                    "gross_loss_pnl": gross_loss_pnl,
                    "gross_pnl": float(bucket.get("gross_pnl", 0.0) or 0.0),
                    "net_pnl": float(bucket.get("net_pnl", 0.0) or 0.0),
                    "fee_cost": float(bucket.get("fee_cost", 0.0) or 0.0),
                    "slippage_cost": float(bucket.get("slippage_cost", 0.0) or 0.0),
                    "win_rate": win_rate,
                    "profit_factor": profit_factor,
                }
            )
        return out

    daily_trade_stats = _daily_trade_stats_from_buckets(daily)
    daily_trade_stats_by_fill_source = {
        source_key: _daily_trade_stats_from_buckets(buckets)
        for source_key, buckets in sorted(daily_by_fill_source.items())
    }

    def _top_losses(values: dict[str, float]) -> list[dict[str, Any]]:
        ranked = sorted(
            (
                (name, total)
                for name, total in values.items()
                if name and total < 0
            ),
            key=lambda item: (item[1], item[0]),
        )
        return [
            {"name": name, "net_pnl": total}
            for name, total in ranked[:5]
        ]

    def _rank_slippage_buckets(
        buckets: Mapping[str, Mapping[str, Any]],
        *,
        key_name: str,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        ranked_rows: list[dict[str, Any]] = []
        for bucket_key, bucket in buckets.items():
            trades = max(0, _as_int(bucket.get("trades")) or 0)
            if trades <= 0:
                continue
            entry_notional = float(_as_float(bucket.get("entry_notional")) or 0.0)
            slippage_cost = float(_as_float(bucket.get("slippage_cost")) or 0.0)
            net_pnl = float(_as_float(bucket.get("net_pnl")) or 0.0)
            slippage_drag_bps = (
                float(abs(slippage_cost) / entry_notional * 10000.0)
                if entry_notional > 0.0
                else None
            )
            ranked_rows.append(
                {
                    key_name: str(bucket_key),
                    "trades": int(trades),
                    "net_pnl": float(net_pnl),
                    "slippage_cost": float(slippage_cost),
                    "entry_notional": float(entry_notional),
                    "slippage_drag_bps": slippage_drag_bps,
                }
            )
        ranked_rows.sort(
            key=lambda row: (
                -float(row.get("slippage_drag_bps") or 0.0),
                -float(abs(row.get("slippage_cost") or 0.0)),
                str(row.get(key_name) or ""),
            )
        )
        return ranked_rows[: max(1, int(limit))]

    slippage_root_cause_attribution = {
        "available": bool(len(closed_trades) > 0),
        "overall_slippage_drag_bps": (
            float(abs(total_slippage_cost) / total_entry_notional * 10000.0)
            if total_entry_notional > 0.0
            else None
        ),
        "by_symbol_top": _rank_slippage_buckets(
            slippage_by_symbol,
            key_name="symbol",
            limit=20,
        ),
        "by_session": _rank_slippage_buckets(
            slippage_by_session,
            key_name="session",
            limit=10,
        ),
        "by_regime_top": _rank_slippage_buckets(
            slippage_by_regime,
            key_name="regime",
            limit=15,
        ),
        "by_symbol_session_top": _rank_slippage_buckets(
            slippage_by_symbol_session,
            key_name="symbol_session",
            limit=20,
        ),
    }

    unknown_fee_count = fee_evidence_counts.get("unknown", 0)
    if unknown_fee_count:
        pnl_basis = "incomplete_fee_evidence"
    elif fee_evidence_counts.get("not_assessed", 0):
        pnl_basis = "reported_trade_pnl_fee_unassessed"
    elif fee_evidence_counts.get("estimated", 0):
        pnl_basis = "costed_estimate"
    elif fee_evidence_counts.get(FEE_PROVENANCE_DECLARED, 0):
        pnl_basis = "declared_fee_schedule_not_broker_verified"
    else:
        pnl_basis = "verified_fee_basis"
    summary.update(
        {
            "pnl_available": not bool(unknown_fee_count),
            "pnl_basis": pnl_basis,
            "pnl_unavailable_reason": (
                "fee_evidence_unknown" if unknown_fee_count else None
            ),
            "pnl_sum": sum(pnl_values) if not unknown_fee_count else None,
            "pnl_avg": sum(pnl_values) / len(pnl_values) if not unknown_fee_count else None,
            "pnl_median": median(pnl_values) if not unknown_fee_count else None,
            "win_rate": len(wins) / len(pnl_values) if not unknown_fee_count else None,
            "profit_factor": profit_factor if not unknown_fee_count else None,
            "total_fee_cost": total_fee_cost if not unknown_fee_count else None,
            "total_slippage_cost": total_slippage_cost,
            "total_entry_notional": float(total_entry_notional),
            "slippage_drag_bps": (
                float(abs(total_slippage_cost) / total_entry_notional * 10000.0)
                if total_entry_notional > 0.0
                else None
            ),
            "cost_attribution": {
                "fee_attributed_trades": int(fee_attributed_trades),
                "slippage_attributed_trades": int(slippage_attributed_trades),
                "nonzero_fee_trades": int(nonzero_fee_trades),
                "nonzero_slippage_trades": int(nonzero_slippage_trades),
                "fee_sources": dict(sorted(fee_sources.items())),
                "fee_evidence": dict(sorted(fee_evidence_counts.items())),
                "declared_schedule_fee_trades": int(
                    fee_evidence_counts.get(FEE_PROVENANCE_DECLARED, 0)
                ),
                "declared_schedule_note": (
                    "declared_schedule fees are computed from an owner-declared "
                    "fee schedule with recorded provenance; they are not "
                    "broker-sourced per-fill totals"
                    if fee_evidence_counts.get(FEE_PROVENANCE_DECLARED, 0)
                    else None
                ),
                "attributed_fee_cost": total_fee_cost,
                "slippage_sources": dict(sorted(slippage_sources.items())),
            },
            "side_totals": side_totals,
            "daily_expectancy": daily_expectancy,
            "daily_expectancy_by_fill_source": daily_expectancy_by_fill_source,
            "daily_expectancy_live": daily_expectancy_by_fill_source.get("live", []),
            "daily_expectancy_reconcile_backfill": daily_expectancy_by_fill_source.get(
                "reconcile_backfill",
                [],
            ),
            "daily_trade_stats": daily_trade_stats,
            "daily_trade_stats_by_fill_source": daily_trade_stats_by_fill_source,
            "closed_trades_by_fill_source": dict(
                sorted(closed_trades_by_fill_source.items())
            ),
            "pnl_by_fill_source": dict(sorted(pnl_by_fill_source.items())),
            "top_loss_drivers": {
                "symbols": _top_losses(symbol_totals),
                "strategies": _top_losses(strategy_totals),
            },
            "slippage_root_cause_attribution": slippage_root_cause_attribution,
        }
    )
    return summary


def _same_day_closed_trades_from_events(
    events: Sequence[_FillEvent],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    by_day: dict[str, list[_FillEvent]] = defaultdict(list)
    undated: list[_FillEvent] = []
    for event in events:
        if event.timestamp is None:
            undated.append(event)
            continue
        by_day[event.timestamp.date().isoformat()].append(event)

    closed: list[dict[str, Any]] = []
    open_by_day: dict[str, dict[str, float]] = {}
    for day, day_events in sorted(by_day.items()):
        day_closed, day_open, _open_lots = _reconstruct_closed_trades(day_events)
        closed.extend(day_closed)
        if day_open:
            open_by_day[day] = dict(sorted(day_open.items()))
    if undated:
        day_closed, day_open, _open_lots = _reconstruct_closed_trades(undated)
        closed.extend(day_closed)
        if day_open:
            open_by_day["unknown"] = dict(sorted(day_open.items()))
    return closed, open_by_day


def _daily_rows_by_date(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        date = str(row.get("date") or "").strip()
        if date:
            out[date] = row
    return out


def _pnl_reconciliation_rows(
    *,
    accounting_rows: Sequence[Mapping[str, Any]],
    same_day_rows: Sequence[Mapping[str, Any]],
    tolerance: float = 0.01,
) -> list[dict[str, Any]]:
    accounting_by_date = _daily_rows_by_date(accounting_rows)
    same_day_by_date = _daily_rows_by_date(same_day_rows)
    rows: list[dict[str, Any]] = []
    for date in sorted(set(accounting_by_date) | set(same_day_by_date)):
        accounting = accounting_by_date.get(date, {})
        same_day = same_day_by_date.get(date, {})
        accounting_pnl = _as_float(accounting.get("net_pnl"))
        same_day_pnl = _as_float(same_day.get("net_pnl"))
        accounting_gross = _as_float(accounting.get("gross_pnl"))
        same_day_gross = _as_float(same_day.get("gross_pnl"))
        delta = None
        status = "missing"
        if accounting_pnl is not None and same_day_pnl is not None:
            delta = float(accounting_pnl - same_day_pnl)
            status = "matched" if abs(delta) <= float(tolerance) else "mismatch"
        elif accounting_pnl is not None:
            status = "same_day_fill_missing"
        elif same_day_pnl is not None:
            status = "accounting_missing"
        rows.append(
            {
                "date": date,
                "status": status,
                "accounting_net_pnl": accounting_pnl,
                "same_day_fill_net_pnl": same_day_pnl,
                "accounting_gross_pnl": accounting_gross,
                "same_day_fill_gross_pnl": same_day_gross,
                "delta": delta,
                "accounting_trades": _as_int(accounting.get("trades")) or 0,
                "same_day_fill_trades": _as_int(same_day.get("trades")) or 0,
            }
        )
    return rows


def _operational_daily_trade_stats(
    *,
    accounting_rows: Sequence[Mapping[str, Any]],
    same_day_rows: Sequence[Mapping[str, Any]],
    same_day_open_positions_by_date: Mapping[str, Mapping[str, Any]],
    broker_positions_available: bool,
    broker_positions: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a conservative view for every independently balanced trading day."""

    operational = [dict(row) for row in accounting_rows]
    basis: dict[str, Any] = {
        "mode": "accounting",
        "reason": "same_day_safety_unproven",
        "selected_date": None,
    }
    if not same_day_rows:
        basis["reason"] = "same_day_rows_unavailable"
        return operational, basis
    same_day_by_date = _daily_rows_by_date(same_day_rows)
    selected_date = max(same_day_by_date, default="")
    if not selected_date:
        basis["reason"] = "same_day_date_unavailable"
        return operational, basis
    accounting_by_date = _daily_rows_by_date(accounting_rows)
    operational_by_date = _daily_rows_by_date(operational)
    selected_dates: list[str] = []
    selected_sources: dict[str, str] = {}
    skipped_dates: dict[str, str] = {}
    for date, selected_same_day in sorted(same_day_by_date.items()):
        if same_day_open_positions_by_date.get(date):
            skipped_dates[date] = "same_day_positions_nonflat"
            continue
        if date == selected_date and (
            not broker_positions_available or bool(broker_positions)
        ):
            skipped_dates[date] = (
                "broker_positions_unavailable"
                if not broker_positions_available
                else "broker_positions_nonflat"
            )
            continue
        selected_accounting = dict(accounting_by_date.get(date, {}))
        accounting_pnl = _as_float(selected_accounting.get("net_pnl"))
        same_day_pnl = _as_float(selected_same_day.get("net_pnl"))
        available = [
            candidate
            for candidate in (
                ("accounting", selected_accounting, accounting_pnl),
                ("same_day_fill_pairs", selected_same_day, same_day_pnl),
            )
            if candidate[2] is not None
        ]
        if not available:
            skipped_dates[date] = "net_pnl_unavailable"
            continue
        selected_source, selected_row, _selected_pnl = min(
            available,
            key=lambda candidate: float(candidate[2]),
        )
        conservative = dict(selected_row)
        conservative.update(
            {
                "date": date,
                "operational_pnl_source": selected_source,
                "operational_basis": "conservative_min_balanced_same_day",
                "accounting_net_pnl": accounting_pnl,
                "same_day_fill_net_pnl": same_day_pnl,
            }
        )
        slippage_values = [
            value
            for row in (selected_accounting, selected_same_day)
            if (value := _as_float(row.get("slippage_cost"))) is not None
        ]
        if slippage_values:
            conservative["slippage_cost"] = max(slippage_values, key=abs)
        trade_values = [
            value
            for row in (selected_accounting, selected_same_day)
            if (value := _as_int(row.get("trades"))) is not None
        ]
        if trade_values:
            conservative["trades"] = max(trade_values)
        operational_by_date[date] = conservative
        selected_dates.append(date)
        selected_sources[date] = selected_source
    operational = [dict(row) for row in operational_by_date.values()]
    operational.sort(key=lambda row: str(row.get("date") or ""))
    basis = {
        "mode": "conservative_balanced_days" if selected_dates else "accounting",
        "reason": (
            "balanced_same_day_reconciliation"
            if selected_dates
            else skipped_dates.get(selected_date, "same_day_safety_unproven")
        ),
        "selected_date": selected_date,
        "selected_dates": selected_dates,
        "selected_sources": selected_sources,
        "skipped_dates": skipped_dates,
    }
    return operational, basis


def _normalise_position_map(values: Mapping[str, Any] | None) -> dict[str, float]:
    if not isinstance(values, Mapping):
        return {}
    return {
        str(symbol).strip().upper(): float(qty)
        for symbol, qty in values.items()
        if str(symbol).strip() and _as_float(qty) is not None
    }


def _position_delta_score(
    candidate_positions: Mapping[str, float],
    broker_positions: Mapping[str, float],
) -> tuple[float, int, float]:
    tolerance = 1e-6
    mismatch_count = 0
    total_abs_delta = 0.0
    max_abs_delta = 0.0
    for symbol in set(candidate_positions) | set(broker_positions):
        delta = float(candidate_positions.get(symbol, 0.0)) - float(
            broker_positions.get(symbol, 0.0)
        )
        abs_delta = abs(delta)
        if abs_delta <= tolerance:
            continue
        mismatch_count += 1
        total_abs_delta += abs_delta
        if abs_delta > max_abs_delta:
            max_abs_delta = abs_delta
    return float(total_abs_delta), int(mismatch_count), float(max_abs_delta)


def _position_delta_ratio(
    *,
    total_abs_delta: float,
    candidate_positions: Mapping[str, float],
    broker_positions: Mapping[str, float],
) -> float:
    candidate_abs_total = float(
        sum(abs(float(value)) for value in candidate_positions.values())
    )
    broker_abs_total = float(sum(abs(float(value)) for value in broker_positions.values()))
    dominant_abs_total = max(candidate_abs_total, broker_abs_total, 0.0)
    if dominant_abs_total <= 0.0:
        return 0.0
    return float(max(total_abs_delta, 0.0) / dominant_abs_total)


def _choose_reconciliation_positions(
    *,
    trade_positions: Mapping[str, Any],
    fill_positions: Mapping[str, Any],
    broker_positions: Mapping[str, Any] | None,
    broker_available: bool,
) -> tuple[dict[str, float] | None, str]:
    trade_map = _normalise_position_map(trade_positions)
    fill_map = _normalise_position_map(fill_positions)
    if not fill_map:
        return None, "trade_history"
    if not broker_available:
        if not trade_map:
            return fill_map, "fill_events"
        return None, "trade_history"
    broker_map = _normalise_position_map(broker_positions)

    # Broker positions are the independent comparison target, never a substitute
    # for the reconstructed ledger. A large discrepancy must remain visible.
    if not trade_map:
        return fill_map, "fill_events"
    if _position_delta_score(fill_map, broker_map) < _position_delta_score(trade_map, broker_map):
        return fill_map, "fill_events"
    return None, "trade_history"


def _verified_broker_position_scope(
    path: Path | None,
    *,
    broker_snapshot: Mapping[str, Any],
    now: datetime | None = None,
    max_age_seconds: float = 60.0,
) -> dict[str, Any]:
    """Validate a bounded broker quantity audit for a recent position gate."""

    if path is None:
        return {"available": False, "reason": "verified_broker_position_evidence_missing"}
    try:
        evidence_bytes = path.read_bytes()
        payload = json.loads(evidence_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"available": False, "reason": "verified_broker_position_evidence_unreadable"}
    if not isinstance(payload, Mapping):
        return {"available": False, "reason": "verified_broker_position_evidence_invalid"}
    snapshot = payload.get("snapshot")
    opening = payload.get("opening")
    closing = payload.get("closing")
    if not all(isinstance(item, dict) for item in (snapshot, opening, closing)):
        return {"available": False, "reason": "verified_broker_position_evidence_invalid"}

    def _instant(value: Any) -> datetime | None:
        if not isinstance(value, str) or "T" not in value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else None

    assert isinstance(snapshot, dict) and isinstance(opening, dict) and isinstance(closing, dict)
    start = _instant(opening.get("timestamp"))
    end = _instant(closing.get("timestamp"))
    after = _instant(snapshot.get("after"))
    fetched = _instant(snapshot.get("fetched_at"))
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if any(value is None for value in (start, end, after, fetched)):
        return {"available": False, "reason": "verified_broker_position_timestamps_invalid"}
    assert start is not None and end is not None and after is not None and fetched is not None
    if not after < start < end <= fetched <= current:
        return {"available": False, "reason": "verified_broker_position_interval_uncovered"}
    if (current - end).total_seconds() > max_age_seconds:
        return {"available": False, "reason": "verified_broker_position_evidence_stale"}
    observed = _instant(broker_snapshot.get("broker_positions_observed_at"))
    if (
        broker_snapshot.get("broker_open_positions_available") is not True
        or str(broker_snapshot.get("broker_account_id") or "") != snapshot.get("account_id")
        or observed is None
        or not fetched <= observed <= current
        or (observed - end).total_seconds() > max_age_seconds
        or not isinstance(broker_snapshot.get("broker_open_positions"), Mapping)
    ):
        return {"available": False, "reason": "current_broker_position_identity_or_time_unverified"}
    if _position_delta_score(
        _normalise_position_map(closing.get("positions")),
        _normalise_position_map(broker_snapshot["broker_open_positions"]),
    )[0] > 1e-6:
        return {"available": False, "reason": "current_broker_positions_differ_from_ledger_closing"}

    from ai_trading.tools.broker_accounting_evidence import rebuild_quantity_ledger

    try:
        ledger = rebuild_quantity_ledger(snapshot, opening, closing)
    except (ValueError, TypeError, AttributeError, KeyError):
        return {"available": False, "reason": "verified_broker_position_ledger_invalid"}
    if ledger["status"] != "matched":
        return {
            "available": False,
            "reason": "verified_broker_position_ledger_mismatched",
            "differences": ledger["position_reconciliation"]["differences"],
        }
    reconstructed = _normalise_position_map(opening["positions"])
    for execution in ledger["executions"]:
        symbol = str(execution["symbol"]).strip().upper()
        change = float(execution["qty"])
        reconstructed[symbol] = reconstructed.get(symbol, 0.0) + (
            change if execution["side"] == "buy" else -change
        )
    reconstructed = {symbol: qty for symbol, qty in reconstructed.items() if abs(qty) > 1e-9}
    return {
        "available": True,
        "evidence_path": str(path),
        "evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
        "account_id": snapshot["account_id"],
        "opening_timestamp": start.isoformat(),
        "closing_timestamp": end.isoformat(),
        "activity_fetched_at": fetched.isoformat(),
        "current_broker_observed_at": observed.isoformat(),
        "broker_execution_count": len(ledger["executions"]),
        "ledger_status": ledger["status"],
        "reconstructed_positions": reconstructed,
        "broker_positions": _normalise_position_map(closing["positions"]),
        "historical_scope": ledger["historical_scope"],
        "promotion_authority": False,
    }


def _report_fills(path: Path) -> Path:
    sibling_fill_events = path.parent / "fill_events.jsonl"
    configured_fill_events = _env_text(
        "AI_TRADING_RUNTIME_PERF_FILL_EVENTS_PATH",
        _env_text("AI_TRADING_FILL_EVENTS_PATH", _DEFAULT_FILL_EVENTS_PATH),
    )
    configured_fill_events_path = resolve_runtime_artifact_path(
        configured_fill_events,
        default_relative=_DEFAULT_FILL_EVENTS_PATH,
    )
    return (
        sibling_fill_events
        if sibling_fill_events.exists()
        else configured_fill_events_path
    )


def prepare_session_history(path: Path) -> None:
    """Pre-parse local evidence without obtaining a broker snapshot or decision."""
    if not path.is_file():
        return
    fills = _report_fills(path)
    boundaries = resolve_runtime_artifact_path(
        _env_text("AI_TRADING_BROKER_POSITION_BOUNDARIES_PATH", ""),
        default_relative="runtime/broker_position_boundaries.jsonl",
    )
    if fills.is_file() and fills.resolve() != path.resolve() and boundaries.is_file():
        prepare_paper_session_accounting(fills=fills, boundaries=boundaries)


def summarize_trade_history(
    path: Path,
    *,
    tca_path: Path | None = None,
    fill_events_path: Path | None = None,
    verified_position_evidence_path: Path | None = None,
    allow_trusted_pickle: bool = False,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "records": 0,
    }
    with paper_pretrade.measure("report_broker_snapshot"):
        summary.update(_summarize_broker_open_positions())
    verified_position_scope = _verified_broker_position_scope(
        verified_position_evidence_path,
        broker_snapshot=summary,
    )
    if tca_path is not None:
        summary["tca_path"] = str(tca_path)
        summary["tca_exists"] = bool(tca_path.exists())
    resolved_fill_events_path = fill_events_path if fill_events_path is not None else _report_fills(path)
    summary["fill_events_path"] = str(resolved_fill_events_path)
    summary["fill_events_exists"] = bool(resolved_fill_events_path.exists())
    if not path.exists():
        return summary

    with paper_pretrade.measure("report_trade_rows"):
        records = _load_trade_rows(path, allow_trusted_pickle=allow_trusted_pickle)
    if resolved_fill_events_path.exists() and path.resolve() != resolved_fill_events_path.resolve():
        boundary_path = resolve_runtime_artifact_path(
            _env_text("AI_TRADING_BROKER_POSITION_BOUNDARIES_PATH", ""),
            default_relative="runtime/broker_position_boundaries.jsonl",
        )
        # Report cash from the entire account before any risk-model symbol filtering.
        with paper_pretrade.measure("report_session_accounting"):
            summary["session_accounting"], summary["session_accounting_skipped"] = (
                paper_session_accounting(
                    fills=resolved_fill_events_path, boundaries=boundary_path,
                    broker_account=summary.get("broker_account_id"), history=records,
                )
            )
    symbol_scope = _runtime_gonogo_symbol_scope()
    if symbol_scope:
        records_unfiltered = len(records)
        records = _filter_rows_by_symbol(records, symbol_scope)
        summary["symbol_scope"] = sorted(symbol_scope)
        summary["records_unfiltered"] = int(records_unfiltered)
        summary["records_filtered_out"] = int(records_unfiltered - len(records))
    summary["records_loaded"] = int(len(records))
    input_record_count = len(records)
    records, trade_evidence_diagnostics = _partition_promotion_execution_rows(
        records
    )
    summary["promotion_evidence"] = {
        **_merge_promotion_evidence_diagnostics(trade_evidence_diagnostics),
        "trade_history": trade_evidence_diagnostics,
    }
    summary["records"] = input_record_count
    summary["promotion_eligible_records"] = len(records)
    if not records:
        summary["pnl_available"] = False
        return summary

    order_events_path = path.parent / "order_events.jsonl"
    order_source_lookup: dict[str, str] = {}
    if order_events_path.exists():
        with paper_pretrade.measure("report_order_sources"):
            order_source_lookup = _build_order_source_lookup(order_events_path)
    summary["order_events_path"] = str(order_events_path)
    summary["order_events_exists"] = bool(order_events_path.exists())
    summary["order_source_records"] = int(len(order_source_lookup))

    fill_records: list[dict[str, Any]] = []
    fill_events: list[_FillEvent] = []
    same_day_fill_closed_trades: list[dict[str, Any]] = []
    same_day_fill_open_positions_by_date: dict[str, dict[str, float]] = {}
    fill_open_positions: dict[str, float] = {}
    fill_open_lot_count = 0
    if resolved_fill_events_path.exists():
        with paper_pretrade.measure("report_fill_rows"):
            fill_records = _load_trade_rows(
                resolved_fill_events_path,
                allow_trusted_pickle=allow_trusted_pickle,
            )
        if symbol_scope:
            fill_records_unfiltered = len(fill_records)
            fill_records = _filter_rows_by_symbol(fill_records, symbol_scope)
            summary["fill_events_records_unfiltered"] = int(fill_records_unfiltered)
            summary["fill_events_records_filtered_out"] = int(
                fill_records_unfiltered - len(fill_records)
            )
        summary["fill_events_records_loaded"] = int(len(fill_records))
        fill_records, fill_evidence_diagnostics = (
            _partition_promotion_execution_rows(fill_records)
        )
        combined_evidence = _merge_promotion_evidence_diagnostics(
            trade_evidence_diagnostics,
            fill_evidence_diagnostics,
        )
        summary["promotion_evidence"] = {
            **combined_evidence,
            "trade_history": trade_evidence_diagnostics,
            "fill_events": fill_evidence_diagnostics,
        }
        summary["fill_events_records"] = int(len(fill_records))
        if fill_records:
            fill_events = _extract_fill_events(
                fill_records,
                order_source_lookup=order_source_lookup,
            )
            if fill_events:
                (
                    same_day_fill_closed_trades,
                    same_day_fill_open_positions_by_date,
                ) = _same_day_closed_trades_from_events(fill_events)
                (
                    _fill_closed_trades,
                    fill_open_positions,
                    fill_open_lot_count,
                ) = _reconstruct_closed_trades(fill_events)
    else:
        summary["fill_events_records"] = 0
        summary["fill_events_records_loaded"] = 0
        empty_fill_diagnostics = _partition_promotion_execution_rows([])[1]
        summary["promotion_evidence"] = {
            **_merge_promotion_evidence_diagnostics(
                trade_evidence_diagnostics,
                empty_fill_diagnostics,
            ),
            "trade_history": trade_evidence_diagnostics,
            "fill_events": empty_fill_diagnostics,
        }
    trade_events = _extract_fill_events(records, order_source_lookup=order_source_lookup)
    trade_closed_reconstructed: list[dict[str, Any]] = []
    trade_open_positions: dict[str, float] = {}
    trade_open_lot_count = 0
    if trade_events:
        (
            trade_closed_reconstructed,
            trade_open_positions,
            trade_open_lot_count,
        ) = _reconstruct_closed_trades(trade_events)
    (
        reconciliation_positions,
        reconciliation_source,
    ) = _choose_reconciliation_positions(
        trade_positions=trade_open_positions,
        fill_positions=fill_open_positions,
        broker_positions=summary.get("broker_open_positions"),
        broker_available=bool(summary.get("broker_open_positions_available")),
    )

    direct_trades = _direct_closed_trades(
        records,
        order_source_lookup=order_source_lookup,
    )
    cost_enrichment: dict[str, Any] | None = None
    if direct_trades and tca_path is not None and tca_path.exists():
        tca_records = _load_trade_rows(
            tca_path,
            allow_trusted_pickle=allow_trusted_pickle,
        )
        if tca_records:
            direct_trades, cost_enrichment = _enrich_direct_trades_with_tca_costs(
                direct_trades,
                tca_records=tca_records,
            )
    if direct_trades:
        aggregated = _aggregate_closed_trades(
            records_count=input_record_count,
            source="direct_pnl_rows",
            closed_trades=direct_trades,
            open_positions=trade_open_positions,
            open_lot_count=int(trade_open_lot_count),
            broker_open_positions=summary.get("broker_open_positions"),
            broker_open_positions_available=bool(summary.get("broker_open_positions_available")),
            reconciliation_open_positions=reconciliation_positions,
            reconciliation_source=reconciliation_source,
            verified_position_scope=verified_position_scope,
        )
        if cost_enrichment is not None:
            aggregated["cost_enrichment"] = cost_enrichment
        if same_day_fill_closed_trades:
            same_day_aggregated = _aggregate_closed_trades(
                records_count=len(fill_records),
                source="same_day_fill_pairs",
                closed_trades=same_day_fill_closed_trades,
                open_positions={},
                open_lot_count=0,
                broker_open_positions=summary.get("broker_open_positions"),
                broker_open_positions_available=bool(summary.get("broker_open_positions_available")),
                reconciliation_open_positions=reconciliation_positions,
                reconciliation_source=reconciliation_source,
            )
            aggregated["same_day_fill_pair_stats"] = {
                "pnl_source": "same_day_fill_pairs",
                "daily_trade_stats": same_day_aggregated.get("daily_trade_stats", []),
                "daily_expectancy": same_day_aggregated.get("daily_expectancy", []),
                "open_positions_by_date": same_day_fill_open_positions_by_date,
            }
            aggregated["daily_pnl_reconciliation"] = _pnl_reconciliation_rows(
                accounting_rows=aggregated.get("daily_trade_stats", []),
                same_day_rows=same_day_aggregated.get("daily_trade_stats", []),
            )
            (
                aggregated["operational_daily_trade_stats"],
                aggregated["operational_daily_trade_stats_basis"],
            ) = _operational_daily_trade_stats(
                accounting_rows=aggregated.get("daily_trade_stats", []),
                same_day_rows=same_day_aggregated.get("daily_trade_stats", []),
                same_day_open_positions_by_date=same_day_fill_open_positions_by_date,
                broker_positions_available=bool(
                    summary.get("broker_open_positions_available")
                ),
                broker_positions=summary.get("broker_open_positions"),
            )
        summary.update(aggregated)
        return summary

    if not trade_events:
        summary["pnl_available"] = False
        return summary
    aggregated = _aggregate_closed_trades(
            records_count=input_record_count,
            source="fifo_reconstructed_from_fills",
            closed_trades=trade_closed_reconstructed,
            open_positions=trade_open_positions,
            open_lot_count=trade_open_lot_count,
            broker_open_positions=summary.get("broker_open_positions"),
            broker_open_positions_available=bool(summary.get("broker_open_positions_available")),
            reconciliation_open_positions=reconciliation_positions,
            reconciliation_source=reconciliation_source,
            verified_position_scope=verified_position_scope,
        )
    if same_day_fill_closed_trades:
        same_day_aggregated = _aggregate_closed_trades(
            records_count=len(fill_records),
            source="same_day_fill_pairs",
            closed_trades=same_day_fill_closed_trades,
            open_positions={},
            open_lot_count=0,
            broker_open_positions=summary.get("broker_open_positions"),
            broker_open_positions_available=bool(summary.get("broker_open_positions_available")),
            reconciliation_open_positions=reconciliation_positions,
            reconciliation_source=reconciliation_source,
            verified_position_scope=verified_position_scope,
        )
        aggregated["same_day_fill_pair_stats"] = {
            "pnl_source": "same_day_fill_pairs",
            "daily_trade_stats": same_day_aggregated.get("daily_trade_stats", []),
            "daily_expectancy": same_day_aggregated.get("daily_expectancy", []),
            "open_positions_by_date": same_day_fill_open_positions_by_date,
        }
        aggregated["daily_pnl_reconciliation"] = _pnl_reconciliation_rows(
            accounting_rows=aggregated.get("daily_trade_stats", []),
            same_day_rows=same_day_aggregated.get("daily_trade_stats", []),
        )
        (
            aggregated["operational_daily_trade_stats"],
            aggregated["operational_daily_trade_stats_basis"],
        ) = _operational_daily_trade_stats(
            accounting_rows=aggregated.get("daily_trade_stats", []),
            same_day_rows=same_day_aggregated.get("daily_trade_stats", []),
            same_day_open_positions_by_date=same_day_fill_open_positions_by_date,
            broker_positions_available=bool(
                summary.get("broker_open_positions_available")
            ),
            broker_positions=summary.get("broker_open_positions"),
        )
    summary.update(aggregated)
    return summary


def _top_negative_attr(
    payload: dict[str, Any],
    key: str,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    source = payload.get(key, {})
    if not isinstance(source, dict):
        return []
    ranked: list[tuple[str, float, int]] = []
    for name, value in source.items():
        if not isinstance(value, dict):
            continue
        score = _as_float(value.get("expected_net_edge_bps_sum"))
        if score is None or score >= 0:
            continue
        count = _as_int(value.get("count")) or 0
        ranked.append((str(name), score, count))
    ranked.sort(key=lambda item: (item[1], -item[2], item[0]))
    return [
        {"name": name, "expected_net_edge_bps_sum": score, "count": count}
        for name, score, count in ranked[:limit]
    ]


def _rejection_concentration_rows(
    top_gates: Sequence[Mapping[str, Any]],
    *,
    rejected_records: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    if rejected_records <= 0:
        return []
    rows: list[dict[str, Any]] = []
    for item in list(top_gates)[: max(1, int(limit))]:
        gate_name = str(item.get("gate") or "").strip()
        gate_count = _as_int(item.get("count")) or 0
        if not gate_name or gate_count <= 0:
            continue
        concentration_count = min(int(gate_count), int(rejected_records))
        rows.append(
            {
                "gate": gate_name,
                "count": int(concentration_count),
                "ratio": min(
                    1.0,
                    max(0.0, float(concentration_count / float(rejected_records))),
                ),
            }
        )
    return rows


def _top_rejection_gates_from_attribution(
    gate_attribution: Mapping[str, Any] | None,
    *,
    fallback_top_gates: Sequence[Mapping[str, Any]],
    limit: int = 10,
) -> list[dict[str, Any]]:
    if isinstance(gate_attribution, Mapping):
        ranked: list[tuple[str, int]] = []
        for name, payload in gate_attribution.items():
            if not isinstance(payload, Mapping):
                continue
            blocked = _as_int(payload.get("blocked_records"))
            if blocked is None or blocked <= 0:
                continue
            gate_name = str(name or "").strip()
            if not gate_name:
                continue
            if _is_non_blocking_rejection_gate(gate_name):
                continue
            ranked.append((gate_name, int(blocked)))
        if ranked:
            ranked.sort(key=lambda item: (-item[1], item[0]))
            return [
                {"gate": gate_name, "count": gate_count}
                for gate_name, gate_count in ranked[: max(1, int(limit))]
            ]
    fallback_rows: list[dict[str, Any]] = []
    for item in list(fallback_top_gates)[: max(1, int(limit))]:
        gate_name = str(item.get("gate") or "").strip()
        gate_count = _as_int(item.get("count")) or 0
        if not gate_name or gate_count <= 0:
            continue
        if _is_non_blocking_rejection_gate(gate_name):
            continue
        fallback_rows.append({"gate": gate_name, "count": int(gate_count)})
    return fallback_rows


def summarize_edge_realism_state(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return summary
    payload = _load_json(path)
    if not isinstance(payload, dict):
        summary["valid"] = False
        return summary

    global_raw = payload.get("global")
    global_obj = dict(global_raw) if isinstance(global_raw, Mapping) else {}
    global_samples = max(0, _as_int(global_obj.get("samples")) or 0)
    global_ratio = _as_float(global_obj.get("mean_realized_to_expected_ratio"))
    mean_realized = _as_float(global_obj.get("mean_realized_net_edge_bps"))
    mean_expected = _as_float(global_obj.get("mean_expected_net_edge_bps"))

    buckets_raw = payload.get("buckets")
    buckets_obj = dict(buckets_raw) if isinstance(buckets_raw, Mapping) else {}
    bucket_rows: list[dict[str, Any]] = []
    for key_raw, value in buckets_obj.items():
        if not isinstance(value, Mapping):
            continue
        samples = max(0, _as_int(value.get("samples")) or 0)
        if samples <= 0:
            continue
        ratio = _as_float(value.get("mean_realized_to_expected_ratio"))
        if ratio is None:
            continue
        bucket_rows.append(
            {
                "bucket": str(key_raw),
                "samples": int(samples),
                "mean_realized_to_expected_ratio": float(ratio),
                "mean_realized_net_edge_bps": _as_float(
                    value.get("mean_realized_net_edge_bps")
                ),
                "mean_expected_net_edge_bps": _as_float(
                    value.get("mean_expected_net_edge_bps")
                ),
            }
        )
    bucket_rows.sort(
        key=lambda row: (
            float(row.get("mean_realized_to_expected_ratio") or 1.0),
            -int(row.get("samples") or 0),
            str(row.get("bucket") or ""),
        )
    )

    summary.update(
        {
            "valid": True,
            "version": _as_int(payload.get("version")),
            "updated_at": payload.get("updated_at"),
            "global_samples": int(global_samples),
            "global_mean_realized_to_expected_ratio": (
                float(global_ratio) if global_ratio is not None else None
            ),
            "global_mean_realized_net_edge_bps": (
                float(mean_realized) if mean_realized is not None else None
            ),
            "global_mean_expected_net_edge_bps": (
                float(mean_expected) if mean_expected is not None else None
            ),
            "bucket_count": int(len(bucket_rows)),
            "worst_buckets": bucket_rows[:5],
        }
    )
    return summary


def summarize_policy_ablation_state(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return summary
    payload = _load_json(path)
    if not isinstance(payload, Mapping):
        summary["valid"] = False
        return summary
    slices_raw = payload.get("slices")
    slices = dict(slices_raw) if isinstance(slices_raw, Mapping) else {}
    ranked: list[tuple[str, Mapping[str, Any]]] = []
    for key, value in slices.items():
        if isinstance(value, Mapping):
            ranked.append((str(key), value))
    ranked.sort(
        key=lambda item: (
            float(_as_float(item[1].get("mean_edge_proxy_bps")) or 0.0),
            -int(_as_int(item[1].get("events")) or 0),
            item[0],
        )
    )
    summary.update(
        {
            "valid": True,
            "updated_at": payload.get("updated_at"),
            "slice_count": int(len(ranked)),
            "worst_slices": [
                {
                    "slice": name,
                    "events": int(_as_int(value.get("events")) or 0),
                    "accepted": int(_as_int(value.get("accepted")) or 0),
                    "rejected": int(_as_int(value.get("rejected")) or 0),
                    "mean_edge_proxy_bps": _as_float(
                        value.get("mean_edge_proxy_bps")
                    ),
                }
                for name, value in ranked[:10]
            ],
        }
    )
    return summary


def summarize_policy_runtime_toggles(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return summary
    payload = _load_json(path)
    if not isinstance(payload, Mapping):
        summary["valid"] = False
        return summary
    disabled_raw = payload.get("disabled_slices")
    disabled = (
        sorted(
            {
                str(item).strip().upper()
                for item in disabled_raw
                if str(item).strip()
            }
        )
        if isinstance(disabled_raw, Sequence)
        and not isinstance(disabled_raw, (str, bytes, bytearray))
        else []
    )
    toggles_raw = payload.get("toggles")
    toggles = dict(toggles_raw) if isinstance(toggles_raw, Mapping) else {}
    rankers_raw = toggles.get("rankers")
    rankers = dict(rankers_raw) if isinstance(rankers_raw, Mapping) else {}
    summary.update(
        {
            "valid": True,
            "updated_at": payload.get("updated_at"),
            "source_updated_at": payload.get("source_updated_at"),
            "disabled_slices": disabled,
            "disabled_slice_count": int(len(disabled)),
            "ranker_toggles": {
                "bandit_enabled": bool(rankers.get("bandit_enabled", True)),
                "counterfactual_enabled": bool(
                    rankers.get("counterfactual_enabled", True)
                ),
                "geometric_enabled": bool(rankers.get("geometric_enabled", True)),
                "portfolio_log_growth_enabled": bool(
                    rankers.get("portfolio_log_growth_enabled", True)
                ),
            },
            "disabled_gate_roots": (
                sorted(
                    {
                        str(item).strip().upper()
                        for item in toggles.get("disabled_gate_roots", [])
                        if str(item).strip()
                    }
                )
                if isinstance(toggles.get("disabled_gate_roots"), Sequence)
                and not isinstance(
                    toggles.get("disabled_gate_roots"),
                    (str, bytes, bytearray),
                )
                else []
            ),
            "disabled_sleeves": (
                sorted(
                    {
                        str(item).strip().lower()
                        for item in toggles.get("disabled_sleeves", [])
                        if str(item).strip()
                    }
                )
                if isinstance(toggles.get("disabled_sleeves"), Sequence)
                and not isinstance(
                    toggles.get("disabled_sleeves"),
                    (str, bytes, bytearray),
                )
                else []
            ),
        }
    )
    return summary


def summarize_uncertainty_capital_state(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return summary
    payload = _load_json(path)
    if not isinstance(payload, Mapping):
        summary["valid"] = False
        return summary
    quantiles_raw = payload.get("quantiles")
    quantiles = dict(quantiles_raw) if isinstance(quantiles_raw, Mapping) else {}
    summary.update(
        {
            "valid": True,
            "updated_at": payload.get("updated_at"),
            "total_events": int(_as_int(payload.get("total_events")) or 0),
            "scaled_events": int(_as_int(payload.get("scaled_events")) or 0),
            "blocked_events": int(_as_int(payload.get("blocked_events")) or 0),
            "cycle_records": int(_as_int(payload.get("cycle_records")) or 0),
            "cycle_scaled": int(_as_int(payload.get("cycle_scaled")) or 0),
            "cycle_blocked": int(_as_int(payload.get("cycle_blocked")) or 0),
            "score_mean": _as_float(payload.get("score_mean")),
            "scale_mean": _as_float(payload.get("scale_mean")),
            "high_score_threshold": _as_float(payload.get("high_score_threshold")),
            "bayesian_high_score_posterior": _as_float(
                payload.get("bayesian_high_score_posterior")
            ),
            "score_p50": _as_float(quantiles.get("score_p50")),
            "score_p80": _as_float(quantiles.get("score_p80")),
            "score_p95": _as_float(quantiles.get("score_p95")),
        }
    )
    return summary


def summarize_counterfactual_learning_state(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return summary
    payload = _load_json(path)
    if not isinstance(payload, Mapping):
        summary["valid"] = False
        return summary
    global_raw = payload.get("global")
    global_map = dict(global_raw) if isinstance(global_raw, Mapping) else {}
    updated_at = payload.get("updated_at")
    updated_ts = _parse_timestamp(updated_at)
    stale_hours = None
    if updated_ts is not None:
        stale_hours = max(
            (datetime.now(UTC) - updated_ts).total_seconds() / 3600.0,
            0.0,
        )
    total_events = max(0, _as_int(global_map.get("events")) or 0)
    accepted = max(0, _as_int(global_map.get("accepted")) or 0)
    rejected = max(0, _as_int(global_map.get("rejected")) or 0)
    bucket_raw = payload.get("buckets")
    bucket_count = (
        len(bucket_raw)
        if isinstance(bucket_raw, Mapping)
        else 0
    )
    summary.update(
        {
            "valid": True,
            "updated_at": updated_at,
            "stale_hours": float(stale_hours) if stale_hours is not None else None,
            "total_events": int(total_events),
            "accepted": int(accepted),
            "rejected": int(rejected),
            "accept_rate": _as_float(global_map.get("accept_rate")),
            "dr_mean_bps": _as_float(global_map.get("dr_mean_bps")),
            "ips_mean_bps": _as_float(global_map.get("ips_mean_bps")),
            "missed_dr_sum_bps": _as_float(global_map.get("missed_dr_sum_bps")),
            "bucket_count": int(bucket_count),
            "active_learning": bool(total_events > 0),
            "state_ready": True,
            "warning": (
                "no_counterfactual_events_recorded"
                if total_events <= 0
                else None
            ),
        }
    )
    return summary


def _fold_gate_effectiveness_row(
    buckets: dict[str, dict[str, Any]],
    row: Mapping[str, Any],
) -> None:
    ts = _parse_timestamp(row.get("ts"))
    if ts is None:
        return
    day = ts.date().isoformat()
    total_records = max(0, _as_int(row.get("records_total")) or 0)
    accepted_records = max(0, _as_int(row.get("accepted_records")) or 0)
    rejected_raw = _as_int(row.get("rejected_records"))
    rejected_records = (
        max(0, rejected_raw)
        if rejected_raw is not None
        else max(0, total_records - accepted_records)
    )
    expected_edge = _as_float(row.get("total_expected_net_edge_bps")) or 0.0
    bucket = buckets.setdefault(
        day,
        {
            "date": day,
            "total_records": 0,
            "accepted_records": 0,
            "rejected_records": 0,
            "total_expected_net_edge_bps": 0.0,
        },
    )
    bucket["total_records"] += int(total_records)
    bucket["accepted_records"] += int(accepted_records)
    bucket["rejected_records"] += int(rejected_records)
    bucket["total_expected_net_edge_bps"] += float(expected_edge)


def _fold_gate_effectiveness_line(
    buckets: dict[str, dict[str, Any]],
    raw_line: bytes,
) -> None:
    payload = raw_line.strip()
    if not payload:
        return
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError:
        return
    if isinstance(parsed, dict):
        _fold_gate_effectiveness_row(buckets, parsed)


def _gate_effectiveness_daily_rows(
    buckets: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for day in sorted(buckets.keys()):
        bucket = buckets[day]
        total_records = int(bucket["total_records"])
        accepted_records = int(bucket["accepted_records"])
        acceptance_rate = (
            accepted_records / total_records if total_records > 0 else None
        )
        out.append(
            {
                "date": day,
                "total_records": total_records,
                "accepted_records": accepted_records,
                "rejected_records": int(bucket["rejected_records"]),
                "acceptance_rate": acceptance_rate,
                "total_expected_net_edge_bps": float(
                    bucket["total_expected_net_edge_bps"]
                ),
            }
        )
    return out


# Per-path fold of complete gate_effectiveness.jsonl lines already read, so
# repeated reports only parse appended lines. The cache is dropped when the
# file is replaced, shrinks, or the bytes before the stored offset change.
_GATE_DAILY_GUARD_BYTES = 256
_GATE_DAILY_CACHE: dict[str, dict[str, Any]] = {}
_GATE_DAILY_CACHE_LOCK = threading.Lock()


def _copy_gate_buckets(
    buckets: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {day: dict(bucket) for day, bucket in buckets.items()}


def _summarize_gate_effectiveness_daily(path: Path) -> list[dict[str, Any]]:
    key = str(path)
    with _GATE_DAILY_CACHE_LOCK, path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        identity = (int(stat.st_dev), int(stat.st_ino))
        entry = _GATE_DAILY_CACHE.get(key)
        if entry is not None:
            offset = int(entry["offset"])
            guard = bytes(entry["guard"])
            reusable = entry["identity"] == identity and int(stat.st_size) >= offset
            if reusable and guard:
                handle.seek(offset - len(guard))
                reusable = handle.read(len(guard)) == guard
            if not reusable:
                entry = None
        offset = int(entry["offset"]) if entry is not None else 0
        buckets = _copy_gate_buckets(entry["buckets"]) if entry is not None else {}
        handle.seek(offset)
        consumed = 0
        fragment = b""
        for raw_line in handle:
            if not raw_line.endswith(b"\n"):
                fragment = raw_line
                break
            consumed += len(raw_line)
            _fold_gate_effectiveness_line(buckets, raw_line)
        new_offset = offset + consumed
        guard_start = max(0, new_offset - _GATE_DAILY_GUARD_BYTES)
        handle.seek(guard_start)
        new_guard = handle.read(new_offset - guard_start)
        _GATE_DAILY_CACHE[key] = {
            "identity": identity,
            "offset": new_offset,
            "guard": new_guard,
            "buckets": _copy_gate_buckets(buckets),
        }
    if fragment:
        # An unterminated final line still counts now but is re-read once complete.
        _fold_gate_effectiveness_line(buckets, fragment)
    return _gate_effectiveness_daily_rows(buckets)


def summarize_gate_effectiveness(
    path: Path,
    *,
    gate_log_path: Path | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
    }
    resolved_gate_log = (
        Path(gate_log_path)
        if gate_log_path is not None
        else path.parent / "gate_effectiveness.jsonl"
    )
    summary["gate_log_path"] = str(resolved_gate_log)
    summary["gate_log_exists"] = bool(resolved_gate_log.exists())
    summary["daily_gate_stats"] = []
    if resolved_gate_log.exists():
        try:
            summary["daily_gate_stats"] = _summarize_gate_effectiveness_daily(
                resolved_gate_log
            )
        except AI_TRADING_FALLBACK_EXCEPTIONS:
            summary["daily_gate_stats"] = []
    if not path.exists():
        return summary

    payload = _load_json(path)
    if not isinstance(payload, dict):
        summary["valid"] = False
        return summary

    total_records = int(payload.get("total_records", 0) or 0)
    accepted_records = int(payload.get("total_accepted_records", 0) or 0)
    rejected_records = int(payload.get("total_rejected_records", 0) or 0)
    gate_totals_root = payload.get("gate_root_totals")
    gate_totals_raw = (
        gate_totals_root
        if isinstance(gate_totals_root, Mapping)
        else payload.get("gate_totals", {})
    )
    gate_attribution_root = payload.get("gate_root_attribution")
    gate_attribution = (
        gate_attribution_root
        if isinstance(gate_attribution_root, Mapping)
        else payload.get("gate_attribution", {})
    )
    top_gates_source = (
        "gate_root_totals" if isinstance(gate_totals_root, Mapping) else "gate_totals"
    )
    top_gates: list[dict[str, Any]] = []
    if isinstance(gate_totals_raw, Mapping):
        ranked = sorted(
            (
                (str(name), int(count or 0))
                for name, count in gate_totals_raw.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        top_gates = [{"gate": name, "count": count} for name, count in ranked[:10]]
    top_rejection_gates = _top_rejection_gates_from_attribution(
        gate_attribution if isinstance(gate_attribution, Mapping) else None,
        fallback_top_gates=top_gates,
        limit=10,
    )
    rejection_concentration = _rejection_concentration_rows(
        top_rejection_gates,
        rejected_records=int(rejected_records),
        limit=5,
    )
    top_rejection_concentration_ratio = (
        _as_float(rejection_concentration[0].get("ratio"))
        if rejection_concentration
        else None
    )
    top_rejection_concentration_gate = (
        str(rejection_concentration[0].get("gate") or "")
        if rejection_concentration
        else None
    )

    acceptance_rate = 0.0
    if total_records > 0:
        acceptance_rate = accepted_records / total_records

    summary.update(
        {
            "valid": True,
            "total_records": total_records,
            "accepted_records": accepted_records,
            "rejected_records": rejected_records,
            "acceptance_rate": acceptance_rate,
            "total_expected_net_edge_bps": _as_float(
                payload.get("total_expected_net_edge_bps")
            ),
            "top_gates": top_gates,
            "top_rejection_gates": top_rejection_gates,
            "top_rejection_reasons_by_count": top_rejection_gates,
            "rejection_concentration": rejection_concentration,
            "top_rejection_concentration_ratio": top_rejection_concentration_ratio,
            "top_rejection_concentration_gate": top_rejection_concentration_gate,
            "top_gates_source": top_gates_source,
            "top_negative_gates": _top_negative_attr(payload, "gate_attribution"),
            "top_negative_gate_roots": _top_negative_attr(
                payload,
                "gate_root_attribution",
            ),
            "top_negative_symbols": _top_negative_attr(payload, "symbol_attribution"),
            "top_negative_regimes": _top_negative_attr(payload, "regime_attribution"),
        }
    )
    return summary


def summarize_execution_vs_alpha(
    *,
    trade_summary: Mapping[str, Any],
    gate_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize realized edge, expected edge, and estimated execution drag."""

    total_entry_notional = _as_float(trade_summary.get("total_entry_notional")) or 0.0
    net_pnl = _as_float(trade_summary.get("pnl_sum"))
    realized_net_edge_bps = None
    if net_pnl is not None and total_entry_notional > 0.0:
        realized_net_edge_bps = float(net_pnl / total_entry_notional * 10000.0)
    slippage_drag_bps = _as_float(trade_summary.get("slippage_drag_bps"))
    pre_execution_edge_bps_est = None
    if realized_net_edge_bps is not None and slippage_drag_bps is not None:
        pre_execution_edge_bps_est = float(realized_net_edge_bps + slippage_drag_bps)
    execution_capture_ratio = None
    if (
        realized_net_edge_bps is not None
        and pre_execution_edge_bps_est is not None
        and pre_execution_edge_bps_est > 0.0
    ):
        execution_capture_ratio = float(realized_net_edge_bps / pre_execution_edge_bps_est)
    execution_drag_share = None
    if slippage_drag_bps is not None and pre_execution_edge_bps_est is not None:
        denom = abs(float(pre_execution_edge_bps_est))
        if denom > 0.0:
            execution_drag_share = float(slippage_drag_bps / denom)

    expected_edge_sum_bps = _as_float(gate_summary.get("total_expected_net_edge_bps"))
    accepted_records = _as_int(gate_summary.get("accepted_records")) or 0
    expected_edge_per_accept_bps_raw = None
    if expected_edge_sum_bps is not None and accepted_records > 0:
        expected_edge_per_accept_bps_raw = float(
            expected_edge_sum_bps / float(accepted_records)
        )

    daily_trade_rows_raw = trade_summary.get("daily_expectancy")
    daily_gate_rows_raw = gate_summary.get("daily_gate_stats")
    daily_trade_rows = (
        [dict(row) for row in daily_trade_rows_raw if isinstance(row, Mapping)]
        if isinstance(daily_trade_rows_raw, list)
        else []
    )
    daily_gate_rows = (
        [dict(row) for row in daily_gate_rows_raw if isinstance(row, Mapping)]
        if isinstance(daily_gate_rows_raw, list)
        else []
    )
    trade_by_date = {
        str(row.get("date")): row
        for row in daily_trade_rows
        if str(row.get("date", "")).strip()
    }
    gate_by_date = {
        str(row.get("date")): row
        for row in daily_gate_rows
        if str(row.get("date", "")).strip()
    }
    daily_dates = sorted(set(trade_by_date.keys()) | set(gate_by_date.keys()))
    daily: list[dict[str, Any]] = []
    for date_key in daily_dates:
        trade_row = trade_by_date.get(date_key, {})
        gate_row = gate_by_date.get(date_key, {})
        day_realized = _as_float(trade_row.get("net_edge_bps"))
        day_expected_sum = _as_float(gate_row.get("total_expected_net_edge_bps"))
        day_accepted = _as_int(gate_row.get("accepted_records")) or 0
        day_trades = _as_int(trade_row.get("trades")) or 0
        day_entry_notional = _as_float(trade_row.get("entry_notional")) or 0.0
        day_expected_per_accept = None
        if day_expected_sum is not None and day_accepted > 0:
            day_expected_per_accept = float(day_expected_sum / float(day_accepted))
        daily.append(
            {
                "date": date_key,
                "realized_net_edge_bps": day_realized,
                "expected_edge_per_accept_bps_raw": day_expected_per_accept,
                "expected_edge_per_accept_bps": None,
                "realization_gap_bps": None,
                "edge_realism_gap_ratio": None,
                "trades": int(day_trades),
                "accepted_records": int(day_accepted),
                "entry_notional": float(day_entry_notional),
            }
        )

    clip_cfg = _expected_edge_clip_config()
    clip_min_samples = max(3, int(clip_cfg.get("min_samples", 8.0)))
    clip_abs_cap_bps = float(clip_cfg.get("abs_cap_bps", 250.0))
    lower_q = float(clip_cfg.get("lower_q", 0.05))
    upper_q = float(clip_cfg.get("upper_q", 0.95))
    expected_samples = [
        float(row["expected_edge_per_accept_bps_raw"])
        for row in daily
        if row.get("expected_edge_per_accept_bps_raw") is not None
    ]
    clip_lower_bound_bps = None
    clip_upper_bound_bps = None
    if len(expected_samples) >= clip_min_samples and upper_q > lower_q:
        clip_lower_bound_bps = _percentile(expected_samples, lower_q)
        clip_upper_bound_bps = _percentile(expected_samples, upper_q)
        if (
            clip_lower_bound_bps is not None
            and clip_upper_bound_bps is not None
            and clip_upper_bound_bps < clip_lower_bound_bps
        ):
            clip_lower_bound_bps = None
            clip_upper_bound_bps = None

    def _clip_expected_edge(value: float | None) -> float | None:
        if value is None:
            return None
        clipped = float(value)
        if clip_lower_bound_bps is not None:
            clipped = max(clipped, float(clip_lower_bound_bps))
        if clip_upper_bound_bps is not None:
            clipped = min(clipped, float(clip_upper_bound_bps))
        clipped = max(min(clipped, clip_abs_cap_bps), -clip_abs_cap_bps)
        return float(clipped)

    clipped_accept_weighted_sum = 0.0
    clipped_accept_weight = 0.0
    clipped_notional_weighted_sum = 0.0
    clipped_notional_weight = 0.0
    clip_changed_count = 0

    for row in daily:
        day_expected_raw = _as_float(row.get("expected_edge_per_accept_bps_raw"))
        day_expected_clipped = _clip_expected_edge(day_expected_raw)
        if (
            day_expected_raw is not None
            and day_expected_clipped is not None
            and not math.isclose(
                float(day_expected_raw),
                float(day_expected_clipped),
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        ):
            clip_changed_count += 1
        row["expected_edge_per_accept_bps"] = day_expected_clipped
        day_realized = _as_float(row.get("realized_net_edge_bps"))
        if day_realized is not None and day_expected_clipped is not None:
            row["realization_gap_bps"] = float(day_realized - day_expected_clipped)
            if day_expected_clipped > 0.0:
                row["edge_realism_gap_ratio"] = float(day_realized / day_expected_clipped)
        day_accepted = _as_int(row.get("accepted_records")) or 0
        if day_expected_clipped is not None and day_accepted > 0:
            clipped_accept_weighted_sum += float(day_expected_clipped) * float(day_accepted)
            clipped_accept_weight += float(day_accepted)
        day_notional = _as_float(row.get("entry_notional")) or 0.0
        if day_expected_clipped is not None and day_notional > 0.0:
            clipped_notional_weighted_sum += float(day_expected_clipped) * float(day_notional)
            clipped_notional_weight += float(day_notional)

    expected_edge_per_accept_bps = (
        float(clipped_accept_weighted_sum / clipped_accept_weight)
        if clipped_accept_weight > 0.0
        else expected_edge_per_accept_bps_raw
    )
    expected_edge_per_traded_notional_bps = (
        float(clipped_notional_weighted_sum / clipped_notional_weight)
        if clipped_notional_weight > 0.0
        else None
    )
    expected_edge_for_realism_bps = (
        expected_edge_per_traded_notional_bps
        if expected_edge_per_traded_notional_bps is not None
        else expected_edge_per_accept_bps
    )
    realization_gap_bps = None
    if realized_net_edge_bps is not None and expected_edge_for_realism_bps is not None:
        realization_gap_bps = float(realized_net_edge_bps - expected_edge_for_realism_bps)
    edge_realism_gap_ratio = None
    if (
        realized_net_edge_bps is not None
        and expected_edge_for_realism_bps is not None
        and expected_edge_for_realism_bps > 0.0
    ):
        edge_realism_gap_ratio = float(realized_net_edge_bps / expected_edge_for_realism_bps)

    return {
        "available": bool(
            realized_net_edge_bps is not None
            or expected_edge_for_realism_bps is not None
            or slippage_drag_bps is not None
        ),
        "realized_net_edge_bps": realized_net_edge_bps,
        "pre_execution_edge_bps_est": pre_execution_edge_bps_est,
        "slippage_drag_bps": slippage_drag_bps,
        "execution_capture_ratio": execution_capture_ratio,
        "execution_drag_share": execution_drag_share,
        "expected_edge_per_accept_bps_raw": expected_edge_per_accept_bps_raw,
        "expected_edge_per_accept_bps": expected_edge_per_accept_bps,
        "expected_edge_per_traded_notional_bps": expected_edge_per_traded_notional_bps,
        "expected_edge_for_realism_bps": expected_edge_for_realism_bps,
        "expected_edge_clip": {
            "applied": bool(clip_changed_count > 0),
            "sample_count": int(len(expected_samples)),
            "changed_samples": int(clip_changed_count),
            "lower_q": float(lower_q),
            "upper_q": float(upper_q),
            "lower_bound_bps": (
                float(clip_lower_bound_bps)
                if clip_lower_bound_bps is not None
                else None
            ),
            "upper_bound_bps": (
                float(clip_upper_bound_bps)
                if clip_upper_bound_bps is not None
                else None
            ),
            "abs_cap_bps": float(clip_abs_cap_bps),
            "method": "winsorized_daily_per_accept_bps",
        },
        "realization_gap_bps": realization_gap_bps,
        "edge_realism_gap_ratio": edge_realism_gap_ratio,
        "daily": daily,
    }


def summarize_post_trade_attribution_ledger(
    *,
    trade_summary: Mapping[str, Any],
    gate_summary: Mapping[str, Any],
    execution_vs_alpha: Mapping[str, Any],
) -> dict[str, Any]:
    """Build daily attribution separating alpha error, execution error, and gate over-blocking."""

    _ = trade_summary
    realized_net_edge_bps = _as_float(execution_vs_alpha.get("realized_net_edge_bps"))
    pre_execution_edge_bps = _as_float(execution_vs_alpha.get("pre_execution_edge_bps_est"))
    expected_edge_bps = _as_float(execution_vs_alpha.get("expected_edge_for_realism_bps"))
    accepted_records = max(0, _as_int(gate_summary.get("accepted_records")) or 0)
    rejected_records = max(0, _as_int(gate_summary.get("rejected_records")) or 0)
    total_records = max(0, _as_int(gate_summary.get("total_records")) or 0)

    alpha_error_bps = None
    if pre_execution_edge_bps is not None and expected_edge_bps is not None:
        alpha_error_bps = float(pre_execution_edge_bps - expected_edge_bps)
    execution_error_bps = None
    if realized_net_edge_bps is not None and pre_execution_edge_bps is not None:
        execution_error_bps = float(realized_net_edge_bps - pre_execution_edge_bps)
    gate_overblocking_opportunity_bps = None
    expected_per_accept = _as_float(execution_vs_alpha.get("expected_edge_per_accept_bps"))
    if expected_per_accept is not None and accepted_records > 0 and rejected_records > 0:
        gate_overblocking_opportunity_bps = float(
            expected_per_accept * (float(rejected_records) / float(max(1, accepted_records)))
        )
    rejection_ratio = (
        float(rejected_records) / float(max(1, total_records))
        if total_records > 0
        else None
    )
    decomposition_residual_bps = None
    if (
        alpha_error_bps is not None
        and execution_error_bps is not None
        and realized_net_edge_bps is not None
        and expected_edge_bps is not None
    ):
        decomposition_residual_bps = float(
            (realized_net_edge_bps - expected_edge_bps)
            - (alpha_error_bps + execution_error_bps)
        )

    daily_exec = execution_vs_alpha.get("daily")
    daily_rows_exec = (
        [dict(row) for row in daily_exec if isinstance(row, Mapping)]
        if isinstance(daily_exec, list)
        else []
    )
    gate_daily_raw = gate_summary.get("daily_gate_stats")
    gate_daily_rows = (
        [dict(row) for row in gate_daily_raw if isinstance(row, Mapping)]
        if isinstance(gate_daily_raw, list)
        else []
    )
    gate_daily_by_date = {
        str(row.get("date")): row
        for row in gate_daily_rows
        if str(row.get("date", "")).strip()
    }
    daily_scorecard: list[dict[str, Any]] = []
    for row in daily_rows_exec:
        day = str(row.get("date", "")).strip()
        if not day:
            continue
        gate_row = gate_daily_by_date.get(day, {})
        day_expected = _as_float(row.get("expected_edge_per_accept_bps"))
        day_realized = _as_float(row.get("realized_net_edge_bps"))
        day_pre_execution = None
        day_slippage_drag = _as_float(execution_vs_alpha.get("slippage_drag_bps"))
        if day_realized is not None and day_slippage_drag is not None:
            day_pre_execution = float(day_realized + day_slippage_drag)
        day_alpha_error = None
        if day_pre_execution is not None and day_expected is not None:
            day_alpha_error = float(day_pre_execution - day_expected)
        day_execution_error = None
        if day_realized is not None and day_pre_execution is not None:
            day_execution_error = float(day_realized - day_pre_execution)
        day_accepted = max(0, _as_int(gate_row.get("accepted_records")) or 0)
        day_rejected = max(0, _as_int(gate_row.get("rejected_records")) or 0)
        day_gate_overblocking = None
        if day_expected is not None and day_accepted > 0 and day_rejected > 0:
            day_gate_overblocking = float(
                day_expected * (float(day_rejected) / float(max(1, day_accepted)))
            )
        daily_scorecard.append(
            {
                "date": day,
                "realized_net_edge_bps": day_realized,
                "expected_edge_bps": day_expected,
                "pre_execution_edge_bps_est": day_pre_execution,
                "alpha_error_bps": day_alpha_error,
                "execution_error_bps": day_execution_error,
                "gate_overblocking_opportunity_bps": day_gate_overblocking,
                "accepted_records": day_accepted,
                "rejected_records": day_rejected,
            }
        )

    return {
        "available": bool(
            expected_edge_bps is not None
            or realized_net_edge_bps is not None
            or gate_overblocking_opportunity_bps is not None
        ),
        "alpha_error_bps": alpha_error_bps,
        "execution_error_bps": execution_error_bps,
        "gate_overblocking_opportunity_bps": gate_overblocking_opportunity_bps,
        "realized_net_edge_bps": realized_net_edge_bps,
        "expected_edge_bps": expected_edge_bps,
        "pre_execution_edge_bps_est": pre_execution_edge_bps,
        "accepted_records": int(accepted_records),
        "rejected_records": int(rejected_records),
        "rejection_ratio": rejection_ratio,
        "decomposition_residual_bps": decomposition_residual_bps,
        "daily_scorecard": daily_scorecard,
    }


def summarize_oms_event_tca() -> dict[str, Any]:
    """Return event-driven TCA summary derived from immutable OMS events."""

    enabled = bool(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_EVENT_TCA_ENABLED",
            False,
            cast=bool,
        )
    )
    if not enabled:
        return {"enabled": False, "available": False}

    database_url = str(
        get_env("DATABASE_URL", "", cast=str, resolve_aliases=False) or ""
    ).strip()
    intent_store_path = str(
        get_env(
            "AI_TRADING_OMS_INTENT_STORE_PATH",
            "",
            cast=str,
            resolve_aliases=False,
        )
        or ""
    ).strip()
    lookback_days = _as_int(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_EVENT_TCA_LOOKBACK_DAYS",
            None,
            cast=int,
        )
    )
    limit = _as_int(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_EVENT_TCA_LIMIT",
            50000,
            cast=int,
        )
    )
    timeout_seconds = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_EVENT_TCA_TIMEOUT_SECONDS",
            5.0,
            cast=float,
        )
    )
    if timeout_seconds is None or timeout_seconds <= 0.0:
        timeout_seconds = 5.0
    try:
        from ai_trading.tca.event_analytics import summarize_oms_event_tca

        completed, payload = _bounded_runtime_report_call(
            fn=lambda: summarize_oms_event_tca(
                database_url=(database_url or None),
                intent_store_path=(intent_store_path or None),
                lookback_days=(
                    int(lookback_days)
                    if lookback_days is not None and lookback_days >= 0
                    else None
                ),
                limit=max(1, int(limit if limit is not None else 50000)),
            ),
            timeout_seconds=float(timeout_seconds),
        )
        if not completed:
            return {
                "enabled": True,
                "available": False,
                "error": f"oms_event_tca_timeout_after_{float(timeout_seconds):.3f}s",
            }
        if isinstance(payload, Exception):
            raise payload
        summary = dict(payload) if isinstance(payload, Mapping) else {}
        summary["enabled"] = True
        summary["available"] = True
        return summary
    except AI_TRADING_FALLBACK_EXCEPTIONS as exc:
        return {"enabled": True, "available": False, "error": str(exc)}


def summarize_oms_invariants() -> dict[str, Any]:
    """Return OMS reconciliation invariant summary for go/no-go gating."""

    enabled = bool(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_INVARIANTS_ENABLED",
            _default_fail_closed_outside_tests(),
            cast=bool,
        )
    )
    if not enabled:
        return {"enabled": False, "available": False}

    database_url = str(
        get_env("DATABASE_URL", "", cast=str, resolve_aliases=False) or ""
    ).strip()
    intent_store_path = str(
        get_env(
            "AI_TRADING_OMS_INTENT_STORE_PATH",
            "",
            cast=str,
            resolve_aliases=False,
        )
        or ""
    ).strip()
    limit = _as_int(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_INVARIANTS_LIMIT",
            5000,
            cast=int,
        )
    )
    timeout_seconds = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_INVARIANTS_TIMEOUT_SECONDS",
            5.0,
            cast=float,
        )
    )
    if timeout_seconds is None or timeout_seconds <= 0.0:
        timeout_seconds = 5.0
    try:
        from ai_trading.oms.invariants import evaluate_oms_reconciliation_invariants

        completed, payload = _bounded_runtime_report_call(
            fn=lambda: evaluate_oms_reconciliation_invariants(
                database_url=(database_url or None),
                intent_store_path=(intent_store_path or None),
                limit=max(1, int(limit if limit is not None else 5000)),
            ),
            timeout_seconds=float(timeout_seconds),
        )
        if not completed:
            return {
                "enabled": True,
                "available": False,
                "ok": False,
                "reason": "oms_invariants_timeout",
                "error": f"oms_invariants_timeout_after_{float(timeout_seconds):.3f}s",
            }
        if isinstance(payload, Exception):
            raise payload
        summary = dict(payload) if isinstance(payload, Mapping) else {}
        summary["enabled"] = True
        summary["available"] = True
        return summary
    except _RUNTIME_REPORT_FALLBACK_EXC as exc:
        return {
            "enabled": True,
            "available": False,
            "ok": False,
            "reason": "oms_invariants_unavailable",
            "error": str(exc),
        }


def summarize_oms_lifecycle_parity() -> dict[str, Any]:
    """Return OMS lifecycle parity invariant summary for go/no-go gating."""

    enabled = bool(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_LIFECYCLE_PARITY_ENABLED",
            _default_fail_closed_outside_tests(),
            cast=bool,
        )
    )
    if not enabled:
        return {"enabled": False, "available": False}

    database_url = str(
        get_env("DATABASE_URL", "", cast=str, resolve_aliases=False) or ""
    ).strip()
    intent_store_path = str(
        get_env(
            "AI_TRADING_OMS_INTENT_STORE_PATH",
            "",
            cast=str,
            resolve_aliases=False,
        )
        or ""
    ).strip()
    limit = _as_int(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_LIFECYCLE_PARITY_LIMIT",
            5000,
            cast=int,
        )
    )
    timeout_seconds = _as_float(
        get_env(
            "AI_TRADING_RUNTIME_PERF_OMS_LIFECYCLE_PARITY_TIMEOUT_SECONDS",
            5.0,
            cast=float,
        )
    )
    if timeout_seconds is None or timeout_seconds <= 0.0:
        timeout_seconds = 5.0
    try:
        from ai_trading.oms.invariants import evaluate_oms_lifecycle_parity_invariants

        completed, payload = _bounded_runtime_report_call(
            fn=lambda: evaluate_oms_lifecycle_parity_invariants(
                database_url=(database_url or None),
                intent_store_path=(intent_store_path or None),
                limit=max(1, int(limit if limit is not None else 5000)),
            ),
            timeout_seconds=float(timeout_seconds),
        )
        if not completed:
            return {
                "enabled": True,
                "available": False,
                "ok": False,
                "reason": "oms_lifecycle_parity_timeout",
                "error": f"oms_lifecycle_parity_timeout_after_{float(timeout_seconds):.3f}s",
            }
        if isinstance(payload, Exception):
            raise payload
        summary = dict(payload) if isinstance(payload, Mapping) else {}
        summary["enabled"] = True
        summary["available"] = True
        return summary
    except _RUNTIME_REPORT_FALLBACK_EXC as exc:
        return {
            "enabled": True,
            "available": False,
            "ok": False,
            "reason": "oms_lifecycle_parity_unavailable",
            "error": str(exc),
        }


def build_report(
    *,
    trade_history_path: Path,
    gate_summary_path: Path,
    tca_path: Path | None = None,
    gate_log_path: Path | None = None,
    fill_events_path: Path | None = None,
    verified_position_evidence_path: Path | None = None,
    edge_realism_state_path: Path | None = None,
    policy_ablation_state_path: Path | None = None,
    policy_runtime_toggles_path: Path | None = None,
    uncertainty_capital_state_path: Path | None = None,
    counterfactual_state_path: Path | None = None,
    allow_trusted_pickle: bool = False,
) -> dict[str, Any]:
    trade_summary = summarize_trade_history(
        trade_history_path,
        tca_path=tca_path,
        fill_events_path=fill_events_path,
        verified_position_evidence_path=verified_position_evidence_path,
        allow_trusted_pickle=allow_trusted_pickle,
    )
    gate_summary = summarize_gate_effectiveness(
        gate_summary_path,
        gate_log_path=gate_log_path,
    )
    resolved_edge_realism_path = (
        Path(edge_realism_state_path)
        if edge_realism_state_path is not None
        else resolve_runtime_artifact_path(
            _env_text(
                "AI_TRADING_RUNTIME_PERF_EDGE_REALISM_STATE_PATH",
                _env_text("AI_TRADING_EDGE_REALISM_STATE_PATH", _DEFAULT_EDGE_REALISM_STATE_PATH),
            ),
            default_relative=_DEFAULT_EDGE_REALISM_STATE_PATH,
        )
    )
    resolved_policy_ablation_path = (
        Path(policy_ablation_state_path)
        if policy_ablation_state_path is not None
        else resolve_runtime_artifact_path(
            _env_text(
                "AI_TRADING_RUNTIME_PERF_POLICY_ABLATION_STATE_PATH",
                _env_text(
                    "AI_TRADING_POLICY_ABLATION_STATE_PATH",
                    _DEFAULT_POLICY_ABLATION_STATE_PATH,
                ),
            ),
            default_relative=_DEFAULT_POLICY_ABLATION_STATE_PATH,
        )
    )
    resolved_policy_runtime_toggles_path = (
        Path(policy_runtime_toggles_path)
        if policy_runtime_toggles_path is not None
        else resolve_runtime_artifact_path(
            _env_text(
                "AI_TRADING_RUNTIME_PERF_POLICY_RUNTIME_TOGGLES_PATH",
                _env_text(
                    "AI_TRADING_POLICY_RUNTIME_TOGGLES_PATH",
                    _DEFAULT_POLICY_RUNTIME_TOGGLES_PATH,
                ),
            ),
            default_relative=_DEFAULT_POLICY_RUNTIME_TOGGLES_PATH,
        )
    )
    resolved_uncertainty_capital_path = (
        Path(uncertainty_capital_state_path)
        if uncertainty_capital_state_path is not None
        else resolve_runtime_artifact_path(
            _env_text(
                "AI_TRADING_RUNTIME_PERF_UNCERTAINTY_CAPITAL_STATE_PATH",
                _env_text(
                    "AI_TRADING_UNCERTAINTY_CAPITAL_STATE_PATH",
                    _DEFAULT_UNCERTAINTY_CAPITAL_STATE_PATH,
                ),
            ),
            default_relative=_DEFAULT_UNCERTAINTY_CAPITAL_STATE_PATH,
        )
    )
    resolved_counterfactual_path = (
        Path(counterfactual_state_path)
        if counterfactual_state_path is not None
        else resolve_runtime_artifact_path(
            _env_text(
                "AI_TRADING_RUNTIME_PERF_COUNTERFACTUAL_STATE_PATH",
                _env_text(
                    "AI_TRADING_COUNTERFACTUAL_STATE_PATH",
                    _DEFAULT_COUNTERFACTUAL_STATE_PATH,
                ),
            ),
            default_relative=_DEFAULT_COUNTERFACTUAL_STATE_PATH,
        )
    )
    execution_vs_alpha = summarize_execution_vs_alpha(
        trade_summary=trade_summary,
        gate_summary=gate_summary,
    )
    post_trade_attribution_ledger = summarize_post_trade_attribution_ledger(
        trade_summary=trade_summary,
        gate_summary=gate_summary,
        execution_vs_alpha=execution_vs_alpha,
    )
    expected_edge_clip_raw = execution_vs_alpha.get("expected_edge_clip")
    expected_edge_clip = (
        dict(expected_edge_clip_raw)
        if isinstance(expected_edge_clip_raw, Mapping)
        else None
    )
    expected_edge_for_realism_bps = _as_float(
        execution_vs_alpha.get("expected_edge_for_realism_bps")
    )
    expected_edge_per_filled_trade_bps = _as_float(
        execution_vs_alpha.get("expected_edge_per_traded_notional_bps")
    )
    if expected_edge_per_filled_trade_bps is None:
        expected_edge_per_filled_trade_bps = expected_edge_for_realism_bps
    oms_lifecycle_parity = summarize_oms_lifecycle_parity()
    report_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "report_schema_version": 3,
        "trade_history": trade_summary,
        "gate_effectiveness": gate_summary,
        "execution_vs_alpha": execution_vs_alpha,
        "post_trade_attribution_ledger": post_trade_attribution_ledger,
        "oms_event_tca": summarize_oms_event_tca(),
        "oms_invariants": summarize_oms_invariants(),
        "oms_lifecycle_parity": oms_lifecycle_parity,
        "replay_live_parity_gate": summarize_replay_live_parity_gate(
            oms_lifecycle_parity=oms_lifecycle_parity,
        ),
        "edge_realism": summarize_edge_realism_state(resolved_edge_realism_path),
        "policy_ablation": summarize_policy_ablation_state(
            resolved_policy_ablation_path
        ),
        "policy_runtime_toggles": summarize_policy_runtime_toggles(
            resolved_policy_runtime_toggles_path
        ),
        "uncertainty_capital": summarize_uncertainty_capital_state(
            resolved_uncertainty_capital_path
        ),
        "counterfactual_learning": summarize_counterfactual_learning_state(
            resolved_counterfactual_path
        ),
        # Flatten key execution-edge realism fields for compatibility with
        # runtime snapshots and Slack alert consumers.
        "expected_edge_for_realism_bps": expected_edge_for_realism_bps,
        "expected_edge_per_filled_trade_bps": expected_edge_per_filled_trade_bps,
        "expected_edge_clip": expected_edge_clip,
        "expected_edge_clip_bps": (
            _as_float(expected_edge_clip.get("abs_cap_bps"))
            if expected_edge_clip is not None
            else None
        ),
        "realized_net_edge_bps": _as_float(
            execution_vs_alpha.get("realized_net_edge_bps")
        ),
        "realization_gap_bps": _as_float(
            execution_vs_alpha.get("realization_gap_bps")
        ),
        "edge_realism_gap_ratio": _as_float(
            execution_vs_alpha.get("edge_realism_gap_ratio")
        ),
    }
    return report_payload


def evaluate_go_no_go(
    report: Mapping[str, Any],
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    threshold_map = dict(thresholds or {})

    min_closed_trades_raw = _as_int(threshold_map.get("min_closed_trades"))
    min_closed_trades = max(
        0, int(min_closed_trades_raw if min_closed_trades_raw is not None else 50)
    )
    min_profit_factor = _as_float(threshold_map.get("min_profit_factor"))
    if min_profit_factor is None:
        min_profit_factor = 1.0
    profit_factor_min_losses = _as_int(threshold_map.get("profit_factor_min_losses"))
    if profit_factor_min_losses is None:
        profit_factor_min_losses = 0
    profit_factor_min_losses = max(0, int(profit_factor_min_losses))
    profit_factor_min_gross_loss_pnl = _as_float(
        threshold_map.get("profit_factor_min_gross_loss_pnl")
    )
    if profit_factor_min_gross_loss_pnl is None:
        profit_factor_min_gross_loss_pnl = 0.0
    profit_factor_min_gross_loss_pnl = max(0.0, float(profit_factor_min_gross_loss_pnl))
    min_win_rate = _as_float(threshold_map.get("min_win_rate"))
    if min_win_rate is None:
        min_win_rate = 0.52
    min_win_rate = max(0.0, min(1.0, float(min_win_rate)))
    min_win_rate_confidence_floor = _as_float(
        threshold_map.get("min_win_rate_confidence_floor")
    )
    if min_win_rate_confidence_floor is None:
        min_win_rate_confidence_floor = _as_float(
            threshold_map.get("min_win_rate_confidence")
        )
    if min_win_rate_confidence_floor is None:
        min_win_rate_confidence_floor = 0.0
    min_win_rate_confidence_floor = max(
        0.0, min(1.0, float(min_win_rate_confidence_floor))
    )
    win_rate_confidence_z = _as_float(threshold_map.get("win_rate_confidence_z"))
    win_rate_confidence_level = _as_float(
        threshold_map.get("win_rate_confidence_level")
    )
    if win_rate_confidence_z is None and win_rate_confidence_level is not None:
        win_rate_confidence_z = _confidence_z_from_level(win_rate_confidence_level)
    if win_rate_confidence_z is None:
        win_rate_confidence_z = 0.0
    win_rate_confidence_z = max(0.0, float(win_rate_confidence_z))
    win_rate_confidence_min_trades = _as_int(
        threshold_map.get("win_rate_confidence_min_trades")
    )
    if win_rate_confidence_min_trades is None:
        win_rate_confidence_min_trades = 0
    win_rate_confidence_min_trades = max(0, int(win_rate_confidence_min_trades))
    min_net_pnl = _as_float(threshold_map.get("min_net_pnl"))
    if min_net_pnl is None:
        min_net_pnl = 0.0
    min_acceptance_rate = _as_float(threshold_map.get("min_acceptance_rate"))
    if min_acceptance_rate is None:
        min_acceptance_rate = 0.02
    min_acceptance_rate = max(0.0, min(1.0, float(min_acceptance_rate)))
    min_expected_net_edge_bps = _as_float(
        threshold_map.get("min_expected_net_edge_bps")
    )
    if min_expected_net_edge_bps is None:
        min_expected_net_edge_bps = -50.0
    min_used_days = _as_int(threshold_map.get("min_used_days"))
    if min_used_days is None:
        min_used_days = 0
    min_used_days = max(0, int(min_used_days))
    lookback_days = _as_int(threshold_map.get("lookback_days"))
    if lookback_days is None:
        lookback_days = 0
    lookback_days = max(0, int(lookback_days))
    requested_trade_fill_source = _normalise_trade_fill_source(
        threshold_map.get("trade_fill_source", "auto_live")
    )
    trade_fill_source = requested_trade_fill_source
    auto_live_min_closed_trades_raw = _as_int(
        threshold_map.get("auto_live_min_closed_trades")
    )
    auto_live_min_closed_trades = max(
        1,
        int(
            auto_live_min_closed_trades_raw
            if auto_live_min_closed_trades_raw is not None
            else 150
        ),
    )
    auto_live_min_used_days_raw = _as_int(
        threshold_map.get("auto_live_min_used_days")
    )
    auto_live_min_used_days = max(
        1,
        int(
            auto_live_min_used_days_raw
            if auto_live_min_used_days_raw is not None
            else max(min_used_days, 1)
        ),
    )
    auto_live_min_available_days_raw = _as_int(
        threshold_map.get("auto_live_min_available_days")
    )
    auto_live_min_available_days = max(
        1,
        int(
            auto_live_min_available_days_raw
            if auto_live_min_available_days_raw is not None
            else auto_live_min_used_days
        ),
    )
    auto_live_fail_closed_raw = threshold_map.get("auto_live_fail_closed")
    if isinstance(auto_live_fail_closed_raw, str):
        auto_live_fail_closed = auto_live_fail_closed_raw.strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    elif auto_live_fail_closed_raw is None:
        auto_live_fail_closed = True
    else:
        auto_live_fail_closed = bool(auto_live_fail_closed_raw)
    exclude_reconcile_backfill_from_metrics = _as_bool(
        threshold_map.get("exclude_reconcile_backfill_from_metrics")
    )
    if exclude_reconcile_backfill_from_metrics is None:
        exclude_reconcile_backfill_from_metrics = True
    require_pnl_available = bool(
        threshold_map.get("require_pnl_available", True)
    )
    require_profit_factor_gate = bool(
        threshold_map.get("require_profit_factor_gate", False)
    )
    require_gate_valid = bool(threshold_map.get("require_gate_valid", True))
    require_open_position_reconciliation = bool(
        threshold_map.get("require_open_position_reconciliation", True)
    )
    max_open_position_delta_ratio = _as_float(
        threshold_map.get("max_open_position_delta_ratio")
    )
    if max_open_position_delta_ratio is None:
        max_open_position_delta_ratio = 0.2
    max_open_position_delta_ratio = max(0.0, float(max_open_position_delta_ratio))
    max_open_position_delta_ratio_hard = _as_float(
        threshold_map.get("max_open_position_delta_ratio_hard")
    )
    if max_open_position_delta_ratio_hard is None:
        max_open_position_delta_ratio_hard = max(
            0.5,
            float(max_open_position_delta_ratio) * 1.5,
        )
    max_open_position_delta_ratio_hard = max(
        0.0,
        float(max_open_position_delta_ratio_hard),
    )
    max_open_position_mismatch_count = _as_int(
        threshold_map.get("max_open_position_mismatch_count")
    )
    if max_open_position_mismatch_count is None:
        max_open_position_mismatch_count = 25
    max_open_position_mismatch_count = max(0, int(max_open_position_mismatch_count))
    max_open_position_abs_delta_qty = _as_float(
        threshold_map.get("max_open_position_abs_delta_qty")
    )
    if max_open_position_abs_delta_qty is None:
        max_open_position_abs_delta_qty = 50.0
    max_open_position_abs_delta_qty = max(0.0, float(max_open_position_abs_delta_qty))
    max_slippage_drag_bps = _as_float(threshold_map.get("max_slippage_drag_bps"))
    if max_slippage_drag_bps is None:
        max_slippage_drag_bps = 18.0
    max_slippage_drag_bps = max(0.0, float(max_slippage_drag_bps))
    min_execution_capture_ratio = _as_float(
        threshold_map.get("min_execution_capture_ratio")
    )
    if min_execution_capture_ratio is None:
        min_execution_capture_ratio = 0.08
    min_execution_capture_ratio = max(
        0.0,
        min(1.0, float(min_execution_capture_ratio)),
    )
    require_oms_invariants = bool(
        threshold_map.get("require_oms_invariants", False)
    )
    max_oms_invariant_violations = _as_int(
        threshold_map.get("max_oms_invariant_violations")
    )
    if max_oms_invariant_violations is None:
        max_oms_invariant_violations = 0
    max_oms_invariant_violations = max(0, int(max_oms_invariant_violations))
    require_oms_lifecycle_parity = bool(
        threshold_map.get("require_oms_lifecycle_parity", False)
    )
    require_replay_live_parity_gate = bool(
        threshold_map.get("require_replay_live_parity_gate", False)
    )
    max_oms_lifecycle_parity_violations = _as_int(
        threshold_map.get("max_oms_lifecycle_parity_violations")
    )
    if max_oms_lifecycle_parity_violations is None:
        max_oms_lifecycle_parity_violations = 0
    max_oms_lifecycle_parity_violations = max(
        0,
        int(max_oms_lifecycle_parity_violations),
    )
    require_oms_event_tca = bool(
        threshold_map.get("require_oms_event_tca", False)
    )
    min_event_tca_filled_events = _as_int(
        threshold_map.get("min_event_tca_filled_events")
    )
    if min_event_tca_filled_events is None:
        min_event_tca_filled_events = 25
    min_event_tca_filled_events = max(0, int(min_event_tca_filled_events))
    max_event_tca_submit_reject_rate_pct = _as_float(
        threshold_map.get("max_event_tca_submit_reject_rate_pct")
    )
    if max_event_tca_submit_reject_rate_pct is None:
        max_event_tca_submit_reject_rate_pct = 5.0
    max_event_tca_submit_reject_rate_pct = max(
        0.0, float(max_event_tca_submit_reject_rate_pct)
    )
    max_event_tca_p90_slippage_bps = _as_float(
        threshold_map.get("max_event_tca_p90_slippage_bps")
    )
    if max_event_tca_p90_slippage_bps is None:
        max_event_tca_p90_slippage_bps = 25.0
    max_event_tca_p90_slippage_bps = max(0.0, float(max_event_tca_p90_slippage_bps))
    min_event_tca_parent_summary_events = _as_int(
        threshold_map.get("min_event_tca_parent_summary_events")
    )
    if min_event_tca_parent_summary_events is None:
        min_event_tca_parent_summary_events = 0
    min_event_tca_parent_summary_events = max(
        0,
        int(min_event_tca_parent_summary_events),
    )
    max_event_tca_parent_retry_per_order = _as_float(
        threshold_map.get("max_event_tca_parent_retry_per_order")
    )
    if max_event_tca_parent_retry_per_order is None:
        max_event_tca_parent_retry_per_order = 3.0
    max_event_tca_parent_retry_per_order = max(
        0.0,
        float(max_event_tca_parent_retry_per_order),
    )
    max_event_tca_parent_failed_slices_per_order = _as_float(
        threshold_map.get("max_event_tca_parent_failed_slices_per_order")
    )
    if max_event_tca_parent_failed_slices_per_order is None:
        max_event_tca_parent_failed_slices_per_order = 1.0
    max_event_tca_parent_failed_slices_per_order = max(
        0.0,
        float(max_event_tca_parent_failed_slices_per_order),
    )
    min_event_tca_parent_avg_success_ratio = _as_float(
        threshold_map.get("min_event_tca_parent_avg_success_ratio")
    )
    if min_event_tca_parent_avg_success_ratio is None:
        min_event_tca_parent_avg_success_ratio = 0.7
    min_event_tca_parent_avg_success_ratio = max(
        0.0,
        min(1.0, float(min_event_tca_parent_avg_success_ratio)),
    )
    max_event_tca_parent_avg_arrival_slippage_bps = _as_float(
        threshold_map.get("max_event_tca_parent_avg_arrival_slippage_bps")
    )
    if max_event_tca_parent_avg_arrival_slippage_bps is None:
        max_event_tca_parent_avg_arrival_slippage_bps = 25.0
    max_event_tca_parent_avg_arrival_slippage_bps = max(
        0.0,
        float(max_event_tca_parent_avg_arrival_slippage_bps),
    )

    trade = report.get("trade_history", {})
    if not isinstance(trade, Mapping):
        trade = {}
    gate = report.get("gate_effectiveness", {})
    if not isinstance(gate, Mapping):
        gate = {}

    auto_live_context: dict[str, Any] = {
        "enabled": requested_trade_fill_source == "auto_live",
        "requested": requested_trade_fill_source,
        "selected": trade_fill_source,
        "used_live": False,
        "reason": "not_requested",
    }
    if requested_trade_fill_source == "auto_live":
        rows_by_source = trade.get("daily_trade_stats_by_fill_source")
        live_rows: list[dict[str, Any]] = []
        if isinstance(rows_by_source, Mapping):
            candidate_rows = rows_by_source.get("live")
            if isinstance(candidate_rows, list):
                live_rows = [
                    dict(row) for row in candidate_rows if isinstance(row, Mapping)
                ]

        live_rows_used = live_rows
        live_available_days = 0
        live_used_days = 0
        if lookback_days > 0:
            live_rows_used, live_available_days = _select_recent_daily_rows(
                live_rows,
                lookback_days=lookback_days,
            )
            live_used_days = len(live_rows_used)
        else:
            live_available_days = len(
                {
                    str(row.get("date"))
                    for row in live_rows
                    if str(row.get("date", "")).strip()
                }
            )
            live_used_days = live_available_days

        live_aggregated = _aggregate_trade_metric_rows(live_rows_used)
        live_closed_trades = int(live_aggregated.get("closed_trades", 0) or 0)
        live_has_pnl = bool(trade.get("pnl_available")) and live_closed_trades > 0
        live_sufficient = bool(
            live_has_pnl
            and live_closed_trades >= auto_live_min_closed_trades
            and live_used_days >= auto_live_min_used_days
            and live_available_days >= auto_live_min_available_days
        )
        if live_sufficient:
            trade_fill_source = "live"
            auto_live_reason = "live_sufficient"
        elif auto_live_fail_closed:
            trade_fill_source = "live"
            auto_live_reason = "live_insufficient_fail_closed"
        else:
            trade_fill_source = "all"
            auto_live_reason = "live_insufficient_fallback_all"
        auto_live_context = {
            "enabled": True,
            "requested": requested_trade_fill_source,
            "selected": trade_fill_source,
            "used_live": bool(live_sufficient),
            "reason": auto_live_reason,
            "fail_closed": bool(auto_live_fail_closed),
            "lookback_days": int(lookback_days),
            "thresholds": {
                "min_closed_trades": int(auto_live_min_closed_trades),
                "min_used_days": int(auto_live_min_used_days),
                "min_available_days": int(auto_live_min_available_days),
            },
            "observed": {
                "closed_trades": int(live_closed_trades),
                "used_days": int(live_used_days),
                "available_days": int(live_available_days),
                "pnl_available": bool(live_has_pnl),
            },
        }

    pnl_available = bool(trade.get("pnl_available"))
    closed_trades = _as_int(trade.get("closed_trades"))
    if closed_trades is None:
        closed_trades = _as_int(trade.get("pnl_records")) or 0
    wins_count = _as_int(trade.get("wins"))
    losses_count = _as_int(trade.get("losses"))
    gross_loss_pnl = _as_float(trade.get("gross_loss_pnl"))
    profit_factor = _as_float(trade.get("profit_factor"))
    win_rate = _as_float(trade.get("win_rate")) or 0.0
    net_pnl = _as_float(trade.get("pnl_sum")) or 0.0
    gate_valid = bool(gate.get("valid"))
    acceptance_rate = _as_float(gate.get("acceptance_rate"))
    expected_net_edge_bps = _as_float(gate.get("total_expected_net_edge_bps"))
    accepted_records = _as_int(gate.get("accepted_records")) or 0
    trade_metric_scope: dict[str, Any] = {
        "mode": "full_history",
        "fill_source": trade_fill_source,
    }
    gate_metric_scope: dict[str, Any] = {"mode": "full_history"}
    trade_used_days = 0
    gate_used_days = 0

    source_trade_rows: list[Mapping[str, Any]] | None = None
    if trade_fill_source != "all":
        rows_by_source = trade.get("daily_trade_stats_by_fill_source")
        if isinstance(rows_by_source, Mapping):
            candidate_rows = rows_by_source.get(trade_fill_source)
            if isinstance(candidate_rows, list):
                source_trade_rows = [
                    row for row in candidate_rows if isinstance(row, Mapping)
                ]
        if source_trade_rows:
            aggregated = _aggregate_trade_metric_rows(source_trade_rows)
            closed_trades = int(aggregated["closed_trades"])
            wins_count = int(aggregated["wins"])
            losses_count = int(aggregated["losses"])
            gross_loss_pnl = float(aggregated["gross_loss_pnl"])
            profit_factor = _as_float(aggregated["profit_factor"])
            win_rate = float(aggregated["win_rate"])
            net_pnl = float(aggregated["net_pnl"])
            pnl_available = bool(trade.get("pnl_available")) and closed_trades > 0
            trade_metric_scope = {
                "mode": "full_history",
                "fill_source": trade_fill_source,
                "available_days": len(
                    {
                        str(row.get("date"))
                        for row in source_trade_rows
                        if str(row.get("date", "")).strip()
                    }
                ),
            }
        else:
            source_counts = trade.get("closed_trades_by_fill_source")
            source_pnl = trade.get("pnl_by_fill_source")
            if isinstance(source_counts, Mapping):
                closed_trades = (
                    _as_int(source_counts.get(trade_fill_source))
                    or 0
                )
            if isinstance(source_pnl, Mapping):
                net_pnl = (
                    _as_float(source_pnl.get(trade_fill_source))
                    or 0.0
                )
            wins_count = None
            losses_count = None
            gross_loss_pnl = None
            win_rate = 0.0
            profit_factor = None
            pnl_available = bool(trade.get("pnl_available")) and int(closed_trades) > 0
            trade_metric_scope = {
                "mode": "full_history_fallback",
                "fill_source": trade_fill_source,
                "reason": "daily_trade_stats_by_fill_source_unavailable",
            }
    elif bool(exclude_reconcile_backfill_from_metrics):
        rows_by_source = trade.get("daily_trade_stats_by_fill_source")
        filtered_rows: list[Mapping[str, Any]] = []
        if isinstance(rows_by_source, Mapping):
            for source_name, candidate_rows in rows_by_source.items():
                if _normalise_fill_source(source_name) == "reconcile_backfill":
                    continue
                if not isinstance(candidate_rows, list):
                    continue
                filtered_rows.extend(
                    row for row in candidate_rows if isinstance(row, Mapping)
                )
        if filtered_rows:
            source_trade_rows = filtered_rows
            aggregated = _aggregate_trade_metric_rows(source_trade_rows)
            closed_trades = int(aggregated["closed_trades"])
            wins_count = int(aggregated["wins"])
            losses_count = int(aggregated["losses"])
            gross_loss_pnl = float(aggregated["gross_loss_pnl"])
            profit_factor = _as_float(aggregated["profit_factor"])
            win_rate = float(aggregated["win_rate"])
            net_pnl = float(aggregated["net_pnl"])
            pnl_available = bool(trade.get("pnl_available")) and closed_trades > 0
            trade_metric_scope = {
                "mode": "full_history",
                "fill_source": "all",
                "excluded_fill_sources": ["reconcile_backfill"],
                "available_days": len(
                    {
                        str(row.get("date"))
                        for row in source_trade_rows
                        if str(row.get("date", "")).strip()
                    }
                ),
            }

    if lookback_days > 0:
        trade_rows_source: Any = (
            source_trade_rows
            if source_trade_rows is not None
            else trade.get("daily_trade_stats")
        )
        recent_trade_rows, trade_available_days = _select_recent_daily_rows(
            trade_rows_source,
            lookback_days=lookback_days,
        )
        if recent_trade_rows:
            trade_used_days = int(len(recent_trade_rows))
            aggregated = _aggregate_trade_metric_rows(recent_trade_rows)
            closed_trades = int(aggregated["closed_trades"])
            wins_count = int(aggregated["wins"])
            losses_count = int(aggregated["losses"])
            gross_loss_pnl = float(aggregated["gross_loss_pnl"])
            win_rate = float(aggregated["win_rate"])
            profit_factor = _as_float(aggregated["profit_factor"])
            net_pnl = float(aggregated["net_pnl"])
            pnl_available = bool(trade.get("pnl_available")) and closed_trades > 0
            trade_metric_scope = {
                "mode": "rolling_days",
                "fill_source": trade_fill_source,
                "lookback_days": int(lookback_days),
                "available_days": int(trade_available_days),
                "used_days": trade_used_days,
                "start_date": str(recent_trade_rows[0].get("date")),
                "end_date": str(recent_trade_rows[-1].get("date")),
            }
        else:
            trade_metric_scope = {
                "mode": "full_history_fallback",
                "fill_source": trade_fill_source,
                "lookback_days": int(lookback_days),
                "reason": (
                    "daily_trade_stats_by_fill_source_unavailable"
                    if trade_fill_source != "all"
                    else "daily_trade_stats_unavailable"
                ),
            }

        recent_gate_rows, gate_available_days = _select_recent_daily_rows(
            gate.get("daily_gate_stats"),
            lookback_days=lookback_days,
        )
        if recent_gate_rows:
            gate_used_days = int(len(recent_gate_rows))
            total_records_window = sum(
                max(0, _as_int(row.get("total_records")) or 0)
                for row in recent_gate_rows
            )
            accepted_records_window = sum(
                max(0, _as_int(row.get("accepted_records")) or 0)
                for row in recent_gate_rows
            )
            acceptance_rate = (
                (accepted_records_window / total_records_window)
                if total_records_window > 0
                else None
            )
            expected_net_edge_bps = sum(
                _as_float(row.get("total_expected_net_edge_bps")) or 0.0
                for row in recent_gate_rows
            )
            accepted_records = int(accepted_records_window)
            gate_metric_scope = {
                "mode": "rolling_days",
                "lookback_days": int(lookback_days),
                "available_days": int(gate_available_days),
                "used_days": gate_used_days,
                "start_date": str(recent_gate_rows[0].get("date")),
                "end_date": str(recent_gate_rows[-1].get("date")),
                "window_total_records": int(total_records_window),
                "window_accepted_records": int(accepted_records_window),
            }
        else:
            gate_metric_scope = {
                "mode": "full_history_fallback",
                "lookback_days": int(lookback_days),
                "reason": "daily_gate_stats_unavailable",
            }
    else:
        trade_rows = (
            source_trade_rows
            if source_trade_rows is not None
            else trade.get("daily_trade_stats")
        )
        if isinstance(trade_rows, list):
            trade_used_days = len({str(row.get("date")) for row in trade_rows if isinstance(row, Mapping)})
        gate_rows = gate.get("daily_gate_stats")
        if isinstance(gate_rows, list):
            gate_used_days = len({str(row.get("date")) for row in gate_rows if isinstance(row, Mapping)})

    enforce_used_days = bool(lookback_days > 0 and min_used_days > 0)
    slippage_drag_bps = _as_float(trade.get("slippage_drag_bps"))
    execution_attribution_raw = report.get("execution_vs_alpha")
    execution_attribution = (
        dict(execution_attribution_raw)
        if isinstance(execution_attribution_raw, Mapping)
        else {}
    )
    expected_net_edge_bps_raw_sum = expected_net_edge_bps
    expected_net_edge_per_accept_bps = (
        float(expected_net_edge_bps_raw_sum) / float(accepted_records)
        if expected_net_edge_bps_raw_sum is not None and accepted_records > 0
        else None
    )
    rolling_gate_scope = bool(
        lookback_days > 0 and gate_metric_scope.get("mode") == "rolling_days"
    )

    def _expected_edge_scope_matches(raw_scope: Any) -> bool:
        if not rolling_gate_scope or not isinstance(raw_scope, Mapping):
            return False
        scope = dict(raw_scope)
        mode = str(scope.get("mode") or scope.get("scope") or "").strip().lower()
        if mode not in {"rolling_days", "lookback_days", "rolling_window"}:
            return False
        scope_lookback = _as_int(scope.get("lookback_days"))
        if scope_lookback is None:
            scope_lookback = _as_int(scope.get("days"))
        if scope_lookback is not None and int(scope_lookback) != int(lookback_days):
            return False
        for key in ("start_date", "end_date"):
            expected_day = _normalise_iso_date(gate_metric_scope.get(key))
            observed_day = _normalise_iso_date(scope.get(key))
            if expected_day and observed_day and expected_day != observed_day:
                return False
        return True

    report_expected_edge_scope = report.get("expected_edge_metric_scope")
    if not isinstance(report_expected_edge_scope, Mapping):
        report_expected_edge_scope = report.get("expected_edge_scope")
    execution_expected_edge_scope = execution_attribution.get("expected_edge_metric_scope")
    if not isinstance(execution_expected_edge_scope, Mapping):
        execution_expected_edge_scope = execution_attribution.get("metric_scope")
    if not isinstance(execution_expected_edge_scope, Mapping):
        execution_expected_edge_scope = execution_attribution.get("scope")
    report_expected_edge_same_scope = _expected_edge_scope_matches(
        report_expected_edge_scope
    ) or _expected_edge_scope_matches(execution_expected_edge_scope)
    execution_expected_edge_same_scope = _expected_edge_scope_matches(
        execution_expected_edge_scope
    )

    expected_net_edge_bps = None
    expected_net_edge_source = "unavailable"
    report_expected_edge_bps = _as_float(report.get("expected_edge_per_filled_trade_bps"))
    if report_expected_edge_bps is not None and (
        not rolling_gate_scope or report_expected_edge_same_scope
    ):
        expected_net_edge_bps = report_expected_edge_bps
        expected_net_edge_source = "execution_vs_alpha_per_fill"
    if expected_net_edge_bps is None and (
        not rolling_gate_scope or execution_expected_edge_same_scope
    ):
        expected_net_edge_bps = _as_float(
            execution_attribution.get("expected_edge_per_traded_notional_bps")
        )
        if expected_net_edge_bps is None:
            expected_net_edge_bps = _as_float(
                execution_attribution.get("expected_edge_for_realism_bps")
            )
        if expected_net_edge_bps is not None:
            expected_net_edge_source = "execution_vs_alpha_per_fill"
    if expected_net_edge_bps is None:
        expected_net_edge_bps = expected_net_edge_per_accept_bps
        expected_net_edge_source = (
            "gate_per_accept_rolling" if rolling_gate_scope else "gate_per_accept"
        )
    if expected_net_edge_bps is None:
        expected_net_edge_bps = expected_net_edge_bps_raw_sum
        expected_net_edge_source = (
            "gate_sum_rolling_fallback"
            if rolling_gate_scope
            else "gate_sum_fallback"
        )
    execution_capture_ratio = _as_float(
        execution_attribution.get("execution_capture_ratio")
    )
    execution_drag_share = _as_float(execution_attribution.get("execution_drag_share"))
    open_position_reconciliation_raw = trade.get("open_position_reconciliation")
    open_position_reconciliation = (
        dict(open_position_reconciliation_raw)
        if isinstance(open_position_reconciliation_raw, Mapping)
        else {}
    )
    reconciliation_available = bool(open_position_reconciliation.get("available"))
    reconciliation_ratio = _as_float(
        open_position_reconciliation.get("abs_delta_ratio")
    )
    if reconciliation_ratio is None:
        reconciliation_ratio = 0.0
    reconciliation_max_abs_delta_qty = _as_float(
        open_position_reconciliation.get("max_abs_delta_qty")
    ) or 0.0
    reconciliation_mismatch_count = (
        _as_int(open_position_reconciliation.get("symbol_mismatch_count")) or 0
    )
    reconciliation_ratio_soft_ok = bool(
        reconciliation_ratio <= float(max_open_position_delta_ratio)
    )
    reconciliation_ratio_hard_ok = bool(
        reconciliation_ratio <= float(max_open_position_delta_ratio_hard)
    )
    reconciliation_abs_ok = bool(
        reconciliation_max_abs_delta_qty <= float(max_open_position_abs_delta_qty)
    )
    reconciliation_mismatch_ok = bool(
        reconciliation_mismatch_count <= int(max_open_position_mismatch_count)
    )
    # Ratio can spike when gross exposure is light. Keep absolute/mismatch
    # constraints as the primary gate and treat ratio as a hard guardrail.
    reconciliation_consistent = bool(
        reconciliation_abs_ok
        and reconciliation_mismatch_ok
        and reconciliation_ratio_hard_ok
    )
    slippage_drag_ok = bool(
        slippage_drag_bps is None or slippage_drag_bps <= float(max_slippage_drag_bps)
    )
    execution_capture_ratio_ok = bool(
        execution_capture_ratio is None
        or execution_capture_ratio >= float(min_execution_capture_ratio)
    )
    oms_invariants_raw = report.get("oms_invariants")
    oms_invariants = (
        dict(oms_invariants_raw)
        if isinstance(oms_invariants_raw, Mapping)
        else {}
    )
    oms_invariants_enabled = bool(oms_invariants.get("enabled", bool(oms_invariants)))
    oms_invariants_available = bool(
        oms_invariants.get("available", oms_invariants_enabled)
    )
    oms_invariants_total_violations = max(
        0,
        _as_int(oms_invariants.get("total_violations")) or 0,
    )
    oms_invariants_ok_raw = _as_bool(oms_invariants.get("ok"))
    oms_invariants_ok = (
        bool(oms_invariants_ok_raw)
        if oms_invariants_ok_raw is not None
        else bool(
            oms_invariants_available
            and oms_invariants_total_violations
            <= int(max_oms_invariant_violations)
        )
    )
    oms_invariants_consistent = bool(
        oms_invariants_ok
        and oms_invariants_total_violations <= int(max_oms_invariant_violations)
    )
    oms_lifecycle_parity_raw = report.get("oms_lifecycle_parity")
    oms_lifecycle_parity = (
        dict(oms_lifecycle_parity_raw)
        if isinstance(oms_lifecycle_parity_raw, Mapping)
        else {}
    )
    oms_lifecycle_parity_enabled = bool(
        oms_lifecycle_parity.get("enabled", bool(oms_lifecycle_parity))
    )
    oms_lifecycle_parity_available = bool(
        oms_lifecycle_parity.get("available", oms_lifecycle_parity_enabled)
    )
    oms_lifecycle_parity_total_violations = max(
        0,
        _as_int(oms_lifecycle_parity.get("total_violations")) or 0,
    )
    oms_lifecycle_parity_ok_raw = _as_bool(oms_lifecycle_parity.get("ok"))
    oms_lifecycle_parity_ok = (
        bool(oms_lifecycle_parity_ok_raw)
        if oms_lifecycle_parity_ok_raw is not None
        else bool(
            oms_lifecycle_parity_available
            and oms_lifecycle_parity_total_violations
            <= int(max_oms_lifecycle_parity_violations)
        )
    )
    oms_lifecycle_parity_consistent = bool(
        oms_lifecycle_parity_ok
        and oms_lifecycle_parity_total_violations
        <= int(max_oms_lifecycle_parity_violations)
    )

    oms_event_tca_raw = report.get("oms_event_tca")
    oms_event_tca = (
        dict(oms_event_tca_raw)
        if isinstance(oms_event_tca_raw, Mapping)
        else {}
    )
    oms_event_tca_enabled = bool(oms_event_tca.get("enabled", bool(oms_event_tca)))
    oms_event_tca_available = bool(
        oms_event_tca.get("available", oms_event_tca_enabled)
    )
    event_tca_filled_events = max(0, _as_int(oms_event_tca.get("filled_events")) or 0)
    event_tca_submit_reject_rate_pct = _as_float(
        oms_event_tca.get("submit_reject_rate_pct")
    )
    event_tca_p90_slippage_bps = _as_float(oms_event_tca.get("p90_slippage_bps"))
    event_tca_submit_reject_rate_ok = bool(
        event_tca_submit_reject_rate_pct is None
        or event_tca_submit_reject_rate_pct
        <= float(max_event_tca_submit_reject_rate_pct)
    )
    event_tca_p90_slippage_ok = bool(
        event_tca_p90_slippage_bps is None
        or event_tca_p90_slippage_bps <= float(max_event_tca_p90_slippage_bps)
    )
    event_tca_fill_count_ok = bool(
        int(event_tca_filled_events) >= int(min_event_tca_filled_events)
    )
    parent_scope_rows_raw = oms_event_tca.get("parent_execution_kpis_by_scope")
    parent_scope_rows = (
        [dict(row) for row in parent_scope_rows_raw if isinstance(row, Mapping)]
        if isinstance(parent_scope_rows_raw, list)
        else []
    )
    parent_execution_summary_events = max(
        0,
        _as_int(oms_event_tca.get("parent_execution_summary_events")) or 0,
    )
    if parent_execution_summary_events <= 0 and parent_scope_rows:
        parent_execution_summary_events = int(len(parent_scope_rows))
    parent_orders_total = 0
    parent_retry_count_total = 0.0
    parent_failed_slices_total = 0.0
    parent_success_ratio_weight = 0
    parent_success_ratio_weighted_sum = 0.0
    parent_arrival_slippage_weight = 0
    parent_arrival_slippage_weighted_sum = 0.0
    parent_scope_threshold_breach_count = 0
    for row in parent_scope_rows:
        parent_orders = max(0, _as_int(row.get("parent_orders")) or 0)
        if parent_orders <= 0:
            parent_orders = 1
        parent_orders_total += int(parent_orders)
        parent_retry_count_total += float(_as_float(row.get("retry_count")) or 0.0)
        parent_failed_slices_total += float(_as_float(row.get("failed_slices")) or 0.0)
        row_success_ratio = _as_float(row.get("avg_success_ratio"))
        if row_success_ratio is not None:
            parent_success_ratio_weight += int(parent_orders)
            parent_success_ratio_weighted_sum += (
                float(row_success_ratio) * float(parent_orders)
            )
        row_arrival_slippage = _as_float(row.get("avg_arrival_slippage_bps"))
        row_arrival_slippage_samples = max(
            0,
            _as_int(row.get("arrival_slippage_sample_count")) or 0,
        )
        if row_arrival_slippage is not None:
            slippage_weight = row_arrival_slippage_samples or int(parent_orders)
            parent_arrival_slippage_weight += int(slippage_weight)
            parent_arrival_slippage_weighted_sum += (
                float(row_arrival_slippage) * float(slippage_weight)
            )
        row_breach = False
        if (
            row_success_ratio is not None
            and float(row_success_ratio) < float(min_event_tca_parent_avg_success_ratio)
        ):
            row_breach = True
        if (
            row_arrival_slippage is not None
            and float(row_arrival_slippage)
            > float(max_event_tca_parent_avg_arrival_slippage_bps)
        ):
            row_breach = True
        if row_breach:
            parent_scope_threshold_breach_count += 1
    event_tca_parent_retry_per_order = (
        float(parent_retry_count_total) / float(parent_orders_total)
        if parent_orders_total > 0
        else None
    )
    event_tca_parent_failed_slices_per_order = (
        float(parent_failed_slices_total) / float(parent_orders_total)
        if parent_orders_total > 0
        else None
    )
    event_tca_parent_avg_success_ratio = (
        float(parent_success_ratio_weighted_sum) / float(parent_success_ratio_weight)
        if parent_success_ratio_weight > 0
        else None
    )
    event_tca_parent_avg_arrival_slippage_bps = (
        float(parent_arrival_slippage_weighted_sum)
        / float(parent_arrival_slippage_weight)
        if parent_arrival_slippage_weight > 0
        else None
    )
    event_tca_parent_summary_event_count_ok = bool(
        int(parent_execution_summary_events)
        >= int(min_event_tca_parent_summary_events)
    )
    event_tca_parent_retry_ok = bool(
        event_tca_parent_retry_per_order is None
        or event_tca_parent_retry_per_order
        <= float(max_event_tca_parent_retry_per_order)
    )
    event_tca_parent_failed_slices_ok = bool(
        event_tca_parent_failed_slices_per_order is None
        or event_tca_parent_failed_slices_per_order
        <= float(max_event_tca_parent_failed_slices_per_order)
    )
    event_tca_parent_success_ratio_ok = bool(
        event_tca_parent_avg_success_ratio is None
        or event_tca_parent_avg_success_ratio
        >= float(min_event_tca_parent_avg_success_ratio)
    )
    event_tca_parent_arrival_slippage_ok = bool(
        event_tca_parent_avg_arrival_slippage_bps is None
        or event_tca_parent_avg_arrival_slippage_bps
        <= float(max_event_tca_parent_avg_arrival_slippage_bps)
    )
    event_tca_parent_execution_consistent = bool(
        event_tca_parent_summary_event_count_ok
        and event_tca_parent_retry_ok
        and event_tca_parent_failed_slices_ok
        and event_tca_parent_success_ratio_ok
        and event_tca_parent_arrival_slippage_ok
    )
    oms_event_tca_consistent = bool(
        event_tca_submit_reject_rate_ok
        and event_tca_p90_slippage_ok
        and event_tca_fill_count_ok
        and event_tca_parent_execution_consistent
    )
    replay_live_parity_gate_raw = report.get("replay_live_parity_gate")
    replay_live_parity_gate = (
        dict(replay_live_parity_gate_raw)
        if isinstance(replay_live_parity_gate_raw, Mapping)
        else {}
    )
    replay_live_parity_gate_enabled = bool(
        replay_live_parity_gate.get("enabled", bool(replay_live_parity_gate))
    )
    replay_live_parity_gate_available = bool(
        replay_live_parity_gate.get("available", replay_live_parity_gate_enabled)
    )
    replay_live_parity_gate_ok = bool(
        replay_live_parity_gate.get("ok", replay_live_parity_gate_available)
    )
    replay_live_parity_gate_reason = str(
        replay_live_parity_gate.get("reason") or ""
    ).strip()
    confidence_enabled = bool(
        float(min_win_rate_confidence_floor) > 0.0 and float(win_rate_confidence_z) > 0.0
    )
    wins_for_confidence = (
        int(wins_count)
        if wins_count is not None
        else (
            int(round(float(win_rate) * float(closed_trades)))
            if int(closed_trades) > 0
            else 0
        )
    )
    wins_for_confidence = max(0, min(int(wins_for_confidence), int(closed_trades)))
    win_rate_confidence_lower_bound = _wilson_lower_bound(
        wins_for_confidence,
        int(closed_trades),
        float(win_rate_confidence_z),
    )
    if not confidence_enabled:
        win_rate_confidence_passes = True
        win_rate_confidence_reason = "disabled"
    elif int(closed_trades) < int(win_rate_confidence_min_trades):
        win_rate_confidence_passes = True
        win_rate_confidence_reason = "insufficient_trades"
    elif win_rate_confidence_lower_bound is None:
        win_rate_confidence_passes = False
        win_rate_confidence_reason = "insufficient_samples"
    else:
        win_rate_confidence_passes = bool(
            float(win_rate_confidence_lower_bound) >= float(min_win_rate_confidence_floor)
        )
        win_rate_confidence_reason = (
            "ok" if win_rate_confidence_passes else "win_rate_confidence_gate"
        )

    derived_losses = int(closed_trades) - int(wins_for_confidence)
    if losses_count is None:
        losses_count = max(0, int(derived_losses))
    else:
        losses_count = max(0, int(losses_count))
    if gross_loss_pnl is None:
        gross_loss_pnl = 0.0
    gross_loss_pnl = max(0.0, float(gross_loss_pnl))
    profit_factor_reliable = bool(
        profit_factor is not None
        and int(losses_count) >= int(profit_factor_min_losses)
        and float(gross_loss_pnl) >= float(profit_factor_min_gross_loss_pnl)
    )
    profit_factor_reason = "ok"
    if profit_factor is None:
        profit_factor_reason = "missing"
    elif not profit_factor_reliable:
        profit_factor_reason = "unstable_denominator"
    elif float(profit_factor) < float(min_profit_factor):
        profit_factor_reason = "below_threshold"

    checks = {
        "pnl_available": (pnl_available if require_pnl_available else True),
        "trade_used_days": (
            int(trade_used_days) >= int(min_used_days)
            if enforce_used_days
            else True
        ),
        "gate_used_days": (
            int(gate_used_days) >= int(min_used_days)
            if enforce_used_days
            else True
        ),
        "closed_trades": int(closed_trades) >= int(min_closed_trades),
        "profit_factor": (
            (
                True
                if str(profit_factor_reason) == "unstable_denominator"
                else (
                    profit_factor is not None
                    and float(profit_factor) >= float(min_profit_factor)
                )
            )
            if (require_pnl_available and require_profit_factor_gate)
            else True
        ),
        "win_rate": (
            (float(win_rate) >= float(min_win_rate))
            if require_pnl_available
            else True
        ),
        "win_rate_confidence": (
            bool(win_rate_confidence_passes)
            if require_pnl_available
            else True
        ),
        "net_pnl": (
            (float(net_pnl) >= float(min_net_pnl))
            if require_pnl_available
            else True
        ),
        "gate_valid": (gate_valid if require_gate_valid else True),
        "acceptance_rate": (
            (acceptance_rate is not None and acceptance_rate >= float(min_acceptance_rate))
            if gate_valid
            else (not require_gate_valid)
        ),
        "expected_net_edge_bps": (
            (
                expected_net_edge_bps is not None
                and expected_net_edge_bps >= float(min_expected_net_edge_bps)
            )
            if gate_valid
            else (not require_gate_valid)
        ),
        "slippage_drag_bps": (
            slippage_drag_ok
            if require_pnl_available
            else True
        ),
        "execution_capture_ratio": (
            execution_capture_ratio_ok
            if require_pnl_available
            else True
        ),
        "open_position_reconciliation_available": (
            reconciliation_available
            if require_open_position_reconciliation
            else True
        ),
        "open_position_reconciliation_consistent": (
            reconciliation_consistent
            if (reconciliation_available and require_open_position_reconciliation)
            else (not require_open_position_reconciliation)
        ),
        "oms_invariants_available": (
            oms_invariants_available
            if require_oms_invariants
            else True
        ),
        "oms_invariants_consistent": (
            oms_invariants_consistent
            if (oms_invariants_available and require_oms_invariants)
            else (not require_oms_invariants)
        ),
        "oms_lifecycle_parity_available": (
            oms_lifecycle_parity_available
            if require_oms_lifecycle_parity
            else True
        ),
        "oms_lifecycle_parity_consistent": (
            oms_lifecycle_parity_consistent
            if (oms_lifecycle_parity_available and require_oms_lifecycle_parity)
            else (not require_oms_lifecycle_parity)
        ),
        "replay_live_parity_gate_available": (
            replay_live_parity_gate_available
            if require_replay_live_parity_gate
            else True
        ),
        "replay_live_parity_gate_consistent": (
            replay_live_parity_gate_ok
            if (replay_live_parity_gate_available and require_replay_live_parity_gate)
            else (not require_replay_live_parity_gate)
        ),
        "oms_event_tca_available": (
            oms_event_tca_available
            if require_oms_event_tca
            else True
        ),
        "oms_event_tca_consistent": (
            oms_event_tca_consistent
            if (oms_event_tca_available and require_oms_event_tca)
            else (not require_oms_event_tca)
        ),
        "oms_event_tca_parent_execution_consistent": (
            event_tca_parent_execution_consistent
            if (oms_event_tca_available and require_oms_event_tca)
            else (not require_oms_event_tca)
        ),
    }
    if requested_trade_fill_source == "auto_live" and bool(auto_live_fail_closed):
        checks["live_samples_sufficient"] = bool(auto_live_context.get("used_live", False))

    failed_checks = [name for name, passed in checks.items() if not bool(passed)]
    return {
        "gate_passed": all(bool(value) for value in checks.values()),
        "checks": checks,
        "failed_checks": failed_checks,
        "thresholds": {
            "min_closed_trades": int(min_closed_trades),
            "min_profit_factor": float(min_profit_factor),
            "profit_factor_min_losses": int(profit_factor_min_losses),
            "profit_factor_min_gross_loss_pnl": float(
                profit_factor_min_gross_loss_pnl
            ),
            "min_win_rate": float(min_win_rate),
            "min_win_rate_confidence_floor": float(min_win_rate_confidence_floor),
            "win_rate_confidence_z": float(win_rate_confidence_z),
            "win_rate_confidence_level": (
                float(win_rate_confidence_level)
                if win_rate_confidence_level is not None
                else None
            ),
            "win_rate_confidence_min_trades": int(win_rate_confidence_min_trades),
            "min_net_pnl": float(min_net_pnl),
            "min_acceptance_rate": float(min_acceptance_rate),
            "min_expected_net_edge_bps": float(min_expected_net_edge_bps),
            "min_used_days": int(min_used_days),
            "lookback_days": int(lookback_days),
            "trade_fill_source": trade_fill_source,
            "requested_trade_fill_source": requested_trade_fill_source,
            "auto_live_min_closed_trades": int(auto_live_min_closed_trades),
            "auto_live_min_used_days": int(auto_live_min_used_days),
            "auto_live_min_available_days": int(auto_live_min_available_days),
            "auto_live_fail_closed": bool(auto_live_fail_closed),
            "exclude_reconcile_backfill_from_metrics": bool(
                exclude_reconcile_backfill_from_metrics
            ),
            "require_pnl_available": bool(require_pnl_available),
            "require_profit_factor_gate": bool(require_profit_factor_gate),
            "require_gate_valid": bool(require_gate_valid),
            "require_open_position_reconciliation": bool(
                require_open_position_reconciliation
            ),
            "max_open_position_delta_ratio": float(max_open_position_delta_ratio),
            "max_open_position_delta_ratio_hard": float(
                max_open_position_delta_ratio_hard
            ),
            "max_open_position_mismatch_count": int(max_open_position_mismatch_count),
            "max_open_position_abs_delta_qty": float(max_open_position_abs_delta_qty),
            "max_slippage_drag_bps": float(max_slippage_drag_bps),
            "min_execution_capture_ratio": float(min_execution_capture_ratio),
            "require_oms_invariants": bool(require_oms_invariants),
            "max_oms_invariant_violations": int(max_oms_invariant_violations),
            "require_oms_lifecycle_parity": bool(require_oms_lifecycle_parity),
            "require_replay_live_parity_gate": bool(
                require_replay_live_parity_gate
            ),
            "max_oms_lifecycle_parity_violations": int(
                max_oms_lifecycle_parity_violations
            ),
            "require_oms_event_tca": bool(require_oms_event_tca),
            "min_event_tca_filled_events": int(min_event_tca_filled_events),
            "max_event_tca_submit_reject_rate_pct": float(
                max_event_tca_submit_reject_rate_pct
            ),
            "max_event_tca_p90_slippage_bps": float(max_event_tca_p90_slippage_bps),
            "min_event_tca_parent_summary_events": int(
                min_event_tca_parent_summary_events
            ),
            "max_event_tca_parent_retry_per_order": float(
                max_event_tca_parent_retry_per_order
            ),
            "max_event_tca_parent_failed_slices_per_order": float(
                max_event_tca_parent_failed_slices_per_order
            ),
            "min_event_tca_parent_avg_success_ratio": float(
                min_event_tca_parent_avg_success_ratio
            ),
            "max_event_tca_parent_avg_arrival_slippage_bps": float(
                max_event_tca_parent_avg_arrival_slippage_bps
            ),
        },
        "observed": {
            "pnl_available": pnl_available,
            "trade_used_days": int(trade_used_days),
            "gate_used_days": int(gate_used_days),
            "closed_trades": int(closed_trades),
            "wins": int(wins_for_confidence),
            "losses": int(losses_count),
            "gross_loss_pnl": float(gross_loss_pnl),
            "profit_factor": profit_factor,
            "profit_factor_reliable": bool(profit_factor_reliable),
            "profit_factor_reason": str(profit_factor_reason),
            "profit_factor_gate_required": bool(require_profit_factor_gate),
            "win_rate": float(win_rate),
            "win_rate_confidence_enabled": bool(confidence_enabled),
            "win_rate_confidence_reason": str(win_rate_confidence_reason),
            "win_rate_confidence_lower_bound": (
                float(win_rate_confidence_lower_bound)
                if win_rate_confidence_lower_bound is not None
                else None
            ),
            "net_pnl": float(net_pnl),
            "gate_valid": gate_valid,
            "acceptance_rate": acceptance_rate,
            "expected_net_edge_bps": expected_net_edge_bps,
            "expected_net_edge_bps_source": str(expected_net_edge_source),
            "expected_net_edge_bps_raw_sum": expected_net_edge_bps_raw_sum,
            "expected_net_edge_per_accept_bps": expected_net_edge_per_accept_bps,
            "slippage_drag_bps": slippage_drag_bps,
            "execution_capture_ratio": execution_capture_ratio,
            "execution_drag_share": execution_drag_share,
            "open_position_reconciliation_available": bool(reconciliation_available),
            "open_position_reconciliation_ratio": float(reconciliation_ratio),
            "open_position_reconciliation_max_abs_delta_qty": float(
                reconciliation_max_abs_delta_qty
            ),
            "open_position_reconciliation_mismatch_count": int(
                reconciliation_mismatch_count
            ),
            "open_position_reconciliation_ratio_soft_ok": bool(
                reconciliation_ratio_soft_ok
            ),
            "open_position_reconciliation_ratio_hard_ok": bool(
                reconciliation_ratio_hard_ok
            ),
            "open_position_reconciliation_abs_ok": bool(reconciliation_abs_ok),
            "open_position_reconciliation_mismatch_ok": bool(
                reconciliation_mismatch_ok
            ),
            "open_position_reconciliation_consistent": bool(
                reconciliation_consistent
            ),
            "oms_invariants_enabled": bool(oms_invariants_enabled),
            "oms_invariants_available": bool(oms_invariants_available),
            "oms_invariants_ok": bool(oms_invariants_ok),
            "oms_invariants_consistent": bool(oms_invariants_consistent),
            "oms_invariants_total_violations": int(oms_invariants_total_violations),
            "oms_lifecycle_parity_enabled": bool(oms_lifecycle_parity_enabled),
            "oms_lifecycle_parity_available": bool(oms_lifecycle_parity_available),
            "oms_lifecycle_parity_ok": bool(oms_lifecycle_parity_ok),
            "oms_lifecycle_parity_consistent": bool(
                oms_lifecycle_parity_consistent
            ),
            "oms_lifecycle_parity_total_violations": int(
                oms_lifecycle_parity_total_violations
            ),
            "replay_live_parity_gate_enabled": bool(
                replay_live_parity_gate_enabled
            ),
            "replay_live_parity_gate_available": bool(
                replay_live_parity_gate_available
            ),
            "replay_live_parity_gate_ok": bool(replay_live_parity_gate_ok),
            "replay_live_parity_gate_reason": replay_live_parity_gate_reason,
            "oms_event_tca_enabled": bool(oms_event_tca_enabled),
            "oms_event_tca_available": bool(oms_event_tca_available),
            "oms_event_tca_consistent": bool(oms_event_tca_consistent),
            "event_tca_filled_events": int(event_tca_filled_events),
            "event_tca_submit_reject_rate_pct": event_tca_submit_reject_rate_pct,
            "event_tca_p90_slippage_bps": event_tca_p90_slippage_bps,
            "event_tca_submit_reject_rate_ok": bool(event_tca_submit_reject_rate_ok),
            "event_tca_p90_slippage_ok": bool(event_tca_p90_slippage_ok),
            "event_tca_fill_count_ok": bool(event_tca_fill_count_ok),
            "event_tca_parent_summary_events": int(parent_execution_summary_events),
            "event_tca_parent_orders": int(parent_orders_total),
            "event_tca_parent_retry_per_order": event_tca_parent_retry_per_order,
            "event_tca_parent_failed_slices_per_order": (
                event_tca_parent_failed_slices_per_order
            ),
            "event_tca_parent_avg_success_ratio": event_tca_parent_avg_success_ratio,
            "event_tca_parent_avg_arrival_slippage_bps": (
                event_tca_parent_avg_arrival_slippage_bps
            ),
            "event_tca_parent_scope_threshold_breach_count": int(
                parent_scope_threshold_breach_count
            ),
            "event_tca_parent_summary_event_count_ok": bool(
                event_tca_parent_summary_event_count_ok
            ),
            "event_tca_parent_retry_ok": bool(event_tca_parent_retry_ok),
            "event_tca_parent_failed_slices_ok": bool(
                event_tca_parent_failed_slices_ok
            ),
            "event_tca_parent_success_ratio_ok": bool(
                event_tca_parent_success_ratio_ok
            ),
            "event_tca_parent_arrival_slippage_ok": bool(
                event_tca_parent_arrival_slippage_ok
            ),
            "event_tca_parent_execution_consistent": bool(
                event_tca_parent_execution_consistent
            ),
            "trade_fill_source": trade_fill_source,
            "requested_trade_fill_source": requested_trade_fill_source,
            "auto_live_selection": auto_live_context,
            "trade_metric_scope": trade_metric_scope,
            "gate_metric_scope": gate_metric_scope,
        },
    }


def format_text_report(report: dict[str, Any]) -> str:
    trade = report.get("trade_history", {})
    gate = report.get("gate_effectiveness", {})
    attribution = report.get("execution_vs_alpha", {})
    post_trade_ledger = report.get("post_trade_attribution_ledger", {})
    edge_realism = report.get("edge_realism", {})
    policy_ablation = report.get("policy_ablation", {})
    policy_runtime_toggles = report.get("policy_runtime_toggles", {})
    uncertainty_capital = report.get("uncertainty_capital", {})
    lines = [
        "Runtime Performance Report",
        f"- Trade history file: {trade.get('path')} (exists={trade.get('exists')})",
        f"- Gate summary file: {gate.get('path')} (exists={gate.get('exists')})",
    ]

    for day, session in sorted(trade.get("session_accounting", {}).items()):
        net = session["net_pnl"]
        net_label = "fees unverified" if net is None else f"net {net:.4f}"
        lines.append(f"- Paper session {day} before fees {session['gross_pnl']:.4f}, {net_label}")
    if trade.get("pnl_available"):
        if "session_accounting" in trade:
            lines.append("- Historical model metrics below use separate lots and cost assumptions.")
        pnl_basis = str(trade.get("pnl_basis") or "")
        pnl_label = {
            "reported_trade_pnl_fee_unassessed": "Reported pnl sum (fees unassessed)",
            "costed_estimate": "Realized net pnl estimate",
        }.get(pnl_basis, "Realized net pnl sum")
        fee_label = {
            "reported_trade_pnl_fee_unassessed": "Attributed fee cost (coverage unassessed)",
            "costed_estimate": "Estimated fee cost",
        }.get(pnl_basis, "Verified fee cost")
        lines.extend(
            [
                f"- Trade records: {trade.get('records')} (realized={trade.get('pnl_records')} source={trade.get('pnl_source')})",
                f"- {pnl_label}: {trade.get('pnl_sum'):.4f}",
                f"- Win rate: {trade.get('win_rate'):.2%}",
                f"- Profit factor: {trade.get('profit_factor')}",
                f"- {fee_label}: {float(trade.get('total_fee_cost', 0.0) or 0.0):.4f}",
                f"- Total slippage cost: {float(trade.get('total_slippage_cost', 0.0) or 0.0):.4f}",
                (
                    "- Slippage drag (bps): "
                    f"{_as_float(trade.get('slippage_drag_bps'))}"
                ),
                (
                    "- Reconstructed open lots (unrealized): "
                    f"{trade.get('reconstructed_open_lot_count', trade.get('open_lot_count'))}"
                ),
                (
                    "- Reconstructed open symbols: "
                    f"{trade.get('reconstructed_open_position_count', len(trade.get('open_positions') or {}))}"
                ),
            ]
        )
        broker_available = bool(trade.get("broker_open_positions_available"))
        broker_count = _as_int(trade.get("broker_open_position_count")) or 0
        lines.append(
            f"- Broker open positions: {int(broker_count)} (available={broker_available})"
        )
        if not broker_available:
            broker_error = str(trade.get("broker_open_positions_error") or "").strip()
            if broker_error:
                lines.append(f"- Broker positions note: {broker_error}")
        reconciliation = trade.get("open_position_reconciliation")
        if isinstance(reconciliation, Mapping):
            if reconciliation.get("available"):
                lines.append(
                    "- Open-position reconciliation: available=True "
                    f"mismatches={int(_as_int(reconciliation.get('symbol_mismatch_count')) or 0)} "
                    f"max_abs_delta_qty={float(_as_float(reconciliation.get('max_abs_delta_qty')) or 0.0):.4f} "
                    f"abs_delta_ratio={float(_as_float(reconciliation.get('abs_delta_ratio')) or 0.0):.4f}"
                )
            else:
                lines.append(
                    "- Open-position reconciliation: available=False "
                    f"reason={reconciliation.get('reason') or 'unknown'}"
                )
        diagnostic_reconciliation = trade.get("diagnostic_open_position_reconciliation")
        if isinstance(diagnostic_reconciliation, Mapping):
            lines.append(
                "- Diagnostic open-position reconciliation: "
                f"available={bool(diagnostic_reconciliation.get('available'))} "
                "mismatches="
                f"{int(_as_int(diagnostic_reconciliation.get('symbol_mismatch_count')) or 0)}"
            )
        cost_attr = trade.get("cost_attribution")
        if isinstance(cost_attr, Mapping):
            lines.append(
                "- Cost attribution coverage: "
                f"fees={cost_attr.get('fee_attributed_trades')}/{trade.get('closed_trades')} "
                f"slippage={cost_attr.get('slippage_attributed_trades')}/{trade.get('closed_trades')}"
            )
        cost_enrichment = trade.get("cost_enrichment")
        if isinstance(cost_enrichment, Mapping):
            lines.append(
                "- TCA enrichment: "
                f"matched_legs={cost_enrichment.get('matched_legs')} "
                f"enriched_trades={cost_enrichment.get('enriched_trades')}"
            )
        fill_source_counts = trade.get("closed_trades_by_fill_source")
        if isinstance(fill_source_counts, Mapping) and fill_source_counts:
            lines.append(f"- Closed trades by fill source: {dict(fill_source_counts)}")
        top_symbols = (trade.get("top_loss_drivers") or {}).get("symbols", [])
        if top_symbols:
            lines.append("- Top loss symbols:")
            for item in top_symbols:
                lines.append(f"  - {item.get('name')}: {item.get('net_pnl'):.4f}")
        daily = trade.get("daily_expectancy", [])
        if daily:
            lines.append("- Daily expectancy (latest 5):")
            for item in daily[-5:]:
                lines.append(
                    "  - "
                    f"{item.get('date')}: trades={item.get('trades')} "
                    f"net_pnl={item.get('net_pnl'):.4f} "
                    f"net_edge_bps={item.get('net_edge_bps')}"
                )
        source_daily = trade.get("daily_expectancy_by_fill_source")
        if isinstance(source_daily, Mapping) and source_daily:
            live_rows = source_daily.get("live")
            if isinstance(live_rows, list) and live_rows:
                latest_live = live_rows[-1]
                lines.append(
                    "- Daily expectancy live (latest): "
                    f"{latest_live.get('date')} trades={latest_live.get('trades')} "
                    f"net_pnl={latest_live.get('net_pnl'):.4f} "
                    f"net_edge_bps={latest_live.get('net_edge_bps')}"
                )
            reconcile_rows = source_daily.get("reconcile_backfill")
            if isinstance(reconcile_rows, list) and reconcile_rows:
                latest_reconcile = reconcile_rows[-1]
                lines.append(
                    "- Daily expectancy reconcile (latest): "
                    f"{latest_reconcile.get('date')} trades={latest_reconcile.get('trades')} "
                    f"net_pnl={latest_reconcile.get('net_pnl'):.4f} "
                    f"net_edge_bps={latest_reconcile.get('net_edge_bps')}"
                )
    else:
        reason = (
            "incomplete fee evidence"
            if trade.get("closed_trades")
            else "no usable closed-trade records found"
        )
        lines.append(f"- Realized pnl: unavailable ({reason})")

    if gate.get("valid"):
        lines.extend(
            [
                f"- Decisions: total={gate.get('total_records')} accepted={gate.get('accepted_records')} rejected={gate.get('rejected_records')}",
                f"- Acceptance rate: {gate.get('acceptance_rate'):.2%}",
                f"- Expected net edge sum (bps): {gate.get('total_expected_net_edge_bps')}",
            ]
        )
        top_gates = gate.get("top_gates", [])
        if top_gates:
            lines.append("- Top gate counts:")
            for item in top_gates:
                lines.append(f"  - {item.get('gate')}: {item.get('count')}")
        rejection_concentration = gate.get("rejection_concentration", [])
        if isinstance(rejection_concentration, list) and rejection_concentration:
            top_concentration = rejection_concentration[0]
            lines.append(
                "- Top rejection concentration: "
                f"{top_concentration.get('gate')} "
                f"({(float(top_concentration.get('ratio', 0.0)) * 100.0):.1f}% of rejected)"
            )
        top_negative_gates = gate.get("top_negative_gates", [])
        if top_negative_gates:
            lines.append("- Worst expected edge gates:")
            for item in top_negative_gates:
                lines.append(
                    "  - "
                    f"{item.get('name')}: "
                    f"{item.get('expected_net_edge_bps_sum')} bps"
                )

    go_no_go = report.get("go_no_go")
    if isinstance(go_no_go, Mapping):
        lines.append(f"- Go/No-Go gate passed: {bool(go_no_go.get('gate_passed'))}")
        failed = go_no_go.get("failed_checks", [])
        if isinstance(failed, list) and failed:
            lines.append(f"- Failed checks: {', '.join(str(item) for item in failed)}")
    if isinstance(attribution, Mapping) and attribution.get("available"):
        lines.append(
            "- Execution vs alpha: "
            f"realized_edge_bps={attribution.get('realized_net_edge_bps')} "
            f"pre_exec_edge_bps={attribution.get('pre_execution_edge_bps_est')} "
            f"slippage_drag_bps={attribution.get('slippage_drag_bps')} "
            f"capture_ratio={attribution.get('execution_capture_ratio')} "
            f"realism_ratio={attribution.get('edge_realism_gap_ratio')}"
        )
    if isinstance(post_trade_ledger, Mapping) and post_trade_ledger.get("available"):
        lines.append(
            "- Post-trade attribution: "
            f"alpha_error_bps={post_trade_ledger.get('alpha_error_bps')} "
            f"execution_error_bps={post_trade_ledger.get('execution_error_bps')} "
            f"gate_overblocking_opportunity_bps={post_trade_ledger.get('gate_overblocking_opportunity_bps')}"
        )
    if isinstance(edge_realism, Mapping) and bool(edge_realism.get("valid")):
        lines.append(
            "- Edge realism calibration: "
            f"samples={edge_realism.get('global_samples')} "
            f"ratio={edge_realism.get('global_mean_realized_to_expected_ratio')} "
            f"updated_at={edge_realism.get('updated_at')}"
        )
    if isinstance(policy_ablation, Mapping) and bool(policy_ablation.get("valid")):
        lines.append(
            "- Policy ablation diagnostics: "
            f"slices={policy_ablation.get('slice_count')} "
            f"updated_at={policy_ablation.get('updated_at')}"
        )
    if isinstance(policy_runtime_toggles, Mapping) and bool(
        policy_runtime_toggles.get("valid")
    ):
        lines.append(
            "- Policy runtime toggles: "
            f"disabled_slices={policy_runtime_toggles.get('disabled_slice_count')} "
            f"updated_at={policy_runtime_toggles.get('updated_at')}"
        )
    if isinstance(uncertainty_capital, Mapping) and bool(
        uncertainty_capital.get("valid")
    ):
        lines.append(
            "- Uncertainty capital diagnostics: "
            f"score_mean={uncertainty_capital.get('score_mean')} "
            f"scale_mean={uncertainty_capital.get('scale_mean')} "
            f"posterior={uncertainty_capital.get('bayesian_high_score_posterior')}"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize runtime trading performance artifacts."
    )
    parser.add_argument(
        "--trade-history",
        default=None,
        help="Path to canonical trade history (parquet/pickle/json/jsonl/csv).",
    )
    parser.add_argument(
        "--allow-trusted-pickle-read",
        action="store_true",
        help="Permit reading trusted pickle trade artifacts for this report.",
    )
    parser.add_argument(
        "--gate-summary",
        default=None,
        help="Path to gate effectiveness summary json.",
    )
    parser.add_argument(
        "--gate-log-path",
        default=None,
        help="Optional path to per-cycle gate effectiveness jsonl (for rolling checks).",
    )
    parser.add_argument(
        "--tca-path",
        default=None,
        help="Optional path to TCA jsonl for fee/slippage enrichment.",
    )
    parser.add_argument(
        "--fill-events-path",
        default=None,
        help="Optional path to fill events jsonl used for reconciliation.",
    )
    parser.add_argument(
        "--verified-position-evidence-path",
        type=Path,
        default=None,
        help="Optional JSON bundle with broker activities and opening/closing positions.",
    )
    parser.add_argument(
        "--edge-realism-state-path",
        default=None,
        help="Optional path to edge realism state json for calibration diagnostics.",
    )
    parser.add_argument(
        "--policy-ablation-state-path",
        default=None,
        help="Optional path to policy ablation state json.",
    )
    parser.add_argument(
        "--policy-runtime-toggles-path",
        default=None,
        help="Optional path to policy runtime toggles json.",
    )
    parser.add_argument(
        "--uncertainty-capital-state-path",
        default=None,
        help="Optional path to uncertainty capital diagnostics json.",
    )
    parser.add_argument(
        "--counterfactual-state-path",
        default=None,
        help="Optional path to counterfactual learning state json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of text.",
    )
    parser.add_argument(
        "--go-no-go",
        action="store_true",
        help="Evaluate go/no-go criteria and include decision payload.",
    )
    parser.add_argument(
        "--fail-on-no-go",
        action="store_true",
        help="Return exit code 2 when go/no-go criteria fail.",
    )
    parser.add_argument("--min-closed-trades", type=int, default=None)
    parser.add_argument("--min-profit-factor", type=float, default=None)
    parser.add_argument("--min-win-rate", type=float, default=None)
    parser.add_argument("--min-net-pnl", type=float, default=None)
    parser.add_argument("--min-acceptance-rate", type=float, default=None)
    parser.add_argument("--min-expected-net-edge-bps", type=float, default=None)
    parser.add_argument("--min-execution-capture-ratio", type=float, default=None)
    parser.add_argument("--max-slippage-drag-bps", type=float, default=None)
    parser.add_argument("--max-open-position-delta-ratio", type=float, default=None)
    parser.add_argument(
        "--max-open-position-delta-ratio-hard",
        type=float,
        default=None,
    )
    parser.add_argument("--max-open-position-mismatch-count", type=int, default=None)
    parser.add_argument("--max-open-position-abs-delta-qty", type=float, default=None)
    parser.add_argument("--min-used-days", type=int, default=None)
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Rolling trading-day window for go/no-go metrics; 0 or unset uses full history.",
    )
    parser.add_argument(
        "--trade-fill-source",
        default=None,
        help="Optional go/no-go trade fill source selector (all/live/reconcile_backfill).",
    )
    parser.add_argument(
        "--require-gate-valid",
        action="store_true",
        help="Require gate summary validity for go/no-go.",
    )
    parser.add_argument(
        "--require-open-position-reconciliation",
        action="store_true",
        help="Require broker-vs-reconstructed open-position reconciliation checks.",
    )
    parser.add_argument(
        "--allow-missing-pnl",
        action="store_true",
        help="Do not require realized pnl availability for go/no-go.",
    )
    args = parser.parse_args(argv)

    ensure_dotenv_loaded()
    paths = resolve_runtime_report_paths(
        trade_history_path=args.trade_history,
        gate_summary_path=args.gate_summary,
        gate_log_path=args.gate_log_path,
        tca_path=args.tca_path,
        fill_events_path=args.fill_events_path,
        edge_realism_state_path=args.edge_realism_state_path,
        policy_ablation_state_path=args.policy_ablation_state_path,
        policy_runtime_toggles_path=args.policy_runtime_toggles_path,
        uncertainty_capital_state_path=args.uncertainty_capital_state_path,
        counterfactual_state_path=args.counterfactual_state_path,
    )

    report = build_report(
        trade_history_path=Path(
            paths.get("trade_history") or _DEFAULT_TRADE_HISTORY_PATH
        ),
        gate_summary_path=Path(
            paths.get("gate_summary") or _DEFAULT_GATE_SUMMARY_PATH
        ),
        tca_path=(Path(paths["tca"]) if isinstance(paths.get("tca"), Path) else None),
        gate_log_path=(
            Path(paths["gate_log"])
            if isinstance(paths.get("gate_log"), Path)
            else None
        ),
        fill_events_path=(
            Path(paths["fill_events"])
            if isinstance(paths.get("fill_events"), Path)
            else None
        ),
        verified_position_evidence_path=args.verified_position_evidence_path,
        edge_realism_state_path=(
            Path(paths["edge_realism_state"])
            if isinstance(paths.get("edge_realism_state"), Path)
            else None
        ),
        policy_ablation_state_path=(
            Path(paths["policy_ablation_state"])
            if isinstance(paths.get("policy_ablation_state"), Path)
            else None
        ),
        policy_runtime_toggles_path=(
            Path(paths["policy_runtime_toggles"])
            if isinstance(paths.get("policy_runtime_toggles"), Path)
            else None
        ),
        uncertainty_capital_state_path=(
            Path(paths["uncertainty_capital_state"])
            if isinstance(paths.get("uncertainty_capital_state"), Path)
            else None
        ),
        counterfactual_state_path=(
            Path(paths["counterfactual_state"])
            if isinstance(paths.get("counterfactual_state"), Path)
            else None
        ),
        allow_trusted_pickle=bool(args.allow_trusted_pickle_read),
    )
    if args.go_no_go or args.fail_on_no_go:
        thresholds = resolve_runtime_gonogo_thresholds()
        if args.allow_missing_pnl:
            thresholds["require_pnl_available"] = False
        if args.require_gate_valid:
            thresholds["require_gate_valid"] = True
        if args.require_open_position_reconciliation:
            thresholds["require_open_position_reconciliation"] = True
        if args.trade_fill_source is not None:
            thresholds["trade_fill_source"] = str(args.trade_fill_source).strip()
        for key in (
            "min_closed_trades",
            "min_profit_factor",
            "min_win_rate",
            "min_net_pnl",
            "min_acceptance_rate",
            "min_expected_net_edge_bps",
            "min_execution_capture_ratio",
            "max_slippage_drag_bps",
            "max_open_position_delta_ratio",
            "max_open_position_delta_ratio_hard",
            "max_open_position_mismatch_count",
            "max_open_position_abs_delta_qty",
            "min_used_days",
            "lookback_days",
        ):
            value = getattr(args, key)
            if value is not None:
                thresholds[key] = value
        report["go_no_go"] = evaluate_go_no_go(report, thresholds=thresholds)

    if args.json:
        sys.stdout.write(f"{json.dumps(report, indent=2, sort_keys=True)}\n")
    else:
        sys.stdout.write(f"{format_text_report(report)}\n")
    if args.fail_on_no_go:
        go_no_go = report.get("go_no_go", {})
        if isinstance(go_no_go, Mapping) and not bool(go_no_go.get("gate_passed")):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
