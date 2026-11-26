"""One offline earnings-window trial: buy before a predicted release, sell after it is public; never trades.

For each stock in a monthly liquid universe the trial predicts the firm's next earnings reaction
session P from its own past Form 8-K Item 2.02 filings, buys in the closing auction a fixed number
of sessions before P, and sells in the closing auction of the first session whose decision time
sees a new Item 2.02 acceptance on EDGAR, or at a time stop after P. Every parameter, including
every open owner decision in the draft contract, comes from the contract file; a missing field is
an error naming it. The scoring core is pure: it takes a session calendar, a securities master,
filings and daily bars and returns event rows and one accounting row per close-to-close interval.

Inputs are files named in a hash manifest (``--data-manifest``) whose schema is fixed here, so no
vendor is hard-wired:

* ``prices``: ``security_id, session, close_unadjusted, volume, close_adjusted``; one row per
  security and session, delisted securities included;
* ``securities``: ``security_id, ticker, cik, category, exchange, sector, valid_from, valid_to``;
  point-in-time rows, ``valid_to`` empty while still valid;
* ``filings``: ``accession, cik, form, items, accepted_at, period_of_report``; ``items`` is
  ``;``-separated (``2.02;9.01``) and ``accepted_at`` is ISO 8601 with a UTC offset;
* ``benchmark``: ``symbol, session, close_adjusted`` for the second control;
* ``market_caps`` (optional, reported-only splits): ``security_id, session, market_cap``.

Every row is checked against the development window as soon as it is read: a row in the holdout,
in 2026 or outside the contract's history windows is a hard error. A holdout-scoring run is refused.

Modes. Each writes its artifact under ``--output-dir``; the campaign ledger stays at
``<repository-root>/artifacts/<campaign_id>/campaign_state.json``, so a new output directory never
resets the budget:

* ``--validate-contract`` checks the contract only; it reads no data and needs no registration;
* ``--support-audit`` reads dates, identifiers, filings and the unadjusted close and volume that the
  universe rule ranks on; it never reads the adjusted close, computes no return and never claims;
* ``--preflight`` runs the audit, then verifies prices; it never claims the trial;
* ``--fit`` claims the single trial (the owner's word), scores it and writes the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import cache
from pathlib import Path
from statistics import NormalDist
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.runtime.atomic_io import atomic_write_text
from ai_trading.tools import intraday_momentum_trial as momentum
from ai_trading.tools import swing_reversal_trial as swing
from ai_trading.tools import volatility_target_trial as daily
from ai_trading.tools.experiment_ledger import claim_campaign_trial, finish_campaign_trial, register_campaign
from ai_trading.tools.registered_strategy_trial import digest, evidence_signature, write_json
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START, NEW_YORK, daily_development_dates
from ai_trading.utils.market_calendar import session_info

LOGGER = get_logger(__name__)
RESET_CONFIG = Path("config/research_reset.json")
RUNNER = "ai_trading/tools/earnings_preannouncement_trial.py"
CODE_FILES = ("tools/earnings_preannouncement_trial.py", "tools/intraday_momentum_trial.py",
              "tools/swing_reversal_trial.py", "tools/volatility_target_trial.py",
              "tools/registered_strategy_trial.py", "tools/research_feasibility.py", "tools/experiment_ledger.py",
              "utils/market_calendar.py")
PROTECTED_OUTPUT_ROOTS = (Path("/var/lib/ai-trading-bot"),)
INPUT_SCHEMA = "earnings_preannouncement_trial_inputs_v1"
SUPPORT_OK = "support_possible_not_strategy_eligible"
STRESS_ROLE = "required_positive_at_stress"
COST_ROLES = ("decision", STRESS_ROLE, "reported_only")
ENTERED = "entered"
HOLDOUT_RUN = "holdout_consistency_check"
EXIT_R, EXIT_R1, EXIT_P1 = "close_of_R", "close_of_R_plus_1", "close_of_P_minus_1_or_earlier_detection"
TIMING_CLASSES = ("early", "on_time", "late", "time_stopped")

PRICE_COLUMNS = ["security_id", "session", "close_unadjusted", "volume", "close_adjusted"]
SECURITY_COLUMNS = ["security_id", "ticker", "cik", "category", "exchange", "sector", "valid_from", "valid_to"]
FILING_COLUMNS = ["accession", "cik", "form", "items", "accepted_at", "period_of_report"]
BENCHMARK_COLUMNS = ["symbol", "session", "close_adjusted"]
MARKET_CAP_COLUMNS = ["security_id", "session", "market_cap"]
OFFSET = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")

# Every field the draft leaves to the owner or to pending data, and every field this runner needs
# because the draft is ambiguous, with the reason shown when it is missing. None of them has a default.
REQUIRED_FIELDS: dict[str, str] = {
    "campaign_id": "OWNER DECISION: the campaign id's date suffix is the registration date",
    "status": "registration status",
    "run_kind": "development_trial, or holdout_consistency_check (refused)",
    "runner": f"must name {RUNNER}",
    "max_trials": "exactly 1",
    "hypotheses": "the single registered hypothesis id",
    "versions": "long_only only",
    "promotion_authority": "must be false",
    "runtime_authority": "must be false",
    "owner_decisions.hypothesis_approved": "OWNER DECISION 1: approve the hypothesis in its hold-through form",
    "owner_decisions.window": "OWNER DECISION 2: Sharadar tier, window A (10 years) or B (full history)",
    "development_start": "first date any row may carry (the earlier of the two history starts)",
    "price_history_start": "OWNER DECISION 2 / PENDING DATA: the tier's exact first price date",
    "release_history_start": "OWNER DECISION 2: first filing date read for the release history",
    "scoring_start": "OWNER DECISION 2: first scoring session (after the universe warm-up)",
    "development_end": "last development date (the draft fixes 2025-12-31)",
    "holdout_start": "2026-09-09",
    "holdout_end": "2026-12-08",
    "annualization": "sessions per year for Sharpe and turnover",
    "session_rules.timezone": "America/New_York",
    "session_rules.calendar": "exchange_calendar",
    "session_rules.decision_lead_minutes_before_close": "15 gives the draft's 15:45 decision on a 16:00 close",
    "session_rules.decision_time_on_early_close":
        "AMBIGUITY: the draft fixes 15:45 but treats early closes as sessions; the supported reading is "
        "lead_minutes_before_actual_close",
    "session_rules.filing_visibility":
        "AMBIGUITY: the prediction excludes filings accepted AT the decision time, the exit counts filings "
        "accepted no later than it; one rule for both: accepted_at_or_before_decision_time or "
        "accepted_strictly_before_decision_time",
    "universe.size": "500 in the draft",
    "universe.categories": "Domestic Common Stock",
    "universe.exchanges": "NYSE, NASDAQ, NYSE American",
    "universe.minimum_unadjusted_close": "10 dollars on the prior session",
    "universe.minimum_history_sessions": "63",
    "universe.dollar_volume_window_sessions": "63",
    "universe.missing_bar_rule":
        "AMBIGUITY: median over the prior 63 sessions when a bar is missing: "
        "median_over_available_bars_in_window or require_bar_on_every_window_session",
    "event_source.provider": "OWNER DECISION 3: release-date source (sec_edgar or sharadar_events)",
    "event_source.forms": "AMBIGUITY: whether 8-K/A counts; list the forms, e.g. [\"8-K\"]",
    "event_source.items": "OWNER DECISION 14: [\"2.02\"], or [\"2.02\", \"12\"] to include Item 12 filings",
    "event_source.acceptance_time_of_day_required": "must be true: the exit rule needs the time of day",
    "event_source.dedupe_days": "60",
    "event_source.dedupe_anchor":
        "AMBIGUITY: '60-calendar-day span' anchored on last_kept_release or last_any_filing",
    "event_source.dedupe_boundary":
        "AMBIGUITY: ignore_if_fewer_days_than_dedupe_days or ignore_if_at_most_dedupe_days",
    "release_session_rule.close_time_basis":
        "AMBIGUITY: 'the first session whose 16:00 close' on an early close: actual_session_close or fixed_16_00",
    "release_session_rule.acceptance_lag_rule": "period_of_report_before_acceptance_date_uses_first_session_on_or_after_it",
    "prediction_rule.year_ago_days": "364",
    "prediction_rule.year_ago_lag_releases": "4 (R(k-4))",
    "prediction_rule.bound_min_days": "56",
    "prediction_rule.bound_max_days": "119",
    "prediction_rule.median_gap_count": "4",
    "prediction_rule.minimum_gaps": "2",
    "prediction_rule.fractional_median_gap":
        "AMBIGUITY: the median of an even number of gaps can be fractional: ceil, floor or round_half_up",
    "ticker_mapping.ambiguous": "not_traded",
    "entry.offset_sessions_before_P": "OWNER DECISION 6: P-6 (6) or P-3 (3)",
    "entry.execution": "OWNER DECISION 7: market_on_close (next_open is not implemented)",
    "exit_rule.public_information_basis": "edgar_acceptance_only",
    "exit_rule.exit_session": "OWNER DECISION 4: close_of_R or close_of_R_plus_1",
    "exit_rule.time_stop_sessions_after_P": "OWNER DECISION 5: P+5 (5) or P+10 (10)",
    "exit_rule.execution": "OWNER DECISION 7: market_on_close",
    "no_entry.recent_release_days": "45",
    "no_entry.recent_release_basis":
        "AMBIGUITY: 'an Item 2.02 release ... in the 45 days before': any_qualifying_filing or deduplicated_release",
    "delisting.exit": "last_available_close",
    "delisting.stress_return": "-0.30",
    "delisting.stress_mode": "AMBIGUITY: '-30% replaces that exit return': replace_final_interval_return",
    "delisting.missing_bar_while_held": "AMBIGUITY: a halt inside the hold: carry_at_last_close",
    "sizing.slot_weight": "OWNER DECISION 8: 0.01 (1%) or 0.02 (2%)",
    "sizing.gross_cap": "1.0",
    "sizing.same_close_exits_free_capacity":
        "AMBIGUITY: whether positions sold in the same closing auction free room under the cap (true/false)",
    "prices.return_basis": "OWNER DECISION 13: total_return_adjusted_close or price_return_dividends_omitted",
    "primary_per_side_cost_bps": "OWNER DECISION 7: 2 (MOC)",
    "cost_tiers": "decision 2, stress 5, reported 1 and 10",
    "controls.deciding": "OWNER DECISION 9: exposure_matched_equal_weight_universe",
    "controls.second": "OWNER DECISION 9: exposure_matched_spy",
    "controls.benchmark_symbol": "SPY",
    "controls.equal_weight_universe_month":
        "AMBIGUITY: which month's members spread the control on a month-boundary interval: "
        "month_of_interval_start_session or month_of_interval_end_session",
    "folds": "calendar_year_of_session",
    "bootstrap.unit": "circular_blocks_of_observations",
    "bootstrap.block_sessions": "21",
    "bootstrap.replicates": "10000",
    "bootstrap.seed": "20261124",
    "bootstrap.lower_quantile": "0.0125",
    "support_thresholds.minimum_scoring_sessions": "OWNER DECISION 2 / PENDING DATA: 2,000 (A) or 4,800 (B)",
    "support_thresholds.minimum_supported_years": "OWNER DECISION 2 / PENDING DATA: 8 (A) or 19 (B)",
    "support_thresholds.minimum_sessions_per_supported_year": "230",
    "support_thresholds.minimum_events_per_supported_year": "1,200",
    "support_thresholds.minimum_eligible_events": "OWNER DECISION 2 / PENDING DATA: 12,000 (A) or 30,000 (B)",
    "support_thresholds.minimum_median_universe_size": "480",
    "support_thresholds.capture_band_sessions": "5",
    "support_thresholds.minimum_capture_band_share": "0.60",
    "support_thresholds.capture_band_basis":
        "AMBIGUITY: 'releases accepted within [P-5, P+5]': release_session_R or detection_session",
    "support_thresholds.within_one_session_band": "1",
    "support_thresholds.minimum_share_within_one_session": "OWNER DECISION 10: a share, or null for report only",
    "support_thresholds.maximum_acceptance_lag_share":
        "OWNER DECISION 11 / PENDING DATA: a share (recommended 0.10), or null for report only",
    "support_thresholds.maximum_events_with_own_release_in_ranking_window": "0",
    "support_thresholds.minimum_resolved_cik_share": "0.95",
    "support_thresholds.minimum_executed_events": "OWNER DECISION 2: 10,000 (A) or 25,000 (B), checked after the claim",
    "support_audit.required_before_claim": "true",
    "support_audit.kind": "event_and_session_date_only",
    "support_audit.universe_basis":
        "AMBIGUITY: the audit is 'dates only' but the universe ranks on price and volume: "
        "unadjusted_close_and_volume_no_returns",
    "acceptance.positive_lower_bound_vs_equal_weight_at_primary": "true (criterion 2)",
    "acceptance.positive_lower_bound_vs_cash_at_primary": "true (criterion 3)",
    "acceptance.positive_mean_vs_spy_at_primary": "true (criterion 4)",
    "acceptance.positive_mean_vs_equal_weight_at_stress": "true (criterion 5)",
    "acceptance.minimum_positive_years": "OWNER DECISION 2: 6 (A) or 14 (B) (criterion 6)",
    "acceptance.positive_mean_vs_equal_weight_under_delisting_stress": "true (criterion 7)",
    "acceptance.decay_check_period": "OWNER DECISION 2: null for window A, {start, end} = 2016-2025 for B (criterion 8)",
    "overlap_diagnostic.basket_size": "30",
    "overlap_diagnostic.second_variant_basket_size": "300 (reported only)",
    "overlap_diagnostic.lookback_sessions": "5 (the swing trial's signal)",
    "overlap_diagnostic.minimum_group_size": "5 (the swing trial's signal)",
    "overlap_diagnostic.return_window_end":
        "AMBIGUITY: 'on its entry session' the trailing return ends at entry_session_close or prior_session_close",
    "overlap_diagnostic.unranked_entries": "AMBIGUITY: entries without a 5-session return: out_of_basket",
    "overlap_diagnostic.pass_condition":
        "AMBIGUITY: 'meet the primary criterion on their own': out_of_basket_lower_bound_vs_equal_weight_at_primary",
    "overlap_diagnostic.subset_weights": "AMBIGUITY: out-of-basket positions keep full_run_weights",
    "overlap_diagnostic.label_rule":
        "AMBIGUITY: 'it can sink a passing one' versus 'if they do not, ... labelled': apply "
        "overlaps_consumed_reversal only_when_other_criteria_pass or whenever_out_of_basket_fails",
    "overlap_diagnostic.notice_ratio": "2 (in-basket share against chance that is reported first)",
    "reported_only.alternative_versions": f"the versions not chosen, from {EXIT_R}, {EXIT_R1}, {EXIT_P1}",
    "reported_only.trailing_window_end": "AMBIGUITY: entry_session_close or prior_session_close",
    "reported_only.split_breakpoints": "AMBIGUITY: pooled_over_entries or universe_cross_section_on_entry_session",
    "reported_only.volatility_sessions": "63",
    "reported_only.prior_return_sessions": "AMBIGUITY: 'prior-12-month return' in sessions, e.g. 252",
    "reported_only.so_wang_split": "OWNER DECISION 15: add the So-Wang quintile split (true/false)",
    "reported_only.so_wang_sessions": "3",
    "reported_only.event_abnormal_benchmark":
        "AMBIGUITY: 'universe non-announcers': universe_members_not_held_that_session or "
        "universe_members_without_release_within_window",
    "reported_only.non_announcer_window_sessions": "sessions either side of a release (used by the window benchmark)",
    "reported_only.cluster_quarter_of": "AMBIGUITY: calendar quarter of the entry_session or exit_session",
    "holdout_policy.consistency_check_adopted": "OWNER DECISION 12: adopt the holdout check as written (recorded only)",
}
NULLABLE_FIELDS = {"support_thresholds.minimum_share_within_one_session",
                   "support_thresholds.maximum_acceptance_lag_share", "acceptance.decay_check_period"}


class ContractFieldMissing(ValueError):
    """The contract lacks a field the runner never defaults."""


def _get(contract: dict[str, Any], path: str) -> Any:
    value: Any = contract
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ContractFieldMissing(f"contract field missing: {path} ({REQUIRED_FIELDS.get(path, 'required')})")
        value = value[part]
    if value is None and path not in NULLABLE_FIELDS:
        raise ContractFieldMissing(f"contract field missing: {path} ({REQUIRED_FIELDS.get(path, 'required')})")
    return value


def missing_fields(contract: dict[str, Any]) -> list[str]:
    """Every required field that is absent (or null where null is not allowed), in table order."""
    missing = []
    for path in REQUIRED_FIELDS:
        try:
            _get(contract, path)
        except ContractFieldMissing:
            missing.append(path)
    return missing


def _choice(contract: dict[str, Any], path: str, allowed: tuple[str, ...]) -> str:
    value = _get(contract, path)
    if value not in allowed:
        raise ValueError(f"{path} must be one of {', '.join(allowed)}; other readings are not implemented")
    return str(value)


def _flag(contract: dict[str, Any], path: str) -> bool:
    value = _get(contract, path)
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be true or false")
    return value


def _iso_day(contract: dict[str, Any], path: str) -> str:
    value = _get(contract, path)
    try:
        date.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"{path} must be an ISO date") from None
    return str(value)


def _share(contract: dict[str, Any], path: str) -> float | None:
    value = _get(contract, path)
    return None if value is None else daily._number(value, path, low=0, high=1, low_open=False)


@dataclass(frozen=True)
class EarningsSpec:
    """Contract values fixed before any data are read."""

    scoring_start: str
    price_history_start: str
    release_history_start: str
    development_end: str
    window: str
    decision_lead: int
    visibility: str
    size: int
    categories: tuple[str, ...]
    exchanges: tuple[str, ...]
    min_close: float
    min_history: int
    volume_window: int
    missing_bar_rule: str
    forms: tuple[str, ...]
    items: tuple[str, ...]
    dedupe_days: int
    dedupe_anchor: str
    dedupe_boundary: str
    close_basis: str
    year_ago_days: int
    year_ago_lag: int
    bound_min: int
    bound_max: int
    gap_count: int
    min_gaps: int
    fractional_gap: str
    entry_offset: int
    exit_session: str
    time_stop: int
    recent_days: int
    recent_basis: str
    stress_return: float
    slot_weight: float
    gross_cap: float
    exits_free_capacity: bool
    return_basis: str
    tiers: tuple[tuple[str, float, str], ...]  # name, per-side bps, role
    benchmark_symbol: str
    ew_month: str
    annualization: int
    block: int
    replicates: int
    seed: int
    lower_quantile: float
    min_scoring_sessions: int
    min_supported_years: int
    min_sessions_per_year: int
    min_events_per_year: int
    min_eligible_events: int
    min_median_universe: int
    capture_band: int
    min_capture_share: float
    capture_basis: str
    one_session_band: int
    min_one_session_share: float | None
    max_lag_share: float | None
    max_own_release_in_window: int
    min_resolved_cik_share: float
    min_executed_events: int
    min_positive_years: int
    decay_period: tuple[str, str] | None
    basket_size: int
    second_basket_size: int
    basket_lookback: int
    basket_min_group: int
    basket_window_end: str
    notice_ratio: float
    label_rule: str
    alternatives: tuple[str, ...]
    trailing_end: str
    breakpoints: str
    vol_sessions: int
    prior_return_sessions: int
    so_wang: bool
    so_wang_sessions: int
    abnormal_benchmark: str
    non_announcer_window: int
    cluster_of: str

    def tier(self, role: str) -> tuple[str, float, str]:
        return next(t for t in self.tiers if t[2] == role)

    @property
    def last_exit_offset(self) -> int:
        """Sessions after P of the latest possible exit."""
        return self.time_stop + (1 if self.exit_session == EXIT_R1 else 0)


def contract_spec(contract: dict[str, Any]) -> EarningsSpec:
    """Validate everything that must be fixed before data are read; fail closed and name what is missing."""
    absent = missing_fields(contract)
    if absent:
        raise ContractFieldMissing("contract fields missing: " + "; ".join(
            f"{path} ({REQUIRED_FIELDS[path]})" for path in absent))
    if not re.fullmatch(r"[a-z0-9_]+", str(contract["campaign_id"])):
        raise ValueError("contract campaign_id must name its artifact directory")
    if contract["promotion_authority"] is not False or contract["runtime_authority"] is not False:
        raise ValueError("a development trial never carries promotion or runtime authority")
    if contract["runner"] != RUNNER:
        raise ValueError(f"contract runner must be {RUNNER}")
    if contract["max_trials"] != 1 or not isinstance(contract["hypotheses"], list) or len(contract["hypotheses"]) != 1:
        raise ValueError("the campaign permits exactly one trial of one hypothesis")
    if list(contract["versions"]) != ["long_only"]:
        raise ValueError("the only version is long_only")
    if _get(contract, "owner_decisions.hypothesis_approved") is not True:
        raise ValueError("owner_decisions.hypothesis_approved must be true before the contract can be used")
    _choice(contract, "run_kind", ("development_trial", HOLDOUT_RUN))
    window = _choice(contract, "owner_decisions.window", ("A", "B"))
    days = {k: _iso_day(contract, k) for k in ("development_start", "price_history_start", "release_history_start",
                                                 "scoring_start", "development_end", "holdout_start", "holdout_end")}
    if days["development_start"] != min(days["price_history_start"], days["release_history_start"]):
        raise ValueError("development_start must be the earlier of price_history_start and release_history_start")
    if not days["price_history_start"] < days["scoring_start"] <= days["development_end"]:
        raise ValueError("scoring_start must fall after price_history_start and on or before development_end")
    daily_development_dates(contract)  # Holdout and holdout-year refusal precede any file read.
    _choice(contract, "session_rules.timezone", ("America/New_York",))
    _choice(contract, "session_rules.calendar", ("exchange_calendar",))
    _choice(contract, "session_rules.decision_time_on_early_close", ("lead_minutes_before_actual_close",))
    visibility = _choice(contract, "session_rules.filing_visibility",
                         ("accepted_at_or_before_decision_time", "accepted_strictly_before_decision_time"))
    categories, exchanges, forms, items = (_get(contract, k) for k in (
        "universe.categories", "universe.exchanges", "event_source.forms", "event_source.items"))
    for name, values in (("universe.categories", categories), ("universe.exchanges", exchanges),
                         ("event_source.forms", forms), ("event_source.items", items)):
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{name} must be a nonempty list of strings")
    if "2.02" not in items or not set(items) <= {"2.02", "12"}:
        raise ValueError("event_source.items must list 2.02, optionally with 12")
    _choice(contract, "event_source.provider", ("sec_edgar", "sharadar_events"))
    if _get(contract, "event_source.acceptance_time_of_day_required") is not True:
        raise ValueError("event_source.acceptance_time_of_day_required must be true: the exit rule needs the time of day")
    _choice(contract, "release_session_rule.acceptance_lag_rule",
            ("period_of_report_before_acceptance_date_uses_first_session_on_or_after_it",))
    _choice(contract, "ticker_mapping.ambiguous", ("not_traded",))
    _choice(contract, "entry.execution", ("market_on_close",))
    _choice(contract, "exit_rule.execution", ("market_on_close",))
    _choice(contract, "exit_rule.public_information_basis", ("edgar_acceptance_only",))
    exit_session = _choice(contract, "exit_rule.exit_session", (EXIT_R, EXIT_R1))
    _choice(contract, "delisting.exit", ("last_available_close",))
    _choice(contract, "delisting.stress_mode", ("replace_final_interval_return",))
    _choice(contract, "delisting.missing_bar_while_held", ("carry_at_last_close",))
    _choice(contract, "controls.deciding", ("exposure_matched_equal_weight_universe",))
    _choice(contract, "controls.second", ("exposure_matched_spy",))
    if contract["folds"] != "calendar_year_of_session":
        raise ValueError("folds must be calendar_year_of_session")
    _choice(contract, "bootstrap.unit", ("circular_blocks_of_observations",))
    if _get(contract, "support_audit.required_before_claim") is not True:
        raise ValueError("support_audit.required_before_claim must be true")
    _choice(contract, "support_audit.kind", ("event_and_session_date_only",))
    _choice(contract, "support_audit.universe_basis", ("unadjusted_close_and_volume_no_returns",))
    for key in ("positive_lower_bound_vs_equal_weight_at_primary", "positive_lower_bound_vs_cash_at_primary",
                "positive_mean_vs_spy_at_primary", "positive_mean_vs_equal_weight_at_stress",
                "positive_mean_vs_equal_weight_under_delisting_stress"):
        if _get(contract, f"acceptance.{key}") is not True:
            raise ValueError("acceptance criteria cannot be disabled")
    decay = _get(contract, "acceptance.decay_check_period")
    if (decay is None) != (window == "A"):
        raise ValueError("acceptance.decay_check_period is null under window A and required under window B")
    decay_period = None
    if decay is not None:
        if not isinstance(decay, dict) or not {"start", "end"} <= set(decay):
            raise ValueError("acceptance.decay_check_period needs start and end")
        decay_period = (str(decay["start"]), str(decay["end"]))
        if not days["scoring_start"] <= decay_period[1] or decay_period[0] > decay_period[1]:
            raise ValueError("acceptance.decay_check_period must overlap the scoring window")
    _choice(contract, "overlap_diagnostic.unranked_entries", ("out_of_basket",))
    _choice(contract, "overlap_diagnostic.pass_condition", ("out_of_basket_lower_bound_vs_equal_weight_at_primary",))
    _choice(contract, "overlap_diagnostic.subset_weights", ("full_run_weights",))
    alternatives = _get(contract, "reported_only.alternative_versions")
    if (not isinstance(alternatives, list) or len(set(alternatives)) != len(alternatives)
            or not set(alternatives) <= {EXIT_R, EXIT_R1, EXIT_P1} or exit_session in alternatives):
        raise ValueError("reported_only.alternative_versions lists distinct versions other than the chosen exit")
    _flag(contract, "holdout_policy.consistency_check_adopted")
    tiers = []
    for tier in _get(contract, "cost_tiers") or []:
        if not isinstance(tier, dict) or tier.get("role") not in COST_ROLES or not isinstance(tier.get("name"), str):
            raise ValueError("cost tier needs a name and a supported role")
        tiers.append((tier["name"], daily._number(tier.get("per_side_bps"), "per_side_bps", low=0, high=1000,
                                                  low_open=False), tier["role"]))
    roles = Counter(t[2] for t in tiers)
    if len({t[0] for t in tiers}) != len(tiers) or roles["decision"] != 1 or roles[STRESS_ROLE] != 1:
        raise ValueError("cost tiers need unique names, one decision tier and one required stress tier")
    primary, stress = (next(t[1] for t in tiers if t[2] == role) for role in ("decision", STRESS_ROLE))
    if primary != float(_get(contract, "primary_per_side_cost_bps")) or stress <= primary:
        raise ValueError("decision tier must equal primary_per_side_cost_bps and the stress tier must cost more")
    replicates = daily._int(_get(contract, "bootstrap.replicates"), "bootstrap replicates")
    if replicates % 100:
        raise ValueError("bootstrap replicates must be a positive multiple of 100")
    seed = _get(contract, "bootstrap.seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer")
    entry_offset = daily._int(_get(contract, "entry.offset_sessions_before_P"), "entry.offset_sessions_before_P")
    if EXIT_P1 in alternatives and entry_offset < 2:
        raise ValueError(f"{EXIT_P1} needs an entry at least two sessions before P")
    bound_min = daily._int(_get(contract, "prediction_rule.bound_min_days"), "bound_min_days")
    bound_max = daily._int(_get(contract, "prediction_rule.bound_max_days"), "bound_max_days")
    if bound_max < bound_min:
        raise ValueError("prediction_rule bounds are reversed")
    i = lambda path, minimum=1: daily._int(_get(contract, path), path, minimum=minimum)  # noqa: E731
    return EarningsSpec(
        scoring_start=days["scoring_start"], price_history_start=days["price_history_start"],
        release_history_start=days["release_history_start"], development_end=days["development_end"], window=window,
        decision_lead=i("session_rules.decision_lead_minutes_before_close"), visibility=visibility,
        size=i("universe.size"), categories=tuple(categories), exchanges=tuple(exchanges),
        min_close=daily._number(_get(contract, "universe.minimum_unadjusted_close"), "minimum_unadjusted_close",
                                low=0, high=1e6, low_open=False),
        min_history=i("universe.minimum_history_sessions"), volume_window=i("universe.dollar_volume_window_sessions"),
        missing_bar_rule=_choice(contract, "universe.missing_bar_rule",
                                 ("median_over_available_bars_in_window", "require_bar_on_every_window_session")),
        forms=tuple(forms), items=tuple(items), dedupe_days=i("event_source.dedupe_days"),
        dedupe_anchor=_choice(contract, "event_source.dedupe_anchor", ("last_kept_release", "last_any_filing")),
        dedupe_boundary=_choice(contract, "event_source.dedupe_boundary",
                                ("ignore_if_fewer_days_than_dedupe_days", "ignore_if_at_most_dedupe_days")),
        close_basis=_choice(contract, "release_session_rule.close_time_basis", ("actual_session_close", "fixed_16_00")),
        year_ago_days=i("prediction_rule.year_ago_days"), year_ago_lag=i("prediction_rule.year_ago_lag_releases"),
        bound_min=bound_min, bound_max=bound_max, gap_count=i("prediction_rule.median_gap_count"),
        min_gaps=i("prediction_rule.minimum_gaps"),
        fractional_gap=_choice(contract, "prediction_rule.fractional_median_gap", ("ceil", "floor", "round_half_up")),
        entry_offset=entry_offset, exit_session=exit_session, time_stop=i("exit_rule.time_stop_sessions_after_P"),
        recent_days=i("no_entry.recent_release_days"),
        recent_basis=_choice(contract, "no_entry.recent_release_basis", ("any_qualifying_filing", "deduplicated_release")),
        stress_return=daily._number(_get(contract, "delisting.stress_return"), "stress_return", low=-1, high=0,
                                    low_open=False),
        slot_weight=daily._number(_get(contract, "sizing.slot_weight"), "slot_weight", low=0, high=1),
        gross_cap=daily._number(_get(contract, "sizing.gross_cap"), "gross_cap", low=0, high=1),
        exits_free_capacity=_flag(contract, "sizing.same_close_exits_free_capacity"),
        return_basis=_choice(contract, "prices.return_basis",
                             ("total_return_adjusted_close", "price_return_dividends_omitted")),
        tiers=tuple(tiers), benchmark_symbol=str(_get(contract, "controls.benchmark_symbol")),
        ew_month=_choice(contract, "controls.equal_weight_universe_month",
                         ("month_of_interval_start_session", "month_of_interval_end_session")),
        annualization=i("annualization"), block=i("bootstrap.block_sessions"), replicates=replicates, seed=seed,
        lower_quantile=daily._number(_get(contract, "bootstrap.lower_quantile"), "lower_quantile", low=0, high=0.5),
        min_scoring_sessions=i("support_thresholds.minimum_scoring_sessions"),
        min_supported_years=i("support_thresholds.minimum_supported_years"),
        min_sessions_per_year=i("support_thresholds.minimum_sessions_per_supported_year"),
        min_events_per_year=i("support_thresholds.minimum_events_per_supported_year"),
        min_eligible_events=i("support_thresholds.minimum_eligible_events"),
        min_median_universe=i("support_thresholds.minimum_median_universe_size"),
        capture_band=i("support_thresholds.capture_band_sessions", 0),
        min_capture_share=cast(float, _share(contract, "support_thresholds.minimum_capture_band_share")),
        capture_basis=_choice(contract, "support_thresholds.capture_band_basis", ("release_session_R", "detection_session")),
        one_session_band=i("support_thresholds.within_one_session_band", 0),
        min_one_session_share=_share(contract, "support_thresholds.minimum_share_within_one_session"),
        max_lag_share=_share(contract, "support_thresholds.maximum_acceptance_lag_share"),
        max_own_release_in_window=i("support_thresholds.maximum_events_with_own_release_in_ranking_window", 0),
        min_resolved_cik_share=cast(float, _share(contract, "support_thresholds.minimum_resolved_cik_share")),
        min_executed_events=i("support_thresholds.minimum_executed_events"),
        min_positive_years=i("acceptance.minimum_positive_years", 0), decay_period=decay_period,
        basket_size=i("overlap_diagnostic.basket_size"), second_basket_size=i("overlap_diagnostic.second_variant_basket_size"),
        basket_lookback=i("overlap_diagnostic.lookback_sessions"),
        basket_min_group=i("overlap_diagnostic.minimum_group_size", 2),
        basket_window_end=_choice(contract, "overlap_diagnostic.return_window_end",
                                  ("entry_session_close", "prior_session_close")),
        notice_ratio=daily._number(_get(contract, "overlap_diagnostic.notice_ratio"), "notice_ratio", low=0, high=1e6),
        label_rule=_choice(contract, "overlap_diagnostic.label_rule",
                           ("only_when_other_criteria_pass", "whenever_out_of_basket_fails")),
        alternatives=tuple(alternatives),
        trailing_end=_choice(contract, "reported_only.trailing_window_end", ("entry_session_close", "prior_session_close")),
        breakpoints=_choice(contract, "reported_only.split_breakpoints",
                            ("pooled_over_entries", "universe_cross_section_on_entry_session")),
        vol_sessions=i("reported_only.volatility_sessions", 2), prior_return_sessions=i("reported_only.prior_return_sessions"),
        so_wang=_flag(contract, "reported_only.so_wang_split"), so_wang_sessions=i("reported_only.so_wang_sessions"),
        abnormal_benchmark=_choice(contract, "reported_only.event_abnormal_benchmark",
                                   ("universe_members_not_held_that_session",
                                    "universe_members_without_release_within_window")),
        non_announcer_window=i("reported_only.non_announcer_window_sessions", 0),
        cluster_of=_choice(contract, "reported_only.cluster_quarter_of", ("entry_session", "exit_session")))


# --- pure core: calendar ------------------------------------------------------------------------------

@dataclass(frozen=True)
class SessionCalendar:
    """Development sessions with their New York open and close times."""

    dates: tuple[date, ...]
    opens: tuple[datetime, ...]
    closes: tuple[datetime, ...]

    @property
    def sessions(self) -> list[str]:
        return [d.isoformat() for d in self.dates]

    def decisions(self, lead_minutes: int) -> list[datetime]:
        return [close - timedelta(minutes=lead_minutes) for close in self.closes]

    def on_or_after(self, day: date) -> int | None:
        index = bisect_left(self.dates, day)
        return index if index < len(self.dates) else None


@cache
def _session_bounds(day: date) -> tuple[datetime, datetime]:
    session = session_info(day)
    return session.start_utc.astimezone(NEW_YORK), session.end_utc.astimezone(NEW_YORK)


def session_calendar(contract: dict[str, Any]) -> SessionCalendar:
    from ai_trading.utils import market_calendar

    if market_calendar._get_calendar() is None:
        # The rule-based fallback misdates sessions (Juneteenth before 2022, unscheduled closures).
        raise ValueError("exchange calendar unavailable; the rule-based fallback is not accepted for a registered trial")
    dates = tuple(daily_development_dates(contract))
    bounds = [_session_bounds(day) for day in dates]
    return SessionCalendar(dates=dates, opens=tuple(b[0] for b in bounds), closes=tuple(b[1] for b in bounds))


# --- pure core: securities master and filings ---------------------------------------------------------

@dataclass(frozen=True)
class MasterRow:
    valid_from: date
    valid_to: date | None
    ticker: str
    cik: str | None
    category: str
    exchange: str
    sector: str | None


class Master:
    """Point-in-time security rows, and which securities each CIK maps to on a day."""

    def __init__(self, frame: pd.DataFrame, securities: list[str]):
        self.index = {s: i for i, s in enumerate(securities)}
        rows: dict[int, list[MasterRow]] = defaultdict(list)
        for record in frame.itertuples(index=False):
            sec = self.index.get(str(record.security_id))
            if sec is None:
                continue
            rows[sec].append(MasterRow(
                valid_from=date.fromisoformat(str(record.valid_from)),
                valid_to=None if _blank(record.valid_to) else date.fromisoformat(str(record.valid_to)),
                ticker=str(record.ticker), cik=None if _blank(record.cik) else _cik(record.cik),
                category=str(record.category), exchange=str(record.exchange),
                sector=None if _blank(record.sector) else str(record.sector)))
        self.rows: dict[int, list[MasterRow]] = {}
        self.starts: dict[int, list[date]] = {}
        self.by_cik: dict[str, list[tuple[int, MasterRow]]] = defaultdict(list)
        for sec, items in rows.items():
            items.sort(key=lambda r: r.valid_from)
            for before, after in zip(items, items[1:]):
                if before.valid_to is None or before.valid_to >= after.valid_from:
                    raise ValueError(f"securities master rows overlap:{securities[sec]}")
            self.rows[sec] = items
            self.starts[sec] = [r.valid_from for r in items]
            for row in items:
                if row.cik is not None:
                    self.by_cik[row.cik].append((sec, row))

    def row(self, sec: int, day: date) -> MasterRow | None:
        items = self.rows.get(sec, [])
        index = bisect_right(self.starts.get(sec, []), day) - 1
        if index < 0:
            return None
        row = items[index]
        return row if row.valid_to is None or day <= row.valid_to else None

    def cik_securities(self, cik: str, day: date) -> list[int]:
        return sorted({sec for sec, row in self.by_cik.get(cik, [])
                       if row.valid_from <= day and (row.valid_to is None or day <= row.valid_to)})


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == ""


def _cik(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"CIK must be digits:{value}")
    return str(int(text))


@dataclass(frozen=True)
class CikFilings:
    """One CIK's qualifying filings in acceptance order, with the sessions each one maps to."""

    accession: tuple[str, ...]
    accepted: tuple[datetime, ...]
    period: tuple[date, ...]
    visible: np.ndarray  # first session whose decision sees the filing; len(calendar) when none
    release: np.ndarray  # history-rule release session R; -1 beyond the calendar
    kept: tuple[int, ...]  # indices of the deduplicated releases used for the history


def _keep_releases(accepted: list[datetime], spec: EarningsSpec) -> list[int]:
    kept: list[int] = []
    anchor: date | None = None
    for index, stamp in enumerate(accepted):
        day = stamp.astimezone(NEW_YORK).date()
        gap = None if anchor is None else (day - anchor).days
        ignored = gap is not None and (gap < spec.dedupe_days if spec.dedupe_boundary == "ignore_if_fewer_days_than_dedupe_days"
                                       else gap <= spec.dedupe_days)
        if not ignored:
            kept.append(index)
            anchor = day
        elif spec.dedupe_anchor == "last_any_filing":
            anchor = day
    return kept


def build_filings(frame: pd.DataFrame, calendar: SessionCalendar, spec: EarningsSpec) -> tuple[dict[str, CikFilings], dict[str, int]]:
    """Qualifying filings per CIK. The visible session is the first whose decision time sees the acceptance."""
    items = frame["items"].fillna("").astype(str).map(lambda text: {part.strip() for part in text.split(";") if part.strip()})
    qualifying = frame[frame.form.astype(str).isin(spec.forms) & items.map(lambda s: bool(s & set(spec.items)))]
    decisions = calendar.decisions(spec.decision_lead)
    side = bisect_left if spec.visibility == "accepted_at_or_before_decision_time" else bisect_right
    close_basis = (list(calendar.closes) if spec.close_basis == "actual_session_close"
                   else [datetime.combine(d, time(16, 0), NEW_YORK) for d in calendar.dates])
    result: dict[str, CikFilings] = {}
    lagged = 0
    for cik, part in qualifying.groupby("cik", sort=True):
        part = part.sort_values(["accepted_at", "accession"], kind="stable")
        accepted = [stamp.to_pydatetime() for stamp in part.accepted_at]
        periods = [date.fromisoformat(str(day)) for day in part.period_of_report]
        visible, release = [], []
        for stamp, period in zip(accepted, periods):
            visible.append(side(decisions, stamp))
            local = stamp.astimezone(NEW_YORK).date()
            if period < local:  # acceptance-lag rule: the time of day is unknown, the event date is not
                lagged += 1
                index = calendar.on_or_after(period)
            else:
                first = bisect_right(close_basis, stamp)
                index = first if first < len(close_basis) else None
            release.append(-1 if index is None else index)
        result[str(cik)] = CikFilings(accession=tuple(part.accession.astype(str)), accepted=tuple(accepted),
                                      period=tuple(periods), visible=np.asarray(visible, dtype=int),
                                      release=np.asarray(release, dtype=int), kept=tuple(_keep_releases(accepted, spec)))
    return result, dict(qualifying_filings=len(qualifying), acceptance_lag_filings=lagged,
                        ciks_with_filings=len(result))


# --- pure core: universe ------------------------------------------------------------------------------

@dataclass(frozen=True)
class DatesPanel:
    """Everything the schedule needs; no adjusted close or return is in here."""

    calendar: SessionCalendar
    securities: tuple[str, ...]
    master: Master
    present: np.ndarray  # bool [session, security]
    close_unadjusted: np.ndarray
    volume: np.ndarray
    filings: dict[str, CikFilings]
    filing_counts: dict[str, int]

    @property
    def last_bar(self) -> np.ndarray:
        any_bar = self.present.any(axis=0)
        last = len(self.calendar.dates) - 1 - np.argmax(self.present[::-1], axis=0)
        return np.asarray(np.where(any_bar, last, -1), dtype=int)


def scoring_index(calendar: SessionCalendar, spec: EarningsSpec) -> int:
    index = calendar.on_or_after(date.fromisoformat(spec.scoring_start))
    return len(calendar.dates) if index is None else index


def month_starts(calendar: SessionCalendar) -> dict[str, int]:
    starts: dict[str, int] = {}
    for index, day in enumerate(calendar.dates):
        starts.setdefault(day.isoformat()[:7], index)
    return starts


def build_universe(panel: DatesPanel, spec: EarningsSpec) -> dict[str, np.ndarray]:
    """Members for each month from the prior session's data only; never re-ranked mid-month.

    A security qualifies when, on the session before the month's first session, its master row has
    a listed category and exchange, its unadjusted close is at least the minimum, and it has at least
    ``min_history`` bars so far. The ``size`` with the highest median unadjusted dollar volume over
    the ``volume_window`` sessions ending that day are members; ties break by security id.
    """
    history = np.cumsum(panel.present, axis=0, dtype=np.int32)
    members: dict[str, np.ndarray] = {}
    for month, start in month_starts(panel.calendar).items():
        prior = start - 1
        if prior < 0:
            members[month] = np.zeros(0, dtype=int)
            continue
        day = panel.calendar.dates[prior]
        listed = np.array([(row := panel.master.row(sec, day)) is not None and row.category in spec.categories
                           and row.exchange in spec.exchanges for sec in range(len(panel.securities))], dtype=bool)
        with np.errstate(invalid="ignore"):
            eligible = (listed & panel.present[prior] & (panel.close_unadjusted[prior] >= spec.min_close)
                        & (history[prior] >= spec.min_history))
        first = max(0, prior - spec.volume_window + 1)
        window = np.where(panel.present[first:prior + 1],
                          panel.close_unadjusted[first:prior + 1] * panel.volume[first:prior + 1], np.nan)
        if spec.missing_bar_rule == "require_bar_on_every_window_session":
            eligible &= np.isfinite(window).all(axis=0) & (len(window) == spec.volume_window)
        candidates = np.flatnonzero(eligible & np.isfinite(window).any(axis=0))
        medians = np.nanmedian(window[:, candidates], axis=0) if len(candidates) else np.zeros(0)
        order = sorted(range(len(candidates)), key=lambda j: (-float(medians[j]), panel.securities[candidates[j]]))
        members[month] = np.sort(candidates[order[:spec.size]])
    return members


def ranking_window(starts: dict[str, int], month: str, spec: EarningsSpec) -> tuple[int, int]:
    """First and last session of the dollar-volume window that ranked ``month``'s members."""
    prior = starts[month] - 1
    return max(0, prior - spec.volume_window + 1), prior


# --- pure core: prediction and the event schedule ----------------------------------------------------

def predict(release_days: list[date], calendar: SessionCalendar, spec: EarningsSpec) -> tuple[int | None, str]:
    """Predicted reaction session from earlier release sessions only (oldest first), and the method used.

    (1) P0 = first session on or after R(k-lag) + year_ago_days. (2) P = P0 when P0 - R(k-1) lies in
    the calendar-day bounds. (3) Otherwise P = first session on or after R(k-1) + G, G the median of
    the last up to ``gap_count`` inter-release gaps; fewer than ``min_gaps`` gaps is not traded.
    """
    last = release_days[-1]
    if len(release_days) >= spec.year_ago_lag:
        p0 = calendar.on_or_after(release_days[-spec.year_ago_lag] + timedelta(days=spec.year_ago_days))
        if p0 is not None and spec.bound_min <= (calendar.dates[p0] - last).days <= spec.bound_max:
            return p0, "year_ago"
    recent = release_days[-(spec.gap_count + 1):]
    gaps = [(b - a).days for a, b in zip(recent, recent[1:])]
    if len(gaps) < spec.min_gaps:
        return None, "insufficient_history"
    median = float(np.median(gaps))
    whole = (math.ceil(median) if spec.fractional_gap == "ceil" else math.floor(median) if spec.fractional_gap == "floor"
             else math.floor(median + 0.5))
    index = calendar.on_or_after(last + timedelta(days=whole))
    return (index, "median_gap") if index is not None else (None, "prediction_beyond_development_end")


def _acceptance_class(stamp: datetime, calendar: SessionCalendar, decisions: list[datetime]) -> str:
    day = stamp.astimezone(NEW_YORK).date()
    index = bisect_left(calendar.dates, day)
    if index >= len(calendar.dates) or calendar.dates[index] != day:
        return "after_close_or_non_session_day"
    if stamp < calendar.opens[index]:
        return "before_open"
    if stamp <= decisions[index]:
        return "intraday_before_decision"
    if stamp <= calendar.closes[index]:
        return "between_decision_and_close"
    return "after_close_or_non_session_day"


def schedule_events(panel: DatesPanel, universe: dict[str, np.ndarray], spec: EarningsSpec, *,
                    exit_mode: str) -> pd.DataFrame:
    """Every predicted event with its no-entry reason or its entry and exit sessions; dates only.

    The history for the k-th prediction holds the deduplicated releases visible at a decision, so it
    applies to decisions after release k-1 became visible and before release k did. The entry is the
    session ``entry_offset`` before P; it must fall inside that range. The exit is the first session
    after the entry whose decision sees a new qualifying filing (``close_of_R``), the session after it
    (``close_of_R_plus_1``), or P-1 if earlier (``close_of_P_minus_1_or_earlier_detection``); with no
    filing by the decision on P + time_stop, the time stop sells at that close. When the security's
    data end before the exit, it exits at its last close (delisted).
    """
    calendar = panel.calendar
    n = len(calendar.dates)
    decisions = calendar.decisions(spec.decision_lead)
    scoring = scoring_index(calendar, spec)
    last_bar = panel.last_bar
    member_sets = {month: set(values.tolist()) for month, values in universe.items()}
    stop_after = spec.time_stop + (1 if exit_mode == EXIT_R1 else 0)
    rows: list[dict[str, Any]] = []
    for cik in sorted(panel.filings):
        f = panel.filings[cik]
        kept = f.kept
        for k in range(1, len(kept) + 1):
            history = [int(f.release[j]) for j in kept[:k]]
            if min(history) < 0:
                break
            lo = int(f.visible[kept[k - 1]])
            hi = int(f.visible[kept[k]]) if k < len(kept) else n
            following = kept[k] if k < len(kept) else None
            row: dict[str, Any] = dict(cik=cik, release_ordinal=k, history_last_release=calendar.sessions[history[-1]],
                                       next_release_index=-1 if following is None else int(f.release[following]),
                                       next_release_visible_index=-1 if following is None else int(f.visible[following]))
            p_index, method = predict([calendar.dates[j] for j in history], calendar, spec)
            row.update(prediction_method=method, predicted_index=-1 if p_index is None else p_index)
            if p_index is None:
                rows.append(dict(row, status=method))
                continue
            entry = p_index - spec.entry_offset
            row.update(predicted_session=calendar.sessions[p_index], entry_index=entry,
                       entry_session=calendar.sessions[entry] if 0 <= entry < n else None)
            status = None
            if entry < lo:
                status = "prediction_known_after_entry_session"
            elif entry >= hi:
                status = "already_reported_before_entry_decision"
            elif entry < scoring:
                status = "entry_before_scoring_start"
            elif p_index + stop_after >= n:
                status = "time_stop_after_development_end"
            if status is None:
                day = calendar.dates[entry]
                mapped = panel.master.cik_securities(cik, day)
                if not mapped:
                    status = "cik_unmapped"
                elif len(mapped) > 1:
                    status = "cik_ambiguous"
                else:
                    sec = mapped[0]
                    master_row = panel.master.row(sec, day)
                    row.update(security_id=panel.securities[sec], security_index=sec,
                               ticker=None if master_row is None else master_row.ticker,
                               sector=None if master_row is None else master_row.sector)
                    cutoff = decisions[entry] - timedelta(days=spec.recent_days)
                    pool = range(len(f.accepted)) if spec.recent_basis == "any_qualifying_filing" else kept
                    if sec not in member_sets.get(day.isoformat()[:7], set()):
                        status = "not_in_universe"
                    elif any(int(f.visible[j]) <= entry and f.accepted[j] >= cutoff for j in pool):
                        status = "reported_within_recent_days"
                    elif not panel.present[entry, sec]:
                        status = "no_bar_on_entry_session"
            rows.append(dict(row, status=status or "candidate"))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(["entry_index", "cik", "release_ordinal"], kind="stable", na_position="last",
                              ignore_index=True)
    held_until: dict[str, int] = {}
    extra: dict[int, dict[str, Any]] = {}
    for position in np.flatnonzero(frame.status.to_numpy() == "candidate"):
        record = frame.iloc[position]
        cik, entry, p_index = record.cik, int(record.entry_index), int(record.predicted_index)
        if entry <= held_until.get(cik, -1):
            extra[position] = dict(status="cik_already_held")
            continue
        f = panel.filings[cik]
        after = int(np.searchsorted(f.visible, entry, side="right"))
        detection = int(f.visible[after]) if after < len(f.visible) and f.visible[after] <= p_index + spec.time_stop else None
        if exit_mode == EXIT_P1:
            if detection is not None and detection > p_index - 1:
                detection = None
            exit_index = detection if detection is not None else p_index - 1
        elif detection is None:
            exit_index = p_index + spec.time_stop
        else:
            exit_index = detection + (1 if exit_mode == EXIT_R1 else 0)
        sec = int(record.security_index)
        delisted = bool(last_bar[sec] < exit_index)
        effective = int(last_bar[sec]) if delisted else exit_index
        trigger = after if detection is not None else None
        offset = exit_index - p_index
        timing = ("time_stopped" if detection is None and exit_mode != EXIT_P1 else
                  "early" if offset < -1 else "on_time" if offset <= 1 else "late")
        held_until[cik] = effective
        extra[position] = dict(
            status=ENTERED, entry_decision_at=decisions[entry].isoformat(),
            detection_index=-1 if detection is None else detection, exit_index=exit_index,
            exit_session=calendar.sessions[exit_index], effective_exit_index=effective, delisted=delisted,
            timing_class=timing, exit_minus_predicted=offset,
            trigger_accession=None if trigger is None else f.accession[trigger],
            trigger_accepted_at=None if trigger is None else f.accepted[trigger].isoformat(),
            trigger_release_index=-1 if trigger is None else int(f.release[trigger]),
            trigger_acceptance_class=None if trigger is None else _acceptance_class(f.accepted[trigger], calendar, decisions))
    if extra:
        updates = pd.DataFrame.from_dict(extra, orient="index")
        frame.loc[updates.index, "status"] = updates.status
        frame = frame.join(updates.drop(columns="status"))
    return frame


def assign_weights(events: pd.DataFrame, n_sessions: int, spec: EarningsSpec) -> pd.DataFrame:
    """Each new position gets the slot weight, never resized; one session's new entries share any shortfall equally."""
    frame = events.copy()
    frame["weight"], frame["cap_scaled"] = 0.0, False
    entered = frame[frame.status == ENTERED]
    if entered.empty:
        return frame
    open_until: list[tuple[int, float]] = []  # (effective exit index, weight)
    for entry, part in entered.groupby("entry_index", sort=True):
        session = int(cast(int, entry))
        held = sum(w for end, w in open_until if end > session or (end == session and not spec.exits_free_capacity))
        available = max(spec.gross_cap - held, 0.0)
        need = spec.slot_weight * len(part)
        scale = 1.0 if need <= available + 1e-12 else available / need
        weight = spec.slot_weight * scale
        frame.loc[part.index, "weight"] = weight
        frame.loc[part.index, "cap_scaled"] = scale < 1.0
        open_until = [(end, w) for end, w in open_until if end > session]
        open_until += [(int(end), weight) for end in part.effective_exit_index]
    return frame


# --- support audit (dates only) -----------------------------------------------------------------------

def support_summary(panel: DatesPanel, universe: dict[str, np.ndarray], events: pd.DataFrame,
                    spec: EarningsSpec) -> dict[str, Any]:
    """Counts the thresholds need; nothing here reads an adjusted close or computes a return."""
    calendar = panel.calendar
    starts = month_starts(calendar)
    scoring = scoring_index(calendar, spec)
    scoring_dates = calendar.dates[scoring:]
    entered = events[events.status == ENTERED] if not events.empty else events
    sizes = [len(universe.get(day.isoformat()[:7], [])) for day in scoring_dates]
    sessions_by_year = Counter(day.year for day in scoring_dates)
    events_by_year = Counter(int(s[:4]) for s in entered.entry_session) if len(entered) else Counter()
    supported = sum(1 for year, count in sessions_by_year.items()
                    if count >= spec.min_sessions_per_year and events_by_year.get(year, 0) >= spec.min_events_per_year)
    basis = "next_release_index" if spec.capture_basis == "release_session_R" else "next_release_visible_index"
    if len(entered):
        actual = entered[basis].to_numpy(dtype=int)
        distance = np.where(actual >= 0, np.abs(actual - entered.predicted_index.to_numpy(dtype=int)), np.iinfo(int).max)
        capture = float(np.mean(distance <= spec.capture_band))
        within_one = float(np.mean(distance <= spec.one_session_band))
        own = 0
        for record in entered.itertuples():
            lo, hi = ranking_window(starts, str(record.entry_session)[:7], spec)
            own += int(lo <= record.next_release_index <= hi)
    else:
        capture = within_one = 0.0
        own = 0
    members = resolved = 0
    for month, values in universe.items():
        start = starts[month]
        if start < scoring:
            continue
        day = calendar.dates[start]
        for sec in values.tolist():
            members += 1
            row = panel.master.row(sec, day)
            resolved += int(row is not None and row.cik is not None and panel.master.cik_securities(row.cik, day) == [sec])
    resolved_share = resolved / members if members else 0.0
    lag_share = (panel.filing_counts["acceptance_lag_filings"] / panel.filing_counts["qualifying_filings"]
                 if panel.filing_counts["qualifying_filings"] else 0.0)
    median_size = float(np.median(sizes)) if sizes else 0.0
    reasons = [reason for reason, failed in (
        ("scoring_sessions_below_minimum", len(scoring_dates) < spec.min_scoring_sessions),
        ("supported_years_below_minimum", supported < spec.min_supported_years),
        ("eligible_events_below_minimum", len(entered) < spec.min_eligible_events),
        ("median_universe_below_minimum", median_size < spec.min_median_universe),
        ("capture_band_share_below_minimum", capture < spec.min_capture_share),
        ("within_one_session_share_below_minimum",
         spec.min_one_session_share is not None and within_one < spec.min_one_session_share),
        ("acceptance_lag_share_above_maximum", spec.max_lag_share is not None and lag_share > spec.max_lag_share),
        ("own_release_inside_ranking_window", own > spec.max_own_release_in_window),
        ("resolved_cik_share_below_minimum", resolved_share < spec.min_resolved_cik_share)) if failed]
    statuses = Counter(events.status) if not events.empty else Counter()
    return dict(
        scoring_sessions=len(scoring_dates), scoring_sessions_by_year={str(y): n for y, n in sorted(sessions_by_year.items())},
        eligible_events=len(entered), eligible_events_by_year={str(y): n for y, n in sorted(events_by_year.items())},
        supported_years=supported, median_universe_size=median_size, minimum_universe_size=min(sizes) if sizes else 0,
        capture_band_share=capture, within_one_session_share=within_one, capture_band_basis=spec.capture_basis,
        acceptance_lag_share=lag_share, events_with_own_release_in_ranking_window=own,
        universe_member_months=members, resolved_cik_share=resolved_share,
        predicted_events=int(len(events)), event_statuses=dict(sorted(statuses.items())),
        prediction_methods=dict(sorted(Counter(events.prediction_method).items())) if not events.empty else {},
        filing_counts=panel.filing_counts,
        minimum_required=dict(scoring_sessions=spec.min_scoring_sessions, supported_years=spec.min_supported_years,
                              sessions_per_supported_year=spec.min_sessions_per_year,
                              events_per_supported_year=spec.min_events_per_year, eligible_events=spec.min_eligible_events,
                              median_universe_size=spec.min_median_universe, capture_band_share=spec.min_capture_share,
                              within_one_session_share=spec.min_one_session_share,
                              maximum_acceptance_lag_share=spec.max_lag_share,
                              maximum_events_with_own_release_in_ranking_window=spec.max_own_release_in_window,
                              resolved_cik_share=spec.min_resolved_cik_share),
        status="blocked_sampling_support" if reasons else SUPPORT_OK, blocking_reasons=reasons)


def market_cap_overlap(panel: DatesPanel, universe: dict[str, np.ndarray], caps: np.ndarray, spec: EarningsSpec) -> float | None:
    """Mean share of each month's members that are also in the market-cap top ``size`` among listed names."""
    shares = []
    for month, start in month_starts(panel.calendar).items():
        members = universe.get(month)
        if members is None or not len(members) or start == 0:
            continue
        prior = start - 1
        day = panel.calendar.dates[prior]
        listed = [sec for sec in range(len(panel.securities)) if (row := panel.master.row(sec, day)) is not None
                  and row.category in spec.categories and row.exchange in spec.exchanges and np.isfinite(caps[prior, sec])]
        top = set(sorted(listed, key=lambda s: (-float(caps[prior, s]), panel.securities[s]))[:spec.size])
        shares.append(len(top & set(members.tolist())) / len(members))
    return float(np.mean(shares)) if shares else None


# --- scoring ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Series:
    """Per-interval sums over positions: gross return, exposure, entry and exit weight, delisting delta."""

    gross: np.ndarray
    exposure: np.ndarray
    entry_weight: np.ndarray
    exit_weight: np.ndarray
    delisting_delta: np.ndarray

    def net(self, per_side_bps: float, *, stressed: bool = False) -> np.ndarray:
        cost = per_side_bps / 10_000 * (self.entry_weight + self.exit_weight)
        return np.asarray(self.gross - cost + (self.delisting_delta if stressed else 0.0), dtype=float)


def position_returns(adjusted: np.ndarray, sec: int, entry: int, effective_exit: int) -> list[tuple[int, float]]:
    """(interval, return) for each held interval; a missing bar carries the last close (zero return)."""
    last = float(adjusted[entry, sec])
    out = []
    for t in range(entry + 1, effective_exit + 1):
        price = adjusted[t, sec]
        if np.isfinite(price):
            out.append((t, float(price) / last - 1))
            last = float(price)
        else:
            out.append((t, 0.0))
    return out


def build_series(events: pd.DataFrame, adjusted: np.ndarray, n: int, spec: EarningsSpec) -> tuple[Series, pd.DataFrame]:
    """Calendar-time sums and the per-event returns behind them; weights never drift."""
    gross, exposure, entry_w, exit_w, delta = (np.zeros(n) for _ in range(5))
    records = []
    for index, record in events[events.status == ENTERED].iterrows():
        sec, entry, effective, weight = (int(record.security_index), int(record.entry_index),
                                         int(record.effective_exit_index), float(record.weight))
        path = position_returns(adjusted, sec, entry, effective)
        for t, r in path:
            gross[t] += weight * r
            exposure[t] += weight
        first = entry + 1
        entry_w[first] += weight
        exit_w[max(effective, first)] += weight
        if bool(record.delisted):
            final = path[-1][1] if path else 0.0
            delta[max(effective, first)] += weight * (spec.stress_return - final)
        value = float(np.prod([1 + r for _, r in path])) if path else 1.0
        pre = float(np.prod([1 + r for t, r in path if t < int(record.exit_index)])) if path else 1.0
        records.append(dict(index=index, event_gross=value - 1, pre_release_part=pre - 1,
                            exit_session_part=value / pre - 1, held_intervals=len(path)))
    return Series(gross, exposure, entry_w, exit_w, delta), pd.DataFrame(records).set_index("index") if records else pd.DataFrame()


def universe_returns(adjusted: np.ndarray, calendar: SessionCalendar, universe: dict[str, np.ndarray], spec: EarningsSpec,
                     exclude: list[set[int]] | None = None) -> np.ndarray:
    """Equal-weighted mean close-to-close return of the members per interval; members without both closes are left out."""
    out = np.zeros(len(calendar.dates))
    for t in range(1, len(calendar.dates)):
        day = calendar.dates[t if spec.ew_month == "month_of_interval_end_session" else t - 1]
        members = universe.get(day.isoformat()[:7], np.zeros(0, dtype=int))
        if exclude is not None:
            members = np.array([m for m in members.tolist() if m not in exclude[t]], dtype=int)
        if not len(members):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            r = adjusted[t, members] / adjusted[t - 1, members] - 1
        r = r[np.isfinite(r)]
        out[t] = float(r.mean()) if len(r) else 0.0
    return out


def _bps(value: float) -> float | None:
    return daily._finite(value * 10_000)


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def _lower_bound(values: np.ndarray, spec: EarningsSpec) -> float | None:
    means = momentum.bootstrap_means(values, block=spec.block, replicates=spec.replicates, seed=spec.seed)
    return None if means is None else _bps(float(np.quantile(means, spec.lower_quantile)))


def clustered_t(values: np.ndarray, clusters: list[str]) -> dict[str, Any]:
    """Mean and its t-statistic with standard errors clustered by group (G/(G-1) small-sample factor)."""
    n, groups = len(values), sorted(set(clusters))
    if n < 2 or len(groups) < 2:
        return dict(mean_bps=_bps(_mean(values)), t_statistic=None, clusters=len(groups), events=n)
    mean = float(values.mean())
    sums = pd.Series(values - mean).groupby(clusters).sum().to_numpy()
    se = math.sqrt(len(groups) / (len(groups) - 1) * float((sums ** 2).sum())) / n
    return dict(mean_bps=_bps(mean), t_statistic=daily._finite(mean / se) if se > 0 else None, clusters=len(groups), events=n)


def _quarter(session: str) -> str:
    return f"{session[:4]}Q{(int(session[5:7]) - 1) // 3 + 1}"


def _buckets(values: np.ndarray, count: int, reference: list[np.ndarray] | None = None) -> list[str]:
    """Bucket labels 1..count; pooled quantiles of ``values`` or, with ``reference``, each value's cross-section."""
    labels = ["unavailable"] * len(values)
    finite = np.flatnonzero(np.isfinite(values))
    if reference is None:
        if len(finite):
            ranks = pd.Series(values[finite]).rank(method="first").to_numpy()
            for position, rank in zip(finite, ranks):
                labels[position] = str(min(count, int((rank - 1) * count // len(finite)) + 1))
        return labels
    for position in finite:
        pool = reference[position][np.isfinite(reference[position])]
        if len(pool):
            labels[position] = str(min(count, int(count * float((pool < values[position]).mean())) + 1))
    return labels


def _measures(adjusted: np.ndarray, secs: np.ndarray, end: int, spec: EarningsSpec) -> dict[str, np.ndarray]:
    """Trailing volatility, prior return and the So-Wang return for securities at one session; NaN when unavailable."""
    def ret(lookback: int) -> np.ndarray:
        if end - lookback < 0:
            return np.full(len(secs), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(adjusted[end, secs] / adjusted[end - lookback, secs] - 1, dtype=float)

    start = end - spec.vol_sessions
    if start < 0:
        volatility = np.full(len(secs), np.nan)
    else:
        window = adjusted[start:end + 1][:, secs]
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_returns = window[1:] / window[:-1] - 1
        complete = np.isfinite(daily_returns).sum(axis=0) >= 2
        volatility = np.full(len(secs), np.nan)
        if complete.any():
            volatility[complete] = np.nanstd(daily_returns[:, complete], axis=0, ddof=1)
    return dict(volatility=volatility, prior_return=ret(spec.prior_return_sessions), so_wang=ret(spec.so_wang_sessions))


def overlap_flags(adjusted: np.ndarray, events: pd.DataFrame, calendar: SessionCalendar, universe: dict[str, np.ndarray],
                  panel: DatesPanel, spec: EarningsSpec) -> pd.DataFrame:
    """For each entry, whether the swing trial's loser basket (both sizes) holds it, from the same frozen data."""
    columns = list(panel.securities)
    closes = pd.DataFrame(adjusted, columns=columns)
    rank_spec = cast(swing.SwingSpec, _RankSpec(lookback=spec.basket_lookback, min_group=spec.basket_min_group))
    out = []
    entered = events[events.status == ENTERED]
    for entry, part in entered.groupby("entry_index", sort=True):
        e = int(cast(int, entry))
        end = e if spec.basket_window_end == "entry_session_close" else e - 1
        day = calendar.dates[e]
        members = universe.get(day.isoformat()[:7], np.zeros(0, dtype=int))
        names = [columns[m] for m in members.tolist()]
        sectors = {columns[m]: (row.sector if (row := panel.master.row(m, day)) is not None else None) or ""
                   for m in members.tolist()}
        ranks = (swing.relative_ranks(closes, end, names, sectors, rank_spec) if end - spec.basket_lookback >= 0
                 else pd.Series(dtype=float))
        ordered = list(ranks.sort_values(kind="stable").index)
        first, second = set(ordered[:spec.basket_size]), set(ordered[:spec.second_basket_size])
        for index, record in part.iterrows():
            name = str(record.security_id)
            out.append(dict(index=index, ranked=name in ranks.index, in_basket=name in first, in_second_basket=name in second,
                            sector_missing=not sectors.get(name), universe_size=len(members)))
    return pd.DataFrame(out).set_index("index") if out else pd.DataFrame(
        columns=["ranked", "in_basket", "in_second_basket", "sector_missing", "universe_size"])


@dataclass(frozen=True)
class _RankSpec:
    """The two fields of the swing trial's signal that its ranking function reads."""

    lookback: int
    min_group: int


def _subset_paired(events: pd.DataFrame, mask: pd.Series, adjusted: np.ndarray, ew: np.ndarray, n: int, scoring: np.ndarray,
                   spec: EarningsSpec) -> dict[str, Any]:
    """Calendar-time result of a subset of positions at their full-run weights, against its own exposure-matched control."""
    subset = events[(events.status == ENTERED) & mask.reindex(events.index, fill_value=False)]
    series, _ = build_series(subset, adjusted, n, spec)
    net = series.net(spec.tier("decision")[1])[scoring]
    paired = net - (series.exposure * ew)[scoring]
    return dict(events=int(len(subset)), net_per_session_bps=_bps(_mean(net)), paired_vs_equal_weight_bps=_bps(_mean(paired)),
                lower_bound_vs_equal_weight_bps=_lower_bound(paired, spec))


def _group_table(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    return {str(key): dict(events=len(part), mean_net_bps=_bps(float(part.event_net.mean())),
                           mean_abnormal_bps=_bps(float(part.abnormal_net.mean())))
            for key, part in frame.groupby(column, sort=True, dropna=False)}


def evaluate(panel: DatesPanel, universe: dict[str, np.ndarray], events: pd.DataFrame, adjusted: np.ndarray,
             benchmark: np.ndarray, spec: EarningsSpec, *, caps: np.ndarray | None = None,
             alternatives: dict[str, pd.DataFrame] | None = None) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """The single long-only decision, the overlap pass condition and the reported-only figures."""
    calendar = panel.calendar
    n = len(calendar.dates)
    scoring = np.arange(scoring_index(calendar, spec) + 1, n)
    years = np.array([calendar.dates[t].year for t in scoring])
    primary, stress = spec.tier("decision"), spec.tier(STRESS_ROLE)
    series, per_event = build_series(events, adjusted, n, spec)
    with np.errstate(divide="ignore", invalid="ignore"):
        spy = np.concatenate([[0.0], benchmark[1:] / benchmark[:-1] - 1])
    ew = universe_returns(adjusted, calendar, universe, spec)
    exposure = series.exposure
    ew_control, spy_control = (exposure * ew)[scoring], (exposure * spy)[scoring]
    net = series.net(primary[1])[scoring]
    paired_ew, paired_spy = net - ew_control, net - spy_control
    stressed_paired = series.net(stress[1])[scoring] - ew_control
    delisting_paired = series.net(primary[1], stressed=True)[scoring] - ew_control
    entered = events[events.status == ENTERED].join(per_event)
    executed = entered[entered.weight > 0]
    if executed.empty:
        empty = dict(decision="inconclusive_budget_consumed", labels=[], criteria={"adequate_support": False},
                     executed_events=0, entered_events=int(len(entered)), scoring_sessions=int(len(scoring)),
                     uncertainty_status="no_executed_events", summary=["Decision: inconclusive_budget_consumed; no events."])
        return empty, entered, _session_frame(calendar, scoring, series, np.zeros(n), np.zeros(n), spec)
    by_year = {str(y): dict(sessions=int((years == y).sum()), net_bps=_bps(_mean(net[years == y])),
                            paired_vs_equal_weight_bps=_bps(_mean(paired_ew[years == y]))) for y in sorted(set(years.tolist()))}
    positive_years = sum(1 for v in by_year.values() if v["paired_vs_equal_weight_bps"] is not None
                         and v["paired_vs_equal_weight_bps"] > 0)
    support = len(executed) >= spec.min_executed_events and len(scoring) >= spec.min_scoring_sessions
    tiers = {}
    for name, per_side, role in spec.tiers:
        tier_net = series.net(per_side)[scoring]
        tiers[name] = dict(per_side_bps=per_side, role=role, net_per_session_bps=_bps(_mean(tier_net)),
                           paired_vs_equal_weight_bps=_bps(_mean(tier_net - ew_control)),
                           paired_vs_spy_bps=_bps(_mean(tier_net - spy_control)),
                           sharpe=daily._finite(float(daily.sharpe(tier_net, spec.annualization))) if len(tier_net) > 1 else None,
                           max_drawdown=daily.max_drawdown(tier_net) if len(tier_net) else None)
    # Overlap with the consumed reversal trial: computed only here, after the claim.
    flags = overlap_flags(adjusted, events, calendar, universe, panel, spec)
    entered = entered.join(flags)
    cost = 2 * primary[1] / 10_000
    entered["event_net"] = entered.event_gross - cost
    abnormal = _abnormal(entered, events, adjusted, calendar, universe, panel, spec, n)
    entered["abnormal_net"] = abnormal - cost
    in_basket = entered.in_basket.astype(bool)
    out_result = _subset_paired(events, ~in_basket, adjusted, ew, n, scoring, spec)
    in_result = _subset_paired(events, in_basket, adjusted, ew, n, scoring, spec)
    chance = float((spec.basket_size / entered.universe_size.clip(lower=1)).clip(upper=1).mean()) if len(entered) else math.nan
    share = float(in_basket.mean()) if len(entered) else math.nan
    second_share = float(entered.in_second_basket.astype(bool).mean()) if len(entered) else math.nan
    second_chance = (float((spec.second_basket_size / entered.universe_size.clip(lower=1)).clip(upper=1).mean())
                     if len(entered) else math.nan)
    overlap_pass = out_result["lower_bound_vs_equal_weight_bps"] is not None and out_result["lower_bound_vs_equal_weight_bps"] > 0
    overlap = dict(
        basket_size=spec.basket_size, in_basket_share=daily._finite(share), chance_share=daily._finite(chance),
        ratio=daily._finite(share / chance) if chance else None,
        mean_net_in_basket_bps=_bps(float(entered[in_basket].event_net.mean())) if in_basket.any() else None,
        mean_net_out_of_basket_bps=_bps(float(entered[~in_basket].event_net.mean())) if (~in_basket).any() else None,
        events_in_basket=int(in_basket.sum()), events_out_of_basket=int((~in_basket).sum()),
        unranked_entries_counted_out_of_basket=int((~entered.ranked.astype(bool)).sum()) if len(entered) else 0,
        entries_without_sector=int(entered.sector_missing.astype(bool).sum()) if len(entered) else 0,
        out_of_basket=out_result, in_basket_reported_only=in_result,
        pass_condition_out_of_basket_lower_bound_positive=bool(overlap_pass),
        second_variant_reported_only=dict(basket_size=spec.second_basket_size, in_basket_share=daily._finite(second_share),
                                          chance_share=daily._finite(second_chance)),
        notice=bool(chance and share > spec.notice_ratio * chance))
    bounds = dict(vs_equal_weight_bps=_lower_bound(paired_ew, spec), vs_cash_bps=_lower_bound(net, spec))
    clusters = [_quarter(s) for s in (entered.entry_session if spec.cluster_of == "entry_session" else entered.exit_session)]
    event_t = clustered_t(entered.abnormal_net.to_numpy(dtype=float), clusters)
    critical = NormalDist().inv_cdf(1 - spec.lower_quantile)
    mean_paired = _mean(paired_ew)
    event_flag = (event_t["t_statistic"] is None or bounds["vs_equal_weight_bps"] is None
                  or (event_t["mean_bps"] or 0) * mean_paired < 0
                  or (event_t["t_statistic"] > critical) != (bounds["vs_equal_weight_bps"] > 0))
    reported = _reported_only(entered, events, series, scoring, paired_ew, spy, adjusted, calendar, universe, panel, spec,
                              caps, alternatives, ew, n)
    reported["event_level_abnormal_vs_non_announcers"] = dict(event_t, benchmark=spec.abnormal_benchmark,
                                                              cluster_quarter_of=spec.cluster_of, critical_t=critical,
                                                              disagrees_with_bootstrap=bool(event_flag))
    base = dict(decision_tier=primary[0], scoring_sessions=int(len(scoring)), executed_events=int(len(executed)),
                entered_events=int(len(entered)), by_year=by_year, positive_years=positive_years, cost_tiers=tiers,
                gross_per_session_bps=_bps(_mean(series.gross[scoring])), lower_quantile=spec.lower_quantile,
                overlap_diagnostic=overlap, reported_only=reported,
                benchmark="exposure_matched_equal_weight_universe", second_benchmark="exposure_matched_spy")
    if bounds["vs_equal_weight_bps"] is None or bounds["vs_cash_bps"] is None:
        report = dict(base, decision="inconclusive_budget_consumed", labels=[], criteria={"adequate_support": False},
                      uncertainty_status="unavailable_fewer_than_two_blocks")
        report["summary"] = _summary(report, overlap)
        return report, entered, _session_frame(calendar, scoring, series, ew, spy, spec)
    criteria = {"adequate_support": bool(support),
                "positive_lower_bound_vs_equal_weight_at_primary": bounds["vs_equal_weight_bps"] > 0,
                "positive_lower_bound_vs_cash_at_primary": bounds["vs_cash_bps"] > 0,
                "positive_mean_vs_spy_at_primary": bool(_mean(paired_spy) > 0),
                "positive_mean_vs_equal_weight_at_stress": bool(_mean(stressed_paired) > 0),
                "consistent_years": positive_years >= spec.min_positive_years,
                "positive_mean_vs_equal_weight_under_delisting_stress": bool(_mean(delisting_paired) > 0)}
    if spec.decay_period is not None:
        sessions = np.array([calendar.sessions[t] for t in scoring])
        inside = (sessions >= spec.decay_period[0]) & (sessions <= spec.decay_period[1])
        criteria["positive_mean_vs_equal_weight_in_decay_period"] = bool(inside.any() and _mean(paired_ew[inside]) > 0)
    others_pass = all(criteria.values())
    criteria["overlap_out_of_basket_meets_primary_criterion"] = bool(overlap_pass)
    sunk = support and not overlap_pass and (others_pass or spec.label_rule == "whenever_out_of_basket_fails")
    labels = ["overlaps_consumed_reversal"] if sunk else []
    decision = ("eligible_for_untouched_test_planning" if all(criteria.values())
                else "retired" if support else "inconclusive_budget_consumed")
    report = dict(base, decision=decision, labels=labels, criteria=criteria, lower_bounds=bounds,
                  paired_vs_equal_weight_bps=_bps(mean_paired), paired_vs_spy_bps=_bps(_mean(paired_spy)),
                  paired_vs_equal_weight_at_stress_bps=_bps(_mean(stressed_paired)),
                  paired_vs_equal_weight_under_delisting_stress_bps=_bps(_mean(delisting_paired)))
    report["summary"] = _summary(report, overlap)
    return report, entered, _session_frame(calendar, scoring, series, ew, spy, spec)


def _summary(report: dict[str, Any], overlap: dict[str, Any] | None) -> list[str]:
    lines = []
    if overlap is not None and overlap["notice"]:
        lines.append(f"In-basket share {overlap['in_basket_share']:.3f} exceeds {report['overlap_diagnostic']['ratio']:.2f}x"
                     " chance against the consumed reversal trial's loser basket; the owner should weigh this first.")
    lines.append(f"Decision: {report.get('decision')}; labels: {', '.join(report.get('labels', [])) or 'none'}.")
    return lines


def _session_frame(calendar: SessionCalendar, scoring: np.ndarray, series: Series, ew: np.ndarray, spy: np.ndarray,
                   spec: EarningsSpec) -> pd.DataFrame:
    primary = spec.tier("decision")[1]
    return pd.DataFrame(dict(session=[calendar.sessions[t] for t in scoring], gross=series.gross[scoring],
                             exposure=series.exposure[scoring], entry_weight=series.entry_weight[scoring],
                             exit_weight=series.exit_weight[scoring], net_primary=series.net(primary)[scoring],
                             equal_weight_return=ew[scoring], spy_return=spy[scoring]))


def _held_sets(events: pd.DataFrame, n: int) -> list[set[int]]:
    held: list[set[int]] = [set() for _ in range(n)]
    for record in events[(events.status == ENTERED) & (events.weight > 0)].itertuples():
        for t in range(int(record.entry_index) + 1, int(record.effective_exit_index) + 1):
            held[t].add(int(record.security_index))
    return held


def _announcing_sets(panel: DatesPanel, n: int, window: int) -> list[set[int]]:
    marks: list[set[int]] = [set() for _ in range(n)]
    for cik, f in panel.filings.items():
        for release in f.release.tolist():
            if release < 0:
                continue
            for sec in panel.master.cik_securities(cik, panel.calendar.dates[release]):
                for t in range(max(0, release - window), min(n, release + window + 1)):
                    marks[t].add(sec)
    return marks


def _abnormal(entered: pd.DataFrame, events: pd.DataFrame, adjusted: np.ndarray, calendar: SessionCalendar,
              universe: dict[str, np.ndarray], panel: DatesPanel, spec: EarningsSpec, n: int) -> np.ndarray:
    """Each event's summed daily return less the same-day equal-weighted mean of universe non-announcers."""
    exclude = (_held_sets(events, n) if spec.abnormal_benchmark == "universe_members_not_held_that_session"
               else _announcing_sets(panel, n, spec.non_announcer_window))
    benchmark = universe_returns(adjusted, calendar, universe, spec, exclude=exclude)
    values = []
    for record in entered.itertuples():
        path = position_returns(adjusted, int(record.security_index), int(record.entry_index), int(record.effective_exit_index))
        values.append(sum(r - benchmark[t] for t, r in path))
    return np.asarray(values, dtype=float)


def _reported_only(entered: pd.DataFrame, events: pd.DataFrame, series: Series, scoring: np.ndarray, paired_ew: np.ndarray,
                   spy: np.ndarray, adjusted: np.ndarray, calendar: SessionCalendar, universe: dict[str, np.ndarray],
                   panel: DatesPanel, spec: EarningsSpec, caps: np.ndarray | None,
                   alternatives: dict[str, pd.DataFrame] | None, ew: np.ndarray, n: int) -> dict[str, Any]:
    frame = entered.copy()
    out: dict[str, Any] = {}
    if len(frame):
        out["decomposition_bps"] = dict(pre_release_part=_bps(float(frame.pre_release_part.mean())),
                                        exit_session_part=_bps(float(frame.exit_session_part.mean())))
        out["timing_classes"] = _group_table(frame, "timing_class")
        out["timing_classes"]["not_entered_already_reported"] = dict(
            events=int((events.status == "already_reported_before_entry_decision").sum()))
        late = frame[frame.trigger_release_index >= 0]
        out["exits_at_R_plus_1_or_later"] = dict(
            events=int((late.exit_index > late.trigger_release_index).sum()),
            share=daily._finite(float((late.exit_index > late.trigger_release_index).mean())) if len(late) else None)
        frame["year"] = frame.entry_session.str[:4]
        frame["release_timing"] = frame.trigger_acceptance_class.fillna("no_release_time_stopped")
        out["by_year"] = _group_table(frame, "year")
        out["by_release_timing"] = _group_table(frame, "release_timing")
        ends = (frame.entry_index if spec.trailing_end == "entry_session_close" else frame.entry_index - 1).to_numpy(dtype=int)
        secs = frame.security_index.to_numpy(dtype=int)
        values = {key: np.full(len(frame), np.nan) for key in ("volatility", "prior_return", "so_wang", "market_cap")}
        cross: dict[str, list[np.ndarray]] = {key: [] for key in values}
        pools: dict[tuple[int, str], dict[str, np.ndarray]] = {}
        for position, (end, sec, entry) in enumerate(zip(ends, secs, frame.entry_index.to_numpy(dtype=int))):
            month = calendar.dates[entry].isoformat()[:7]
            members = universe.get(month, np.zeros(0, dtype=int))
            pool = None
            if spec.breakpoints != "pooled_over_entries":
                if (end, month) not in pools:  # entries on one session share one cross-section
                    pools[(end, month)] = _measures(adjusted, members, end, spec)
                pool = pools[(end, month)]
            own = _measures(adjusted, np.array([sec]), end, spec)
            for key in ("volatility", "prior_return", "so_wang"):
                values[key][position] = own[key][0]
                if pool is not None:
                    cross[key].append(pool[key])
            if caps is not None:
                values["market_cap"][position] = caps[end, sec] if end >= 0 else np.nan
                if pool is not None:
                    cross["market_cap"].append(caps[end, members] if end >= 0 else np.zeros(0))
        splits = {"volatility_tercile": ("volatility", 3), "prior_return_tercile": ("prior_return", 3),
                  "market_cap_tercile": ("market_cap", 3)}
        if spec.so_wang:
            splits["so_wang_prior_return_quintile"] = ("so_wang", 5)
        for label, (key, count) in splits.items():
            if key == "market_cap" and caps is None:
                out[label] = "unavailable_no_market_cap_input"
                continue
            reference = cross[key] if spec.breakpoints != "pooled_over_entries" else None
            frame[label] = _buckets(values[key], count, reference)
            out[label] = _group_table(frame, label)
        out["cap_scaled_entry_share"] = daily._finite(float(frame.cap_scaled.astype(bool).mean()))
    paired = paired_ew
    x = spy[scoring]
    if len(x) > 2 and float(np.var(x)) > 0:
        design = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(design, paired, rcond=None)
        resid = paired - design @ coef
        cov = float(resid @ resid) / (len(x) - 2) * np.linalg.inv(design.T @ design)
        out["paired_on_spy_regression"] = dict(intercept_bps=_bps(float(coef[0])), slope=daily._finite(float(coef[1])),
                                               intercept_t=daily._finite(float(coef[0] / math.sqrt(cov[0, 0]))),
                                               slope_t=daily._finite(float(coef[1] / math.sqrt(cov[1, 1]))))
    years = len(scoring) / spec.annualization if len(scoring) else math.nan
    out["average_exposure"] = daily._finite(_mean(series.exposure[scoring]))
    out["annual_one_way_turnover"] = daily._finite(float((series.entry_weight + series.exit_weight)[scoring].sum() / 2 / years))
    out["delisted_while_held"] = int(entered.delisted.astype(bool).sum()) if len(entered) else 0
    versions = {}
    primary = spec.tier("decision")[1]
    for name, alt in (alternatives or {}).items():
        alt_series, alt_events = build_series(alt, adjusted, n, spec)
        alt_net = alt_series.net(primary)[scoring]
        versions[name] = dict(label="alternative version not chosen; decides nothing",
                              entered_events=int((alt.status == ENTERED).sum()),
                              mean_event_net_bps=_bps(float(alt_events.event_gross.mean()) - 2 * primary / 10_000)
                              if len(alt_events) else None,
                              net_per_session_bps=_bps(_mean(alt_net)),
                              paired_vs_equal_weight_bps=_bps(_mean(alt_net - (alt_series.exposure * ew)[scoring])))
    out["alternative_versions"] = versions
    return out


# --- reading ------------------------------------------------------------------------------------------

class TrialDataReader(Protocol):
    """The files the runner reads; each method checks every row against the development window."""

    def securities(self) -> pd.DataFrame: ...
    def filings(self) -> pd.DataFrame: ...
    def universe_inputs(self) -> pd.DataFrame: ...
    def adjusted_closes(self) -> pd.DataFrame: ...
    def benchmark_sessions(self) -> pd.DataFrame: ...
    def benchmark(self) -> pd.DataFrame: ...
    def market_caps(self) -> pd.DataFrame | None: ...
    def provenance(self) -> dict[str, Any]: ...


def check_rows(days: pd.Series, *, lower: str, contract: dict[str, Any], label: str) -> None:
    """Refuse any row before ``lower``, after development, in the holdout or in 2026; a hard error."""
    upper = min(contract["development_end"], _day_before(contract["holdout_start"]), _day_before(HOLDOUT_YEAR_START))
    text = days.astype(str)
    bad = text[(text < lower) | (text > upper)]
    if len(bad):
        raise ValueError(f"rows outside development window:{label}:{bad.iloc[0]}")


def _day_before(day: str) -> str:
    return (date.fromisoformat(day) - timedelta(days=1)).isoformat()


class ManifestReader:
    """Reads the hash-manifest inputs; a changed file, a foreign contract hash or a bad row stops the run."""

    def __init__(self, manifest_path: Path, contract: dict[str, Any], canonical: str):
        self.path = manifest_path.resolve()
        self.manifest = json.loads(self.path.read_text())
        self.contract = contract
        if self.manifest.get("schema") != INPUT_SCHEMA:
            raise ValueError(f"data manifest schema must be {INPUT_SCHEMA}")
        if self.manifest.get("contract_hash") != canonical or self.manifest.get("quality_passed") is not True:
            raise ValueError("data manifest does not belong to this registered contract")
        files = self.manifest.get("files")
        if not isinstance(files, dict) or not {"prices", "securities", "filings", "benchmark"} <= set(files):
            raise ValueError("data manifest must list prices, securities, filings and benchmark")
        for name, source in files.items():
            relative = Path(str(source.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"data manifest paths must be relative and inside its directory:{name}")

    def _read(self, name: str, columns: list[str], dtype: dict[str, Any] | None = None) -> pd.DataFrame:
        source = self.manifest["files"][name]
        path = self.path.parent / source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"source changed before read:{source['path']}")
        frame = pd.read_csv(path, usecols=columns, dtype={c: str for c in columns} | (dtype or {}), keep_default_na=False,
                            na_values={c: [""] for c in columns})
        if digest(path) != source["sha256"]:
            raise ValueError(f"source changed during read:{source['path']}")
        return frame[columns]

    def securities(self) -> pd.DataFrame:
        frame = self._read("securities", SECURITY_COLUMNS)
        check_rows(frame.valid_from, lower="0000-00-00", contract=self.contract, label="securities.valid_from")
        return frame

    def filings(self) -> pd.DataFrame:
        frame = self._read("filings", FILING_COLUMNS)
        stamps = frame.accepted_at.astype(str)
        if len(frame) and not stamps.map(lambda s: bool(OFFSET.search(s.strip()))).all():
            raise ValueError("filings accepted_at must carry a UTC offset")
        if len(frame) and stamps.str.contains(r"T00:00(?::00(?:\.0+)?)?(?:Z|[+-])", regex=True).all():
            raise ValueError("filings accepted_at carry no time of day; the exit rule needs EDGAR acceptance times")
        frame["accepted_at"] = pd.to_datetime(stamps, utc=True, format="ISO8601").dt.tz_convert(NEW_YORK)
        if frame.period_of_report.isna().any() or frame.cik.isna().any():
            raise ValueError("filings need a cik and a period_of_report on every row")
        frame["cik"] = frame.cik.map(_cik)
        lower = self.contract["release_history_start"]
        check_rows(frame.accepted_at.dt.strftime("%Y-%m-%d"), lower=lower, contract=self.contract, label="filings.accepted_at")
        check_rows(frame.period_of_report, lower="0000-00-00", contract=self.contract, label="filings.period_of_report")
        if frame.accession.duplicated().any():
            raise ValueError("duplicate filing accession")
        return frame

    def _prices(self, columns: list[str]) -> pd.DataFrame:
        frame = self._read("prices", ["security_id", "session", *columns], dtype={c: float for c in columns})
        check_rows(frame.session, lower=self.contract["price_history_start"], contract=self.contract, label="prices.session")
        if frame.duplicated(["security_id", "session"]).any():
            raise ValueError("duplicate price rows for a security and session")
        return frame

    def universe_inputs(self) -> pd.DataFrame:
        return self._prices(["close_unadjusted", "volume"])

    def adjusted_closes(self) -> pd.DataFrame:
        return self._prices(["close_adjusted"])

    def benchmark_sessions(self) -> pd.DataFrame:
        frame = self._read("benchmark", ["symbol", "session"])
        check_rows(frame.session, lower=self.contract["price_history_start"], contract=self.contract, label="benchmark.session")
        return frame

    def benchmark(self) -> pd.DataFrame:
        frame = self._read("benchmark", BENCHMARK_COLUMNS, dtype={"close_adjusted": float})
        check_rows(frame.session, lower=self.contract["price_history_start"], contract=self.contract, label="benchmark.session")
        return frame

    def market_caps(self) -> pd.DataFrame | None:
        if "market_caps" not in self.manifest["files"]:
            return None
        frame = self._read("market_caps", MARKET_CAP_COLUMNS, dtype={"market_cap": float})
        check_rows(frame.session, lower=self.contract["price_history_start"], contract=self.contract, label="market_caps.session")
        return frame

    def provenance(self) -> dict[str, Any]:
        return {k: v for k, v in self.manifest.items() if k != "generated_at"}


def _matrix(frame: pd.DataFrame, column: str, sessions: list[str], securities: list[str]) -> np.ndarray:
    table = frame.pivot(index="session", columns="security_id", values=column)
    return np.asarray(table.reindex(index=sessions, columns=securities).to_numpy(dtype=float), dtype=float)


def _present(frame: pd.DataFrame, sessions: list[str], securities: list[str]) -> np.ndarray:
    """Which (session, security) cells have a row, whatever its values."""
    present = np.zeros((len(sessions), len(securities)), dtype=bool)
    session_index = {s: i for i, s in enumerate(sessions)}
    sec_index = {s: i for i, s in enumerate(securities)}
    present[[session_index[s] for s in frame.session], [sec_index[x] for x in frame.security_id]] = True
    return present


def load_dates_panel(reader: TrialDataReader, calendar: SessionCalendar, spec: EarningsSpec) -> DatesPanel:
    """Identifiers, sessions, filings and the unadjusted close and volume the universe ranks on; no adjusted close."""
    inputs = reader.universe_inputs()
    off = sorted(set(inputs.session) - set(calendar.sessions))
    if off:
        raise ValueError(f"price row on a date the exchange calendar lacks:{off[0]}")
    master_frame = reader.securities()
    securities = sorted(set(inputs.security_id) | set(master_frame.security_id.astype(str)))
    close = _matrix(inputs, "close_unadjusted", calendar.sessions, securities)
    volume = _matrix(inputs, "volume", calendar.sessions, securities)
    present = _present(inputs, calendar.sessions, securities)
    filings, counts = build_filings(reader.filings(), calendar, spec)
    reader.benchmark_sessions()  # dates only: a holdout or 2026 row stops the audit too
    return DatesPanel(calendar=calendar, securities=tuple(securities), master=Master(master_frame, securities),
                      present=present, close_unadjusted=close, volume=volume, filings=filings, filing_counts=counts)


def load_returns(reader: TrialDataReader, panel: DatesPanel, spec: EarningsSpec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Adjusted closes aligned to the audited bars, the benchmark closes, and every reason to block."""
    frame = reader.adjusted_closes()
    sessions, securities = panel.calendar.sessions, list(panel.securities)
    adjusted = _matrix(frame, "close_adjusted", sessions, securities)
    reasons = []
    if set(frame.security_id) - set(securities) or not np.array_equal(_present(frame, sessions, securities), panel.present):
        reasons.append("price_rows_changed_after_audit")
    with np.errstate(invalid="ignore"):
        invalid = panel.present & ~(np.isfinite(adjusted) & (adjusted > 0))
        invalid |= panel.present & ~(np.isfinite(panel.close_unadjusted) & (panel.close_unadjusted > 0)
                                     & np.isfinite(panel.volume) & (panel.volume >= 0))
    if invalid.any():
        reasons.append(f"invalid_price_rows:{int(invalid.sum())}")
    bench = reader.benchmark()
    if set(bench.symbol.astype(str)) != {spec.benchmark_symbol} or bench.session.duplicated().any():
        raise ValueError(f"benchmark must hold one {spec.benchmark_symbol} row per session")
    closes = bench.set_index("session").close_adjusted.reindex(sessions).to_numpy(dtype=float)
    first = panel.calendar.on_or_after(date.fromisoformat(spec.price_history_start)) or 0
    with np.errstate(invalid="ignore"):
        if not (np.isfinite(closes[first:]) & (closes[first:] > 0)).all():
            reasons.append(f"benchmark_bars_missing_or_invalid:{spec.benchmark_symbol}")
    return np.where(panel.present, adjusted, np.nan), closes, reasons


# --- orchestration ------------------------------------------------------------------------------------

def _output_dir(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"output directory may not be inside {protected}")
    if (resolved == root or root in resolved.parents) and not (resolved == root / "artifacts" or root / "artifacts" in resolved.parents):
        raise ValueError("output directory inside the repository must be under artifacts/ (ignored by git)")
    return resolved


def _refuse_holdout_run(contract: dict[str, Any], root: Path) -> None:
    if contract.get("run_kind") != HOLDOUT_RUN:
        return
    reset = json.loads((root / RESET_CONFIG).read_text())
    if "holdout_evaluation" in reset.get("paused_work", []):
        raise ValueError("holdout scoring refused: the standing research policy pauses holdout_evaluation")
    raise ValueError("holdout scoring is not implemented by this runner; it needs its own reviewed change")


def run(root: Path, *, mode: str, contract_path: Path, output_dir: Path, data_manifest: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    contract = json.loads((root / contract_path).resolve().read_text())
    canonical = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out = _output_dir(output_dir, root)
    _refuse_holdout_run(contract, root)  # before any field check or file read
    spec = contract_spec(contract)
    if mode == "validate-contract":
        result = dict(status="contract_valid", registered=contract.get("status") == "registered", contract_hash=canonical,
                      campaign_id=contract["campaign_id"], data_read=False, trial_claimed=False)
        write_json(out / "contract_validation.json", result)
        return result
    if contract.get("status") != "registered":
        raise ValueError("contract is not registered; a draft cannot be audited, preflighted or fitted")
    reset = json.loads((root / RESET_CONFIG).read_text())
    if contract["campaign_id"] not in reset.get("registered_trials", []):
        raise ValueError("research reset does not list this campaign in registered_trials")
    state_path = root / "artifacts" / contract["campaign_id"] / "campaign_state.json"
    if not state_path.is_file():
        raise ValueError("original campaign registration is required")
    state = register_campaign(state_path, contract)
    if state["trials"]:
        return {"status": "budget_already_claimed", "trials": state["trials"]}
    if data_manifest is None:
        raise ValueError("--data-manifest is required for the support audit, preflight and fit")
    reader = ManifestReader(data_manifest, contract, canonical)
    calendar = session_calendar(contract)
    panel = load_dates_panel(reader, calendar, spec)
    universe = build_universe(panel, spec)
    events = assign_weights(schedule_events(panel, universe, spec, exit_mode=spec.exit_session), len(calendar.dates), spec)
    caps_frame = reader.market_caps()
    caps = None if caps_frame is None else _matrix(caps_frame, "market_cap", calendar.sessions, list(panel.securities))
    blocked = dict(trial_claimed=False, holdout_evaluated=False, promotion_authority=False)
    audit = dict(support_summary(panel, universe, events, spec), audit="event_and_session_date_only",
                 market_cap_top_overlap=None if caps is None else market_cap_overlap(panel, universe, caps, spec),
                 contract_hash=canonical, adjusted_prices_read=False, returns_computed=False,
                 strategy_outcomes_computed=False, **blocked)
    write_json(out / "support_audit.json", audit)
    if mode == "support-audit":
        return audit
    if audit["status"] != SUPPORT_OK:
        write_json(out / "preflight.json", dict(blocked, status="blocked_sampling_support", reasons=audit["blocking_reasons"]))
        return dict(blocked, status="blocked_sampling_support", reasons=audit["blocking_reasons"])
    code_root = Path(__file__).resolve().parents[1]
    code_hashes = {p: digest(code_root / p) for p in CODE_FILES}
    provenance = reader.provenance()
    signature = evidence_signature(canonical, provenance, code_hashes)
    adjusted, benchmark, reasons = load_returns(reader, panel, spec)
    preflight = dict(blocked, status="blocked_price_validated_support" if reasons else "preflight_passed", reasons=reasons,
                     signature=signature, contract_hash=canonical, eligible_events=audit["eligible_events"], code=code_hashes,
                     provenance_sha256=hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest())
    write_json(out / "preflight.json", preflight)
    if mode != "fit" or reasons:
        return preflight
    claim_campaign_trial(state_path, hypothesis_id=contract["hypotheses"][0], evidence_signature=signature,
                         evaluation_start=contract["development_start"], evaluation_end=contract["development_end"],
                         quality_passed=True)
    # A crash after the claim intentionally prevents automatic re-evaluation.
    alternatives = {name: assign_weights(schedule_events(panel, universe, spec, exit_mode=name), len(calendar.dates), spec)
                    for name in spec.alternatives}
    report, entered, sessions = evaluate(panel, universe, events, adjusted, benchmark, spec, caps=caps,
                                         alternatives=alternatives)
    hashes = {}
    for name, table in (("predicted_events.csv", events), ("entries.csv", entered), ("sessions.csv", sessions)):
        atomic_write_text(out / name, table.to_csv(index=False))
        hashes[name] = digest(out / name)
    report.update(signature=signature, contract_hash=canonical, output_sha256=hashes, support_audit=audit,
                  holdout_evaluated=False, promotion_authority=False, runtime_authority=False, orders_sent=0, models_fitted=0,
                  evidence_type="historical_daily_close_to_close_markouts_on_edgar_acceptance_times_not_executable_fills")
    report_path = out / "report.json"
    write_json(report_path, report)
    finish_campaign_trial(state_path, evidence_signature=signature, decision=report["decision"], report_path=report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-root", type=Path, required=True,
                        help="holds config/research_reset.json and the campaign ledger under artifacts/")
    parser.add_argument("--contract", type=Path, required=True,
                        help="campaign contract, relative to the repository root unless absolute")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where this stage writes its artifact; never inside /var/lib/ai-trading-bot")
    parser.add_argument("--data-manifest", type=Path, help="hash manifest of the input files (not for --validate-contract)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-contract", action="store_true", help="contract fields only; reads no data, never claims")
    mode.add_argument("--support-audit", action="store_true",
                      help="dates, filings, unadjusted close and volume only; never reads returns or claims")
    mode.add_argument("--preflight", action="store_true", help="support audit and price checks; never claims")
    mode.add_argument("--fit", action="store_true", help="claim the single trial once (the owner's word) and evaluate")
    args = parser.parse_args(argv)
    selected = next(name for name in ("validate-contract", "support-audit", "fit", "preflight")
                    if getattr(args, name.replace("-", "_")))
    result = run(args.repository_root, mode=selected, contract_path=args.contract, output_dir=args.output_dir,
                 data_manifest=args.data_manifest)
    status = result.get("decision", result.get("status"))
    LOGGER.info("EARNINGS_PREANNOUNCEMENT_TRIAL_RESULT", extra={"mode": selected, "status": status})
    return 0 if status in ("contract_valid", SUPPORT_OK, "preflight_passed") or "decision" in result else 2


if __name__ == "__main__":
    raise SystemExit(main())
