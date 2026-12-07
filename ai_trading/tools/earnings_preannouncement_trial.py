"""One offline earnings-window trial: buy before a predicted release, sell after it is public; never trades.

For each stock in a monthly liquid universe the trial predicts the firm's next earnings reaction
session P from its own past Form 8-K Item 2.02 filings, buys in the closing auction a fixed number
of sessions before P, and sells in the closing auction of the first session whose decision time
sees a new Item 2.02 acceptance on EDGAR, or at a time stop after P. Every parameter, including
every open owner decision in the draft contract and every reading this runner needs where the draft
is silent or ambiguous, comes from the contract file; a missing field is an error naming it and its
decision number (``FIELDS``). The scoring core is pure: it takes a session calendar, a securities
master, filings and daily bars and returns event rows and one accounting row per close-to-close
interval.

Inputs are CSV files named in a hash manifest (``--data-manifest``) whose schema is fixed here, so
no vendor is hard-wired:

* ``prices``: ``security_id, session, close_unadjusted, volume_unadjusted, close_adjusted``; one row
  per security and session, delisted securities included. ``close_unadjusted`` and
  ``volume_unadjusted`` are as traded on that day: a later split must not change an earlier row.
  A column named plain ``volume`` is refused because its adjustment basis is unknown;
* ``securities``: ``security_id, ticker, cik, category, exchange, sector, valid_from, valid_to``;
  dated rows, ``valid_to`` empty while still valid on the last development day. Two declared bases
  are accepted (``check_master_history``): ``point_in_time_history`` (no parser exists for one) and,
  from the Sharadar TICKERS parser only, ``dated_existence_last_recorded_attributes``: one row per
  security dated by its first and last price dates, carrying its last recorded attributes over its
  whole life, which the owner ruled acceptable as a stated limitation (``MASTER_LIMITATIONS``, carried
  into every audit, preflight and report);
* ``filings``: ``accession, cik, form, items, accepted_at, period_of_report``; ``items`` lists item
  numbers separated by ``;`` only (``2.02;9.01``); ``accepted_at`` is exactly
  ``YYYY-MM-DDTHH:MM:SS`` followed by ``Z`` or ``+HH:MM``/``-HH:MM`` and must denote the true instant
  of EDGAR acceptance;
* ``benchmark``: ``symbol, session, close_adjusted`` for the second control;
* ``market_caps`` (optional, reported-only splits): ``security_id, session, market_cap``.

What each file is comes from the provenance record its parser wrote (``input_provenance``), never
from the manifest, which may carry only ``schema``, ``contract_hash`` and ``files`` (each with
``path``, ``sha256`` and ``provenance``). ``verify_provenance`` refuses a file unless its parser is
one accepted for that input (``INPUT_ADAPTERS``) at the code hash now running, the record was made
for this contract with the contract's ``input_readings``, it names this very file and hash, and
its declaration is what that parser always writes and what the contract needs:
``accepted_at_basis`` ``utc_instant`` and the contract's provider for filings; ``as_traded``
close, volume rebuilt by the contract's ``as_traded_volume_rebuild`` and the contract's
``prices.return_basis`` for prices; ``point_in_time_history`` for securities, or
``dated_existence_last_recorded_attributes`` when the Sharadar TICKERS parser wrote them (``static_snapshot``
and any other basis are refused); the benchmark symbol and the stock return basis for the benchmark
(the Sharadar fund-prices parser). No parser exists for market caps, which are optional. A provenance record is a file and can be forged by hand; it ties declarations to what the
parser did, and the structural checks (strict dates, ``check_master_history``, bars inside master
rows) do not rely on it. The support audit adds a check that catches the commonest timestamp error
(Eastern wall time labelled as UTC moves the after-close peak to midday), but it cannot prove the
basis.

The holdout window is read from ``config/research_reset.json`` (``holdout_start``/``holdout_end``)
under the repository root, never hard-coded, and the contract must repeat it exactly. Before any
value of any file is read, every file's date columns alone are scanned: a value that is not a strict
ISO date (``YYYY-MM-DD``) or timestamp, a blank required date, or a row dated inside that window
stops the run (a filing is dated by its UTC instant, its New York date and its period of report).
Every row is then checked against the development window while the file is streamed: a row in
2026 or outside the contract's history windows is a hard error, and a filing is refused when
either its UTC instant or its New York date falls outside. A holdout-scoring run is refused.

Modes. Each writes its artifact under ``--output-dir``; the campaign ledger stays at
``<repository-root>/artifacts/<campaign_id>/campaign_state.json``, so a new output directory never
resets the budget, and ``--repository-root`` must be the git top-level of the checkout running this
code (``require_repository_root``), so a copied root with an unclaimed ledger is refused:

* ``--validate-contract`` checks the contract only; it reads no data and needs no registration;
* ``--support-audit`` reads dates, identifiers, filings and the unadjusted close and volume that the
  universe rule ranks on; it never reads the adjusted close, computes no return and never claims;
* ``--preflight`` runs the audit, then verifies prices; it never claims the trial;
* ``--fit`` claims the single trial (the owner's word), scores it and writes the report;
* ``--dry-run-scale`` generates full-size synthetic inputs and runs the whole fit path against a
  throwaway repository root and ledger created inside the output directory, to measure memory and
  time before any claim; it never reads the repository's ledger or research policy.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import resource
import subprocess
import tempfile
import time as clock
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import cache, cached_property
from importlib import metadata
from pathlib import Path
from statistics import NormalDist
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd

from ai_trading.config.research_policy import holdout_window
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
CODE_FILES = ("tools/earnings_preannouncement_trial.py", "tools/earnings_trial_edgar.py", "tools/earnings_trial_sharadar.py",
              "tools/earnings_trial_sharadar_funds.py", "tools/earnings_trial_edgar_fetch.py",
              "tools/earnings_trial_edgar_probe.py", "tools/earnings_trial_manifest.py",
              "tools/intraday_momentum_trial.py", "tools/swing_reversal_trial.py", "tools/volatility_target_trial.py",
              "tools/registered_strategy_trial.py", "tools/research_feasibility.py", "tools/experiment_ledger.py",
              "config/research_policy.py", "utils/market_calendar.py")
PROTECTED_OUTPUT_ROOTS = (Path("/var/lib/ai-trading-bot"),)
INPUT_SCHEMA = "earnings_preannouncement_trial_inputs_v3"
SUPPORT_OK = "support_possible_not_strategy_eligible"
STRESS_ROLE = "required_positive_at_stress"
COST_ROLES = ("decision", STRESS_ROLE, "reported_only")
ENTERED = "entered"
HOLDOUT_RUN = "holdout_consistency_check"
DRY_RUN_CAMPAIGN = "dry_run_scale_not_a_trial"
EXIT_R, EXIT_R1, EXIT_P1 = "close_of_R", "close_of_R_plus_1", "close_of_P_minus_1_or_earlier_detection"
CHUNK_ROWS = 250_000
EVENT_COLUMNS = ("cik", "release_ordinal", "history_last_release", "history_visible_index", "next_release_index",
                 "next_release_visible_index", "prediction_method", "predicted_index", "predicted_session", "entry_index",
                 "entry_session", "security_id", "security_index", "ticker", "sector", "status")

PRICE_COLUMNS = ["security_id", "session", "close_unadjusted", "volume_unadjusted", "close_adjusted"]
SECURITY_COLUMNS = ["security_id", "ticker", "cik", "category", "exchange", "sector", "valid_from", "valid_to"]
FILING_COLUMNS = ["accession", "cik", "form", "items", "accepted_at", "period_of_report"]
BENCHMARK_COLUMNS = ["symbol", "session", "close_adjusted"]
MARKET_CAP_COLUMNS = ["security_id", "session", "market_cap"]
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})")
ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
ITEMS = re.compile(r"(?:\d+(?:\.\d+)?(?:;\d+(?:\.\d+)?)*)?")
CLOCK = re.compile(r"\d{2}:\d{2}")
MANIFEST_KEYS = {"schema", "contract_hash", "files", "generated_at"}
PROVENANCE_SCHEMA = "earnings_trial_input_provenance_v1"
CODE_ROOT = Path(__file__).resolve().parents[2]  # the checkout holding this module; parser paths are relative to it
EDGAR_ADAPTER = "ai_trading/tools/earnings_trial_edgar.py"
SHARADAR_ADAPTER = "ai_trading/tools/earnings_trial_sharadar.py"
SYNTHETIC_ADAPTER = "synthetic_fixture_not_market_data"  # tests and --dry-run-scale only; a real run refuses it
FUNDS_ADAPTER = "ai_trading/tools/earnings_trial_sharadar_funds.py"
# The parsers whose output each input may be; none exists for market caps (optional). The Sharadar TICKERS parser's
# securities carry the dated-existence basis the owner ruled on (December 5, 2026), which ``FIXED_DECLARATIONS`` pins.
INPUT_ADAPTERS: dict[str, tuple[str, ...]] = {"filings": (EDGAR_ADAPTER,), "prices": (SHARADAR_ADAPTER,),
                                              "securities": (SHARADAR_ADAPTER,), "benchmark": (FUNDS_ADAPTER,),
                                              "market_caps": ()}
POINT_IN_TIME = "point_in_time_history"
DATED_EXISTENCE = "dated_existence_last_recorded_attributes"
FIXED_DECLARATIONS = {(SHARADAR_ADAPTER, "securities"): dict(securities_master_basis=DATED_EXISTENCE)}
# What a result built on each securities basis cannot claim; every audit, preflight, report and claim carries it.
MASTER_LIMITATIONS = {
    POINT_IN_TIME: None,
    DATED_EXISTENCE: (
        "Securities master basis dated_existence_last_recorded_attributes (owner ruling, December 5, 2026). Each "
        "security's category, exchange, ticker, CIK and sector are its last recorded values, applied over its whole "
        "priced life; its existence is dated by its first and last price dates. Changes of exchange, category, ticker "
        "or CIK during its life are not modelled. (a) A security whose last recorded exchange or category is outside "
        "the contract's lists is left out over its whole life, including years in which it would have qualified. "
        "Securities that later moved off a listed exchange, often after poor results, are therefore missing from the "
        "event sample, which can favour the strategy. (b) The values are as recorded on the vendor's export date, "
        "which is after development end, so listing changes made after development end reach the development "
        "universe. (c) A company's filings are fetched under its last recorded CIK only, so releases filed under an "
        "earlier CIK are missing, and those firm-periods have no events (the audit counts universe member-months with "
        "no qualifying filing in the prior 400 days)."),
}
LATE_ACCEPTANCE_RULE = "after_17_30_next_federal_business_day_06_00"
# The acceptance-lag rule: when a filing's period of report precedes its New York acceptance date, the release day is
# the period of report, either always (the registered rule) or only when the filing was accepted within the Form 8-K
# filing deadline (General Instruction B.1: four business days after the event; an event on a Saturday, Sunday or
# holiday starts the count on the next business day). A filing accepted later is dated from its acceptance time.
LAG_RULE_ALWAYS = "period_of_report_before_acceptance_date_uses_first_session_on_or_after_it"
LAG_RULE_WITHIN_DEADLINE = "period_of_report_within_four_federal_business_days_else_acceptance_time"
FILING_DEADLINE_BUSINESS_DAYS = 4
# Entries after the release: a contract gates them with the registered count ceiling on events whose own release is
# inside their ranking window, with this share ceiling on events whose release session is strictly before the entry
# session while the filing was not yet visible (the deadline-bounded dating rule only), or with both; it must state at
# least one. A contract without this key keeps only the count ceiling.
AFTER_RELEASE_SHARE_KEY = "maximum_share_events_release_session_before_entry_session_filing_not_visible"
LATE_ACCEPTANCE_LIMITATION = (
    "Filings accepted after 17:30 New York time, or on a day that is not a federal business day, are treated as "
    "public at 06:00 New York time on the next federal business day (owner-delegated reading, December 5, 2026; "
    "the dissemination fact is unverified, and this reading can only delay visibility). Federal business days skip "
    "weekends and the holidays of 5 U.S.C. 6103 with their observed days; one-off closures by executive order are not "
    "modelled.")
DISSEMINATION_CUTOFF = time(17, 30)
DISSEMINATION_START = time(6, 0)
NO_RECENT_FILING_DAYS = 400
ADAPTER_READINGS = {EDGAR_ADAPTER: ("edgar_acceptance_time_basis", "edgar_rows_after_development_end",
                                    "edgar_maximum_unexplained_offset_share", "edgar_maximum_invalid_header_share",
                                    "edgar_maximum_invalid_headers_per_cik", "edgar_co_registrant_filings"),
                    SHARADAR_ADAPTER: ("as_traded_volume_rebuild", "sharadar_sep_columns"), FUNDS_ADAPTER: (),
                    SYNTHETIC_ADAPTER: ()}
LIBRARIES = ("pandas_market_calendars", "exchange_calendars", "pandas", "numpy")
# The columns that date each input row; the holdout scan reads these alone before any value is read.
DATE_COLUMNS = {"prices": ("session",), "benchmark": ("session",), "market_caps": ("session",),
                "securities": ("valid_from", "valid_to"), "filings": ("accepted_at", "period_of_report")}
OPTIONAL_DATE_COLUMNS = {("securities", "valid_to")}  # blank while the row is still valid; every other date is required
TIMESTAMP_COLUMNS = {("filings", "accepted_at")}

# Every contract field the runner reads. Each has a decision number and a plain description shown
# when it is missing; none has a default. ``OD<n>`` is the draft's numbered owner decision n (OD0 is
# the campaign id's date suffix); ``A<n>`` is a reading the draft leaves open, added by this runner;
# ``draft`` is a value the draft fixes, to be transcribed; ``structure`` is contract bookkeeping.
FIELDS: dict[str, tuple[str, str]] = {
    "campaign_id": ("OD0", "campaign id; its date suffix is the registration date"),
    "status": ("structure", "registered once the owner registers it"),
    "run_kind": ("structure", "development_trial (holdout_consistency_check is refused)"),
    "runner": ("structure", f"must name {RUNNER}"),
    "max_trials": ("structure", "exactly 1"),
    "hypotheses": ("structure", "the single registered hypothesis id"),
    "versions": ("structure", "long_only only"),
    "promotion_authority": ("structure", "must be false"),
    "runtime_authority": ("structure", "must be false"),
    "owner_decisions.hypothesis_approved": ("OD1", "approve the hypothesis in its hold-through form (must be true)"),
    "owner_decisions.window": ("OD2", "Sharadar tier: window A (10 years) or B (full history)"),
    "development_start": ("OD2", "first date any row may carry: the earlier of the two history starts"),
    "price_history_start": ("OD2", "PENDING DATA: the tier's exact first price date"),
    "release_history_start": ("OD2", "first filing date read for the release history"),
    "scoring_start": ("OD2", "first scoring session, after the 63-session universe warm-up"),
    "development_end": ("draft", "last development date, 2025-12-31"),
    "holdout_start": ("draft", "2026-09-09"),
    "holdout_end": ("draft", "2026-12-08"),
    "annualization": ("A38", "sessions per year used for Sharpe and turnover (reported only)"),
    "session_rules.timezone": ("draft", "America/New_York"),
    "session_rules.calendar": ("draft", "exchange_calendar"),
    "session_rules.decision_lead_minutes_before_close": ("draft", "15: the 15:45 decision on a 16:00 close"),
    "session_rules.decision_time_on_early_close": (
        "A1", "decision time on an early-close session: the same lead before that session's actual close"),
    "session_rules.filing_visibility": (
        "A2", "whether a filing accepted exactly at a decision time is seen by that decision (one rule for "
              "prediction, no-entry and exit)"),
    "universe.size": ("draft", "500"),
    "universe.categories": ("draft", "Domestic Common Stock"),
    "universe.exchanges": ("draft", "NYSE, NASDAQ, NYSE American"),
    "universe.minimum_unadjusted_close": ("draft", "10 dollars on the prior session"),
    "universe.minimum_history_sessions": ("draft", "63"),
    "universe.dollar_volume_window_sessions": ("draft", "63"),
    "universe.missing_bar_rule": ("A3", "how the 63-session median dollar volume treats a missing bar"),
    "universe.tie_break": ("A4", "order of names with equal median dollar volume: security id ascending"),
    "event_source.provider": ("OD3", "release-date source: sec_edgar (sharadar_events is refused: per vendor documentation "
                                     "that table carries a date only, and the exit rule needs the time of day)"),
    "event_source.forms": ("A5", "which forms count, e.g. [\"8-K\"] (whether 8-K/A counts)"),
    "event_source.items": ("OD14", "[\"2.02\"], or [\"2.02\", \"12\"] to include Item 12 filings"),
    "event_source.acceptance_time_of_day_required": ("draft", "true: the exit rule needs the time of day"),
    "event_source.dedupe_days": ("draft", "60"),
    "event_source.dedupe_anchor": ("A6", "what the 60-day span is measured from: the last kept release or the last filing"),
    "event_source.dedupe_boundary": ("A7", "whether a filing exactly 60 days later is ignored"),
    "event_source.plausible_acceptance_window_new_york": (
        "A8", "PENDING DATA: earliest and latest New York acceptance time accepted, e.g. {start: 06:00, end: 22:00}; "
              "any filing outside, or at midnight, is refused"),
    "release_session_rule.close_time_basis": (
        "A9", "on an early close, whether 'the 16:00 close' means the actual close or 16:00"),
    "release_session_rule.acceptance_lag_rule": (
        "draft", f"period of report before the acceptance date: first session on or after it ({LAG_RULE_ALWAYS}); or "
                 f"only when the filing was accepted within the Form 8-K filing deadline of four federal business days "
                 f"after the report date, and otherwise from the acceptance time like a filing with no lag "
                 f"({LAG_RULE_WITHIN_DEADLINE})"),
    "release_session_rule.late_acceptance_visibility": (
        "DR", f"when a filing becomes public: acceptance_time, or {LATE_ACCEPTANCE_RULE} (accepted after 17:30 New York "
              "time or on a non-business day: public at 06:00 on the next federal business day; it can only delay)"),
    "securities_master.basis": (
        "SM", f"the securities master's declared basis: {POINT_IN_TIME}, or {DATED_EXISTENCE} (the owner's ruling for "
              "the Sharadar TICKERS snapshot; its limitation is carried into every result)"),
    "prediction_rule.year_ago_days": ("draft", "364"),
    "prediction_rule.year_ago_lag_releases": ("draft", "4 (R(k-4))"),
    "prediction_rule.bound_min_days": ("draft", "56"),
    "prediction_rule.bound_max_days": ("draft", "119"),
    "prediction_rule.median_gap_count": ("draft", "4"),
    "prediction_rule.minimum_gaps": ("draft", "2"),
    "prediction_rule.fractional_median_gap": ("A10", "rounding of a fractional median gap: ceil, floor or round_half_up"),
    "ticker_mapping.ambiguous": ("draft", "not_traded"),
    "ticker_mapping.ambiguity_scope": (
        "A11", "which of a CIK's securities count when deciding it maps to more than one: all, or only those in the "
               "universe's categories and exchanges"),
    "entry.offset_sessions_before_P": ("OD6", "entry session: P-6 (6) or P-3 (3)"),
    "entry.execution": ("OD7", "market_on_close (next-open is not implemented)"),
    "exit_rule.public_information_basis": ("draft", "edgar_acceptance_only"),
    "exit_rule.exit_session": ("OD4", "exit at the close of R or of R+1"),
    "exit_rule.time_stop_sessions_after_P": ("OD5", "time stop: P+5 (5) or P+10 (10)"),
    "exit_rule.execution": ("OD7", "market_on_close"),
    "no_entry.recent_release_days": ("draft", "45"),
    "no_entry.recent_release_basis": ("A12", "whether the 45-day no-entry rule counts any Item 2.02 filing or kept releases only"),
    "delisting.exit": ("draft", "last_available_close"),
    "delisting.stress_return": ("draft", "-0.30"),
    "delisting.stress_mode": ("A13", "the -30% stress replaces the final interval's return"),
    "delisting.missing_bar_while_held": ("A14", "a halted position is carried at its last close"),
    "sizing.slot_weight": ("OD8", "weight of each new position: 0.01 (1%) or 0.02 (2%)"),
    "sizing.gross_cap": ("draft", "1.0"),
    "sizing.same_close_exits_free_capacity": (
        "A15", "whether positions sold in the same closing auction free room under the cap (a delisting never does)"),
    "sizing.zero_weight_entries_block_reentry": (
        "A16", "whether an entry scaled to zero weight by the cap still counts as holding the CIK"),
    "prices.return_basis": ("OD13", "total_return_adjusted_close or price_return_dividends_omitted"),
    "input_readings.edgar_acceptance_time_basis": (
        "IR1", "OPEN OWNER DECISION: where the EDGAR acceptance time comes from: utc_instant reads the submissions JSON "
               "acceptanceDateTime as a true UTC instant; new_york_wall_time reads each qualifying filing's own header "
               "ACCEPTANCE-DATETIME as New York wall time (earnings_trial_edgar_probe.py compares the two)"),
    "input_readings.edgar_rows_after_development_end": (
        "IR2", "OPEN OWNER DECISION: refuse a submissions file holding any row dated after development_end (refuse; also "
               "the setting for files bounded by date at acquisition), or drop_after_loading_whole_file (json.loads "
               "parses every field of every row; rows dated after development_end are then dropped before any other "
               "field of theirs is used)"),
    "input_readings.sharadar_sep_columns": (
        "IR3", "the SEP columns the Sharadar parser reads, per vendor documentation and the export's header: "
               "{close_unadjusted: closeunadj, split_adjusted_close: close, split_adjusted_volume: volume, "
               "close_adjusted: closeadj under total_return_adjusted_close or close under price_return_dividends_omitted}"),
    "input_readings.edgar_maximum_unexplained_offset_share": (
        "IR5", "under header times, the largest share of qualifying filings whose JSON time differs from the header "
               "time by neither 0 nor New York's UTC offset that day (4 h daylight, 5 h standard); above it the "
               "EDGAR parse stops"),
    "input_readings.edgar_maximum_invalid_header_share": (
        "IR6", "under header times, the largest share of qualifying filings of parsed companies that may be left out "
               "because the fetch recorded their header as invalid (no acceptance time); a left-out filing produces no "
               "event and is missing from its company's release history; above it the EDGAR parse stops"),
    "input_readings.edgar_maximum_invalid_headers_per_cik": (
        "IR8", "the most qualifying filings one company may lose to invalid headers (a co-registrant accession counts "
               "against each of its CIKs); above it the EDGAR parse stops"),
    "input_readings.edgar_co_registrant_filings": (
        "IR7", "a filing listed under more than one company's CIK (co-registrant): keep_under_every_cik writes it once "
               "for each of them; where both companies have a universe security, one release yields two events in "
               "related securities"),
    "input_readings.as_traded_volume_rebuild": (
        "IR4", "OPEN OWNER DECISION: how as-traded volume is rebuilt from SEP's split-adjusted volume (per vendor "
               "documentation SEP has no as-traded volume); implemented: split_adjusted_rescaled_by_close_ratio "
               "(volume x close / closeunadj)"),
    "primary_per_side_cost_bps": ("OD7", "2 (MOC)"),
    "cost_tiers": ("draft", "decision 2, stress 5, reported 1 and 10"),
    "costs.entry_cost_interval": ("A17", "the entry side is booked in the position's first held interval"),
    "controls.deciding": ("OD9", "exposure_matched_equal_weight_universe"),
    "controls.second": ("OD9", "exposure_matched_spy"),
    "controls.benchmark_symbol": ("draft", "SPY"),
    "controls.equal_weight_universe_month": (
        "A18", "which month's members spread the control on a month-boundary interval"),
    "controls.missing_member_return": (
        "A19", "a universe member without a close: dropped from that interval, or carried at its last close like a held position"),
    "folds": ("draft", "calendar_year_of_session"),
    "bootstrap.unit": ("draft", "circular_blocks_of_observations"),
    "bootstrap.block_sessions": ("draft", "21"),
    "bootstrap.replicates": ("draft", "10000"),
    "bootstrap.seed": ("draft", "20261124"),
    "bootstrap.lower_quantile": ("draft", "0.0125"),
    "bootstrap.quantile_method": ("A20", "interpolation of the bootstrap percentile (numpy method, e.g. linear)"),
    "support_thresholds.minimum_scoring_sessions": ("OD2", "PENDING DATA: 2,000 (A) or 4,800 (B) scored intervals"),
    "support_thresholds.minimum_supported_years": ("OD2", "PENDING DATA: 8 (A) or 19 (B)"),
    "support_thresholds.minimum_sessions_per_supported_year": ("draft", "230"),
    "support_thresholds.minimum_events_per_supported_year": ("draft", "1,200"),
    "support_thresholds.minimum_eligible_events": ("OD2", "PENDING DATA: 12,000 (A) or 30,000 (B)"),
    "support_thresholds.minimum_median_universe_size": ("draft", "480"),
    "support_thresholds.capture_band_sessions": ("draft", "5"),
    "support_thresholds.minimum_capture_band_share": ("draft", "0.60"),
    "support_thresholds.capture_band_basis": (
        "A21", "whether 'accepted within [P-5, P+5]' is measured by the release session R or by the detection session"),
    "support_thresholds.within_one_session_band": ("draft", "1"),
    "support_thresholds.minimum_share_within_one_session": ("OD10", "a share, or null for report only"),
    "support_thresholds.maximum_acceptance_lag_share": ("OD11", "PENDING DATA: a share (recommended 0.10), or null"),
    "support_thresholds.maximum_events_with_own_release_in_ranking_window": (
        "draft", "0; or null for report only when the contract states the share ceiling "
                 f"support_thresholds.{AFTER_RELEASE_SHARE_KEY} (at least one of the two)"),
    "support_thresholds.minimum_resolved_cik_share": ("draft", "0.95"),
    "support_thresholds.maximum_share_member_months_cik_not_found_at_fetch": (
        "FC", "the largest share of universe member-months whose company's EDGAR submissions file was not found (404) "
              "at fetch; above it the audit blocks (a company never parsed for any other reason always blocks)"),
    "support_thresholds.minimum_executed_events": ("OD2", "10,000 (A) or 25,000 (B) positive-weight events, after the claim"),
    "support_thresholds.eligible_event_definition": (
        "A22", "what counts as an eligible event (and toward a supported year, by entry-session year): every entry "
               "in the dates-only schedule, or only entries with positive weight after the cap"),
    "support_thresholds.acceptance_hours": (
        "A23", "PENDING DATA: New York acceptance-hour check: an expected window with a minimum share (the after-close "
               "peak) and an implausible window with a maximum share"),
    "support_audit.required_before_claim": ("draft", "true"),
    "support_audit.kind": ("draft", "event_and_session_date_only"),
    "support_audit.universe_basis": ("A24", "the dates-only audit reads unadjusted close and volume to build the universe"),
    "acceptance.positive_lower_bound_vs_equal_weight_at_primary": ("draft", "true (criterion 2)"),
    "acceptance.positive_lower_bound_vs_cash_at_primary": ("draft", "true (criterion 3)"),
    "acceptance.positive_mean_vs_spy_at_primary": ("draft", "true (criterion 4)"),
    "acceptance.positive_mean_vs_equal_weight_at_stress": ("draft", "true (criterion 5)"),
    "acceptance.minimum_positive_years": ("OD2", "6 (A) or 14 (B) (criterion 6)"),
    "acceptance.positive_mean_vs_equal_weight_under_delisting_stress": ("draft", "true (criterion 7)"),
    "acceptance.decay_check_period": ("OD2", "null for window A; {start, end} = 2016-2025 for B (criterion 8)"),
    "overlap_diagnostic.basket_size": ("draft", "30"),
    "overlap_diagnostic.second_variant_universe_size": ("draft", "300: the swing trial's universe size (reported only)"),
    "overlap_diagnostic.second_variant_ranking": (
        "A30", "the second variant's 300 are the top 300 of this contract's universe by this contract's dollar-volume rank"),
    "overlap_diagnostic.lookback_sessions": ("draft", "5 (the swing trial's signal)"),
    "overlap_diagnostic.minimum_group_size": ("draft", "5 (the swing trial's signal)"),
    "overlap_diagnostic.return_window_end": ("A25", "the trailing 5-session return ends at the entry close or the prior close"),
    "overlap_diagnostic.unranked_entries": ("A26", "entries without a 5-session return count as out of basket"),
    "overlap_diagnostic.pass_condition": ("A27", "out-of-basket positions alone must have a positive bootstrap lower bound vs the control"),
    "overlap_diagnostic.subset_weights": ("A28", "out-of-basket positions keep their full-run weights"),
    "overlap_diagnostic.label_rule": (
        "A29", "apply overlaps_consumed_reversal only when it sank an otherwise passing result, or whenever the "
               "out-of-basket test fails"),
    "overlap_diagnostic.notice_ratio": ("draft", "2"),
    "reported_only.alternative_versions": (
        "A31", f"the versions not chosen, from {EXIT_R}, {EXIT_R1}, {EXIT_P1} (the first draft's exit, with an "
               "earlier detected release ending it sooner)"),
    "reported_only.trailing_window_end": ("A32", "trailing measures for the splits end at the entry close or the prior close"),
    "reported_only.split_breakpoints": ("A33", "split breakpoints pooled over entries, or from the universe on the entry session"),
    "reported_only.volatility_sessions": ("draft", "63"),
    "reported_only.prior_return_sessions": ("A34", "length of the 'prior 12-month' return, in sessions"),
    "reported_only.so_wang_split": ("OD15", "add the So-Wang quintile split (true/false)"),
    "reported_only.so_wang_sessions": ("draft", "3"),
    "reported_only.event_abnormal_benchmark": (
        "A35", "who the 'non-announcers' are: members not held that session, or members without a release nearby"),
    "reported_only.non_announcer_window_sessions": ("A36", "sessions either side of a release that make a member an announcer"),
    "reported_only.cluster_quarter_of": ("A37", "the event t-statistic clusters by the quarter of the entry or the exit session"),
    "holdout_policy.consistency_check_adopted": ("OD12", "adopt the holdout check as written (recorded only; never run here)"),
}
REQUIRED_FIELDS = {path: f"{code}: {text}" for path, (code, text) in FIELDS.items()}
NULLABLE_FIELDS = {"support_thresholds.minimum_share_within_one_session",
                   "support_thresholds.maximum_events_with_own_release_in_ranking_window",
                   "support_thresholds.maximum_acceptance_lag_share", "acceptance.decay_check_period"}
CHOICES: dict[str, tuple[str, ...]] = {
    "run_kind": ("development_trial", HOLDOUT_RUN),
    "owner_decisions.window": ("A", "B"),
    "session_rules.timezone": ("America/New_York",),
    "session_rules.calendar": ("exchange_calendar",),
    "session_rules.decision_time_on_early_close": ("lead_minutes_before_actual_close",),
    "session_rules.filing_visibility": ("accepted_at_or_before_decision_time", "accepted_strictly_before_decision_time"),
    "universe.missing_bar_rule": ("median_over_available_bars_in_window", "require_bar_on_every_window_session"),
    "universe.tie_break": ("security_id_ascending",),
    "event_source.provider": ("sec_edgar",),
    "event_source.dedupe_anchor": ("last_kept_release", "last_any_filing"),
    "event_source.dedupe_boundary": ("ignore_if_fewer_days_than_dedupe_days", "ignore_if_at_most_dedupe_days"),
    "release_session_rule.close_time_basis": ("actual_session_close", "fixed_16_00"),
    "release_session_rule.acceptance_lag_rule": (LAG_RULE_ALWAYS, LAG_RULE_WITHIN_DEADLINE),
    "release_session_rule.late_acceptance_visibility": ("acceptance_time", LATE_ACCEPTANCE_RULE),
    "securities_master.basis": (POINT_IN_TIME, DATED_EXISTENCE),
    "prediction_rule.fractional_median_gap": ("ceil", "floor", "round_half_up"),
    "ticker_mapping.ambiguous": ("not_traded",),
    "ticker_mapping.ambiguity_scope": ("all_securities_of_the_cik", "securities_in_universe_categories_and_exchanges"),
    "entry.execution": ("market_on_close",),
    "exit_rule.execution": ("market_on_close",),
    "exit_rule.public_information_basis": ("edgar_acceptance_only",),
    "exit_rule.exit_session": (EXIT_R, EXIT_R1),
    "no_entry.recent_release_basis": ("any_qualifying_filing", "deduplicated_release"),
    "delisting.exit": ("last_available_close",),
    "delisting.stress_mode": ("replace_final_interval_return",),
    "delisting.missing_bar_while_held": ("carry_at_last_close",),
    "prices.return_basis": ("total_return_adjusted_close", "price_return_dividends_omitted"),
    "input_readings.edgar_acceptance_time_basis": ("utc_instant", "new_york_wall_time"),
    "input_readings.edgar_rows_after_development_end": ("refuse", "drop_after_loading_whole_file"),
    "input_readings.as_traded_volume_rebuild": ("split_adjusted_rescaled_by_close_ratio",),
    "input_readings.edgar_co_registrant_filings": ("keep_under_every_cik",),
    "costs.entry_cost_interval": ("first_held_interval",),
    "controls.deciding": ("exposure_matched_equal_weight_universe",),
    "controls.second": ("exposure_matched_spy",),
    "controls.equal_weight_universe_month": ("month_of_interval_start_session", "month_of_interval_end_session"),
    "controls.missing_member_return": ("drop_member_that_interval", "carry_at_last_close"),
    "folds": ("calendar_year_of_session",),
    "bootstrap.unit": ("circular_blocks_of_observations",),
    "bootstrap.quantile_method": ("linear", "lower", "higher", "nearest", "midpoint"),
    "support_thresholds.capture_band_basis": ("release_session_R", "detection_session"),
    "support_thresholds.eligible_event_definition": ("entered_in_dates_only_schedule", "entered_with_positive_weight"),
    "support_audit.kind": ("event_and_session_date_only",),
    "support_audit.universe_basis": ("unadjusted_close_and_volume_no_returns",),
    "overlap_diagnostic.second_variant_ranking": ("this_contract_dollar_volume_rank",),
    "overlap_diagnostic.return_window_end": ("entry_session_close", "prior_session_close"),
    "overlap_diagnostic.unranked_entries": ("out_of_basket",),
    "overlap_diagnostic.pass_condition": ("out_of_basket_lower_bound_vs_equal_weight_at_primary",),
    "overlap_diagnostic.subset_weights": ("full_run_weights",),
    "overlap_diagnostic.label_rule": ("only_when_other_criteria_pass", "whenever_out_of_basket_fails"),
    "reported_only.trailing_window_end": ("entry_session_close", "prior_session_close"),
    "reported_only.split_breakpoints": ("pooled_over_entries", "universe_cross_section_on_entry_session"),
    "reported_only.event_abnormal_benchmark": ("universe_members_not_held_that_session",
                                               "universe_members_without_release_within_window"),
    "reported_only.cluster_quarter_of": ("entry_session", "exit_session"),
}
# The only SEP column reading implemented, per vendor documentation; the names match the export's header (checked
# December 5, 2026). The adjusted close follows OD13.
SHARADAR_SEP_COLUMNS = {"close_unadjusted": "closeunadj", "split_adjusted_close": "close", "split_adjusted_volume": "volume"}
SHARADAR_RETURN_COLUMN = {"total_return_adjusted_close": "closeadj", "price_return_dividends_omitted": "close"}
RECORDED_ONLY_FIELDS = {"holdout_policy.consistency_check_adopted":
                        "recorded only: this runner never scores the holdout; the check needs its own reviewed change"}


class ContractFieldMissing(ValueError):
    """The contract lacks a field the runner never defaults."""


def _missing(path: str) -> ContractFieldMissing:
    return ContractFieldMissing(f"contract field missing: {path} ({REQUIRED_FIELDS.get(path, 'required')})")


def _get(contract: dict[str, Any], path: str) -> Any:
    value: Any = contract
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise _missing(path)
        value = value[part]
    if value is None and path not in NULLABLE_FIELDS:
        raise _missing(path)
    return value


def missing_fields(contract: dict[str, Any]) -> list[str]:
    """Every required field that is absent (or null where null is not allowed), in table order."""
    missing = []
    for path in FIELDS:
        try:
            _get(contract, path)
        except ContractFieldMissing:
            missing.append(path)
    return missing


def _choice(contract: dict[str, Any], path: str) -> str:
    value, allowed = _get(contract, path), CHOICES[path]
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


def _clock(value: Any, path: str) -> time:
    if not isinstance(value, str) or not CLOCK.fullmatch(value):
        raise ValueError(f"{path} must be an HH:MM time")
    return time.fromisoformat(value)


def _window(value: Any, path: str) -> tuple[time, time]:
    if isinstance(value, dict):
        value = [value.get("start"), value.get("end")]
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{path} must give a start and an end time")
    start, end = _clock(value[0], path), _clock(value[1], path)
    if not start < end:
        raise ValueError(f"{path} must start before it ends")
    return start, end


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
    provider: str
    forms: tuple[str, ...]
    items: tuple[str, ...]
    dedupe_days: int
    dedupe_anchor: str
    dedupe_boundary: str
    acceptance_window: tuple[time, time]
    close_basis: str
    year_ago_days: int
    year_ago_lag: int
    bound_min: int
    bound_max: int
    gap_count: int
    min_gaps: int
    fractional_gap: str
    ambiguity_scope: str
    entry_offset: int
    exit_session: str
    time_stop: int
    recent_days: int
    recent_basis: str
    stress_return: float
    slot_weight: float
    gross_cap: float
    exits_free_capacity: bool
    zero_weight_blocks_reentry: bool
    return_basis: str
    tiers: tuple[tuple[str, float, str], ...]  # name, per-side bps, role
    benchmark_symbol: str
    ew_month: str
    missing_member_return: str
    annualization: int
    block: int
    replicates: int
    seed: int
    lower_quantile: float
    quantile_method: str
    min_scoring_sessions: int
    min_supported_years: int
    min_sessions_per_year: int
    min_events_per_year: int
    min_eligible_events: int
    eligible_definition: str
    min_median_universe: int
    capture_band: int
    min_capture_share: float
    capture_basis: str
    one_session_band: int
    min_one_session_share: float | None
    max_lag_share: float | None
    max_own_release_in_window: int | None
    max_after_release_share: float | None
    min_resolved_cik_share: float
    max_not_found_share: float
    min_executed_events: int
    expected_hours: tuple[time, time]
    min_expected_hours_share: float
    implausible_hours: tuple[time, time]
    max_implausible_hours_share: float
    min_positive_years: int
    decay_period: tuple[str, str] | None
    basket_size: int
    second_universe_size: int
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
    acceptance_time_basis: str
    late_row_rule: str
    max_unexplained_offset_share: float
    max_invalid_header_share: float
    max_invalid_headers_per_cik: int
    co_registrant_filings: str
    late_visibility: str
    lag_rule: str
    master_basis: str
    sep_columns: tuple[tuple[str, str], ...]
    volume_rebuild: str

    def tier(self, role: str) -> tuple[str, float, str]:
        return next(t for t in self.tiers if t[2] == role)

    @property
    def input_readings(self) -> dict[str, Any]:
        """The readings that change how the inputs are built; each parser records the ones it used."""
        return dict(edgar_acceptance_time_basis=self.acceptance_time_basis,
                    edgar_rows_after_development_end=self.late_row_rule,
                    edgar_maximum_unexplained_offset_share=self.max_unexplained_offset_share,
                    edgar_maximum_invalid_header_share=self.max_invalid_header_share,
                    edgar_maximum_invalid_headers_per_cik=self.max_invalid_headers_per_cik,
                    edgar_co_registrant_filings=self.co_registrant_filings,
                    sharadar_sep_columns=dict(self.sep_columns),
                    as_traded_volume_rebuild=self.volume_rebuild)


def contract_spec(contract: dict[str, Any]) -> EarningsSpec:
    """Validate everything that must be fixed before data are read; fail closed and name what is missing."""
    absent = missing_fields(contract)
    if absent:
        raise ContractFieldMissing("contract fields missing: " + "; ".join(
            f"{path} ({REQUIRED_FIELDS[path]})" for path in absent))
    for path in CHOICES:
        _choice(contract, path)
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
    window = _choice(contract, "owner_decisions.window")
    days = {k: _iso_day(contract, k) for k in ("development_start", "price_history_start", "release_history_start",
                                                 "scoring_start", "development_end", "holdout_start", "holdout_end")}
    if days["development_start"] != min(days["price_history_start"], days["release_history_start"]):
        raise ValueError("development_start must be the earlier of price_history_start and release_history_start")
    if not days["price_history_start"] < days["scoring_start"] <= days["development_end"]:
        raise ValueError("scoring_start must fall after price_history_start and on or before development_end")
    daily_development_dates(contract)  # Holdout and holdout-year refusal precede any file read.
    categories, exchanges, forms, items = (_get(contract, k) for k in (
        "universe.categories", "universe.exchanges", "event_source.forms", "event_source.items"))
    for name, values in (("universe.categories", categories), ("universe.exchanges", exchanges),
                         ("event_source.forms", forms), ("event_source.items", items)):
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{name} must be a nonempty list of strings")
    if "2.02" not in items or not set(items) <= {"2.02", "12"}:
        raise ValueError("event_source.items must list 2.02, optionally with 12")
    if _get(contract, "event_source.acceptance_time_of_day_required") is not True:
        raise ValueError("event_source.acceptance_time_of_day_required must be true: the exit rule needs the time of day")
    exit_session = _choice(contract, "exit_rule.exit_session")
    for key in ("positive_lower_bound_vs_equal_weight_at_primary", "positive_lower_bound_vs_cash_at_primary",
                "positive_mean_vs_spy_at_primary", "positive_mean_vs_equal_weight_at_stress",
                "positive_mean_vs_equal_weight_under_delisting_stress"):
        if _get(contract, f"acceptance.{key}") is not True:
            raise ValueError("acceptance criteria cannot be disabled")
    if _get(contract, "support_audit.required_before_claim") is not True:
        raise ValueError("support_audit.required_before_claim must be true")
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
    hours = _get(contract, "support_thresholds.acceptance_hours")
    if not isinstance(hours, dict):
        raise ValueError("support_thresholds.acceptance_hours must be an object")
    for key in ("expected_window", "minimum_share_in_expected_window", "implausible_window",
                "maximum_share_in_implausible_window"):
        if key not in hours:
            raise _missing(f"support_thresholds.acceptance_hours.{key}")
    second = daily._int(_get(contract, "overlap_diagnostic.second_variant_universe_size"), "second_variant_universe_size")
    basket = daily._int(_get(contract, "overlap_diagnostic.basket_size"), "basket_size")
    if second <= basket:
        raise ValueError("overlap_diagnostic.second_variant_universe_size must exceed the basket size")
    columns = _get(contract, "input_readings.sharadar_sep_columns")
    expected_columns = SHARADAR_SEP_COLUMNS | {"close_adjusted": SHARADAR_RETURN_COLUMN[_choice(contract, "prices.return_basis")]}
    if columns != expected_columns:
        raise ValueError(f"input_readings.sharadar_sep_columns must be {expected_columns} (per vendor documentation; the "
                         "adjusted close follows prices.return_basis); other readings are not implemented")
    i = lambda path, minimum=1: daily._int(_get(contract, path), path, minimum=minimum)  # noqa: E731
    count_value = _get(contract, "support_thresholds.maximum_events_with_own_release_in_ranking_window")
    own_count = None if count_value is None else daily._int(
        count_value, "maximum_events_with_own_release_in_ranking_window", minimum=0)
    share_value = (_get(contract, "support_thresholds") or {}).get(AFTER_RELEASE_SHARE_KEY)
    after_share = None if share_value is None else daily._number(share_value, AFTER_RELEASE_SHARE_KEY, low=0, high=1,
                                                                 low_open=False)
    if own_count is None and after_share is None:
        raise ValueError("state at least one gate on entries after the release: support_thresholds."
                         f"maximum_events_with_own_release_in_ranking_window (a count) or {AFTER_RELEASE_SHARE_KEY} (a "
                         "share of eligible events)")
    if after_share is not None and _choice(contract, "release_session_rule.acceptance_lag_rule") != LAG_RULE_WITHIN_DEADLINE:
        raise ValueError(f"support_thresholds.{AFTER_RELEASE_SHARE_KEY} needs release_session_rule.acceptance_lag_rule "
                         f"{LAG_RULE_WITHIN_DEADLINE}, under which the events it limits are counted")
    c = lambda path: _choice(contract, path)  # noqa: E731
    return EarningsSpec(
        scoring_start=days["scoring_start"], price_history_start=days["price_history_start"],
        release_history_start=days["release_history_start"], development_end=days["development_end"], window=window,
        decision_lead=i("session_rules.decision_lead_minutes_before_close"), visibility=c("session_rules.filing_visibility"),
        size=i("universe.size"), categories=tuple(categories), exchanges=tuple(exchanges),
        min_close=daily._number(_get(contract, "universe.minimum_unadjusted_close"), "minimum_unadjusted_close",
                                low=0, high=1e6, low_open=False),
        min_history=i("universe.minimum_history_sessions"), volume_window=i("universe.dollar_volume_window_sessions"),
        missing_bar_rule=c("universe.missing_bar_rule"), provider=c("event_source.provider"),
        forms=tuple(forms), items=tuple(items), dedupe_days=i("event_source.dedupe_days"),
        dedupe_anchor=c("event_source.dedupe_anchor"), dedupe_boundary=c("event_source.dedupe_boundary"),
        acceptance_window=_window(_get(contract, "event_source.plausible_acceptance_window_new_york"),
                                  "event_source.plausible_acceptance_window_new_york"),
        close_basis=c("release_session_rule.close_time_basis"),
        year_ago_days=i("prediction_rule.year_ago_days"), year_ago_lag=i("prediction_rule.year_ago_lag_releases"),
        bound_min=bound_min, bound_max=bound_max, gap_count=i("prediction_rule.median_gap_count"),
        min_gaps=i("prediction_rule.minimum_gaps"), fractional_gap=c("prediction_rule.fractional_median_gap"),
        ambiguity_scope=c("ticker_mapping.ambiguity_scope"),
        entry_offset=entry_offset, exit_session=exit_session, time_stop=i("exit_rule.time_stop_sessions_after_P"),
        recent_days=i("no_entry.recent_release_days", 0), recent_basis=c("no_entry.recent_release_basis"),
        stress_return=daily._number(_get(contract, "delisting.stress_return"), "stress_return", low=-1, high=0,
                                    low_open=False),
        slot_weight=daily._number(_get(contract, "sizing.slot_weight"), "slot_weight", low=0, high=1),
        gross_cap=daily._number(_get(contract, "sizing.gross_cap"), "gross_cap", low=0, high=1),
        exits_free_capacity=_flag(contract, "sizing.same_close_exits_free_capacity"),
        zero_weight_blocks_reentry=_flag(contract, "sizing.zero_weight_entries_block_reentry"),
        return_basis=c("prices.return_basis"), tiers=tuple(tiers),
        benchmark_symbol=str(_get(contract, "controls.benchmark_symbol")),
        ew_month=c("controls.equal_weight_universe_month"), missing_member_return=c("controls.missing_member_return"),
        annualization=i("annualization"), block=i("bootstrap.block_sessions"), replicates=replicates, seed=seed,
        lower_quantile=daily._number(_get(contract, "bootstrap.lower_quantile"), "lower_quantile", low=0, high=0.5),
        quantile_method=c("bootstrap.quantile_method"),
        min_scoring_sessions=i("support_thresholds.minimum_scoring_sessions"),
        min_supported_years=i("support_thresholds.minimum_supported_years"),
        min_sessions_per_year=i("support_thresholds.minimum_sessions_per_supported_year"),
        min_events_per_year=i("support_thresholds.minimum_events_per_supported_year"),
        min_eligible_events=i("support_thresholds.minimum_eligible_events"),
        eligible_definition=c("support_thresholds.eligible_event_definition"),
        min_median_universe=i("support_thresholds.minimum_median_universe_size"),
        capture_band=i("support_thresholds.capture_band_sessions", 0),
        min_capture_share=cast(float, _share(contract, "support_thresholds.minimum_capture_band_share")),
        capture_basis=c("support_thresholds.capture_band_basis"),
        one_session_band=i("support_thresholds.within_one_session_band", 0),
        min_one_session_share=_share(contract, "support_thresholds.minimum_share_within_one_session"),
        max_lag_share=_share(contract, "support_thresholds.maximum_acceptance_lag_share"),
        max_own_release_in_window=own_count, max_after_release_share=after_share,
        min_resolved_cik_share=cast(float, _share(contract, "support_thresholds.minimum_resolved_cik_share")),
        max_not_found_share=cast(float, _share(contract, "support_thresholds.maximum_share_member_months_cik_not_found_at_fetch")),
        min_executed_events=i("support_thresholds.minimum_executed_events"),
        expected_hours=_window(hours["expected_window"], "acceptance_hours.expected_window"),
        min_expected_hours_share=daily._number(hours["minimum_share_in_expected_window"], "minimum_share_in_expected_window",
                                               low=0, high=1, low_open=False),
        implausible_hours=_window(hours["implausible_window"], "acceptance_hours.implausible_window"),
        max_implausible_hours_share=daily._number(hours["maximum_share_in_implausible_window"],
                                                  "maximum_share_in_implausible_window", low=0, high=1, low_open=False),
        min_positive_years=i("acceptance.minimum_positive_years", 0), decay_period=decay_period,
        basket_size=basket, second_universe_size=second, basket_lookback=i("overlap_diagnostic.lookback_sessions"),
        basket_min_group=i("overlap_diagnostic.minimum_group_size", 2),
        basket_window_end=c("overlap_diagnostic.return_window_end"),
        notice_ratio=daily._number(_get(contract, "overlap_diagnostic.notice_ratio"), "notice_ratio", low=0, high=1e6),
        label_rule=c("overlap_diagnostic.label_rule"), alternatives=tuple(alternatives),
        trailing_end=c("reported_only.trailing_window_end"), breakpoints=c("reported_only.split_breakpoints"),
        vol_sessions=i("reported_only.volatility_sessions", 2), prior_return_sessions=i("reported_only.prior_return_sessions"),
        so_wang=_flag(contract, "reported_only.so_wang_split"), so_wang_sessions=i("reported_only.so_wang_sessions"),
        abnormal_benchmark=c("reported_only.event_abnormal_benchmark"),
        non_announcer_window=i("reported_only.non_announcer_window_sessions", 0),
        cluster_of=c("reported_only.cluster_quarter_of"),
        acceptance_time_basis=c("input_readings.edgar_acceptance_time_basis"),
        late_row_rule=c("input_readings.edgar_rows_after_development_end"),
        max_unexplained_offset_share=cast(float, _share(contract, "input_readings.edgar_maximum_unexplained_offset_share")),
        max_invalid_header_share=cast(float, _share(contract, "input_readings.edgar_maximum_invalid_header_share")),
        max_invalid_headers_per_cik=i("input_readings.edgar_maximum_invalid_headers_per_cik", 0),
        co_registrant_filings=c("input_readings.edgar_co_registrant_filings"),
        late_visibility=c("release_session_rule.late_acceptance_visibility"), master_basis=c("securities_master.basis"),
        lag_rule=c("release_session_rule.acceptance_lag_rule"),
        sep_columns=tuple(sorted(expected_columns.items())), volume_rebuild=c("input_readings.as_traded_volume_rebuild"))


# --- pure core: calendar ------------------------------------------------------------------------------

@dataclass(frozen=True)
class SessionCalendar:
    """Development sessions with their New York open and close times."""

    dates: tuple[date, ...]
    opens: tuple[datetime, ...]
    closes: tuple[datetime, ...]

    @cached_property
    def sessions(self) -> list[str]:
        """ISO dates of the sessions, built once: the scheduler reads them for every predicted event."""
        return [d.isoformat() for d in self.dates]

    def decisions(self, lead_minutes: int) -> list[datetime]:
        """Decision time per session: a fixed lead before that session's actual close, early closes included."""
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


def scoring_index(calendar: SessionCalendar, spec: EarningsSpec) -> int:
    index = calendar.on_or_after(date.fromisoformat(spec.scoring_start))
    return len(calendar.dates) if index is None else index


def scoring_intervals(calendar: SessionCalendar, spec: EarningsSpec) -> np.ndarray:
    """The scored close-to-close intervals, by the index of the session they end on; audit and fit both use this."""
    return np.arange(scoring_index(calendar, spec) + 1, len(calendar.dates))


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

    def cik_securities(self, cik: str, day: date, spec: EarningsSpec | None = None) -> list[int]:
        """The CIK's securities valid on ``day``; with a spec, only those its ambiguity scope counts."""
        narrow = spec is not None and spec.ambiguity_scope == "securities_in_universe_categories_and_exchanges"
        return sorted({sec for sec, row in self.by_cik.get(cik, [])
                       if row.valid_from <= day and (row.valid_to is None or day <= row.valid_to)
                       and (not narrow or (row.category in cast(EarningsSpec, spec).categories
                                           and row.exchange in cast(EarningsSpec, spec).exchanges))})


HISTORY_ATTRIBUTES = ("ticker", "exchange", "category", "cik")


def check_master_history(frame: pd.DataFrame, spec: EarningsSpec, basis: str = POINT_IN_TIME) -> dict[str, Any]:
    """Refuse a securities input that is not structurally a dated history of its declared ``basis``.

    The schema a compliant source must provide: one row per security and validity interval (``valid_from`` to
    ``valid_to``, both inclusive ISO dates; ``valid_to`` blank only on a security's last row, while it is still valid
    on development end), with the ``ticker``, ``exchange``, ``category`` and ``cik`` in force over that interval; a
    change of any of them starts a new row. Delisted securities are included, with their last row closed on the
    delisting date. Checked here: every row has a security id, ticker, exchange, category and ``valid_from``;
    ``valid_to`` is not before ``valid_from``; a security's rows never overlap; at least one security's rows change
    an attribute (one unchanging row per security is a snapshot); at least one security ends on or before
    development end (delisted names are present); and some security is valid on the first scoring session and on
    development end. ``load_dates_panel`` also refuses a price bar outside every row of its security. These checks
    cannot prove that the history is complete.

    Under ``dated_existence_last_recorded_attributes`` (the owner's ruling for the Sharadar TICKERS snapshot) every
    check above holds except the one that needs dated attribute changes: instead each security has exactly one row,
    from its first to its last price date, so no attribute can change within it.
    """
    if basis not in MASTER_LIMITATIONS:
        raise ValueError(f"securities master basis {basis!r} is not accepted; accepted: {', '.join(MASTER_LIMITATIONS)}")
    for column in ("security_id", "ticker", "exchange", "category", "valid_from"):
        blank = frame[column].isna() | (frame[column].astype(str).str.strip() == "")
        if blank.any():
            raise ValueError(f"securities.{column} is blank on {int(blank.sum())} row(s); a point-in-time master needs it "
                             "on every row")
    rows = frame.assign(start=pd.to_datetime(frame.valid_from, format="%Y-%m-%d"),
                        end=pd.to_datetime(frame.valid_to, format="%Y-%m-%d")).sort_values(
        ["security_id", "start"], kind="stable").reset_index(drop=True)
    reversed_rows = rows.end.notna() & (rows.end < rows.start)
    if reversed_rows.any():
        raise ValueError(f"securities master row ends before it starts:{rows.security_id[reversed_rows].iloc[0]}")
    same = rows.security_id.eq(rows.security_id.shift())
    previous_end = rows.end.shift()
    overlap = same & (previous_end.isna() | (previous_end >= rows.start))
    if overlap.any():
        raise ValueError(f"securities master rows overlap (or an open row is not the last):{rows.security_id[overlap].iloc[0]}")
    attributes = rows[list(HISTORY_ATTRIBUTES)].fillna("").astype(str)
    changed = same & (attributes != attributes.shift()).any(axis=1)
    if basis == DATED_EXISTENCE and same.any():
        raise ValueError(f"securities master declared {DATED_EXISTENCE} has more than one row for security "
                         f"{rows.security_id[same].iloc[0]}; that basis is one row per security")
    if basis == POINT_IN_TIME and not changed.any():
        raise ValueError("securities master carries no dated history: no security's ticker, exchange, category or CIK "
                         "changes between rows, so it is a static snapshot, not a point-in-time history")
    last = rows.drop_duplicates("security_id", keep="last")
    development_end = pd.Timestamp(spec.development_end)
    ended = last.end.notna() & (last.end <= development_end)
    listed_category, listed_exchange = last.category.isin(spec.categories), last.exchange.isin(spec.exchanges)
    if not (ended & listed_category & listed_exchange).any():
        raise ValueError("securities master has no security in the contract's categories and exchanges that ends on "
                         "or before development_end: delisted names are missing (a survivors-only master)")
    off_exchange = listed_category & ~listed_exchange
    for label, day in (("the first scoring session", spec.scoring_start), ("development_end", spec.development_end)):
        stamp = pd.Timestamp(day)
        if not ((rows.start <= stamp) & (rows.end.isna() | (rows.end >= stamp))).any():
            raise ValueError(f"no security in the master is valid on {label} ({day}): it does not cover the scoring window")
    return dict(basis=basis, rows=len(rows), securities=int(rows.security_id.nunique()),
                securities_listed_category_last_exchange_not_listed=int(off_exchange.sum()),
                securities_listed_category_last_exchange_not_listed_delisted=int((off_exchange & ended).sum()),
                securities_with_attribute_changes=int(rows.security_id[changed].nunique()),
                securities_ended_by_development_end=int(ended.sum()))


def master_label_counts(frame: pd.DataFrame, spec: EarningsSpec) -> dict[str, dict[str, dict[str, int]]]:
    """Securities per vendor category and exchange label, split into the labels the contract lists and the rest, so a
    label mismatch is visible; a listed label that matches no security is refused."""
    out = {}
    for column, listed, field in (("category", spec.categories, "universe.categories"),
                                  ("exchange", spec.exchanges, "universe.exchanges")):
        counts = frame.groupby(frame[column].astype(str)).security_id.nunique()
        unmatched = [label for label in listed if int(counts.get(label, 0)) == 0]
        if unmatched:
            raise ValueError(f"{field} label(s) {unmatched} match no security in the master; its labels are "
                             f"{sorted(counts.index)}")
        out[column] = dict(listed={label: int(counts[label]) for label in listed},
                           excluded={str(k): int(v) for k, v in counts.items() if k not in listed})
    return out


def bars_outside_master(present: np.ndarray, master: Master, calendar: SessionCalendar) -> tuple[int, list[str]]:
    """Price bars on sessions where their security has no master row, and a few of those securities."""
    outside, examples = 0, []
    for sec in range(present.shape[1]):
        bars = int(present[:, sec].sum())
        if not bars:
            continue
        covered = 0
        for row in master.rows.get(sec, []):
            start = bisect_left(calendar.dates, row.valid_from)
            end = len(calendar.dates) if row.valid_to is None else bisect_right(calendar.dates, row.valid_to)
            covered += int(present[start:end, sec].sum())
        if covered != bars:
            outside += bars - covered
            examples.append(sec)
    names = {i: s for s, i in master.index.items()}
    return outside, [names[i] for i in examples[:5]]


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == ""


def _cik(value: Any) -> str:
    text = str(value).strip()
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
    # Per filing: True when R comes from the period of report (acceptance-lag rule), False when from the acceptance time.
    dated_by_report: tuple[bool, ...] = ()


def _keep_releases(accepted: list[datetime], spec: EarningsSpec) -> list[int]:
    """Deduplicate on New York acceptance dates (the draft: 'Times are America/New_York')."""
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


def qualifying(frame: pd.DataFrame, spec: EarningsSpec) -> pd.Series:
    items = frame["items"].fillna("").astype(str).map(lambda text: {part for part in text.split(";") if part})
    return frame.form.astype(str).isin(spec.forms) & items.map(lambda s: bool(s & set(spec.items)))


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th given weekday of a month (n = -1: the last one)."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1))
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    """A fixed-date holiday on a Saturday is observed the Friday before, on a Sunday the Monday after."""
    return day - timedelta(days=1) if day.weekday() == 5 else day + timedelta(days=1) if day.weekday() == 6 else day


@cache
def federal_holidays(year: int) -> frozenset[date]:
    """Observed US federal holidays of 5 U.S.C. 6103 for one year: New Year's Day, Martin Luther King Jr. Day (from
    1986), Washington's Birthday, Memorial Day, Juneteenth (from 2021), Independence Day, Labor Day, Columbus Day,
    Veterans Day, Thanksgiving Day and Christmas Day. Inauguration Day (Washington D.C. area only) and one-off
    closures by executive order are not included. A New Year's Day on a Saturday is observed on December 31 of the
    year before, so ``is_federal_business_day`` also looks at the next year's list."""
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)]
    if year >= 2021:
        fixed.append(date(year, 6, 19))
    days = {_observed(day) for day in fixed}
    days |= {_nth_weekday(year, 2, 0, 3), _nth_weekday(year, 5, 0, -1), _nth_weekday(year, 9, 0, 1),
             _nth_weekday(year, 10, 0, 2), _nth_weekday(year, 11, 3, 4)}
    if year >= 1986:
        days.add(_nth_weekday(year, 1, 0, 3))
    return frozenset(days)


def is_federal_business_day(day: date) -> bool:
    return day.weekday() < 5 and day not in federal_holidays(day.year) and day not in federal_holidays(day.year + 1)


def next_federal_business_day(day: date) -> date:
    following = day + timedelta(days=1)
    while not is_federal_business_day(following):
        following += timedelta(days=1)
    return following


def filing_deadline(event_day: date) -> date:
    """The last day a Form 8-K for an event on ``event_day`` is due: the fourth federal business day after it, the
    count starting on the next business day (General Instruction B.1)."""
    day = event_day
    for _ in range(FILING_DEADLINE_BUSINESS_DAYS):
        day = next_federal_business_day(day)
    return day


def public_time(stamp: datetime, spec: EarningsSpec) -> datetime:
    """When a filing counts as public. Under the late-acceptance rule a filing accepted after 17:30 New York time, or
    on a day that is not a federal business day, becomes public at 06:00 New York time on the next federal business
    day; otherwise, and under ``acceptance_time``, at its acceptance. Never earlier than the acceptance."""
    if spec.late_visibility == "acceptance_time":
        return stamp
    local = stamp.astimezone(NEW_YORK)
    if is_federal_business_day(local.date()) and local.time() <= DISSEMINATION_CUTOFF:
        return stamp
    opening = datetime.combine(next_federal_business_day(local.date()), DISSEMINATION_START, NEW_YORK)
    return max(stamp, opening.astimezone(stamp.tzinfo))


def build_filings(frame: pd.DataFrame, calendar: SessionCalendar, spec: EarningsSpec) -> tuple[dict[str, CikFilings], dict[str, Any]]:
    """Qualifying filings per CIK. The visible session is the first whose decision time sees the acceptance.

    The release session R is the first session whose close is strictly after the acceptance (the draft:
    'the first session whose 16:00 close is after the acceptance time'), so a filing accepted at exactly
    16:00:00 belongs to the next session; the acceptance-lag rule compares New York dates. Under
    ``LAG_RULE_WITHIN_DEADLINE`` a filing whose period of report precedes its acceptance date by more than the filing
    deadline (``filing_deadline``) is dated from its acceptance time instead; such filings are counted, with those whose
    period of report is a calendar month end, and are not counted as acceptance-lag filings. Both the visible session
    and R use the time the filing became public (``public_time``), which is its acceptance unless the contract's
    late-acceptance rule delays it; the delayed filings, and those whose visible session or R moved, are counted.
    """
    chosen = frame[qualifying(frame, spec)]
    decisions = calendar.decisions(spec.decision_lead)
    side = bisect_left if spec.visibility == "accepted_at_or_before_decision_time" else bisect_right
    close_basis = (list(calendar.closes) if spec.close_basis == "actual_session_close"
                   else [datetime.combine(d, time(16, 0), NEW_YORK) for d in calendar.dates])
    result: dict[str, CikFilings] = {}
    lagged = 0
    beyond: Counter[str] = Counter()
    delayed: Counter[str] = Counter()
    hours: Counter[int] = Counter()
    for cik, part in chosen.groupby("cik", sort=True):
        part = part.sort_values(["accepted_at", "accession"], kind="stable")
        accepted = [stamp.to_pydatetime() for stamp in part.accepted_at]
        periods = [date.fromisoformat(str(day)) for day in part.period_of_report]
        visible, release, by_report = [], [], []
        for stamp, period in zip(accepted, periods):
            public = public_time(stamp, spec)
            visible.append(side(decisions, public))
            if public != stamp:
                delayed["late_acceptance_filings_delayed"] += 1
                delayed["late_acceptance_visible_session_moved"] += int(visible[-1] != side(decisions, stamp))
            local = stamp.astimezone(NEW_YORK)
            hours[local.hour] += 1
            late_filed = (spec.lag_rule == LAG_RULE_WITHIN_DEADLINE and period < local.date()
                          and local.date() > filing_deadline(period))
            if late_filed:  # filed after the deadline: the report date is not the release day, so the acceptance dates it
                beyond["acceptance_beyond_filing_deadline_filings"] += 1
                beyond["acceptance_beyond_filing_deadline_month_end_report_dates"] += int(
                    (period + timedelta(days=1)).month != period.month)
            by_report.append(period < local.date() and not late_filed)
            if period < local.date() and not late_filed:  # acceptance-lag rule: time of day unknown, event date known
                lagged += 1
                index = calendar.on_or_after(period)
            else:
                first = bisect_right(close_basis, public)
                index = first if first < len(close_basis) else None
                delayed["late_acceptance_release_session_moved"] += int(public != stamp and first != bisect_right(
                    close_basis, stamp))
            release.append(-1 if index is None else index)
        result[str(cik)] = CikFilings(accession=tuple(part.accession.astype(str)), accepted=tuple(accepted),
                                      period=tuple(periods), visible=np.asarray(visible, dtype=int),
                                      release=np.asarray(release, dtype=int), kept=tuple(_keep_releases(accepted, spec)),
                                      dated_by_report=tuple(by_report))
    lag_counts = {} if spec.lag_rule == LAG_RULE_ALWAYS else {  # the registered rule's output is unchanged
        key: beyond[key] for key in ("acceptance_beyond_filing_deadline_filings",
                                     "acceptance_beyond_filing_deadline_month_end_report_dates")}
    return result, dict(qualifying_filings=len(chosen), acceptance_lag_filings=lagged, ciks_with_filings=len(result),
                        **lag_counts, late_acceptance_visibility=spec.late_visibility,
                        **{key: delayed[key] for key in ("late_acceptance_filings_delayed",
                                                         "late_acceptance_visible_session_moved",
                                                         "late_acceptance_release_session_moved")},
                        acceptance_hour_histogram_new_york={str(h): hours[h] for h in range(24)})


# --- pure core: universe ------------------------------------------------------------------------------

@dataclass(frozen=True)
class DatesPanel:
    """Everything the schedule needs; no adjusted close or return is in here."""

    calendar: SessionCalendar
    securities: tuple[str, ...]
    master: Master
    present: np.ndarray  # bool [session, security]
    close_unadjusted: np.ndarray  # float64; emptied once the universe is built
    volume: np.ndarray  # float32 unadjusted volume; emptied once the universe is built
    invalid_input_rows: int
    filings: dict[str, CikFilings]
    filing_counts: dict[str, Any]
    master_checks: dict[str, Any] = dataclasses.field(default_factory=dict)
    # The CIKs whose EDGAR submissions file was parsed, and those not found at fetch; None when the filings were not
    # written by the EDGAR parser (synthetic inputs), so no coverage count applies.
    parsed_ciks: frozenset[str] | None = None
    ciks_not_found: frozenset[str] = frozenset()

    @property
    def last_bar(self) -> np.ndarray:
        any_bar = self.present.any(axis=0)
        last = len(self.calendar.dates) - 1 - np.argmax(self.present[::-1], axis=0)
        return np.asarray(np.where(any_bar, last, -1), dtype=int)


def month_starts(calendar: SessionCalendar) -> dict[str, int]:
    starts: dict[str, int] = {}
    for index, day in enumerate(calendar.dates):
        starts.setdefault(day.isoformat()[:7], index)
    return starts


def universe_windows(calendar: SessionCalendar, spec: EarningsSpec) -> dict[str, tuple[int, int] | None]:
    """For each month, the first and last session of the window that ranks it, ending the session before the
    month's first session; None when the month starts the calendar. The universe and the audit both use this."""
    windows: dict[str, tuple[int, int] | None] = {}
    for month, start in month_starts(calendar).items():
        prior = start - 1
        windows[month] = None if prior < 0 else (max(0, prior - spec.volume_window + 1), prior)
    return windows


def build_universe(panel: DatesPanel, spec: EarningsSpec) -> dict[str, np.ndarray]:
    """Members for each month, in rank order, from the prior session's data only; never re-ranked mid-month.

    A security qualifies when, on the session before the month's first session, its master row has
    a listed category and exchange, its unadjusted close is at least the minimum, and it has at least
    ``min_history`` bars so far. The ``size`` with the highest median as-traded dollar volume over
    the window are members; ties break by security id.
    """
    members: dict[str, np.ndarray] = {}
    history = np.zeros(len(panel.securities), dtype=np.int32)
    counted = -1  # sessions folded into ``history`` so far
    for month, window in universe_windows(panel.calendar, spec).items():
        if window is None:
            members[month] = np.zeros(0, dtype=int)
            continue
        first, prior = window
        history += panel.present[counted + 1:prior + 1].sum(axis=0, dtype=np.int32)
        counted = prior
        day = panel.calendar.dates[prior]
        listed = np.array([(row := panel.master.row(sec, day)) is not None and row.category in spec.categories
                           and row.exchange in spec.exchanges for sec in range(len(panel.securities))], dtype=bool)
        with np.errstate(invalid="ignore"):
            eligible = (listed & panel.present[prior] & (panel.close_unadjusted[prior] >= spec.min_close)
                        & (history >= spec.min_history))
        candidates = np.flatnonzero(eligible)
        span = np.where(panel.present[first:prior + 1][:, candidates],
                        panel.close_unadjusted[first:prior + 1][:, candidates]
                        * panel.volume[first:prior + 1][:, candidates].astype(np.float64), np.nan)
        if spec.missing_bar_rule == "require_bar_on_every_window_session":
            keep = np.isfinite(span).all(axis=0) & (len(span) == spec.volume_window)
        else:
            keep = np.isfinite(span).any(axis=0)
        candidates, span = candidates[keep], span[:, keep]
        medians = np.nanmedian(span, axis=0) if len(candidates) else np.zeros(0)
        order = sorted(range(len(candidates)), key=lambda j: (-float(medians[j]), panel.securities[candidates[j]]))
        members[month] = candidates[order[:spec.size]].astype(int)
    return members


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


class WeightBook:
    """Open positions under the gross cap. Each new position gets the slot weight, never resized; when one
    session's new entries would exceed the cap they share the room left equally. A same-close exit frees room
    only when the contract says so, and a delisting never frees room on its last day: that it was the last
    day is known only afterwards."""

    def __init__(self, spec: EarningsSpec):
        self.spec = spec
        self.open: list[tuple[int, float, bool]] = []  # (effective exit index, weight, delisted)

    def weigh(self, session: int, count: int) -> tuple[float, bool]:
        spec = self.spec
        held = sum(w for end, w, delisted in self.open
                   if end > session or (end == session and (delisted or not spec.exits_free_capacity)))
        available = max(spec.gross_cap - held, 0.0)
        need = spec.slot_weight * count
        scale = 1.0 if need <= available + 1e-12 else available / need
        self.open = [p for p in self.open if p[0] > session]
        return spec.slot_weight * scale, scale < 1.0

    def add(self, end: int, weight: float, delisted: bool) -> None:
        self.open.append((end, weight, delisted))


def schedule_events(panel: DatesPanel, universe: dict[str, np.ndarray], spec: EarningsSpec, *,
                    exit_mode: str) -> pd.DataFrame:
    """Every predicted event with its no-entry reason or its entry, exit and weight; dates only.

    The history for the k-th prediction holds the deduplicated releases visible at a decision, so it
    applies to decisions after release k-1 became visible and before release k did. The entry is the
    session ``entry_offset`` before P; it must fall inside that range. The exit is the first session
    after the entry whose decision sees any new qualifying filing (the draft: 'Any Item 2.02 accepted
    inside the hold triggers the exit'), the session after it (``close_of_R_plus_1``), or P-1 if
    earlier (``close_of_P_minus_1_or_earlier_detection``); with no filing by the decision on P +
    time_stop, the time stop sells at that close. When the security's data end before the exit, it
    exits at its last close (delisted). The timing class compares the exit session with P, as the
    draft defines it.
    """
    calendar = panel.calendar
    n = len(calendar.dates)
    decisions = calendar.decisions(spec.decision_lead)
    scoring = scoring_index(calendar, spec)
    last_bar = panel.last_bar
    member_sets = {month: set(values.tolist()) for month, values in universe.items()}
    stop_after = spec.time_stop + (1 if exit_mode == EXIT_R1 else 0)
    columns: dict[str, list[Any]] = {key: [] for key in EVENT_COLUMNS}

    def keep(values: dict[str, Any]) -> None:  # column by column: one predicted event is never a long-lived dict
        for key in EVENT_COLUMNS:
            columns[key].append(values.get(key))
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
                                       history_visible_index=lo,
                                       next_release_index=-1 if following is None else int(f.release[following]),
                                       next_release_visible_index=-1 if following is None else int(f.visible[following]))
            p_index, method = predict([calendar.dates[j] for j in history], calendar, spec)
            row.update(prediction_method=method, predicted_index=-1 if p_index is None else p_index)
            if p_index is None:
                keep(dict(row, status=method))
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
                mapped = panel.master.cik_securities(cik, day, spec)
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
                    elif spec.recent_days and any(int(f.visible[j]) <= entry and f.accepted[j] >= cutoff for j in pool):
                        status = "reported_within_recent_days"
                    elif not panel.present[entry, sec]:
                        status = "no_bar_on_entry_session"
            keep(dict(row, status=status or "candidate"))
    frame = pd.DataFrame(columns)
    if frame.empty:
        return frame
    frame = frame.sort_values(["entry_index", "cik", "release_ordinal"], kind="stable", na_position="last",
                              ignore_index=True)
    held_until: dict[str, int] = {}
    # A security is held by one event at a time, whichever CIK the event came through (a co-registrant filing is
    # listed under two CIKs; should both ever map to one security, it still yields one event).
    security_held_until: dict[int, int] = {}
    extra: dict[int, dict[str, Any]] = {}
    book = WeightBook(spec)
    candidates = frame[frame.status == "candidate"]
    for entry_value, group in candidates.groupby("entry_index", sort=True):
        entry = int(cast(int, entry_value))
        entering: list[tuple[int, dict[str, Any]]] = []
        for position, record in group.iterrows():
            cik, p_index = str(record.cik), int(record.predicted_index)
            if entry <= held_until.get(cik, -1):
                extra[int(cast(int, position))] = dict(status="cik_already_held", weight=0.0, cap_scaled=False)
                continue
            if (entry <= security_held_until.get(int(record.security_index), -1)
                    or int(record.security_index) in {int(frame.at[p, "security_index"]) for p, _ in entering}):
                extra[int(cast(int, position))] = dict(status="security_already_held", weight=0.0, cap_scaled=False)
                continue
            f = panel.filings[cik]
            after = int(np.searchsorted(f.visible, entry, side="right"))
            detection = (int(f.visible[after]) if after < len(f.visible) and f.visible[after] <= p_index + spec.time_stop
                         else None)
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
            entering.append((int(cast(int, position)), dict(
                status=ENTERED, entry_decision_at=decisions[entry].isoformat(),
                detection_index=-1 if detection is None else detection, exit_index=exit_index,
                exit_session=calendar.sessions[exit_index], effective_exit_index=effective, delisted=delisted,
                timing_class=timing, exit_minus_predicted=offset,
                trigger_accession=None if trigger is None else f.accession[trigger],
                trigger_accepted_at=None if trigger is None else f.accepted[trigger].isoformat(),
                trigger_release_index=-1 if trigger is None else int(f.release[trigger]),
                trigger_acceptance_class=None if trigger is None else _acceptance_class(f.accepted[trigger], calendar,
                                                                                         decisions))))
        if not entering:
            continue
        weight, scaled = book.weigh(entry, len(entering))
        for position, values in entering:
            values.update(weight=weight, cap_scaled=scaled)
            book.add(int(values["effective_exit_index"]), weight, bool(values["delisted"]))
            if weight > 0 or spec.zero_weight_blocks_reentry:
                held_until[str(frame.at[position, "cik"])] = int(values["effective_exit_index"])
                security_held_until[int(frame.at[position, "security_index"])] = int(values["effective_exit_index"])
            extra[position] = values
    frame["weight"], frame["cap_scaled"] = 0.0, False
    if extra:
        updates = pd.DataFrame.from_dict(extra, orient="index")
        frame.loc[updates.index, "status"] = updates.status
        frame.loc[updates.index, "weight"] = updates.weight.astype(float)
        frame.loc[updates.index, "cap_scaled"] = updates.cap_scaled.astype(bool)
        frame = frame.join(updates.drop(columns=[c for c in ("status", "weight", "cap_scaled") if c in updates]))
    return frame


# --- support audit (dates only) -----------------------------------------------------------------------

def _hour_share(histogram: dict[str, int], window: tuple[time, time]) -> float:
    """Share of acceptances whose New York hour lies in [start, end); whole hours only."""
    total = sum(histogram.values())
    hours = range(window[0].hour, window[1].hour + (1 if window[1].minute else 0))
    return sum(histogram.get(str(h), 0) for h in hours) / total if total else 0.0


def support_summary(panel: DatesPanel, universe: dict[str, np.ndarray], events: pd.DataFrame,
                    spec: EarningsSpec) -> dict[str, Any]:
    """Counts the thresholds need; nothing here reads an adjusted close or computes a return."""
    calendar = panel.calendar
    starts, windows = month_starts(calendar), universe_windows(calendar, spec)
    scoring = scoring_index(calendar, spec)
    intervals = scoring_intervals(calendar, spec)
    interval_dates = [calendar.dates[t] for t in intervals]
    entered = events[events.status == ENTERED] if not events.empty else events
    positive = entered[entered.weight > 0] if len(entered) else entered
    eligible = positive if spec.eligible_definition == "entered_with_positive_weight" else entered
    sizes = [len(universe.get(day.isoformat()[:7], [])) for day in interval_dates]
    sessions_by_year = Counter(day.year for day in interval_dates)
    events_by_year = Counter(int(s[:4]) for s in eligible.entry_session) if len(eligible) else Counter()
    supported = sum(1 for year, count in sessions_by_year.items()
                    if count >= spec.min_sessions_per_year and events_by_year.get(year, 0) >= spec.min_events_per_year)
    basis = "next_release_index" if spec.capture_basis == "release_session_R" else "next_release_visible_index"
    own = 0
    unseen: Counter[str] = Counter()
    if len(eligible):
        actual = eligible[basis].to_numpy(dtype=int)
        distance = np.where(actual >= 0, np.abs(actual - eligible.predicted_index.to_numpy(dtype=int)), np.iinfo(int).max)
        capture = float(np.mean(distance <= spec.capture_band))
        within_one = float(np.mean(distance <= spec.one_session_band))
        for record in eligible.itertuples():
            window = windows[str(record.entry_session)[:7]]
            inside = window is not None and window[0] <= record.next_release_index <= window[1]
            own += int(inside)
            # Entered on or after the release session R while the filing was not yet visible at the entry decision. Split
            # by how R was dated: from the acceptance time (R = the entry session only when the filing became public
            # between the decision and the close, so bought after the news), or from the period of report (time of day
            # unknown: on the entry session an after-close release was in fact bought before the news). R strictly
            # before the entry session is the clean lower bound of entries bought after the release.
            if 0 <= record.next_release_index <= record.entry_index < record.next_release_visible_index:
                f = panel.filings[str(record.cik)]
                source = "report_date" if f.dated_by_report[f.kept[int(record.release_ordinal)]] else "acceptance"
                on_entry = record.next_release_index == record.entry_index
                unseen["entered_after_release_before_filing_visible"] += 1
                unseen[f"release_dated_from_{source}"] += 1
                unseen["of_which_release_on_entry_session"] += int(on_entry)
                unseen[f"on_entry_session_release_dated_from_{source}"] += int(on_entry)
                unseen["release_session_before_entry_session"] += int(not on_entry)
                unseen["of_which_in_ranking_window"] += int(inside)
    else:
        capture = within_one = 0.0
    members = resolved = no_recent_filing = never_parsed = not_found = 0
    stale_ambiguous: set[str] = set()
    last_bar = panel.last_bar
    filing_days = {cik: [stamp.astimezone(NEW_YORK).date() for stamp in f.accepted] for cik, f in panel.filings.items()}
    for month, values in universe.items():
        start = starts[month]
        if start < scoring:
            continue
        day = calendar.dates[start]
        for sec in values.tolist():
            members += 1
            row = panel.master.row(sec, day)
            mapped = [] if row is None or row.cik is None else panel.master.cik_securities(row.cik, day, spec)
            resolved += int(mapped == [sec])
            if row is not None and row.cik is not None and panel.parsed_ciks is not None and row.cik not in panel.parsed_ciks:
                if row.cik in panel.ciks_not_found:
                    not_found += 1
                else:
                    never_parsed += 1
            if row is not None and row.cik is not None:
                days = filing_days.get(row.cik, [])
                earliest = day - timedelta(days=NO_RECENT_FILING_DAYS)
                no_recent_filing += int(bisect_left(days, day) == bisect_left(days, earliest))
            if len(mapped) > 1:  # ambiguous: is it only a kept-open security that has no bar left?
                stale = [other for other in mapped if other != sec and panel.master.row(other, day) is not None
                         and cast(MasterRow, panel.master.row(other, day)).valid_to is None and last_bar[other] < start]
                if stale and len(mapped) - len(stale) == 1:
                    stale_ambiguous.add(cast(MasterRow, row).cik or "")
    resolved_share = resolved / members if members else 0.0
    counts = panel.filing_counts
    lag_share = counts["acceptance_lag_filings"] / counts["qualifying_filings"] if counts["qualifying_filings"] else 0.0
    histogram = counts["acceptance_hour_histogram_new_york"]
    expected_share, implausible_share = _hour_share(histogram, spec.expected_hours), _hour_share(histogram, spec.implausible_hours)
    median_size = float(np.median(sizes)) if sizes else 0.0
    after_release_share = unseen["release_session_before_entry_session"] / len(eligible) if len(eligible) else 0.0
    reasons = [reason for reason, failed in (
        ("scoring_sessions_below_minimum", len(intervals) < spec.min_scoring_sessions),
        ("supported_years_below_minimum", supported < spec.min_supported_years),
        ("eligible_events_below_minimum", len(eligible) < spec.min_eligible_events),
        ("median_universe_below_minimum", median_size < spec.min_median_universe),
        ("capture_band_share_below_minimum", capture < spec.min_capture_share),
        ("within_one_session_share_below_minimum",
         spec.min_one_session_share is not None and within_one < spec.min_one_session_share),
        ("acceptance_lag_share_above_maximum", spec.max_lag_share is not None and lag_share > spec.max_lag_share),
        ("own_release_inside_ranking_window",
         spec.max_own_release_in_window is not None and own > spec.max_own_release_in_window),
        ("entries_after_release_share_above_maximum",
         spec.max_after_release_share is not None and after_release_share > spec.max_after_release_share),
        ("resolved_cik_share_below_minimum", resolved_share < spec.min_resolved_cik_share),
        ("universe_cik_never_parsed", never_parsed > 0),
        ("universe_cik_not_found_at_fetch_share_above_maximum",
         members > 0 and not_found / members > spec.max_not_found_share),
        ("acceptance_hours_expected_peak_missing", expected_share < spec.min_expected_hours_share),
        ("acceptance_hours_implausible_midday_peak", implausible_share > spec.max_implausible_hours_share)) if failed]
    statuses = Counter(events.status) if not events.empty else Counter()
    return dict(
        scoring_sessions=len(intervals), scoring_sessions_by_year={str(y): n for y, n in sorted(sessions_by_year.items())},
        eligible_event_definition=spec.eligible_definition, eligible_events=len(eligible),
        entered_events=len(entered), positive_weight_events=len(positive),
        eligible_events_by_year={str(y): n for y, n in sorted(events_by_year.items())},
        supported_years=supported, median_universe_size=median_size, minimum_universe_size=min(sizes) if sizes else 0,
        capture_band_share=capture, within_one_session_share=within_one, capture_band_basis=spec.capture_basis,
        acceptance_lag_share=lag_share, events_with_own_release_in_ranking_window=own,
        **({} if spec.lag_rule == LAG_RULE_ALWAYS else dict(  # reported; a threshold only on the stated lower-bound share
            acceptance_lag_rule=spec.lag_rule,
            events_entered_after_release_before_filing_visible=unseen["entered_after_release_before_filing_visible"],
            events_entered_after_release_before_filing_visible_share=(
                unseen["entered_after_release_before_filing_visible"] / len(eligible) if len(eligible) else 0.0),
            events_entered_after_release_before_filing_visible_on_entry_session=unseen[
                "of_which_release_on_entry_session"],
            events_entered_after_release_before_filing_visible_in_ranking_window=unseen["of_which_in_ranking_window"],
            **{f"events_entered_after_release_before_filing_visible_{part}": unseen[part] for part in (
                "release_dated_from_acceptance", "release_dated_from_report_date",
                "on_entry_session_release_dated_from_acceptance", "on_entry_session_release_dated_from_report_date")},
            events_release_session_before_entry_session_filing_not_visible=unseen["release_session_before_entry_session"],
            events_release_session_before_entry_session_filing_not_visible_share=after_release_share,
            acceptance_beyond_filing_deadline_share=(counts["acceptance_beyond_filing_deadline_filings"]
                                                     / counts["qualifying_filings"] if counts["qualifying_filings"] else 0.0))),
        universe_member_months=members, resolved_cik_share=resolved_share,
        universe_member_months_without_qualifying_filing_in_prior_400_days=no_recent_filing,
        edgar_coverage_counted=panel.parsed_ciks is not None,
        universe_member_months_cik_never_parsed=never_parsed, universe_member_months_cik_not_found_at_fetch=not_found,
        ciks_ambiguous_only_by_kept_open_security_without_later_bars=len(stale_ambiguous),
        acceptance_hour_histogram_new_york=histogram, acceptance_share_in_expected_window=expected_share,
        acceptance_share_in_implausible_window=implausible_share,
        predicted_events=int(len(events)), event_statuses=dict(sorted(statuses.items())),
        prediction_methods=dict(sorted(Counter(events.prediction_method).items())) if not events.empty else {},
        filing_counts={k: v for k, v in counts.items() if k != "acceptance_hour_histogram_new_york"},
        invalid_input_rows=panel.invalid_input_rows,
        minimum_required=dict(scoring_sessions=spec.min_scoring_sessions, supported_years=spec.min_supported_years,
                              sessions_per_supported_year=spec.min_sessions_per_year,
                              events_per_supported_year=spec.min_events_per_year, eligible_events=spec.min_eligible_events,
                              median_universe_size=spec.min_median_universe, capture_band_share=spec.min_capture_share,
                              within_one_session_share=spec.min_one_session_share,
                              maximum_acceptance_lag_share=spec.max_lag_share,
                              maximum_events_with_own_release_in_ranking_window=spec.max_own_release_in_window,
                              **({} if spec.max_after_release_share is None else {
                                  AFTER_RELEASE_SHARE_KEY: spec.max_after_release_share}),
                              resolved_cik_share=spec.min_resolved_cik_share,
                              share_in_expected_acceptance_hours=spec.min_expected_hours_share,
                              maximum_share_in_implausible_acceptance_hours=spec.max_implausible_hours_share),
        status="blocked_sampling_support" if reasons else SUPPORT_OK, blocking_reasons=reasons)


def market_cap_overlap(panel: DatesPanel, universe: dict[str, np.ndarray], caps: np.ndarray, spec: EarningsSpec) -> float | None:
    """Mean share of each month's members that are also in the market-cap top ``size`` among listed names."""
    shares = []
    for month, window in universe_windows(panel.calendar, spec).items():
        members = universe.get(month)
        if members is None or not len(members) or window is None:
            continue
        prior = window[1]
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
    """Calendar-time sums and the per-event returns behind them; weights never drift.

    A position is exposed only over its held intervals, entry close to exit close. Its entry side,
    paid at the entry close, is booked in its first held interval and its exit side in its last.
    """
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
    frame = pd.DataFrame(records).set_index("index") if records else pd.DataFrame(
        columns=["event_gross", "pre_release_part", "exit_session_part", "held_intervals"])
    return Series(gross, exposure, entry_w, exit_w, delta), frame


def universe_returns(adjusted: np.ndarray, calendar: SessionCalendar, universe: dict[str, np.ndarray], spec: EarningsSpec,
                     exclude: list[set[int]] | None = None) -> np.ndarray:
    """Equal-weighted mean close-to-close return of the members per interval.

    A member without a close on the interval's end is dropped from it, or carried at its last close
    (zero return, the rest when its bars resume) as a held position is, as the contract says. A member
    with no earlier close is always left out.
    """
    n = len(calendar.dates)
    out = np.zeros(n)
    carry = spec.missing_member_return == "carry_at_last_close"
    last = adjusted[0].copy()
    for t in range(1, n):
        previous = last.copy() if carry else adjusted[t - 1]
        if carry:
            valid = np.isfinite(adjusted[t])
            last[valid] = adjusted[t, valid]
        day = calendar.dates[t if spec.ew_month == "month_of_interval_end_session" else t - 1]
        members = universe.get(day.isoformat()[:7], np.zeros(0, dtype=int))
        if exclude is not None:
            members = np.array([m for m in members.tolist() if m not in exclude[t]], dtype=int)
        if not len(members):
            continue
        current = adjusted[t, members]
        if carry:
            current = np.where(np.isfinite(current), current, previous[members])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = current / previous[members] - 1
        r = r[np.isfinite(r)]
        out[t] = float(r.mean()) if len(r) else 0.0
    return out


def _bps(value: float) -> float | None:
    return daily._finite(value * 10_000)


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def _lower_bound(values: np.ndarray, spec: EarningsSpec) -> float | None:
    means = momentum.bootstrap_means(values, block=spec.block, replicates=spec.replicates, seed=spec.seed)
    return None if means is None else _bps(float(np.quantile(means, spec.lower_quantile, method=cast(Any, spec.quantile_method))))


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
    volatility = np.full(len(secs), np.nan)
    if start >= 0:
        window = adjusted[start:end + 1][:, secs]
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_returns = window[1:] / window[:-1] - 1
        complete = np.isfinite(daily_returns).sum(axis=0) >= 2
        if complete.any():
            volatility[complete] = np.nanstd(daily_returns[:, complete], axis=0, ddof=1)
    return dict(volatility=volatility, prior_return=ret(spec.prior_return_sessions), so_wang=ret(spec.so_wang_sessions))


@dataclass(frozen=True)
class _RankSpec:
    """The two fields of the swing trial's signal that its ranking function reads."""

    lookback: int
    min_group: int


def overlap_flags(adjusted: np.ndarray, events: pd.DataFrame, calendar: SessionCalendar, universe: dict[str, np.ndarray],
                  panel: DatesPanel, spec: EarningsSpec) -> pd.DataFrame:
    """For each entry, whether the swing trial's loser basket holds it, from the same frozen data.

    The deciding variant ranks this contract's members; the reported second variant applies the swing
    trial's cut: the bottom ``basket_size`` within the top ``second_universe_size`` members by this
    contract's dollar-volume rank. Ranked counts are kept for the chance shares.
    """
    columns = list(panel.securities)
    closes = pd.DataFrame(adjusted, columns=columns, copy=False)
    rank_spec = cast(swing.SwingSpec, _RankSpec(lookback=spec.basket_lookback, min_group=spec.basket_min_group))
    out = []
    entered = events[events.status == ENTERED]
    for entry, part in entered.groupby("entry_index", sort=True):
        e = int(cast(int, entry))
        end = e if spec.basket_window_end == "entry_session_close" else e - 1
        day = calendar.dates[e]
        members = universe.get(day.isoformat()[:7], np.zeros(0, dtype=int))
        sectors = {columns[m]: (row.sector if (row := panel.master.row(m, day)) is not None else None) or ""
                   for m in members.tolist()}

        def basket(names: list[str]) -> tuple[pd.Series, set[str]]:
            if end - spec.basket_lookback < 0 or not names:
                return pd.Series(dtype=float), set()
            ranks = swing.relative_ranks(closes, end, names, {n: sectors[n] for n in names}, rank_spec)
            return ranks, set(ranks.sort_values(kind="stable").index[:spec.basket_size])

        ranks, first = basket([columns[m] for m in members.tolist()])
        second_ranks, second = basket([columns[m] for m in members[:spec.second_universe_size].tolist()])
        for index, record in part.iterrows():
            name = str(record.security_id)
            out.append(dict(index=index, ranked=name in ranks.index, in_basket=name in first,
                            in_second_universe=name in second_ranks.index, in_second_basket=name in second,
                            sector_missing=not sectors.get(name), ranked_names=len(ranks),
                            second_ranked_names=len(second_ranks)))
    columns_out = ["ranked", "in_basket", "in_second_universe", "in_second_basket", "sector_missing", "ranked_names",
                   "second_ranked_names"]
    return pd.DataFrame(out).set_index("index") if out else pd.DataFrame(columns=columns_out)


def _subset_paired(events: pd.DataFrame, mask: pd.Series, adjusted: np.ndarray, ew: np.ndarray, n: int, scoring: np.ndarray,
                   spec: EarningsSpec) -> dict[str, Any]:
    """Calendar-time result of a subset of positions at their full-run weights, against its own exposure-matched control."""
    subset = events[(events.status == ENTERED) & mask.reindex(events.index, fill_value=False)]
    series, _ = build_series(subset, adjusted, n, spec)
    net = series.net(spec.tier("decision")[1])[scoring]
    paired = net - (series.exposure * ew)[scoring]
    return dict(events=int((subset.weight > 0).sum()), net_per_session_bps=_bps(_mean(net)),
                paired_vs_equal_weight_bps=_bps(_mean(paired)), lower_bound_vs_equal_weight_bps=_lower_bound(paired, spec))


def _group_table(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    return {str(key): dict(events=len(part), mean_net_bps=_bps(float(part.event_net.mean())),
                           mean_abnormal_bps=_bps(float(part.abnormal_net.mean())))
            for key, part in frame.groupby(column, sort=True, dropna=False)}


def _chance(baskets: int, ranked: pd.Series) -> float:
    return float((baskets / ranked.clip(lower=1)).clip(upper=1).mean()) if len(ranked) else math.nan


def evaluate(panel: DatesPanel, universe: dict[str, np.ndarray], events: pd.DataFrame, adjusted: np.ndarray,
             benchmark: np.ndarray, spec: EarningsSpec, *, caps: np.ndarray | None = None,
             alternatives: dict[str, pd.DataFrame] | None = None) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """The single long-only decision, the overlap pass condition and the reported-only figures.

    Event-level figures (the overlap shares, the event t-statistic, the splits) use executed events:
    entries with positive weight. An entry the cap scaled to zero earns nothing and is only counted.
    """
    calendar = panel.calendar
    n = len(calendar.dates)
    scoring = scoring_intervals(calendar, spec)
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
    executed = entered[entered.weight > 0].copy()
    sessions_frame = _session_frame(calendar, scoring, series, ew, spy, spec)
    if executed.empty:
        empty = dict(decision="inconclusive_budget_consumed", labels=[], criteria={"adequate_support": False},
                     executed_events=0, entered_events=int(len(entered)), scoring_sessions=int(len(scoring)),
                     uncertainty_status="no_executed_events", summary=["Decision: inconclusive_budget_consumed; no events."])
        return empty, executed, sessions_frame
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
    executed = executed.join(overlap_flags(adjusted, executed, calendar, universe, panel, spec))
    cost = 2 * primary[1] / 10_000
    executed["event_net"] = executed.event_gross - cost
    executed["abnormal_net"] = _abnormal(executed, events, adjusted, calendar, universe, panel, spec, n) - cost
    in_basket = executed.in_basket.astype(bool)
    out_result = _subset_paired(events, ~in_basket, adjusted, ew, n, scoring, spec)
    in_result = _subset_paired(events, in_basket, adjusted, ew, n, scoring, spec)
    chance = _chance(spec.basket_size, executed.ranked_names)
    share = float(in_basket.mean())
    second_pool = executed[executed.in_second_universe.astype(bool)]
    second_share = float(second_pool.in_second_basket.astype(bool).mean()) if len(second_pool) else math.nan
    overlap_pass = out_result["lower_bound_vs_equal_weight_bps"] is not None and out_result["lower_bound_vs_equal_weight_bps"] > 0
    overlap = dict(
        basket_size=spec.basket_size, in_basket_share=daily._finite(share), chance_share=daily._finite(chance),
        ratio=daily._finite(share / chance) if chance else None,
        mean_net_in_basket_bps=_bps(float(executed[in_basket].event_net.mean())) if in_basket.any() else None,
        mean_net_out_of_basket_bps=_bps(float(executed[~in_basket].event_net.mean())) if (~in_basket).any() else None,
        events_in_basket=int(in_basket.sum()), events_out_of_basket=int((~in_basket).sum()),
        unranked_entries_counted_out_of_basket=int((~executed.ranked.astype(bool)).sum()),
        entries_without_sector=int(executed.sector_missing.astype(bool).sum()),
        out_of_basket=out_result, in_basket_reported_only=in_result,
        pass_condition_out_of_basket_lower_bound_positive=bool(overlap_pass),
        second_variant_reported_only=dict(
            universe_size=spec.second_universe_size, basket_size=spec.basket_size,
            entries_in_its_universe=int(len(second_pool)), in_basket_share=daily._finite(second_share),
            chance_share=daily._finite(_chance(spec.basket_size, second_pool.second_ranked_names))),
        notice=bool(chance and share > spec.notice_ratio * chance))
    bounds = dict(vs_equal_weight_bps=_lower_bound(paired_ew, spec), vs_cash_bps=_lower_bound(net, spec))
    clusters = [_quarter(s) for s in (executed.entry_session if spec.cluster_of == "entry_session" else executed.exit_session)]
    event_t = clustered_t(executed.abnormal_net.to_numpy(dtype=float), clusters)
    critical = NormalDist().inv_cdf(1 - spec.lower_quantile)
    mean_paired = _mean(paired_ew)
    event_flag = (event_t["t_statistic"] is None or bounds["vs_equal_weight_bps"] is None
                  or (event_t["mean_bps"] or 0) * mean_paired < 0
                  or (event_t["t_statistic"] > critical) != (bounds["vs_equal_weight_bps"] > 0))
    reported = _reported_only(executed, entered, events, series, scoring, paired_ew, spy, adjusted, calendar, universe,
                              spec, caps, alternatives, ew, n)
    reported["event_level_abnormal_vs_non_announcers"] = dict(event_t, benchmark=spec.abnormal_benchmark,
                                                              cluster_quarter_of=spec.cluster_of, critical_t=critical,
                                                              disagrees_with_bootstrap=bool(event_flag))
    base = dict(decision_tier=primary[0], scoring_sessions=int(len(scoring)), executed_events=int(len(executed)),
                entered_events=int(len(entered)), zero_weight_entries=int(len(entered) - len(executed)),
                by_year=by_year, positive_years=positive_years, cost_tiers=tiers,
                gross_per_session_bps=_bps(_mean(series.gross[scoring])), lower_quantile=spec.lower_quantile,
                overlap_diagnostic=overlap, reported_only=reported,
                benchmark="exposure_matched_equal_weight_universe", second_benchmark="exposure_matched_spy")
    if bounds["vs_equal_weight_bps"] is None or bounds["vs_cash_bps"] is None:
        report = dict(base, decision="inconclusive_budget_consumed", labels=[], criteria={"adequate_support": False},
                      uncertainty_status="unavailable_fewer_than_two_blocks")
        report["summary"] = _summary(report, overlap)
        return report, executed, sessions_frame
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
    return report, executed, sessions_frame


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
                             equal_weight_return=ew[scoring], equal_weight_control=(series.exposure * ew)[scoring],
                             spy_return=spy[scoring], spy_control=(series.exposure * spy)[scoring]))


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


def _abnormal(executed: pd.DataFrame, events: pd.DataFrame, adjusted: np.ndarray, calendar: SessionCalendar,
              universe: dict[str, np.ndarray], panel: DatesPanel, spec: EarningsSpec, n: int) -> np.ndarray:
    """Each event's summed daily return less the same-day equal-weighted mean of universe non-announcers."""
    exclude = (_held_sets(events, n) if spec.abnormal_benchmark == "universe_members_not_held_that_session"
               else _announcing_sets(panel, n, spec.non_announcer_window))
    benchmark = universe_returns(adjusted, calendar, universe, spec, exclude=exclude)
    values = []
    for record in executed.itertuples():
        path = position_returns(adjusted, int(record.security_index), int(record.entry_index), int(record.effective_exit_index))
        values.append(sum(r - benchmark[t] for t, r in path))
    return np.asarray(values, dtype=float)


def _reported_only(executed: pd.DataFrame, entered: pd.DataFrame, events: pd.DataFrame, series: Series, scoring: np.ndarray,
                   paired_ew: np.ndarray, spy: np.ndarray, adjusted: np.ndarray, calendar: SessionCalendar,
                   universe: dict[str, np.ndarray], spec: EarningsSpec, caps: np.ndarray | None,
                   alternatives: dict[str, pd.DataFrame] | None, ew: np.ndarray, n: int) -> dict[str, Any]:
    frame = executed.copy()
    out: dict[str, Any] = {}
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
                cross["market_cap"].append(caps[end, members].astype(float) if end >= 0 else np.zeros(0))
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
    out["cap_scaled_entry_share"] = daily._finite(float(entered.cap_scaled.astype(bool).mean())) if len(entered) else None
    out["zero_weight_entries"] = int(len(entered) - len(executed))
    x = spy[scoring]
    if len(x) > 2 and float(np.var(x)) > 0:
        design = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(design, paired_ew, rcond=None)
        resid = paired_ew - design @ coef
        cov = float(resid @ resid) / (len(x) - 2) * np.linalg.inv(design.T @ design)
        out["paired_on_spy_regression"] = dict(intercept_bps=_bps(float(coef[0])), slope=daily._finite(float(coef[1])),
                                               intercept_t=daily._finite(float(coef[0] / math.sqrt(cov[0, 0]))),
                                               slope_t=daily._finite(float(coef[1] / math.sqrt(cov[1, 1]))))
    years = len(scoring) / spec.annualization if len(scoring) else math.nan
    out["average_exposure"] = daily._finite(_mean(series.exposure[scoring]))
    out["annual_one_way_turnover"] = daily._finite(float((series.entry_weight + series.exit_weight)[scoring].sum() / 2 / years))
    out["delisted_while_held"] = int(executed.delisted.astype(bool).sum())
    versions = {}
    primary = spec.tier("decision")[1]
    for name, alt in (alternatives or {}).items():
        alt_series, alt_events = build_series(alt, adjusted, n, spec)
        alt_net = alt_series.net(primary)[scoring]
        positive = alt_events[alt.weight.reindex(alt_events.index) > 0] if len(alt_events) else alt_events
        versions[name] = dict(label="alternative version not chosen; decides nothing",
                              executed_events=int(len(positive)),
                              mean_event_net_bps=_bps(float(positive.event_gross.mean()) - 2 * primary / 10_000)
                              if len(positive) else None,
                              net_per_session_bps=_bps(_mean(alt_net)),
                              paired_vs_equal_weight_bps=_bps(_mean(alt_net - (alt_series.exposure * ew)[scoring])))
    out["alternative_versions"] = versions
    return out


# --- reading ------------------------------------------------------------------------------------------

class TrialDataReader(Protocol):
    """The files the runner reads; each method checks every row against the development window while streaming."""

    def declarations(self) -> dict[str, Any]: ...
    def master_basis(self) -> str: ...
    def edgar_coverage(self) -> tuple[frozenset[str] | None, frozenset[str]]: ...
    def edgar_left_out(self) -> dict[str, Any] | None: ...
    def securities(self) -> pd.DataFrame: ...
    def filings(self, spec: EarningsSpec) -> pd.DataFrame: ...
    def price_securities(self) -> list[str]: ...
    def price_matrices(self, columns: list[str], sessions: list[str], securities: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...
    def benchmark_sessions(self) -> pd.DataFrame: ...
    def benchmark(self) -> pd.DataFrame: ...
    def market_caps(self, sessions: list[str], securities: list[str]) -> np.ndarray | None: ...
    def provenance(self) -> dict[str, Any]: ...


def refused_upper(contract: dict[str, Any]) -> str:
    """The last date any row may carry: development end, the day before the holdout, the last day of 2025."""
    return str(min(str(contract["development_end"]), _day_before(contract["holdout_start"]), _day_before(HOLDOUT_YEAR_START)))


def check_rows(days: pd.Series, *, lower: str, contract: dict[str, Any], label: str) -> None:
    """Refuse any row before ``lower``, after development, in the holdout or in 2026; a hard error."""
    text = days.astype(str)
    bad = text[(text < lower) | (text > refused_upper(contract))]
    if len(bad):
        raise ValueError(f"rows outside development window:{label}:{bad.iloc[0]}")


def _day_before(day: str) -> str:
    return (date.fromisoformat(day) - timedelta(days=1)).isoformat()


class HoldoutRowRefused(ValueError):
    """An input row is dated inside the research holdout; the run stops before any of its values is read."""


def policy_holdout(root: Path) -> tuple[str, str]:
    """The holdout's first and last day as ``<root>/config/research_reset.json`` states them."""
    start, end = holdout_window(root / RESET_CONFIG)
    return start.isoformat(), end.isoformat()


def check_contract_holdout(contract: dict[str, Any], holdout: tuple[str, str]) -> None:
    """The contract repeats the policy's holdout exactly, and its development window ends before it."""
    stated = (str(contract.get("holdout_start")), str(contract.get("holdout_end")))
    if stated != holdout:
        raise ValueError(f"contract holdout {stated[0]}..{stated[1]} differs from the {RESET_CONFIG} holdout "
                         f"{holdout[0]}..{holdout[1]}; copy the policy's holdout_start and holdout_end into the contract")
    if not str(contract.get("development_end")) < holdout[0]:
        raise ValueError(f"development_end must fall before the holdout starts ({holdout[0]}, {RESET_CONFIG})")


def refuse_holdout_rows(days: pd.Series, holdout: tuple[str, str], label: str) -> None:
    """Refuse any ISO date (or timestamp, by its leading date) inside the holdout window, inclusive."""
    text = days.dropna().astype(str).str[:10]
    inside = text[(text >= holdout[0]) & (text <= holdout[1])]
    if len(inside):
        raise HoldoutRowRefused(
            f"input row inside the research holdout {holdout[0]}..{holdout[1]} ({RESET_CONFIG}):{label}:{inside.iloc[0]}; "
            "the holdout is never loaded during development: rebuild the file without rows dated in it")


class DateFormatRefused(ValueError):
    """A date column holds a value that is not a strict ISO date or timestamp, or a required date is blank."""


def strict_dates(values: pd.Series, label: str, *, kind: str, required: bool,
                 pattern: re.Pattern[str] | None = None) -> pd.Series:
    """Every value of one date column, checked before any other value of its file is read; returns the non-blank ones.

    ``kind`` is ``date`` (exactly ``YYYY-MM-DD``) or ``timestamp`` (``TIMESTAMP``, or the caller's ``pattern``); the
    value must also be a real calendar date or instant. A blank (null or empty) value is refused when ``required``.
    """
    if kind not in ("date", "timestamp"):
        raise ValueError(f"unknown date kind {kind}")
    blank = values.isna() | (values.astype(str) == "")
    if required and blank.any():
        raise DateFormatRefused(f"{label} is blank on {int(blank.sum())} row(s); every row must carry it")
    text = values[~blank].astype(str)
    shape = pattern or (TIMESTAMP if kind == "timestamp" else ISO_DAY)
    bad = text[~text.map(lambda s: bool(shape.fullmatch(s)))]
    if len(bad):
        written = ("YYYY-MM-DD" if kind == "date" else shape.pattern if pattern is not None
                   else "YYYY-MM-DDTHH:MM:SS with Z or a +HH:MM offset")
        raise DateFormatRefused(f"{label} must be a strict ISO {kind} ({written}); {len(bad)} row(s) are not, "
                                f"e.g. {bad.iloc[0]!r}")
    parsed = (pd.to_datetime(text, format="ISO8601", utc=True, errors="coerce") if kind == "timestamp"
              else pd.to_datetime(text, format="%Y-%m-%d", errors="coerce"))
    if parsed.isna().any():
        raise DateFormatRefused(f"{label} holds a value that is not a real calendar {kind}:{text[parsed.isna()].iloc[0]!r}")
    return text


def _timestamp_days(stamps: pd.Series) -> list[pd.Series]:
    """A timestamp's written date, UTC date and New York date; any of them can fall inside the holdout."""
    instants = pd.to_datetime(stamps, utc=True, format="ISO8601")
    return [stamps, instants.dt.strftime("%Y-%m-%d"), instants.dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")]


def contract_hash(contract: dict[str, Any]) -> str:
    """The canonical hash of a contract: sorted keys, no whitespace."""
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _relative_inside(value: Any, label: str) -> Path:
    relative = Path(str(value or ""))
    if not str(value or "") or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"data manifest paths must be relative and inside its directory:{label}")
    return relative


def input_provenance(*, adapter: str, contract_sha256: str, outputs: dict[str, Path], declarations: dict[str, Any],
                     readings: dict[str, Any], details: dict[str, Any]) -> dict[str, Any]:
    """The provenance record a parser writes next to its outputs; the runner verifies it (``verify_provenance``).

    It names the parser and the hash of the parser's code, the contract it was built for, the hash of each output
    file, what each output is (``declarations``), and the input readings the parser used.
    """
    code = None if adapter == SYNTHETIC_ADAPTER else digest(CODE_ROOT / adapter)
    return dict(schema=PROVENANCE_SCHEMA, adapter=adapter, adapter_sha256=code, contract_sha256=contract_sha256,
                network_used=False, outputs={name: dict(file=path.name, sha256=digest(path)) for name, path in outputs.items()},
                declarations=declarations, readings=readings, details=details)


def edgar_coverage(record: dict[str, Any], directory: Path) -> tuple[frozenset[str], frozenset[str]]:
    """From an EDGAR parser provenance record: the CIKs whose main submissions file was parsed (its
    ``parsed_ciks_file``, which must sit in ``directory`` with the recorded count and hash) and the CIKs not found at
    fetch."""
    details = record.get("details") or {}
    name = details.get("parsed_ciks_file")
    if not isinstance(name, str) or Path(name).name != name or not (directory / name).is_file():
        raise ValueError(f"the EDGAR parser's list of parsed companies ({name}) is missing from {directory}")
    path = directory / name
    if digest(path) != details.get("parsed_ciks_sha256"):
        raise ValueError(f"{name} is not the list the EDGAR parser wrote (sha256 differs)")
    parsed = frozenset(line.strip() for line in path.read_text().splitlines() if line.strip())
    if len(parsed) != details.get("parsed_ciks"):
        raise ValueError(f"{name} holds {len(parsed)} companies; the EDGAR parser recorded {details.get('parsed_ciks')}")
    return parsed, frozenset(str(c) for c in details.get("ciks_not_found_at_fetch") or [])


def master_basis(declarations: dict[str, Any]) -> str:
    """The securities master's declared basis, from its parser's provenance."""
    declared = declarations.get("securities")
    basis = declared.get("securities_master_basis") if isinstance(declared, dict) else None
    if basis not in MASTER_LIMITATIONS:
        raise ValueError(f"securities master basis {basis!r} is not accepted; accepted: {', '.join(MASTER_LIMITATIONS)}")
    return str(basis)


def input_limitations(declarations: dict[str, Any], spec: EarningsSpec) -> list[str]:
    """The stated limitations of a result built on these inputs under this contract; a result is never written, and
    the trial is never claimed, without them."""
    limitation = MASTER_LIMITATIONS[master_basis(declarations)]
    return ([limitation] if limitation else []) + ([LATE_ACCEPTANCE_LIMITATION] if spec.late_visibility == LATE_ACCEPTANCE_RULE
                                                     else [])


def expected_declaration(name: str, adapter: str, spec: EarningsSpec) -> dict[str, Any]:
    """What an input must be, by the contract; anything else in its provenance is refused."""
    if name == "filings":
        return dict(accepted_at_basis="utc_instant", event_provider=spec.provider)
    if name == "prices":
        volume = "as_traded" if adapter == SYNTHETIC_ADAPTER else f"as_traded_rebuilt_by:{spec.volume_rebuild}"
        return dict(close_unadjusted="as_traded", volume_unadjusted=volume, close_adjusted=spec.return_basis)
    if name == "securities":
        return dict(securities_master_basis=spec.master_basis)
    if name == "benchmark":
        return dict(symbol=spec.benchmark_symbol, close_adjusted=spec.return_basis)
    return dict(market_cap="daily_market_cap")


def verify_provenance(name: str, source: dict[str, Any], record: Any, spec: EarningsSpec, canonical: str, *,
                      synthetic_inputs: bool) -> dict[str, Any]:
    """Tie one manifest entry to the provenance its parser wrote. The parser must be one accepted for this input
    (``INPUT_ADAPTERS``) with the code that is running now, built for this contract, with the contract's input
    readings, and the file the manifest lists must be the one it wrote. Its declaration must be what that parser
    always writes and what the contract needs; a static securities snapshot is refused whatever else is declared."""
    if not isinstance(record, dict) or record.get("schema") != PROVENANCE_SCHEMA:
        raise ValueError(f"{name} provenance must be a {PROVENANCE_SCHEMA} record written by its parser")
    adapter = record.get("adapter")
    accepted = INPUT_ADAPTERS[name] + ((SYNTHETIC_ADAPTER,) if synthetic_inputs else ())
    if adapter not in accepted:
        hint = {"benchmark": f"only {FUNDS_ADAPTER} writes the benchmark",
                "market_caps": "no market-cap parser exists yet",
                "securities": f"only {SHARADAR_ADAPTER} writes the securities master"}
        raise ValueError(f"{name} provenance adapter {adapter!r} is not accepted for {name}; accepted: "
                         f"{', '.join(accepted) or 'none'}" + (f" ({hint[name]})" if name in hint else ""))
    if adapter != SYNTHETIC_ADAPTER and record.get("adapter_sha256") != digest(CODE_ROOT / str(adapter)):
        raise ValueError(f"{name} was written by a different version of {adapter}; rerun the parser")
    if record.get("contract_sha256") != canonical:
        raise ValueError(f"{name} was parsed for another contract; rerun its parser on this contract")
    if record.get("network_used") is not False:
        raise ValueError(f"{name} provenance must record network_used false")
    if (record.get("outputs") or {}).get(name) != dict(file=Path(str(source["path"])).name, sha256=str(source["sha256"])):
        raise ValueError(f"the manifest's {name} file is not the one its parser wrote (name or sha256 differs)")
    readings = record.get("readings")
    wanted = {key: spec.input_readings[key] for key in ADAPTER_READINGS[str(adapter)]}
    if not isinstance(readings, dict) or set(readings) != set(wanted):
        raise ValueError(f"{name} provenance must record exactly the readings {sorted(wanted)}")
    for key, value in wanted.items():
        if readings[key] != value:
            raise ValueError(f"{name} was parsed with {key}={readings[key]!r}; the contract says {value!r}")
    declarations = record.get("declarations")
    if not isinstance(declarations, dict):
        raise ValueError(f"{name} provenance must hold its parser's declarations")
    declared = declarations.get(name)
    fixed = FIXED_DECLARATIONS.get((str(adapter), name))
    if fixed is not None and declared != fixed:
        raise ValueError(f"{name} provenance declares {declared}, which contradicts what {adapter} writes ({fixed})")
    if isinstance(declared, dict) and declared.get("securities_master_basis") == "static_snapshot":
        raise ValueError("a static securities snapshot is refused: the universe needs a dated master (a point-in-time "
                         f"history, or {DATED_EXISTENCE} from the Sharadar TICKERS parser)")
    expected = expected_declaration(name, str(adapter), spec)
    if declared != expected:
        raise ValueError(f"{name} provenance declares {declared}; the contract needs {expected}")
    return record


class ManifestReader:
    """Streams the hash-manifest inputs; a changed file, a foreign contract hash, a provenance record that does not
    match its file, the contract or the running parser, or a bad row stops the run."""

    def __init__(self, manifest_path: Path, contract: dict[str, Any], canonical: str, spec: EarningsSpec, *,
                 holdout: tuple[str, str], synthetic_inputs: bool = False):
        check_contract_holdout(contract, holdout)
        self.path = manifest_path.resolve()
        self.manifest = json.loads(self.path.read_text())
        self.contract = contract
        self.spec = spec
        self.holdout = holdout
        self._scanned: set[str] = set()
        if not isinstance(self.manifest, dict) or self.manifest.get("schema") != INPUT_SCHEMA:
            raise ValueError(f"data manifest schema must be {INPUT_SCHEMA}")
        if self.manifest.get("contract_hash") != canonical:
            raise ValueError("data manifest does not belong to this registered contract")
        stray = sorted(set(self.manifest) - MANIFEST_KEYS)
        if stray:
            raise ValueError(f"data manifest may not carry {', '.join(stray)}: what each file is and whether it passed "
                             "its checks come from the provenance its parser wrote, never from the manifest")
        files = self.manifest.get("files")
        if not isinstance(files, dict) or not {"prices", "securities", "filings", "benchmark"} <= set(files):
            raise ValueError("data manifest must list prices, securities, filings and benchmark")
        self.records: dict[str, dict[str, Any]] = {}
        for name, source in files.items():
            if name not in DATE_COLUMNS or not isinstance(source, dict):
                raise ValueError(f"data manifest lists an unknown input:{name}")
            _relative_inside(source.get("path"), name)
            record_path = self.path.parent / _relative_inside(source.get("provenance"), f"{name}.provenance")
            if not record_path.is_file():
                raise ValueError(f"{name} needs the provenance record its parser wrote: {record_path.name}")
            self.records[name] = verify_provenance(name, source, json.loads(record_path.read_text()), spec, canonical,
                                                   synthetic_inputs=synthetic_inputs)
        for name in files:  # every file's dates, strictly, before any other value of any file is read
            self._scan_holdout(name)

    def declarations(self) -> dict[str, Any]:
        return {name: record["declarations"][name] for name, record in sorted(self.records.items())}

    def master_basis(self) -> str:
        return master_basis(self.declarations())

    def edgar_coverage(self) -> tuple[frozenset[str] | None, frozenset[str]]:
        """The CIKs the EDGAR parser parsed and those not found at fetch; (None, empty) for synthetic filings."""
        record = self.records.get("filings", {})
        if record.get("adapter") != EDGAR_ADAPTER:
            return None, frozenset()
        return edgar_coverage(record, self.path.parent)

    def edgar_left_out(self) -> dict[str, Any] | None:
        """Qualifying filings the EDGAR parser left out because their header was recorded invalid at fetch (report
        only); None for synthetic filings."""
        record = self.records.get("filings", {})
        if record.get("adapter") != EDGAR_ADAPTER:
            return None
        details = record.get("details") or {}
        return dict(filings=details.get("qualifying_filings_excluded_invalid_header"),
                    share=details.get("qualifying_filings_excluded_invalid_header_share"),
                    companies=details.get("ciks_with_excluded_invalid_header"),
                    accessions=details.get("excluded_invalid_header_filings"))

    def _path(self, name: str) -> tuple[Path, str]:
        source = self.manifest["files"][name]
        return self.path.parent / source["path"], str(source["sha256"])

    def _stream(self, name: str, columns: list[str], dtype: dict[str, Any] | None = None,
                check: Callable[[pd.DataFrame], None] | None = None) -> Iterator[pd.DataFrame]:
        """Chunks of the named file; each is checked before it is passed on, and the hash before and after."""
        path, sha = self._path(name)
        if digest(path) != sha:
            raise ValueError(f"source changed before read:{path.name}")
        header = list(pd.read_csv(path, nrows=0).columns)
        if name == "prices" and "volume" in header:
            raise ValueError("prices column volume is refused: provide volume_unadjusted (as traded)")
        absent = [c for c in columns if c not in header]
        if absent:
            raise ValueError(f"{name} lacks columns:{','.join(absent)}")
        if name not in self._scanned:
            raise ValueError(f"{name} was not date-scanned before its values were read")
        for chunk in pd.read_csv(path, usecols=columns, dtype={c: str for c in columns} | (dtype or {}),
                                 keep_default_na=False, na_values={c: [""] for c in columns}, chunksize=CHUNK_ROWS):
            chunk = chunk[columns]
            if check is not None:
                check(chunk)
            yield chunk
        if digest(path) != sha:
            raise ValueError(f"source changed during read:{path.name}")

    def _scan_holdout(self, name: str) -> None:
        """Read only the file's date columns: any value that is not a strict ISO date (or timestamp), a blank required
        date, or a row dated inside the holdout stops the run before any other value is read."""
        if name not in DATE_COLUMNS:
            raise ValueError(f"data manifest lists an unknown input:{name}")
        path, sha = self._path(name)
        if digest(path) != sha:
            raise ValueError(f"source changed before read:{path.name}")
        header = list(pd.read_csv(path, nrows=0).columns)
        columns = list(DATE_COLUMNS[name])
        missing = [c for c in columns if c not in header]
        if missing:
            raise ValueError(f"{name} lacks columns:{','.join(missing)}")
        for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, na_values={c: [""] for c in columns},
                                 chunksize=CHUNK_ROWS):
            for column in columns:
                kind = "timestamp" if (name, column) in TIMESTAMP_COLUMNS else "date"
                values = strict_dates(chunk[column], f"{name}.{column}", kind=kind,
                                      required=(name, column) not in OPTIONAL_DATE_COLUMNS)
                for days in (_timestamp_days(values) if kind == "timestamp" else [values]):
                    refuse_holdout_rows(days, self.holdout, f"{name}.{column}")
        self._scanned.add(name)

    def securities(self) -> pd.DataFrame:
        """The master, refused unless it is structurally a dated history (``check_master_history``)."""
        def check(chunk: pd.DataFrame) -> None:
            check_rows(chunk.valid_from, lower="0000-00-00", contract=self.contract, label="securities.valid_from")
            check_rows(chunk.valid_to.dropna(), lower="0000-00-00", contract=self.contract, label="securities.valid_to")
        frame = pd.concat(list(self._stream("securities", SECURITY_COLUMNS, check=check)), ignore_index=True)
        check_master_history(frame, self.spec, self.master_basis())
        return frame

    def filings(self, spec: EarningsSpec) -> pd.DataFrame:
        """Every row is checked; only qualifying filings are kept, so a full 8-K file need not fit in memory."""
        start, end = spec.acceptance_window
        lower = self.contract["release_history_start"]
        kept = []

        def check(chunk: pd.DataFrame) -> None:
            if chunk.cik.isna().any() or chunk.period_of_report.isna().any() or chunk.accepted_at.isna().any():
                raise ValueError("filings need a cik, an accepted_at and a period_of_report on every row")
            stamps = chunk.accepted_at.astype(str)
            bad = stamps[~stamps.map(lambda s: bool(TIMESTAMP.fullmatch(s)))]
            if len(bad):
                raise ValueError(f"filings accepted_at must be YYYY-MM-DDTHH:MM:SS with Z or a +HH:MM offset:{bad.iloc[0]}")
            items = chunk["items"].fillna("").astype(str)
            odd = items[~items.map(lambda s: bool(ITEMS.fullmatch(s)))]
            if len(odd):
                raise ValueError(f"filings items must be item numbers separated by ';' only:{odd.iloc[0]}")
            instants = pd.to_datetime(stamps, utc=True, format="ISO8601")
            local = instants.dt.tz_convert(NEW_YORK)
            check_rows(instants.dt.strftime("%Y-%m-%d"), lower=lower, contract=self.contract, label="filings.accepted_at_utc")
            check_rows(local.dt.strftime("%Y-%m-%d"), lower=lower, contract=self.contract, label="filings.accepted_at_new_york")
            check_rows(chunk.period_of_report, lower="0000-00-00", contract=self.contract, label="filings.period_of_report")
            clock_time = local.dt.strftime("%H:%M:%S")
            if (clock_time == "00:00:00").any():
                raise ValueError(f"filings accepted_at at New York midnight carry no time of day:{stamps[clock_time == '00:00:00'].iloc[0]}")
            outside = (clock_time < start.strftime("%H:%M:%S")) | (clock_time > end.strftime("%H:%M:%S"))
            if outside.any():
                raise ValueError(f"filings accepted_at outside the plausible New York window:{stamps[outside].iloc[0]}")
            chunk["accepted_at"] = local

        for chunk in self._stream("filings", FILING_COLUMNS, check=check):
            chunk["cik"] = chunk.cik.map(_cik)
            kept.append(chunk[qualifying(chunk, spec)])
        frame = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=FILING_COLUMNS)
        # A co-registrant filing is listed once under each of its companies' CIKs: the key is (CIK, accession).
        if frame.duplicated(["cik", "accession"]).any():
            raise ValueError("duplicate filing: the same accession twice under one CIK")
        return frame

    def price_securities(self) -> list[str]:
        ids: set[str] = set()
        for chunk in self._stream("prices", ["security_id"]):
            ids.update(chunk.security_id.dropna().astype(str))
        return sorted(ids)

    def _fill(self, name: str, columns: list[str], dtypes: dict[str, Any], sessions: list[str], securities: list[str],
              lower: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Dense session x security arrays filled chunk by chunk; no wide intermediate frame."""
        session_index = {s: i for i, s in enumerate(sessions)}
        sec_index = {s: i for i, s in enumerate(securities)}
        present = np.zeros((len(sessions), len(securities)), dtype=bool)
        arrays = {c: np.full(present.shape, np.nan, dtype=dtypes[c]) for c in columns}
        check = lambda chunk: check_rows(chunk.session, lower=lower, contract=self.contract, label=f"{name}.session")  # noqa: E731
        for chunk in self._stream(name, ["security_id", "session", *columns], dtype={c: float for c in columns}, check=check):
            rows = chunk.session.map(session_index)
            if rows.isna().any():
                raise ValueError(f"{name} row on a date the exchange calendar lacks:{chunk.session[rows.isna()].iloc[0]}")
            cols = chunk.security_id.map(sec_index)
            if cols.isna().any():
                raise ValueError(f"{name} row for a security missing from the securities master:"
                                 f"{chunk.security_id[cols.isna()].iloc[0]}")
            r, k = rows.to_numpy(dtype=np.int64), cols.to_numpy(dtype=np.int64)
            if len(np.unique(r * len(securities) + k)) != len(r) or present[r, k].any():
                raise ValueError(f"duplicate {name} rows for a security and session")
            present[r, k] = True
            for c in columns:
                arrays[c][r, k] = chunk[c].to_numpy(dtype=float)
        return present, arrays

    def price_matrices(self, columns: list[str], sessions: list[str], securities: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        dtypes = dict(close_unadjusted=np.float64, volume_unadjusted=np.float32, close_adjusted=np.float64)
        return self._fill("prices", columns, dtypes, sessions, securities, self.contract["price_history_start"])

    def benchmark_sessions(self) -> pd.DataFrame:
        check = lambda chunk: check_rows(chunk.session, lower=self.contract["price_history_start"],  # noqa: E731
                                         contract=self.contract, label="benchmark.session")
        return pd.concat(list(self._stream("benchmark", ["symbol", "session"], check=check)), ignore_index=True)

    def benchmark(self) -> pd.DataFrame:
        check = lambda chunk: check_rows(chunk.session, lower=self.contract["price_history_start"],  # noqa: E731
                                         contract=self.contract, label="benchmark.session")
        return pd.concat(list(self._stream("benchmark", BENCHMARK_COLUMNS, dtype={"close_adjusted": float}, check=check)),
                         ignore_index=True)

    def market_caps(self, sessions: list[str], securities: list[str]) -> np.ndarray | None:
        if "market_caps" not in self.manifest["files"]:
            return None
        _, arrays = self._fill("market_caps", ["market_cap"], dict(market_cap=np.float32), sessions, securities,
                               self.contract["price_history_start"])
        return arrays["market_cap"]

    def provenance(self) -> dict[str, Any]:
        """The manifest and every parser provenance record it points to; both enter the evidence signature."""
        manifest = {k: v for k, v in self.manifest.items() if k != "generated_at"}
        return dict(manifest, input_provenance={name: self.records[name] for name in sorted(self.records)})


def load_dates_panel(reader: TrialDataReader, calendar: SessionCalendar, spec: EarningsSpec) -> DatesPanel:
    """Identifiers, sessions, filings and the unadjusted close and volume the universe ranks on; no adjusted close."""
    master_frame = reader.securities()
    securities = sorted(set(reader.price_securities()) | set(master_frame.security_id.astype(str)))
    present, arrays = reader.price_matrices(["close_unadjusted", "volume_unadjusted"], calendar.sessions, securities)
    close, volume = arrays["close_unadjusted"], arrays["volume_unadjusted"]
    with np.errstate(invalid="ignore"):
        invalid = present & ~(np.isfinite(close) & (close > 0) & np.isfinite(volume) & (volume >= 0))
    master = Master(master_frame, securities)
    outside, examples = bars_outside_master(present, master, calendar)
    if outside:
        raise ValueError(f"{outside} price bar(s) fall on sessions where their security has no securities-master row "
                         f"(e.g. {', '.join(examples)}); a point-in-time master must cover every priced session")
    checks = dict(check_master_history(master_frame, spec, reader.master_basis()), labels=master_label_counts(master_frame, spec))
    filings, counts = build_filings(reader.filings(spec), calendar, spec)
    reader.benchmark_sessions()  # dates only: a holdout or 2026 row stops the audit too
    parsed_ciks, ciks_not_found = reader.edgar_coverage()
    return DatesPanel(calendar=calendar, securities=tuple(securities), master=master,
                      present=present, close_unadjusted=close, volume=volume, invalid_input_rows=int(invalid.sum()),
                      filings=filings, filing_counts=counts, master_checks=checks, parsed_ciks=parsed_ciks,
                      ciks_not_found=ciks_not_found)


def release_universe_inputs(panel: DatesPanel) -> DatesPanel:
    """The same panel without the unadjusted close and volume, which nothing reads after the universe is built."""
    return dataclasses.replace(panel, close_unadjusted=np.zeros((0, 0)), volume=np.zeros((0, 0), dtype=np.float32))


def load_returns(reader: TrialDataReader, panel: DatesPanel, spec: EarningsSpec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Adjusted closes aligned to the audited bars, the benchmark closes, and every reason to block."""
    sessions, securities = panel.calendar.sessions, list(panel.securities)
    present, arrays = reader.price_matrices(["close_adjusted"], sessions, securities)
    adjusted = arrays["close_adjusted"]
    reasons = []
    if not np.array_equal(present, panel.present):
        reasons.append("price_rows_changed_after_audit")
    with np.errstate(invalid="ignore"):
        invalid = int((present & ~(np.isfinite(adjusted) & (adjusted > 0))).sum()) + panel.invalid_input_rows
    if invalid:
        reasons.append(f"invalid_price_rows:{invalid}")
    bench = reader.benchmark()
    if set(bench.symbol.astype(str)) != {spec.benchmark_symbol} or bench.session.duplicated().any():
        raise ValueError(f"benchmark must hold one {spec.benchmark_symbol} row per session")
    closes = bench.set_index("session").close_adjusted.reindex(sessions).to_numpy(dtype=float)
    first = panel.calendar.on_or_after(date.fromisoformat(spec.price_history_start)) or 0
    with np.errstate(invalid="ignore"):
        if not (np.isfinite(closes[first:]) & (closes[first:] > 0)).all():
            reasons.append(f"benchmark_bars_missing_or_invalid:{spec.benchmark_symbol}")
    adjusted[~present] = np.nan
    return adjusted, closes, reasons


# --- orchestration ------------------------------------------------------------------------------------

def _output_dir(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"output directory may not be inside {protected}")
    if (resolved == root or root in resolved.parents) and not (resolved == root / "artifacts" or root / "artifacts" in resolved.parents):
        raise ValueError("output directory inside the repository must be under artifacts/ (ignored by git)")
    return resolved


def outside_every_checkout(path: Path) -> Path:
    """A directory for vendor or SEC files, refused inside any git checkout or a protected root."""
    resolved = path.resolve()
    for folder in (resolved, *resolved.parents):
        if (folder / ".git").exists():
            raise ValueError(f"this directory must be outside every git checkout: {resolved} is inside {folder}")
    for protected in PROTECTED_OUTPUT_ROOTS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"this directory may not be inside {protected}")
    return resolved


def local_data_directory(path: Path, root: Path) -> Path:
    """A vendor-data directory: inside the repository only under the git-ignored data/ or artifacts/."""
    resolved, root = path.resolve(), root.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"vendor data directory may not be inside {protected}")
    if resolved == root or root in resolved.parents:
        if not any(resolved == root / part or root / part in resolved.parents for part in ("data", "artifacts")):
            raise ValueError("vendor data directory inside the repository must be under data/ or artifacts/ (ignored by git); "
                             "vendor data is never committed")
    return resolved


def _refuse_holdout_run(contract: dict[str, Any], root: Path) -> None:
    if contract.get("run_kind") != HOLDOUT_RUN:
        return
    reset = json.loads((root / RESET_CONFIG).read_text())
    if "holdout_evaluation" in reset.get("paused_work", []):
        raise ValueError("holdout scoring refused: the standing research policy pauses holdout_evaluation")
    raise ValueError("holdout scoring is not implemented by this runner; it needs its own reviewed change")


def _entered_only(events: pd.DataFrame) -> pd.DataFrame:
    """An alternative version needs only its entries; the rest would hold memory for nothing."""
    return events[events.status == ENTERED] if not events.empty else events


def code_repository_root() -> Path:
    """The git top-level of the checkout this module runs from; fail closed when git cannot say or disagrees."""
    try:
        result = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--show-toplevel"],
                                capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot verify the repository root: git rev-parse failed for the running code; the runner "
                         "must run from its git checkout") from exc
    top = Path(result.stdout.strip()).resolve()
    if top != CODE_ROOT:
        raise ValueError(f"the running code ({CODE_ROOT}) is not at the top of its git checkout ({top})")
    return top


def require_repository_root(root: Path) -> Path:
    """The repository root must be the git top-level that holds the running code, so the campaign ledger and the
    holdout policy can only come from that checkout: a copied root with an unclaimed ledger is refused."""
    resolved, actual = root.resolve(), code_repository_root()
    if resolved != actual:
        raise ValueError(f"--repository-root {resolved} is not the git top-level of the running code ({actual}); the "
                         "campaign ledger and research policy are read only from the checkout that runs the trial")
    return resolved


def library_versions() -> dict[str, str]:
    """Installed versions of the calendar and numeric libraries; they enter the evidence signature."""
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return versions


def run(root: Path, *, mode: str, contract_path: Path, output_dir: Path, data_manifest: Path | None = None) -> dict[str, Any]:
    """Every stage as the CLI runs it: the root must be the running code's git top-level (``require_repository_root``)
    and every input must come from an accepted parser."""
    return _run_stages(require_repository_root(root), mode=mode, contract_path=contract_path, output_dir=output_dir,
                       data_manifest=data_manifest, synthetic_inputs=False)


def _run_stages(root: Path, *, mode: str, contract_path: Path, output_dir: Path, data_manifest: Path | None,
                synthetic_inputs: bool) -> dict[str, Any]:
    """The stages. ``synthetic_inputs`` (tests and ``--dry-run-scale``) also accepts generated inputs, and is refused
    against the checkout holding this code, so generated data can never meet the real ledger."""
    root = root.resolve()
    if synthetic_inputs and root == CODE_ROOT:
        raise ValueError("synthetic inputs are never run against the repository's own ledger")
    contract = json.loads((root / contract_path).resolve().read_text())
    canonical = contract_hash(contract)
    out = _output_dir(output_dir, root)
    _refuse_holdout_run(contract, root)  # before any field check or file read
    holdout = policy_holdout(root)
    check_contract_holdout(contract, holdout)
    spec = contract_spec(contract)
    if mode == "validate-contract":
        result = dict(status="contract_valid", registered=contract.get("status") == "registered", contract_hash=canonical,
                      campaign_id=contract["campaign_id"], recorded_only_fields=RECORDED_ONLY_FIELDS,
                      holdout_window=dict(start=holdout[0], end=holdout[1], source=str(RESET_CONFIG)),
                      data_read=False, trial_claimed=False)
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
    reader = ManifestReader(data_manifest, contract, canonical, spec, holdout=holdout, synthetic_inputs=synthetic_inputs)
    calendar = session_calendar(contract)
    panel = load_dates_panel(reader, calendar, spec)
    universe = build_universe(panel, spec)
    caps = reader.market_caps(calendar.sessions, list(panel.securities))
    cap_overlap = None if caps is None else market_cap_overlap(panel, universe, caps, spec)
    panel = release_universe_inputs(panel)
    events = schedule_events(panel, universe, spec, exit_mode=spec.exit_session)
    blocked = dict(trial_claimed=False, holdout_evaluated=False, promotion_authority=False)
    audit = dict(support_summary(panel, universe, events, spec), audit="event_and_session_date_only",
                 market_cap_top_overlap=cap_overlap, input_declarations=reader.declarations(),
                 limitations=input_limitations(reader.declarations(), spec), securities_master=panel.master_checks,
                 edgar_filings_left_out_invalid_header=reader.edgar_left_out(), contract_hash=canonical, adjusted_prices_read=False, returns_computed=False,
                 strategy_outcomes_computed=False, **blocked)
    write_json(out / "support_audit.json", audit)
    if mode == "support-audit":
        return audit
    if audit["status"] != SUPPORT_OK:
        blocked_result = dict(blocked, status="blocked_sampling_support", reasons=audit["blocking_reasons"],
                              limitations=audit["limitations"])
        write_json(out / "preflight.json", blocked_result)
        return blocked_result
    code_root = Path(__file__).resolve().parents[1]
    code_hashes = {p: digest(code_root / p) for p in CODE_FILES} | {f"library:{k}": v for k, v in library_versions().items()}
    provenance = reader.provenance()
    # The claim's evidence signature covers the stated limitations, so the claim record is bound to them.
    signature = evidence_signature(canonical, dict(provenance, limitations=audit["limitations"]), code_hashes)
    adjusted, benchmark, reasons = load_returns(reader, panel, spec)
    preflight = dict(blocked, status="blocked_price_validated_support" if reasons else "preflight_passed", reasons=reasons,
                     signature=signature, contract_hash=canonical, eligible_events=audit["eligible_events"], code=code_hashes,
                     input_declarations=reader.declarations(), limitations=audit["limitations"],
                     provenance_sha256=hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest())
    write_json(out / "preflight.json", preflight)
    if mode != "fit" or reasons:
        return preflight
    claim_campaign_trial(state_path, hypothesis_id=contract["hypotheses"][0], evidence_signature=signature,
                         evaluation_start=contract["development_start"], evaluation_end=contract["development_end"],
                         quality_passed=True)
    # A crash after the claim intentionally prevents automatic re-evaluation.
    alternatives = {name: _entered_only(schedule_events(panel, universe, spec, exit_mode=name)) for name in spec.alternatives}
    report, executed, sessions = evaluate(panel, universe, events, adjusted, benchmark, spec, caps=caps,
                                          alternatives=alternatives)
    hashes = {}
    for name, table in (("predicted_events.csv", events), ("executed_events.csv", executed), ("sessions.csv", sessions)):
        atomic_write_text(out / name, table.to_csv(index=False))
        hashes[name] = digest(out / name)
    report.update(signature=signature, contract_hash=canonical, output_sha256=hashes, support_audit=audit,
                  input_declarations=reader.declarations(), limitations=audit["limitations"],
                  recorded_only_fields=RECORDED_ONLY_FIELDS,
                  holdout_evaluated=False, promotion_authority=False, runtime_authority=False, orders_sent=0, models_fitted=0,
                  evidence_type="historical_daily_close_to_close_markouts_on_edgar_acceptance_times_not_executable_fills")
    report_path = out / "report.json"
    write_json(report_path, report)
    finish_campaign_trial(state_path, evidence_signature=signature, decision=report["decision"], report_path=report_path)
    return report


# --- dry run at scale ---------------------------------------------------------------------------------

def _manifest_for(directory: Path, files: dict[str, Path], contract: dict[str, Any], spec: EarningsSpec, *,
                  provenance: dict[str, Path] | None = None) -> Path:
    """A manifest over files inside ``directory``. Files without a parser's provenance record (``provenance``) get a
    synthetic one, which only the tests and ``--dry-run-scale`` accept."""
    canonical = contract_hash(contract)
    records = dict(provenance or {})
    generated = {name: path for name, path in files.items() if name not in records}
    if generated:
        record = input_provenance(adapter=SYNTHETIC_ADAPTER, contract_sha256=canonical, outputs=generated,
                                  declarations={name: expected_declaration(name, SYNTHETIC_ADAPTER, spec) for name in generated},
                                  readings={}, details=dict(note="synthetic test data; not market data"))
        atomic_write_text(directory / "synthetic_provenance.json", json.dumps(record, indent=1, sort_keys=True) + "\n")
        records |= {name: directory / "synthetic_provenance.json" for name in generated}
    manifest = dict(schema=INPUT_SCHEMA, contract_hash=canonical,
                    files={name: dict(path=path.name, sha256=digest(path), provenance=records[name].name)
                           for name, path in files.items()})
    path = directory / "manifest.json"
    atomic_write_text(path, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return path


def write_scale_inputs(directory: Path, contract: dict[str, Any], spec: EarningsSpec, calendar: SessionCalendar, *,
                       securities: int, seed: int) -> Path:
    """Synthetic inputs at the size of the real trial, written chunk by chunk; nothing here is market data."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    n = len(calendar.dates)
    first_price = calendar.on_or_after(date.fromisoformat(spec.price_history_start)) or 0
    starts = np.where(rng.random(securities) < 0.5, first_price, rng.integers(first_price, max(first_price + 1, n - 300),
                                                                               securities))
    ends = np.where(rng.random(securities) < 0.7, n - 1, np.minimum(n - 1, starts + rng.integers(200, n, securities)))
    ids = [f"Z{i:06d}" for i in range(securities)]
    master = pd.DataFrame(dict(security_id=ids, ticker=[f"Z{i}" for i in range(securities)],
                               cik=[str(100000 + i) for i in range(securities)],
                               category=np.where(rng.random(securities) < 0.95, spec.categories[0], "ETF"),
                               exchange=[spec.exchanges[i % len(spec.exchanges)] for i in range(securities)],
                               sector=[f"sector{i % 11}" for i in range(securities)], valid_from="1990-01-02",
                               valid_to=[calendar.sessions[e] if e < n - 1 else "" for e in ends]))
    middle = n // 2  # every tenth security still listed then changes ticker: a dated history, as the runner requires
    renamed = [i for i in range(0, securities, 10) if ends[i] > middle + 1]
    later = master.iloc[renamed].assign(ticker=lambda f: f.ticker + "R", valid_from=calendar.sessions[middle + 1])
    master.loc[renamed, "valid_to"] = calendar.sessions[middle]
    master = pd.concat([master, later]).sort_values(["security_id", "valid_from"], kind="stable")
    files = {"securities": directory / "securities.csv", "prices": directory / "prices.csv",
             "filings": directory / "filings.csv", "benchmark": directory / "benchmark.csv"}
    master.to_csv(files["securities"], index=False)
    with files["prices"].open("w") as stream:
        stream.write(",".join(PRICE_COLUMNS) + "\n")
        for block in range(0, securities, 200):
            parts = []
            for i in range(block, min(block + 200, securities)):
                span = np.arange(starts[i], ends[i] + 1)
                close = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, len(span))))
                parts.append(pd.DataFrame(dict(security_id=ids[i], session=np.array(calendar.sessions)[span],
                                               close_unadjusted=close.round(4),
                                               volume_unadjusted=np.exp(rng.normal(13, 1, len(span))).round(0),
                                               close_adjusted=close.round(4))))
            pd.concat(parts).to_csv(stream, header=False, index=False)
    last_day = date.fromisoformat(refused_upper(contract)) - timedelta(days=10)
    rows = []
    for i in range(securities):
        day = date.fromisoformat(spec.release_history_start) + timedelta(days=int(rng.integers(5, 80)))
        while day <= last_day:
            hour = (time(7, 30) if rng.random() < 0.5 else time(16, 30))
            stamp = datetime.combine(day, hour, NEW_YORK)
            rows.append((f"Q{i}-{day.isoformat()}", str(100000 + i), "8-K", "2.02;9.01", stamp.isoformat(), day.isoformat()))
            day += timedelta(days=int(91 + rng.integers(-4, 5)))
    pd.DataFrame(rows, columns=FILING_COLUMNS).to_csv(files["filings"], index=False)
    pd.DataFrame(dict(symbol=spec.benchmark_symbol, session=calendar.sessions[first_price:],
                      close_adjusted=(300 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n - first_price)))).round(4))
                 ).to_csv(files["benchmark"], index=False)
    return _manifest_for(directory, files, contract, spec)


def dry_run_scale(contract_path: Path, output_dir: Path, *, securities: int, seed: int = 0) -> dict[str, Any]:
    """The whole fit path on generated data, against a throwaway root and ledger made inside ``output_dir``.

    Every parameter comes from the given contract except the campaign id, the status and the support
    thresholds, which are relaxed so the synthetic data reach the scoring code. The throwaway root is a
    new temporary directory, so no real research policy or ledger can be read or written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    started = clock.monotonic()
    contract = json.loads(contract_path.resolve().read_text())
    contract.pop("example_notice", None)
    contract.update(campaign_id=DRY_RUN_CAMPAIGN, status="registered")
    thresholds = contract.get("support_thresholds", {})
    for key in list(thresholds):
        if key.startswith("minimum_") and key != "minimum_share_within_one_session":
            thresholds[key] = 0 if "share" in key else 1
    thresholds.update(maximum_acceptance_lag_share=1, minimum_share_within_one_session=None)
    if thresholds.get(AFTER_RELEASE_SHARE_KEY) is not None:
        thresholds[AFTER_RELEASE_SHARE_KEY] = 1
    if thresholds.get("maximum_events_with_own_release_in_ranking_window") is not None or thresholds.get(
            AFTER_RELEASE_SHARE_KEY) is None:  # a count ceiling stays a count ceiling, loosened; a null stays report-only
        thresholds.update(maximum_events_with_own_release_in_ranking_window=10**9)
    if isinstance(thresholds.get("acceptance_hours"), dict):
        thresholds["acceptance_hours"].update(minimum_share_in_expected_window=0, maximum_share_in_implausible_window=1)
    spec = contract_spec(contract)
    root = Path(tempfile.mkdtemp(prefix="dry_run_scale_", dir=output_dir)).resolve()
    (root / "config").mkdir()
    atomic_write_text(root / "config/contract.json", json.dumps(contract, indent=1) + "\n")
    atomic_write_text(root / RESET_CONFIG, json.dumps(dict(registered_trials=[DRY_RUN_CAMPAIGN], paused_work=["holdout_evaluation"],
                                                           holdout_start=contract.get("holdout_start"),
                                                           holdout_end=contract.get("holdout_end"))) + "\n")
    register_campaign(root / "artifacts" / DRY_RUN_CAMPAIGN / "campaign_state.json", contract)
    calendar = session_calendar(contract)
    manifest = write_scale_inputs(root / "inputs", contract, spec, calendar, securities=securities, seed=seed)
    generated = clock.monotonic()
    report = _run_stages(root, mode="fit", contract_path=Path("config/contract.json"), output_dir=root / "artifacts/out",
                         data_manifest=manifest, synthetic_inputs=True)
    finished = clock.monotonic()
    result = dict(status="dry_run_complete", not_a_trial=True, throwaway_root=str(root), securities=securities,
                  sessions=len(calendar.dates), synthetic_decision=report.get("decision", report.get("status")),
                  executed_events=report.get("executed_events"),
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  generate_seconds=round(generated - started, 1), fit_seconds=round(finished - generated, 1))
    write_json(output_dir / "dry_run_scale.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-root", type=Path,
                        help="holds config/research_reset.json and the campaign ledger under artifacts/ (not for --dry-run-scale)")
    parser.add_argument("--contract", type=Path, required=True,
                        help="campaign contract, relative to the repository root unless absolute")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where this stage writes its artifact; never inside /var/lib/ai-trading-bot")
    parser.add_argument("--data-manifest", type=Path, help="hash manifest of the input files (not for --validate-contract)")
    parser.add_argument("--dry-run-securities", type=int, default=3000, help="securities generated by --dry-run-scale")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-contract", action="store_true", help="contract fields only; reads no data, never claims")
    mode.add_argument("--support-audit", action="store_true",
                      help="dates, filings, unadjusted close and volume only; never reads returns or claims")
    mode.add_argument("--preflight", action="store_true", help="support audit and price checks; never claims")
    mode.add_argument("--fit", action="store_true", help="claim the single trial once (the owner's word) and evaluate")
    mode.add_argument("--dry-run-scale", action="store_true",
                      help="synthetic full-size fit against a throwaway ledger in the output directory; never a trial")
    args = parser.parse_args(argv)
    if args.dry_run_scale:
        if args.data_manifest is not None or args.repository_root is not None:
            parser.error("--dry-run-scale takes no --data-manifest or --repository-root: it never touches real data or ledgers")
        for protected in PROTECTED_OUTPUT_ROOTS:
            if args.output_dir.resolve() == protected or protected in args.output_dir.resolve().parents:
                parser.error(f"output directory may not be inside {protected}")
        result = dry_run_scale(args.contract, args.output_dir, securities=args.dry_run_securities)
        LOGGER.info("EARNINGS_PREANNOUNCEMENT_DRY_RUN_SCALE", extra={k: v for k, v in result.items() if k != "throwaway_root"})
        return 0
    if args.repository_root is None:
        parser.error("--repository-root is required")
    selected = next(name for name in ("validate-contract", "support-audit", "fit", "preflight")
                    if getattr(args, name.replace("-", "_")))
    result = run(args.repository_root, mode=selected, contract_path=args.contract, output_dir=args.output_dir,
                 data_manifest=args.data_manifest)
    status = result.get("decision", result.get("status"))
    LOGGER.info("EARNINGS_PREANNOUNCEMENT_TRIAL_RESULT", extra={"mode": selected, "status": status})
    return 0 if status in ("contract_valid", SUPPORT_OK, "preflight_passed") or "decision" in result else 2


if __name__ == "__main__":
    raise SystemExit(main())
