"""Synthetic-data tests for the earnings pre-announcement trial runner; no market, vendor or EDGAR data is read."""
from __future__ import annotations

import copy
import hashlib
import json
from bisect import bisect_left
from datetime import date, datetime, time, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trading.tools import earnings_preannouncement_trial as trial

EXAMPLE = Path(__file__).resolve().parents[1] / "fixtures/earnings_preannouncement_trial/example_contract.json"
CAMPAIGN = "earnings_preannouncement_trial_example"
NY = trial.NEW_YORK
N_SECURITIES = 50
ETF, LOW_PRICE, DELISTED, LATE_LISTING, SHARED_A, SHARED_B = 49, 45, 46, 44, 47, 48


def contract(**changes):
    payload = json.loads(EXAMPLE.read_text())
    payload.pop("example_notice")
    payload["status"] = "registered"
    for path, value in changes.items():
        _set(payload, path.replace("__", "."), value)
    return payload


def _set(payload, path, value):
    *parents, leaf = path.split(".")
    for part in parents:
        payload = payload[part]
    payload[leaf] = value


def _delete(payload, path):
    *parents, leaf = path.split(".")
    for part in parents:
        payload = payload[part]
    del payload[leaf]


def canonical(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


SPEC = trial.contract_spec(contract())
CAL = trial.session_calendar(contract())
DECISIONS = CAL.decisions(15)


# --- synthetic inputs -------------------------------------------------------------------------------

def _security_frame():
    rows = []
    for i in range(N_SECURITIES):
        rows.append(dict(security_id=f"S{i:03d}", ticker=f"T{i:03d}", cik=f"{1000 + (SHARED_A if i == SHARED_B else i):010d}",
                         category="ETF" if i == ETF else "Domestic Common Stock", exchange=("NYSE", "NASDAQ")[i % 2],
                         sector="" if i == 3 else f"sector{i % 5}", valid_from="2010-01-04",
                         valid_to="2017-06-30" if i == DELISTED else ""))
    return pd.DataFrame(rows, columns=trial.SECURITY_COLUMNS)


@cache
def _filings(seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N_SECURITIES):
        if i == SHARED_B:
            continue
        day = date(2015, 1, 12) + timedelta(days=i % 25)
        while day <= date(2018, 12, 1):
            clock = (time(7, 30), time(12, 0), time(16, 30))[int(rng.integers(0, 3))]
            accepted = datetime.combine(day, clock, NY)
            period = day - timedelta(days=1) if rng.random() < 0.05 else day
            rows.append(dict(accession=f"A{i:03d}-{day.isoformat()}", cik=str(1000 + i), form="8-K", items="2.02;9.01",
                             accepted_at=accepted.isoformat(), period_of_report=period.isoformat()))
            if rng.random() < 0.2:  # an unrelated 8-K and an amendment: neither qualifies
                rows.append(dict(accession=f"B{i:03d}-{day.isoformat()}", cik=str(1000 + i), form="8-K", items="5.02",
                                 accepted_at=(accepted + timedelta(days=20)).isoformat(),
                                 period_of_report=(day + timedelta(days=20)).isoformat()))
                rows.append(dict(accession=f"C{i:03d}-{day.isoformat()}", cik=str(1000 + i), form="8-K/A", items="2.02",
                                 accepted_at=(accepted + timedelta(days=3)).isoformat(),
                                 period_of_report=(day + timedelta(days=3)).isoformat()))
            day += timedelta(days=int(91 + rng.integers(-4, 5)))
    return pd.DataFrame(rows, columns=trial.FILING_COLUMNS).sort_values("accession", ignore_index=True)


def detection_sessions(filings):
    """The first session whose 15:45 decision sees each qualifying filing, per security index."""
    out = []
    for row in filings[(filings.form == "8-K") & filings["items"].str.contains("2.02", regex=False)].itertuples():
        stamp = datetime.fromisoformat(row.accepted_at)
        index = bisect_left(DECISIONS, stamp)
        if index < len(DECISIONS):
            out.append((index, int(row.cik) - 1000))
    return out


@cache
def _base(seed=11):
    rng = np.random.default_rng(seed)
    n = len(CAL.dates)
    market = rng.normal(0.0003, 0.008, n)
    idio = rng.normal(0.0, 0.012, (n, N_SECURITIES))
    volume_level = rng.normal(13.0, 0.6, N_SECURITIES)
    volume = np.exp(volume_level + rng.normal(0, 0.3, (n, N_SECURITIES)))
    return market, market[:, None] + idio, volume


def inputs(*, effect=0.0, extra=None, seed=11):
    """Synthetic frames. ``effect`` is added to the log return on each release's detection session;
    ``extra`` is an additional log-return matrix. The unadjusted close never carries either, so the
    universe and the whole schedule are identical across scenarios."""
    market, logret, volume = _base(seed)
    n = len(CAL.dates)
    added = np.zeros_like(logret)
    filings = _filings()
    for index, sec in detection_sessions(filings):
        if sec < N_SECURITIES:
            added[index, sec] += effect
    if extra is not None:
        added += extra
    base = 50 * np.exp(np.cumsum(logret, axis=0))
    adjusted = 50 * np.exp(np.cumsum(logret + added, axis=0))
    unadjusted = base.copy()
    unadjusted[:, LOW_PRICE] *= 0.1
    rows = []
    for i in range(N_SECURITIES):
        for t, session in enumerate(CAL.sessions):
            if (i == DELISTED and session > "2017-06-30") or (i == LATE_LISTING and session < "2016-03-01"):
                continue
            rows.append((f"S{i:03d}", session, unadjusted[t, i], volume[t, i], adjusted[t, i]))
    prices = pd.DataFrame(rows, columns=trial.PRICE_COLUMNS)
    benchmark = pd.DataFrame(dict(symbol="SPY", session=CAL.sessions, close_adjusted=200 * np.exp(np.cumsum(market))))
    assert len(benchmark) == n
    return dict(prices=prices, securities=_security_frame(), filings=filings.copy(), benchmark=benchmark)


def write_inputs(directory: Path, frames, payload):
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, frame in frames.items():
        path = directory / f"{name}.csv"
        path.write_text(frame.to_csv(index=False))
        files[name] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = dict(schema=trial.INPUT_SCHEMA, contract_hash=canonical(payload), quality_passed=True, files=files)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory / "manifest.json"


def pipeline(tmp_path, frames, payload=None):
    """The audit's schedule and the fit's scoring, called directly on file inputs (no ledger)."""
    payload = payload or contract()
    spec = trial.contract_spec(payload)
    reader = trial.ManifestReader(write_inputs(tmp_path / "inputs", frames, payload), payload, canonical(payload))
    panel = trial.load_dates_panel(reader, CAL, spec)
    universe = trial.build_universe(panel, spec)
    events = trial.assign_weights(trial.schedule_events(panel, universe, spec, exit_mode=spec.exit_session), len(CAL.dates), spec)
    adjusted, benchmark, reasons = trial.load_returns(reader, panel, spec)
    assert reasons == []
    alternatives = {name: trial.assign_weights(trial.schedule_events(panel, universe, spec, exit_mode=name), len(CAL.dates), spec)
                    for name in spec.alternatives}
    report, entered, _ = trial.evaluate(panel, universe, events, adjusted, benchmark, spec, alternatives=alternatives)
    return dict(report=report, entered=entered, events=events, panel=panel, universe=universe, spec=spec)


def schedule(frames, payload=None, *, exit_mode=None, tmp_path):
    payload = payload or contract()
    spec = trial.contract_spec(payload)
    reader = trial.ManifestReader(write_inputs(tmp_path, frames, payload), payload, canonical(payload))
    panel = trial.load_dates_panel(reader, CAL, spec)
    universe = trial.build_universe(panel, spec)
    return trial.schedule_events(panel, universe, spec, exit_mode=exit_mode or spec.exit_session), panel, universe


# --- contract ---------------------------------------------------------------------------------------

def test_example_contract_is_marked_not_registered_and_cannot_audit_or_fit(tmp_path):
    example = json.loads(EXAMPLE.read_text())
    assert example["status"] == "example_not_registered" and "NOT REGISTERED" in example["example_notice"]
    assert example["campaign_id"] == CAMPAIGN and example["runner"] == trial.RUNNER
    assert example["promotion_authority"] is False and example["runtime_authority"] is False
    (tmp_path / "config").mkdir()
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [CAMPAIGN], "paused_work": []}))
    validated = trial.run(tmp_path, mode="validate-contract", contract_path=EXAMPLE, output_dir=tmp_path / "artifacts/out")
    assert validated["status"] == "contract_valid" and validated["registered"] is False and validated["data_read"] is False
    assert json.loads((tmp_path / "artifacts/out/contract_validation.json").read_text())["registered"] is False
    for mode in ("support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match="not registered"):
            trial.run(tmp_path, mode=mode, contract_path=EXAMPLE, output_dir=tmp_path / "artifacts/out")
    assert not (tmp_path / f"artifacts/{CAMPAIGN}").exists()


OWNER_DECISION_FIELDS = [
    "owner_decisions.hypothesis_approved", "owner_decisions.window", "price_history_start", "scoring_start",
    "event_source.provider", "event_source.items", "exit_rule.exit_session", "exit_rule.time_stop_sessions_after_P",
    "entry.offset_sessions_before_P", "entry.execution", "exit_rule.execution", "primary_per_side_cost_bps",
    "sizing.slot_weight", "controls.deciding", "controls.second", "support_thresholds.minimum_share_within_one_session",
    "support_thresholds.maximum_acceptance_lag_share", "holdout_policy.consistency_check_adopted", "prices.return_basis",
    "reported_only.so_wang_split", "support_thresholds.minimum_eligible_events", "support_thresholds.minimum_executed_events",
    "acceptance.minimum_positive_years", "acceptance.decay_check_period",
]
AMBIGUITY_FIELDS = [
    "session_rules.decision_time_on_early_close", "session_rules.filing_visibility", "universe.missing_bar_rule",
    "event_source.forms", "event_source.dedupe_anchor", "event_source.dedupe_boundary",
    "release_session_rule.close_time_basis", "prediction_rule.fractional_median_gap", "no_entry.recent_release_basis",
    "delisting.stress_mode", "delisting.missing_bar_while_held", "sizing.same_close_exits_free_capacity",
    "controls.equal_weight_universe_month", "support_thresholds.capture_band_basis", "support_audit.universe_basis",
    "overlap_diagnostic.return_window_end", "overlap_diagnostic.unranked_entries", "overlap_diagnostic.pass_condition",
    "overlap_diagnostic.subset_weights", "overlap_diagnostic.label_rule", "reported_only.trailing_window_end", "reported_only.split_breakpoints",
    "reported_only.prior_return_sessions", "reported_only.event_abnormal_benchmark", "reported_only.cluster_quarter_of",
]


@pytest.mark.parametrize("path", OWNER_DECISION_FIELDS + AMBIGUITY_FIELDS)
def test_a_missing_owner_decision_or_ambiguity_field_is_an_error_naming_it(path):
    payload = contract()
    _delete(payload, path)
    with pytest.raises(trial.ContractFieldMissing, match=f"contract fields missing: .*{path.replace('.', '[.]')} \\("):
        trial.contract_spec(payload)


def test_every_missing_field_is_named_at_once_and_null_is_not_a_value():
    payload = contract()
    for path in ("exit_rule.exit_session", "sizing.slot_weight", "entry.offset_sessions_before_P"):
        _delete(payload, path)
    payload["exit_rule"]["time_stop_sessions_after_P"] = None
    with pytest.raises(trial.ContractFieldMissing) as caught:
        trial.contract_spec(payload)
    message = str(caught.value)
    for path, reason in (("exit_rule.exit_session", "OWNER DECISION 4"), ("sizing.slot_weight", "OWNER DECISION 8"),
                         ("entry.offset_sessions_before_P", "OWNER DECISION 6"),
                         ("exit_rule.time_stop_sessions_after_P", "OWNER DECISION 5")):
        assert path in message and reason in message
    assert trial.missing_fields(contract()) == []
    assert set(OWNER_DECISION_FIELDS + AMBIGUITY_FIELDS) <= set(trial.REQUIRED_FIELDS)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"development_end": "2026-01-05"}, "holdout"),
        ({"development_end": "2026-09-10"}, "holdout"),
        ({"promotion_authority": True}, "authority"),
        ({"runtime_authority": True}, "authority"),
        ({"runner": "ai_trading/tools/earnings_announcement_trial.py"}, "runner"),
        ({"owner_decisions__hypothesis_approved": False}, "hypothesis_approved"),
        ({"entry__execution": "next_open"}, "not implemented"),
        ({"exit_rule__exit_session": "close_of_R_plus_2"}, "not implemented"),
        ({"event_source__items": ["12"]}, "2.02"),
        ({"event_source__acceptance_time_of_day_required": False}, "time of day"),
        ({"owner_decisions__window": "B"}, "decay_check_period"),
        ({"acceptance__decay_check_period": {"start": "2016-01-01", "end": "2018-12-31"}}, "decay_check_period"),
        ({"reported_only__alternative_versions": ["close_of_R"]}, "alternative_versions"),
        ({"acceptance__positive_mean_vs_spy_at_primary": False}, "cannot be disabled"),
        ({"cost_tiers": [{"name": "primary", "per_side_bps": 2, "role": "decision"}]}, "stress tier"),
        ({"primary_per_side_cost_bps": 5}, "primary_per_side_cost_bps"),
        ({"bootstrap__replicates": 1050}, "multiple of 100"),
        ({"development_start": "2015-03-02"}, "development_start"),
        ({"versions": ["long_only", "long_short"]}, "long_only"),
        ({"run_kind": "holdout_scoring_please"}, "not implemented"),
    ],
)
def test_contract_refusals_happen_before_any_data(changes, match):
    with pytest.raises(ValueError, match=match):
        trial.contract_spec(contract(**changes))


# --- prediction and the exit rule -------------------------------------------------------------------

def _days(*isos):
    return [date.fromisoformat(d) for d in isos]


def test_prediction_uses_the_year_ago_release_inside_the_bounds_and_the_median_gap_otherwise():
    on_or_after = lambda d: CAL.sessions[CAL.on_or_after(date.fromisoformat(d))]  # noqa: E731
    history = _days("2016-01-20", "2016-04-20", "2016-07-20", "2016-10-19")
    index, method = trial.predict(history, CAL, SPEC)
    assert method == "year_ago" and CAL.sessions[index] == on_or_after("2017-01-18")  # 2016-01-20 + 364 days
    # Year-ago date only 30 days after the last release: outside 56-119, so the median gap is used.
    index, method = trial.predict(_days("2016-01-20", "2016-11-01", "2016-12-01", "2016-12-19"), CAL, SPEC)
    gaps = sorted([286, 30, 18])
    assert method == "median_gap" and CAL.sessions[index] == on_or_after((date(2016, 12, 19) + timedelta(days=gaps[1])).isoformat())
    # An even number of gaps gives a fractional median; the contract fixes the rounding.
    two = _days("2016-01-04", "2016-04-04", "2016-07-07")  # gaps 91 and 94: median 92.5
    ceil, _ = trial.predict(two, CAL, SPEC)
    floor, _ = trial.predict(two, CAL, trial.contract_spec(contract(prediction_rule__fractional_median_gap="floor")))
    assert CAL.sessions[ceil] == on_or_after("2016-10-08") and CAL.sessions[floor] == on_or_after("2016-10-07")
    assert trial.predict(_days("2016-01-04", "2016-04-04"), CAL, SPEC) == (None, "insufficient_history")


def _one_firm(tmp_path, accepted, *, period=None, payload=None, exit_mode=None):
    """Four quarterly releases build the history; the fifth acceptance is the one under test."""
    frames = inputs()
    history = ["2016-01-20T07:30:00-05:00", "2016-04-20T07:30:00-04:00", "2016-07-20T07:30:00-04:00",
               "2016-10-19T07:30:00-04:00"]
    rows = [dict(accession=f"X{k}", cik="1000", form="8-K", items="2.02", accepted_at=stamp, period_of_report=stamp[:10])
            for k, stamp in enumerate(history)]
    if accepted is not None:
        rows.append(dict(accession="X9", cik="1000", form="8-K", items="2.02", accepted_at=accepted,
                         period_of_report=period or accepted[:10]))
    frames["filings"] = pd.DataFrame(rows, columns=trial.FILING_COLUMNS)
    events, _, _ = schedule(frames, payload, exit_mode=exit_mode, tmp_path=tmp_path)
    row = events[(events.cik == "1000") & (events.release_ordinal == 4)].iloc[0]
    return row


def _at(index, clock):
    return datetime.combine(CAL.dates[index], clock, NY).isoformat()


def test_every_exit_case_follows_the_edgar_acceptance_time(tmp_path):
    base = _one_firm(tmp_path / "none", None)
    assert base.status == trial.ENTERED and base.prediction_method == "year_ago"
    p, e = int(base.predicted_index), int(base.entry_index)
    assert e == p - 6 and base.timing_class == "time_stopped" and int(base.exit_index) == p + 5
    cases = {  # acceptance -> expected exit session
        "before_open": (_at(p, time(7, 0)), p, "before_open"),
        "intraday": (_at(p, time(11, 0)), p, "intraday_before_decision"),
        "after_close_previous_evening": (_at(p - 1, time(17, 0)), p, "after_close_or_non_session_day"),
        "between_15_45_and_16_00": (_at(p, time(15, 50)), p + 1, "between_decision_and_close"),
        "early_release": (_at(e + 2, time(7, 0)), e + 2, "before_open"),
        "late_inside_time_stop": (_at(p + 4, time(12, 0)), p + 4, "intraday_before_decision"),
    }
    for label, (accepted, expected, kind) in cases.items():
        row = _one_firm(tmp_path / label, accepted)
        assert (int(row.entry_index), int(row.exit_index), row.trigger_acceptance_class) == (e, expected, kind), label
    late = _one_firm(tmp_path / "late_beyond", _at(p + 6, time(7, 0)))
    assert late.timing_class == "time_stopped" and int(late.exit_index) == p + 5
    early = _one_firm(tmp_path / "early", _at(e + 2, time(7, 0)))
    on_time = _one_firm(tmp_path / "on_time", _at(p, time(7, 0)))
    late_in = _one_firm(tmp_path / "late_in", _at(p + 4, time(7, 0)))
    assert (early.timing_class, on_time.timing_class, late_in.timing_class) == ("early", "on_time", "late")
    # A 15:50 acceptance on P has release session P but is seen only on P+1: an exit at R+1, counted.
    lagging = _one_firm(tmp_path / "lag_window", _at(p, time(15, 50)))
    assert int(lagging.trigger_release_index) == p and int(lagging.exit_index) == p + 1
    # Released before the entry decision: no entry.
    before = _one_firm(tmp_path / "before", _at(e, time(9, 0)))
    assert before.status == "already_reported_before_entry_decision"
    # R+1 version sells one session after the detection.
    plus_one = _one_firm(tmp_path / "plus_one", _at(p, time(7, 0)), exit_mode=trial.EXIT_R1)
    assert int(plus_one.exit_index) == p + 1


def test_acceptance_lag_rule_dates_the_history_release_by_its_period_of_report(tmp_path):
    frames = inputs()
    payload = contract()
    spec = trial.contract_spec(payload)
    frames["filings"] = pd.DataFrame([dict(accession="L1", cik="1000", form="8-K", items="2.02",
                                           accepted_at="2016-05-03T18:00:00-04:00", period_of_report="2016-04-28"),
                                      dict(accession="L2", cik="1000", form="8-K", items="2.02",
                                           accepted_at="2016-08-03T12:00:00-04:00", period_of_report="2016-08-03")],
                                     columns=trial.FILING_COLUMNS)
    reader = trial.ManifestReader(write_inputs(tmp_path, frames, payload), payload, canonical(payload))
    filings, counts = trial.build_filings(reader.filings(), CAL, spec)
    f = filings["1000"]
    assert CAL.sessions[f.release[0]] == "2016-04-28" and CAL.sessions[f.release[1]] == "2016-08-03"
    assert CAL.sessions[f.visible[0]] == "2016-05-04"  # the exit side still waits for the acceptance
    assert counts["acceptance_lag_filings"] == 1


def test_the_dedupe_drops_a_follow_up_filing_from_the_history_and_any_filing_in_the_hold_exits(tmp_path):
    base = _one_firm(tmp_path / "base", None)
    p, e = int(base.predicted_index), int(base.entry_index)
    history = ["2016-01-20T07:30:00-05:00", "2016-04-20T07:30:00-04:00", "2016-07-20T07:30:00-04:00",
               "2016-10-19T07:30:00-04:00"]
    rows = [dict(accession=f"X{k}", cik="1000", form="8-K", items="2.02", accepted_at=s, period_of_report=s[:10])
            for k, s in enumerate(history)]
    # 20 days after a kept release: inside the 60-day span, so not a history release, and older than 45 days at entry.
    rows.append(dict(accession="X4", cik="1000", form="8-K", items="2.02", accepted_at="2016-11-08T07:30:00-05:00",
                     period_of_report="2016-11-08"))
    # A mid-quarter Item 2.02 filing the day after entry: outside the dedupe span, and it ends the hold.
    rows.append(dict(accession="X5", cik="1000", form="8-K", items="2.02", accepted_at=_at(e + 1, time(8, 0)),
                     period_of_report=CAL.sessions[e + 1]))
    frames = inputs()
    frames["filings"] = pd.DataFrame(rows, columns=trial.FILING_COLUMNS)
    events, panel, _ = schedule(frames, tmp_path=tmp_path / "dedupe")
    f = panel.filings["1000"]
    assert len(f.accepted) == 6 and [f.accession[j] for j in f.kept] == ["X0", "X1", "X2", "X3", "X5"]
    row = events[(events.cik == "1000") & (events.release_ordinal == 4)].iloc[0]
    assert row.status == trial.ENTERED and int(row.predicted_index) == p and int(row.entry_index) == e
    assert int(row.exit_index) == e + 1 and row.trigger_accession == "X5" and row.timing_class == "early"


# --- look-ahead guards ------------------------------------------------------------------------------

def _decisions_by(events, cutoff):
    """Every decision made on or before session ``cutoff``: entries, no-entry reasons and exits."""
    known = events[(events.entry_index <= cutoff)]
    out = {}
    for row in known.itertuples():
        exit_seen = int(row.exit_index) if row.status == trial.ENTERED and int(row.exit_index) <= cutoff else None
        out[(row.cik, int(row.release_ordinal))] = (int(row.predicted_index), int(row.entry_index), row.status, exit_seen)
    return out


def test_changing_anything_after_the_decision_on_a_session_changes_no_decision_on_or_before_it(tmp_path):
    frames = inputs()
    events, _, _ = schedule(frames, tmp_path=tmp_path / "a")
    for cutoff in (400, 650):
        stamp = DECISIONS[cutoff]
        changed = inputs(effect=0.05, seed=11)
        filings = changed["filings"]
        accepted = pd.to_datetime(filings.accepted_at, utc=True)
        future = accepted > pd.Timestamp(stamp)
        filings = filings[~future | (np.arange(len(filings)) % 3 == 0)].copy()  # delete two thirds of the future
        moved = pd.to_datetime(filings.accepted_at, utc=True) > pd.Timestamp(stamp)
        filings.loc[moved, "accepted_at"] = (pd.to_datetime(filings.loc[moved, "accepted_at"], utc=True).dt.tz_convert(NY) + pd.Timedelta(days=9)).map(
            lambda t: t.isoformat())
        changed["filings"] = filings
        prices = changed["prices"]
        after = prices.session > CAL.sessions[cutoff]
        prices.loc[after, ["close_unadjusted", "volume", "close_adjusted"]] *= 1.7
        other, _, _ = schedule(changed, tmp_path=tmp_path / f"b{cutoff}")
        original = {k: v for k, v in _decisions_by(events, cutoff).items()
                    if v[2] != "prediction_known_after_entry_session"}
        perturbed = {k: v for k, v in _decisions_by(other, cutoff).items() if k in original}
        assert original and perturbed == original


def test_moving_or_deleting_a_release_accepted_after_the_entry_decision_changes_no_entry(tmp_path):
    frames = inputs()
    events, panel, _ = schedule(frames, tmp_path=tmp_path / "a")
    entered = events[(events.status == trial.ENTERED) & (events.detection_index >= 0)]
    target = entered.iloc[len(entered) // 2]
    for action in ("delete", "move"):
        changed = inputs()
        filings = changed["filings"]
        hit = filings.accession == target.trigger_accession
        if action == "delete":
            filings = filings[~hit]
        else:
            filings.loc[hit, "accepted_at"] = (pd.to_datetime(filings.loc[hit, "accepted_at"], utc=True).dt.tz_convert(NY) + pd.Timedelta(days=2)).map(
                lambda t: t.isoformat())
        changed["filings"] = filings
        other, _, _ = schedule(changed, tmp_path=tmp_path / action)
        row = other[(other.cik == target.cik) & (other.release_ordinal == target.release_ordinal)].iloc[0]
        assert (int(row.predicted_index), int(row.entry_index), row.status) == (
            int(target.predicted_index), int(target.entry_index), trial.ENTERED)
        earlier = events[events.entry_index <= target.entry_index]
        assert _decisions_by(other, int(target.entry_index)) == _decisions_by(earlier, int(target.entry_index))


def test_an_acceptance_at_15_44_exits_that_close_and_at_15_46_the_next_one(tmp_path):
    frames = inputs()
    events, _, _ = schedule(frames, tmp_path=tmp_path / "a")
    entered = events[(events.status == trial.ENTERED) & (events.timing_class == "on_time")]
    target = next(r for r in entered.itertuples() if CAL.closes[int(r.detection_index)].hour == 16
                  and CAL.closes[int(r.detection_index) + 1].hour == 16)
    session = int(target.detection_index)
    results = {}
    for clock in (time(15, 44), time(15, 46)):
        changed = inputs()
        hit = changed["filings"].accession == target.trigger_accession
        changed["filings"].loc[hit, "accepted_at"] = _at(session, clock)
        changed["filings"].loc[hit, "period_of_report"] = CAL.sessions[session]
        other, _, _ = schedule(changed, tmp_path=tmp_path / clock.strftime("%H%M"))
        row = other[(other.cik == target.cik) & (other.release_ordinal == target.release_ordinal)].iloc[0]
        results[clock] = int(row.exit_index)
        assert _decisions_by(other, session - 1) == _decisions_by(events, session - 1)
    assert results == {time(15, 44): session, time(15, 46): session + 1}


def test_a_filing_accepted_exactly_at_the_decision_time_follows_the_visibility_rule(tmp_path):
    accepted = DECISIONS[300]
    frames = inputs()
    frames["filings"] = pd.DataFrame([dict(accession="E1", cik="1000", form="8-K", items="2.02",
                                           accepted_at=accepted.isoformat(), period_of_report=CAL.sessions[300])],
                                     columns=trial.FILING_COLUMNS)
    for rule, expected in (("accepted_at_or_before_decision_time", 300), ("accepted_strictly_before_decision_time", 301)):
        payload = contract(session_rules__filing_visibility=rule)
        reader = trial.ManifestReader(write_inputs(tmp_path / rule, frames, payload), payload, canonical(payload))
        filings, _ = trial.build_filings(reader.filings(), CAL, trial.contract_spec(payload))
        assert int(filings["1000"].visible[0]) == expected


# --- universe, sizing, costs and delisting ----------------------------------------------------------

def test_universe_is_ranked_on_prior_sessions_and_excludes_ineligible_names(tmp_path):
    events, panel, universe = schedule(inputs(), tmp_path=tmp_path)
    index = {s: i for i, s in enumerate(panel.securities)}
    starts = trial.month_starts(CAL)
    for month, members in universe.items():
        names = {panel.securities[m] for m in members}
        assert f"S{ETF:03d}" not in names and f"S{LOW_PRICE:03d}" not in names
        if month > "2017-07":
            assert f"S{DELISTED:03d}" not in names
        if month <= "2016-05":
            assert f"S{LATE_LISTING:03d}" not in names
        assert len(names) <= 40
        if starts[month] < 64:
            assert not names
    assert any(index[f"S{LATE_LISTING:03d}"] in m for month, m in universe.items() if month >= "2016-07")
    statuses = set(events.status)
    assert {"cik_ambiguous", "reported_within_recent_days", "entry_before_scoring_start", "not_in_universe"} & statuses
    assert (events[events.cik == str(1000 + SHARED_A)].status.isin(["cik_ambiguous", "entry_before_scoring_start",
                                                                     "insufficient_history", "time_stop_after_development_end",
                                                                     "prediction_known_after_entry_session",
                                                                     "prediction_beyond_development_end",
                                                                     "already_reported_before_entry_decision"])).all()
    entered = events[events.status == trial.ENTERED]
    assert len(entered) and (entered.entry_session >= SPEC.scoring_start).all()


def test_cap_scaling_shares_the_shortfall_equally_across_the_session_entries():
    spec = trial.contract_spec(contract(sizing__slot_weight=0.4))
    events = pd.DataFrame(dict(status=[trial.ENTERED] * 4, entry_index=[10, 10, 11, 11], effective_exit_index=[15, 15, 16, 12]))
    weighted = trial.assign_weights(events, 30, spec)
    assert weighted.weight.tolist() == pytest.approx([0.4, 0.4, 0.1, 0.1]) and weighted.cap_scaled.tolist() == [False, False, True, True]
    spec_hold = trial.contract_spec(contract(sizing__slot_weight=0.5, sizing__same_close_exits_free_capacity=False))
    events = pd.DataFrame(dict(status=[trial.ENTERED] * 3, entry_index=[10, 10, 15], effective_exit_index=[15, 15, 20]))
    assert trial.assign_weights(events, 30, spec_hold).weight.tolist() == [0.5, 0.5, 0.0]
    free = trial.contract_spec(contract(sizing__slot_weight=0.5))
    assert trial.assign_weights(events, 30, free).weight.tolist() == [0.5, 0.5, 0.5]


def test_costs_hit_both_legs_and_the_delisting_stress_replaces_the_final_return():
    spec = SPEC
    adjusted = np.full((8, 1), np.nan)
    adjusted[:6, 0] = [10, 10, 11, 12, 12.6, 12.6]  # data end after session 5
    events = pd.DataFrame(dict(status=[trial.ENTERED], security_index=[0], entry_index=[1], exit_index=[7],
                               effective_exit_index=[5], weight=[0.5], delisted=[True]))
    series, per_event = trial.build_series(events, adjusted, 8, spec)
    assert np.allclose(series.gross[2:6], 0.5 * np.array([0.1, 1 / 11, 0.05, 0.0]))
    assert series.entry_weight[2] == 0.5 and series.exit_weight[5] == 0.5 and series.exposure[2:6].tolist() == [0.5] * 4
    net = series.net(2.0)
    assert np.isclose(net[2], 0.5 * 0.1 - 0.5 * 2e-4) and np.isclose(net[5], -0.5 * 2e-4)
    stressed = series.net(2.0, stressed=True)
    assert np.isclose(stressed[5], 0.5 * -0.3 - 0.5 * 2e-4)
    assert np.isclose(per_event.event_gross.iloc[0], 0.26)


# --- decisions on synthetic data --------------------------------------------------------------------

def test_a_planted_release_effect_is_detected_and_passes(tmp_path):
    result = pipeline(tmp_path, inputs(effect=0.02))
    report = result["report"]
    assert report["criteria"] and all(report["criteria"].values()), report["criteria"]
    assert report["decision"] == "eligible_for_untouched_test_planning" and report["labels"] == []
    assert report["lower_bounds"]["vs_equal_weight_bps"] > 0
    decomposition = report["reported_only"]["decomposition_bps"]
    assert decomposition["exit_session_part"] > 100 > abs(decomposition["pre_release_part"])
    assert not report["reported_only"]["event_level_abnormal_vs_non_announcers"]["disagrees_with_bootstrap"]
    assert set(report["reported_only"]["so_wang_prior_return_quintile"]) <= {"1", "2", "3", "4", "5", "unavailable"}
    assert set(report["reported_only"]["alternative_versions"]) == set(SPEC.alternatives)
    assert report["reported_only"]["market_cap_tercile"] == "unavailable_no_market_cap_input"


def test_no_effect_fails(tmp_path):
    report = pipeline(tmp_path, inputs(effect=0.0))["report"]
    assert report["decision"] == "retired" and report["criteria"]["adequate_support"] is True
    assert report["criteria"]["positive_lower_bound_vs_equal_weight_at_primary"] is False
    assert report["labels"] == []  # the overlap label marks a result it sank, not one that failed anyway
    assert abs(report["gross_per_session_bps"]) < 3


def test_an_effect_only_in_the_reversal_basket_is_sunk_by_the_out_of_basket_pass_condition(tmp_path):
    null = pipeline(tmp_path / "null", inputs())
    entered = null["entered"]
    rng = np.random.default_rng(5)
    chosen = entered[rng.random(len(entered)) < 0.4]
    extra = np.zeros((len(CAL.dates), N_SECURITIES))
    for row in chosen.itertuples():
        sec, e, x = int(row.security_id[1:]), int(row.entry_index), int(row.exit_index)
        extra[e - 4:e + 1, sec] += np.log(0.98)  # a five-session loser into the entry close ...
        extra[e + 1:x + 1, sec] += np.log(1.10) / (x - e)  # ... that recovers through the hold
    result = pipeline(tmp_path / "planted", inputs(extra=extra))
    report = result["report"]
    criteria = report["criteria"]
    overlap = report["overlap_diagnostic"]
    assert overlap["in_basket_share"] > 2 * overlap["chance_share"] and overlap["notice"] is True
    assert "exceeds" in report["summary"][0]
    assert criteria.pop("overlap_out_of_basket_meets_primary_criterion") is False
    assert all(criteria.values()), criteria
    assert report["decision"] == "retired" and report["labels"] == ["overlaps_consumed_reversal"]
    assert overlap["mean_net_in_basket_bps"] > overlap["mean_net_out_of_basket_bps"]


# --- orchestration: refusals, run-once and determinism ----------------------------------------------

def _register(root: Path, payload=None, frames=None, paused=("unregistered_search", "holdout_evaluation")):
    payload = payload or contract()
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config/trial.json").write_text(json.dumps(payload))
    (root / "config/research_reset.json").write_text(json.dumps({"enabled": True, "registered_trials": [CAMPAIGN],
                                                                 "paused_work": list(paused)}))
    state_path = root / f"artifacts/{CAMPAIGN}/campaign_state.json"
    trial.register_campaign(state_path, payload)
    manifest = write_inputs(root / "inputs", frames or inputs(), payload)
    return state_path, manifest


def _run(root, mode, manifest, out=None, contract_path="config/trial.json"):
    return trial.run(root, mode=mode, contract_path=Path(contract_path), output_dir=out or root / "artifacts/out",
                     data_manifest=manifest)


def test_the_stages_claim_exactly_once_and_never_silently(tmp_path, monkeypatch):
    state_path, manifest = _register(tmp_path)
    original = trial.ManifestReader.adjusted_closes
    monkeypatch.setattr(trial.ManifestReader, "adjusted_closes", lambda self: pytest.fail("returns read by the audit"))
    audit = _run(tmp_path, "support-audit", manifest)
    assert audit["status"] == trial.SUPPORT_OK, audit["blocking_reasons"]
    assert audit["adjusted_prices_read"] is False and audit["trial_claimed"] is False and audit["returns_computed"] is False
    assert json.loads(state_path.read_text())["trials"] == []
    monkeypatch.setattr(trial.ManifestReader, "adjusted_closes", original)
    preflight = _run(tmp_path, "preflight", manifest)
    assert preflight["status"] == "preflight_passed" and preflight["trial_claimed"] is False
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out/report.json").exists()

    report = _run(tmp_path, "fit", manifest)
    assert report["decision"] in {"retired", "eligible_for_untouched_test_planning", "inconclusive_budget_consumed"}
    assert report["holdout_evaluated"] is False and report["orders_sent"] == 0 and report["promotion_authority"] is False
    trials = json.loads(state_path.read_text())["trials"]
    assert len(trials) == 1 and trials[0]["status"] == report["decision"]
    report_path = tmp_path / "artifacts/out/report.json"
    assert trials[0]["report_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    for name, sha in report["output_sha256"].items():
        assert hashlib.sha256((tmp_path / "artifacts/out" / name).read_bytes()).hexdigest() == sha

    # A second fit, or any stage, never re-reads data or re-scores once the trial is claimed, whatever the output dir.
    monkeypatch.setattr(trial, "ManifestReader", lambda *a: pytest.fail("data read"))
    monkeypatch.setattr(trial, "evaluate", lambda *a, **k: pytest.fail("re-evaluated"))
    for mode in ("fit", "preflight", "support-audit"):
        assert _run(tmp_path, mode, manifest, out=tmp_path / "artifacts/elsewhere")["status"] == "budget_already_claimed"
    assert len(json.loads(state_path.read_text())["trials"]) == 1


def test_a_crash_after_the_claim_consumes_the_budget(tmp_path, monkeypatch):
    state_path, manifest = _register(tmp_path)

    def crash(*args, **kwargs):
        raise RuntimeError("scoring crashed")

    monkeypatch.setattr(trial, "evaluate", crash)
    with pytest.raises(RuntimeError):
        _run(tmp_path, "fit", manifest)
    assert [t["status"] for t in json.loads(state_path.read_text())["trials"]] == ["claimed"]
    assert _run(tmp_path, "fit", manifest)["status"] == "budget_already_claimed"


def test_fail_closed_without_registration_reset_entry_or_original_ledger(tmp_path):
    state_path, manifest = _register(tmp_path)
    (tmp_path / "config/draft.json").write_text(json.dumps(contract(status="draft_not_registered")))
    with pytest.raises(ValueError, match="not registered"):
        _run(tmp_path, "fit", manifest, contract_path="config/draft.json")
    reset = json.loads((tmp_path / "config/research_reset.json").read_text())
    (tmp_path / "config/research_reset.json").write_text(json.dumps(reset | {"registered_trials": []}))
    with pytest.raises(ValueError, match="registered_trials"):
        _run(tmp_path, "fit", manifest)
    (tmp_path / "config/research_reset.json").write_text(json.dumps(reset))
    (tmp_path / "config/trial.json").write_text(json.dumps(contract(sizing__slot_weight=0.02)))
    with pytest.raises(ValueError, match="immutable"):
        _run(tmp_path, "fit", manifest)
    (tmp_path / "config/trial.json").write_text(json.dumps(contract()))
    state_path.unlink()
    with pytest.raises(ValueError, match="registration is required"):
        _run(tmp_path, "fit", manifest)
    assert not (tmp_path / "artifacts/out").exists()


def test_a_manifest_for_another_contract_or_a_changed_file_is_refused(tmp_path):
    state_path, manifest = _register(tmp_path)
    data = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(data | {"contract_hash": "0" * 64}))
    with pytest.raises(ValueError, match="does not belong"):
        _run(tmp_path, "support-audit", manifest)
    manifest.write_text(json.dumps(data))
    prices = tmp_path / "inputs/prices.csv"
    prices.write_text(prices.read_text().replace("S001,", "S002,", 1))
    with pytest.raises(ValueError, match="source changed"):
        _run(tmp_path, "support-audit", manifest)
    assert json.loads(state_path.read_text())["trials"] == []


@pytest.mark.parametrize(
    ("frame", "row"),
    [
        ("prices", ("S001", "2026-09-10", 50.0, 1e6, 50.0)),
        ("prices", ("S001", "2026-01-02", 50.0, 1e6, 50.0)),
        ("prices", ("S001", "2014-12-31", 50.0, 1e6, 50.0)),
        ("benchmark", ("SPY", "2026-10-01", 300.0)),
        ("filings", ("H1", "1001", "8-K", "2.02", "2026-10-28T07:30:00-04:00", "2026-10-28")),
        ("filings", ("H2", "1001", "8-K", "2.02", "2026-01-05T07:30:00-05:00", "2026-01-05")),
        ("securities", ("S099", "T099", "1099", "Domestic Common Stock", "NYSE", "sector1", "2026-09-15", "")),
    ],
)
def test_holdout_and_2026_rows_are_refused_at_every_stage(tmp_path, frame, row):
    frames = inputs()
    frames[frame] = pd.concat([frames[frame], pd.DataFrame([row], columns=frames[frame].columns)], ignore_index=True)
    state_path, manifest = _register(tmp_path, frames=frames)
    for mode in ("support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match="outside development window"):
            _run(tmp_path, mode, manifest)
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out").exists()


def test_a_holdout_scoring_run_is_refused_before_any_read(tmp_path, monkeypatch):
    payload = contract(run_kind=trial.HOLDOUT_RUN)
    state_path, manifest = _register(tmp_path, payload=payload)
    monkeypatch.setattr(trial, "ManifestReader", lambda *a: pytest.fail("data read"))
    for mode in ("validate-contract", "support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match="pauses holdout_evaluation"):
            _run(tmp_path, mode, manifest)
    # Even where a policy no longer paused it, this runner has no holdout path.
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [CAMPAIGN], "paused_work": []}))
    with pytest.raises(ValueError, match="not implemented"):
        _run(tmp_path, "fit", manifest)
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out").exists()
    repository_policy = json.loads((Path(__file__).resolve().parents[2] / "config/research_reset.json").read_text())
    assert "holdout_evaluation" in repository_policy["paused_work"]


def test_inputs_without_a_time_of_day_or_utc_offset_are_refused(tmp_path):
    frames = inputs()
    frames["filings"]["accepted_at"] = frames["filings"].accepted_at.str[:10] + "T00:00:00-05:00"
    _, manifest = _register(tmp_path / "a", frames=frames)
    with pytest.raises(ValueError, match="no time of day"):
        _run(tmp_path / "a", "support-audit", manifest)
    frames = inputs()
    frames["filings"]["accepted_at"] = frames["filings"].accepted_at.str[:19]
    _, manifest = _register(tmp_path / "b", frames=frames)
    with pytest.raises(ValueError, match="UTC offset"):
        _run(tmp_path / "b", "support-audit", manifest)


def test_an_invalid_price_blocks_the_preflight_without_a_claim(tmp_path):
    frames = inputs()
    frames["prices"].loc[100, "close_adjusted"] = -1.0
    state_path, manifest = _register(tmp_path, frames=frames)
    preflight = _run(tmp_path, "preflight", manifest)
    assert preflight["status"] == "blocked_price_validated_support" and preflight["reasons"] == ["invalid_price_rows:1"]
    assert _run(tmp_path, "fit", manifest)["status"] == "blocked_price_validated_support"
    assert json.loads(state_path.read_text())["trials"] == []


def test_inadequate_support_blocks_before_the_claim(tmp_path):
    payload = contract(support_thresholds__minimum_eligible_events=100_000)
    state_path, manifest = _register(tmp_path, payload=payload)
    result = _run(tmp_path, "fit", manifest)
    assert result["status"] == "blocked_sampling_support" and "eligible_events_below_minimum" in result["reasons"]
    assert json.loads(state_path.read_text())["trials"] == []


def test_the_same_inputs_and_seed_give_the_same_artifact_hashes(tmp_path):
    hashes = []
    for name in ("first", "second"):
        root = tmp_path / name
        _, manifest = _register(root, frames=inputs(effect=0.01))
        report = _run(root, "fit", manifest)
        hashes.append((hashlib.sha256((root / "artifacts/out/report.json").read_bytes()).hexdigest(), report["output_sha256"]))
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize("where", ["/var/lib/ai-trading-bot/research", "REPO/config/out"])
def test_output_directories_that_could_touch_the_running_bot_or_git_are_refused(tmp_path, where):
    state_path, manifest = _register(tmp_path)
    out = Path(where.replace("REPO", str(tmp_path)))
    with pytest.raises(ValueError, match="output directory"):
        _run(tmp_path, "support-audit", manifest, out=out)


def test_cli_validates_the_example_contract(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [], "paused_work": []}))
    code = trial.main(["--repository-root", str(tmp_path), "--contract", str(EXAMPLE), "--output-dir",
                       str(tmp_path / "artifacts/v"), "--validate-contract"])
    assert code == 0 and (tmp_path / "artifacts/v/contract_validation.json").is_file()
    assert copy.deepcopy(json.loads(EXAMPLE.read_text()))["status"] == "example_not_registered"


def test_the_other_readings_of_the_reported_only_rules_run_and_the_label_rule_is_explicit(tmp_path):
    payload = contract(reported_only__split_breakpoints="universe_cross_section_on_entry_session",
                       reported_only__event_abnormal_benchmark="universe_members_without_release_within_window",
                       overlap_diagnostic__label_rule="whenever_out_of_basket_fails",
                       controls__equal_weight_universe_month="month_of_interval_end_session")
    report = pipeline(tmp_path, inputs(), payload)["report"]
    assert report["decision"] == "retired" and report["labels"] == ["overlaps_consumed_reversal"]
    reported = report["reported_only"]
    assert set(reported["volatility_tercile"]) <= {"1", "2", "3", "unavailable"} and len(reported["volatility_tercile"]) >= 3
    assert reported["event_level_abnormal_vs_non_announcers"]["benchmark"] == "universe_members_without_release_within_window"


def test_market_caps_feed_the_audit_overlap_and_the_reported_tercile(tmp_path):
    frames = inputs()
    prices = frames["prices"]
    frames["market_caps"] = pd.DataFrame(dict(security_id=prices.security_id, session=prices.session,
                                              market_cap=prices.close_unadjusted * 1e6))
    state_path, manifest = _register(tmp_path, frames=frames)
    audit = _run(tmp_path, "support-audit", manifest)
    assert 0 < audit["market_cap_top_overlap"] <= 1
    report = _run(tmp_path, "fit", manifest)
    assert set(report["reported_only"]["market_cap_tercile"]) <= {"1", "2", "3", "unavailable"}
    assert len(json.loads(state_path.read_text())["trials"]) == 1
