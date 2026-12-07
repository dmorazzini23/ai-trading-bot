"""Synthetic-data tests for the earnings pre-announcement trial runner; no market, vendor or EDGAR data is read."""
from __future__ import annotations

import dataclasses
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

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = Path(__file__).resolve().parents[1] / "fixtures/earnings_preannouncement_trial/example_contract.json"
CAMPAIGN = "earnings_preannouncement_trial_example"
POLICY_HOLDOUT = trial.policy_holdout(REPO)  # read from the repository's config/research_reset.json, never hard-coded
NY = trial.NEW_YORK
N_SECURITIES = 50
ETF, LOW_PRICE, DELISTED, LATE_LISTING, SHARED_A, SHARED_B = 49, 45, 46, 44, 47, 48
RENAMED, NYSE_AMERICAN = 7, 9  # a ticker change gives the master a dated history; every listed exchange is present
REAL_ROOT_CHECK = trial.require_repository_root


@pytest.fixture(autouse=True)
def _temporary_repository_roots(monkeypatch):
    """The stages run against temporary roots here; the real root check is tested on its own below."""
    monkeypatch.setattr(trial, "require_repository_root", lambda root: Path(root).resolve())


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


DRAFT = REPO / "docs/drafts/EARNINGS_ANNOUNCEMENT_TRIAL_CONTRACT_DRAFT.json"
# The owner-approved contract (decision sheet sections 1 and 2, and section 3 as settled on December 5, as the JSON
# draft holds them) differs from the draft only here: each open item gets a test stand-in, none a choice; the dates
# move to the synthetic panel's window; the synthetic panel's filing-hour mix, its NYSE American label (the vendor
# writes NYSEMKT) and its single common-stock category (it has no primary-class label) get stand-ins; and the synthetic
# EDGAR files are bounded by date. Every other approved rule and reading is used exactly as written
# (test_the_approved_terms_differ_from_the_draft_only...).
APPROVED_STAND_INS = {
    "status": "registered", "campaign_id": CAMPAIGN, "development_start": "2015-01-02", "price_history_start": "2015-01-02",
    "release_history_start": "2015-01-02", "scoring_start": "2015-10-01", "development_end": "2018-12-31",
    "universe.exchanges": ["NYSE", "NASDAQ", "NYSE American"],
    "universe.categories": ["Domestic Common Stock"],
    "securities_master.basis": "point_in_time_history",  # the synthetic master is a dated history (a renamed ticker)
    "support_thresholds.acceptance_hours.minimum_share_in_expected_window": 0.1,
    "support_thresholds.acceptance_hours.maximum_share_in_implausible_window": 0.5,
    "input_readings.edgar_acceptance_time_basis": "utc_instant",
    "input_readings.edgar_rows_after_development_end": "refuse",
}


def approved_contract():
    payload = json.loads(DRAFT.read_text())
    payload.pop("draft_notice")
    for path, value in APPROVED_STAND_INS.items():
        _set(payload, path, value)
    return payload


TERMS = {"example": contract, "approved": approved_contract}
SPEC = trial.contract_spec(contract())
CAL = trial.session_calendar(contract())
DECISIONS = CAL.decisions(15)


# --- synthetic inputs -------------------------------------------------------------------------------

def _security_frame():
    rows = []
    for i in range(N_SECURITIES):
        rows.append(dict(security_id=f"S{i:03d}", ticker=f"T{i:03d}", cik=f"{1000 + (SHARED_A if i == SHARED_B else i):010d}",
                         category="ETF" if i == ETF else "Domestic Common Stock",
                         exchange="NYSE American" if i == NYSE_AMERICAN else ("NYSE", "NASDAQ")[i % 2],
                         sector="" if i == 3 else f"sector{i % 5}", valid_from="2010-01-04",
                         valid_to="2017-06-30" if i == DELISTED else "2016-12-30" if i == RENAMED else ""))
        if i == RENAMED:
            rows.append(dict(rows[-1], ticker=f"T{i:03d}R", valid_from="2017-01-03", valid_to=""))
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
            hour = (time(7, 30), time(12, 0), time(16, 30))[int(rng.choice(3, p=[0.45, 0.1, 0.45]))]
            accepted = datetime.combine(day, hour, NY)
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
        index = bisect_left(DECISIONS, datetime.fromisoformat(row.accepted_at))
        if index < len(DECISIONS):
            out.append((index, int(row.cik) - 1000))
    return out


@cache
def _base(seed=11):
    rng = np.random.default_rng(seed)
    n = len(CAL.dates)
    market = rng.normal(0.0003, 0.008, n)
    idio = rng.normal(0.0, 0.012, (n, N_SECURITIES))
    volume = np.exp(rng.normal(13.0, 0.6, N_SECURITIES) + rng.normal(0, 0.3, (n, N_SECURITIES)))
    return market, market[:, None] + idio, volume


def inputs(*, effect=0.0, extra=None, seed=11):
    """Synthetic frames. ``effect`` is added to the log return on each release's detection session;
    ``extra`` is an additional log-return matrix. Neither reaches the as-traded close or volume, so the
    universe and the whole schedule are identical across scenarios."""
    market, logret, volume = _base(seed)
    added = np.zeros_like(logret)
    filings = _filings()
    for index, sec in detection_sessions(filings):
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
    return dict(prices=prices, securities=_security_frame(), filings=filings.copy(), benchmark=benchmark)


DECLARATIONS = dict(  # what the synthetic provenance declares, as the audit and report record it
    benchmark=dict(symbol="SPY", close_adjusted="total_return_adjusted_close"),
    filings=dict(accepted_at_basis="utc_instant", event_provider="sec_edgar"),
    prices=dict(close_unadjusted="as_traded", volume_unadjusted="as_traded", close_adjusted="total_return_adjusted_close"),
    securities=dict(securities_master_basis="point_in_time_history"))


def write_inputs(directory: Path, frames, payload):
    """The frames as files with a manifest and a synthetic provenance record (accepted only with synthetic_inputs)."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, frame in frames.items():
        files[name] = directory / f"{name}.csv"
        files[name].write_text(frame.to_csv(index=False))
    return trial._manifest_for(directory, files, payload, trial.contract_spec(payload))


def reader_for(directory, frames, payload=None):
    payload = payload or contract()
    spec = trial.contract_spec(payload)
    return trial.ManifestReader(write_inputs(directory, frames, payload), payload, canonical(payload), spec,
                                holdout=POLICY_HOLDOUT, synthetic_inputs=True), spec


def panel_and_universe(directory, frames, payload=None):
    reader, spec = reader_for(directory, frames, payload)
    panel = trial.load_dates_panel(reader, CAL, spec)
    universe = trial.build_universe(panel, spec)
    return reader, spec, trial.release_universe_inputs(panel), universe


def pipeline(tmp_path, frames, payload=None):
    """The audit's schedule and the fit's scoring, called directly on file inputs (no ledger)."""
    reader, spec, panel, universe = panel_and_universe(tmp_path / "inputs", frames, payload)
    events = trial.schedule_events(panel, universe, spec, exit_mode=spec.exit_session)
    adjusted, benchmark, reasons = trial.load_returns(reader, panel, spec)
    assert reasons == []
    alternatives = {name: trial.schedule_events(panel, universe, spec, exit_mode=name) for name in spec.alternatives}
    report, executed, sessions = trial.evaluate(panel, universe, events, adjusted, benchmark, spec, alternatives=alternatives)
    return dict(report=report, executed=executed, sessions=sessions, events=events, panel=panel, universe=universe,
                spec=spec, adjusted=adjusted)


def schedule(frames, payload=None, *, exit_mode=None, tmp_path):
    _, spec, panel, universe = panel_and_universe(tmp_path, frames, payload)
    return trial.schedule_events(panel, universe, spec, exit_mode=exit_mode or spec.exit_session), panel, universe


# --- contract ---------------------------------------------------------------------------------------

def test_example_contract_is_marked_not_registered_and_cannot_audit_or_fit(tmp_path):
    example = json.loads(EXAMPLE.read_text())
    assert example["status"] == "example_not_registered" and "NOT REGISTERED" in example["example_notice"]
    assert example["campaign_id"] == CAMPAIGN and example["runner"] == trial.RUNNER
    assert example["promotion_authority"] is False and example["runtime_authority"] is False
    (tmp_path / "config").mkdir()
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [CAMPAIGN], "paused_work": [],
                                                                     "holdout_start": POLICY_HOLDOUT[0],
                                                                     "holdout_end": POLICY_HOLDOUT[1]}))
    validated = trial.run(tmp_path, mode="validate-contract", contract_path=EXAMPLE, output_dir=tmp_path / "artifacts/out")
    assert validated["status"] == "contract_valid" and validated["registered"] is False and validated["data_read"] is False
    artifact = json.loads((tmp_path / "artifacts/out/contract_validation.json").read_text())
    assert artifact["registered"] is False
    assert "recorded only" in artifact["recorded_only_fields"]["holdout_policy.consistency_check_adopted"]
    for mode in ("support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match="not registered"):
            trial.run(tmp_path, mode=mode, contract_path=EXAMPLE, output_dir=tmp_path / "artifacts/out")
    assert not (tmp_path / f"artifacts/{CAMPAIGN}").exists()


@pytest.mark.parametrize("path", [p for p in trial.FIELDS if p not in ("status",)])
def test_every_field_is_required_and_a_missing_one_is_named_with_its_decision(path):
    payload = contract()
    _delete(payload, path)
    code = trial.FIELDS[path][0]
    with pytest.raises(trial.ContractFieldMissing, match=f"{path.replace('.', '[.]')} \\({code}: "):
        trial.contract_spec(payload)


def test_every_missing_field_is_named_at_once_and_null_is_not_a_value():
    payload = contract()
    for path in ("exit_rule.exit_session", "sizing.slot_weight", "entry.offset_sessions_before_P"):
        _delete(payload, path)
    payload["exit_rule"]["time_stop_sessions_after_P"] = None
    with pytest.raises(trial.ContractFieldMissing) as caught:
        trial.contract_spec(payload)
    message = str(caught.value)
    for path, code in (("exit_rule.exit_session", "OD4"), ("sizing.slot_weight", "OD8"),
                       ("entry.offset_sessions_before_P", "OD6"), ("exit_rule.time_stop_sessions_after_P", "OD5")):
        assert f"{path} ({code}:" in message
    assert trial.missing_fields(contract()) == []
    assert set(trial.CHOICES) <= set(trial.FIELDS)
    hours = contract()
    del hours["support_thresholds"]["acceptance_hours"]["minimum_share_in_expected_window"]
    with pytest.raises(trial.ContractFieldMissing, match="acceptance_hours.minimum_share_in_expected_window"):
        trial.contract_spec(hours)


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
        ({"universe__tie_break": "ticker"}, "not implemented"),
        ({"costs__entry_cost_interval": "entry_session_interval"}, "not implemented"),
        ({"event_source__items": ["12"]}, "2.02"),
        ({"event_source__provider": "sharadar_events"}, "not implemented"),  # date only: no time of day for the exit
        ({"event_source__acceptance_time_of_day_required": False}, "time of day"),
        ({"event_source__plausible_acceptance_window_new_york": {"start": "22:00", "end": "06:00"}}, "start before"),
        ({"event_source__plausible_acceptance_window_new_york": {"start": "6am", "end": "22:00"}}, "HH:MM"),
        ({"owner_decisions__window": "B"}, "decay_check_period"),
        ({"acceptance__decay_check_period": {"start": "2016-01-01", "end": "2018-12-31"}}, "decay_check_period"),
        ({"reported_only__alternative_versions": ["close_of_R"]}, "alternative_versions"),
        ({"acceptance__positive_mean_vs_spy_at_primary": False}, "cannot be disabled"),
        ({"cost_tiers": [{"name": "primary", "per_side_bps": 2, "role": "decision"}]}, "stress tier"),
        ({"primary_per_side_cost_bps": 5}, "primary_per_side_cost_bps"),
        ({"bootstrap__replicates": 1050}, "multiple of 100"),
        ({"bootstrap__quantile_method": "inverted_cdf_guess"}, "not implemented"),
        ({"development_start": "2015-03-02"}, "development_start"),
        ({"versions": ["long_only", "long_short"]}, "long_only"),
        ({"overlap_diagnostic__second_variant_universe_size": 8}, "exceed the basket"),
        ({"run_kind": "holdout_scoring_please"}, "not implemented"),
    ],
)
def test_contract_refusals_happen_before_any_data(changes, match):
    with pytest.raises(ValueError, match=match):
        trial.contract_spec(contract(**changes))


# --- prediction, release sessions and the exit rule -------------------------------------------------

def _days(*isos):
    return [date.fromisoformat(d) for d in isos]


def _on_or_after(day):
    return CAL.sessions[CAL.on_or_after(date.fromisoformat(day))]


def test_prediction_uses_the_year_ago_release_inside_the_bounds_and_the_median_gap_otherwise():
    history = _days("2016-01-20", "2016-04-20", "2016-07-20", "2016-10-19")
    index, method = trial.predict(history, CAL, SPEC)
    assert method == "year_ago" and CAL.sessions[index] == _on_or_after("2017-01-18")  # 2016-01-20 + 364 days
    index, method = trial.predict(_days("2016-01-20", "2016-11-01", "2016-12-01", "2016-12-19"), CAL, SPEC)
    assert method == "median_gap" and CAL.sessions[index] == _on_or_after((date(2016, 12, 19) + timedelta(days=30)).isoformat())
    two = _days("2016-01-04", "2016-04-04", "2016-07-07")  # gaps 91 and 94: median 92.5
    ceil, _ = trial.predict(two, CAL, SPEC)
    floor, _ = trial.predict(two, CAL, trial.contract_spec(contract(prediction_rule__fractional_median_gap="floor")))
    assert CAL.sessions[ceil] == _on_or_after("2016-10-08") and CAL.sessions[floor] == _on_or_after("2016-10-07")
    assert trial.predict(_days("2016-01-04", "2016-04-04"), CAL, SPEC) == (None, "insufficient_history")


HISTORY = ["2016-01-20T07:30:00-05:00", "2016-04-20T07:30:00-04:00", "2016-07-20T07:30:00-04:00",
           "2016-10-19T07:30:00-04:00"]


def _filing(accession, accepted, period=None, cik="1000", items="2.02"):
    return dict(accession=accession, cik=cik, form="8-K", items=items, accepted_at=accepted, period_of_report=period or accepted[:10])


def _one_firm(tmp_path, *extra_rows, payload=None, exit_mode=None, ordinal=4, history=HISTORY):
    """Quarterly releases build the history; ``extra_rows`` are the filings under test."""
    frames = inputs()
    rows = [_filing(f"X{k}", stamp) for k, stamp in enumerate(history)] + list(extra_rows)
    frames["filings"] = pd.DataFrame(rows, columns=trial.FILING_COLUMNS)
    events, panel, _ = schedule(frames, payload, exit_mode=exit_mode, tmp_path=tmp_path)
    return events[(events.cik == "1000") & (events.release_ordinal == ordinal)].iloc[0], panel


def _at(index, clock):
    return datetime.combine(CAL.dates[index], clock, NY).isoformat()


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_every_exit_case_follows_the_edgar_acceptance_time(tmp_path, terms):
    payload = TERMS[terms]()
    base, _ = _one_firm(tmp_path / "none", payload=payload)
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
        row, _ = _one_firm(tmp_path / label, _filing("X9", accepted), payload=payload)
        assert (int(row.entry_index), int(row.exit_index), row.trigger_acceptance_class) == (e, expected, kind), label
    late, _ = _one_firm(tmp_path / "late_beyond", _filing("X9", _at(p + 6, time(7, 0))), payload=payload)
    assert late.timing_class == "time_stopped" and int(late.exit_index) == p + 5
    classes = [(_one_firm(tmp_path / f"c{i}", _filing("X9", _at(s, time(7, 0))), payload=payload)[0]).timing_class
               for i, s in enumerate((e + 2, p, p + 4))]
    assert classes == ["early", "on_time", "late"]
    lagging, _ = _one_firm(tmp_path / "lag_window", _filing("X9", _at(p, time(15, 50))), payload=payload)
    assert int(lagging.trigger_release_index) == p and int(lagging.exit_index) == p + 1  # an exit at R+1, counted
    before, _ = _one_firm(tmp_path / "before", _filing("X9", _at(e, time(9, 0))), payload=payload)
    assert before.status == "already_reported_before_entry_decision"
    plus_one, _ = _one_firm(tmp_path / "plus_one", _filing("X9", _at(p, time(7, 0))), exit_mode=trial.EXIT_R1,
                            payload=payload)
    assert int(plus_one.exit_index) == p + 1


def test_a_filing_at_exactly_16_00_belongs_to_the_next_session(tmp_path):
    reader, spec = reader_for(tmp_path, inputs() | {"filings": pd.DataFrame(
        [_filing("S1", _at(300, time(16, 0))), _filing("S2", _at(310, time(15, 59, 59)))], columns=trial.FILING_COLUMNS)})
    f = trial.build_filings(reader.filings(spec), CAL, spec)[0]["1000"]
    assert f.release.tolist() == [301, 310] and f.visible.tolist() == [301, 311]


def test_the_acceptance_lag_rule_dates_the_history_release_by_its_period_of_report(tmp_path):
    reader, spec = reader_for(tmp_path, inputs() | {"filings": pd.DataFrame(
        [_filing("L1", "2016-05-03T18:00:00-04:00", "2016-04-28"), _filing("L2", "2016-08-03T12:00:00-04:00")],
        columns=trial.FILING_COLUMNS)})
    filings, counts = trial.build_filings(reader.filings(spec), CAL, spec)
    f = filings["1000"]
    assert CAL.sessions[f.release[0]] == "2016-04-28" and CAL.sessions[f.release[1]] == "2016-08-03"
    assert CAL.sessions[f.visible[0]] == "2016-05-04"  # the exit side still waits for the acceptance
    assert counts["acceptance_lag_filings"] == 1


def test_a_prediction_whose_history_arrives_after_its_entry_session_is_not_traded(tmp_path):
    late_history = HISTORY[:3] + ["2017-01-12T07:30:00-05:00"]  # period of report 2016-10-19, accepted much later
    frames = inputs()
    rows = [_filing(f"X{k}", s) for k, s in enumerate(late_history[:3])] + [_filing("X3", late_history[3], "2016-10-19")]
    frames["filings"] = pd.DataFrame(rows, columns=trial.FILING_COLUMNS)
    events, panel, _ = schedule(frames, tmp_path=tmp_path)
    row = events[(events.cik == "1000") & (events.release_ordinal == 4)].iloc[0]
    assert row.prediction_method == "year_ago" and row.predicted_session == _on_or_after("2017-01-18")
    assert row.status == "prediction_known_after_entry_session" and int(row.entry_index) < int(row.history_visible_index)


def test_the_dedupe_drops_a_follow_up_filing_from_the_history_and_any_filing_in_the_hold_exits(tmp_path):
    base, _ = _one_firm(tmp_path / "base")
    p, e = int(base.predicted_index), int(base.entry_index)
    row, panel = _one_firm(tmp_path / "dedupe", _filing("X4", "2016-11-08T07:30:00-05:00"),
                           _filing("X5", _at(e + 1, time(8, 0))))
    f = panel.filings["1000"]
    assert len(f.accepted) == 6 and [f.accession[j] for j in f.kept] == ["X0", "X1", "X2", "X3", "X5"]
    assert row.status == trial.ENTERED and int(row.predicted_index) == p and int(row.entry_index) == e
    assert int(row.exit_index) == e + 1 and row.trigger_accession == "X5" and row.timing_class == "early"


def test_the_dedupe_anchor_and_boundary_follow_the_contract():
    stamps = [datetime(2016, 1, 4, 7, 30, tzinfo=NY) + timedelta(days=d) for d in (0, 40, 80, 140, 200)]
    assert trial._keep_releases(stamps, SPEC) == [0, 2, 3, 4]
    chained = trial.contract_spec(contract(event_source__dedupe_anchor="last_any_filing"))
    assert trial._keep_releases(stamps, chained) == [0, 3, 4]  # 80 is 40 days after the ignored 40
    exact = [datetime(2016, 1, 4, 7, 30, tzinfo=NY) + timedelta(days=d) for d in (0, 60)]
    assert trial._keep_releases(exact, SPEC) == [0, 1]
    at_most = trial.contract_spec(contract(event_source__dedupe_boundary="ignore_if_at_most_dedupe_days"))
    assert trial._keep_releases(exact, at_most) == [0]


def test_the_45_day_rule_blocks_an_entry_after_a_recent_filing_on_the_chosen_basis(tmp_path):
    recent = _filing("X4", "2016-12-10T07:30:00-05:00")  # within 60 days of a kept release, so not kept itself
    any_filing, _ = _one_firm(tmp_path / "any", recent)
    assert any_filing.status == "reported_within_recent_days"
    kept_only, _ = _one_firm(tmp_path / "kept", recent, payload=contract(no_entry__recent_release_basis="deduplicated_release"))
    assert kept_only.status == trial.ENTERED


def test_a_cik_still_held_is_not_entered_again(tmp_path):
    frames = inputs()
    events, _, universe = schedule(frames, tmp_path=tmp_path / "find")
    member = next(i for i in range(40) if all(i in universe[m].tolist() for m in ("2016-04", "2016-05", "2016-06")))
    cik = str(1000 + member)
    days = [date(2016, 4, 4) + timedelta(days=9 * k) for k in range(9)]
    crafted = [_filing(f"H{k}", datetime.combine(d, time(7, 30), NY).isoformat(), cik=cik) for k, d in enumerate(days)]
    frames["filings"] = pd.concat([frames["filings"][frames["filings"].cik != cik],
                                   pd.DataFrame(crafted, columns=trial.FILING_COLUMNS)], ignore_index=True)
    payload = contract(event_source__dedupe_days=1, no_entry__recent_release_days=0)
    plus_one, _, _ = schedule(frames, payload, exit_mode=trial.EXIT_R1, tmp_path=tmp_path / "r1")
    on_close, _, _ = schedule(frames, payload, exit_mode=trial.EXIT_R, tmp_path=tmp_path / "r")
    assert "cik_already_held" in set(plus_one[plus_one.cik == cik].status)
    assert "cik_already_held" not in set(on_close[on_close.cik == cik].status)


def test_early_close_decisions_follow_the_actual_close(tmp_path):
    early = CAL.sessions.index("2016-11-25")
    assert CAL.closes[early].strftime("%H:%M") == "13:00" and DECISIONS[early].strftime("%H:%M") == "12:45"
    frames = inputs() | {"filings": pd.DataFrame([_filing("E1", "2016-11-25T12:40:00-05:00"),
                                                  _filing("E2", "2016-11-25T12:50:00-05:00", cik="1001"),
                                                  _filing("E3", "2016-11-25T14:00:00-05:00", cik="1002")],
                                                 columns=trial.FILING_COLUMNS)}
    reader, spec = reader_for(tmp_path / "actual", frames)
    actual = trial.build_filings(reader.filings(spec), CAL, spec)[0]
    assert [int(actual[c].visible[0]) for c in ("1000", "1001", "1002")] == [early, early + 1, early + 1]
    assert int(actual["1002"].release[0]) == early + 1  # accepted after the 13:00 close
    payload = contract(release_session_rule__close_time_basis="fixed_16_00")
    reader, spec = reader_for(tmp_path / "fixed", frames, payload)
    fixed = trial.build_filings(reader.filings(spec), CAL, spec)[0]
    assert int(fixed["1002"].release[0]) == early


def test_a_utc_z_timestamp_is_the_same_instant(tmp_path):
    reader, spec = reader_for(tmp_path, inputs() | {"filings": pd.DataFrame(
        [_filing("Z1", "2016-05-03T11:30:00Z", "2016-05-03")], columns=trial.FILING_COLUMNS)})
    accepted = reader.filings(spec).accepted_at.iloc[0]
    assert accepted.tz_convert(NY).strftime("%Y-%m-%d %H:%M") == "2016-05-03 07:30"


# --- look-ahead guards ------------------------------------------------------------------------------

def _decisions_by(events, cutoff):
    """Every decision made on or before session ``cutoff``: entries, no-entry reasons and exits."""
    known = events[(events.entry_index <= cutoff)]
    out = {}
    for row in known.itertuples():
        exit_seen = int(row.exit_index) if row.status == trial.ENTERED and int(row.exit_index) <= cutoff else None
        out[(row.cik, int(row.release_ordinal))] = (int(row.predicted_index), int(row.entry_index), row.status, exit_seen)
    return out


def _shift(stamps, days):
    return (pd.to_datetime(stamps, utc=True).dt.tz_convert(NY) + pd.Timedelta(days=days)).map(lambda t: t.isoformat())


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_changing_anything_after_the_decision_on_a_session_changes_no_decision_on_or_before_it(tmp_path, terms):
    payload = TERMS[terms]()
    events, _, _ = schedule(inputs(), payload, tmp_path=tmp_path / "a")
    for cutoff in (400, 650):
        stamp = DECISIONS[cutoff]
        changed = inputs(effect=0.05)
        filings = changed["filings"]
        future = pd.to_datetime(filings.accepted_at, utc=True) > pd.Timestamp(stamp)
        filings = filings[~future | (np.arange(len(filings)) % 3 == 0)].copy()  # delete two thirds of the future
        moved = pd.to_datetime(filings.accepted_at, utc=True) > pd.Timestamp(stamp)
        filings.loc[moved, "accepted_at"] = _shift(filings.loc[moved, "accepted_at"], 9)
        changed["filings"] = filings
        prices = changed["prices"]
        prices.loc[prices.session > CAL.sessions[cutoff], ["close_unadjusted", "volume_unadjusted", "close_adjusted"]] *= 1.7
        other, _, _ = schedule(changed, payload, tmp_path=tmp_path / f"b{cutoff}")
        original = {k: v for k, v in _decisions_by(events, cutoff).items() if v[2] != "prediction_known_after_entry_session"}
        perturbed = {k: v for k, v in _decisions_by(other, cutoff).items() if k in original}
        assert original and perturbed == original


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_moving_or_deleting_a_release_accepted_after_the_entry_decision_changes_no_entry(tmp_path, terms):
    payload = TERMS[terms]()
    events, _, _ = schedule(inputs(), payload, tmp_path=tmp_path / "a")
    entered = events[(events.status == trial.ENTERED) & (events.detection_index >= 0)]
    target = entered.iloc[len(entered) // 2]
    for action in ("delete", "move"):
        changed = inputs()
        filings = changed["filings"]
        hit = filings.accession == target.trigger_accession
        if action == "delete":
            filings = filings[~hit]
        else:
            filings.loc[hit, "accepted_at"] = _shift(filings.loc[hit, "accepted_at"], 2)
        changed["filings"] = filings
        other, _, _ = schedule(changed, payload, tmp_path=tmp_path / action)
        row = other[(other.cik == target.cik) & (other.release_ordinal == target.release_ordinal)].iloc[0]
        assert (int(row.predicted_index), int(row.entry_index), row.status) == (
            int(target.predicted_index), int(target.entry_index), trial.ENTERED)
        earlier = events[events.entry_index <= target.entry_index]
        assert _decisions_by(other, int(target.entry_index)) == _decisions_by(earlier, int(target.entry_index))


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_an_acceptance_at_15_44_exits_that_close_and_at_15_46_the_next_one(tmp_path, terms):
    payload = TERMS[terms]()
    events, _, _ = schedule(inputs(), payload, tmp_path=tmp_path / "a")
    entered = events[(events.status == trial.ENTERED) & (events.timing_class == "on_time")]
    target = next(r for r in entered.itertuples() if CAL.closes[int(r.detection_index)].hour == 16
                  and CAL.closes[int(r.detection_index) + 1].hour == 16)
    session = int(target.detection_index)
    results = {}
    for minute in (time(15, 44), time(15, 46)):
        changed = inputs()
        hit = changed["filings"].accession == target.trigger_accession
        changed["filings"].loc[hit, "accepted_at"] = _at(session, minute)
        changed["filings"].loc[hit, "period_of_report"] = CAL.sessions[session]
        other, _, _ = schedule(changed, payload, tmp_path=tmp_path / minute.strftime("%H%M"))
        row = other[(other.cik == target.cik) & (other.release_ordinal == target.release_ordinal)].iloc[0]
        results[minute] = int(row.exit_index)
        assert _decisions_by(other, session - 1) == _decisions_by(events, session - 1)
    assert results == {time(15, 44): session, time(15, 46): session + 1}


def test_a_filing_accepted_exactly_at_the_decision_time_follows_the_visibility_rule(tmp_path):
    frames = inputs() | {"filings": pd.DataFrame([_filing("E1", DECISIONS[300].isoformat())], columns=trial.FILING_COLUMNS)}
    for rule, expected in (("accepted_at_or_before_decision_time", 300), ("accepted_strictly_before_decision_time", 301)):
        reader, spec = reader_for(tmp_path / rule, frames, contract(session_rules__filing_visibility=rule))
        assert int(trial.build_filings(reader.filings(spec), CAL, spec)[0]["1000"].visible[0]) == expected


def _leaves(payload, prefix=""):
    if not isinstance(payload, dict):
        return {prefix: payload}
    out = {}
    for key, value in payload.items():
        out |= _leaves(value, f"{prefix}.{key}" if prefix else key) if isinstance(value, dict) and value else {
            f"{prefix}.{key}" if prefix else key: value}
    return out


def test_the_approved_terms_differ_from_the_draft_only_by_stand_ins_and_the_synthetic_window(tmp_path):
    draft, approved = _leaves(json.loads(DRAFT.read_text())), _leaves(approved_contract())
    changed = {path for path in set(draft) | set(approved) if draft.get(path) != approved.get(path)}
    stand_in_leaves = set(_leaves({k: v for k, v in approved_contract().items() if k != "input_readings"} | {
        "input_readings": approved_contract()["input_readings"]}))
    allowed = {path for path in stand_in_leaves if any(path == key or path.startswith(f"{key}.") for key in APPROVED_STAND_INS)}
    assert changed == allowed | {"draft_notice"}
    spec = trial.contract_spec(approved_contract())
    assert (spec.visibility, spec.entry_offset, spec.time_stop, spec.exit_session, spec.slot_weight, spec.size,
            spec.capture_basis, spec.eligible_definition, spec.missing_member_return, spec.close_basis) == (
        "accepted_strictly_before_decision_time", 6, 5, "close_of_R", 0.01, 500, "detection_session",
        "entered_with_positive_weight", "carry_at_last_close", "actual_session_close")
    frames = inputs() | {"filings": pd.DataFrame([_filing("E1", DECISIONS[300].isoformat())], columns=trial.FILING_COLUMNS)}
    reader, spec = reader_for(tmp_path, frames, approved_contract())  # approved A2: a filing at 15:45:00 is seen next session
    assert int(trial.build_filings(reader.filings(spec), CAL, spec)[0]["1000"].visible[0]) == 301


# --- universe -----------------------------------------------------------------------------------------

def test_universe_is_ranked_on_prior_sessions_and_excludes_ineligible_names(tmp_path):
    events, panel, universe = schedule(inputs(), tmp_path=tmp_path)
    starts = trial.month_starts(CAL)
    for month, members in universe.items():
        names = {panel.securities[m] for m in members}
        assert f"S{ETF:03d}" not in names and f"S{LOW_PRICE:03d}" not in names and len(names) <= 40
        if month > "2017-07":
            assert f"S{DELISTED:03d}" not in names
        if month <= "2016-05":
            assert f"S{LATE_LISTING:03d}" not in names
        if starts[month] < 64:
            assert not names
    late = panel.securities.index(f"S{LATE_LISTING:03d}")
    assert any(late in m.tolist() for month, m in universe.items() if month >= "2016-07")
    shared = events[events.cik == str(1000 + SHARED_A)]
    assert "cik_ambiguous" in set(shared.status) and trial.ENTERED not in set(shared.status)
    entered = events[events.status == trial.ENTERED]
    assert len(entered) and (entered.entry_session >= SPEC.scoring_start).all()


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_the_month_s_first_session_never_changes_that_month_s_members(tmp_path, terms):
    payload = TERMS[terms]()
    frames = inputs()
    _, _, panel, universe = panel_and_universe(tmp_path / "a", frames, payload)
    month = "2017-03"
    first = CAL.sessions[trial.month_starts(CAL)[month]]
    member = panel.securities[universe[month][0]]  # the top-ranked member
    outsider = next((s for s in panel.securities if panel.securities.index(s) not in universe[month].tolist()
                     and s not in (f"S{ETF:03d}", f"S{LOW_PRICE:03d}")), None)  # none when the universe holds all
    prices = frames["prices"]
    on_first = prices.session == first
    prices.loc[on_first & (prices.security_id == member), ["close_unadjusted", "volume_unadjusted"]] = [1.0, 1.0]
    prices.loc[on_first & (prices.security_id == outsider), "volume_unadjusted"] *= 1e6
    _, _, _, changed = panel_and_universe(tmp_path / "b", frames, payload)
    assert changed[month].tolist() == universe[month].tolist()


@pytest.mark.parametrize("terms", sorted(TERMS))
def test_a_later_split_in_as_traded_data_changes_no_earlier_dollar_volume_or_membership(tmp_path, terms):
    payload = TERMS[terms]()
    frames = inputs()
    _, _, _, universe = panel_and_universe(tmp_path / "a", frames, payload)
    prices = frames["prices"]
    after = (prices.security_id == "S010") & (prices.session >= "2017-06-01")
    prices.loc[after, "close_unadjusted"] /= 2  # a 2-for-1 split, as traded: price halves, volume doubles
    prices.loc[after, "volume_unadjusted"] *= 2
    _, spec, _, split = panel_and_universe(tmp_path / "b", frames, payload)
    assert {m: v.tolist() for m, v in split.items()} == {m: v.tolist() for m, v in universe.items()}


def test_require_bar_on_every_window_session_drops_a_member_with_a_gap(tmp_path):
    frames = inputs()
    _, _, panel, universe = panel_and_universe(tmp_path / "a", frames)
    month = "2017-03"
    window = trial.universe_windows(CAL, SPEC)[month]
    member = panel.securities[universe[month][0]]
    gap = CAL.sessions[window[0] + 10]
    frames["prices"] = frames["prices"][~((frames["prices"].security_id == member) & (frames["prices"].session == gap))]
    _, _, panel_b, median = panel_and_universe(tmp_path / "b", frames)
    _, _, _, strict = panel_and_universe(tmp_path / "c", frames, contract(universe__missing_bar_rule="require_bar_on_every_window_session"))
    index = panel_b.securities.index(member)
    assert index in median[month].tolist() and index not in strict[month].tolist()


# --- sizing, costs, delisting and the control's accounting -----------------------------------------

def test_the_weight_book_shares_a_shortfall_equally_and_never_frees_room_on_a_delisting_day():
    book = trial.WeightBook(trial.contract_spec(contract(sizing__slot_weight=0.4)))
    assert book.weigh(10, 2) == (0.4, False)
    book.add(15, 0.4, False)
    book.add(12, 0.4, True)  # this position's data end on session 12
    weight, scaled = book.weigh(11, 2)
    assert weight == pytest.approx(0.1) and scaled is True
    book.add(16, 0.1, False)
    book.add(16, 0.1, False)
    assert book.weigh(12, 1)[0] == pytest.approx(0.0)  # the delisting does not free room on its own last day
    assert book.weigh(13, 1)[0] == pytest.approx(0.4)
    held = trial.WeightBook(trial.contract_spec(contract(sizing__slot_weight=0.5, sizing__same_close_exits_free_capacity=False)))
    held.weigh(10, 2)
    held.add(15, 0.5, False)
    held.add(15, 0.5, False)
    assert held.weigh(15, 1)[0] == 0.0
    free = trial.WeightBook(trial.contract_spec(contract(sizing__slot_weight=0.5)))
    free.weigh(10, 2)
    free.add(15, 0.5, False)
    free.add(15, 0.5, False)
    assert free.weigh(15, 1)[0] == 0.5


def test_costs_hit_both_legs_and_the_delisting_stress_replaces_the_final_return():
    adjusted = np.full((8, 1), np.nan)
    adjusted[:6, 0] = [10, 10, 11, 12, 12.6, 12.6]  # data end after session 5
    events = pd.DataFrame(dict(status=[trial.ENTERED], security_index=[0], entry_index=[1], exit_index=[7],
                               effective_exit_index=[5], weight=[0.5], delisted=[True]))
    series, per_event = trial.build_series(events, adjusted, 8, SPEC)
    assert np.allclose(series.gross[2:6], 0.5 * np.array([0.1, 1 / 11, 0.05, 0.0]))
    assert series.exposure.tolist() == [0, 0, 0.5, 0.5, 0.5, 0.5, 0, 0]  # the entry session itself is not exposed
    assert series.entry_weight[2] == 0.5 and series.exit_weight[5] == 0.5
    net = series.net(2.0)
    assert np.isclose(net[2], 0.5 * 0.1 - 0.5 * 2e-4) and np.isclose(net[5], -0.5 * 2e-4)
    assert np.isclose(series.net(2.0, stressed=True)[5], 0.5 * -0.3 - 0.5 * 2e-4)
    assert np.isclose(per_event.event_gross.iloc[0], 0.26)


def test_the_control_is_exposure_times_the_equal_weight_return_over_held_intervals_only(tmp_path):
    result = pipeline(tmp_path, inputs(effect=0.02))
    sessions, executed, events = result["sessions"], result["executed"], result["events"]
    expected = np.zeros(len(CAL.dates))
    for row in events[events.status == trial.ENTERED].itertuples():
        expected[int(row.entry_index) + 1:int(row.effective_exit_index) + 1] += float(row.weight)
    scored = trial.scoring_intervals(CAL, result["spec"])
    assert np.allclose(sessions.exposure.to_numpy(), expected[scored], atol=0, rtol=0)
    assert np.allclose(sessions.equal_weight_control, sessions.exposure * sessions.equal_weight_return)
    assert np.allclose(sessions.spy_control, sessions.exposure * sessions.spy_return)
    ew = trial.universe_returns(result["adjusted"], CAL, result["universe"], result["spec"])
    assert np.allclose(sessions.equal_weight_return, ew[scored])
    report = result["report"]
    paired = sessions.net_primary - sessions.equal_weight_control
    assert report["paired_vs_equal_weight_bps"] == pytest.approx(paired.mean() * 1e4)
    assert len(executed) == report["executed_events"]


def test_a_control_member_without_a_close_is_dropped_or_carried_as_the_contract_says():
    calendar = trial.SessionCalendar(dates=CAL.dates[:4], opens=CAL.opens[:4], closes=CAL.closes[:4])
    adjusted = np.array([[10, 20], [11, np.nan], [11, 22], [11, 22]], dtype=float)
    month = CAL.sessions[0][:7]
    universe = {month: np.array([0, 1])}
    drop = trial.universe_returns(adjusted, calendar, universe, SPEC)
    carry = trial.universe_returns(adjusted, calendar, universe,
                                   trial.contract_spec(contract(controls__missing_member_return="carry_at_last_close")))
    assert np.allclose(drop[1:], [0.1, 0.0, 0.0])
    assert np.allclose(carry[1:], [(0.1 + 0.0) / 2, (0.0 + 0.1) / 2, 0.0])


def test_zero_weight_entries_earn_nothing_and_are_left_out_of_event_figures(tmp_path):
    payload = contract(sizing__slot_weight=0.5)
    result = pipeline(tmp_path, inputs(effect=0.02), payload)
    events, report = result["events"], result["report"]
    entered = events[events.status == trial.ENTERED]
    assert (entered.weight == 0).sum() > 0 and report["zero_weight_entries"] == int((entered.weight == 0).sum())
    assert report["executed_events"] == int((entered.weight > 0).sum())
    overlap = report["overlap_diagnostic"]
    assert overlap["events_in_basket"] + overlap["events_out_of_basket"] == report["executed_events"]
    assert (result["executed"].weight > 0).all()


# --- decisions on synthetic data --------------------------------------------------------------------

def test_a_planted_release_effect_is_detected_and_passes(tmp_path):
    report = pipeline(tmp_path, inputs(effect=0.02))["report"]
    assert report["criteria"] and all(report["criteria"].values()), report["criteria"]
    assert report["decision"] == "eligible_for_untouched_test_planning" and report["labels"] == []
    assert report["lower_bounds"]["vs_equal_weight_bps"] > 0
    reported = report["reported_only"]
    assert reported["decomposition_bps"]["exit_session_part"] > 100 > abs(reported["decomposition_bps"]["pre_release_part"])
    assert not reported["event_level_abnormal_vs_non_announcers"]["disagrees_with_bootstrap"]
    assert set(reported["so_wang_prior_return_quintile"]) <= {"1", "2", "3", "4", "5", "unavailable"}
    assert set(reported["alternative_versions"]) == set(SPEC.alternatives)
    assert reported["market_cap_tercile"] == "unavailable_no_market_cap_input"


def test_the_window_b_decay_criterion_is_part_of_the_decision(tmp_path):
    payload = contract(owner_decisions__window="B", acceptance__decay_check_period={"start": "2017-01-01", "end": "2018-12-31"})
    report = pipeline(tmp_path, inputs(effect=0.02), payload)["report"]
    assert report["criteria"]["positive_mean_vs_equal_weight_in_decay_period"] is True
    assert report["decision"] == "eligible_for_untouched_test_planning"


def test_no_effect_fails(tmp_path):
    report = pipeline(tmp_path, inputs(effect=0.0))["report"]
    assert report["decision"] == "retired" and report["criteria"]["adequate_support"] is True
    assert report["criteria"]["positive_lower_bound_vs_equal_weight_at_primary"] is False
    assert report["labels"] == []  # the overlap label marks a result it sank, not one that failed anyway
    assert abs(report["gross_per_session_bps"]) < 3


def test_an_effect_only_in_the_reversal_basket_is_sunk_by_the_out_of_basket_pass_condition(tmp_path):
    executed = pipeline(tmp_path / "null", inputs())["executed"]
    rng = np.random.default_rng(5)
    chosen = executed[rng.random(len(executed)) < 0.4]
    extra = np.zeros((len(CAL.dates), N_SECURITIES))
    for row in chosen.itertuples():
        sec, e, x = int(row.security_id[1:]), int(row.entry_index), int(row.exit_index)
        extra[e - 4:e + 1, sec] += np.log(0.98)  # a five-session loser into the entry close ...
        extra[e + 1:x + 1, sec] += np.log(1.10) / (x - e)  # ... that recovers through the hold
    result = pipeline(tmp_path / "planted", inputs(extra=extra))
    report = result["report"]
    criteria, overlap = dict(report["criteria"]), report["overlap_diagnostic"]
    assert overlap["in_basket_share"] > 2 * overlap["chance_share"] and overlap["notice"] is True
    assert "exceeds" in report["summary"][0]
    assert criteria.pop("overlap_out_of_basket_meets_primary_criterion") is False
    assert all(criteria.values()), criteria
    assert report["decision"] == "retired" and report["labels"] == ["overlaps_consumed_reversal"]
    assert overlap["mean_net_in_basket_bps"] > overlap["mean_net_out_of_basket_bps"]
    flags = result["executed"]
    assert not (flags.in_second_basket & ~flags.in_second_universe).any()  # the second basket sits inside the top 20
    second = overlap["second_variant_reported_only"]
    assert second["universe_size"] == 20 and second["entries_in_its_universe"] == int(flags.in_second_universe.sum())


def test_the_other_readings_of_the_reported_only_rules_run_and_the_label_rule_is_explicit(tmp_path):
    payload = contract(reported_only__split_breakpoints="universe_cross_section_on_entry_session",
                       reported_only__event_abnormal_benchmark="universe_members_without_release_within_window",
                       overlap_diagnostic__label_rule="whenever_out_of_basket_fails",
                       controls__equal_weight_universe_month="month_of_interval_end_session",
                       controls__missing_member_return="carry_at_last_close",
                       ticker_mapping__ambiguity_scope="securities_in_universe_categories_and_exchanges",
                       bootstrap__quantile_method="lower")
    report = pipeline(tmp_path, inputs(), payload)["report"]
    assert report["decision"] == "retired" and report["labels"] == ["overlaps_consumed_reversal"]
    reported = report["reported_only"]
    assert set(reported["volatility_tercile"]) <= {"1", "2", "3", "unavailable"} and len(reported["volatility_tercile"]) >= 3
    assert reported["event_level_abnormal_vs_non_announcers"]["benchmark"] == "universe_members_without_release_within_window"


# --- orchestration: refusals, run-once and determinism ----------------------------------------------

def _register(root: Path, payload=None, frames=None, paused=("unregistered_search", "holdout_evaluation")):
    payload = payload or contract()
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config/trial.json").write_text(json.dumps(payload))
    (root / "config/research_reset.json").write_text(json.dumps({"enabled": True, "registered_trials": [CAMPAIGN],
                                                                 "paused_work": list(paused),
                                                                 "holdout_start": POLICY_HOLDOUT[0],
                                                                 "holdout_end": POLICY_HOLDOUT[1]}))
    state_path = root / f"artifacts/{CAMPAIGN}/campaign_state.json"
    trial.register_campaign(state_path, payload)
    manifest = write_inputs(root / "inputs", frames or inputs(), payload)
    return state_path, manifest


def _run(root, mode, manifest, out=None, contract_path="config/trial.json"):
    """The stages on synthetic inputs (``trial.run`` accepts parser-written inputs only)."""
    return trial._run_stages(root, mode=mode, contract_path=Path(contract_path), output_dir=out or root / "artifacts/out",
                             data_manifest=manifest, synthetic_inputs=True)


def test_every_audit_and_preflight_carries_the_securities_master_limitation(tmp_path, monkeypatch):
    # The dated-existence master's limitation (MASTER_LIMITATIONS) is written into every result built on it; here the
    # synthetic point-in-time master is given a stand-in limitation to follow it through the stages.
    monkeypatch.setitem(trial.MASTER_LIMITATIONS, trial.POINT_IN_TIME, "stated limitation (test stand-in)")
    state_path, manifest = _register(tmp_path)
    audit = _run(tmp_path, "support-audit", manifest)
    written = json.loads((tmp_path / "artifacts/out/support_audit.json").read_text())
    assert audit["limitations"] == written["limitations"] == ["stated limitation (test stand-in)"]
    preflight = _run(tmp_path, "preflight", manifest)
    assert preflight["limitations"] == json.loads((tmp_path / "artifacts/out/preflight.json").read_text())["limitations"]
    assert preflight["limitations"] == ["stated limitation (test stand-in)"]
    assert json.loads(state_path.read_text())["trials"] == []


def test_the_stages_claim_exactly_once_and_never_silently(tmp_path, monkeypatch):
    state_path, manifest = _register(tmp_path)
    original = trial.ManifestReader.price_matrices

    def no_returns(self, columns, sessions, securities):
        assert "close_adjusted" not in columns, "returns read by the audit"
        return original(self, columns, sessions, securities)

    monkeypatch.setattr(trial.ManifestReader, "price_matrices", no_returns)
    audit = _run(tmp_path, "support-audit", manifest)
    assert audit["status"] == trial.SUPPORT_OK, audit["blocking_reasons"]
    assert audit["adjusted_prices_read"] is False and audit["trial_claimed"] is False and audit["returns_computed"] is False
    assert audit["input_declarations"] == DECLARATIONS
    labels = audit["securities_master"]["labels"]
    assert labels["exchange"]["listed"]["NYSE American"] == 1 and labels["category"]["excluded"] == {"ETF": 1}
    assert audit["securities_master"]["securities_with_attribute_changes"] == 1
    assert sum(audit["acceptance_hour_histogram_new_york"].values()) == audit["filing_counts"]["qualifying_filings"]
    assert json.loads(state_path.read_text())["trials"] == []
    monkeypatch.setattr(trial.ManifestReader, "price_matrices", original)
    preflight = _run(tmp_path, "preflight", manifest)
    assert preflight["status"] == "preflight_passed" and preflight["trial_claimed"] is False
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out/report.json").exists()

    report = _run(tmp_path, "fit", manifest)
    assert report["decision"] in {"retired", "eligible_for_untouched_test_planning", "inconclusive_budget_consumed"}
    assert report["holdout_evaluated"] is False and report["orders_sent"] == 0 and report["promotion_authority"] is False
    assert report["support_audit"]["scoring_sessions"] == report["scoring_sessions"]  # one quantity before and after the claim
    assert report["input_declarations"] == DECLARATIONS
    assert report["limitations"] == preflight["limitations"] == audit["limitations"] == []  # a point-in-time master
    assert {"tools/earnings_trial_edgar.py", "tools/earnings_trial_sharadar.py", "tools/earnings_trial_sharadar_funds.py",
            "config/research_policy.py",
            "library:pandas_market_calendars"} <= set(preflight["code"])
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


def _tamper(manifest: Path, *, record=None, entry=None, top=None, name="securities"):
    """Edit the synthetic provenance record, one manifest entry, or the manifest's top level."""
    directory = manifest.parent
    data = json.loads(manifest.read_text())
    if record is not None:
        path = directory / data["files"][name]["provenance"]
        path.write_text(json.dumps(record(json.loads(path.read_text()))))
    if entry is not None:
        data["files"][name] = entry(data["files"][name])
    manifest.write_text(json.dumps(data | (top or {})))


def _declare(name, **fields):
    def change(record):
        record["declarations"][name] = dict(record["declarations"][name], **fields)
        return record
    return change


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(top={"securities_master_basis": "point_in_time_history"}), "may not carry securities_master_basis"),
        (dict(top={"quality_passed": True}), "may not carry quality_passed"),
        (dict(record=_declare("securities", securities_master_basis="static_snapshot")), "static securities snapshot"),
        (dict(record=_declare("securities", securities_master_basis=None)), "contract needs"),
        (dict(record=_declare("prices", volume_unadjusted="split_adjusted"), name="prices"), "contract needs"),
        (dict(record=_declare("prices", close_adjusted="price_return_dividends_omitted"), name="prices"), "contract needs"),
        (dict(record=_declare("filings", accepted_at_basis="eastern_wall_time"), name="filings"), "contract needs"),
        (dict(record=_declare("filings", event_provider="sharadar_events"), name="filings"), "contract needs"),
        (dict(record=_declare("benchmark", close_adjusted="price_return_dividends_omitted"), name="benchmark"),
         "contract needs"),  # the benchmark's adjustment basis must be the stock return basis
        (dict(record=lambda r: r | {"contract_sha256": "0" * 64}), "another contract"),
        (dict(record=lambda r: r | {"network_used": True}), "network_used"),
        (dict(record=lambda r: r | {"schema": "hand_written"}), "provenance must be"),
        (dict(record=lambda r: r | {"readings": {"edgar_acceptance_time_basis": "utc_instant"}}), "exactly the readings"),
        (dict(entry=lambda e: e | {"provenance": "missing.json"}), "needs the provenance record"),
        (dict(entry=lambda e: {k: v for k, v in e.items() if k != "provenance"}), "relative and inside"),
        (dict(record=lambda r: dict(r, outputs=dict(r["outputs"], securities=dict(file="securities.csv",
                                                                                   sha256="0" * 64)))),
         "not the one its parser wrote"),
    ],
)
def test_declarations_come_from_parser_provenance_tied_to_the_contract_and_files(tmp_path, change, match):
    state_path, manifest = _register(tmp_path)
    _tamper(manifest, **change)
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, "support-audit", manifest)
    assert json.loads(state_path.read_text())["trials"] == []


def test_a_real_run_accepts_no_synthetic_or_unparsed_input(tmp_path):
    payload = contract()
    manifest = write_inputs(tmp_path, inputs(), payload)
    with pytest.raises(ValueError, match="adapter 'synthetic_fixture_not_market_data' is not accepted"):
        trial.ManifestReader(manifest, payload, canonical(payload), SPEC, holdout=POLICY_HOLDOUT)
    readings = {key: SPEC.input_readings[key] for key in trial.ADAPTER_READINGS[trial.SHARADAR_ADAPTER]}
    for name, declared, match in (("benchmark", {}, "only ai_trading/tools/earnings_trial_sharadar_funds.py writes"),
                                  ("securities", dict(securities_master_basis="point_in_time_history"),
                                   "contradicts what ai_trading/tools/earnings_trial_sharadar.py writes")):
        # a hand-made record naming the Sharadar stocks parser: it writes no benchmark, and its securities are never a
        # point-in-time history
        record = trial.input_provenance(adapter=trial.SHARADAR_ADAPTER, contract_sha256=canonical(payload),
                                        outputs={name: tmp_path / f"{name}.csv"}, declarations={name: declared},
                                        readings=readings, details={})
        source = dict(path=f"{name}.csv", sha256=trial.digest(tmp_path / f"{name}.csv"))
        with pytest.raises(ValueError, match=match):
            trial.verify_provenance(name, source, record, SPEC, canonical(payload), synthetic_inputs=False)


@pytest.mark.parametrize(("edit", "match"), [
    ("snapshot", "no dated history"),
    ("survivors", "no security in the contract's categories and exchanges that ends"),
    ("overlap", "rows overlap"),
    ("reversed", "ends before it starts"),
    ("short", "no security in the master is valid on development_end"),
    ("blank_exchange", "securities.exchange is blank"),
    ("bar_outside", "price bar"),
    ("missing_label", "NYSE American.*match no security"),
])
def test_the_securities_master_must_be_a_dated_history_whatever_is_declared(tmp_path, edit, match):
    frames = inputs()
    master = frames["securities"]
    renamed = master.security_id == f"S{RENAMED:03d}"
    if edit == "snapshot":  # one row per security, as a TICKERS snapshot gives, declared point_in_time_history
        master = master[~(renamed & (master.valid_from > "2016-12-31"))].copy()
        master.loc[renamed, "valid_to"] = ""
    elif edit == "survivors":
        master.loc[master.security_id == f"S{DELISTED:03d}", "valid_to"] = ""
        master.loc[renamed & (master.valid_from > "2016-12-31"), "valid_to"] = ""
    elif edit == "overlap":
        master.loc[renamed & (master.valid_from > "2016-12-31"), "valid_from"] = "2016-12-01"
    elif edit == "reversed":
        master.loc[master.security_id == f"S{DELISTED:03d}", "valid_to"] = "2009-12-31"
    elif edit == "short":
        master["valid_to"] = master.valid_to.where(master.valid_to != "", "2018-06-29")
        frames["prices"] = frames["prices"][frames["prices"].session <= "2018-06-29"]
    elif edit == "blank_exchange":
        master.loc[3, "exchange"] = ""
    elif edit == "bar_outside":
        master.loc[master.security_id == f"S{DELISTED:03d}", "valid_to"] = "2017-06-01"
    elif edit == "missing_label":
        master.loc[master.exchange == "NYSE American", "exchange"] = "NYSE MKT"
    frames["securities"] = master
    state_path, manifest = _register(tmp_path, frames=frames)
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, "support-audit", manifest)
    assert json.loads(state_path.read_text())["trials"] == []


def test_a_plain_volume_column_is_refused(tmp_path):
    frames = inputs()
    frames["prices"] = frames["prices"].rename(columns={"volume_unadjusted": "volume"})
    _, manifest = _register(tmp_path, frames=frames)
    with pytest.raises(ValueError, match="volume_unadjusted"):
        _run(tmp_path, "support-audit", manifest)


@pytest.mark.parametrize(
    ("frame", "row", "match"),
    [
        ("prices", ("S001", "2026-09-10", 50.0, 1e6, 50.0), "research holdout"),
        ("prices", ("S001", "2026-01-02", 50.0, 1e6, 50.0), "outside development window"),
        ("prices", ("S001", "2014-12-31", 50.0, 1e6, 50.0), "outside development window"),
        ("benchmark", ("SPY", "2026-10-01", 300.0), "research holdout"),
        ("filings", ("H1", "1001", "8-K", "2.02", "2026-10-28T07:30:00-04:00", "2026-10-28"), "research holdout"),
        ("filings", ("H2", "1001", "8-K", "2.02", "2026-01-05T07:30:00-05:00", "2026-01-05"), "outside development window"),
        ("filings", ("H3", "1001", "8-K", "5.02", "2016-03-01T07:30:00-05:00", "2026-10-01"), "research holdout"),
        ("filings", ("H4", "1001", "8-K", "2.02", "2018-12-31T21:30:00-05:00", "2018-12-31"),  # 2019 in UTC
         "outside development window"),
        ("securities", ("S099", "T099", "1099", "Domestic Common Stock", "NYSE", "sector1", "2026-09-15", ""),
         "research holdout"),
        ("securities", ("S098", "T098", "1098", "Domestic Common Stock", "NYSE", "sector1", "2012-01-03", "2026-10-01"),
         "research holdout"),
        ("market_caps", ("S001", "2026-09-10", 1e9), "research holdout"),
    ],
)
def test_holdout_and_2026_rows_are_refused_at_every_stage(tmp_path, frame, row, match):
    frames = inputs()
    if frame == "market_caps":
        frames["market_caps"] = pd.DataFrame(dict(security_id=["S001"], session=[CAL.sessions[5]], market_cap=[1e9]))
    frames[frame] = pd.concat([frames[frame], pd.DataFrame([row], columns=frames[frame].columns)], ignore_index=True)
    state_path, manifest = _register(tmp_path, frames=frames)
    for mode in ("support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match=match):
            _run(tmp_path, mode, manifest)
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out").exists()


def test_a_holdout_scoring_run_is_refused_before_any_read(tmp_path, monkeypatch):
    payload = contract(run_kind=trial.HOLDOUT_RUN)
    state_path, manifest = _register(tmp_path, payload=payload)
    monkeypatch.setattr(trial, "ManifestReader", lambda *a: pytest.fail("data read"))
    for mode in ("validate-contract", "support-audit", "preflight", "fit"):
        with pytest.raises(ValueError, match="pauses holdout_evaluation"):
            _run(tmp_path, mode, manifest)
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [CAMPAIGN], "paused_work": []}))
    with pytest.raises(ValueError, match="not implemented"):
        _run(tmp_path, "fit", manifest)
    assert json.loads(state_path.read_text())["trials"] == [] and not (tmp_path / "artifacts/out").exists()
    repository_policy = json.loads((REPO / "config/research_reset.json").read_text())
    assert "holdout_evaluation" in repository_policy["paused_work"]


@pytest.mark.parametrize(
    ("accepted", "items", "match"),
    [
        ("2016-05-03T00:00:00-04:00", "2.02", "midnight"),  # one midnight row in an otherwise timed file
        ("2016-05-03 07:30:00-04:00", "2.02", "YYYY-MM-DDTHH:MM:SS"),
        ("2016-05-03T07:30:00", "2.02", "YYYY-MM-DDTHH:MM:SS"),
        ("2016-05-03T07:30-04:00", "2.02", "YYYY-MM-DDTHH:MM:SS"),
        ("2016-05-03T03:00:00-04:00", "2.02", "plausible New York window"),
        ("2016-05-03T23:30:00-04:00", "2.02", "plausible New York window"),
        ("2016-05-03T07:30:00-04:00", "2.02,9.01", "separated by ';' only"),
        ("2016-05-03T07:30:00-04:00", "2.02 9.01", "separated by ';' only"),
    ],
)
def test_filing_timestamps_and_items_are_parsed_strictly(tmp_path, accepted, items, match):
    frames = inputs()
    frames["filings"] = pd.concat([frames["filings"], pd.DataFrame(
        [("T1", "1001", "8-K", items, accepted, "2016-05-03")], columns=trial.FILING_COLUMNS)], ignore_index=True)
    state_path, manifest = _register(tmp_path, frames=frames)
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, "support-audit", manifest)
    assert json.loads(state_path.read_text())["trials"] == []


def test_eastern_wall_time_labelled_as_utc_is_caught_by_the_acceptance_hour_check(tmp_path):
    frames = inputs()
    stamps = frames["filings"].accepted_at
    # A vendor wrote 16:30 and 08:00 Eastern wall time with a +00:00 offset: in New York they land at 12:30 and 04:00.
    shifted = stamps.str.replace("T16:30:00", "T12:30:00").str.replace("T07:30:00", "T08:00:00")
    frames["filings"]["accepted_at"] = shifted
    state_path, manifest = _register(tmp_path, frames=frames)
    audit = _run(tmp_path, "support-audit", manifest)
    assert audit["status"] == "blocked_sampling_support"
    assert {"acceptance_hours_expected_peak_missing", "acceptance_hours_implausible_midday_peak"} <= set(audit["blocking_reasons"])
    assert audit["acceptance_hour_histogram_new_york"]["12"] > audit["acceptance_hour_histogram_new_york"]["16"]
    assert _run(tmp_path, "fit", manifest)["status"] == "blocked_sampling_support"
    assert json.loads(state_path.read_text())["trials"] == []


def test_an_invalid_price_blocks_the_preflight_without_a_claim(tmp_path):
    frames = inputs()
    frames["prices"].loc[100, "close_adjusted"] = -1.0
    state_path, manifest = _register(tmp_path, frames=frames)
    preflight = _run(tmp_path, "preflight", manifest)
    assert preflight["status"] == "blocked_price_validated_support" and preflight["reasons"] == ["invalid_price_rows:1"]
    assert _run(tmp_path, "fit", manifest)["status"] == "blocked_price_validated_support"
    assert json.loads(state_path.read_text())["trials"] == []


def test_inadequate_support_blocks_before_the_claim(tmp_path):
    state_path, manifest = _register(tmp_path, payload=contract(support_thresholds__minimum_eligible_events=100_000))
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


def test_market_caps_feed_the_audit_overlap_and_the_reported_tercile(tmp_path):
    frames = inputs()
    prices = frames["prices"]
    frames["market_caps"] = pd.DataFrame(dict(security_id=prices.security_id, session=prices.session,
                                              market_cap=prices.close_unadjusted * 1e6))
    state_path, manifest = _register(tmp_path, frames=frames)
    assert 0 < _run(tmp_path, "support-audit", manifest)["market_cap_top_overlap"] <= 1
    report = _run(tmp_path, "fit", manifest)
    assert set(report["reported_only"]["market_cap_tercile"]) <= {"1", "2", "3", "unavailable"}
    assert len(json.loads(state_path.read_text())["trials"]) == 1


@pytest.mark.parametrize("where", ["/var/lib/ai-trading-bot/research", "REPO/config/out"])
def test_output_directories_that_could_touch_the_running_bot_or_git_are_refused(tmp_path, where):
    _, manifest = _register(tmp_path)
    with pytest.raises(ValueError, match="output directory"):
        _run(tmp_path, "support-audit", manifest, out=Path(where.replace("REPO", str(tmp_path))))


def test_the_repository_root_must_be_the_running_code_s_git_top_level(tmp_path, monkeypatch):
    assert REAL_ROOT_CHECK(REPO) == REPO.resolve()
    copied = tmp_path / "copy"
    state_path, manifest = _register(copied)  # a copied root holding a policy and an unclaimed ledger
    monkeypatch.setattr(trial, "require_repository_root", REAL_ROOT_CHECK)
    monkeypatch.setattr(trial, "ManifestReader", lambda *a, **k: pytest.fail("data read"))
    for mode in ("validate-contract", "support-audit", "fit"):
        with pytest.raises(ValueError, match="not the git top-level of the running code"):
            trial.run(copied, mode=mode, contract_path=Path("config/trial.json"), output_dir=copied / "artifacts/out",
                      data_manifest=manifest)
    assert json.loads(state_path.read_text())["trials"] == [] and not (copied / "artifacts/out").exists()
    with pytest.raises(ValueError, match="not the git top-level"):
        REAL_ROOT_CHECK(REPO / "ai_trading")
    with pytest.raises(ValueError, match="never run against the repository's own ledger"):
        trial._run_stages(REPO, mode="fit", contract_path=EXAMPLE, output_dir=tmp_path / "x", data_manifest=manifest,
                          synthetic_inputs=True)

    def no_git(*args, **kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(trial.subprocess, "run", no_git)
    with pytest.raises(ValueError, match="cannot verify the repository root"):
        REAL_ROOT_CHECK(REPO)


def test_cli_validates_the_example_contract(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/research_reset.json").write_text(json.dumps({"registered_trials": [], "paused_work": [],
                                                                     "holdout_start": POLICY_HOLDOUT[0],
                                                                     "holdout_end": POLICY_HOLDOUT[1]}))
    code = trial.main(["--repository-root", str(tmp_path), "--contract", str(EXAMPLE), "--output-dir",
                       str(tmp_path / "artifacts/v"), "--validate-contract"])
    assert code == 0 and (tmp_path / "artifacts/v/contract_validation.json").is_file()


def test_the_scale_dry_run_runs_the_fit_path_on_a_throwaway_ledger_only(tmp_path):
    before = sorted(p.name for p in (REPO / "artifacts").iterdir()) if (REPO / "artifacts").exists() else []
    result = trial.dry_run_scale(EXAMPLE, tmp_path / "out", securities=60, seed=1)
    root = Path(result["throwaway_root"])
    assert result["status"] == "dry_run_complete" and result["not_a_trial"] is True and result["peak_rss_mb"] > 0
    assert root.parent == (tmp_path / "out").resolve()
    state = json.loads((root / f"artifacts/{trial.DRY_RUN_CAMPAIGN}/campaign_state.json").read_text())
    assert state["contract"]["campaign_id"] == trial.DRY_RUN_CAMPAIGN and len(state["trials"]) == 1
    assert (tmp_path / "out/dry_run_scale.json").is_file()
    after = sorted(p.name for p in (REPO / "artifacts").iterdir()) if (REPO / "artifacts").exists() else []
    assert after == before
    with pytest.raises(SystemExit):
        trial.main(["--repository-root", str(REPO), "--contract", str(EXAMPLE), "--output-dir", str(tmp_path / "x"),
                    "--dry-run-scale"])


def test_the_scale_dry_run_loosens_the_after_release_ceiling_and_keeps_the_count_report_only(tmp_path):
    gates = json.loads(EXAMPLE.read_text())  # the example contract with the draft's gates (count null, share 0.01)
    gates["release_session_rule"]["acceptance_lag_rule"] = trial.LAG_RULE_WITHIN_DEADLINE
    gates["support_thresholds"].update({"maximum_events_with_own_release_in_ranking_window": None,
                                        trial.AFTER_RELEASE_SHARE_KEY: 0.01})
    path = tmp_path / "gates.json"
    path.write_text(json.dumps(gates))
    result = trial.dry_run_scale(path, tmp_path / "out", securities=60, seed=1)
    state = json.loads((Path(result["throwaway_root"]) / f"artifacts/{trial.DRY_RUN_CAMPAIGN}/campaign_state.json").read_text())
    thresholds = state["contract"]["support_thresholds"]
    assert thresholds[trial.AFTER_RELEASE_SHARE_KEY] == 1  # loosened like the other ceilings
    assert thresholds["maximum_events_with_own_release_in_ranking_window"] is None  # still report only
    assert result["status"] == "dry_run_complete"


# --- late acceptances, the dated-existence master and the audit's coverage counts --------------------------

def test_federal_business_days_follow_5_usc_6103_with_observed_days():
    holidays = {date(2016, 1, 1), date(2016, 1, 18), date(2016, 2, 15), date(2016, 5, 30), date(2016, 7, 4),
                date(2016, 9, 5), date(2016, 10, 10), date(2016, 11, 11), date(2016, 11, 24), date(2016, 12, 26)}
    assert trial.federal_holidays(2016) == holidays  # Christmas 2016 fell on a Sunday: observed Monday the 26th
    observed = (date(2015, 7, 3), date(2017, 1, 2), date(2018, 11, 12), date(2021, 12, 31), date(2022, 6, 20),
                date(2021, 6, 18))
    assert not any(trial.is_federal_business_day(day) for day in observed)  # Saturday -> Friday, Sunday -> Monday
    assert trial.is_federal_business_day(date(2020, 6, 19))  # Juneteenth is a federal holiday from 2021 only
    assert trial.is_federal_business_day(date(2016, 3, 25))  # Good Friday: the exchange closes, the government does not
    assert trial.next_federal_business_day(date(2016, 10, 7)) == date(2016, 10, 11)  # over Columbus Day


def test_a_filing_accepted_after_17_30_is_public_at_06_00_on_the_next_federal_business_day():
    late = trial.contract_spec(contract(release_session_rule__late_acceptance_visibility=trial.LATE_ACCEPTANCE_RULE))
    plain = trial.contract_spec(contract())

    def at(text):
        return datetime.fromisoformat(text).replace(tzinfo=NY)
    friday_evening = at("2016-10-07T18:00:00")
    assert trial.public_time(friday_evening, late) == at("2016-10-11T06:00:00")  # Columbus Day skipped
    assert trial.public_time(friday_evening, plain) == friday_evening
    assert trial.public_time(at("2016-10-07T17:30:00"), late) == at("2016-10-07T17:30:00")  # 17:30 itself is in time
    assert trial.public_time(at("2016-10-08T09:00:00"), late) == at("2016-10-11T06:00:00")  # a Saturday acceptance
    for stamp in (at("2016-10-07T08:00:00"), at("2016-10-07T21:59:00"), at("2016-12-23T20:00:00")):
        assert trial.public_time(stamp, late) >= stamp  # it can only delay
    rows = pd.DataFrame([dict(accession="A1", cik="1000", form="8-K", items="2.02", accepted_at=friday_evening,
                              period_of_report="2016-10-07"),
                         dict(accession="A2", cik="1000", form="8-K", items="2.02", accepted_at=at("2017-01-20T16:30:00"),
                              period_of_report="2017-01-20")])
    filings, counts = trial.build_filings(rows, CAL, late)
    monday, tuesday = CAL.on_or_after(date(2016, 10, 10)), CAL.on_or_after(date(2016, 10, 11))
    assert CAL.dates[monday] == date(2016, 10, 10)  # the exchange is open on Columbus Day
    assert int(filings["1000"].visible[0]) == tuesday and int(filings["1000"].release[0]) == tuesday
    assert (counts["late_acceptance_filings_delayed"], counts["late_acceptance_visible_session_moved"],
            counts["late_acceptance_release_session_moved"]) == (1, 1, 1)
    before, plain_counts = trial.build_filings(rows, CAL, plain)
    assert int(before["1000"].visible[0]) == monday and plain_counts["late_acceptance_filings_delayed"] == 0
    assert trial.LATE_ACCEPTANCE_LIMITATION in trial.input_limitations(
        {"securities": {"securities_master_basis": trial.POINT_IN_TIME}}, late)
    assert "executive order are not modelled" in trial.LATE_ACCEPTANCE_LIMITATION


def _dated_existence_frames():
    """The synthetic inputs with one row per security, as the Sharadar TICKERS parser writes them."""
    frames = inputs()
    master = frames["securities"]
    renamed = master.security_id == f"S{RENAMED:03d}"
    master = master[~(renamed & (master.valid_from > "2016-12-31"))].copy()
    master.loc[master.security_id == f"S{RENAMED:03d}", "valid_to"] = ""
    frames["securities"] = master
    return frames


def _dated_existence_manifest(root: Path, payload, frames) -> Path:
    """Synthetic inputs whose securities carry the Sharadar parser's own provenance (dated existence)."""
    spec = trial.contract_spec(payload)
    directory = root / "inputs_dated"
    directory.mkdir(parents=True)
    files = {}
    for name, frame in frames.items():
        files[name] = directory / f"{name}.csv"
        files[name].write_text(frame.to_csv(index=False))
    record = trial.input_provenance(
        adapter=trial.SHARADAR_ADAPTER, contract_sha256=canonical(payload), outputs={"securities": files["securities"]},
        declarations={"securities": dict(securities_master_basis=trial.DATED_EXISTENCE)},
        readings={key: spec.input_readings[key] for key in trial.ADAPTER_READINGS[trial.SHARADAR_ADAPTER]}, details={})
    (directory / "sharadar_provenance.json").write_text(json.dumps(record))
    return trial._manifest_for(directory, files, payload, spec, provenance={"securities": directory / "sharadar_provenance.json"})


def test_a_fit_on_the_dated_existence_master_carries_its_limitation_into_the_report_and_the_claim(tmp_path):
    payload = contract(securities_master__basis=trial.DATED_EXISTENCE)
    frames = _dated_existence_frames()
    state_path, _ = _register(tmp_path, payload, frames)
    manifest = _dated_existence_manifest(tmp_path, payload, frames)
    audit = _run(tmp_path, "support-audit", manifest)
    limitation = [trial.MASTER_LIMITATIONS[trial.DATED_EXISTENCE]]
    assert audit["limitations"] == limitation and audit["securities_master"]["basis"] == trial.DATED_EXISTENCE
    assert audit["edgar_filings_left_out_invalid_header"] is None  # synthetic filings: nothing to report
    # One CIK per security under dated existence: the security-level guard never fires on an unpatched run.
    assert audit["event_statuses"].get("security_already_held", 0) == 0
    assert audit["input_declarations"]["securities"] == dict(securities_master_basis=trial.DATED_EXISTENCE)
    report = _run(tmp_path, "fit", manifest)
    assert report["limitations"] == limitation
    events = pd.read_csv(tmp_path / "artifacts/out/predicted_events.csv", dtype=str)
    assert (events.status == "security_already_held").sum() == 0
    assert json.loads((tmp_path / "artifacts/out/report.json").read_text())["limitations"] == limitation
    reader = trial.ManifestReader(manifest, payload, canonical(payload), trial.contract_spec(payload), holdout=POLICY_HOLDOUT,
                                  synthetic_inputs=True)
    preflight = json.loads((tmp_path / "artifacts/out/preflight.json").read_text())
    bound = trial.evidence_signature(canonical(payload), dict(reader.provenance(), limitations=limitation), preflight["code"])
    trials = json.loads(state_path.read_text())["trials"]
    assert trials[0]["evidence_signature"] == report["signature"] == bound  # the claim is bound to the limitation
    assert bound != trial.evidence_signature(canonical(payload), reader.provenance(), preflight["code"])
    assert json.loads(state_path.read_text())["contract"]["securities_master"]["basis"] == trial.DATED_EXISTENCE


def test_the_audit_counts_coverage_gaps_of_the_dated_existence_master(tmp_path):
    payload = contract(securities_master__basis=trial.DATED_EXISTENCE)
    frames = _dated_existence_frames()
    master = frames["securities"]
    # A security in a listed category whose last recorded exchange is not listed, delisted by development end.
    master.loc[master.security_id == "S003", ["exchange", "valid_to"]] = ["OTC", "2017-06-30"]
    prices = frames["prices"]
    prices = prices[~((prices.security_id == "S003") & (prices.session > "2017-06-30"))]
    # A kept-open security of SHARED_A's CIK whose bars stop: SHARED_A is ambiguous only because of it.
    frames["prices"] = prices[~((prices.security_id == f"S{SHARED_B:03d}") & (prices.session > "2016-06-30"))]
    frames["securities"] = master
    _register(tmp_path, payload, frames)
    audit = _run(tmp_path, "support-audit", _dated_existence_manifest(tmp_path, payload, frames))
    checks = audit["securities_master"]
    assert checks["securities_listed_category_last_exchange_not_listed"] == 1
    assert checks["securities_listed_category_last_exchange_not_listed_delisted"] == 1
    assert audit["ciks_ambiguous_only_by_kept_open_security_without_later_bars"] == 1
    assert 0 <= audit["universe_member_months_without_qualifying_filing_in_prior_400_days"] <= audit["universe_member_months"]
    assert audit["filing_counts"]["late_acceptance_visibility"] == "acceptance_time"


def test_the_audit_blocks_on_universe_companies_never_parsed_or_not_found_at_fetch(tmp_path):
    events, panel, universe = schedule(inputs(), tmp_path=tmp_path)
    assert trial.support_summary(panel, universe, events, SPEC)["edgar_coverage_counted"] is False  # synthetic filings
    starts, scoring = trial.month_starts(CAL), trial.scoring_index(CAL, SPEC)
    month = next(m for m in sorted(universe) if starts[m] >= scoring and len(universe[m]))
    member = int(universe[month][0])
    cik = panel.master.row(member, CAL.dates[starts[month]]).cik
    every = frozenset(row.cik for rows in panel.master.rows.values() for row in rows if row.cik is not None)
    complete = trial.support_summary(dataclasses.replace(panel, parsed_ciks=every), universe, events, SPEC)
    assert complete["universe_member_months_cik_never_parsed"] == complete["universe_member_months_cik_not_found_at_fetch"] == 0
    assert not {"universe_cik_never_parsed", "universe_cik_not_found_at_fetch_share_above_maximum"} & set(
        complete["blocking_reasons"])
    missing = dataclasses.replace(panel, parsed_ciks=every - {cik})
    summary = trial.support_summary(missing, universe, events, SPEC)
    assert summary["universe_member_months_cik_never_parsed"] > 0 and "universe_cik_never_parsed" in summary["blocking_reasons"]
    not_found = dataclasses.replace(missing, ciks_not_found=frozenset({cik}))
    summary = trial.support_summary(not_found, universe, events, SPEC)  # the example allows a share of 0
    assert summary["universe_member_months_cik_never_parsed"] == 0 and summary["universe_member_months_cik_not_found_at_fetch"] > 0
    assert "universe_cik_not_found_at_fetch_share_above_maximum" in summary["blocking_reasons"]
    allowed = trial.support_summary(not_found, universe, events, dataclasses.replace(SPEC, max_not_found_share=1.0))
    assert "universe_cik_not_found_at_fetch_share_above_maximum" not in allowed["blocking_reasons"]


def _co_registrant_frames():
    """Firm 1000's filings also listed under CIK 1001 (a co-registrant), in place of firm 1001's own."""
    frames = inputs()
    filings = frames["filings"]
    copies = filings[filings.cik == "1000"].assign(cik="1001")
    frames["filings"] = pd.concat([filings[filings.cik != "1001"], copies], ignore_index=True)
    return frames


def test_a_co_registrant_release_yields_one_event_for_each_of_two_listed_securities(tmp_path):
    frames = _co_registrant_frames()
    events, panel, _ = schedule(frames, tmp_path=tmp_path)  # the reader accepts one accession under two CIKs
    entered = events[events.status == trial.ENTERED]
    first, second = entered[entered.cik == "1000"], entered[entered.cik == "1001"]
    assert set(first.security_id) == {"S000"} and set(second.security_id) == {"S001"}
    both = set(first.entry_index) & set(second.entry_index)
    assert both  # one release, two events in two related securities
    shared = first[first.entry_index.isin(both)].set_index("entry_index").trigger_accession
    assert (shared == second[second.entry_index.isin(both)].set_index("entry_index").trigger_accession).all()
    frames["filings"] = pd.concat([frames["filings"], frames["filings"].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="same accession twice under one CIK"):
        schedule(frames, tmp_path=tmp_path / "twice")


def test_a_co_registrant_release_never_yields_two_events_for_one_security(tmp_path, monkeypatch):
    _, spec, panel, universe = panel_and_universe(tmp_path, _co_registrant_frames())
    original = panel.master.cik_securities
    s000 = panel.master.index["S000"]

    def both_ciks_map_to_s000(cik, day, spec=None):  # should both CIKs ever map to one security
        return [s000] if cik in ("1000", "1001") else original(cik, day, spec)
    monkeypatch.setattr(panel.master, "cik_securities", both_ciks_map_to_s000)
    events = trial.schedule_events(panel, universe, spec, exit_mode=spec.exit_session)
    entered = events[(events.status == trial.ENTERED) & (events.security_id == "S000")]
    assert len(entered) and not entered.entry_index.duplicated().any()
    spans = sorted(zip(entered.entry_index.astype(int), entered.effective_exit_index.astype(int)))
    assert all(later[0] > earlier[1] for earlier, later in zip(spans, spans[1:]))  # never held twice at once
    assert (events.status == "security_already_held").sum() > 0


# --- the acceptance-lag rule bounded by the Form 8-K filing deadline (draft, 2026-12) --------------------

REGISTERED_CONTRACT = REPO / "config/earnings_announcement_trial_campaign.json"


def _lag_filing(cik, period, accepted):
    stamp = pd.Timestamp(accepted, tz=NY)
    return dict(accession=f"L{cik}-{accepted[:10]}", cik=cik, form="8-K", items="2.02", accepted_at=stamp,
                period_of_report=period)


def test_the_filing_deadline_is_the_fourth_federal_business_day_after_the_report_date():
    assert trial.filing_deadline(date(2016, 10, 3)) == date(2016, 10, 7)  # Monday: Friday
    assert trial.filing_deadline(date(2016, 10, 15)) == date(2016, 10, 20)  # Saturday: counted from Monday
    assert trial.filing_deadline(date(2016, 10, 7)) == date(2016, 10, 14)  # over Columbus Day
    assert trial.filing_deadline(date(2016, 10, 8)) == date(2016, 10, 14)  # Saturday before Columbus Day
    assert trial.filing_deadline(date(2016, 12, 22)) == date(2016, 12, 29)  # over the observed Christmas holiday


def test_the_report_date_dates_a_release_only_within_the_filing_deadline():
    new = trial.contract_spec(contract(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE))
    rows = pd.DataFrame([
        _lag_filing("2001", "2016-10-03", "2016-10-07 07:30"),  # 4 business days: within
        _lag_filing("2002", "2016-10-03", "2016-10-11 07:30"),  # 5 (Columbus Day skipped): beyond
        _lag_filing("2003", "2016-10-07", "2016-10-14 16:30"),  # 4 across the holiday: within
        _lag_filing("2004", "2016-10-07", "2016-10-17 16:30"),  # 5 across the holiday: beyond
        _lag_filing("2005", "2016-10-15", "2016-10-20 07:30"),  # report date on a Saturday: within
        _lag_filing("2006", "2016-10-15", "2016-10-21 07:30"),  # beyond
        _lag_filing("2007", "2016-09-30", "2016-10-20 07:30"),  # a month-end period: beyond
        _lag_filing("2008", "2016-10-20", "2016-10-20 07:30"),  # no lag
    ])
    filings, counts = trial.build_filings(rows, CAL, new)
    session = {cik: int(f.release[0]) for cik, f in filings.items()}
    on = CAL.on_or_after
    assert session["2001"] == on(date(2016, 10, 3)) and session["2003"] == on(date(2016, 10, 7))
    assert session["2005"] == on(date(2016, 10, 17))  # the first session on or after the Saturday
    assert session["2002"] == on(date(2016, 10, 11))  # before-open acceptance: that session's close
    assert session["2004"] == on(date(2016, 10, 18))  # after-close acceptance: the next session's close
    assert session["2006"] == on(date(2016, 10, 21)) and session["2007"] == on(date(2016, 10, 20))
    assert counts["acceptance_lag_filings"] == 3  # the filings beyond the deadline are not lag filings
    assert counts["acceptance_beyond_filing_deadline_filings"] == 4
    assert counts["acceptance_beyond_filing_deadline_month_end_report_dates"] == 1
    old_filings, old_counts = trial.build_filings(rows, CAL, SPEC)  # the registered rule: the report date, always
    assert {cik: int(f.release[0]) for cik, f in old_filings.items() if cik != "2008"} == {
        "2001": on(date(2016, 10, 3)), "2002": on(date(2016, 10, 3)), "2003": on(date(2016, 10, 7)),
        "2004": on(date(2016, 10, 7)), "2005": on(date(2016, 10, 17)), "2006": on(date(2016, 10, 17)),
        "2007": on(date(2016, 9, 30))}
    assert old_counts["acceptance_lag_filings"] == 7


def test_a_co_registrant_filing_beyond_the_deadline_is_dated_alike_and_counted_per_cik():
    new = trial.contract_spec(contract(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE))
    row = _lag_filing("2001", "2016-09-30", "2016-10-20 07:30")
    rows = pd.DataFrame([row, dict(row, cik="2002")])
    filings, counts = trial.build_filings(rows, CAL, new)
    assert int(filings["2001"].release[0]) == int(filings["2002"].release[0]) == CAL.on_or_after(date(2016, 10, 20))
    assert counts["acceptance_beyond_filing_deadline_filings"] == 2  # filing counts count a co-registrant row per CIK


def test_the_support_audit_reports_filings_beyond_the_deadline_only_under_the_new_rule(tmp_path):
    frames = inputs()
    late = dict(accession="LATE-1", cik="1000", form="8-K", items="2.02",
                accepted_at=datetime(2017, 3, 1, 7, 30, tzinfo=NY).isoformat(), period_of_report="2017-01-31")
    frames["filings"] = pd.concat([frames["filings"], pd.DataFrame([late])], ignore_index=True)
    payload = contract(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE)
    events, panel, universe = schedule(frames, payload, tmp_path=tmp_path / "new")
    summary = trial.support_summary(panel, universe, events, trial.contract_spec(payload))
    assert summary["acceptance_lag_rule"] == trial.LAG_RULE_WITHIN_DEADLINE
    assert summary["filing_counts"]["acceptance_beyond_filing_deadline_filings"] >= 1
    assert summary["filing_counts"]["acceptance_beyond_filing_deadline_month_end_report_dates"] >= 1
    beyond = summary["filing_counts"]["acceptance_beyond_filing_deadline_filings"]
    assert summary["acceptance_beyond_filing_deadline_share"] == beyond / summary["filing_counts"]["qualifying_filings"]
    events, panel, universe = schedule(frames, tmp_path=tmp_path / "old")
    old = trial.support_summary(panel, universe, events, SPEC)
    assert old["filing_counts"]["acceptance_lag_filings"] == summary["filing_counts"]["acceptance_lag_filings"] + beyond


def test_the_registered_contract_keeps_its_dating_rule_and_still_validates():
    registered = json.loads(REGISTERED_CONTRACT.read_text())
    assert registered["release_session_rule"]["acceptance_lag_rule"] == trial.LAG_RULE_ALWAYS
    spec = trial.contract_spec(registered)
    assert spec.lag_rule == trial.LAG_RULE_ALWAYS and registered["status"] == "registered"
    trial.check_contract_holdout(registered, POLICY_HOLDOUT)



def test_a_filing_accepted_after_17_30_on_its_deadline_day_is_within_the_deadline():
    new = trial.contract_spec(contract(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE))
    rows = pd.DataFrame([_lag_filing("2001", "2016-10-03", "2016-10-07 18:00")])  # deadline Friday 2016-10-07, evening
    filings, counts = trial.build_filings(rows, CAL, new)
    # Its EDGAR filing date would be the next business day, but the rule compares the New York acceptance date.
    assert int(filings["2001"].release[0]) == CAL.on_or_after(date(2016, 10, 3))
    assert counts["acceptance_lag_filings"] == 1 and counts["acceptance_beyond_filing_deadline_filings"] == 0


def test_a_report_date_after_the_acceptance_date_is_dated_from_the_acceptance_under_both_rules():
    new = trial.contract_spec(contract(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE))
    rows = pd.DataFrame([_lag_filing("2001", "2016-10-12", "2016-10-07 07:30")])
    for spec in (new, SPEC):
        filings, counts = trial.build_filings(rows, CAL, spec)
        assert int(filings["2001"].release[0]) == CAL.on_or_after(date(2016, 10, 7))
        assert counts["acceptance_lag_filings"] == 0
        assert counts.get("acceptance_beyond_filing_deadline_filings", 0) == 0


# Generated by running the support audit's pure core on this module's synthetic fixture with the runner as it was on
# main at 0a7905293 (before the deadline-bounded rule existed). The registered rule must reproduce it exactly: the
# filing counts as a literal, the whole support summary through a hash of its canonical JSON.
MAIN_0A7905293_FILING_COUNTS = {
    "acceptance_lag_filings": 37, "ciks_with_filings": 49, "late_acceptance_filings_delayed": 0,
    "late_acceptance_release_session_moved": 0, "late_acceptance_visibility": "acceptance_time",
    "late_acceptance_visible_session_moved": 0, "qualifying_filings": 784}
MAIN_0A7905293_SUMMARY_SHA256 = "971f1cc0531d4a84c81ca48e95b360517051486bad9e849c18045f58772371ab"


def test_the_registered_rule_reproduces_main_s_filing_counts_and_support_summary_exactly(tmp_path):
    events, panel, universe = schedule(inputs(), tmp_path=tmp_path)
    counts = {k: v for k, v in panel.filing_counts.items() if k != "acceptance_hour_histogram_new_york"}
    assert counts == MAIN_0A7905293_FILING_COUNTS
    summary = trial.support_summary(panel, universe, events, SPEC)
    digest_ = hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()
    assert digest_ == MAIN_0A7905293_SUMMARY_SHA256


# --- the re-registration draft's thresholds (owner decisions after seeing 0.1138 and 3) ------------------

NEW_RULE = dict(release_session_rule__acceptance_lag_rule=trial.LAG_RULE_WITHIN_DEADLINE)


DRAFT_CEILING = 0.01  # the owner's blind choice of 2026-12-07 for the clean lower bound


def _ceiling_spec(share, count=None, **changes):
    """A contract under the deadline-bounded rule with the after-release share ceiling (and, by default, the
    ranking-window count reported only), as in the re-registration draft."""
    payload = contract(**NEW_RULE, support_thresholds__maximum_events_with_own_release_in_ranking_window=count, **changes)
    payload["support_thresholds"][trial.AFTER_RELEASE_SHARE_KEY] = share
    return trial.contract_spec(payload)


def test_a_contract_states_at_least_one_gate_on_entries_after_the_release():
    assert trial.AFTER_RELEASE_SHARE_KEY == "maximum_share_events_release_session_before_entry_session_filing_not_visible"
    assert SPEC.max_own_release_in_window == 0 and SPEC.max_after_release_share is None  # registered: count 0, no key
    draft = _ceiling_spec(DRAFT_CEILING)  # the draft: count null (report only), share ceiling 0.01
    assert draft.max_own_release_in_window is None and draft.max_after_release_share == DRAFT_CEILING
    both = _ceiling_spec(DRAFT_CEILING, count=0)  # both gates may be stated
    assert both.max_own_release_in_window == 0 and both.max_after_release_share == DRAFT_CEILING
    assert _ceiling_spec(0).max_after_release_share == 0 and _ceiling_spec(1).max_after_release_share == 1
    with pytest.raises(ValueError, match="at least one gate on entries after the release"):
        trial.contract_spec(contract(**NEW_RULE, support_thresholds__maximum_events_with_own_release_in_ranking_window=None))
    with pytest.raises(ValueError, match="at least one gate on entries after the release"):
        trial.contract_spec(contract(support_thresholds__maximum_events_with_own_release_in_ranking_window=None))
    registered_rule = contract()  # the events the share limits are counted under the deadline-bounded rule only
    registered_rule["support_thresholds"][trial.AFTER_RELEASE_SHARE_KEY] = DRAFT_CEILING
    with pytest.raises(ValueError, match="needs release_session_rule.acceptance_lag_rule"):
        trial.contract_spec(registered_rule)
    for bad in (1.5, -0.01, "0.01", True):
        with pytest.raises((ValueError, TypeError)):
            _ceiling_spec(bad)
    with pytest.raises(ValueError):
        _ceiling_spec(DRAFT_CEILING, count=-1)


def test_a_null_lag_ceiling_reports_the_share_and_never_blocks(tmp_path):
    payload = contract(support_thresholds__maximum_acceptance_lag_share=None)
    spec = trial.contract_spec(payload)
    assert spec.max_lag_share is None
    events, panel, universe = schedule(inputs(), payload, tmp_path=tmp_path)
    summary = trial.support_summary(panel, universe, events, spec)
    assert summary["acceptance_lag_share"] > 0 and summary["minimum_required"]["maximum_acceptance_lag_share"] is None
    assert "acceptance_lag_share_above_maximum" not in summary["blocking_reasons"]
    strict = trial.support_summary(panel, universe, events, dataclasses.replace(spec, max_lag_share=0.0))
    assert "acceptance_lag_share_above_maximum" in strict["blocking_reasons"]  # the same panel blocks under a number


def _date_next_release(panel, events, position, by_report):
    """Mark how the event's next release was dated: from the period of report or from the acceptance time."""
    cik, k = str(events.at[position, "cik"]), int(events.at[position, "release_ordinal"])
    f = panel.filings[cik]
    flags = list(f.dated_by_report)
    flags[f.kept[k]] = by_report
    panel.filings[cik] = dataclasses.replace(f, dated_by_report=tuple(flags))


def _events_with_cases(tmp_path):
    """Synthetic events with every eligible event made ordinary (release and filing three sessions after entry), then
    five cases set by hand on five eligible events."""
    events, panel, universe = schedule(inputs(), contract(**NEW_RULE), tmp_path=tmp_path)
    events = events.copy()
    eligible = events.index[(events.status == trial.ENTERED) & (events.weight > 0)]
    entry = events.loc[eligible, "entry_index"].astype(int)
    events.loc[eligible, "next_release_index"] = entry + 3
    events.loc[eligible, "next_release_visible_index"] = entry + 3
    windows, starts = trial.universe_windows(CAL, SPEC), trial.month_starts(CAL)
    mid = [i for i in eligible if int(events.at[i, "entry_index"]) - starts[str(events.at[i, "entry_session"])[:7]] >= 5]
    first, second, third, fourth, fifth = mid[:5]
    e1 = int(events.at[first, "entry_index"])  # mid-month: released two sessions before entry, filed after it
    events.loc[first, ["next_release_index", "next_release_visible_index"]] = [e1 - 2, e1 + 1]
    window = windows[str(events.at[second, "entry_session"])[:7]]  # month boundary: released in the ranking window
    events.loc[second, ["next_release_index", "next_release_visible_index"]] = [window[1],
                                                                                 int(events.at[second, "entry_index"]) + 1]
    e3 = int(events.at[third, "entry_index"])  # released on the entry session itself, filed the next
    events.loc[third, ["next_release_index", "next_release_visible_index"]] = [e3, e3 + 1]
    e4 = int(events.at[fourth, "entry_index"])  # normal: released and filed after entry
    events.loc[fourth, ["next_release_index", "next_release_visible_index"]] = [e4 + 2, e4 + 2]
    e5 = int(events.at[fifth, "entry_index"])  # released on the entry session per its report date, filed the next
    events.loc[fifth, ["next_release_index", "next_release_visible_index"]] = [e5, e5 + 1]
    for position, by_report in ((first, True), (second, True), (third, False), (fourth, False), (fifth, True)):
        _date_next_release(panel, events, position, by_report)
    return events, panel, universe, len(eligible)


def test_entries_after_the_release_but_before_the_filing_are_counted_under_the_new_rule(tmp_path):
    events, panel, universe, eligible = _events_with_cases(tmp_path)
    summary = trial.support_summary(panel, universe, events, trial.contract_spec(contract(**NEW_RULE)))
    prefix = "events_entered_after_release_before_filing_visible"
    assert summary[prefix] == 4  # mid-month, month boundary, and two on the entry session
    assert summary[f"{prefix}_share"] == 4 / eligible
    assert summary[f"{prefix}_on_entry_session"] == 2
    assert summary[f"{prefix}_in_ranking_window"] == 1
    # By how the release was dated: on the entry session, an acceptance-time date means the filing was public before
    # the close (bought after the news); a report date leaves the time of day unknown.
    assert (summary[f"{prefix}_release_dated_from_acceptance"], summary[f"{prefix}_release_dated_from_report_date"]) == (1, 3)
    assert (summary[f"{prefix}_on_entry_session_release_dated_from_acceptance"],
            summary[f"{prefix}_on_entry_session_release_dated_from_report_date"]) == (1, 1)
    # The clean lower bound: release session strictly before the entry session.
    assert summary["events_release_session_before_entry_session_filing_not_visible"] == 2
    assert summary["events_release_session_before_entry_session_filing_not_visible_share"] == 2 / eligible
    assert summary["events_with_own_release_in_ranking_window"] == 1  # the two numbers reconcile
    old = trial.support_summary(panel, universe, events, SPEC)
    assert not any(key.startswith(("events_entered_after_release", "events_release_session_before")) for key in old)


def _events_with_lower_bound(tmp_path, eligible_wanted, flagged):
    """Synthetic events cut to ``eligible_wanted`` eligible events (weight 0 for the rest), all ordinary except
    ``flagged`` of them released mid-month two sessions before entry and filed the session after entry. Those
    releases are dated from their period of report: only such a release can fall before the entry session while its
    filing is not yet visible (see the test that schedules both kinds of filing)."""
    events, panel, universe = schedule(inputs(), contract(**NEW_RULE), tmp_path=tmp_path)
    events = events.copy()
    eligible = list(events.index[(events.status == trial.ENTERED) & (events.weight > 0)])
    assert len(eligible) > eligible_wanted
    events.loc[eligible[eligible_wanted:], "weight"] = 0.0
    eligible = eligible[:eligible_wanted]
    entry = events.loc[eligible, "entry_index"].astype(int)
    events.loc[eligible, "next_release_index"] = entry + 3
    events.loc[eligible, "next_release_visible_index"] = entry + 3
    starts = trial.month_starts(CAL)
    mid = [i for i in eligible if int(events.at[i, "entry_index"]) - starts[str(events.at[i, "entry_session"])[:7]] >= 5]
    for position in mid[:flagged]:
        e = int(events.at[position, "entry_index"])
        events.loc[position, ["next_release_index", "next_release_visible_index"]] = [e - 2, e + 1]
        _date_next_release(panel, events, position, True)
    return events, panel, universe


def _one_firm_under_the_new_rule(tmp_path, *extra_rows):
    """The one-firm history under the deadline-bounded rule, scheduled for real; the event of the fifth release and
    the support summary over all events (only this firm has filings)."""
    payload = contract(**NEW_RULE)
    frames = inputs()
    rows = [_filing(f"X{k}", stamp) for k, stamp in enumerate(HISTORY)] + list(extra_rows)
    frames["filings"] = pd.DataFrame(rows, columns=trial.FILING_COLUMNS)
    events, panel, universe = schedule(frames, payload, tmp_path=tmp_path)
    row = events[(events.cik == "1000") & (events.release_ordinal == 4)].iloc[0]
    return row, panel, trial.support_summary(panel, universe, events, trial.contract_spec(payload))


def test_only_a_release_dated_from_its_period_of_report_can_fall_in_the_lower_bound(tmp_path):
    base, _, _ = _one_firm_under_the_new_rule(tmp_path / "base")
    assert base.status == trial.ENTERED
    e = int(base.entry_index)
    lower = "events_release_session_before_entry_session_filing_not_visible"
    prefix = "events_entered_after_release_before_filing_visible"
    # Released (period of report) the session before entry, filed before the next open: inside the deadline, so dated
    # by the report date; the entry decision could not see it.
    report = _filing("X9", _at(e + 1, time(7, 0)), period=CAL.dates[e - 1].isoformat())
    row, panel, summary = _one_firm_under_the_new_rule(tmp_path / "report", report)
    assert row.status == trial.ENTERED
    assert (int(row.next_release_index), int(row.next_release_visible_index)) == (e - 1, e + 1)
    f = panel.filings["1000"]
    assert f.dated_by_report[f.kept[int(row.release_ordinal)]]
    assert summary[lower] == 1 and summary[f"{prefix}_release_dated_from_report_date"] == 1
    # Dated from the acceptance time, a filing is visible by the session after R, so R < entry < visible cannot occur:
    # wherever it is accepted, it never counts in the lower bound.
    for label, accepted in (("before_open_day_before", _at(e - 1, time(7, 0))),
                            ("after_close_day_before", _at(e - 1, time(17, 0))),
                            ("before_decision_entry_day", _at(e, time(9, 0))),
                            ("after_decision_entry_day", _at(e, time(15, 50))),
                            ("before_open_day_after", _at(e + 1, time(7, 0)))):
        _, _, summary = _one_firm_under_the_new_rule(tmp_path / label, _filing("X9", accepted))
        assert summary[lower] == 0, label
        assert summary[f"{prefix}_release_dated_from_report_date"] == 0, label
    _, _, after_news = _one_firm_under_the_new_rule(tmp_path / "after_news", _filing("X9", _at(e, time(15, 50))))
    assert after_news[f"{prefix}_on_entry_session_release_dated_from_acceptance"] == 1  # bought after the news,
    assert after_news[lower] == 0  # and outside the gate: a stated limit of the lower bound
    # A period of report beyond the four-business-day deadline dates the release from the acceptance time instead.
    stale = _filing("X9", _at(e + 1, time(7, 0)), period=CAL.dates[e - 10].isoformat())
    row, _, summary = _one_firm_under_the_new_rule(tmp_path / "stale", stale)
    assert int(row.next_release_index) == e + 1 and summary[lower] == 0


@pytest.mark.parametrize(("flagged", "blocks"), [(4, False), (5, True)])
def test_the_after_release_share_ceiling_passes_at_one_percent_and_blocks_just_above(tmp_path, flagged, blocks):
    events, panel, universe = _events_with_lower_bound(tmp_path, 400, flagged)
    spec = _ceiling_spec(DRAFT_CEILING, support_thresholds__eligible_event_definition="entered_with_positive_weight")
    summary = trial.support_summary(panel, universe, events, spec)  # eligible as in the draft: positive weight
    assert summary["eligible_events"] == 400
    assert summary["events_release_session_before_entry_session_filing_not_visible"] == flagged
    assert summary["events_release_session_before_entry_session_filing_not_visible_share"] == flagged / 400
    assert summary["minimum_required"][trial.AFTER_RELEASE_SHARE_KEY] == DRAFT_CEILING
    assert ("entries_after_release_share_above_maximum" in summary["blocking_reasons"]) is blocks  # 4/400 = 0.01 passes


def test_under_the_draft_the_ranking_window_count_is_reported_and_does_not_block(tmp_path):
    events, panel, universe, eligible = _events_with_cases(tmp_path)
    draft = trial.support_summary(panel, universe, events, _ceiling_spec(DRAFT_CEILING))
    assert draft["events_with_own_release_in_ranking_window"] == 1  # the month-boundary case, reported
    assert draft["minimum_required"]["maximum_events_with_own_release_in_ranking_window"] is None
    assert draft["events_release_session_before_entry_session_filing_not_visible_share"] == 2 / eligible <= DRAFT_CEILING
    assert "own_release_inside_ranking_window" not in draft["blocking_reasons"]
    assert "entries_after_release_share_above_maximum" not in draft["blocking_reasons"]
    count = trial.support_summary(panel, universe, events, _ceiling_spec(DRAFT_CEILING, count=0))  # both gates stated
    assert "own_release_inside_ranking_window" in count["blocking_reasons"]
    registered = trial.support_summary(panel, universe, events, SPEC)  # the registered count ceiling of 0
    assert "own_release_inside_ranking_window" in registered["blocking_reasons"]
    assert trial.AFTER_RELEASE_SHARE_KEY not in registered["minimum_required"]
    assert "entries_after_release_share_above_maximum" not in registered["blocking_reasons"]


def test_a_support_audit_runs_end_to_end_on_a_contract_with_the_after_release_ceiling(tmp_path):
    payload = contract(**NEW_RULE, support_thresholds__maximum_events_with_own_release_in_ranking_window=None,
                       support_thresholds__maximum_acceptance_lag_share=None)
    payload["support_thresholds"][trial.AFTER_RELEASE_SHARE_KEY] = DRAFT_CEILING
    state_path, manifest = _register(tmp_path, payload)
    audit = _run(tmp_path, "support-audit", manifest)
    assert audit["minimum_required"][trial.AFTER_RELEASE_SHARE_KEY] == DRAFT_CEILING
    assert audit["minimum_required"]["maximum_events_with_own_release_in_ranking_window"] is None
    assert audit["minimum_required"]["maximum_acceptance_lag_share"] is None
    assert "events_with_own_release_in_ranking_window" in audit and audit["acceptance_lag_rule"] == trial.LAG_RULE_WITHIN_DEADLINE
    assert "events_release_session_before_entry_session_filing_not_visible_share" in audit
    assert "own_release_inside_ranking_window" not in audit["blocking_reasons"]
    assert "acceptance_lag_share_above_maximum" not in audit["blocking_reasons"]
    assert json.loads((tmp_path / "artifacts/out/support_audit.json").read_text())["status"] == audit["status"]
    assert json.loads(state_path.read_text())["trials"] == []
