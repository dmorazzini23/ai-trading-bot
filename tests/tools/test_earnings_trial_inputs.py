"""The earnings trial's holdout guard, its draft contract and its offline vendor parsers, on synthetic files only."""
from __future__ import annotations

import dataclasses
import hashlib
import http.client
import io
import json
import logging
import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
from datetime import time, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ai_trading.config.research_policy import holdout_window
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools import earnings_trial_edgar_fetch as fetch
from ai_trading.tools import earnings_trial_edgar_probe as probe
from ai_trading.tools import earnings_trial_manifest as manifest_writer
from ai_trading.tools import earnings_trial_sharadar as sharadar
from ai_trading.tools import earnings_trial_sharadar_funds as funds

REPO = Path(__file__).resolve().parents[2]
POLICY = REPO / "config/research_reset.json"
EXAMPLE = REPO / "tests/fixtures/earnings_preannouncement_trial/example_contract.json"
DRAFT = REPO / "docs/drafts/EARNINGS_ANNOUNCEMENT_TRIAL_CONTRACT_DRAFT.json"
HOLDOUT = trial.policy_holdout(REPO)
# Still null in the draft after the December 5 settlement (decision sheet section 3): the registration date and IR1.
OPEN_FIELDS = {"campaign_id"}
# Test-only stand-ins for the open items, so the approved values can be checked against the runner; none is a choice.
STAND_INS = {"campaign_id": "earnings_announcement_trial_test"}
REAL_ROOT_CHECK = trial.require_repository_root


@pytest.fixture(autouse=True)
def _temporary_repository_roots(monkeypatch):
    """The parsers' CLIs and the runner run against temporary roots here; the real check has its own tests."""
    monkeypatch.setattr(trial, "require_repository_root", lambda root: Path(root).resolve())


def dated_example():
    """The example contract naming the dated-existence master basis the Sharadar parser declares."""
    payload = example()
    payload["securities_master"] = {"basis": trial.DATED_EXISTENCE}
    return payload


def _set(payload, path, value):
    *parents, leaf = path.split(".")
    for part in parents:
        payload = payload[part]
    payload[leaf] = value


def example():
    payload = json.loads(EXAMPLE.read_text())
    payload.pop("example_notice")
    payload["status"] = "registered"
    return payload


def draft_with_stand_ins():
    payload = json.loads(DRAFT.read_text())
    for path, value in STAND_INS.items():
        _set(payload, path, value)
    return payload


def _policy(root: Path, **fields):
    (root / "config").mkdir(parents=True, exist_ok=True)
    policy = {"registered_trials": [], "paused_work": ["holdout_evaluation"], "holdout_start": HOLDOUT[0],
              "holdout_end": HOLDOUT[1]} | fields
    (root / "config/research_reset.json").write_text(json.dumps({k: v for k, v in policy.items() if v is not None}))


def _reader(directory: Path, frames: dict[str, pd.DataFrame | Path], payload=None, provenance=None):
    """A manifest reader over the given frames (or parser output files with their ``provenance`` records); missing
    inputs are header-only files with synthetic provenance."""
    payload = payload or example()
    spec = trial.contract_spec(payload)
    directory.mkdir(parents=True, exist_ok=True)
    columns = dict(prices=trial.PRICE_COLUMNS, securities=trial.SECURITY_COLUMNS, filings=trial.FILING_COLUMNS,
                   benchmark=trial.BENCHMARK_COLUMNS)
    files = {}
    for name, header in columns.items():
        source = frames.get(name)
        path = directory / f"{name}.csv"
        if isinstance(source, Path):
            if source.resolve() != path.resolve():
                shutil.copyfile(source, path)
        else:
            (source if source is not None else pd.DataFrame(columns=header)).to_csv(path, index=False)
        files[name] = path
    records = {}
    for name, record in (provenance or {}).items():
        records[name] = directory / record.name
        if record.resolve() != records[name].resolve():
            shutil.copyfile(record, records[name])
    manifest = trial._manifest_for(directory, files, payload, spec, provenance=records)
    return trial.ManifestReader(manifest, payload, trial.contract_hash(payload), spec, holdout=HOLDOUT,
                                synthetic_inputs=True), spec


# --- task 2: the holdout guard --------------------------------------------------------------------------

def test_the_holdout_window_is_read_from_the_repository_policy():
    stated = json.loads(POLICY.read_text())
    start, end = holdout_window(POLICY)
    assert (start.isoformat(), end.isoformat()) == (stated["holdout_start"], stated["holdout_end"]) == HOLDOUT


@pytest.mark.parametrize(("fields", "match"), [
    ({"holdout_start": None}, "must state holdout_start"),
    ({"holdout_end": None}, "must state holdout_end"),
    ({"holdout_end": "December 8"}, "ISO date"),
    ({"holdout_start": "2026-12-09"}, "after holdout_end"),
])
def test_a_policy_without_a_usable_holdout_window_fails_fast(tmp_path, fields, match):
    _policy(tmp_path, **fields)
    with pytest.raises(ValueError, match=match):
        trial.policy_holdout(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    with pytest.raises(ValueError, match=match):
        trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/trial.json"),
                  output_dir=tmp_path / "artifacts/out")


def test_rows_touching_the_holdout_are_refused_and_the_approved_scoring_window_passes():
    start, end = holdout_window(POLICY)
    for day in (start, end, start + (end - start) / 2):
        with pytest.raises(trial.HoldoutRowRefused, match="research holdout"):
            trial.refuse_holdout_rows(pd.Series(["2016-01-04", day.isoformat()]), HOLDOUT, "test")
    with pytest.raises(trial.HoldoutRowRefused):
        trial.refuse_holdout_rows(pd.Series([f"{start.isoformat()}T07:30:00-04:00"]), HOLDOUT, "test")
    for day in (start - timedelta(days=1), end + timedelta(days=1)):  # outside the holdout: the window check's job
        trial.refuse_holdout_rows(pd.Series([day.isoformat()]), HOLDOUT, "test")

    approved = draft_with_stand_ins()
    trial.check_contract_holdout(approved, HOLDOUT)
    every_day = pd.date_range(approved["release_history_start"], approved["development_end"]).strftime("%Y-%m-%d")
    trial.refuse_holdout_rows(pd.Series(every_day), HOLDOUT, "approved scoring window")
    assert approved["scoring_start"] == "2005-04-01" and approved["development_end"] == "2025-12-31"

    with pytest.raises(ValueError, match="differs from the config/research_reset.json holdout"):
        trial.check_contract_holdout(approved | {"holdout_start": "2026-09-10"}, HOLDOUT)
    with pytest.raises(ValueError, match="before the holdout starts"):
        trial.check_contract_holdout(approved | {"development_end": HOLDOUT[0]}, HOLDOUT)


def test_the_reader_refuses_a_holdout_row_before_reading_any_value(tmp_path):
    # The holdout row's values are not numbers: reading them would fail differently, so only the date was read.
    prices = pd.DataFrame([("S1", "2016-01-04", "50", "1000", "50"), ("S1", HOLDOUT[0], "x", "y", "z")],
                          columns=trial.PRICE_COLUMNS)
    with pytest.raises(trial.HoldoutRowRefused, match="prices.session"):  # every file is date-scanned when it is opened
        _reader(tmp_path / "a", {"prices": prices})
    # A filing written on the day before the holdout but accepted inside it in UTC is refused too.
    filings = pd.DataFrame([("A1", "1001", "8-K", "2.02", f"{(pd.Timestamp(HOLDOUT[0]) - pd.Timedelta(days=1)).date()}"
                             "T22:30:00-04:00", "2016-01-04")], columns=trial.FILING_COLUMNS)
    with pytest.raises(trial.HoldoutRowRefused, match="filings.accepted_at"):
        _reader(tmp_path / "b", {"filings": filings})


@pytest.mark.parametrize(("frame", "row", "match"), [
    ("prices", ("S1", "09/15/2026", "x", "y", "z"), "prices.session must be a strict ISO date"),
    ("prices", ("S1", "2016-02-30", "x", "y", "z"), "not a real calendar date"),
    ("prices", ("S1", "", "x", "y", "z"), "prices.session is blank"),
    ("prices", ("S1", "2016-01-04 ", "x", "y", "z"), "strict ISO date"),
    ("benchmark", ("SPY", "20160105", "x"), "benchmark.session must be a strict ISO date"),
    ("securities", ("S1", "T1", "1001", "x", "x", "x", "", ""), "securities.valid_from is blank"),
    ("securities", ("S1", "T1", "1001", "x", "x", "x", "2016-01-04", "9/15/2026"), "securities.valid_to must be"),
    ("filings", ("A1", "x", "x", "x", "09/15/2026 16:30", "2016-01-04"), "filings.accepted_at must be a strict ISO timestamp"),
    ("filings", ("A1", "x", "x", "x", "2016-01-04T16:30:00-04:00", ""), "filings.period_of_report is blank"),
])
def test_a_non_iso_or_blank_date_is_refused_before_any_value_is_read(tmp_path, frame, row, match):
    """The other values of the bad row are not numbers or codes: reading them would fail differently."""
    good = dict(prices=("S1", "2016-01-04", "50", "1000", "50"), benchmark=("SPY", "2016-01-04", "200"),
                securities=("S1", "T1", "1001", "Domestic Common Stock", "NYSE", "", "2016-01-04", ""),
                filings=("A0", "1001", "8-K", "2.02", "2016-01-04T07:30:00-05:00", "2016-01-04"))
    columns = dict(prices=trial.PRICE_COLUMNS, benchmark=trial.BENCHMARK_COLUMNS, securities=trial.SECURITY_COLUMNS,
                   filings=trial.FILING_COLUMNS)
    with pytest.raises(trial.DateFormatRefused, match=match):
        _reader(tmp_path, {frame: pd.DataFrame([good[frame], row], columns=columns[frame])})


def test_the_parsers_refuse_a_non_iso_or_blank_date_before_any_other_value(tmp_path):
    with pytest.raises(trial.DateFormatRefused, match="SEP.date must be a strict ISO date"):  # once dropped as "early"
        sharadar.write_inputs(_sharadar_dir(tmp_path / "a", SEP_ROWS + [("AAA", "09/15/2026", "x", "x", "x", "x", "x")]),
                              tmp_path / "out", _sharadar_settings())
    with pytest.raises(trial.DateFormatRefused, match="SEP.date is blank"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "b", SEP_ROWS + [("AAA", "", "x", "x", "x", "x", "x")]),
                              tmp_path / "out", _sharadar_settings())
    tickers = TICKERS.copy()
    tickers.loc[2, "lastpricedate"] = "01/06/2015"
    with pytest.raises(trial.DateFormatRefused, match="TICKERS.lastpricedate"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "c", tickers=tickers), tmp_path / "out", _sharadar_settings())
    for k, (bad, match) in enumerate(((("0000000001-16-000009", {"not": "a form"}, "2.02", "09/15/2026 16:30", "2016-05-03"), "acceptanceDateTime"),
                       (("0000000001-16-000009", {"not": "a form"}, "2.02", None, "2016-05-03"), "acceptanceDateTime is blank"),
                       (("0000000001-16-000009", {"not": "a form"}, "2.02", "2016-02-30T20:30:00.000Z", ""), "real calendar"),
                       (("0000000001-16-000009", {"not": "a form"}, "2.02", "2016-05-03T20:30:00.000Z", "05/03/2016"),
                        "reportDate must be a strict ISO date"))):
        with pytest.raises(trial.DateFormatRefused, match=match):
            edgar.write_filings(_edgar_dir(tmp_path / f"e{k}", MAIN_ROWS[:1] + [bad]), tmp_path / "out", _edgar_settings())


def test_validate_contract_reports_the_policy_window_and_refuses_a_contract_that_differs(tmp_path):
    _policy(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    result = trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/trial.json"),
                       output_dir=tmp_path / "artifacts/out")
    assert result["holdout_window"] == dict(start=HOLDOUT[0], end=HOLDOUT[1], source="config/research_reset.json")
    _policy(tmp_path, holdout_end="2026-12-31")
    with pytest.raises(ValueError, match="differs from the config/research_reset.json holdout"):
        trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/trial.json"),
                  output_dir=tmp_path / "artifacts/out")


# --- task 1: the draft contract ---------------------------------------------------------------------

def test_the_draft_contract_holds_the_approved_values_and_only_the_open_items_are_missing():
    payload = json.loads(DRAFT.read_text())
    assert payload["status"] == "draft_not_registered" and "NOT REGISTERED" in payload["draft_notice"]
    assert set(trial.missing_fields(payload)) == OPEN_FIELDS
    spec = trial.contract_spec(draft_with_stand_ins())  # the approved values are consistent with the runner
    approved = dict(window="B", scoring_start="2005-04-01", release_history_start="2004-08-23", development_end="2025-12-31",
                    provider="sec_edgar", items=("2.02",), forms=("8-K",), exit_session="close_of_R", entry_offset=6,
                    time_stop=5, slot_weight=0.01, min_one_session_share=None, max_lag_share=0.10, so_wang=True,
                    visibility="accepted_strictly_before_decision_time", missing_bar_rule="median_over_available_bars_in_window",
                    dedupe_anchor="last_kept_release", dedupe_boundary="ignore_if_fewer_days_than_dedupe_days",
                    close_basis="actual_session_close", fractional_gap="ceil",
                    ambiguity_scope="securities_in_universe_categories_and_exchanges", recent_basis="any_qualifying_filing",
                    exits_free_capacity=True, zero_weight_blocks_reentry=False, ew_month="month_of_interval_start_session",
                    missing_member_return="carry_at_last_close", quantile_method="linear", capture_basis="detection_session",
                    eligible_definition="entered_with_positive_weight", basket_window_end="entry_session_close",
                    label_rule="only_when_other_criteria_pass",
                    alternatives=("close_of_R_plus_1", "close_of_P_minus_1_or_earlier_detection"),
                    trailing_end="prior_session_close", breakpoints="universe_cross_section_on_entry_session",
                    prior_return_sessions=252, abnormal_benchmark="universe_members_without_release_within_window",
                    non_announcer_window=5, cluster_of="exit_session", annualization=252, size=500,
                    min_scoring_sessions=4800, min_supported_years=19, min_eligible_events=30000,
                    min_executed_events=25000, min_positive_years=14, decay_period=("2016-01-01", "2025-12-31"),
                    replicates=10000, basket_size=30, second_universe_size=300,
                    # section 3, settled by recommendation on December 5, 2026
                    price_history_start="2004-01-02", return_basis="total_return_adjusted_close",
                    acceptance_window=(time(6), time(22)), expected_hours=(time(16), time(18)),
                    min_expected_hours_share=0.15, implausible_hours=(time(11), time(14)),
                    max_implausible_hours_share=0.30, late_row_rule="drop_after_loading_whole_file",
                    volume_rebuild="split_adjusted_rescaled_by_close_ratio",
                    sep_columns=(("close_adjusted", "closeadj"), ("close_unadjusted", "closeunadj"),
                                 ("split_adjusted_close", "close"), ("split_adjusted_volume", "volume")),
                    exchanges=("NYSE", "NASDAQ", "NYSEMKT"), acceptance_time_basis="new_york_wall_time",
                    max_unexplained_offset_share=0.01, master_basis=trial.DATED_EXISTENCE,
                    late_visibility=trial.LATE_ACCEPTANCE_RULE,
                    categories=("Domestic Common Stock", "Domestic Common Stock Primary Class"))
    assert {key: getattr(spec, key) for key in approved} == approved
    assert payload["development_start"] == "2004-01-02"
    assert spec.tier("decision")[1] == 2 and payload["primary_per_side_cost_bps"] == 2
    assert payload["entry"]["execution"] == payload["exit_rule"]["execution"] == "market_on_close"
    assert payload["holdout_policy"]["consistency_check_adopted"] is True
    assert (payload["holdout_start"], payload["holdout_end"]) == HOLDOUT


def test_the_draft_categories_keep_one_security_per_company_under_the_approved_ambiguity_scope():
    # Settled December 5: the primary share class joins the universe and the secondary class stays out, so a company
    # listing both still maps its CIK to one security under A11; listing both classes would make it ambiguous.
    spec = trial.contract_spec(draft_with_stand_ins())
    master = pd.DataFrame([("P1", "PPA", "2001", "Domestic Common Stock Primary Class", "NYSE", "", "2010-01-04", ""),
                           ("P2", "PPB", "2001", "Domestic Common Stock Secondary Class", "NYSE", "", "2010-01-04", ""),
                           ("S1", "SSS", "2002", "Domestic Common Stock", "NASDAQ", "", "2010-01-04", "")],
                          columns=trial.SECURITY_COLUMNS)
    rows = trial.Master(master, ["P1", "P2", "S1"])
    day = pd.Timestamp("2015-06-01").date()
    assert rows.cik_securities("2001", day, spec) == [0] and rows.cik_securities("2002", day, spec) == [2]
    both = dataclasses.replace(spec, categories=spec.categories + ("Domestic Common Stock Secondary Class",))
    assert rows.cik_securities("2001", day, both) == [0, 1]


def test_the_draft_contract_cannot_be_audited_and_names_its_open_items(tmp_path):
    _policy(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/draft.json").write_text(DRAFT.read_text())
    with pytest.raises(trial.ContractFieldMissing) as caught:
        trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/draft.json"),
                  output_dir=tmp_path / "artifacts/out")
    assert all(path in str(caught.value) for path in OPEN_FIELDS)
    (tmp_path / "config/filled.json").write_text(json.dumps(draft_with_stand_ins()))
    with pytest.raises(ValueError, match="not registered"):
        trial.run(tmp_path, mode="support-audit", contract_path=Path("config/filled.json"),
                  output_dir=tmp_path / "artifacts/out", data_manifest=tmp_path / "unused.json")


def test_no_approved_decision_needs_a_next_open_fill():
    payload = json.loads(DRAFT.read_text())
    assert trial.CHOICES["entry.execution"] == trial.CHOICES["exit_rule.execution"] == ("market_on_close",)
    assert all(version.startswith("close_of_") for version in payload["reported_only"]["alternative_versions"])
    assert "open" not in trial.PRICE_COLUMNS  # the inputs carry no opening price: a next-open fill has nothing to read
    with pytest.raises(ValueError, match="not implemented"):
        trial.contract_spec(draft_with_stand_ins() | {"entry": {"offset_sessions_before_P": 6, "execution": "next_open"}})


# --- task 4: the vendor directories and the EDGAR parser ---------------------------------------------

def test_vendor_directories_inside_the_repository_must_be_git_ignored(tmp_path):
    with pytest.raises(ValueError, match="data/ or artifacts/"):
        trial.local_data_directory(REPO / "config/vendor", REPO)
    with pytest.raises(ValueError, match="/var/lib/ai-trading-bot"):
        trial.local_data_directory(Path("/var/lib/ai-trading-bot/vendor"), REPO)
    for inside in ("data/vendor/sec_edgar", "artifacts/earnings_inputs"):
        assert trial.local_data_directory(REPO / inside, REPO) == (REPO / inside).resolve()
        if shutil.which("git") and (REPO / ".git").exists():
            assert subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", f"{inside}/file.json"]).returncode == 0
    assert trial.local_data_directory(tmp_path, REPO) == tmp_path.resolve()


def _arrays(rows):
    keys = edgar.SUBMISSION_ARRAYS
    return {key: [row[i] for row in rows] for i, key in enumerate(keys)}


def _edgar_dir(directory: Path, main_rows, page_rows=(), cik="0000001001", listed=None):
    """A main file listing its overflow page (by default, only when one is written)."""
    directory.mkdir(parents=True, exist_ok=True)
    listed = ([f"CIK{cik}-submissions-001.json"] if page_rows else []) if listed is None else listed
    (directory / f"CIK{cik}.json").write_text(json.dumps(dict(cik=cik, name="Synthetic Co", filings=dict(
        recent=_arrays(main_rows), files=[dict(name=name) for name in listed]))))
    if page_rows:
        (directory / f"CIK{cik}-submissions-001.json").write_text(json.dumps(_arrays(page_rows)))
    return directory


def _edgar_settings(**changes):
    values = dict(forms=("8-K",), items=("2.02",), release_history_start="2015-01-02", development_end="2018-12-31", holdout=HOLDOUT,
                  acceptance_time_basis="utc_instant", rows_after_development_end="drop_after_loading_whole_file",
                  maximum_unexplained_offset_share=0.01, maximum_invalid_header_share=0.0, maximum_invalid_headers_per_cik=0,
                  co_registrant_filings="keep_under_every_cik",
                  contract_sha256=trial.contract_hash(example()))
    return edgar.EdgarSettings(**(values | changes))


MAIN_ROWS = [
    ("0000000001-16-000001", "8-K", "2.02,9.01", "2016-05-03T20:30:00.000Z", "2016-05-03"),
    ("0000000001-16-000002", "10-Q", "", "2016-05-04T20:30:00.000Z", "2016-03-31"),
    ("0000000001-16-000003", "8-K/A", "2.02", "2016-05-06T14:00:00.000Z", "2016-05-03"),
    ("0000000001-26-000004", "8-K", "2.02", f"{HOLDOUT[0]}T20:30:00.000Z", HOLDOUT[0]),
    ("0000000001-26-000005", "8-K", "2.02", "2026-01-05T20:30:00.000Z", "2026-01-05"),
]
PAGE_ROWS = [
    ("0000000001-14-000006", "8-K", "2.02", "2014-11-03T12:00:00.000Z", "2014-11-03"),
    ("0000000001-15-000007", "8-K", "5.02, 2.02", "2015-08-04T11:30:00.000Z", "2015-07-31"),
]


def test_edgar_submissions_become_runner_filings_the_runner_reads(tmp_path):
    source = _edgar_dir(tmp_path / "edgar", MAIN_ROWS, PAGE_ROWS)
    provenance = edgar.write_filings(source, tmp_path / "out", _edgar_settings())
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    assert list(written.columns) == trial.FILING_COLUMNS
    assert written.to_dict("records") == [  # the main file, then the overflow page it lists
        dict(accession="0000000001-16-000001", cik="1001", form="8-K", items="2.02;9.01", accepted_at="2016-05-03T20:30:00+00:00",
             period_of_report="2016-05-03"),
        dict(accession="0000000001-15-000007", cik="1001", form="8-K", items="5.02;2.02", accepted_at="2015-08-04T11:30:00+00:00",
             period_of_report="2015-07-31")]
    details = provenance["details"]
    assert details["rows_dropped"] == dict(after_development_end=2, other_forms=2, other_items=0,
                                           before_release_history_start=1, header_invalid_at_fetch=0)
    assert details["acceptance_time_source"] == "submissions_json_acceptanceDateTime"
    assert details["rows_read"] == 7 and details["rows_written"] == 2 and details["files_read"] == 2
    assert provenance["network_used"] is False
    assert "user_agent" not in (tmp_path / "out/filings_provenance.json").read_text()
    assert provenance["adapter"] == trial.EDGAR_ADAPTER and provenance["contract_sha256"] == trial.contract_hash(example())
    assert provenance["readings"] == dict(edgar_acceptance_time_basis="utc_instant",
                                          edgar_rows_after_development_end="drop_after_loading_whole_file",
                                          edgar_maximum_unexplained_offset_share=0.01,
                                          edgar_maximum_invalid_header_share=0.0,
                                          edgar_maximum_invalid_headers_per_cik=0,
                                          edgar_co_registrant_filings="keep_under_every_cik")
    reader, spec = _reader(tmp_path / "inputs", {"filings": tmp_path / "out/filings.csv"},
                           provenance={"filings": tmp_path / "out/filings_provenance.json"})
    assert reader.declarations()["filings"] == dict(accepted_at_basis="utc_instant", event_provider="sec_edgar")
    parsed = reader.filings(spec)
    assert sorted(parsed.accession) == ["0000000001-15-000007", "0000000001-16-000001"]
    assert str(parsed.accepted_at.iloc[0].tz) == "America/New_York"


def test_the_runner_refuses_parser_output_whose_readings_differ_from_the_contract(tmp_path):
    edgar.write_filings(_edgar_dir(tmp_path / "edgar", MAIN_ROWS, PAGE_ROWS), tmp_path / "out", _edgar_settings())
    record_path = tmp_path / "out/filings_provenance.json"
    record = json.loads(record_path.read_text())
    record["readings"]["edgar_acceptance_time_basis"] = "new_york_wall_time"  # hash and files untouched
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="parsed with edgar_acceptance_time_basis='new_york_wall_time'; the contract says"):
        _reader(tmp_path / "inputs", {"filings": tmp_path / "out/filings.csv"}, provenance={"filings": record_path})
    # Parsed under one contract, read under another (a different reading changes the contract hash too).
    edgar.write_filings(_edgar_dir(tmp_path / "edgar2", MAIN_ROWS, PAGE_ROWS), tmp_path / "out2", _edgar_settings())
    other = example()
    other["input_readings"]["edgar_rows_after_development_end"] = "refuse"
    with pytest.raises(ValueError, match="parsed for another contract"):
        _reader(tmp_path / "inputs2", {"filings": tmp_path / "out2/filings.csv"}, other,
                provenance={"filings": tmp_path / "out2/filings_provenance.json"})
    # A parser whose code changed since it wrote the record.
    record = json.loads((tmp_path / "out2/filings_provenance.json").read_text())
    (tmp_path / "out2/filings_provenance.json").write_text(json.dumps(record | {"adapter_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="different version of ai_trading/tools/earnings_trial_edgar.py"):
        _reader(tmp_path / "inputs3", {"filings": tmp_path / "out2/filings.csv"},
                provenance={"filings": tmp_path / "out2/filings_provenance.json"})


def test_edgar_refuse_mode_stops_on_holdout_and_late_rows(tmp_path):
    settings = _edgar_settings(rows_after_development_end="refuse")
    with pytest.raises(trial.HoldoutRowRefused, match="research holdout"):
        edgar.write_filings(_edgar_dir(tmp_path / "a", MAIN_ROWS), tmp_path / "out", settings)
    with pytest.raises(ValueError, match="after development_end"):
        edgar.write_filings(_edgar_dir(tmp_path / "b", [r for r in MAIN_ROWS if not r[3].startswith(HOLDOUT[0])]),
                            tmp_path / "out", settings)
    edgar.write_filings(_edgar_dir(tmp_path / "c", MAIN_ROWS[:3]), tmp_path / "out", settings)


def test_edgar_acceptance_time_basis_is_explicit_and_unknowable_wall_times_are_refused():
    texts = pd.Series(["2016-05-03T16:30:00.000Z"])
    assert edgar.acceptance_instants(texts, "utc_instant").iloc[0].isoformat() == "2016-05-03T16:30:00+00:00"
    assert edgar.acceptance_instants(texts, "new_york_wall_time").iloc[0].isoformat() == "2016-05-03T20:30:00+00:00"
    with pytest.raises(ValueError, match="occurs twice"):
        edgar.acceptance_instants(pd.Series(["2016-11-06T01:30:00.000Z"]), "new_york_wall_time")
    with pytest.raises(ValueError, match="does not exist"):
        edgar.acceptance_instants(pd.Series(["2016-03-13T02:30:00.000Z"]), "new_york_wall_time")
    for bad in ("2016-05-03T16:30:00.250Z", "2016-05-03 16:30:00", "2016-05-03T16:30:00-04:00", ""):
        with pytest.raises(ValueError, match="acceptanceDateTime"):
            edgar.acceptance_instants(pd.Series([bad]), "utc_instant")


@pytest.mark.parametrize(("changes", "match"), [
    ({"maximum_unexplained_offset_share": 1.5}, "share between 0 and 1"),
    ({"acceptance_time_basis": "assume_utc"}, "acceptance_time_basis is an open owner decision"),
    ({"rows_after_development_end": "keep"}, "rows_after_development_end is an open owner decision"),
    ({"rows_after_development_end": "drop_by_date_before_reading_other_fields"}, "open owner decision"),  # renamed
    ({"contract_sha256": ""}, "contract_sha256"),
    ({"development_end": HOLDOUT[0]}, "before the holdout"),
])
def test_edgar_open_settings_are_required(changes, match):
    with pytest.raises(ValueError, match=match):
        _edgar_settings(**changes)


def test_edgar_cli_never_reads_a_user_agent_and_writes_outside_every_checkout(tmp_path):
    source, out = tmp_path / "data/edgar", tmp_path / "outputs/edgar"
    base = ["--repository-root", str(tmp_path), "--contract", str(EXAMPLE), "--data-dir", str(source),
            "--fetch-dir", str(tmp_path / "data")]
    with pytest.raises(SystemExit):  # the fetch's records are always named
        edgar.main([a for a in base if a not in ("--fetch-dir", str(tmp_path / "data"))] + ["--output-dir", str(out)])
    for extra in ([], ["--sec-user-agent-file", str(tmp_path / "agent")], ["--sec-user-agent", "x"],
                  ["--acceptance-time-basis", "utc_instant"]):  # the parser takes no agent, and no reading but the contract's
        with pytest.raises(SystemExit):
            edgar.main([*base, *extra] if not extra else [*base, "--output-dir", str(out), *extra])
    _policy(tmp_path)
    _edgar_dir(source, MAIN_ROWS[:3])
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside every git checkout"):
        edgar.main([*base, "--output-dir", str(checkout / "data/out")])
    assert edgar.main([*base, "--output-dir", str(out)]) == 0
    written = json.loads((out / "filings_provenance.json").read_text())
    assert written["details"]["holdout"] == list(HOLDOUT)
    assert "user_agent" not in json.dumps(written)
    assert written["readings"]["edgar_rows_after_development_end"] == example()["input_readings"]["edgar_rows_after_development_end"]
    with pytest.raises(ValueError, match="not the git top-level"):
        REAL_ROOT_CHECK(tmp_path)


def test_edgar_refuses_missing_report_dates_and_stray_files(tmp_path):
    with pytest.raises(ValueError, match="without reportDate"):
        edgar.write_filings(_edgar_dir(tmp_path / "b", [MAIN_ROWS[0][:4] + ("",)]), tmp_path / "out", _edgar_settings())
    stray = _edgar_dir(tmp_path / "c", MAIN_ROWS[:1])
    (stray / "notes.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected file"):
        edgar.write_filings(stray, tmp_path / "out", _edgar_settings())
    with pytest.raises(ValueError, match="lacks reportDate"):
        edgar.submission_columns({"accessionNumber": [], "form": [], "items": [], "acceptanceDateTime": []}, "1001")


def test_edgar_overflow_pages_must_all_be_listed_present_and_read(tmp_path):
    with pytest.raises(ValueError, match="lists overflow page.*absent.*CIK0000001001-submissions-001.json"):
        edgar.write_filings(_edgar_dir(tmp_path / "a", MAIN_ROWS, listed=["CIK0000001001-submissions-001.json"]),
                            tmp_path / "out", _edgar_settings())  # listed, not there
    assert not (tmp_path / "out/filings.csv").exists() and not (tmp_path / "out/filings.csv.partial").exists()
    unlisted = _edgar_dir(tmp_path / "b", MAIN_ROWS, PAGE_ROWS)
    (unlisted / "CIK0000001001-submissions-002.json").write_text(json.dumps(_arrays(PAGE_ROWS)))
    with pytest.raises(ValueError, match="listed by no main file.*submissions-002"):
        edgar.write_filings(unlisted, tmp_path / "out", _edgar_settings())
    orphan = _edgar_dir(tmp_path / "c", MAIN_ROWS, PAGE_ROWS)
    (orphan / "CIK0000002002-submissions-001.json").write_text(json.dumps(_arrays(PAGE_ROWS)))
    with pytest.raises(ValueError, match="listed by no main file"):
        edgar.write_filings(orphan, tmp_path / "out", _edgar_settings())
    for k, (name, match) in enumerate((("CIK0000001001-submissions-002.json.gz", "compressed file"),
                                       ("CIK0000001003.json.gz", "compressed file"), ("README.txt", "unexpected file"),
                                       ("nested", "not a file"))):
        directory = _edgar_dir(tmp_path / f"d{k}", MAIN_ROWS, PAGE_ROWS)
        (directory / name).mkdir() if name == "nested" else (directory / name).write_bytes(b"x")
        with pytest.raises(ValueError, match=match):
            edgar.write_filings(directory, tmp_path / "out", _edgar_settings())


def test_a_co_registrant_filing_is_kept_under_every_cik_with_one_acceptance_time(tmp_path):
    source = _edgar_dir(tmp_path / "a", MAIN_ROWS[:1])
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000002002")
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000003003")
    provenance = edgar.write_filings(source, tmp_path / "out", _edgar_settings())
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    assert written[["cik", "accession"]].values.tolist() == [["1001", "0000000001-16-000001"], ["2002", "0000000001-16-000001"],
                                                             ["3003", "0000000001-16-000001"]]
    assert written.accepted_at.nunique() == 1
    assert provenance["details"]["co_registrant_filings"] == dict(
        accessions=1, rows_written=3, cik_groups=[dict(ciks=["1001", "2002", "3003"], accessions=1)])
    assert provenance["readings"]["edgar_co_registrant_filings"] == "keep_under_every_cik"
    reader, spec = _reader(tmp_path / "inputs", {"filings": tmp_path / "out/filings.csv"},
                           provenance={"filings": tmp_path / "out/filings_provenance.json"})
    assert sorted(reader.filings(spec).cik) == ["1001", "2002", "3003"]  # the runner keys filings by (CIK, accession)
    # Copies whose acceptance times disagree stop the parse.
    disagree = _edgar_dir(tmp_path / "b", MAIN_ROWS[:1])
    _edgar_dir(disagree, [MAIN_ROWS[0][:3] + ("2016-05-03T16:30:00.000Z",) + MAIN_ROWS[0][4:]], cik="0000002002")
    with pytest.raises(ValueError, match="co-registrant accession 0000000001-16-000001 has acceptance time .* copies disagree"):
        edgar.write_filings(disagree, tmp_path / "out2", _edgar_settings())
    # The same accession twice under one CIK is still refused.
    twice = _edgar_dir(tmp_path / "c", MAIN_ROWS[:1], [MAIN_ROWS[0]])
    with pytest.raises(ValueError, match="1 accession\\(s\\) appear twice under one CIK"):
        edgar.write_filings(twice, tmp_path / "out3", _edgar_settings())
    with pytest.raises(ValueError, match="co_registrant_filings must be one of keep_under_every_cik"):
        _edgar_settings(co_registrant_filings="drop")


# --- task 4: the Sharadar parser -------------------------------------------------------------------

TICKERS = pd.DataFrame([
    ("stocks", "101", "AAA", "Domestic Common Stock", "NYSE", "Technology", "N", "2015-01-02", "2026-11-20",
     "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000001001"),
    ("fundamentals", "101", "AAA", "Domestic Common Stock", "NYSE", "Technology", "N", "2015-01-02", "2026-11-20", ""),
    ("stocks", "102", "BBB", "Domestic Common Stock", "NASDAQ", "Energy", "Y", "2015-01-02", "2015-01-06", ""),
    ("stocks", "103", "CCC", "Domestic Common Stock", "NASDAQ", "Energy", "Y", "2015-01-02", HOLDOUT[0],
     "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=1003"),
    ("stocks", "104", "DDD", "Domestic Common Stock", "NYSE", "Energy", "N", "2026-02-02", "2026-11-20", ""),
], columns=sharadar.TICKERS_COLUMNS)


def _sep(rows):
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "close", "volume", "closeadj", "closeunadj"])


SEP_ROWS = [("AAA", "2014-12-31", 1, 50, 2000, 49, 100), ("AAA", "2015-01-02", 1, 50, 2000, 49, 100),
            ("BBB", "2015-01-05", 1, 20, 500, 20, 20), ("CCC", "2015-01-06", 1, 30, 900, 29, 30)]


def _sharadar_dir(directory: Path, sep_rows=SEP_ROWS, tickers=TICKERS):
    directory.mkdir(parents=True, exist_ok=True)
    tickers.to_csv(directory / "tickers.csv", index=False)
    _sep(sep_rows).to_csv(directory / "sep.csv", index=False)
    return directory


def _sharadar_settings(**changes):
    basis = changes.get("return_basis", "total_return_adjusted_close")
    columns = trial.SHARADAR_SEP_COLUMNS | {"close_adjusted": trial.SHARADAR_RETURN_COLUMN.get(basis, "closeadj")}
    values = dict(price_history_start="2015-01-02", development_end="2018-12-31", holdout=HOLDOUT,
                  return_basis="total_return_adjusted_close", volume_rebuild="split_adjusted_rescaled_by_close_ratio",
                  sep_columns=tuple(sorted(columns.items())), tickers_file="tickers.csv", prices_file="sep.csv",
                  contract_sha256=trial.contract_hash(example()))
    return sharadar.SharadarSettings(**(values | changes))


def test_sharadar_exports_become_runner_securities_and_prices_the_runner_reads(tmp_path):
    provenance = sharadar.write_inputs(_sharadar_dir(tmp_path / "sharadar"), tmp_path / "out", _sharadar_settings())
    securities = pd.read_csv(tmp_path / "out/securities.csv", dtype=str, keep_default_na=False)
    assert list(securities.columns) == trial.SECURITY_COLUMNS
    assert securities[["security_id", "cik", "valid_from", "valid_to"]].values.tolist() == [
        ["101", "1001", "2015-01-02", ""], ["102", "", "2015-01-02", "2015-01-06"], ["103", "1003", "2015-01-02", ""]]
    prices = pd.read_csv(tmp_path / "out/prices.csv")
    assert list(prices.columns) == trial.PRICE_COLUMNS
    assert prices.values.tolist() == [[101, "2015-01-02", 100.0, 1000.0, 49.0], [102, "2015-01-05", 20.0, 500.0, 20.0],
                                      [103, "2015-01-06", 30.0, 900.0, 29.0]]
    details = provenance["details"]
    assert details["sep_rows_dropped"] == dict(before_price_history_start=1) and details["price_rows_written"] == 3
    assert details["tickers_rows_dropped"] == dict(first_priced_after_development_end=1, other_tables=1, without_price_dates=0)
    assert details["securities_without_cik"] == 1 and details["securities_written"] == 3
    assert details["securities_by_label"] == dict(category={"Domestic Common Stock": 3}, exchange={"NASDAQ": 2, "NYSE": 1})
    assert provenance["declarations"] == dict(
        prices=dict(close_unadjusted="as_traded", volume_unadjusted="as_traded_rebuilt_by:split_adjusted_rescaled_by_close_ratio",
                    close_adjusted="total_return_adjusted_close"),
        securities=dict(securities_master_basis=trial.DATED_EXISTENCE))
    # Snapshot facts: DDD (first priced after development end) is left out; CCC, delisted only after development end
    # (in the holdout), stays open, and no date after development end reaches the output.
    assert details["securities_delisted_after_development_end_kept_open"] == 1
    assert details["securities_not_delisted_last_priced_before_development_end_kept_open"] == 0
    assert "104" not in set(securities.security_id) and securities.valid_to.max() <= "2018-12-31"
    records = {"prices": tmp_path / "out/sharadar_provenance.json"}
    reader, _ = _reader(tmp_path / "inputs", {"prices": tmp_path / "out/prices.csv"}, provenance=records)
    present, arrays = reader.price_matrices(["close_unadjusted"], ["2015-01-02", "2015-01-05", "2015-01-06"],
                                            ["101", "102", "103"])
    assert present.sum() == 3 and arrays["close_unadjusted"][0, 0] == 100.0


def test_sharadar_volume_is_always_rebuilt_and_never_declared_as_traded(tmp_path):
    sharadar.write_inputs(_sharadar_dir(tmp_path / "s"), tmp_path / "out", _sharadar_settings(
        return_basis="price_return_dividends_omitted"))
    prices = pd.read_csv(tmp_path / "out/prices.csv")
    # SEP volume is split-adjusted (vendor documentation): 2000 x close 50 / closeunadj 100 is 1000 as traded.
    assert prices.close_adjusted.tolist() == [50.0, 20.0, 30.0] and prices.volume_unadjusted.tolist() == [1000.0, 500.0, 900.0]
    declared = json.loads((tmp_path / "out/sharadar_provenance.json").read_text())["declarations"]["prices"]
    assert declared["volume_unadjusted"] == "as_traded_rebuilt_by:split_adjusted_rescaled_by_close_ratio"
    assert not hasattr(sharadar, "VOLUME_READINGS") and sharadar.VOLUME_REBUILDS == ("split_adjusted_rescaled_by_close_ratio",)
    for changes, match in (({"return_basis": None}, "OD13"), ({"volume_rebuild": "column_is_as_traded"}, "open owner decision"),
                           ({"volume_rebuild": ""}, "open owner decision"),
                           ({"sep_columns": (("close_adjusted", "close"),)}, "sharadar_sep_columns"),
                           ({"development_end": HOLDOUT[0]}, "before the holdout")):
        with pytest.raises(ValueError, match=match):
            _sharadar_settings(**changes)
    with pytest.raises(SystemExit):  # the old command-line readings are gone
        sharadar.main(["--repository-root", str(tmp_path), "--contract", str(EXAMPLE), "--data-dir", str(tmp_path / "s"),
                       "--output-dir", str(tmp_path / "o"), "--tickers-file", "tickers.csv", "--prices-file", "sep.csv",
                       "--volume-reading", "column_is_as_traded", "--volume-column", "volume"])
    # A hand edit declaring the split-adjusted volume as traded is refused by the runner.
    sharadar.write_inputs(_sharadar_dir(tmp_path / "t"), tmp_path / "out2", _sharadar_settings())
    record_path = tmp_path / "out2/sharadar_provenance.json"
    record = json.loads(record_path.read_text())
    record["declarations"]["prices"]["volume_unadjusted"] = "as_traded"
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="the contract needs"):
        _reader(tmp_path / "inputs", {"prices": tmp_path / "out2/prices.csv"}, provenance={"prices": record_path})


def test_sharadar_refuses_holdout_and_late_rows_before_reading_any_price(tmp_path):
    holdout_row = ("AAA", HOLDOUT[0], "x", "x", "x", "x", "x")
    with pytest.raises(trial.HoldoutRowRefused, match="SEP.date"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "a", SEP_ROWS + [holdout_row]), tmp_path / "out", _sharadar_settings())
    with pytest.raises(ValueError, match="after development_end"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "b", SEP_ROWS + [("AAA", "2026-01-05", 1, 1, 1, 1, 1)]),
                              tmp_path / "out", _sharadar_settings())


def test_sharadar_reads_stocks_rows_only_and_a_ticker_spelled_like_a_missing_value(tmp_path):
    # Stock-price rows of a TICKERS export are labelled "stocks"; any other label (the older "SEP" included) is
    # another table and is counted, not read.
    assert sharadar.PRICE_TABLE == "stocks"
    tickers = pd.concat([TICKERS, TICKERS.iloc[[0]].assign(table="SEP", permaticker="106", ticker="FFF"),
                         TICKERS.iloc[[0]].assign(permaticker="107", ticker="NA",
                                                  secfilings="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000001007"),
                         TICKERS.iloc[[0]].assign(permaticker="108", ticker="NULL", secfilings="")], ignore_index=True)
    rows = SEP_ROWS + [("NA", "2015-01-05", 1, 40, 300, 39, 40), ("NULL", "2015-01-06", 1, 12, 100, 12, 12)]
    provenance = sharadar.write_inputs(_sharadar_dir(tmp_path / "s", rows, tickers), tmp_path / "out", _sharadar_settings())
    assert provenance["details"]["tickers_rows_dropped"]["other_tables"] == 2
    securities = pd.read_csv(tmp_path / "out/securities.csv", dtype=str, keep_default_na=False)
    assert securities.set_index("ticker").loc[["NA", "NULL"], "security_id"].tolist() == ["107", "108"]
    assert "FFF" not in set(securities.ticker) and securities.set_index("ticker").loc["NA", "cik"] == "1007"
    prices = pd.read_csv(tmp_path / "out/prices.csv", dtype={"security_id": str})
    assert prices[prices.security_id.isin(["107", "108"])][["security_id", "close_unadjusted"]].values.tolist() == [
        ["107", 40.0], ["108", 12.0]]


def test_sharadar_refuses_ambiguous_joins_and_its_snapshot_master_is_refused_by_the_runner(tmp_path):
    reused = pd.concat([TICKERS, TICKERS.iloc[[2]].assign(permaticker="105")], ignore_index=True)
    with pytest.raises(ValueError, match="names two stocks securities"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "a", tickers=reused), tmp_path / "out", _sharadar_settings())
    with pytest.raises(ValueError, match="missing from the TICKERS"):
        sharadar.write_inputs(_sharadar_dir(tmp_path / "b", SEP_ROWS + [("ZZZ", "2015-01-05", 1, 1, 1, 1, 1)]),
                              tmp_path / "out", _sharadar_settings())
    assert sharadar.cik_from_secfilings("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193") == "320193"
    assert sharadar.cik_from_secfilings(None) == sharadar.cik_from_secfilings("https://example.invalid/") == ""
    # The TICKERS rows carry the dated-existence basis of the owner's ruling (December 5, 2026). The runner accepts
    # it from this parser only, still checks the master's structure, and carries the limitation into every result.
    sharadar.write_inputs(_sharadar_dir(tmp_path / "c"), tmp_path / "out", _sharadar_settings())
    records = {name: tmp_path / "out/sharadar_provenance.json" for name in ("prices", "securities")}
    files = {"prices": tmp_path / "out/prices.csv", "securities": tmp_path / "out/securities.csv"}
    sharadar.write_inputs(_sharadar_dir(tmp_path / "c"), tmp_path / "out", _sharadar_settings(
        contract_sha256=trial.contract_hash(dated_example())))
    reader, spec = _reader(tmp_path / "inputs", files, dated_example(), provenance=records)
    assert reader.master_basis() == trial.DATED_EXISTENCE and len(reader.securities()) == 3
    assert trial.input_limitations(reader.declarations(), spec) == [trial.MASTER_LIMITATIONS[trial.DATED_EXISTENCE]]
    other = dated_example() | {"securities_master": {"basis": trial.POINT_IN_TIME}}  # a contract naming the other basis
    record = json.loads(records["securities"].read_text()) | {"contract_sha256": trial.contract_hash(other)}
    source = dict(path="securities.csv", sha256=trial.digest(tmp_path / "out/securities.csv"))
    with pytest.raises(ValueError, match="the contract needs"):
        trial.verify_provenance("securities", source, record, trial.contract_spec(other), trial.contract_hash(other),
                                synthetic_inputs=False)
    assert "last recorded values" in trial.MASTER_LIMITATIONS[trial.DATED_EXISTENCE]
    for k, basis in enumerate(("static_snapshot", "point_in_time_history", "dated_existence")):  # hand edits
        record = json.loads(records["securities"].read_text())
        record["declarations"]["securities"] = dict(securities_master_basis=basis)
        (tmp_path / f"forged{k}.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="contradicts what ai_trading/tools/earnings_trial_sharadar.py writes"):
            _reader(tmp_path / f"inputs{k + 2}", files, dated_example(),
                    provenance=dict(records, securities=tmp_path / f"forged{k}.json"))
    with pytest.raises(ValueError, match="no dated history"):  # the same rows declared a point-in-time history
        _reader(tmp_path / "inputs9", {"securities": tmp_path / "out/securities.csv"})[0].securities()


def test_the_dated_existence_basis_keeps_every_structural_check_but_attribute_changes():
    spec = trial.contract_spec(example())
    one_row = pd.DataFrame([("S1", "AAA", "1001", "Domestic Common Stock", "NYSE", "", "2010-01-04", ""),
                            ("S2", "BBB", "1002", "Domestic Common Stock", "NYSE", "", "2010-01-04", "2016-06-30")],
                           columns=trial.SECURITY_COLUMNS)
    checks = trial.check_master_history(one_row, spec, trial.DATED_EXISTENCE)
    assert checks["basis"] == trial.DATED_EXISTENCE and checks["securities_with_attribute_changes"] == 0
    with pytest.raises(ValueError, match="no dated history"):
        trial.check_master_history(one_row, spec, trial.POINT_IN_TIME)
    two_rows = pd.concat([one_row, one_row.iloc[[1]].assign(ticker="BBB2", valid_from="2016-07-01", valid_to="")])
    with pytest.raises(ValueError, match="one row per security"):
        trial.check_master_history(two_rows, spec, trial.DATED_EXISTENCE)
    with pytest.raises(ValueError, match="delisted names are missing"):
        trial.check_master_history(one_row.assign(valid_to=""), spec, trial.DATED_EXISTENCE)
    with pytest.raises(ValueError, match="ends before it starts"):
        trial.check_master_history(one_row.assign(valid_to=["", "2009-01-02"]), spec, trial.DATED_EXISTENCE)
    with pytest.raises(ValueError, match="not accepted"):
        trial.check_master_history(one_row, spec, "static_snapshot")
    with pytest.raises(ValueError, match="not accepted"):
        trial.master_basis({"securities": {"securities_master_basis": "static_snapshot"}})
    assert trial.input_limitations({"securities": {"securities_master_basis": trial.POINT_IN_TIME}}, spec) == []


# --- the benchmark: Sharadar fund prices -----------------------------------------------------------------

FUND_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj", "lastupdated"]
FUND_SESSIONS = ("2015-01-02", "2015-01-05", "2015-01-06")


def _fund_rows(rows):
    return pd.DataFrame([(t, d, 1, 1, 1, close, 100, adj, close, "2026-12-04") for t, d, close, adj in rows],
                        columns=FUND_COLUMNS)


FUND_ROWS = [("SPY", "2014-12-31", 200.0, 180.0), ("SPY", "2015-01-02", 201.0, 181.0), ("QQQ", "2015-01-02", 100.0, 99.0),
             ("SPY", "2015-01-05", 202.0, 182.0), ("SPY", "2015-01-06", 203.0, 183.0)]


def _funds_dir(directory: Path, rows=FUND_ROWS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    _fund_rows(rows).to_csv(directory / "funds.csv", index=False)
    return directory


def _funds_settings(**changes):
    values = dict(symbol="SPY", price_history_start="2015-01-02", development_end="2018-12-31", holdout=HOLDOUT,
                  return_basis="total_return_adjusted_close", sessions=FUND_SESSIONS, funds_file="funds.csv",
                  contract_sha256=trial.contract_hash(example()))
    return funds.FundsSettings(**(values | changes))


def test_the_funds_parser_writes_the_benchmark_the_runner_accepts(tmp_path):
    provenance = funds.write_benchmark(_funds_dir(tmp_path / "s"), tmp_path / "out", _funds_settings())
    written = pd.read_csv(tmp_path / "out/benchmark.csv")
    assert list(written.columns) == trial.BENCHMARK_COLUMNS
    assert written.values.tolist() == [["SPY", "2015-01-02", 181.0], ["SPY", "2015-01-05", 182.0], ["SPY", "2015-01-06", 183.0]]
    assert provenance["adapter"] == trial.FUNDS_ADAPTER and provenance["readings"] == {}
    assert provenance["declarations"] == dict(benchmark=dict(symbol="SPY", close_adjusted="total_return_adjusted_close"))
    details = provenance["details"]
    assert details["rows_dropped"] == dict(before_price_history_start=1, other_symbols=1) and details["rows_written"] == 3
    assert details["source_column"] == "closeadj" and (details["first_session"], details["last_session"]) == FUND_SESSIONS[::2]
    reader, _ = _reader(tmp_path / "inputs", {"benchmark": tmp_path / "out/benchmark.csv"},
                        provenance={"benchmark": tmp_path / "out/benchmark_provenance.json"})
    assert reader.benchmark().close_adjusted.tolist() == [181.0, 182.0, 183.0]
    funds.write_benchmark(_funds_dir(tmp_path / "p"), tmp_path / "out2", _funds_settings(
        return_basis="price_return_dividends_omitted"))  # the OD13 basis picks the column
    assert pd.read_csv(tmp_path / "out2/benchmark.csv").close_adjusted.tolist() == [201.0, 202.0, 203.0]
    record = json.loads((tmp_path / "out/benchmark_provenance.json").read_text())
    record["declarations"]["benchmark"]["close_adjusted"] = "price_return_dividends_omitted"  # hand edit
    (tmp_path / "forged.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="the contract needs"):
        _reader(tmp_path / "inputs2", {"benchmark": tmp_path / "out/benchmark.csv"}, provenance={"benchmark": tmp_path / "forged.json"})


@pytest.mark.parametrize(("rows", "error", "match"), [
    (FUND_ROWS + [("SPY", HOLDOUT[0], 0.0, 0.0)], trial.HoldoutRowRefused, "funds.date"),
    (FUND_ROWS + [("QQQ", "2026-01-05", 1.0, 1.0)], ValueError, "after development_end"),
    (FUND_ROWS + [("SPY", "01/07/2015", 1.0, 1.0)], trial.DateFormatRefused, "funds.date must be a strict ISO date"),
    (FUND_ROWS + [("SPY", "2015-01-06", 203.0, 183.0)], ValueError, "more than one row for session 2015-01-06"),
    (FUND_ROWS[:-1], ValueError, "lacks 1 exchange session.*2015-01-06"),
    (FUND_ROWS + [("SPY", "2015-01-03", 1.0, 1.0)], ValueError, "not an exchange session:2015-01-03"),
    ([r if r[1] != "2015-01-05" else ("SPY", "2015-01-05", 202.0, 0.0) for r in FUND_ROWS], ValueError, "not a positive"),
])
def test_the_funds_parser_refuses_holdout_late_and_malformed_rows(tmp_path, rows, error, match):
    with pytest.raises(error, match=match):
        funds.write_benchmark(_funds_dir(tmp_path / "s", rows), tmp_path / "out", _funds_settings())
    assert not (tmp_path / "out/benchmark.csv").exists()


def test_the_funds_cli_takes_every_session_from_the_exchange_calendar(tmp_path):
    payload = example()
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(payload))
    _policy(tmp_path)
    sessions = [d for d in trial.session_calendar(payload).sessions if d >= payload["price_history_start"]]
    source = _funds_dir(tmp_path / "data/funds", [("SPY", d, 100.0 + i, 90.0 + i) for i, d in enumerate(sessions)])
    args = ["--repository-root", str(tmp_path), "--contract", "config/trial.json", "--data-dir", str(source),
            "--output-dir", str(tmp_path / "artifacts/out"), "--funds-file", "funds.csv"]
    assert funds.main(args) == 0
    assert len(pd.read_csv(tmp_path / "artifacts/out/benchmark.csv")) == len(sessions)
    _funds_dir(source, [("SPY", d, 1.0, 1.0) for d in sessions[1:]])
    with pytest.raises(ValueError, match=f"lacks 1 exchange session.*{sessions[0]}"):
        funds.main(args)
    for bad in (dict(sessions=("2015-01-05", "2015-01-02")), dict(sessions=()), dict(symbol=""), dict(return_basis="x"),
                dict(development_end=HOLDOUT[0])):
        with pytest.raises(ValueError):
            _funds_settings(**bad)


# --- EDGAR: acceptance times from each filing's own header ---------------------------------------------

def _header(accession: str, stamp: str, *, named=None, stamps=1) -> str:
    lines = [f"<SEC-HEADER>{accession}.hdr.sgml : {stamp[:8]}"] + [f"<ACCEPTANCE-DATETIME>{stamp}"] * stamps
    return "\n".join(lines + [f"ACCESSION NUMBER:\t\t{named or accession}", "CONFORMED SUBMISSION TYPE:\t8-K",
                              f"FILED AS OF DATE:\t\t{stamp[:8]}", "</SEC-HEADER>"]) + "\n"


def _headers(directory: Path, stamps: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for accession, stamp in stamps.items():
        (directory / edgar.header_file_name(accession)).write_text(_header(accession, stamp))
    return directory


HEADER_STAMPS = {"0000000001-16-000001": "20160503160500", "0000000001-15-000007": "20150804073000"}


def _header_contract():
    payload = example()
    payload["input_readings"]["edgar_acceptance_time_basis"] = "new_york_wall_time"
    payload["input_readings"]["edgar_maximum_unexplained_offset_share"] = 0.5
    return payload


def test_ir1_new_york_wall_time_takes_each_acceptance_time_from_the_filing_header(tmp_path):
    source = _edgar_dir(tmp_path / "data/edgar", MAIN_ROWS + [("0000000001-16-000008", "8-K", "5.02", "2016-06-01T20:30:00.000Z",
                                                               "2016-06-01")], PAGE_ROWS)
    headers = _headers(tmp_path / "data/headers", HEADER_STAMPS)
    # One of the two JSON times is 4h25m off its header (neither New York nor UTC): above the 0.01 share, it stops.
    with pytest.raises(ValueError, match=r"0.5000 of the filings' JSON times differ.*'other': 1.*'4.41667': 1"):
        edgar.write_filings(source, tmp_path / "out", _edgar_settings(acceptance_time_basis="new_york_wall_time",
                                                                      header_dir=headers))
    assert not (tmp_path / "out/filings.csv").exists()
    settings = _edgar_settings(acceptance_time_basis="new_york_wall_time", header_dir=headers,
                               maximum_unexplained_offset_share=0.5,
                               contract_sha256=trial.contract_hash(_header_contract()))
    provenance = edgar.write_filings(source, tmp_path / "out", settings)
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    # 16:05 New York (EDT) is 20:05 UTC: the header, not the JSON's 20:30, gives the time.
    assert written[["accession", "accepted_at"]].values.tolist() == [["0000000001-16-000001", "2016-05-03T20:05:00+00:00"],
                                                                     ["0000000001-15-000007", "2015-08-04T11:30:00+00:00"]]
    details = provenance["details"]
    assert details["acceptance_time_source"] == "filing_header_ACCEPTANCE-DATETIME"
    assert details["json_minus_header_hours"] == {"4": 1, "4.41667": 1} and details["unexplained_offset_share"] == 0.5
    assert details["json_clock_classes"] == {"json_reads_utc": 1, "other": 1}
    assert details["rows_dropped"] == dict(after_development_end=2, other_forms=2, other_items=1,
                                           before_release_history_start=1, header_invalid_at_fetch=0)
    assert provenance["readings"]["edgar_acceptance_time_basis"] == "new_york_wall_time"
    reader, spec = _reader(tmp_path / "inputs", {"filings": tmp_path / "out/filings.csv"}, _header_contract(),
                           provenance={"filings": tmp_path / "out/filings_provenance.json"})
    assert reader.declarations()["filings"]["accepted_at_basis"] == "utc_instant"
    assert sorted(reader.filings(spec).accession) == ["0000000001-15-000007", "0000000001-16-000001"]
    with pytest.raises(ValueError, match="parsed for another contract"):
        _reader(tmp_path / "inputs2", {"filings": tmp_path / "out/filings.csv"},
                provenance={"filings": tmp_path / "out/filings_provenance.json"})  # a contract reading the JSON times


def test_header_times_refuse_missing_mismatched_and_unknowable_headers(tmp_path):
    source = _edgar_dir(tmp_path / "data/edgar", MAIN_ROWS, PAGE_ROWS)
    headers = _headers(tmp_path / "data/h1", {"0000000001-16-000001": HEADER_STAMPS["0000000001-16-000001"]})
    settings = _edgar_settings(acceptance_time_basis="new_york_wall_time", header_dir=headers)
    with pytest.raises(ValueError, match="header missing for accession 0000000001-15-000007"):
        edgar.write_filings(source, tmp_path / "out", settings)
    assert not (tmp_path / "out/filings.csv").exists()
    for k, (text, match) in enumerate(((_header("0000000001-15-000007", "20150804073000", named="0000000001-15-000099"), "names accession"),
                                       (_header("0000000001-15-000007", "20150804073000", stamps=2), "exactly one"),
                                       (_header("0000000001-15-000007", "20150231073000"), "impossible"),
                                       (_header("0000000001-15-000007", "20151101013000"), "occurs twice"))):
        bad = _headers(tmp_path / f"data/h{k + 2}", HEADER_STAMPS)
        (bad / edgar.header_file_name("0000000001-15-000007")).write_text(text)
        with pytest.raises(ValueError, match=match):
            edgar.write_filings(source, tmp_path / "out", _edgar_settings(acceptance_time_basis="new_york_wall_time",
                                                                          header_dir=bad))
    escaped = _header("0000000001-15-000007", "20150804073000").replace("<", "&lt;").replace(">", "&gt;")
    assert edgar.header_acceptance(escaped, "0000000001-15-000007").isoformat() == "2015-08-04T07:30:00"
    with pytest.raises(ValueError, match="header directory is required"):
        _edgar_settings(acceptance_time_basis="new_york_wall_time")
    with pytest.raises(ValueError, match="refused under utc_instant"):
        _edgar_settings(header_dir=headers)
    with pytest.raises(ValueError, match="not an EDGAR accession"):
        edgar.header_file_name("../etc/passwd")


# --- EDGAR acquisition (a local fake transport only; nothing reaches the network) ------------------------

AGENT = "Synthetic Tester synthetic@example.invalid"
BOUNDS = fetch.Bounds(forms=("8-K",), items=("2.02",), first_day="2015-01-01", last_day="2018-12-31")


class FakeSec:
    """Answers from a dict of URL to replies (the last reply repeats); records every request and its clock time."""

    def __init__(self, replies, clock):
        self.replies, self.clock, self.requests = replies, clock, []

    def __call__(self, url, headers):
        self.requests.append((url, dict(headers), self.clock.now))
        queue = self.replies.get(url, [fetch.Reply(404, b"")])
        return queue.pop(0) if len(queue) > 1 else queue[0]


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _sec_replies(cik="0000001001"):
    main = dict(cik=cik, name="Synthetic Co", filings=dict(recent=_arrays(MAIN_ROWS),
                                                           files=[dict(name=f"CIK{cik}-submissions-001.json")]))
    replies = {fetch.submissions_url(cik): [fetch.Reply(200, json.dumps(main).encode())],
               fetch.overflow_url(f"CIK{cik}-submissions-001.json"): [fetch.Reply(200, json.dumps(_arrays(PAGE_ROWS)).encode())]}
    for accession, stamp in HEADER_STAMPS.items():
        replies[fetch.header_url(cik, accession)] = [fetch.Reply(200, _header(accession, stamp).encode())]
    return replies


def _fetcher(replies, **options):
    clock = FakeClock()
    transport = FakeSec(replies, clock)
    return fetch.Fetcher(transport, AGENT, clock=clock, sleep=clock.sleep, **options), transport, clock


def test_the_fetch_takes_submissions_pages_and_only_qualifying_headers_at_a_paced_rate(tmp_path, caplog):
    fetcher, sec, _ = _fetcher(_sec_replies())
    with caplog.at_level(logging.DEBUG):
        summary = fetch.fetch(["1001", "2002"], tmp_path / "edgar", fetcher, BOUNDS)
    urls = [url for url, _, _ in sec.requests]
    assert urls == [fetch.submissions_url("1001"), fetch.overflow_url("CIK0000001001-submissions-001.json"),
                    fetch.header_url("1001", "0000000001-16-000001"), fetch.header_url("1001", "0000000001-15-000007"),
                    fetch.submissions_url("2002")]  # no header for the 10-Q, the 8-K/A, 2014, 2026 or the holdout
    assert urls[2] == "https://www.sec.gov/Archives/edgar/data/1001/000000000116000001/0000000001-16-000001.hdr.sgml"
    assert all(headers == {"User-Agent": AGENT} for _, headers, _ in sec.requests)
    times = [t for _, _, t in sec.requests]
    assert all(b - a >= 1 / fetch.MAX_REQUESTS_PER_SECOND - 1e-9 for a, b in zip(times, times[1:]))
    assert summary["headers_fetched"] == 2 and summary["submissions_not_found"] == 1 and summary["requests"] == 5
    out = tmp_path / "edgar"
    assert sorted(p.name for p in (out / "submissions").iterdir()) == ["CIK0000001001-submissions-001.json", "CIK0000001001.json"]
    assert json.loads((out / "not_found.json").read_text()) == [fetch.submissions_url("2002")]
    for path in out.rglob("*"):
        assert path.is_dir() or "synthetic@example.invalid" not in path.read_text(errors="ignore")
    assert "synthetic@example.invalid" not in caplog.text
    # Resumed: nothing on disk is asked again, nor a known 404.
    again, sec2, _ = _fetcher(_sec_replies())
    summary = fetch.fetch(["1001", "2002"], out, again, BOUNDS)
    assert sec2.requests == [] and summary["submissions_known_not_found"] == 1 and summary["headers_already_on_disk"] == 2
    # The fetched files are what the parser reads under IR1 new_york_wall_time.
    settings = _edgar_settings(acceptance_time_basis="new_york_wall_time", header_dir=out / "headers",
                               maximum_unexplained_offset_share=0.5)
    assert edgar.write_filings(out / "submissions", tmp_path / "parsed", settings)["details"]["rows_written"] == 2


def test_the_fetch_backs_off_on_429_and_503_and_stops_on_anything_else(tmp_path):
    url = fetch.submissions_url("1001")
    fetcher, sec, clock = _fetcher({url: [fetch.Reply(429, b"", retry_after=30.0), fetch.Reply(503, b""),
                                          fetch.Reply(200, b"{}")]}, backoff=2.0)
    assert fetcher.get(url, label="test") == b"{}" and len(sec.requests) == 3
    assert 30.0 in clock.sleeps and 4.0 in clock.sleeps  # Retry-After, then 2 x 2**1
    fetcher, _, _ = _fetcher({url: [fetch.Reply(503, b"")]}, max_attempts=3, backoff=1.0)
    with pytest.raises(fetch.FetchRefused, match="test: no valid reply after 3 attempts"):
        fetcher.get(url, label="test")
    fetcher, sec, _ = _fetcher({url: [fetch.Reply(403, b"")]})
    with pytest.raises(fetch.FetchRefused, match="replied 403"):
        fetcher.get(url, label="test")
    assert len(sec.requests) == 1


@pytest.mark.parametrize("status", [500, 502, 504])
def test_the_fetch_retries_a_transient_gateway_error(status):
    url = fetch.submissions_url("1001")
    fetcher, sec, _ = _fetcher({url: [fetch.Reply(status, b""), fetch.Reply(200, b"{}")]}, backoff=1.0)
    assert fetcher.get(url, label="test") == b"{}" and len(sec.requests) == 2

    def flaky(calls=[]):  # noqa: B006 - counts calls across the test
        def transport(target, headers):
            calls.append(target)
            if len(calls) == 1:
                raise urllib.error.URLError("connection reset")
            return fetch.Reply(200, b"ok")
        return transport
    clock = FakeClock()
    assert fetch.Fetcher(flaky(), AGENT, clock=clock, sleep=clock.sleep).get(url, label="test") == b"ok"
    with pytest.raises(ValueError, match="only https requests"):
        _fetcher({})[0].get("https://example.invalid/x", label="test")
    with pytest.raises(ValueError, match="at most 5"):
        fetch.Fetcher(flaky(), AGENT, rate=6)
    with pytest.raises(ValueError, match="User-Agent is required"):
        fetch.Fetcher(flaky(), " ")


def test_the_fetch_cli_refuses_without_the_user_agent_file_and_writes_only_outside_checkouts(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    _policy(tmp_path)
    (tmp_path / "ciks.txt").write_text("0000001001\n\n1001\n")
    agent = tmp_path / "private/user_agent"
    calls = []

    def never(url, headers):
        calls.append(url)
        return fetch.Reply(500, b"")
    args = ["fetch", "--repository-root", str(tmp_path), "--contract", "config/trial.json", "--cik-file",
            str(tmp_path / "ciks.txt"), "--output-dir", str(tmp_path / "edgar"), "--user-agent-file", str(agent)]
    with pytest.raises(ValueError, match="User-Agent file not found"):
        fetch.main(args, transport=never)
    agent.parent.mkdir()
    agent.write_text("\n")
    with pytest.raises(ValueError, match="exactly one nonblank line"):
        fetch.main(args, transport=never)
    assert calls == []
    with pytest.raises(SystemExit):  # the text itself is never taken from the command line
        fetch.main([*args[:-2], "--user-agent", AGENT], transport=never)
    agent.write_text(AGENT + "\n")
    with pytest.raises(ValueError, match="outside every git checkout"):
        fetch.main([*args[:7], "--output-dir", str(REPO / "data/edgar_test_never_written"), *args[9:]], transport=never)
    assert not (REPO / "data/edgar_test_never_written").exists() and calls == []
    with pytest.raises(ValueError, match="at most 5"):
        fetch.main([*args, "--requests-per-second", "10"], transport=never)
    sec = FakeSec(_sec_replies(), FakeClock())
    assert fetch.main(args, transport=sec) == 0 and len(sec.requests) == 4  # one CIK, read once from two spellings
    assert fetch.read_ciks(tmp_path / "ciks.txt") == ["1001"]
    (tmp_path / "bad.txt").write_text("1001\nCIK1002\n")
    with pytest.raises(ValueError, match="line 2 is not a CIK"):
        fetch.read_ciks(tmp_path / "bad.txt")
    late = example() | {"development_end": "2026-01-05"}
    with pytest.raises(ValueError):
        fetch.contract_bounds(late, tmp_path)


def test_list_ciks_takes_universe_labels_whose_dated_existence_meets_the_release_history(tmp_path):
    securities = pd.DataFrame([
        ("1", "AAA", "1001", "Domestic Common Stock", "NYSE", "", "2010-01-04", ""),
        ("2", "BBB", "1002", "Domestic Common Stock", "NASDAQ", "", "2010-01-04", "2014-12-31"),  # gone before
        ("3", "CCC", "1003", "ADR Common Stock", "NYSE", "", "2010-01-04", ""),  # not a universe label
        ("4", "DDD", "", "Domestic Common Stock", "NYSE", "", "2016-01-04", ""),  # no CIK
        ("5", "EEE", "0000001005", "Domestic Common Stock", "NYSE American", "", "2016-01-04", "2017-01-04"),
    ], columns=trial.SECURITY_COLUMNS)
    assert fetch.universe_ciks(securities, example()) == ["1001", "1005"]
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    _policy(tmp_path)
    securities.to_csv(tmp_path / "securities.csv", index=False)
    assert fetch.main(["list-ciks", "--repository-root", str(tmp_path), "--contract", "config/trial.json", "--securities",
                       str(tmp_path / "securities.csv"), "--output", str(tmp_path / "ciks.txt")]) == 0
    assert (tmp_path / "ciks.txt").read_text() == "1001\n1005\n"


# --- the IR1 probe ---------------------------------------------------------------------------------------

def test_the_probe_classes_each_company_file_by_how_its_json_clock_reads(tmp_path):
    submissions = tmp_path / "submissions"
    _edgar_dir(submissions, MAIN_ROWS, PAGE_ROWS)  # JSON 20:30Z and 11:30Z
    _edgar_dir(submissions, [("0000000002-16-000001", "8-K", "2.02", "2016-05-03T16:30:00.000Z", "2016-05-03")], cik="0000002002")
    _edgar_dir(submissions, [("0000000003-16-000001", "8-K", "2.02", "2016-05-03T16:30:00.000Z", "2016-05-03"),
                             ("0000000003-16-000002", "8-K", "2.02", "2016-12-01T21:30:00.000Z", "2016-12-01")], cik="0000003003")
    _edgar_dir(submissions, [("0000000004-16-000001", "8-K", "2.02", "2016-05-03T16:30:00.000Z", "2016-05-03")], cik="0000004004")
    headers = _headers(tmp_path / "headers", {"0000000001-16-000001": "20160503163000", "0000000001-15-000007": "20150804073000",
                                              "0000000002-16-000001": "20160503163000",  # JSON clock = New York time
                                              "0000000003-16-000001": "20160503163000",  # New York ...
                                              "0000000003-16-000002": "20161201163000"})  # ... then UTC (EST, +5)
    report = probe.probe(submissions, headers, BOUNDS, sample=10, seed=1)
    verdicts = {c["cik"]: c["verdict"] for c in report["companies"]}
    assert verdicts == {"1001": "utc", "2002": "new_york", "3003": "mixed", "4004": "no_headers"}
    assert report["verdicts"] == {"mixed": 1, "new_york": 1, "no_headers": 1, "utc": 1} and report["prices_read"] is False
    assert report["filings"]["json_reads_utc"] == 3 and report["filings"]["without_header"] == 1
    assert probe.probe(submissions, headers, BOUNDS, sample=2, seed=1)["sample"] == 2
    assert probe.classify("2016-05-03T16:31:00.000Z", pd.Timestamp("2016-05-03 16:30").to_pydatetime()) == "other"
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    _policy(tmp_path)
    assert probe.main(["--repository-root", str(tmp_path), "--contract", "config/trial.json", "--submissions-dir",
                       str(submissions), "--header-dir", str(headers), "--output", str(tmp_path / "probe.json")]) == 0
    assert json.loads((tmp_path / "probe.json").read_text())["verdicts"] == report["verdicts"]


def test_the_fetch_never_sleeps_after_its_last_attempt_and_retries_broken_reads(tmp_path):
    url = fetch.submissions_url("1001")
    fetcher, sec, clock = _fetcher({url: [fetch.Reply(503, b"")]}, max_attempts=3, backoff=1.0)
    with pytest.raises(fetch.FetchRefused):
        fetcher.get(url, label="submissions of CIK 1001")
    assert [s for s in clock.sleeps if s >= 1.0] == [1.0, 2.0]  # two backoffs for three attempts, none after the last

    for error in (http.client.IncompleteRead(b"partial"), http.client.RemoteDisconnected("gone"), ssl.SSLError("bad read"),
                  ConnectionResetError("reset"), TimeoutError("slow")):
        calls = []

        def broken(target, headers, error=error, calls=calls):
            calls.append(target)
            if len(calls) == 1:
                raise error
            return fetch.Reply(200, b"ok")
        clock = FakeClock()
        assert fetch.Fetcher(broken, AGENT, clock=clock, sleep=clock.sleep).get(url, label="t") == b"ok" and len(calls) == 2


def test_every_body_is_checked_before_it_is_written_and_bad_ones_are_retried_then_refused(tmp_path):
    replies = _sec_replies()
    main_url = fetch.submissions_url("1001")
    replies[main_url] = [fetch.Reply(200, b"{not json"), replies[main_url][0]]  # one bad body, then a good one
    header = fetch.header_url("1001", "0000000001-16-000001")
    replies[header] = [fetch.Reply(200, _header("0000000001-16-000099", "20160503160500").encode())]  # always wrong
    fetcher, sec, _ = _fetcher(replies, max_attempts=2, backoff=1.0)
    summary = fetch.fetch(["1001"], tmp_path / "edgar", fetcher, BOUNDS)  # recorded; the run goes on
    assert fetcher.counts["invalid_bodies"] == 3 and summary["headers_invalid"] == 1 and summary["invalid_recorded"] == 1
    assert summary["headers_fetched"] == 1  # the other qualifying header was still fetched
    out = tmp_path / "edgar"
    recorded = json.loads((out / "invalid.json").read_text())
    assert [(e["kind"], e["cik"], e["accession"]) for e in recorded] == [("headers", "1001", "0000000001-16-000001")]
    assert "no valid reply: the body failed its check 2 times" in recorded[0]["message"] and AGENT not in json.dumps(recorded)
    assert not (out / "headers" / edgar.header_file_name("0000000001-16-000001")).exists()
    json.loads((out / "submissions/CIK0000001001.json").read_text())  # the good body was written, the bad one never
    for kind, body in (("main", b'{"cik": "1001"}'), ("page", b'{"form": []}')):
        with pytest.raises(ValueError):
            (fetch.check_main("1001", "CIK0000001001.json") if kind == "main" else fetch.check_page("1001"))(body)
    with pytest.raises(ValueError, match="names accession"):
        fetch.check_header("0000000001-16-000001")(_header("0000000001-16-000002", "20160503160500").encode())


def test_redirects_and_replies_from_elsewhere_are_refused(tmp_path):
    url = fetch.submissions_url("1001")
    fetcher, _, _ = _fetcher({url: [fetch.Reply(200, b"{}", url="https://example.invalid/moved")]})
    with pytest.raises(fetch.FetchRefused, match="came from https://example.invalid/moved"):
        fetcher.get(url, label="t")
    fetcher, _, _ = _fetcher({url: [fetch.Reply(200, b"{}", url="http://www.sec.gov/plain")]})
    with pytest.raises(fetch.FetchRefused, match="not an allowed https host"):
        fetcher.get(url, label="t")
    fetcher, _, _ = _fetcher({url: [fetch.Reply(301, b"")]})
    with pytest.raises(fetch.FetchRefused, match="replied 301"):
        fetcher.get(url, label="t")
    request = urllib.request.Request(url)
    with pytest.raises(fetch.FetchRefused, match="redirects are refused"):
        fetch.RefuseRedirects().redirect_request(request, io.BytesIO(), 302, "Found", {}, "https://example.invalid/")
    assert any(isinstance(h, fetch.RefuseRedirects) for h in fetch.OPENER.handlers)


def test_one_fetch_per_output_directory_and_atomic_cik_lists(tmp_path):
    first = fetch.Store(tmp_path / "edgar")
    (first.tmp / "in_flight.json").write_text("{}")  # a live run's partial file
    with pytest.raises(fetch.FetchRefused, match="another fetch holds"):
        fetch.Store(tmp_path / "edgar")
    assert (first.tmp / "in_flight.json").exists()
    first.close()
    with fetch.Store(tmp_path / "edgar") as second:  # the run that stopped left it; the next run clears it
        assert not (second.tmp / "in_flight.json").exists()
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside every git checkout"):
        fetch.Store(checkout / "edgar")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    _policy(tmp_path)
    securities = pd.DataFrame([("1", "AAA", "1001", "Domestic Common Stock", "NYSE", "", "2010-01-04", "")],
                              columns=trial.SECURITY_COLUMNS)
    securities.to_csv(tmp_path / "securities.csv", index=False)
    base = ["list-ciks", "--repository-root", str(tmp_path), "--contract", "config/trial.json", "--output", str(tmp_path / "c.txt")]
    assert fetch.main([*base, "--securities", str(tmp_path / "securities.csv")]) == 0
    assert (tmp_path / "c.txt").read_text() == "1001\n" and not list(tmp_path.glob(".c.txt.partial"))
    with pytest.raises(ValueError, match="exactly one of"):
        fetch.main(base)


def test_list_ciks_ever_in_universe_takes_only_monthly_members(tmp_path):
    payload = dated_example()
    sessions = [d for d in trial.session_calendar(payload).sessions if "2015-01-02" <= d <= "2015-06-30"]
    tickers = pd.DataFrame([
        ("stocks", "201", "BIG", "Domestic Common Stock", "NYSE", "Energy", "N", "2015-01-02", "2026-11-20",
         "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000002001"),
        ("stocks", "202", "LOW", "Domestic Common Stock", "NASDAQ", "Energy", "Y", "2015-01-02", sessions[-1],
         "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000002002"),  # under $10: never a member
        ("stocks", "203", "ADR", "ADR Common Stock", "NYSE", "Energy", "N", "2015-01-02", "2026-11-20",
         "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000002003"),  # not a universe label
    ], columns=sharadar.TICKERS_COLUMNS)
    rows = [(t, d, 1, c, 1000, c, c) for d in sessions for t, c in (("BIG", 50), ("LOW", 5), ("ADR", 60))]
    source = _sharadar_dir(tmp_path / "s", rows, tickers)
    inputs = tmp_path / "inputs"
    sharadar.write_inputs(source, inputs, _sharadar_settings(contract_sha256=trial.contract_hash(payload)))
    assert fetch.ever_in_universe_ciks(inputs, payload, REPO) == ["2001"]
    with pytest.raises(ValueError, match="parsed for another contract"):
        fetch.ever_in_universe_ciks(inputs, example(), REPO)
    (inputs / "prices.csv").write_text((inputs / "prices.csv").read_text() + "201,2015-07-01,50.0,1000.0,50.0\n")
    with pytest.raises(ValueError, match="not the file the Sharadar parser wrote"):
        fetch.ever_in_universe_ciks(inputs, payload, REPO)



# --- the data manifest ------------------------------------------------------------------------------------

def _parsed_inputs(tmp_path: Path, payload) -> Path:
    """The three parsers' outputs, written for ``payload`` into one inputs directory."""
    inputs, digest_ = tmp_path / "inputs", trial.contract_hash(payload)
    sharadar.write_inputs(_sharadar_dir(tmp_path / "s"), inputs, _sharadar_settings(contract_sha256=digest_))
    funds.write_benchmark(_funds_dir(tmp_path / "f"), inputs, _funds_settings(contract_sha256=digest_))
    edgar.write_filings(_edgar_dir(tmp_path / "e", MAIN_ROWS, PAGE_ROWS), inputs, _edgar_settings(contract_sha256=digest_))
    return inputs


def test_the_manifest_writer_gathers_the_three_parsers_outputs_the_runner_then_accepts(tmp_path):
    payload = dated_example()
    inputs = _parsed_inputs(tmp_path, payload)
    path = manifest_writer.write_manifest(inputs, payload, REPO)
    written = json.loads(path.read_text())
    assert written["contract_hash"] == trial.contract_hash(payload) and written["schema"] == trial.INPUT_SCHEMA
    assert {name: entry["provenance"] for name, entry in written["files"].items()} == manifest_writer.RECORDS
    reader = trial.ManifestReader(path, payload, trial.contract_hash(payload), trial.contract_spec(payload), holdout=HOLDOUT)
    assert reader.master_basis() == trial.DATED_EXISTENCE and len(reader.benchmark()) == 3
    assert reader.edgar_left_out() == dict(filings=0, share=0.0, companies=0, accessions=[])  # reported by the audit
    with pytest.raises(ValueError, match="parsed for another contract"):
        manifest_writer.write_manifest(inputs, payload | {"annualization": 250}, REPO)
    (inputs / "benchmark_provenance.json").rename(tmp_path / "set_aside.json")
    with pytest.raises(ValueError, match="benchmark: provenance record benchmark_provenance.json is missing"):
        manifest_writer.write_manifest(inputs, payload, REPO)
    (tmp_path / "set_aside.json").rename(inputs / "benchmark_provenance.json")
    (inputs / "prices.csv").write_text((inputs / "prices.csv").read_text() + "101,2015-01-06,1.0,1.0,1.0\n")
    with pytest.raises(ValueError, match="not the one its parser wrote"):
        manifest_writer.write_manifest(inputs, payload, REPO)
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside every git checkout"):
        manifest_writer.write_manifest(checkout / "inputs", payload, REPO)


def test_the_manifest_cli_writes_into_the_inputs_directory(tmp_path):
    payload = dated_example()
    inputs = _parsed_inputs(tmp_path, payload)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(payload))
    _policy(tmp_path)
    assert manifest_writer.main(["--repository-root", str(tmp_path), "--contract", "config/trial.json",
                                 "--inputs-dir", str(inputs)]) == 0
    assert json.loads((inputs / "manifest.json").read_text())["files"]["filings"]["path"] == "filings.csv"
    (inputs / "filings.csv").unlink()
    with pytest.raises(ValueError, match="filings: filings.csv is missing"):
        manifest_writer.main(["--repository-root", str(tmp_path), "--contract", "config/trial.json", "--inputs-dir", str(inputs)])


def test_a_body_failing_its_check_gets_its_own_short_budget(tmp_path):
    url = fetch.submissions_url("1001")
    check = fetch.check_main("1001", "CIK0000001001.json")
    fetcher, sec, clock = _fetcher({url: [fetch.Reply(200, b"{not json")]}, backoff=10.0)  # transport budget: 6
    with pytest.raises(fetch.FetchRefused, match=r"submissions of CIK 1001: no valid reply: the body failed its check 2"):
        fetcher.get(url, label="submissions of CIK 1001", check=check)
    assert len(sec.requests) == fetch.INVALID_BODY_ATTEMPTS == 2
    assert [s for s in clock.sleeps if s >= 1.0] == [fetch.INVALID_BODY_WAIT_SECONDS]  # one short wait, no backoff
    good = json.dumps(dict(cik="0000001001", filings=dict(recent=_arrays(MAIN_ROWS[:1]), files=[]))).encode()
    fetcher, sec, clock = _fetcher({url: [fetch.Reply(503, b""), fetch.Reply(200, b"{bad"), fetch.Reply(503, b""),
                                          fetch.Reply(200, good)]}, max_attempts=3, backoff=10.0)
    assert fetcher.get(url, label="t", check=check) == good  # one bad body spends nothing of the transport budget
    assert len(sec.requests) == 4 and [s for s in clock.sleeps if s >= 1.0] == [10.0, 2.0, 20.0]



def test_a_recorded_invalid_file_is_not_asked_again_unless_retried_and_transport_failures_still_stop(tmp_path):
    replies = _sec_replies()
    header = fetch.header_url("1001", "0000000001-16-000001")
    good_header = replies[header][0]
    replies[header] = [fetch.Reply(200, b"no stamp here")]
    out = tmp_path / "edgar"
    fetch.fetch(["1001"], out, _fetcher(replies, backoff=1.0)[0], BOUNDS)
    again, sec, _ = _fetcher(_sec_replies(), backoff=1.0)
    summary = fetch.fetch(["1001"], out, again, BOUNDS)  # resumed: the recorded header is not asked for
    assert summary["headers_known_invalid"] == 1 and sec.requests == [] and summary["invalid_recorded"] == 1
    retried, sec, _ = _fetcher(dict(_sec_replies(), **{header: [good_header]}), backoff=1.0)
    summary = fetch.fetch(["1001"], out, retried, BOUNDS, retry_invalid=True)
    assert [u for u, _, _ in sec.requests] == [header] and summary["invalid_recorded"] == 0
    assert json.loads((out / "invalid.json").read_text()) == []
    failing = dict(_sec_replies(cik="0000002002"), **{fetch.submissions_url("2002"): [fetch.Reply(503, b"")]})
    with pytest.raises(fetch.FetchRefused, match="submissions of CIK 2002: no valid reply after 2 attempts"):
        fetch.fetch(["2002"], tmp_path / "other", _fetcher(failing, max_attempts=2, backoff=1.0)[0], BOUNDS)


def test_the_fetch_cli_exits_nonzero_while_invalid_files_are_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "INVALID_BODY_WAIT_SECONDS", 0.0)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/trial.json").write_text(json.dumps(example()))
    _policy(tmp_path)
    (tmp_path / "ciks.txt").write_text("1001\n")
    (tmp_path / "agent").write_text(AGENT + "\n")
    replies = _sec_replies()
    replies[fetch.header_url("1001", "0000000001-15-000007")] = [fetch.Reply(200, b"not a header")]
    args = ["fetch", "--repository-root", str(tmp_path), "--contract", "config/trial.json", "--cik-file",
            str(tmp_path / "ciks.txt"), "--output-dir", str(tmp_path / "edgar"), "--user-agent-file", str(tmp_path / "agent")]
    assert fetch.main(args, transport=FakeSec(replies, FakeClock())) == 1
    assert fetch.main(args, transport=FakeSec(_sec_replies(), FakeClock())) == 1  # still recorded, not asked again
    assert fetch.main([*args, "--retry-invalid"], transport=FakeSec(_sec_replies(), FakeClock())) == 0


def test_ir5_explains_a_gap_only_by_new_york_s_utc_offset_on_that_date():
    def wall(text):
        return pd.Timestamp(text).to_pydatetime()
    assert edgar.json_clock_class("2016-07-05T20:30:00.000Z", wall("2016-07-05 16:30")) == "json_reads_utc"  # EDT: 4 h
    assert edgar.json_clock_class("2016-01-05T21:30:00.000Z", wall("2016-01-05 16:30")) == "json_reads_utc"  # EST: 5 h
    assert edgar.json_clock_class("2016-01-05T20:30:00.000Z", wall("2016-01-05 16:30")) == "other"  # 4 h in January
    assert edgar.json_clock_class("2016-07-05T21:30:00.000Z", wall("2016-07-05 16:30")) == "other"  # 5 h in July
    assert edgar.json_clock_class("2016-07-05T16:30:00.000Z", wall("2016-07-05 16:30")) == "json_reads_new_york"
    assert edgar.json_clock_class("2016-07-05T20:30:01.000Z", wall("2016-07-05 16:30")) == "other"  # a second off
    assert probe.classify is edgar.json_clock_class
    from collections import Counter
    assert edgar.unexplained_offset_share(Counter(json_reads_utc=99, other=1)) == 0.01
    assert edgar.unexplained_offset_share(Counter()) == 0.0


def test_the_parser_lists_parsed_companies_and_reads_the_fetch_records(tmp_path):
    fetch_dir = tmp_path / "data/edgar"
    source = _edgar_dir(fetch_dir / "submissions", MAIN_ROWS, PAGE_ROWS)
    _edgar_dir(source, [("0000000002-16-000001", "8-K", "2.02", "2016-05-03T20:30:00.000Z", "2016-05-03")], cik="0000002002")
    (fetch_dir / "not_found.json").write_text(json.dumps([fetch.submissions_url("3003"),
                                                         fetch.header_url("4004", "0000000004-16-000001")]))
    (fetch_dir / "invalid.json").write_text(json.dumps([
        dict(url=fetch.submissions_url("5005"), kind="submissions", cik="5005", message="m"),
        dict(url=fetch.header_url("6006", "0000000006-16-000001"), kind="headers", cik="6006",
             accession="0000000006-16-000001", message="m")]))  # company 6006 was never parsed: covered by the counts
    provenance = edgar.write_filings(source, tmp_path / "out", _edgar_settings(), fetch_dir=fetch_dir)
    details = provenance["details"]
    assert (tmp_path / "out/filings_ciks.txt").read_text() == "1001\n2002\n"
    assert details["parsed_ciks"] == 2 and details["parsed_ciks_sha256"] == trial.digest(tmp_path / "out/filings_ciks.txt")
    assert details["ciks_not_found_at_fetch"] == ["3003"] and details["ciks_invalid_at_fetch"] == ["5005"]
    assert trial.edgar_coverage(provenance, tmp_path / "out") == (frozenset({"1001", "2002"}), frozenset({"3003"}))
    # An invalid overflow page of a parsed company would leave its history unknown: the parse is refused.
    (fetch_dir / "invalid.json").write_text(json.dumps([_invalid_page("1001")]))
    with pytest.raises(ValueError, match=r"1 overflow page\(s\) of parsed companies.*--retry-invalid"):
        edgar.write_filings(source, tmp_path / "out2", _edgar_settings(), fetch_dir=fetch_dir)
    (fetch_dir / "invalid.json").write_text(json.dumps([dict(url="https://example.invalid/x", kind="headers")]))
    with pytest.raises(ValueError, match="never builds"):
        edgar.write_filings(source, tmp_path / "out3", _edgar_settings(), fetch_dir=fetch_dir)
    (tmp_path / "out/filings_ciks.txt").write_text("1001\n")
    with pytest.raises(ValueError, match="not the list the EDGAR parser wrote"):
        trial.edgar_coverage(provenance, tmp_path / "out")
    (tmp_path / "out/filings_ciks.txt").unlink()
    with pytest.raises(ValueError, match="list of parsed companies"):
        trial.edgar_coverage(provenance, tmp_path / "out")



def _invalid_header(cik: str, accession: str) -> dict:
    return dict(url=fetch.header_url(cik, accession), kind="headers", cik=cik, accession=accession,
                message="header of accession must hold exactly one ACCEPTANCE-DATETIME stamp; it holds 0")


def _invalid_page(cik: str) -> dict:
    name = f"CIK{int(cik):010d}-submissions-001.json"
    return dict(url=fetch.overflow_url(name), kind="overflow_pages", cik=cik, page=name, message="m")


BOTH_HEADERS = {"0000000001-15-000007": "20150804073000", "0000000001-16-000001": "20160503163000"}
ONE_HEADER = {"0000000001-15-000007": "20150804073000"}  # the other qualifying filing's header was recorded invalid


def _fetch_dir_with(tmp_path: Path, records: list, stamps=None):
    """Fetch output: submissions, the headers in ``stamps`` and the given invalid records."""
    fetch_dir = tmp_path / "data/edgar"
    source = _edgar_dir(fetch_dir / "submissions", MAIN_ROWS, PAGE_ROWS)
    headers = _headers(fetch_dir / "headers", stamps if stamps is not None else BOTH_HEADERS)
    (fetch_dir / "invalid.json").write_text(json.dumps(records))
    return fetch_dir, source, headers


def _header_settings(headers: Path, share: float, per_cik: int = 1):
    return _edgar_settings(acceptance_time_basis="new_york_wall_time", header_dir=headers, maximum_invalid_header_share=share,
                           maximum_invalid_headers_per_cik=per_cik)


def test_a_qualifying_filing_with_an_invalid_header_is_left_out_counted_and_listed_within_the_tolerance(tmp_path):
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, [_invalid_header("1001", "0000000001-16-000001")], ONE_HEADER)
    provenance = edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 0.5), fetch_dir=fetch_dir)
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    assert written.accession.tolist() == ["0000000001-15-000007"]  # the left-out filing produces no event
    details = provenance["details"]
    assert details["qualifying_filings_excluded_invalid_header"] == 1
    assert details["qualifying_filings_excluded_invalid_header_share"] == 0.5
    assert details["excluded_invalid_header_filings"] == [dict(accession="0000000001-16-000001", cik="1001")]
    assert details["rows_dropped"]["header_invalid_at_fetch"] == 1 and details["invalid_headers_not_needed"] == 0
    assert provenance["readings"]["edgar_maximum_invalid_header_share"] == 0.5
    assert provenance["readings"]["edgar_maximum_invalid_headers_per_cik"] == 1


def test_too_many_qualifying_filings_with_invalid_headers_stop_the_parse(tmp_path):
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, [_invalid_header("1001", "0000000001-16-000001")], ONE_HEADER)
    with pytest.raises(ValueError, match=r"1 of 2 qualifying filings \(0.50000\).*edgar_maximum_invalid_header_share 0.4"):
        edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 0.4), fetch_dir=fetch_dir)
    assert not (tmp_path / "out/filings.csv").exists()
    page_dir = tmp_path / "pages"
    fetch_dir, source, headers = _fetch_dir_with(page_dir, [_invalid_page("1001")])  # a page still refuses, at any share
    with pytest.raises(ValueError, match=r"overflow page\(s\) of parsed companies failed"):
        edgar.write_filings(source, page_dir / "out", _header_settings(headers, 1.0), fetch_dir=fetch_dir)


def test_an_invalid_header_of_a_filing_that_does_not_qualify_does_not_block(tmp_path):
    # The 10-Q in MAIN_ROWS is not a qualifying filing: its header is never needed, so its record is only counted.
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, [_invalid_header("1001", "0000000001-16-000002")])
    provenance = edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 0.0), fetch_dir=fetch_dir)
    details = provenance["details"]
    assert details["invalid_headers_not_needed"] == 1 and details["qualifying_filings_excluded_invalid_header"] == 0
    assert details["rows_written"] == 2


@pytest.mark.parametrize(("records", "match"), [
    ([_invalid_header("1001", "0000000001-15-000007")], "yet a header file for it is on disk"),
    ([_invalid_header("1001", "0000000001-16-000099")], "no submissions file of that company lists the accession"),
    ([dict(url=fetch.submissions_url("1001"), kind="submissions", cik="1001", message="m")], "yet its main file is on disk"),
    ([dict(_invalid_header("1001", "0000000001-16-000001"), kind="overflow_pages")], "disagrees with its URL"),
    ([dict(_invalid_header("1001", "0000000001-16-000001"), cik="2002")], "disagrees with its URL"),
    ([dict(_invalid_header("1001", "0000000001-16-000001"), accession="0000000001-16-000003")], "disagrees with its URL"),
])
def test_fetch_records_that_disagree_with_the_files_on_disk_stop_the_parse(tmp_path, records, match):
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, records)
    with pytest.raises(ValueError, match=match):
        edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 1.0), fetch_dir=fetch_dir)



def test_one_company_losing_more_filings_than_the_per_cik_cap_stops_the_parse(tmp_path):
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, [_invalid_header("1001", "0000000001-16-000001")], ONE_HEADER)
    with pytest.raises(ValueError, match="CIK 1001 has 1 qualifying filings .* above edgar_maximum_invalid_headers_per_cik 0"):
        edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 1.0, per_cik=0), fetch_dir=fetch_dir)
    with pytest.raises(ValueError, match="whole number"):
        _edgar_settings(maximum_invalid_headers_per_cik=-1)


def test_a_co_registrant_accession_with_an_invalid_header_is_left_out_under_both_ciks_and_counted_once(tmp_path):
    fetch_dir, source, headers = _fetch_dir_with(tmp_path, [_invalid_header("1001", "0000000001-16-000001")], ONE_HEADER)
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000002002")  # the same release, also filed under CIK 2002
    provenance = edgar.write_filings(source, tmp_path / "out", _header_settings(headers, 0.5), fetch_dir=fetch_dir)
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    assert written.accession.tolist() == ["0000000001-15-000007"]  # gone under both CIKs
    details = provenance["details"]
    assert details["rows_dropped"]["header_invalid_at_fetch"] == 2 and details["qualifying_filing_rows_excluded_invalid_header"] == 2
    # Distinct accessions: 1 left out of 2 qualifying accessions (not 2 of 3 rows).
    assert details["qualifying_filings_excluded_invalid_header"] == 1 and details["qualifying_filings_distinct"] == 2
    assert details["qualifying_filings_excluded_invalid_header_share"] == 0.5
    assert details["ciks_with_excluded_invalid_header"] == 2
    assert details["excluded_invalid_header_filings"] == [dict(accession="0000000001-16-000001", cik="1001"),
                                                          dict(accession="0000000001-16-000001", cik="2002")]
    with pytest.raises(ValueError, match=r"1 of 2 qualifying filings \(0.50000\)"):  # the share uses distinct accessions
        edgar.write_filings(source, tmp_path / "out2", _header_settings(headers, 0.49), fetch_dir=fetch_dir)


# --- the registered contract (December 6, 2026; withdrawn before any claim on December 7) ----------------

REGISTERED = REPO / "config/earnings_announcement_trial_campaign.json"
CAMPAIGN_ID = "earnings_announcement_trial_20261206"
# A registered contract is immutable: the December 6 file and its record stay byte-identical after the withdrawal.
REGISTERED_FILE_SHA256 = "cacf24d810b8f0e5054a3f1663e8024e8ed04e85746ed5f572fbf399320e9cd0"
REGISTERED_RECORD_SHA256 = "4bcc7490f3cb982c04352fc8186e2a36bcb61836b024e3dde359aea6602112e1"
REGISTERED_CONTRACT_HASH = "f8d9362ce095f9714b7af1c852cdbae23db2fefbeefa08a171e605508a042831"


def _leaves(payload, prefix=""):
    out = {}
    for key, value in payload.items():
        path = f"{prefix}.{key}" if prefix else key
        out.update(_leaves(value, path) if isinstance(value, dict) else {path: value})
    return out


def test_the_registered_contract_is_the_draft_with_only_registration_fields_changed(tmp_path):
    registered, draft = json.loads(REGISTERED.read_text()), json.loads(DRAFT.read_text())
    assert registered["status"] == "registered" and registered["campaign_id"] == CAMPAIGN_ID
    assert "draft_notice" not in registered and registered["authorization"]
    assert registered["promotion_authority"] is False and registered["runtime_authority"] is False
    acceptance = registered["owner_decisions"]["registration_acceptance"]
    assert acceptance["date"] == "2026-12-06" and len(acceptance["accepted_points"]) == 8
    assert "to be shown" not in json.dumps(registered) and "accepted by the owner at registration on 2026-12-06" in json.dumps(registered)
    old, new = _leaves(draft), _leaves(registered)
    changed = {path for path in set(old) | set(new) if old.get(path) != new.get(path)}
    allowed = {"campaign_id", "status", "draft_notice", "authorization", "input_readings.note", "securities_master.note"}
    assert changed - allowed == {path for path in changed if path.startswith("owner_decisions.registration_acceptance.")}
    # No rule, parameter, threshold, cost or seed differs from the draft.
    spec, draft_spec = trial.contract_spec(registered), trial.contract_spec(draft | {"campaign_id": CAMPAIGN_ID})
    assert spec == draft_spec
    reset = json.loads(POLICY.read_text())
    assert CAMPAIGN_ID not in reset["registered_trials"]  # withdrawn on 2026-12-07: it can no longer audit or fit
    entry = next(a for a in reset["amendments"] if a["campaign_id"] == CAMPAIGN_ID)
    assert entry["contract"] == "config/earnings_announcement_trial_campaign.json" and (REPO / entry["record"]).is_file()
    assert entry["ledger"] == f"artifacts/{CAMPAIGN_ID}/campaign_state.json" and entry["date"] == "2026-12-06"
    trial.check_contract_holdout(registered, HOLDOUT)
    _policy(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/registered.json").write_text(REGISTERED.read_text())
    result = trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/registered.json"),
                       output_dir=tmp_path / "artifacts/out")
    assert result["status"] == "contract_valid" and result["registered"] is True and result["campaign_id"] == CAMPAIGN_ID


def test_the_withdrawn_december_6_contract_and_record_are_unchanged():
    assert hashlib.sha256(REGISTERED.read_bytes()).hexdigest() == REGISTERED_FILE_SHA256
    assert hashlib.sha256((REPO / "docs/RESEARCH_RESET_AMENDMENT_20261206_EARNINGS.md").read_bytes()).hexdigest() == (
        REGISTERED_RECORD_SHA256)
    assert trial.contract_hash(json.loads(REGISTERED.read_text())) == REGISTERED_CONTRACT_HASH


# --- the draft re-dated contract (registered on December 7 as earnings_announcement_trial_20261207) ------

REDATING_DRAFT = REPO / "docs/drafts/EARNINGS_REDATING_CONTRACT_DRAFT.json"


def test_the_redating_draft_differs_from_the_registered_contract_only_in_the_dating_rule():
    draft, registered = json.loads(REDATING_DRAFT.read_text()), json.loads(REGISTERED.read_text())
    assert draft["status"] == "draft_not_registered" and draft["campaign_id"] is None and "NOT REGISTERED" in draft["draft_notice"]
    assert draft["supersedes"]["campaign_id"] == CAMPAIGN_ID and "authorization" not in draft
    assert draft["release_session_rule"]["acceptance_lag_rule"] == trial.LAG_RULE_WITHIN_DEADLINE
    old, new = _leaves(registered), _leaves(draft)
    changed = {path for path in set(old) | set(new) if old.get(path) != new.get(path)}
    rules = {"release_session_rule.acceptance_lag_rule", "support_thresholds.maximum_acceptance_lag_share",
             "support_thresholds.maximum_events_with_own_release_in_ranking_window",
             f"support_thresholds.{trial.AFTER_RELEASE_SHARE_KEY}"}
    bookkeeping = {"campaign_id", "status", "draft_notice", "authorization"}
    prefixes = ("supersedes.", "owner_decisions.registration_acceptance.")
    assert {p for p in changed if not p.startswith(prefixes)} == rules | bookkeeping  # exactly these, every one changed
    assert (old["support_thresholds.maximum_acceptance_lag_share"], new["support_thresholds.maximum_acceptance_lag_share"]) == (0.1, None)
    assert old["support_thresholds.maximum_events_with_own_release_in_ranking_window"] == 0
    assert new["support_thresholds.maximum_events_with_own_release_in_ranking_window"] is None
    assert trial.AFTER_RELEASE_SHARE_KEY not in json.loads(REGISTERED.read_text())["support_thresholds"]
    assert new[f"support_thresholds.{trial.AFTER_RELEASE_SHARE_KEY}"] == 0.01
    assert not any("maximum_share_events_with_own_release" in path for path in new)  # the withdrawn 0.0001 key is gone
    with pytest.raises(trial.ContractFieldMissing, match="campaign_id"):  # the draft cannot be audited as it is
        trial.contract_spec(draft)
    spec = trial.contract_spec(draft | {"campaign_id": "earnings_announcement_trial_redating_test"})
    registered_spec = trial.contract_spec(registered)
    assert spec.lag_rule == trial.LAG_RULE_WITHIN_DEADLINE and registered_spec.lag_rule == trial.LAG_RULE_ALWAYS
    assert spec.max_lag_share is None and spec.max_after_release_share == 0.01 and spec.max_own_release_in_window is None
    assert dataclasses.replace(spec, lag_rule=trial.LAG_RULE_ALWAYS, max_lag_share=0.10, max_own_release_in_window=0,
                               max_after_release_share=None) == registered_spec  # nothing else differs


# --- the re-dated contract (registered December 7, 2026) ----------------------------------------------------

REDATED = REPO / "config/earnings_announcement_trial_20261207_campaign.json"
REDATED_ID = "earnings_announcement_trial_20261207"
REDATED_RECORD = "docs/RESEARCH_RESET_AMENDMENT_20261207_EARNINGS_REDATING.md"


def test_the_redated_contract_is_the_redating_draft_with_only_registration_fields_changed(tmp_path):
    registered, draft = json.loads(REDATED.read_text()), json.loads(REDATING_DRAFT.read_text())
    assert registered["status"] == "registered" and registered["campaign_id"] == REDATED_ID
    assert "draft_notice" not in registered and REDATED_RECORD in registered["authorization"]
    assert trial.contract_hash(registered) == "b4c34705f84542dbe5f04cc5599a392d94138ef659cf6488bc33ab8dfc138696"
    assert "Yes, do it" in registered["authorization"]
    assert registered["promotion_authority"] is False and registered["runtime_authority"] is False
    acceptance = registered["owner_decisions"]["registration_acceptance"]
    assert acceptance["date"] == "2026-12-07" and acceptance["words"] == "Yes, do it"
    assert [point.split(".")[0] for point in acceptance["accepted_points"]] == [str(k) for k in range(1, 12)]
    assert "closes as blocked, with no further loosening" in acceptance["accepted_points"][10]
    superseded = registered["supersedes"]
    assert (superseded["campaign_id"], superseded["status"], superseded["withdrawn"]) == (
        CAMPAIGN_ID, "withdrawn_before_any_claim", "2026-12-07")
    assert superseded["contract_hash"] == REGISTERED_CONTRACT_HASH == trial.contract_hash(json.loads(REGISTERED.read_text()))
    old, new = _leaves(draft), _leaves(registered)
    changed = {path for path in set(old) | set(new) if old.get(path) != new.get(path)}
    prefixes = ("supersedes.", "owner_decisions.registration_acceptance.")
    assert {p for p in changed if not p.startswith(prefixes)} == {"campaign_id", "status", "draft_notice", "authorization"}
    # No rule, parameter, threshold, cost or seed differs from the draft the owner was shown.
    spec, draft_spec = trial.contract_spec(registered), trial.contract_spec(draft | {"campaign_id": REDATED_ID})
    assert spec == draft_spec
    assert (spec.lag_rule, spec.max_lag_share, spec.max_own_release_in_window, spec.max_after_release_share) == (
        trial.LAG_RULE_WITHIN_DEADLINE, None, None, 0.01)
    reset = json.loads(POLICY.read_text())
    assert reset["enabled"] is True and REDATED_ID in reset["registered_trials"]
    entry = next(a for a in reset["amendments"] if a["campaign_id"] == REDATED_ID)
    assert entry["contract"] == "config/earnings_announcement_trial_20261207_campaign.json" and entry["record"] == REDATED_RECORD
    assert (REPO / entry["record"]).is_file() and entry["date"] == "2026-12-07"
    assert entry["ledger"] == f"artifacts/{REDATED_ID}/campaign_state.json"
    assert [(w["campaign_id"], w["status"], w["trials_claimed"], w["budget_consumed"], w["superseded_by"])
            for w in reset["withdrawn_trials"] if w["campaign_id"] == CAMPAIGN_ID] == [
        (CAMPAIGN_ID, "withdrawn_before_any_claim", 0, False, REDATED_ID)]
    trial.check_contract_holdout(registered, HOLDOUT)
    _policy(tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/registered.json").write_text(REDATED.read_text())
    result = trial.run(tmp_path, mode="validate-contract", contract_path=Path("config/registered.json"),
                       output_dir=tmp_path / "artifacts/out")
    assert result["status"] == "contract_valid" and result["registered"] is True and result["campaign_id"] == REDATED_ID
    assert result["contract_hash"] == trial.contract_hash(registered)


def test_the_withdrawn_december_6_trial_can_no_longer_be_audited_under_the_repository_policy(tmp_path):
    reset = json.loads(POLICY.read_text())
    _policy(tmp_path, registered_trials=reset["registered_trials"])
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config/withdrawn.json").write_text(REGISTERED.read_text())
    with pytest.raises(ValueError, match="registered_trials"):  # refused before any ledger or data is read
        trial.run(tmp_path, mode="support-audit", contract_path=Path("config/withdrawn.json"),
                  output_dir=tmp_path / "artifacts/out", data_manifest=tmp_path / "missing_manifest.json")
