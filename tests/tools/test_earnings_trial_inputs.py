"""The earnings trial's holdout guard, its draft contract and its offline vendor parsers, on synthetic files only."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import subprocess
from datetime import time, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ai_trading.config.research_policy import holdout_window
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools import earnings_trial_sharadar as sharadar

REPO = Path(__file__).resolve().parents[2]
POLICY = REPO / "config/research_reset.json"
EXAMPLE = REPO / "tests/fixtures/earnings_preannouncement_trial/example_contract.json"
DRAFT = REPO / "docs/drafts/EARNINGS_ANNOUNCEMENT_TRIAL_CONTRACT_DRAFT.json"
HOLDOUT = trial.policy_holdout(REPO)
# Still null in the draft after the December 5 settlement (decision sheet section 3): the registration date and IR1.
OPEN_FIELDS = {"campaign_id", "input_readings.edgar_acceptance_time_basis"}
# Test-only stand-ins for the open items, so the approved values can be checked against the runner; none is a choice.
STAND_INS = {"campaign_id": "earnings_announcement_trial_test", "input_readings.edgar_acceptance_time_basis": "utc_instant"}
REAL_ROOT_CHECK = trial.require_repository_root


@pytest.fixture(autouse=True)
def _temporary_repository_roots(monkeypatch):
    """The parsers' CLIs and the runner run against temporary roots here; the real check has its own tests."""
    monkeypatch.setattr(trial, "require_repository_root", lambda root: Path(root).resolve())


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
    for k, (bad, match) in enumerate(((("0001-16-000009", {"not": "a form"}, "2.02", "09/15/2026 16:30", "2016-05-03"), "acceptanceDateTime"),
                       (("0001-16-000009", {"not": "a form"}, "2.02", None, "2016-05-03"), "acceptanceDateTime is blank"),
                       (("0001-16-000009", {"not": "a form"}, "2.02", "2016-02-30T20:30:00.000Z", ""), "real calendar"),
                       (("0001-16-000009", {"not": "a form"}, "2.02", "2016-05-03T20:30:00.000Z", "05/03/2016"),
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
                    exchanges=("NYSE", "NASDAQ", "NYSEMKT"),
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
    values = dict(forms=("8-K",), release_history_start="2015-01-02", development_end="2018-12-31", holdout=HOLDOUT,
                  acceptance_time_basis="utc_instant", rows_after_development_end="drop_after_loading_whole_file",
                  sec_user_agent="synthetic-test-agent", contract_sha256=trial.contract_hash(example()))
    return edgar.EdgarSettings(**(values | changes))


MAIN_ROWS = [
    ("0001-16-000001", "8-K", "2.02,9.01", "2016-05-03T20:30:00.000Z", "2016-05-03"),
    ("0001-16-000002", "10-Q", "", "2016-05-04T20:30:00.000Z", "2016-03-31"),
    ("0001-16-000003", "8-K/A", "2.02", "2016-05-06T14:00:00.000Z", "2016-05-03"),
    ("0001-26-000004", "8-K", "2.02", f"{HOLDOUT[0]}T20:30:00.000Z", HOLDOUT[0]),
    ("0001-26-000005", "8-K", "2.02", "2026-01-05T20:30:00.000Z", "2026-01-05"),
]
PAGE_ROWS = [
    ("0001-14-000006", "8-K", "2.02", "2014-11-03T12:00:00.000Z", "2014-11-03"),
    ("0001-15-000007", "8-K", "5.02, 2.02", "2015-08-04T11:30:00.000Z", "2015-07-31"),
]


def test_edgar_submissions_become_runner_filings_the_runner_reads(tmp_path):
    source = _edgar_dir(tmp_path / "edgar", MAIN_ROWS, PAGE_ROWS)
    provenance = edgar.write_filings(source, tmp_path / "out", _edgar_settings())
    written = pd.read_csv(tmp_path / "out/filings.csv", dtype=str)
    assert list(written.columns) == trial.FILING_COLUMNS
    assert written.to_dict("records") == [  # the main file, then the overflow page it lists
        dict(accession="0001-16-000001", cik="1001", form="8-K", items="2.02;9.01", accepted_at="2016-05-03T20:30:00+00:00",
             period_of_report="2016-05-03"),
        dict(accession="0001-15-000007", cik="1001", form="8-K", items="5.02;2.02", accepted_at="2015-08-04T11:30:00+00:00",
             period_of_report="2015-07-31")]
    details = provenance["details"]
    assert details["rows_dropped"] == dict(after_development_end=2, other_forms=2, before_release_history_start=1)
    assert details["rows_read"] == 7 and details["rows_written"] == 2 and details["files_read"] == 2
    assert provenance["network_used"] is False
    assert "synthetic-test-agent" not in (tmp_path / "out/filings_provenance.json").read_text()
    assert provenance["adapter"] == trial.EDGAR_ADAPTER and provenance["contract_sha256"] == trial.contract_hash(example())
    assert provenance["readings"] == dict(edgar_acceptance_time_basis="utc_instant",
                                          edgar_rows_after_development_end="drop_after_loading_whole_file")
    reader, spec = _reader(tmp_path / "inputs", {"filings": tmp_path / "out/filings.csv"},
                           provenance={"filings": tmp_path / "out/filings_provenance.json"})
    assert reader.declarations()["filings"] == dict(accepted_at_basis="utc_instant", event_provider="sec_edgar")
    parsed = reader.filings(spec)
    assert sorted(parsed.accession) == ["0001-15-000007", "0001-16-000001"]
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
    ({"sec_user_agent": " "}, "sec_user_agent is required"),
    ({"acceptance_time_basis": "assume_utc"}, "acceptance_time_basis is an open owner decision"),
    ({"rows_after_development_end": "keep"}, "rows_after_development_end is an open owner decision"),
    ({"rows_after_development_end": "drop_by_date_before_reading_other_fields"}, "open owner decision"),  # renamed
    ({"contract_sha256": ""}, "contract_sha256"),
    ({"development_end": HOLDOUT[0]}, "before the holdout"),
])
def test_edgar_open_settings_are_required(changes, match):
    with pytest.raises(ValueError, match=match):
        _edgar_settings(**changes)


def test_edgar_cli_requires_the_user_agent_and_reads_the_holdout_from_the_policy(tmp_path):
    source, out = tmp_path / "data/edgar", tmp_path / "artifacts/out"
    base = ["--repository-root", str(tmp_path), "--contract", str(EXAMPLE), "--data-dir", str(source)]
    with pytest.raises(SystemExit):
        edgar.main([*base, "--output-dir", str(out)])
    with pytest.raises(SystemExit):  # the readings come from the contract, never from the command line
        edgar.main([*base, "--output-dir", str(out), "--sec-user-agent", "synthetic-test-agent",
                    "--acceptance-time-basis", "utc_instant"])
    _policy(tmp_path)
    _edgar_dir(source, MAIN_ROWS[:3])
    with pytest.raises(ValueError, match="data/ or artifacts/"):
        edgar.main([*base, "--output-dir", str(tmp_path / "out"), "--sec-user-agent", "synthetic-test-agent"])
    assert edgar.main([*base, "--output-dir", str(out), "--sec-user-agent", "synthetic-test-agent"]) == 0
    written = json.loads((out / "filings_provenance.json").read_text())
    assert written["details"]["holdout"] == list(HOLDOUT)
    assert written["readings"]["edgar_rows_after_development_end"] == example()["input_readings"]["edgar_rows_after_development_end"]
    with pytest.raises(ValueError, match="not the git top-level"):
        REAL_ROOT_CHECK(tmp_path)


def test_edgar_refuses_co_registrant_accessions_missing_report_dates_and_stray_files(tmp_path):
    source = _edgar_dir(tmp_path / "a", MAIN_ROWS[:1])
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000002002")
    with pytest.raises(ValueError, match="co-registrant"):
        edgar.write_filings(source, tmp_path / "out", _edgar_settings())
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


def test_edgar_counts_every_co_registrant_accession_before_refusing(tmp_path):
    source = _edgar_dir(tmp_path / "a", MAIN_ROWS[:1])
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000002002")
    _edgar_dir(source, MAIN_ROWS[:1], cik="0000003003")
    with pytest.raises(ValueError, match="1 accession.*co-registrant.*0001-16-000001 under CIKs 1001, 2002, 3003.*open owner"):
        edgar.write_filings(source, tmp_path / "out", _edgar_settings())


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
        securities=dict(securities_master_basis="static_snapshot"))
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
    # The TICKERS snapshot is refused by the runner whatever the manifest says: the manifest cannot declare it.
    sharadar.write_inputs(_sharadar_dir(tmp_path / "c"), tmp_path / "out", _sharadar_settings())
    records = {name: tmp_path / "out/sharadar_provenance.json" for name in ("prices", "securities")}
    files = {"prices": tmp_path / "out/prices.csv", "securities": tmp_path / "out/securities.csv"}
    with pytest.raises(ValueError, match="static securities snapshot"):
        _reader(tmp_path / "inputs", files, provenance=records)
    record = json.loads(records["securities"].read_text())
    record["declarations"]["securities"] = dict(securities_master_basis="point_in_time_history")
    (tmp_path / "forged.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="contradicts what ai_trading/tools/earnings_trial_sharadar.py writes"):
        _reader(tmp_path / "inputs2", files, provenance=dict(records, securities=tmp_path / "forged.json"))
    with pytest.raises(ValueError, match="no dated history"):  # the same rows under a synthetic history declaration
        _reader(tmp_path / "inputs3", {"securities": tmp_path / "out/securities.csv"})[0].securities()
