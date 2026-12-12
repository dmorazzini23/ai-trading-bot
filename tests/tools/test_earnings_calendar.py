"""The point-in-time earnings calendar: synthetic stores, a fake SEC client, no network and no real data."""
from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from ai_trading.tools import earnings_calendar as cal, earnings_preannouncement_trial as trial, earnings_trial_edgar as edgar
from ai_trading.tools import earnings_trial_edgar_fetch as fetch, earnings_trial_sharadar as sharadar
from ai_trading.tools.registered_strategy_trial import digest

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = trial.policy_holdout(REPO)
NEW_YORK = ZoneInfo("America/New_York")
BOUND = "2018-12-31"
AGENT = "Synthetic Tester synthetic@example.invalid"
CIK = "0000001001"

# accession, form, items, acceptanceDateTime (UTC), reportDate
MAIN_ROWS = [
    ("0000000001-16-000001", "8-K", "2.02", "2016-05-03T11:00:00.000Z", "2016-05-03"),  # 07:00 New York, before the open
    ("0000000001-16-000002", "8-K", "2.02,9.01", "2016-05-05T20:30:00.000Z", "2016-05-05"),  # 16:30, after the close
    ("0000000001-16-000003", "8-K", "2.02", "2016-05-10T14:00:00.000Z", "2016-05-10"),  # 10:00, during the session
    ("0000000001-16-000004", "8-K", "2.02", "2016-07-01T21:45:00.000Z", "2016-07-01"),  # 17:45 Friday before July 4
    ("0000000001-16-000005", "8-K", "2.02", "2016-10-07T21:45:00.000Z", "2016-10-07"),  # 17:45 Friday before Columbus Day
    ("0000000001-16-000006", "10-Q", "", "2016-05-04T20:30:00.000Z", "2016-03-31"),
    ("0000000001-16-000007", "8-K", "5.02", "2016-06-01T20:30:00.000Z", "2016-06-01"),
    ("0000000001-16-000013", "8-K/A", "2.02", "2016-05-06T14:00:00.000Z", "2016-05-05"),  # an amendment: never kept
    ("0000000001-26-000008", "8-K", "2.02", f"{HOLDOUT[0]}T20:30:00.000Z", HOLDOUT[0]),
    ("0000000001-19-000009", "8-K", "2.02", "2019-01-05T20:30:00.000Z", "2019-01-05"),
]
PAGE_ROWS = [("0000000001-14-000010", "8-K", "2.02", "2014-11-03T12:00:00.000Z", "2014-11-03")]  # 07:00 EST
KEPT = ["0000000001-14-000010", "0000000001-16-000001", "0000000001-16-000002", "0000000001-16-000003",
        "0000000001-16-000004", "0000000001-16-000005"]
LATER_DATA_DATES = (HOLDOUT[0], "2026-02-02", "2026-01-05", "2026-11-30", "2019-01-05", "2019-01-03")


def _arrays(rows):
    return {key: [row[i] for row in rows] for i, key in enumerate(edgar.SUBMISSION_ARRAYS)}


def _main(rows, cik=CIK, pages=()):
    return dict(cik=cik, name="Synthetic Co", tickers=["SYN"], filings=dict(recent=_arrays(rows), files=list(pages)))


def _stamp(utc_text):
    """The header's New York wall-clock stamp of a UTC acceptance text (a correct header)."""
    instant = datetime.fromisoformat(utc_text[:19]).replace(tzinfo=UTC)
    return instant.astimezone(NEW_YORK).strftime("%Y%m%d%H%M%S")


def _header(accession, stamp):
    return (f"<SEC-HEADER>{accession}.hdr.sgml : {stamp[:8]}\n<ACCEPTANCE-DATETIME>{stamp}\n"
            f"ACCESSION NUMBER:\t\t{accession}\nCONFORMED SUBMISSION TYPE:\t8-K\n</SEC-HEADER>\n")


def _store(directory: Path, cik=CIK, main_rows=MAIN_ROWS, page_rows=PAGE_ROWS, headers=None) -> Path:
    """A raw store in the fetch tool's layout: a main file listing one page on disk and one older page that lies
    wholly before Item 2.02 (not on disk), plus the given headers."""
    submissions = directory / "submissions"
    submissions.mkdir(parents=True, exist_ok=True)
    pages = [dict(name=f"CIK{cik}-submissions-001.json", filingFrom="2009-01-02", filingTo="2015-12-31"),
             dict(name=f"CIK{cik}-submissions-002.json", filingFrom="1994-01-03", filingTo="2003-12-31")]
    (submissions / f"CIK{cik}.json").write_text(json.dumps(_main(main_rows, cik, pages)))
    (submissions / f"CIK{cik}-submissions-001.json").write_text(json.dumps(_arrays(page_rows)))
    if headers:
        (directory / "headers").mkdir(exist_ok=True)
        for accession, stamp in headers.items():
            (directory / "headers" / edgar.header_file_name(accession)).write_text(_header(accession, stamp))
    return directory


def _parse(tmp_path, stores, bound=BOUND, **options):
    return cal.parse(tmp_path / "calendar", stores=stores, bound=bound, **options)


def _rows(tmp_path):
    return pd.read_csv(tmp_path / "calendar" / "calendar" / "calendar.csv", dtype=str, keep_default_na=False)


def _load(tmp_path, as_of, ciks=frozenset({"1001"}), **options):
    """The reader; most fixtures carry no header, so unconfirmed times are allowed unless a test says otherwise."""
    options.setdefault("allow_unconfirmed_times", True)
    return cal.load_calendar(as_of, root=tmp_path / "calendar", ciks=set(ciks), **options)


# --- window and dating rules ----------------------------------------------------------------------------------------

def test_the_upper_bound_must_precede_2026_and_the_holdout():
    assert cal.check_upper_bound("2025-12-31") == "2025-12-31"
    for bad in ("2026-01-01", HOLDOUT[0], "2025-12-31T00:00", "2025-1-31", "2003-01-01"):
        with pytest.raises(ValueError):
            cal.check_upper_bound(bad)


def _ny(*parts):
    return datetime(*parts, tzinfo=NEW_YORK)


@pytest.mark.parametrize(("accepted", "public", "session"), [
    (_ny(2016, 5, 4, 17, 29, 59), _ny(2016, 5, 4, 17, 29, 59), "2016-05-05"),  # just before 17:30: at acceptance
    (_ny(2016, 5, 4, 17, 30, 0), _ny(2016, 5, 5, 6, 0), "2016-05-05"),  # 17:30:00 exactly: delayed (stamps truncated)
    (_ny(2016, 5, 4, 17, 30, 1), _ny(2016, 5, 5, 6, 0), "2016-05-05"),
    (_ny(2016, 5, 4, 9, 29, 59), _ny(2016, 5, 4, 9, 29, 59), "2016-05-04"),  # before the open: that session
    (_ny(2016, 5, 4, 9, 30, 0), _ny(2016, 5, 4, 9, 30, 0), "2016-05-05"),  # at the open: strictly after, next session
    (datetime(2016, 5, 12, 0, 30, tzinfo=UTC), _ny(2016, 5, 12, 6, 0), "2016-05-12"),  # 20:30 New York the day before
    (_ny(2016, 3, 11, 18, 0), _ny(2016, 3, 14, 6, 0), "2016-03-14"),  # Friday EST, Monday EDT across the DST change
    (_ny(2016, 3, 25, 7, 0), _ny(2016, 3, 25, 7, 0), "2016-03-28"),  # Good Friday: federal business day, exchange shut
    (_ny(2021, 12, 30, 18, 0), _ny(2022, 1, 3, 6, 0), "2022-01-03"),  # Dec 31 observed New Year, exchange open
    (_ny(2016, 11, 10, 18, 0), _ny(2016, 11, 14, 6, 0), "2016-11-14"),  # Veterans Day, exchange open
    (_ny(2012, 10, 26, 18, 0), _ny(2012, 10, 29, 6, 0), "2012-10-31"),  # the 2012 storm closure
    (_ny(2016, 11, 25, 13, 30), _ny(2016, 11, 25, 13, 30), "2016-11-28"),  # after a half day's close
    (_ny(2025, 12, 31, 18, 0), _ny(2026, 1, 2, 6, 0), "2026-01-02"),  # the year end
])
def test_public_instant_and_first_tradable_session_at_the_edges(accepted, public, session):
    instant = cal.public_instant(accepted.astimezone(UTC))
    assert instant == public.astimezone(UTC)
    sessions = cal.exchange_sessions(accepted.date() - timedelta(days=7), accepted.date() + timedelta(days=14))
    assert sessions.first_open_after(instant) == session


def test_parse_keeps_item_202_filings_inside_the_window_with_times_sessions_and_provenance(tmp_path):
    headers = {"0000000001-16-000002": "20160505163000", "0000000001-14-000010": "20141103070000"}  # EDT and EST
    store = _store(tmp_path / "store", headers=headers)
    manifest = _parse(tmp_path, [store])
    rows = _rows(tmp_path).set_index("accession")
    assert list(rows.index) == KEPT  # no 10-Q, no Item 5.02, no 8-K/A, nothing after the bound
    assert rows.first_tradable_session.to_dict() == dict(zip(KEPT, [
        "2014-11-03", "2016-05-03", "2016-05-06", "2016-05-11", "2016-07-05", "2016-10-11"]))
    late = rows.loc["0000000001-16-000005"]
    assert late.accepted_at_utc == "2016-10-07T21:45:00+00:00" and late.public_at_utc == "2016-10-11T10:00:00+00:00"
    assert rows.loc["0000000001-16-000002", "items"] == "2.02;9.01"
    assert rows.header_check.to_dict() == {a: "agrees" if a in headers else "no_header" for a in KEPT}
    assert set(rows.time_reading) == {"sampled"} and set(rows.parser_version) == {cal.PARSER_VERSION}
    main = store / "submissions" / f"CIK{CIK}.json"
    assert rows.loc["0000000001-16-000001", "source_file"] == main.name
    assert rows.loc["0000000001-16-000001", "source_sha256"] == digest(main)
    assert rows.loc["0000000001-16-000001", "source_store"] == str(store.resolve())
    assert rows.loc["0000000001-16-000002", "header_sha256"] == digest(store / "headers" / "0000000001-16-000002.hdr.sgml")
    assert manifest["counts"]["overflow_pages_outside_window"] == 1  # the pre-2004 page is never needed
    assert manifest["counts"]["dropped_after_development_end"] == 2  # 2019 and the holdout row
    assert manifest["counts"]["dropped_other_forms"] == 2  # the 10-Q and the 8-K/A
    assert manifest["header_clock_classes"] == {"json_reads_utc": 2}
    assert manifest["parsed_ciks"] == ["1001"] and manifest["companies"]["1001"]["time_reading"] == "sampled"
    assert set(manifest["code_sha256"]) == set(cal.CODE_FILES)
    assert manifest["definition"]["exchange_calendar"].startswith("pandas_market_calendars==")
    sources = pd.read_csv(tmp_path / "calendar" / "calendar" / "sources.csv", dtype=str)
    assert set(sources.file) == {main.name, f"CIK{CIK}-submissions-001.json", "0000000001-16-000002.hdr.sgml",
                                 "0000000001-14-000010.hdr.sgml"}


def test_the_bound_day_keeps_a_new_york_evening_filing_only_while_its_utc_date_is_inside(tmp_path):
    rows = [("0000000001-25-000001", "8-K", "2.02", "2025-12-31T23:00:00.000Z", "2025-12-31"),  # 18:00 New York
            ("0000000001-26-000002", "8-K", "2.02", "2026-01-01T00:30:00.000Z", "2025-12-31")]  # 19:30 New York
    _parse(tmp_path, [_store(tmp_path / "store", main_rows=rows, page_rows=[])], bound="2025-12-31")
    kept = _rows(tmp_path)
    assert list(kept.accession) == ["0000000001-25-000001"]
    assert (kept.public_at_utc[0], kept.first_tradable_session[0]) == ("2026-01-02T11:00:00+00:00", "2026-01-02")


@pytest.mark.parametrize(("stamp", "clock"), [
    ("20160503110000", "json_reads_new_york"),  # the JSON clock read New York time: the true instant is 4 hours later
    ("20160503080000", "other"),  # a header one hour later than the JSON time
    ("20160503060000", "other"),  # a header one hour earlier than the JSON time
    ("20160504080000", "other"),  # a header that would move the row a day
])
def test_a_company_whose_header_disagrees_is_quarantined_and_the_rest_is_built(tmp_path, caplog, stamp, clock):
    store = _store(tmp_path / "store", headers={"0000000001-16-000001": stamp})
    other = _store(tmp_path / "other", cik="0000002002", main_rows=MAIN_ROWS[1:3], page_rows=[])
    with caplog.at_level(logging.WARNING):
        manifest = _parse(tmp_path, [store, other])
    assert "EARNINGS_CALENDAR_QUARANTINED" in caplog.text
    entry = manifest["quarantined"]["1001"]
    assert entry["headers_disagreeing"] == 1 and clock in entry["reason"] and "0000000001-16-000001" in entry["reason"]
    assert manifest["companies"]["1001"]["status"] == "quarantined"
    assert manifest["counts"]["rows_withheld_quarantine"] == 6
    assert set(_rows(tmp_path).cik) == {"2002"}  # every other company is built
    with pytest.raises(ValueError, match=r"1 are quarantined .*'1001'"):
        _load(tmp_path, date(2018, 1, 2), {"1001", "2002"})
    read = _load(tmp_path, date(2018, 1, 2), {"1001", "2002"}, allow_uncovered=True)
    assert dict(zip(read.coverage.cik, read.coverage.status)) == {"1001": "quarantined", "2002": "parsed"}
    assert set(read.rows.cik) == {"2002"}


def test_a_quarantine_cannot_be_lifted_by_deleting_the_header_or_the_company(tmp_path):
    store = _store(tmp_path / "store", headers={"0000000001-16-000001": "20160503080000"})
    first = _parse(tmp_path, [store])["quarantined"]["1001"]
    header = store / "headers" / "0000000001-16-000001.hdr.sgml"
    header.unlink()
    with pytest.raises(ValueError, match="1 raw file"):
        _parse(tmp_path, [store])
    manifest = _parse(tmp_path, [store], allow_removal=True)
    assert manifest["quarantined"]["1001"]["carried_from_earlier_parse"] is True
    assert manifest["quarantined"]["1001"]["since"] == first["since"] and _rows(tmp_path).empty
    for path in (store / "submissions").iterdir():
        path.unlink()
    manifest = _parse(tmp_path, [store], allow_removal=True)
    assert "1001" in manifest["quarantined"] and manifest["companies"]["1001"]["status"] == "quarantined"


def test_a_needed_page_absent_from_disk_stops_the_parse(tmp_path):
    store = _store(tmp_path / "store")
    (store / "submissions" / f"CIK{CIK}-submissions-001.json").unlink()
    with pytest.raises(ValueError, match="inside the window that are not on disk"):
        _parse(tmp_path, [store])


# --- stores ---------------------------------------------------------------------------------------------------------

def test_a_company_in_two_stores_is_taken_from_the_first_and_must_agree(tmp_path):
    first = _store(tmp_path / "a")
    later_rows = MAIN_ROWS + [("0000000001-26-000011", "8-K", "2.02", "2026-03-02T20:30:00.000Z", "2026-03-02")]
    second = _store(tmp_path / "b", main_rows=later_rows)  # fetched later: only rows after the bound differ
    manifest = _parse(tmp_path, [first, second])
    assert manifest["counts"]["ciks_cross_checked_between_stores"] == 1
    assert set(_rows(tmp_path).source_store) == {str(first.resolve())}
    sources = pd.read_csv(tmp_path / "calendar" / "calendar" / "sources.csv", dtype=str)
    assert set(sources.store) == {str(first.resolve()), str(second.resolve())}  # the second store is hash-tracked too
    shifted = [r if r[0] != "0000000001-16-000003" else r[:3] + ("2016-05-10T15:00:00.000Z",) + r[4:] for r in MAIN_ROWS]
    _store(tmp_path / "c", main_rows=shifted)
    with pytest.raises(ValueError, match="disagree"):
        cal.parse(tmp_path / "other", stores=[first, tmp_path / "c"], bound=BOUND)
    third = _store(tmp_path / "d")
    (third / "submissions" / f"CIK{CIK}-submissions-001.json").unlink()
    with pytest.raises(ValueError, match="not on disk"):
        cal.parse(tmp_path / "third", stores=[first, third], bound=BOUND)


def test_a_co_registrant_filing_is_kept_under_every_cik_even_across_stores_and_must_agree(tmp_path):
    store = _store(tmp_path / "store")
    other = _store(tmp_path / "other", cik="0000002002", main_rows=MAIN_ROWS[:1], page_rows=[])
    _parse(tmp_path, [store, other])
    rows = _rows(tmp_path)
    assert sorted(rows[rows.accession == "0000000001-16-000001"].cik) == ["1001", "2002"]
    moved = [MAIN_ROWS[0][:3] + ("2016-05-03T11:05:00.000Z",) + MAIN_ROWS[0][4:]]
    _store(tmp_path / "moved", cik="0000002002", main_rows=moved, page_rows=[])
    with pytest.raises(ValueError, match="co-registrant accession 0000000001-16-000001"):
        cal.parse(tmp_path / "again", stores=[store, tmp_path / "moved"], bound=BOUND)


def test_a_raw_file_that_changed_since_the_last_parse_stops_the_next(tmp_path):
    store = _store(tmp_path / "store")
    _parse(tmp_path, [store])
    page = store / "submissions" / f"CIK{CIK}-submissions-001.json"
    page.write_text(json.dumps(_arrays(PAGE_ROWS)) + " ")
    with pytest.raises(ValueError, match="changed since the last parse"):
        _parse(tmp_path, [store])


def test_a_company_or_file_gone_since_the_last_parse_stops_the_next_unless_removal_is_allowed(tmp_path):
    store = _store(tmp_path / "store", headers={"0000000001-16-000002": "20160505163000"})
    other = _store(tmp_path / "other", cik="0000002002", main_rows=MAIN_ROWS[1:2], page_rows=[])
    _parse(tmp_path, [store, other])
    (store / "headers" / "0000000001-16-000002.hdr.sgml").unlink()
    with pytest.raises(ValueError, match="0 company.*1 raw file"):
        _parse(tmp_path, [store, other])
    for path in (other / "submissions").iterdir():
        path.unlink()
    with pytest.raises(ValueError, match="1 company.*gone"):
        _parse(tmp_path, [store, other])
    manifest = _parse(tmp_path, [store, other], allow_removal=True)
    assert manifest["removal_allowed"] is True and manifest["removed"]["ciks"] == ["2002"]
    assert len(manifest["removed"]["files"]) == 3 and manifest["parsed_ciks"] == ["1001"]


def test_the_calendar_must_live_outside_every_checkout(tmp_path):
    with pytest.raises(ValueError, match="outside every git checkout"):
        cal.parse(REPO / "artifacts" / "earnings-calendar-test", stores=[_store(tmp_path / "store")], bound=BOUND)
    assert not (REPO / "artifacts" / "earnings-calendar-test").exists()


def test_parse_and_audit_refuse_to_run_beside_a_fetch_or_another_run(tmp_path):
    store = _store(tmp_path / "store")
    with cal.BoundedStore(tmp_path / "calendar" / "raw", BOUND):
        with pytest.raises(ValueError, match="another fetch or parse holds"):
            _parse(tmp_path, [store])
    _parse(tmp_path, [store])
    with cal.calendar_lock(tmp_path / "calendar"):
        with pytest.raises(ValueError, match="another calendar run holds"):
            _parse(tmp_path, [store])
        with pytest.raises(ValueError, match="another calendar run holds"):
            cal.audit(tmp_path / "calendar", master=tmp_path / "none.csv", categories=cal.DEFAULT_CATEGORIES,
                      exchanges=cal.DEFAULT_EXCHANGES, references=[])


# --- reader ---------------------------------------------------------------------------------------------------------

def test_the_reader_returns_only_rows_public_as_of(tmp_path):
    _parse(tmp_path, [_store(tmp_path / "store")])
    assert list(_load(tmp_path, date(2016, 5, 3)).rows.accession) == ["0000000001-14-000010"]  # a date is midnight NY
    opening = datetime(2016, 5, 5, 13, 30, tzinfo=UTC)
    assert list(_load(tmp_path, opening).rows.accession) == KEPT[:2]
    public = datetime(2016, 5, 5, 20, 30, tzinfo=UTC)  # 16-000002's public instant: inclusive
    assert list(_load(tmp_path, public).rows.accession) == KEPT[:3]
    assert list(_load(tmp_path, public - timedelta(seconds=1)).rows.accession) == KEPT[:2]
    london = datetime(2016, 5, 5, 21, 30, tzinfo=ZoneInfo("Europe/London"))  # 20:30 UTC in summer time
    assert list(_load(tmp_path, london).rows.accession) == KEPT[:3]
    assert list(_load(tmp_path, pd.Timestamp("2016-05-05T20:30:00Z")).rows.accession) == KEPT[:3]
    assert "0000000001-16-000005" not in set(_load(tmp_path, date(2016, 10, 11)).rows.accession)
    assert "0000000001-16-000005" in set(_load(tmp_path, datetime(2016, 10, 11, 10, 0, tzinfo=UTC)).rows.accession)
    for naive in (datetime(2016, 5, 5, 13, 30), pd.Timestamp("2016-05-05T13:30:00")):
        with pytest.raises(ValueError, match="time zone"):
            _load(tmp_path, naive)
    end = datetime(2019, 1, 1, tzinfo=NEW_YORK)
    assert list(_load(tmp_path, end).rows.accession) == KEPT
    with pytest.raises(ValueError, match="upper bound"):
        _load(tmp_path, end + timedelta(seconds=1))


def test_the_reader_reports_coverage_and_refuses_an_uncovered_company_unless_asked(tmp_path):
    store = _store(tmp_path / "store")
    _store(tmp_path / "store", cik="0000002002", main_rows=MAIN_ROWS[5:6], page_rows=[])  # parsed, no Item 2.02 row
    (store / "not_found.json").write_text(json.dumps([fetch.submissions_url("3003")]))
    _parse(tmp_path, [store])
    read = _load(tmp_path, date(2018, 1, 2), {"1001", "2002"})
    assert set(read.rows.cik) == {"1001"} and list(read.coverage.status) == ["parsed", "parsed"]
    assert list(read.coverage.time_reading) == ["none", "no_rows"]
    with pytest.raises(ValueError, match=r"1 requested company\(ies\) were never parsed .*'4004'.*, 1 had no SEC"):
        _load(tmp_path, date(2018, 1, 2), {"1001", "3003", "4004"})
    listed = _load(tmp_path, date(2018, 1, 2), {"1001", "3003", "4004"}, allow_uncovered=True)
    assert dict(zip(listed.coverage.cik, listed.coverage.status)) == {
        "1001": "parsed", "3003": "not_found_at_fetch", "4004": "not_covered"}
    with pytest.raises(ValueError, match="name the companies"):
        _load(tmp_path, date(2018, 1, 2), set())


def test_the_reader_returns_and_checks_the_hashes_a_trial_pins(tmp_path):
    _parse(tmp_path, [_store(tmp_path / "store")])
    directory = tmp_path / "calendar" / "calendar"
    read = _load(tmp_path, date(2017, 1, 3))
    assert read.calendar_sha256 == digest(directory / "calendar.csv")
    assert read.manifest_sha256 == digest(directory / "manifest.json")
    assert read.definition_sha256 == cal.definition_hash(BOUND)
    _load(tmp_path, date(2017, 1, 3), expected_calendar_sha256=read.calendar_sha256,
          expected_manifest_sha256=read.manifest_sha256)
    with pytest.raises(ValueError, match="not the pinned file"):
        _load(tmp_path, date(2017, 1, 3), expected_calendar_sha256="0" * 64)
    with pytest.raises(ValueError, match="not the pinned one"):
        _load(tmp_path, date(2017, 1, 3), expected_manifest_sha256="0" * 64)


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_the_reader_refuses_a_tampered_or_stale_calendar(tmp_path, monkeypatch):
    _parse(tmp_path, [_store(tmp_path / "store")])
    directory = tmp_path / "calendar" / "calendar"
    pristine = {name: (directory / name).read_text() for name in ("calendar.csv", "sources.csv", "manifest.json")}

    def restore():
        for name, text in pristine.items():
            (directory / name).write_text(text)

    _edit(directory / "calendar.csv", "2016-05-06", "2016-05-05")
    with pytest.raises(ValueError, match="calendar.csv is not the file the parse wrote"):
        _load(tmp_path, date(2017, 1, 3))
    restore()
    _edit(directory / "sources.csv", "CIK", "cik")
    with pytest.raises(ValueError, match="sources.csv is not the file"):
        _load(tmp_path, date(2017, 1, 3))
    restore()
    _edit(directory / "manifest.json", f'"upper_bound": "{BOUND}"', '"upper_bound": "2026-12-31"')
    with pytest.raises(ValueError, match="must fall before 2026"):
        _load(tmp_path, date(2026, 10, 1))
    restore()
    _edit(directory / "manifest.json", f'"upper_bound": "{BOUND}"', '"upper_bound": "2019-06-30"')
    with pytest.raises(ValueError, match="another definition"):
        _load(tmp_path, date(2019, 3, 1))
    restore()
    _edit(directory / "manifest.json", f'"parser_version": "{cal.PARSER_VERSION}"', '"parser_version": "older"')
    with pytest.raises(ValueError, match="rerun parse"):
        _load(tmp_path, date(2017, 1, 3))
    restore()
    monkeypatch.setattr(cal, "calendar_library_version", lambda: "0.0.1")
    with pytest.raises(ValueError, match="pandas_market_calendars==0.0.1"):
        _load(tmp_path, date(2017, 1, 3))
    monkeypatch.undo()
    monkeypatch.setattr(cal, "code_hashes", lambda: {name: "0" * 64 for name in cal.CODE_FILES})
    with pytest.raises(ValueError, match="built by other code"):
        _load(tmp_path, date(2017, 1, 3))
    monkeypatch.undo()
    (directory / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        _load(tmp_path, date(2017, 1, 3))


# --- plan -----------------------------------------------------------------------------------------------------------

def _master(path: Path, rows) -> Path:
    columns = ["table", "permaticker", "ticker", "category", "exchange", "firstpricedate", "lastpricedate", "secfilings"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


LINK = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK="
MASTER_ROWS = [
    (sharadar.PRICE_TABLE, "1", "AAA", "Domestic Common Stock", "NYSE", "2000-01-03", "", LINK + "0000001001"),
    (sharadar.PRICE_TABLE, "2", "BBB", "Domestic Common Stock", "NASDAQ", "2010-01-04", "2015-06-30", LINK + "0000003003"),
    (sharadar.PRICE_TABLE, "3", "CCC", "Domestic Common Stock Primary Class", "NYSE", "2012-01-03", "", LINK + "0000004004"),
    (sharadar.PRICE_TABLE, "4", "DDD", "ADR Common Stock", "NYSE", "2012-01-03", "", LINK + "0000005005"),
    (sharadar.PRICE_TABLE, "5", "EEE", "Domestic Common Stock", "NYSE", "2020-01-02", "", LINK + "0000006006"),
    (sharadar.PRICE_TABLE, "6", "FFF", "Domestic Common Stock", "NYSE", "1999-01-04", "2003-01-02", LINK + "0000007007"),
    (sharadar.PRICE_TABLE, "7", "GGG", "Domestic Common Stock", "NYSE", "2011-01-03", "", ""),
    ("funds", "8", "HHH", "Domestic Common Stock", "NYSE", "2011-01-03", "", LINK + "0000008008"),
]


def test_plan_lists_only_what_is_missing_and_estimates_the_requests_including_the_header_sample(tmp_path):
    store = _store(tmp_path / "store")
    (store / "not_found.json").write_text(json.dumps([fetch.submissions_url("3003")]))
    master = _master(tmp_path / "TICKERS.csv", MASTER_ROWS)
    result = cal.plan(tmp_path / "calendar", master=master, stores=[store], bound=BOUND,
                      categories=cal.DEFAULT_CATEGORIES, exchanges=cal.DEFAULT_EXCHANGES)
    # In scope: 1001 (on disk), 3003 (known 404), 4004 (missing); not the ADR, the 2020 listing, the delisted-by-2003
    # security, the one without a CIK (counted) or the fund.
    assert (result["securities_in_scope"], result["securities_without_cik"], result["ciks_in_scope"]) == (4, 1, 3)
    assert (result["ciks_on_disk"], result["ciks_known_not_found"], result["ciks_to_fetch"]) == (1, 1, 1)
    assert (tmp_path / "calendar" / "plan" / "missing_ciks.txt").read_text() == "4004\n"
    estimate = result["fetch_estimate"]
    assert (estimate["submissions_requests"], estimate["overflow_page_requests_estimated"],
            estimate["header_requests_at_most"], estimate["requests_estimated"]) == (1, 1, 3, 5)
    assert estimate["hosts"] == ["data.sec.gov", "www.sec.gov"] and estimate["header_sample"] == 3
    assert result["network_used"] is False
    assert json.loads((tmp_path / "calendar" / "plan" / "plan.json").read_text()) == result
    with pytest.raises(ValueError, match="at least 2"):
        cal.plan(tmp_path / "calendar", master=master, stores=[store], bound=BOUND, categories=cal.DEFAULT_CATEGORIES,
                 exchanges=cal.DEFAULT_EXCHANGES, header_sample=1)


# --- fetch ----------------------------------------------------------------------------------------------------------

FETCHED = "0000004004"
FETCH_MAIN_ROWS = MAIN_ROWS + [("0000000001-26-000012", "8-K", "2.02", "2026-02-02T12:00:00.000Z", "2026-02-02")]
SLACK_PAGE_ROWS = [("0000000001-19-000014", "8-K", "2.02", "2019-01-03T12:00:00.000Z", "2019-01-03")]


def _page_url(number):
    return fetch.overflow_url(f"CIK{FETCHED}-submissions-{number:03d}.json")


def _replies(slack=True):
    pages = [dict(name=f"CIK{FETCHED}-submissions-001.json", filingFrom="2009-01-02", filingTo="2015-12-31"),
             dict(name=f"CIK{FETCHED}-submissions-002.json", filingFrom="1994-01-03", filingTo="2003-12-31"),
             dict(name=f"CIK{FETCHED}-submissions-003.json", filingFrom="2026-01-05", filingTo="2026-11-30"),
             dict(name=f"CIK{FETCHED}-submissions-004.json", filingFrom="2019-01-03", filingTo="2019-06-28")][:4 if slack else 3]
    replies = {fetch.submissions_url("4004"): [fetch.Reply(200, json.dumps(_main(FETCH_MAIN_ROWS, FETCHED, pages)).encode())],
               _page_url(1): [fetch.Reply(200, json.dumps(_arrays(PAGE_ROWS)).encode())],
               _page_url(4): [fetch.Reply(200, json.dumps(_arrays(SLACK_PAGE_ROWS)).encode())]}
    for accession, _, _, stamp, _ in MAIN_ROWS + PAGE_ROWS + SLACK_PAGE_ROWS:
        replies[fetch.header_url("4004", accession)] = [fetch.Reply(200, _header(accession, _stamp(stamp)).encode())]
    return replies


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeSec:
    def __init__(self, replies, clock):
        self.replies, self.clock, self.requests = replies, clock, []

    def __call__(self, url, headers):
        self.requests.append((url, dict(headers), self.clock.now))
        queue = self.replies.get(url, [fetch.Reply(404, b"")])
        return queue.pop(0) if len(queue) > 1 else queue[0]


def _fetcher(replies, **options):
    clock = FakeClock()
    sec = FakeSec(replies, clock)
    return fetch.Fetcher(sec, AGENT, clock=clock, sleep=clock.sleep, **options), sec


def _written_text(directory: Path) -> str:
    return "\n".join(p.read_text(errors="ignore") for p in directory.rglob("*") if p.is_file())


def test_fetch_asks_only_inside_the_window_samples_headers_and_keeps_nothing_after_the_bound(tmp_path):
    fetcher, sec = _fetcher(_replies())
    raw = tmp_path / "calendar" / "raw"
    summary = cal.fetch_missing(["4004"], raw, fetcher, BOUND)
    # Main, the 2009-2015 page and the page starting inside the slack; not the pre-2004 page nor the 2026 one. Then
    # the headers of the earliest, the middle and the latest qualifying filing inside the window.
    assert [url for url, _, _ in sec.requests] == [
        fetch.submissions_url("4004"), _page_url(1), _page_url(4),
        fetch.header_url("4004", "0000000001-14-000010"), fetch.header_url("4004", "0000000001-16-000002"),
        fetch.header_url("4004", "0000000001-16-000005")]
    assert all(headers == {"User-Agent": AGENT} for _, headers, _ in sec.requests)
    times = [t for _, _, t in sec.requests]
    assert all(b - a >= 1 / fetch.MAX_REQUESTS_PER_SECOND - 1e-9 for a, b in zip(times, times[1:]))
    assert summary["overflow_pages_outside_window"] == 1 and summary["headers_fetched"] == 3
    kept = json.loads((raw / "submissions" / f"CIK{FETCHED}.json").read_text())
    assert max(d[:10] for d in kept["filings"]["recent"]["acceptanceDateTime"]) <= BOUND
    assert "tickers" not in kept and "name" not in kept
    assert kept["filings"]["files"] == [
        dict(name=f"CIK{FETCHED}-submissions-001.json", filingFrom="2009-01-02", filingTo="2015-12-31"),
        dict(name=f"CIK{FETCHED}-submissions-002.json", filingFrom="1994-01-03", filingTo="2003-12-31"),
        dict(name=f"CIK{FETCHED}-submissions-004.json")]  # the 2026 page is gone, the slack page's dates stripped
    assert json.loads((raw / "submissions" / f"CIK{FETCHED}-submissions-004.json").read_text())["accessionNumber"] == []
    written = _written_text(raw)
    assert not [day for day in LATER_DATA_DATES if day in written]  # no later data date in any file written
    assert "synthetic@example.invalid" not in written
    receipts = cal.read_receipts(raw / "received.jsonl")
    assert sorted(receipts) == sorted(p.name for p in (raw / "submissions").iterdir())
    assert all(r["written_sha256"] == digest(raw / "submissions" / name) and r["upper_bound"] == BOUND
               for name, r in receipts.items())
    # Resumed: nothing on disk is asked again. The extract parses like any other store, header-sampled.
    again, sec2 = _fetcher(_replies())
    cal.fetch_missing(["4004"], raw, again, BOUND)
    assert sec2.requests == []
    manifest = cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    assert set(_rows(tmp_path).cik) == {"4004"} and manifest["companies"]["4004"]["time_reading"] == "sampled"
    assert manifest["header_clock_classes"] == {"json_reads_utc": 3}


def test_fetch_with_every_header_asks_for_all_qualifying_filings_inside_the_window(tmp_path):
    fetcher, sec = _fetcher(_replies())
    cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", fetcher, BOUND, header_sample=None)
    asked = [url.rsplit("/", 1)[1] for url, _, _ in sec.requests if "/Archives/" in url]
    assert asked == [f"{a}.hdr.sgml" for a in KEPT]
    cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    assert set(_rows(tmp_path).time_reading) == {"all"}


def test_fetch_refuses_hosts_403_and_companies_already_on_disk(tmp_path):
    fetcher, _ = _fetcher({})
    with pytest.raises(ValueError, match="only https requests"):
        fetcher.get("https://example.com/x", label="elsewhere")
    stopped, _ = _fetcher({fetch.submissions_url("4004"): [fetch.Reply(403, b"")]})
    with pytest.raises(fetch.FetchRefused, match="403"):
        cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", stopped, BOUND)
    store = _store(tmp_path / "store")
    cik_file = tmp_path / "ciks.txt"
    cik_file.write_text("1001\n4004\n")
    with pytest.raises(ValueError, match="already on disk"):
        cal.fetch_list(tmp_path / "calendar", cik_file, [store])
    with pytest.raises(ValueError, match="before 2026"):
        cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", fetcher, "2026-03-01")


def test_an_extract_cut_at_an_earlier_bound_is_refused_by_fetch_and_parse_page_by_page(tmp_path):
    raw = tmp_path / "calendar" / "raw"
    cal.fetch_missing(["4004"], raw, _fetcher(_replies(slack=False))[0], "2014-12-31")
    with pytest.raises(ValueError, match="fetch again"):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    (raw / "submissions" / f"CIK{FETCHED}.json").unlink()  # deleting only the main file is not enough
    with pytest.raises(ValueError, match=f"CIK{FETCHED}-submissions-001.json was cut at 2014-12-31"):
        cal.fetch_missing(["4004"], raw, _fetcher(_replies(slack=False))[0], BOUND)
    # A main file re-cut at the wider bound beside a page still cut at the narrower one: the parse checks the page.
    with cal.BoundedStore(raw, BOUND) as store:
        store.write(store.submissions / f"CIK{FETCHED}.json", _replies(slack=False)[fetch.submissions_url("4004")][0].body)
    with pytest.raises(ValueError, match=f"CIK{FETCHED}-submissions-001.json in .* was cut at 2014-12-31"):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)


def test_parse_refuses_an_own_store_file_that_differs_from_its_receipt_or_has_none(tmp_path):
    raw = tmp_path / "calendar" / "raw"
    cal.fetch_missing(["4004"], raw, _fetcher(_replies())[0], BOUND)
    main = raw / "submissions" / f"CIK{FETCHED}.json"
    main.write_text(main.read_text().replace("2016-05-03T11:00:00.000Z", "2016-05-03T09:00:00.000Z"))
    with pytest.raises(ValueError, match="differs from the file the fetch wrote"):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    (raw / "received.jsonl").write_text("")
    with pytest.raises(ValueError, match="has no receipt"):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)


def test_a_torn_receipt_line_is_reported_by_plan_parse_and_fetch(tmp_path):
    raw = tmp_path / "calendar" / "raw"
    cal.fetch_missing(["4004"], raw, _fetcher(_replies())[0], BOUND)
    with (raw / "received.jsonl").open("a") as stream:
        stream.write('{"file": "CIK00000040')
    master = _master(tmp_path / "TICKERS.csv", MASTER_ROWS)
    with pytest.raises(cal.TornReceipt, match="partial line"):
        cal.plan(tmp_path / "calendar", master=master, stores=[], bound=BOUND, categories=cal.DEFAULT_CATEGORIES,
                 exchanges=cal.DEFAULT_EXCHANGES)
    with pytest.raises(cal.TornReceipt):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    with pytest.raises(cal.TornReceipt):
        cal.fetch_missing(["4004"], raw, _fetcher(_replies())[0], BOUND)


def _main_fetch(tmp_path, replies, *extra):
    agent = tmp_path / "user_agent"
    agent.write_text(AGENT + "\n")
    cik_file = tmp_path / "ciks.txt"
    cik_file.write_text("4004\n")
    clock = FakeClock()
    sec = FakeSec(replies, clock)
    code = cal.main(["--root", str(tmp_path / "calendar"), "--upper-bound", BOUND, "fetch", "--user-agent-file",
                     str(agent), "--cik-file", str(cik_file), *extra], transport=sec)
    return code, sec


def test_the_fetch_command_reads_the_user_agent_file_only_into_the_request_and_reports_incomplete_runs(tmp_path, caplog):
    replies = _replies()
    replies[_page_url(1)] = [fetch.Reply(404, b"")]
    bad = fetch.header_url("4004", "0000000001-16-000003")  # sampled: 16-000001, 16-000003, 16-000005
    replies[bad] = [fetch.Reply(200, b"not a header")]
    with caplog.at_level(logging.INFO):
        code, sec = _main_fetch(tmp_path, replies)
    assert code == 1  # a page not found and a header recorded invalid
    assert "EARNINGS_CALENDAR_FETCHED" in caplog.text and "synthetic@example.invalid" not in caplog.text
    assert all(headers == {"User-Agent": AGENT} for _, headers, _ in sec.requests)
    assert "synthetic@example.invalid" not in _written_text(tmp_path / "calendar")
    assert json.loads((tmp_path / "calendar" / "raw" / "invalid.json").read_text())[0]["url"] == bad
    code, sec = _main_fetch(tmp_path, replies)  # resumed: the page is a known 404, the header known invalid
    assert code == 1 and [url for url, _, _ in sec.requests] == []
    replies[bad] = [fetch.Reply(200, _header("0000000001-16-000003", "20160510100000").encode())]
    code, sec = _main_fetch(tmp_path, replies, "--retry-invalid")
    assert [url for url, _, _ in sec.requests] == [bad]
    assert code == 1  # the page is still not found
    assert json.loads((tmp_path / "calendar" / "raw" / "invalid.json").read_text()) == []


# --- audit and command line -----------------------------------------------------------------------------------------

def _reference(directory: Path, rows) -> Path:
    directory.mkdir(parents=True)
    pd.DataFrame(rows, columns=trial.FILING_COLUMNS).to_csv(directory / "filings.csv", index=False)
    (directory / "filings_ciks.txt").write_text("1001\n")
    record = dict(outputs=dict(filings=dict(file="filings.csv", sha256=digest(directory / "filings.csv"))),
                  details=dict(release_history_start="2015-01-02", development_end=BOUND,
                               parsed_ciks_file="filings_ciks.txt", parsed_ciks=1,
                               parsed_ciks_sha256=digest(directory / "filings_ciks.txt")))
    (directory / "filings_provenance.json").write_text(json.dumps(record))
    return directory


def test_audit_counts_coverage_and_compares_an_earlier_parse_after_checking_its_hash(tmp_path):
    _parse(tmp_path, [_store(tmp_path / "store")])
    reference = _reference(tmp_path / "ref", [
        ("0000000001-16-000001", "1001", "8-K", "2.02", "2016-05-03T11:00:00+00:00", "2016-05-03"),
        ("0000000001-16-000002", "1001", "8-K", "2.02;9.01", "2016-05-05T20:31:00+00:00", "2016-05-05"),
        ("0000000001-17-000099", "1001", "8-K", "2.02", "2017-05-05T20:31:00+00:00", "2017-05-05")])
    master = _master(tmp_path / "TICKERS.csv", MASTER_ROWS)
    result = cal.audit(tmp_path / "calendar", master=master, categories=cal.DEFAULT_CATEGORIES,
                       exchanges=cal.DEFAULT_EXCHANGES, references=[reference])
    assert (result["ciks_in_scope"], result["ciks_in_scope_parsed"], result["ciks_in_scope_missing"]) == (3, 1, 2)
    assert result["time_reading_companies"] == {"none": 1}
    compared = result["references"][0]
    # The 2014 filing falls before this reference's window; three 2016 rows are only in the calendar.
    assert (compared["same_time"], compared["different_time"], compared["only_in_reference"],
            compared["only_in_calendar"]) == (1, 1, 1, 3)
    (reference / "filings.csv").write_text((reference / "filings.csv").read_text() + "\n")
    with pytest.raises(ValueError, match="sha256 differs"):
        cal.audit(tmp_path / "calendar", master=master, categories=cal.DEFAULT_CATEGORIES,
                  exchanges=cal.DEFAULT_EXCHANGES, references=[reference])


def test_the_command_line_takes_its_paths_from_a_private_config_and_defaults_to_the_plan(tmp_path):
    master = _master(tmp_path / "TICKERS.csv", MASTER_ROWS)
    store = _store(tmp_path / "store")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(root=str(tmp_path / "calendar"), master=str(master), source_stores=[str(store)])))

    def refuse(url, headers):
        raise AssertionError("no request may be made")
    assert cal.main(["--config", str(config), "--upper-bound", BOUND], transport=refuse) == 0
    assert (tmp_path / "calendar" / "plan" / "missing_ciks.txt").read_text() == "3003\n4004\n"
    with pytest.raises(ValueError, match="--root"):
        cal.main(["plan"], transport=refuse)
    config.write_text(json.dumps(dict(root=str(tmp_path / "calendar"), vendor_key="x")))
    with pytest.raises(ValueError, match="only the keys"):
        cal.main(["--config", str(config)], transport=refuse)


# --- review re-check -------------------------------------------------------------------------------------------------

def test_a_new_company_whose_sampled_headers_are_missing_is_an_incomplete_fetch_and_unconfirmed(tmp_path):
    replies = {url: reply for url, reply in _replies().items() if "/Archives/" not in url}  # every header 404s
    code, sec = _main_fetch(tmp_path, replies)
    assert code == 1 and sum("/Archives/" in url for url, _, _ in sec.requests) == 3
    code, _ = _main_fetch(tmp_path, replies)  # resumed: the headers are known 404s, still incomplete
    assert code == 1
    cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    with pytest.raises(ValueError, match="no header confirmed"):
        _load(tmp_path, date(2018, 1, 2), {"4004"}, allow_unconfirmed_times=False)
    read = _load(tmp_path, date(2018, 1, 2), {"4004"})
    assert list(read.coverage.time_reading) == ["none"] and len(read.rows) == 6


def test_a_calendar_without_its_manifest_or_sources_is_rebuilt_only_when_asked(tmp_path):
    store = _store(tmp_path / "store")
    _parse(tmp_path, [store])
    for name in ("manifest.json", "sources.csv"):
        saved = (tmp_path / "calendar" / "calendar" / name).read_bytes()
        (tmp_path / "calendar" / "calendar" / name).unlink()
        with pytest.raises(ValueError, match="--rebuild"):
            _parse(tmp_path, [store])
        assert _parse(tmp_path, [store], rebuild=True)["rebuilt_without_history"] is True
        (tmp_path / "calendar" / "calendar" / name).write_bytes(saved)
    assert _parse(tmp_path, [store])["rebuilt_without_history"] is False


def test_header_copies_across_stores_are_compared_by_instant_not_bytes(tmp_path):
    first = _store(tmp_path / "a", headers={"0000000001-16-000002": "20160505163000"})
    second = _store(tmp_path / "b", cik="0000002002", main_rows=MAIN_ROWS[1:2], page_rows=[])
    (second / "headers").mkdir()
    reformatted = _header("0000000001-16-000002", "20160505163000").replace("\n", "\r\n")
    (second / "headers" / "0000000001-16-000002.hdr.sgml").write_text(reformatted)
    manifest = _parse(tmp_path, [first, second])
    assert manifest["counts"]["header_copies_differing_bytes"] == 1 and not manifest["quarantined"]
    (second / "headers" / "0000000001-16-000002.hdr.sgml").write_text(_header("0000000001-16-000002", "20160505163100"))
    with pytest.raises(ValueError, match="give different acceptance times"):
        cal.parse(tmp_path / "other", stores=[first, second], bound=BOUND)


def test_the_calendar_fetch_retries_sec_throttling_and_server_errors(tmp_path):
    replies = _replies()
    main = fetch.submissions_url("4004")
    replies[main] = [fetch.Reply(429, b"", retry_after=30.0), fetch.Reply(503, b"")] + replies[main]
    fetcher, sec = _fetcher(replies, backoff=2.0)
    summary = cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", fetcher, BOUND)
    asked = [(url, t) for url, _, t in sec.requests if url == main]
    assert len(asked) == 3 and asked[1][1] - asked[0][1] >= 30.0 and asked[2][1] - asked[1][1] >= 4.0
    assert (summary["status_429"], summary["status_503"], summary["submissions_fetched"]) == (1, 1, 1)
    assert not cal.fetch_incomplete(summary)


def test_a_reparse_of_the_same_inputs_keeps_the_calendar_hash(tmp_path):
    store = _store(tmp_path / "store", headers={"0000000001-16-000002": "20160505163000"})
    first = _parse(tmp_path, [store])
    second = _parse(tmp_path, [store])
    assert second["outputs"]["calendar.csv"]["sha256"] == first["outputs"]["calendar.csv"]["sha256"]
    assert second["outputs"]["sources.csv"]["sha256"] == first["outputs"]["sources.csv"]["sha256"]


def test_an_edit_to_any_pinned_code_file_blocks_reading_until_reparse(tmp_path, monkeypatch):
    _parse(tmp_path, [_store(tmp_path / "store")])
    copy = tmp_path / "code"
    (copy / "config").mkdir(parents=True)
    (copy / "config" / "research_reset.json").write_bytes((REPO / "config" / "research_reset.json").read_bytes())
    for name in cal.CODE_FILES:
        target = copy / "ai_trading" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / "ai_trading" / name).read_bytes())
    monkeypatch.setattr(cal, "REPOSITORY_ROOT", copy)
    _load(tmp_path, date(2017, 1, 3))  # identical code: readable
    with (copy / "ai_trading" / "utils" / "market_calendar.py").open("a") as stream:
        stream.write("\n# an edit\n")
    with pytest.raises(ValueError, match=r"built by other code \(utils/market_calendar.py differ\); rerun parse"):
        _load(tmp_path, date(2017, 1, 3))
