"""The point-in-time earnings calendar: synthetic stores, a fake SEC client, no network and no real data."""
from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from ai_trading.tools import earnings_calendar as cal, earnings_preannouncement_trial as trial, earnings_trial_edgar as edgar
from ai_trading.tools import earnings_trial_edgar_fetch as fetch, earnings_trial_sharadar as sharadar
from ai_trading.tools.registered_strategy_trial import digest

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = trial.policy_holdout(REPO)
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
    ("0000000001-26-000008", "8-K", "2.02", f"{HOLDOUT[0]}T20:30:00.000Z", HOLDOUT[0]),
    ("0000000001-19-000009", "8-K", "2.02", "2019-01-05T20:30:00.000Z", "2019-01-05"),
]
PAGE_ROWS = [("0000000001-14-000010", "8-K", "2.02", "2014-11-03T12:00:00.000Z", "2014-11-03")]
OLD_PAGE = "CIK0000001001-submissions-002.json"


def _arrays(rows):
    return {key: [row[i] for row in rows] for i, key in enumerate(edgar.SUBMISSION_ARRAYS)}


def _main(rows, cik=CIK, pages=()):
    return dict(cik=cik, name="Synthetic Co", tickers=["SYN"], filings=dict(recent=_arrays(rows), files=list(pages)))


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


def _parse(tmp_path, stores, bound=BOUND):
    return cal.parse(tmp_path / "calendar", stores=stores, bound=bound)


def _rows(tmp_path):
    return pd.read_csv(tmp_path / "calendar" / "calendar" / "calendar.csv", dtype=str, keep_default_na=False)


def test_the_upper_bound_must_precede_2026_and_the_holdout():
    assert cal.check_upper_bound("2025-12-31") == "2025-12-31"
    for bad in ("2026-01-01", HOLDOUT[0], "2025-12-31T00:00", "2025-1-31", "2003-01-01"):
        with pytest.raises(ValueError):
            cal.check_upper_bound(bad)


def test_parse_keeps_item_202_filings_inside_the_window_with_times_sessions_and_provenance(tmp_path):
    store = _store(tmp_path / "store", headers={"0000000001-16-000002": "20160505163000"})
    manifest = _parse(tmp_path, [store])
    rows = _rows(tmp_path).set_index("accession")
    assert list(rows.index) == ["0000000001-14-000010", "0000000001-16-000001", "0000000001-16-000002",
                                "0000000001-16-000003", "0000000001-16-000004", "0000000001-16-000005"]
    assert rows.first_tradable_session.to_dict() == {
        "0000000001-14-000010": "2014-11-03",  # 07:00 New York: that session
        "0000000001-16-000001": "2016-05-03",  # before the open: that session
        "0000000001-16-000002": "2016-05-06",  # after the close: the next session
        "0000000001-16-000003": "2016-05-11",  # during the session: the next open
        "0000000001-16-000004": "2016-07-05",  # after 17:30 before a holiday: next federal business day
        "0000000001-16-000005": "2016-10-11",  # Columbus Day is a federal holiday the exchange trades: delayed
    }
    late = rows.loc["0000000001-16-000005"]
    assert late.accepted_at_utc == "2016-10-07T21:45:00+00:00" and late.public_at_utc == "2016-10-11T10:00:00+00:00"
    assert rows.loc["0000000001-16-000002", "items"] == "2.02;9.01"
    assert rows.loc["0000000001-16-000002", "header_check"] == "agrees"
    assert rows.loc["0000000001-16-000001", "header_check"] == "no_header"
    assert set(rows.time_source) == {cal.JSON_TIME} and set(rows.parser_version) == {cal.PARSER_VERSION}
    main = store / "submissions" / f"CIK{CIK}.json"
    assert rows.loc["0000000001-16-000001", "source_file"] == main.name
    assert rows.loc["0000000001-16-000001", "source_sha256"] == digest(main)
    assert rows.loc["0000000001-16-000001", "source_store"] == str(store.resolve())
    assert rows.loc["0000000001-16-000002", "header_sha256"] != ""
    assert manifest["counts"]["overflow_pages_outside_window"] == 1  # the pre-2004 page is never needed
    assert manifest["counts"]["dropped_after_development_end"] == 2  # 2019 and the holdout row
    assert manifest["parsed_ciks"] == ["1001"] and manifest["upper_bound"] == BOUND
    sources = pd.read_csv(tmp_path / "calendar" / "calendar" / "sources.csv", dtype=str)
    assert set(sources.file) == {main.name, f"CIK{CIK}-submissions-001.json", "0000000001-16-000002.hdr.sgml"}


def test_a_header_later_than_the_json_time_wins_and_too_many_unexplained_gaps_stop_the_parse(tmp_path, monkeypatch):
    # 08:00 New York is 12:00 UTC, an hour after the JSON's 11:00 UTC: neither 0 nor the UTC offset.
    store = _store(tmp_path / "store", headers={"0000000001-16-000001": "20160503080000"})
    with pytest.raises(ValueError, match="differ from their JSON time"):
        _parse(tmp_path, [store])
    monkeypatch.setattr(cal, "MAX_UNEXPLAINED_OFFSET_SHARE", 1.0)
    _parse(tmp_path, [store])
    row = _rows(tmp_path).set_index("accession").loc["0000000001-16-000001"]
    assert (row.accepted_at_utc, row.time_source, row.header_check) == ("2016-05-03T12:00:00+00:00", cal.HEADER_TIME,
                                                                       "differs_later_used")


def test_a_needed_page_absent_from_disk_stops_the_parse(tmp_path):
    store = _store(tmp_path / "store")
    (store / "submissions" / f"CIK{CIK}-submissions-001.json").unlink()
    with pytest.raises(ValueError, match="inside the window that are not on disk"):
        _parse(tmp_path, [store])


def test_a_company_in_two_stores_is_taken_from_the_first_and_must_agree(tmp_path):
    first = _store(tmp_path / "a")
    later_rows = MAIN_ROWS + [("0000000001-26-000011", "8-K", "2.02", "2026-03-02T20:30:00.000Z", "2026-03-02")]
    second = _store(tmp_path / "b", main_rows=later_rows)  # fetched later: only rows after the bound differ
    manifest = _parse(tmp_path, [first, second])
    assert manifest["counts"]["ciks_cross_checked_between_stores"] == 1
    assert set(_rows(tmp_path).source_store) == {str(first.resolve())}
    shifted = [r if r[0] != "0000000001-16-000003" else r[:3] + ("2016-05-10T15:00:00.000Z",) + r[4:] for r in MAIN_ROWS]
    _store(tmp_path / "c", main_rows=shifted)
    with pytest.raises(ValueError, match="disagree"):
        cal.parse(tmp_path / "other", stores=[first, tmp_path / "c"], bound=BOUND)


def test_a_co_registrant_filing_is_kept_under_every_cik(tmp_path):
    store = _store(tmp_path / "store")
    _store(tmp_path / "store", cik="0000002002", main_rows=MAIN_ROWS[:1], page_rows=[])
    _parse(tmp_path, [store])
    rows = _rows(tmp_path)
    assert sorted(rows[rows.accession == "0000000001-16-000001"].cik) == ["1001", "2002"]


def test_a_raw_file_that_changed_since_the_last_parse_stops_the_next(tmp_path):
    store = _store(tmp_path / "store")
    _parse(tmp_path, [store])
    page = store / "submissions" / f"CIK{CIK}-submissions-001.json"
    page.write_text(json.dumps(_arrays(PAGE_ROWS)) + " ")
    with pytest.raises(ValueError, match="changed since the last parse"):
        _parse(tmp_path, [store])


def test_the_reader_returns_only_rows_public_as_of_and_checks_the_stored_file(tmp_path):
    _parse(tmp_path, [_store(tmp_path / "store")])
    root = tmp_path / "calendar"
    assert list(cal.load_calendar(date(2016, 5, 3), root=root).accession) == ["0000000001-14-000010"]
    # 07:00 New York on May 3 is public by the open; the 16:30 release on May 5 is not yet.
    opening = datetime(2016, 5, 5, 13, 30, tzinfo=UTC)
    assert list(cal.load_calendar(opening, root=root).accession) == ["0000000001-14-000010", "0000000001-16-000001"]
    # Accepted 17:45 on Friday October 7, public only at 06:00 on Tuesday October 11.
    assert "0000000001-16-000005" not in set(cal.load_calendar(date(2016, 10, 11), root=root).accession)
    assert "0000000001-16-000005" in set(cal.load_calendar(datetime(2016, 10, 11, 10, 0, tzinfo=UTC), root=root).accession)
    assert cal.load_calendar(date(2018, 1, 2), root=root, ciks={"2002"}).empty
    with pytest.raises(ValueError, match="time zone"):
        cal.load_calendar(datetime(2016, 5, 5, 13, 30), root=root)
    with pytest.raises(ValueError, match="upper bound"):
        cal.load_calendar(date(2019, 1, 2), root=root)
    target = root / "calendar" / "calendar.csv"
    target.write_text(target.read_text().replace("2016-05-06", "2016-05-05"))
    with pytest.raises(ValueError, match="sha256 differs"):
        cal.load_calendar(date(2017, 1, 3), root=root)


def test_the_calendar_must_live_outside_every_checkout(tmp_path):
    with pytest.raises(ValueError, match="outside every git checkout"):
        cal.parse(REPO / "artifacts" / "earnings-calendar-test", stores=[_store(tmp_path / "store")], bound=BOUND)


def _master(path: Path, rows) -> Path:
    columns = ["table", "permaticker", "ticker", "category", "exchange", "firstpricedate", "lastpricedate", "secfilings"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


MASTER_ROWS = [
    (sharadar.PRICE_TABLE, "1", "AAA", "Domestic Common Stock", "NYSE", "2000-01-03", "", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000001001"),
    (sharadar.PRICE_TABLE, "2", "BBB", "Domestic Common Stock", "NASDAQ", "2010-01-04", "2015-06-30", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000003003"),
    (sharadar.PRICE_TABLE, "3", "CCC", "Domestic Common Stock Primary Class", "NYSE", "2012-01-03", "", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000004004"),
    (sharadar.PRICE_TABLE, "4", "DDD", "ADR Common Stock", "NYSE", "2012-01-03", "", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000005005"),
    (sharadar.PRICE_TABLE, "5", "EEE", "Domestic Common Stock", "NYSE", "2020-01-02", "", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000006006"),
    (sharadar.PRICE_TABLE, "6", "FFF", "Domestic Common Stock", "NYSE", "1999-01-04", "2003-01-02", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000007007"),
    (sharadar.PRICE_TABLE, "7", "GGG", "Domestic Common Stock", "NYSE", "2011-01-03", "", ""),
    ("funds", "8", "HHH", "Domestic Common Stock", "NYSE", "2011-01-03", "", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000008008"),
]


def test_plan_lists_only_what_is_missing_and_estimates_requests_without_the_network(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "urllib_transport", lambda *a, **k: pytest.fail("the plan must not request anything"))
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
    assert estimate["submissions_requests"] == 1 and estimate["overflow_page_requests_estimated"] == 1
    assert estimate["header_requests_estimated"] == 0 and estimate["hosts"] == ["data.sec.gov"]
    assert result["network_used"] is False and json.loads((tmp_path / "calendar" / "plan" / "plan.json").read_text())


def _replies():
    cik = "0000004004"
    late = MAIN_ROWS + [("0000000001-26-000012", "8-K", "2.02", "2026-02-02T12:00:00.000Z", "2026-02-02")]
    pages = [dict(name=f"CIK{cik}-submissions-001.json", filingFrom="2009-01-02", filingTo="2015-12-31"),
             dict(name=f"CIK{cik}-submissions-002.json", filingFrom="1994-01-03", filingTo="2003-12-31"),
             dict(name=f"CIK{cik}-submissions-003.json", filingFrom="2026-01-05", filingTo="2026-11-30")]
    main = _main(late, cik, pages)
    replies = {fetch.submissions_url(cik): [fetch.Reply(200, json.dumps(main).encode())],
               fetch.overflow_url(f"CIK{cik}-submissions-001.json"): [fetch.Reply(200, json.dumps(_arrays(PAGE_ROWS)).encode())]}
    for accession, stamp in (("0000000001-16-000002", "20160505163000"), ("0000000001-14-000010", "20141103070000")):
        replies[fetch.header_url("4004", accession)] = [fetch.Reply(200, _header(accession, stamp).encode())]
    return replies


class FakeSec:
    def __init__(self, replies):
        self.replies, self.requests = replies, []

    def __call__(self, url, headers):
        self.requests.append((url, dict(headers)))
        return self.replies.get(url, [fetch.Reply(404, b"")])[0]


def _fetcher(replies):
    sec = FakeSec(replies)
    return fetch.Fetcher(sec, AGENT, sleep=lambda _: None), sec


def test_fetch_asks_only_inside_the_window_and_keeps_nothing_after_the_bound(tmp_path, caplog):
    fetcher, sec = _fetcher(_replies())
    raw = tmp_path / "calendar" / "raw"
    with caplog.at_level(logging.DEBUG):
        summary = cal.fetch_missing(["4004"], raw, fetcher, BOUND)
    urls = [url for url, _ in sec.requests]
    assert urls == [fetch.submissions_url("4004"), fetch.overflow_url("CIK0000004004-submissions-001.json")]
    assert all(headers == {"User-Agent": AGENT} for _, headers in sec.requests)
    # The pre-2004 page is outside the window; the 2026 page is not even listed in the extract kept on disk.
    assert summary["overflow_pages_outside_window"] == 1 and summary["requests"] == 2
    kept = json.loads((raw / "submissions" / "CIK0000004004.json").read_text())
    days = kept["filings"]["recent"]["acceptanceDateTime"]
    assert days and max(d[:10] for d in days) <= BOUND
    assert "tickers" not in kept and "name" not in kept
    assert [f["name"] for f in kept["filings"]["files"]] == ["CIK0000004004-submissions-001.json",
                                                            "CIK0000004004-submissions-002.json"]
    receipts = [json.loads(line) for line in (raw / "received.jsonl").read_text().splitlines()]
    assert [r["file"] for r in receipts] == ["CIK0000004004.json", "CIK0000004004-submissions-001.json"]
    assert receipts[0]["upper_bound"] == BOUND and len(receipts[0]["sec_sha256"]) == 64
    assert receipts[0]["written_sha256"] == digest(raw / "submissions" / "CIK0000004004.json")
    for path in tmp_path.rglob("*"):
        assert path.is_dir() or "synthetic@example.invalid" not in path.read_text(errors="ignore")
    assert "synthetic@example.invalid" not in caplog.text
    # Resumed: nothing on disk is asked again; with headers, only the qualifying filings inside the window.
    again, sec2 = _fetcher(_replies())
    cal.fetch_missing(["4004"], raw, again, BOUND, headers=True)
    wanted = [f"0000000001-16-00000{n}" for n in range(1, 6)] + ["0000000001-14-000010"]
    assert [url for url, _ in sec2.requests] == [fetch.header_url("4004", accession) for accession in wanted]
    # The fetched extract parses like any other store.
    cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)
    assert set(_rows(tmp_path).cik) == {"4004"}


def test_fetch_never_reaches_beyond_the_sec_hosts_and_refuses_a_company_already_on_disk(tmp_path):
    fetcher, _ = _fetcher({})
    with pytest.raises(ValueError, match="only https requests"):
        fetcher.get("https://example.com/x", label="elsewhere")
    store = _store(tmp_path / "store")
    cik_file = tmp_path / "ciks.txt"
    cik_file.write_text("1001\n4004\n")
    with pytest.raises(ValueError, match="already on disk"):
        cal.fetch_list(tmp_path / "calendar", cik_file, [store])
    with pytest.raises(ValueError, match="before 2026"):
        cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", fetcher, "2026-03-01")


def test_widening_the_bound_beyond_a_fetched_extract_is_refused(tmp_path):
    fetcher, _ = _fetcher(_replies())
    cal.fetch_missing(["4004"], tmp_path / "calendar" / "raw", fetcher, "2016-06-30")
    with pytest.raises(ValueError, match="fetch it again before widening the bound"):
        cal.parse(tmp_path / "calendar", stores=[], bound=BOUND)


def _reference(directory: Path, rows) -> Path:
    directory.mkdir(parents=True)
    pd.DataFrame(rows, columns=trial.FILING_COLUMNS).to_csv(directory / "filings.csv", index=False)
    (directory / "filings_ciks.txt").write_text("1001\n")
    record = dict(outputs=dict(filings=dict(file="filings.csv", sha256=digest(directory / "filings.csv"))), details=dict(release_history_start="2015-01-02", development_end=BOUND,
                                                parsed_ciks_file="filings_ciks.txt",
                                                parsed_ciks_sha256=digest(directory / "filings_ciks.txt"),
                                                parsed_ciks=1))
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
    compared = result["references"][0]
    # The 2014 filing falls before this reference's window; three 2016 rows are only in the calendar.
    assert (compared["same_time"], compared["different_time"], compared["only_in_reference"],
            compared["only_in_calendar"]) == (1, 1, 1, 3)
    (reference / "filings.csv").write_text((reference / "filings.csv").read_text() + "\n")
    with pytest.raises(ValueError, match="sha256 differs"):
        cal.audit(tmp_path / "calendar", master=master, categories=cal.DEFAULT_CATEGORIES,
                  exchanges=cal.DEFAULT_EXCHANGES, references=[reference])


def test_the_command_line_defaults_to_the_network_free_plan(tmp_path):
    master = _master(tmp_path / "TICKERS.csv", MASTER_ROWS)
    store = _store(tmp_path / "store")

    def refuse(url, headers):
        raise AssertionError("no request may be made")
    assert cal.main(["--root", str(tmp_path / "calendar"), "--master", str(master), "--source-store", str(store),
                     "--upper-bound", BOUND], transport=refuse) == 0
    assert (tmp_path / "calendar" / "plan" / "missing_ciks.txt").read_text() == "3003\n4004\n"
