"""SEC fundamentals store: synthetic FSDS zips and index files built here, a fake SEC client, no network, no real data."""
from __future__ import annotations

import email.message
import hashlib
import io
import json
import logging
import math
import os
import socket
import subprocess
import sys
import urllib.request
import urllib.response
import zipfile
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, date, datetime
from datetime import time as clock
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import sec_fundamentals as sf
from ai_trading.tools.earnings_calendar import TornReceipt
from ai_trading.tools.earnings_trial_edgar_fetch import FetchRefused

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = trial.policy_holdout(REPO)
NEW_YORK = ZoneInfo("America/New_York")
FIRST, BOUND = "2025q3", "2025-12-31"
AGENT = "Synthetic Tester synthetic@example.invalid"
A1, A2, A3 = "0000001001-25-000001", "0000001001-25-000002", "0000001001-25-000003"
A4, A5, A6, A7 = "0000001001-25-000004", "0000001001-25-000005", "0000001001-25-000006", "0000001001-25-000007"
B1, B2 = "0000001002-25-000001", "0000001002-25-000002"
C1, C2 = "0000001003-25-000001", "0000001003-25-000002"
TAGS = {"Revenues", "Liabilities", "MyMetric", "Assets"}
BOTH = ("2025q3", "2025q4")  # the test window's quarters, named when their reading is unchecked


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket connection in this module is a failure."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# --- synthetic files ------------------------------------------------------------------------------------------------

def _tsv(columns, rows, newline="\n"):
    lines = ["\t".join(columns)] + ["\t".join(str(row.get(c, "")) for c in columns) for row in rows]
    return newline.join(lines) + newline


def _sub(adsh, cik, form, accepted, filed, period="20250630", fy="2025", fp="Q2", **other):
    return dict(adsh=adsh, cik=cik, name="Synthetic Co", sic="1234", form=form, period=period, fy=fy, fp=fp,
                filed=filed, accepted=accepted, prevrpt="0", **other)


def _num(adsh, tag, ddate, qtrs, value, uom="USD", version="us-gaap/2024", segments="", coreg=""):
    return dict(adsh=adsh, tag=tag, version=version, ddate=ddate, qtrs=qtrs, uom=uom, segments=segments, coreg=coreg,
                value=value, footnote="")


def _zip_bytes(subs, nums, *, sub_columns=sf.SUB_COLUMNS, num_columns=sf.NUM_COLUMNS, drop=(), extra=None,
               texts=None):
    contents = {"sub.txt": _tsv(sub_columns, subs), "num.txt": _tsv(num_columns, nums),
                "tag.txt": _tsv(sf.TAG_COLUMNS, []), "pre.txt": _tsv(sf.PRE_COLUMNS, [])}
    contents = {k: v for k, v in contents.items() if k not in drop} | (extra or {}) | (texts or {})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in contents.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)
    return buffer.getvalue()


Q3_SUBS = [_sub(A1, "1001", "10-Q", "2025-08-05 16:05:00.0", "20250805"),
           _sub(A2, "1001", "10-Q/A", "2025-08-20 18:00:00.0", "20250821"),
           _sub(B1, "1002", "10-Q", "2025-08-08 09:00:00.0", "20250808")]
Q3_NUMS = [_num(A1, "Revenues", "20250630", 1, "100.5"), _num(A1, "Revenues", "20240630", 1, "90"),
           _num(A1, "Assets", "20250630", 0, "1000"), _num(A1, "Liabilities", "20250630", 0, "400"),
           _num(A1, "Liabilities", "20250630", 0, "401"), _num(A1, "MyMetric", "20250630", 1, "5", version=A1),
           _num(A1, "Revenues", "20250630", 1, "100.5", segments="ProductOrServiceAxis=X;"),
           _num(A1, "Revenues", "20250630", 1, "100.5", coreg="Subsidiary Co"),
           _num(A1, "Assets", "20241231", 0, ""),
           _num(A2, "Revenues", "20250630", 1, "101.5"), _num(B1, "Assets", "20250630", 0, "7")]
Q4_SUBS = [_sub(A3, "1001", "10-Q", "2025-11-04 16:00:00.0", "20251104", period="20250930", fp="Q3"),
           _sub(A2, "1001", "10-Q/A", "2025-08-20 18:00:00.0", "20250821"),
           _sub(B2, "1002", "10-Q", "2025-11-06 08:00:00.0", "20251106", period="20250930", fp="Q3"),
           _sub(C1, "1003", "10-K", "2025-12-31 18:00:00.0", "20260102", period="20251231", fp="FY"),
           _sub(C2, "1003", "10-Q", "2025-12-15 10:00:00.0", "20251215", period="20251130", fp="Q3")]
Q4_NUMS = [_num(A3, "Revenues", "20250930", 1, "110"), _num(A3, "Revenues", "20250630", 1, "101.5"),
           _num(A2, "Revenues", "20250630", 1, "101.5"), _num(B2, "Assets", "20250930", 0, "7000000"),
           _num(C1, "Assets", "20251231", 0, "3"), _num(C2, "Assets", "20251130", 0, "3")]


def _put(root: Path, name: str, data: bytes, **receipt) -> Path:
    """A raw file with its receipt, as the fetch would leave it."""
    path = root / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    entry = dict(file=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), upper_bound=BOUND) | receipt
    sf.append_receipt(root / "raw" / sf.RECEIVED_FILE, entry)
    return path


def _index_from_zip(data, quarter, extra=()):
    """An xbrl.idx listing every filing of the zip filed inside ``quarter`` whose form is one the index check covers,
    plus ``extra`` entries (cik, form, filed, accession)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            lines = archive.read("sub.txt").decode("utf-8").splitlines()
    except (KeyError, UnicodeDecodeError, zipfile.BadZipFile):  # a deliberately broken zip: an empty index
        lines = []
    header = lines[0].split("\t") if lines else []
    if not {"adsh", "cik", "form", "filed"} <= set(header):
        lines, header = [], []
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]
    first, last = sf.quarter_first_day(*sf.parse_quarter(quarter)), sf.quarter_last_day(*sf.parse_quarter(quarter))
    entries = [(r["cik"], r["form"], f"{r['filed'][:4]}-{r['filed'][4:6]}-{r['filed'][6:]}", r["adsh"]) for r in rows
               if r["form"] in sf.MISSING_INDEX_FORMS
               and first.strftime("%Y%m%d") <= r["filed"] <= last.strftime("%Y%m%d")]
    return _xbrl_index(entries + list(extra))


def _zips(root: Path, q3=None, q4=None, index=True, extra3=(), extra4=()) -> Path:
    """The two quarter zips with their receipts and, unless ``index`` is false, an xbrl.idx for each that lists the
    zip's own filings plus the given extra entries."""
    for quarter, data, extra in (("2025q3", q3 if q3 is not None else _zip_bytes(Q3_SUBS, Q3_NUMS), extra3),
                                 ("2025q4", q4 if q4 is not None else _zip_bytes(Q4_SUBS, Q4_NUMS), extra4)):
        _put(root, f"fsds/{quarter}.zip", data)
        if index:
            _put(root, f"full-index/2025/QTR{quarter[-1]}/xbrl.idx", _index_from_zip(data, quarter, extra))
    return root


def _reference(directory: Path, rows: dict[str, list[tuple[str, str]]]) -> Path:
    """A submissions JSON store in the earnings fetch layout: CIK -> [(accession, acceptanceDateTime UTC)]."""
    (directory / "submissions").mkdir(parents=True)
    for cik, filings in rows.items():
        arrays = dict(accessionNumber=[a for a, _ in filings], form=["10-Q"] * len(filings), items=[""] * len(filings),
                      acceptanceDateTime=[t for _, t in filings], reportDate=["2025-06-30"] * len(filings))
        payload = dict(cik=cik, filings=dict(recent=arrays, files=[]))
        (directory / "submissions" / f"CIK{int(cik):010d}.json").write_text(json.dumps(payload))
    return directory


AGREEING = {"1001": [(A1, "2025-08-05T20:05:00.000Z"), (A2, "2025-08-20T21:59:45.000Z"),  # rounded up to 18:00
                     (A3, "2025-11-04T21:00:00.000Z")],
            "1002": [(B1, "2025-08-08T13:00:00.000Z")]}


def _build(tmp_path, monkeypatch, q3=None, q4=None, refs=AGREEING, minimum=1, **options):
    """A built store whose acceptance reading was checked against a reference store (minimum per quarter lowered)."""
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", minimum)
    root = _zips(tmp_path / "root", q3=q3, q4=q4)
    references = [_reference(tmp_path / "ref", refs)] if refs is not None else []
    sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=references, **options)
    return root


@pytest.fixture
def confirmed(monkeypatch, tmp_path):
    return _build(tmp_path, monkeypatch)


def _load(root, as_of, ciks=("1001",), tags=TAGS, **options):
    """The reader; the test window is shorter than the warm-up, so incomplete history is allowed unless a test says."""
    options.setdefault("allow_incomplete_history", True)
    return sf.load_fundamentals(as_of, root=root, ciks=list(ciks), tags=tags, **options)


def _fact(read, tag, ddate, qtrs=1, cik="1001", taxonomy="us-gaap"):
    frame = read.facts
    row = frame[(frame.cik == cik) & (frame.tag == tag) & (frame.ddate == date.fromisoformat(ddate))
                & (frame.qtrs == qtrs) & (frame.taxonomy == taxonomy)]
    assert len(row) == 1, row
    return row.iloc[0]


def _ny(*parts):
    return datetime(*parts, tzinfo=NEW_YORK)


def _facts_table(root, quarter):
    return pa.concat_tables([pq.read_table(p) for p in sorted((root / "store" / "facts" / quarter).glob("*.parquet"))])


# --- window and URLs ------------------------------------------------------------------------------------------------

def test_the_upper_bound_must_precede_2026_and_the_holdout():
    assert sf.check_upper_bound("2025-12-31") == "2025-12-31"
    for bad in ("2026-01-01", HOLDOUT[0], "2025-12-31T00:00", "2025-1-31", "2014-03-30"):
        with pytest.raises(ValueError):
            sf.check_upper_bound(bad)
    assert sf.window_quarters("2025q1", "2025-11-30") == ["2025q1", "2025q2", "2025q3"]  # q4 not over by the bound
    assert sf.window_quarters("2014q1", "2014-03-31") == ["2014q1"]
    with pytest.raises(ValueError):
        sf.parse_quarter("2008q4")


def test_the_default_plan_lists_96_files_on_one_host_and_nothing_after_2025(tmp_path):
    result = sf.plan(tmp_path / "root")
    assert result["files"] == 97 and result["files_by_kind"] == dict(fsds=48, notes_supplement=1, xbrl_index=48)
    assert result["hosts"] == ["www.sec.gov"] and result["network_used"] is False
    assert result["quarters"][0] == "2014q1" and result["latest_quarter"] == "2025q4"
    urls = [row["url"] for row in result["planned"]]
    assert all("2026" not in url for url in urls) and len(set(urls)) == 97
    assert "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/2016q3_notes.zip" in urls
    assert not any(url.endswith("form.idx") for url in urls)
    assert "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip" in urls
    assert "https://www.sec.gov/Archives/edgar/full-index/2025/QTR4/xbrl.idx" in urls
    assert result["statuses"] == {"missing": 97} and result["requests_to_fetch"] == 97
    assert result["size_figures_from_scoping_report_mb"]["fsds_2014q1_to_2025q4_total"] == 4347.5
    assert len(json.loads((tmp_path / "root" / "plan" / "plan.json").read_text())["planned"]) == 97


def test_form_index_is_planned_only_for_the_quarters_asked(tmp_path):
    result = sf.plan(tmp_path / "root", form_index_quarters=["2019q2", "2024q4"])
    assert result["files"] == 99 and result["files_by_kind"]["form_index"] == 2
    with pytest.raises(ValueError, match="outside the window"):
        sf.plan(tmp_path / "root", form_index_quarters=["2026q1"])


def test_the_plan_reports_what_is_on_disk(tmp_path):
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", b"zip bytes")
    (root / "raw" / "full-index" / "2025" / "QTR3").mkdir(parents=True)
    (root / "raw" / "full-index" / "2025" / "QTR3" / "xbrl.idx").write_text("no receipt")
    result = sf.plan(root, first_quarter=FIRST)
    assert result["statuses"] == {"missing": 2, "on_disk": 1, "on_disk_without_receipt": 1}


@pytest.mark.parametrize("url", [
    "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2026q1.zip",
    "https://www.sec.gov/Archives/edgar/full-index/2026/QTR3/xbrl.idx",
    "http://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip",
    "https://data.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip",
    "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip?x=1",
    "https://www.sec.gov/Archives/edgar/full-index/2014/QTR1/master.idx",
    "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/2014q1_notes.zip",
])
def test_check_url_refuses_anything_but_the_planned_shapes_before_2026(url):
    for bound in ("2025-12-31", "2026-12-31"):  # a bound that slipped past its own check still cannot open 2026
        with pytest.raises(ValueError):
            sf.check_url(url, bound)


def test_a_quarter_not_over_by_the_bound_is_refused():
    with pytest.raises(ValueError):
        sf.check_url("https://www.sec.gov/files/dera/data/financial-statement-data-sets/2025q4.zip", "2025-12-30")
    sf.check_url("https://www.sec.gov/files/dera/data/financial-statement-data-sets/2025q4.zip", "2025-12-31")


# --- fetch ----------------------------------------------------------------------------------------------------------

class FakeSEC:
    """Answers from a table of URL -> list of replies (status, body, headers, reply url); the last one repeats."""

    def __init__(self, replies=None, *, default=None, clock=None):
        self.replies = {k: list(v) for k, v in (replies or {}).items()}
        self.default = default
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.times: list[float] = []
        self.clock = clock

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if self.clock is not None:
            self.times.append(self.clock.now)
        queue = self.replies.get(url)
        answer = (queue.pop(0) if len(queue) > 1 else queue[0]) if queue else self.default(url)
        if isinstance(answer, BaseException):
            raise answer
        status, body, headers_out, reply_url = (tuple(answer) + (None, None))[:4]
        return nullcontext(sf.Reply(status, reply_url or url, dict(headers_out or {}), [body[:7], body[7:]]))


class Clock:
    def __init__(self):
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _index_body(url):
    return b"Description:           XBRL Index of EDGAR Dissemination Feed\n"


def _body(url):
    return _zip_bytes(Q3_SUBS, Q3_NUMS) if url.endswith(".zip") else _index_body(url)


def _fetcher(transport, clock=None, **options):
    clock = clock or Clock()
    return sf.Fetcher(transport, AGENT, clock=clock, sleep=clock.sleep, **options)


def test_fetch_writes_every_planned_file_with_its_receipt_and_resumes(tmp_path):
    clock = Clock()
    sec = FakeSEC(default=lambda url: (200, _body(url)), clock=clock)
    summary = sf.fetch(tmp_path / "root", _fetcher(sec, clock), bound=BOUND, first_quarter=FIRST)
    assert summary["fetched"] == 4 and summary["requests"] == 4 and summary["not_found"] == []
    assert all(headers == {"User-Agent": AGENT} for _, headers in sec.calls)
    assert {urlsplit(u).hostname for u, _ in sec.calls} == {"www.sec.gov"}
    assert all(b - a >= 0.5 - 1e-9 for a, b in zip(sec.times, sec.times[1:]))  # 2 per second at most
    receipts = sf.read_receipts(tmp_path / "root" / "raw" / sf.RECEIVED_FILE)
    for name, receipt in receipts.items():
        data = (tmp_path / "root" / "raw" / name).read_bytes()
        assert receipt["sha256"] == hashlib.sha256(data).hexdigest() and receipt["bytes"] == len(data)
        assert receipt["upper_bound"] == BOUND
    assert not list((tmp_path / "root" / "raw" / "tmp").iterdir())
    again = FakeSEC(default=lambda url: (200, _body(url)))
    assert sf.fetch(tmp_path / "root", _fetcher(again), bound=BOUND, first_quarter=FIRST)["already_on_disk"] == 4
    assert again.calls == []


def test_two_narrow_fetches_give_the_two_quarters_of_a_format_check(tmp_path):
    sec = FakeSEC(default=lambda url: (200, _body(url)))
    sf.fetch(tmp_path / "root", _fetcher(sec), bound="2014-03-31", first_quarter="2014q1")
    sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter="2025q4")
    assert sorted(u.rsplit("/", 3)[-1] if u.endswith("zip") else u.split("full-index/")[1] for u, _ in sec.calls) == [
        "2014/QTR1/xbrl.idx", "2014q1.zip", "2025/QTR4/xbrl.idx", "2025q4.zip"]
    plan = sf.plan(tmp_path / "root")
    assert plan["statuses"] == {"missing": 93, "on_disk": 4}


@pytest.mark.parametrize("status", [403, 429])
def test_a_403_or_429_stops_the_run_at_once(tmp_path, status):
    sec = FakeSEC(default=lambda url: (status, b"Request Rate Threshold Exceeded"))
    with pytest.raises(FetchRefused, match=str(status)):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert len(sec.calls) == 1
    assert not (tmp_path / "root" / "raw" / sf.RECEIVED_FILE).exists()


def test_server_errors_broken_connections_and_short_bodies_are_retried(tmp_path):
    first = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2025q3.zip"
    body = _body(first)
    clock = Clock()
    sec = FakeSEC({first: [(503, b""), ConnectionResetError("reset"),
                           (200, body[:100], {"content-length": str(len(body))}), (200, body)]},
                  default=lambda url: (200, _body(url)))
    summary = sf.fetch(tmp_path / "root", _fetcher(sec, clock), bound=BOUND, first_quarter=FIRST)
    assert summary["fetched"] == 4 and summary["status_503"] == 1 and summary["connection_errors"] == 1
    assert summary["short_bodies"] == 1
    assert [s for s in clock.sleeps if s >= 30] == [30.0, 60.0, 120.0]
    assert (tmp_path / "root" / "raw" / "fsds" / "2025q3.zip").read_bytes() == body


@pytest.mark.parametrize("reply", [
    (200, b"x", {}, "https://www.sec.gov/somewhere/else.zip"),
    (200, b"x", {}, "https://evil.example/files/dera/data/financial-statement-data-sets/2025q3.zip"),
    (200, b"x", {"content-encoding": "gzip"}),
    (200, b"x", {"content-length": str(700 << 20)}),
    (301, b""),
    (500, b""),
])
def test_replies_that_are_not_the_file_asked_stop_the_run(tmp_path, reply):
    sec = FakeSEC(default=lambda url: reply)
    with pytest.raises(FetchRefused):
        sf.fetch(tmp_path / "root", _fetcher(sec, max_attempts=2), bound=BOUND, first_quarter=FIRST)
    assert not (tmp_path / "root" / "raw" / "fsds").exists()
    assert not (tmp_path / "root" / "raw" / sf.RECEIVED_FILE).exists()


def test_an_oversized_body_is_refused_and_its_partial_removed(tmp_path, monkeypatch):
    monkeypatch.setitem(sf.MAX_BYTES, "fsds", 10)
    sec = FakeSEC(default=lambda url: (200, _body(url)))
    with pytest.raises(FetchRefused, match="exceeds"):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert not list((tmp_path / "root" / "raw" / "tmp").iterdir())


@pytest.mark.parametrize("body", [b"<html>not a zip</html>", _zip_bytes(Q3_SUBS, Q3_NUMS, drop=("pre.txt",)),
                                  _zip_bytes(Q3_SUBS, Q3_NUMS, extra={"other.txt": "x"})],
                         ids=["html", "no_pre_table", "extra_member"])
def test_a_body_that_is_not_the_four_tables_is_refused_without_a_receipt(tmp_path, body):
    sec = FakeSEC(default=lambda url: (200, body if url.endswith(".zip") else _body(url)))
    with pytest.raises(FetchRefused):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert not (tmp_path / "root" / "raw" / sf.RECEIVED_FILE).exists()


def test_an_index_that_is_an_html_page_is_refused_and_kept_for_inspection(tmp_path):
    sec = FakeSEC(default=lambda url: (200, _body(url) if url.endswith(".zip") else b"<!DOCTYPE html>\n"))
    with pytest.raises(FetchRefused, match="kept for inspection"):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    kept = list((tmp_path / "root" / "raw" / "rejected").iterdir())
    assert len(kept) == 1 and kept[0].name.startswith("full-index__2025__QTR3__xbrl.idx.")
    assert kept[0].read_bytes() == b"<!DOCTYPE html>\n" and not (tmp_path / "root" / "raw" / "full-index").exists()


def test_an_index_without_a_final_newline_is_accepted_and_a_cut_line_refused(tmp_path):
    whole = _xbrl_index([("1001", "10-Q", "2025-08-05", A1), ("1002", "10-Q", "2025-08-08", B1)]).rstrip(b"\n")
    sec = FakeSEC(default=lambda url: (200, _body(url) if url.endswith(".zip") else whole))
    assert sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)["fetched"] == 4
    entries = list(sf.parse_index(whole.decode("latin-1"), "xbrl_index", "x"))
    assert [e.accession for e in entries] == [A1, B1]
    for cut in (whole[:-3], whole[:-30]):  # the last line cut inside the file name, or inside the date
        with pytest.raises(ValueError, match="malformed|fewer than five"):
            list(sf.parse_index(cut.decode("latin-1"), "xbrl_index", "x"))


def test_a_short_index_body_is_fetched_again(tmp_path):
    whole = _xbrl_index([("1001", "10-Q", "2025-08-05", A1)])
    url = "https://www.sec.gov/Archives/edgar/full-index/2025/QTR3/xbrl.idx"
    sec = FakeSEC({url: [(200, whole[:-20], {"content-length": str(len(whole))}), (200, whole)]},
                  default=lambda u: (200, _body(u)))
    summary = sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert summary["short_bodies"] == 1
    assert (tmp_path / "root" / "raw" / "full-index" / "2025" / "QTR3" / "xbrl.idx").read_bytes() == whole


def test_a_404_is_recorded_and_the_command_exits_1(tmp_path):
    missing = "https://www.sec.gov/Archives/edgar/full-index/2025/QTR4/xbrl.idx"
    sec = FakeSEC({missing: [(404, b"")]}, default=lambda url: (200, _body(url)))
    agent = tmp_path / "agent.txt"
    agent.write_text(AGENT + "\n")
    code = sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST, "fetch", "--user-agent-file",
                    str(agent)], transport=sec)
    assert code == 1
    summary = json.loads((tmp_path / "root" / "raw" / "fetch_summary.json").read_text())
    assert summary["not_found"] == ["full-index/2025/QTR4/xbrl.idx"] and summary["fetched"] == 3


def test_three_404s_in_a_row_stop_the_run(tmp_path):
    sec = FakeSEC(default=lambda url: (404, b""))
    with pytest.raises(FetchRefused, match="in a row"):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter="2025q1")
    assert len(sec.calls) == 3


def test_the_user_agent_reaches_only_the_request_header(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    agent = tmp_path / "private" / "agent.txt"
    agent.parent.mkdir()
    agent.write_text(AGENT + "\n")
    sec = FakeSEC(default=lambda url: (200, _body(url)))
    code = sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST, "fetch", "--user-agent-file",
                    str(agent), "--requests-per-second", "5"], transport=sec)
    assert code == 0 and sec.calls and all(h["User-Agent"] == AGENT for _, h in sec.calls)
    assert AGENT not in caplog.text and "synthetic@example" not in caplog.text
    for path in (tmp_path / "root").rglob("*"):
        if path.is_file():
            assert b"synthetic@example" not in path.read_bytes(), path


def test_the_user_agent_file_errors_quote_neither_path_nor_text(tmp_path):
    secret = tmp_path / "Synthetic Tester synthetic@example.invalid"
    with pytest.raises(ValueError) as missing:
        sf.read_user_agent(secret)
    assert "synthetic" not in str(missing.value)
    for text in ("", "a\nb\n", "no address here", "Tester t@example.invalid\x07"):
        path = tmp_path / "agent.txt"
        path.write_text(text)
        with pytest.raises(ValueError) as error:
            sf.read_user_agent(path)
        assert str(path) not in str(error.value) and "example" not in str(error.value)
    with pytest.raises(ValueError):
        sf.Fetcher(FakeSEC(), "   ")
    with pytest.raises(ValueError):
        sf.Fetcher(FakeSEC(), AGENT, rate=6)


def test_the_fetcher_asks_only_www_sec_gov(tmp_path):
    fetcher = _fetcher(FakeSEC(default=lambda url: (200, b"x")))
    for url in ("https://data.sec.gov/x.zip", "http://www.sec.gov/x.zip", "https://www.sec.gov.example/x.zip"):
        with pytest.raises(ValueError):
            fetcher.download(url, tmp_path / "p", max_bytes=10, label="x")


def test_a_file_on_disk_that_differs_from_its_receipt_stops_the_fetch_before_any_request(tmp_path):
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", b"original")
    (root / "raw" / "fsds" / "2025q3.zip").write_bytes(b"changed!")
    sec = FakeSEC(default=lambda url: (200, _body(url)))
    with pytest.raises(ValueError, match="receipt"):
        sf.fetch(root, _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert sec.calls == []


def test_a_torn_receipt_and_a_held_lock_stop_the_fetch(tmp_path):
    root = tmp_path / "root"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / sf.RECEIVED_FILE).write_text('{"file": "fsds/2025q3.zip"')
    with pytest.raises(TornReceipt):
        sf.fetch(root, _fetcher(FakeSEC(default=lambda url: (200, _body(url)))), bound=BOUND, first_quarter=FIRST)
    (root / "raw" / sf.RECEIVED_FILE).unlink()
    with sf._lock(root / "raw" / sf.FETCH_LOCK, "test"):
        with pytest.raises(ValueError, match="holds"):
            sf.fetch(root, _fetcher(FakeSEC()), bound=BOUND, first_quarter=FIRST)


class _FakeHTTPS(urllib.request.HTTPSHandler):
    """An https handler that answers from a table without a socket: (status, headers, body) per URL."""

    def __init__(self, answers):
        super().__init__()
        self.answers = answers
        self.requests = []

    def https_open(self, req):
        self.requests.append((req.full_url, req.get_header("User-agent"), dict(req.header_items())))
        status, headers, body = self.answers[req.full_url]
        message = email.message.Message()
        for key, value in headers.items():
            message[key] = value
        response = urllib.response.addinfourl(io.BytesIO(body), message, req.full_url, status)
        response.msg = "fake"
        return response


def _patched_opener(monkeypatch, answers):
    handler = _FakeHTTPS(answers)
    real = urllib.request.build_opener
    seen = {}

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return real(*handlers, handler)

    monkeypatch.setattr(sf.urllib.request, "build_opener", build_opener)
    return handler, seen


def test_the_urllib_transport_streams_bypasses_proxies_and_refuses_a_real_redirect(monkeypatch):
    target = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2025q3.zip"
    moved = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2025q4.zip"
    handler, seen = _patched_opener(monkeypatch, {
        target: (200, {"Content-Length": "4", "ETag": "e"}, b"data"),
        moved: (302, {"Location": "https://elsewhere.example/2025q4.zip"}, b""),
        "https://www.sec.gov/missing": (404, {}, b"gone")})
    with sf.urllib_transport(target, {"User-Agent": AGENT}) as reply:
        assert b"".join(reply.chunks) == b"data" and reply.headers["etag"] == "e" and reply.status == 200
    proxy = seen["handlers"][0]
    assert isinstance(proxy, urllib.request.ProxyHandler) and proxy.proxies == {}
    assert handler.requests[0][1] == AGENT
    with pytest.raises(FetchRefused, match="redirect"):
        with sf.urllib_transport(moved, {"User-Agent": AGENT}):
            pass
    assert [url for url, _, _ in handler.requests] == [target, moved]  # the new location was never asked
    with sf.urllib_transport("https://www.sec.gov/missing", {"User-Agent": AGENT}) as reply:
        assert reply.status == 404


# --- build ----------------------------------------------------------------------------------------------------------

def test_build_keeps_consolidated_facts_and_counts_what_it_drops(tmp_path):
    root = _zips(tmp_path / "root")
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST)
    q3, q4 = manifest["counts"]["2025q3"], manifest["counts"]["2025q4"]
    assert q3["num_rows"] == 11 and q3["facts_kept"] == 8
    assert q3["facts_dimensional"] == q3["facts_coregistrant"] == q3["facts_value_empty"] == 1
    assert q4["submissions_in_earlier_file"] == 1 and q4["facts_in_earlier_file"] == 1
    assert q4["submissions_after_bound"] == 1 and q4["facts_after_bound"] == 1 and q4["facts_kept"] == 4
    facts = _facts_table(root, "2025q3")
    assert facts.schema.names == sf.FACT_SCHEMA.names
    frame = facts.to_pandas()
    custom = frame[frame.tag == "MyMetric"].iloc[0]
    assert bool(custom.custom) and custom.taxonomy == "custom" and set(frame[frame.tag != "MyMetric"].taxonomy) == {
        "us-gaap"}
    assert str(frame[frame.tag == "Revenues"].value.iloc[0]) == "100.5000" and frame.source_line.min() == 2
    assert set(frame.cik % sf.FACT_BUCKETS) == {1001 % 16, 1002 % 16}
    assert manifest["outputs"]["facts/2025q3/b09.parquet"]["source_file"] == "2025q3.zip"
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas()
    assert set(subs.adsh) == {A1, A2, B1, A3, B2, C2}  # C1 accepted after 17:30 on the bound day: public in 2026
    assert subs[subs.adsh == A2].source_file.iloc[0] == "2025q3.zip"
    for leaky in ("prevrpt", "name", "sic", "former", "changed", "countryba", "fye"):
        assert leaky not in subs.columns and leaky not in frame.columns
    assert manifest["acceptance_check"]["status"] == "unchecked" and manifest["companies"] == 3
    assert manifest["headers_seen"]["2025q3"]["num.txt"] == list(sf.NUM_COLUMNS)
    assert manifest["code_sha256"].keys() == {"tools/sec_fundamentals.py"}
    assert manifest["pyarrow_version"] == pa.__version__ and len(manifest["definition"]["rule_fingerprint"]) == 64


def test_acceptance_is_read_as_new_york_time_made_later_never_earlier(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.accepted_utc[A1] == pd.Timestamp("2025-08-05T20:06:00Z")  # 16:05 EDT + 60 s
    assert subs.public_utc[A1] == subs.accepted_utc[A1]
    assert subs.public_utc[A2] == pd.Timestamp("2025-08-21T10:00:00Z")  # 18:00: 06:00 New York the next day
    assert subs.accepted_utc[A3] == pd.Timestamp("2025-11-04T21:01:00Z")  # 16:00 EST + 60 s
    assert set(subs.accepted_basis) == {"fsds_unchecked"}


@pytest.mark.parametrize(("wall", "instant"), [
    (datetime(2025, 11, 2, 1, 30), datetime(2025, 11, 2, 6, 31, tzinfo=UTC)),  # the repeated hour: the second
    (datetime(2025, 3, 9, 2, 30), datetime(2025, 3, 9, 7, 31, tzinfo=UTC)),  # the skipped hour: standard time
    (datetime(2025, 7, 1, 12, 0), datetime(2025, 7, 1, 16, 1, tzinfo=UTC)),
])
def test_the_acceptance_reading_takes_the_later_instant_around_clock_changes(wall, instant):
    assert sf.accepted_instant(wall) == instant


@pytest.mark.parametrize(("wall", "filed", "public"), [
    (datetime(2025, 8, 5, 17, 29), date(2025, 8, 5), _ny(2025, 8, 6, 6, 0)),  # 17:29 + slack reaches 17:30
    (datetime(2025, 7, 4, 10, 0), date(2025, 7, 7), _ny(2025, 7, 7, 6, 0)),  # Independence Day: next business day
    (datetime(2025, 8, 9, 10, 0), date(2025, 8, 11), _ny(2025, 8, 11, 6, 0)),  # a Saturday
    (datetime(2025, 12, 24, 10, 0), date(2025, 12, 26), _ny(2025, 12, 26, 6, 0)),  # closed by order: filing date
    (datetime(2025, 8, 5, 10, 0), date(2025, 8, 5), _ny(2025, 8, 5, 10, 1)),
])
def test_the_public_instant_respects_holidays_weekends_and_the_filing_date(wall, filed, public):
    assert sf.filing_public_instant(sf.accepted_instant(wall), filed) == public


def test_a_filing_dated_after_its_acceptance_day_is_not_public_before_its_filing_date(tmp_path, monkeypatch):
    late = "0000001001-25-000009"
    subs = Q4_SUBS + [_sub(late, "1001", "10-Q", "2025-12-24 10:00:00.0", "20251226")]
    nums = Q4_NUMS + [_num(late, "Liabilities", "20251130", 0, "77")]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(subs, nums))
    before = _load(root, date(2025, 12, 25)).facts
    assert 77 not in set(before[before.tag == "Liabilities"].latest_value)
    after = _load(root, _ny(2025, 12, 26, 6, 0))
    assert _fact(after, "Liabilities", "2025-11-30", qtrs=0).latest_value == 77
    assert sf.read_manifest(root)[0]["counts"]["2025q4"]["submissions_public_set_by_filed_date"] >= 1


def test_a_rebuild_of_the_same_zips_keeps_every_hash(tmp_path):
    root = _zips(tmp_path / "root")
    first = sf.build(root, bound=BOUND, first_quarter=FIRST)
    second = sf.build(root, bound=BOUND, first_quarter=FIRST)
    assert first["store_sha256"] == second["store_sha256"] and first["outputs"] == second["outputs"]


def test_no_unread_company_field_changes_anything_stored(tmp_path):
    unread = [c for c in sf.SUB_COLUMNS if c not in sf.SUB_FIELDS_READ]
    other = [dict(s, **{c: f"Later{i}" for i, c in enumerate(unread)}) for s in Q3_SUBS]
    sf.build(_zips(tmp_path / "a"), bound=BOUND, first_quarter=FIRST)
    sf.build(_zips(tmp_path / "b", q3=_zip_bytes(other, Q3_NUMS)), bound=BOUND, first_quarter=FIRST)
    for path in sorted((tmp_path / "a" / "store").rglob("*.parquet")):
        name = path.relative_to(tmp_path / "a")
        plain, changed = (pq.read_table(tmp_path / side / name) for side in ("a", "b"))
        if "source_sha256" in plain.schema.names:  # only the zip's own hash, kept as provenance, differs
            plain, changed = plain.drop_columns(["source_sha256"]), changed.drop_columns(["source_sha256"])
        assert plain.equals(changed), name


def _bad_text_zip(name, text):
    contents = {"sub.txt": _tsv(sf.SUB_COLUMNS, Q3_SUBS), "num.txt": _tsv(sf.NUM_COLUMNS, Q3_NUMS),
                "tag.txt": _tsv(sf.TAG_COLUMNS, []), "pre.txt": _tsv(sf.PRE_COLUMNS, [])} | {name: text}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for member, content in contents.items():
            archive.writestr(member, content)
    return buffer.getvalue()


@pytest.mark.parametrize(("q3", "message"), [
    (_zip_bytes(Q3_SUBS, Q3_NUMS, num_columns=sf.NUM_COLUMNS + ("extra",)), "header"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS, num_columns=tuple(c for c in sf.NUM_COLUMNS if c != "segments")), "header"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS, sub_columns=sf.SUB_COLUMNS[:-1]), "header"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS, drop=("tag.txt",)), "tag.txt"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS, extra={"other.txt": "x"}), "unexpected"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS + [_num(A1, "Assets", "20250630", 0, "1.23456")]), "malformed"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS + [_num(A1, "Assets", "20250630", 0, "1e5")]), "malformed"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS + [_num("0000009999-25-000001", "Assets", "20250630", 0, "1")]), "not in the zip"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS + [_num(A1, "Assets", "20250631", 0, "1")]), "valid date"),
    (_zip_bytes(Q3_SUBS, Q3_NUMS + [_num(A1, "Assets", "20250630", 0, "1", version="usgaap2024")]), "version"),
    (_zip_bytes([dict(Q3_SUBS[0], accepted="2025-08-05T16:05:00Z")] + Q3_SUBS[1:], Q3_NUMS), "accepted"),
    (_zip_bytes(Q3_SUBS + [Q3_SUBS[0]], Q3_NUMS), "twice"),
    (_bad_text_zip("sub.txt", "﻿" + _tsv(sf.SUB_COLUMNS, Q3_SUBS)), "header"),
    (_bad_text_zip("num.txt", _tsv(sf.NUM_COLUMNS, Q3_NUMS).encode("utf-8") + "Caf\xe9\n".encode("latin-1")),
     "num.txt is not valid UTF-8"),
], ids=["num_extra_column", "num_without_segments", "sub_short_header", "no_tag_table", "extra_member",
        "value_five_decimals", "value_exponent", "accession_not_in_sub", "impossible_date", "bad_version",
        "accepted_format", "accession_twice", "sub_with_bom", "num_not_utf8"])
def test_anything_off_the_documented_format_stops_the_build(tmp_path, q3, message):
    root = _zips(tmp_path / "root", q3=q3)
    with pytest.raises(ValueError, match=message):
        sf.build(root, bound=BOUND, first_quarter=FIRST)


def test_a_row_with_the_wrong_number_of_fields_stops_the_build(tmp_path):
    text = _tsv(sf.NUM_COLUMNS, Q3_NUMS) + "\t".join([A1, "Assets", "us-gaap/2024", "20250630", "0", "USD"]) + "\n"
    with pytest.raises(ValueError, match="line 13: 6 fields"):
        sf.build(_zips(tmp_path / "root", q3=_bad_text_zip("num.txt", text)), bound=BOUND, first_quarter=FIRST)


def test_crlf_line_ends_and_blank_lines_are_read(tmp_path):
    crlf = _bad_text_zip("num.txt", _tsv(sf.NUM_COLUMNS, Q3_NUMS, newline="\r\n") + "\r\n")
    manifest = sf.build(_zips(tmp_path / "root", q3=crlf), bound=BOUND, first_quarter=FIRST)
    assert manifest["counts"]["2025q3"]["facts_kept"] == 8 and manifest["counts"]["2025q3"]["blank_lines"] == 1


def test_a_zip_without_its_receipt_or_changed_since_is_refused(tmp_path):
    root = _zips(tmp_path / "root")
    (root / "raw" / "fsds" / "2025q4.zip").write_bytes(_zip_bytes(Q4_SUBS[:1], Q4_NUMS[:1]))
    with pytest.raises(ValueError, match="receipt"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)
    lonely = tmp_path / "lonely"
    (lonely / "raw" / "fsds").mkdir(parents=True)
    for quarter in ("2025q3", "2025q4"):
        (lonely / "raw" / "fsds" / f"{quarter}.zip").write_bytes(_zip_bytes(Q3_SUBS, Q3_NUMS))
        index = lonely / "raw" / "full-index" / "2025" / f"QTR{quarter[-1]}" / "xbrl.idx"
        index.parent.mkdir(parents=True)
        index.write_bytes(_xbrl_index([]))
    with pytest.raises(ValueError, match="without a receipt"):
        sf.build(lonely, bound=BOUND, first_quarter=FIRST)


def test_a_partial_window_builds_only_as_a_format_check_that_no_trial_can_read(tmp_path):
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", _zip_bytes(Q3_SUBS, Q3_NUMS))
    with pytest.raises(ValueError, match="format-check"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True)
    assert manifest["format_check"] is True and manifest["quarters_built"] == ["2025q3"]
    assert manifest["quarters_missing"] == ["2025q4"]
    with pytest.raises(ValueError, match="format-check"):
        _load(root, date(2025, 12, 1), accept_unchecked_quarters=BOTH)
    _put(root, "full-index/2025/QTR3/xbrl.idx", _xbrl_index([("1001", "10-Q", "2025-08-05", A1)]))
    assert sf.audit(root, format_check=True)["format_check"] is True
    assert not (root / "store").exists() and (root / "store-format-check" / "manifest.json").is_file()


def test_a_zip_reposted_since_the_last_build_needs_an_explicit_recorded_rebuild(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    (root / "raw" / "fsds" / "2025q4.zip").unlink()
    _put(root, "fsds/2025q4.zip", _zip_bytes(Q4_SUBS, Q4_NUMS[:-1]))
    before = {p: p.read_bytes() for p in (root / "store").rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="accept-changed-sources"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)
    assert {p: p.read_bytes() for p in (root / "store").rglob("*") if p.is_file()} == before  # nothing overwritten
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST, accept_changed_sources=True)
    assert manifest["sources_changed"] == ["fsds/2025q4.zip"] and manifest["accept_changed_sources"] is True


def test_an_edited_previous_manifest_stops_the_build(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    path = root / "store" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["sources"]["fsds/2025q4.zip"] = "0" * 64
    manifest["outputs"]["submissions.parquet"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="edited"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)


def test_build_and_audit_refuse_to_run_beside_a_fetch(tmp_path):
    root = _zips(tmp_path / "root")
    with sf._lock(root / "raw" / sf.FETCH_LOCK, "fetch"):
        with pytest.raises(ValueError, match="holds"):
            sf.build(root, bound=BOUND, first_quarter=FIRST)


def test_taxonomies_and_custom_tags_are_classified_by_version(tmp_path, monkeypatch):
    nums = Q4_NUMS + [_num(A3, "Assets", "20250630", 0, "999", version="ifrs/2024"),
                      _num(A3, "MyMetric", "20250930", 1, "7", version=A1)]  # an amendment reusing A1's extension
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(Q4_SUBS, nums))
    assert sf.read_manifest(root)[0]["counts"]["2025q4"]["facts_version_other_accession"] == 1
    read = _load(root, date(2025, 12, 20), include_custom=True)
    us, ifrs = _fact(read, "Assets", "2025-06-30", 0), _fact(read, "Assets", "2025-06-30", 0, taxonomy="ifrs")
    assert us.first_value == us.latest_value == 1000 and ifrs.first_value == ifrs.latest_value == 999
    assert _fact(read, "MyMetric", "2025-09-30", taxonomy="custom").latest_value == 7
    standard = _load(root, date(2025, 12, 20))
    assert "custom" not in set(standard.facts.taxonomy)


# --- acceptance check -----------------------------------------------------------------------------------------------

def test_a_reference_store_confirms_the_new_york_reading_per_quarter(confirmed):
    manifest, _ = sf.read_manifest(confirmed)
    check = manifest["acceptance_check"]
    assert check["status"] == "confirmed" and check["compared"] == 4 and check["stored_never_before_reference"]
    assert check["quarters"]["2025q3"]["reference_minus_reading_seconds"] == [-15, 0]
    assert {q: v["compared"] for q, v in check["quarters"].items()} == {"2025q3": 3, "2025q4": 1}
    assert manifest["quarantined"] == {} and check["references"][0]["bounded"] is True
    subs = pq.read_table(confirmed / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.accepted_basis[A1] == "fsds_checked" and subs.accepted_basis[B2] == "fsds_unchecked"


def _frame(n, quarter="2025q3"):
    return pd.DataFrame(dict(adsh=[f"{i:010d}-25-{quarter[-1]}00001" for i in range(n)],
                             accepted_text=["2025-08-05 16:05:00.0"] * n, source_file=[f"{quarter}.zip"] * n))


@pytest.mark.parametrize(("compared", "earlier", "utc", "status"), [
    (99, 0, 0, "unchecked"),
    (100, 0, 1, "confirmed"),  # 99% agree
    (100, 0, 2, "refuted"),  # 98%
    (1000, 1, 0, "confirmed"),  # 0.1% earlier
    (1000, 2, 0, "refuted"),
    (1000, 10, 0, "refuted"),  # the reviewer's 1% case
])
def test_acceptance_thresholds_per_quarter(compared, earlier, utc, status):
    frame = _frame(compared)
    found = {}
    for i, adsh in enumerate(frame.adsh):
        found[adsh] = (datetime(2025, 8, 5, 20, 30, tzinfo=UTC) if i < earlier
                       else datetime(2025, 8, 5, 16, 5, tzinfo=UTC) if i < earlier + utc
                       else datetime(2025, 8, 5, 20, 4, 30, tzinfo=UTC) + pd.Timedelta(seconds=i % 60))  # rounding
    check, classes = sf.acceptance_check(frame, found)
    assert check["status"] == check["quarters"]["2025q3"]["status"] == status
    assert Counter(classes.values())["reference_later_beyond_slack"] == earlier


def test_one_bad_quarter_refutes_the_store():
    good, bad = _frame(200, "2025q3"), _frame(200, "2025q4")
    found = {a: datetime(2025, 8, 5, 20, 5, tzinfo=UTC) for a in good.adsh}
    found |= {a: datetime(2025, 8, 5, 16, 5, tzinfo=UTC) for a in bad.adsh}  # that zip's clock reads UTC
    check, _ = sf.acceptance_check(pd.concat([good, bad]), found)
    assert check["quarters"]["2025q3"]["status"] == "confirmed" and check["quarters"]["2025q4"]["status"] == "refuted"
    assert check["status"] == "refuted"


def test_a_utc_clock_in_the_field_refutes_the_reading_and_the_reader_refuses(tmp_path, monkeypatch):
    utc = {"1001": [(A1, "2025-08-05T16:05:00.000Z"), (A2, "2025-08-20T18:00:00.000Z"),
                    (A3, "2025-11-04T16:00:00.000Z")], "1002": [(B1, "2025-08-08T09:00:00.000Z")]}
    root = _build(tmp_path, monkeypatch, refs=utc)
    manifest = sf.read_manifest(root)[0]
    assert manifest["acceptance_check"]["status"] == "refuted"
    with pytest.raises(ValueError, match="refuted"):
        _load(root, date(2025, 12, 1), accept_unchecked_quarters=BOTH)


def test_a_later_reference_instant_is_stored_and_its_company_quarantined_from_then(tmp_path, monkeypatch):
    late = {"1001": [(A1, "2025-08-05T21:00:00.000Z")] + AGREEING["1001"][1:], "1002": AGREEING["1002"]}
    refuted = _build(tmp_path / "refuted", monkeypatch, refs=late)  # one early filing in three refutes its quarter
    manifest = sf.read_manifest(refuted)[0]
    assert manifest["acceptance_check"]["quarters"]["2025q3"]["status"] == "refuted"
    assert sf.read_quarantine(refuted) == {} and set(manifest["quarantine_not_recorded"]) == {"1001"}
    root = _build(tmp_path, monkeypatch, refs=late, minimum=1000)  # too few comparisons: unchecked, readable if asked
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.accepted_utc[A1] == pd.Timestamp("2025-08-05T21:00:00Z") and subs.accepted_basis[A1] == "reference"
    quarantine = sf.read_manifest(root)[0]["quarantined"]
    assert quarantine["1001"]["effective_from_utc"] == "2025-08-05T21:00:00+00:00"  # 17:00 New York: public then
    options = dict(accept_unchecked_quarters=BOTH, allow_uncovered=True)
    before = _load(root, _ny(2025, 8, 5, 16, 59), ciks=("1001", "1002"), **options)  # before the evidence: normal
    assert before.coverage.set_index("cik").status["1001"] == "no_filing_visible"
    after = _load(root, date(2025, 12, 1), ciks=("1001", "1002"), **options)
    assert after.coverage.set_index("cik").status.to_dict() == {"1001": "quarantined", "1002": "visible"}
    assert set(after.facts.cik) == {"1002"}
    with pytest.raises(ValueError, match="quarantined"):
        _load(root, date(2025, 12, 1), accept_unchecked_quarters=BOTH)


def test_the_quarantine_survives_a_deleted_manifest_and_lifts_only_when_recorded(tmp_path, monkeypatch):
    late = {"1001": [(A1, "2025-08-05T21:00:00.000Z")] + AGREEING["1001"][1:], "1002": AGREEING["1002"]}
    root = _build(tmp_path, monkeypatch, refs=late, minimum=1000)  # unchecked, not refuted: the evidence is recorded
    (root / "store" / "manifest.json").unlink()
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST)  # no reference, no manifest: still quarantined
    assert "1001" in manifest["quarantined"]
    read = _load(root, date(2025, 12, 1), accept_unchecked_quarters=BOTH, allow_uncovered=True)
    assert read.coverage.status.tolist() == ["quarantined"]
    assert sf.main(["--root", str(root), "lift-quarantine", "--cik", "1001", "--reason", "checked by hand"]) == 0
    assert "1001" not in sf.build(root, bound=BOUND, first_quarter=FIRST)["quarantined"]
    log = [json.loads(line) for line in (root / sf.QUARANTINE_FILE).read_text().splitlines()]
    assert [e["action"] for e in log] == ["add", "lift"]


def test_references_are_cut_at_the_bound_and_disagreeing_ones_give_the_later_instant(tmp_path):
    first = _reference(tmp_path / "one", {"1001": [(A1, "2025-08-05T20:05:00.000Z"), (A2, "2026-02-01T10:00:00.000Z")]})
    second = _reference(tmp_path / "two", {"1001": [(A1, "2025-08-05T20:05:40.000Z")]})
    found, summary = sf.reference_times([first, second], {A1, A2}, sf.bound_end(BOUND))
    assert found == {A1: datetime(2025, 8, 5, 20, 5, 40, tzinfo=UTC)} and summary["reference_disagreements"] == 1
    assert [r["bounded"] for r in summary["references"]] == [False, True]


@pytest.mark.parametrize(("accepted", "reference", "kind"), [
    ("2025-08-05 16:05:00.0", "2025-08-05T20:05:00", "matches_minute_rounding"),
    ("2025-08-05 16:05:00.0", "2025-08-05T20:04:30", "matches_minute_rounding"),  # 16:04:30 rounds up to 16:05
    ("2025-08-05 16:05:00.0", "2025-08-05T20:05:29", "matches_minute_rounding"),  # 16:05:29 rounds down
    ("2025-08-05 16:05:00.0", "2025-08-05T20:04:29", "reference_earlier"),  # would have rounded to 16:04
    ("2025-08-05 16:05:00.0", "2025-08-05T20:05:30", "reference_later_within_slack"),  # would have rounded to 16:06
    ("2025-08-05 16:05:00.0", "2025-08-05T20:06:00", "reference_later_within_slack"),  # exactly the slack: not early
    ("2025-08-05 16:05:00.0", "2025-08-05T20:06:01", "reference_later_beyond_slack"),  # the stored instant is early
    ("2025-08-05 16:05:00.0", "2025-08-05T16:05:00", "reads_utc"),
    ("2025-08-05 16:05:00.0", "2025-08-05T18:00:00", "reference_earlier"),
    ("2025-11-02 01:30:00.0", "2025-11-02T06:29:40", "matches_minute_rounding"),  # the repeated hour: second reading
    ("2025-11-02 01:30:00.0", "2025-11-02T05:29:40", "matches_minute_rounding"),  # and the first
])
def test_acceptance_classes(accepted, reference, kind):
    assert sf.classify_acceptance(accepted, datetime.fromisoformat(reference).replace(tzinfo=UTC)) == kind


def test_an_accession_listed_differently_in_two_zips_is_compared_and_its_companies_quarantined(tmp_path, monkeypatch):
    subs = [s if s["adsh"] != A2 else dict(s, cik="1002", accepted="2025-08-19 09:00:00.0", form="10-K")
            for s in Q4_SUBS]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(subs, Q4_NUMS))
    manifest = sf.read_manifest(root)[0]
    assert manifest["conflicts"] == [dict(adsh=A2, quarters=["2025q3", "2025q4"], fields=["cik", "form", "accepted"])]
    assert set(manifest["quarantined"]) == {"1001", "1002"}
    posted = sf.zip_public_instant("2025q4").strftime(sf.STAMP)  # the evidence did not exist before the zip
    assert posted == "2026-03-01T11:00:00+00:00"
    assert {e["effective_from_utc"] for e in manifest["quarantined"].values()} == {posted}
    read = _load(root, date(2025, 9, 1), ciks=("1001",), allow_uncovered=True)
    assert read.coverage.status.tolist() == ["visible"]
    later = [s if s["adsh"] != A2 else dict(s, accepted="2025-08-20 19:00:00.0") for s in Q4_SUBS]
    root2 = _build(tmp_path / "later", monkeypatch, q4=_zip_bytes(later, Q4_NUMS))
    manifest2 = sf.read_manifest(root2)[0]
    subs2 = pq.read_table(root2 / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert manifest2["quarantined"] == {} and subs2.accepted_basis[A2] == "later_listing"
    assert subs2.accepted_utc[A2] == pd.Timestamp("2025-08-20T23:01:00Z")  # the later of the two readings


# --- reader ---------------------------------------------------------------------------------------------------------

def test_the_reader_returns_the_latest_and_first_values_known_at_the_cut(confirmed):
    read = _load(confirmed, date(2025, 12, 20))
    revenue = _fact(read, "Revenues", "2025-06-30")
    assert revenue.latest_value == 101.5 and revenue.latest_adsh == A3 and revenue.latest_form == "10-Q"
    assert revenue.first_value == 100.5 and revenue.first_adsh == A1 and revenue.filings_reporting == 3
    assert revenue.latest_public_utc == pd.Timestamp("2025-11-04T21:01:00Z")
    assert revenue.latest_value_exact == Decimal("101.5") and revenue.latest_version == "us-gaap/2024"
    assert _fact(read, "Revenues", "2024-06-30").latest_value == 90
    assert read.acceptance_check == "confirmed" and len(read.store_sha256) == 64
    assert set(read.files_read) == {"submissions.parquet", "facts/2025q3/b09.parquet", "facts/2025q4/b09.parquet",
                                    "index_missing.parquet"}


def test_filings_that_disagree_at_the_same_instant_give_no_value(tmp_path, monkeypatch):
    subs = Q4_SUBS + [_sub(A4, "1001", "10-Q", "2025-11-10 10:00:00.0", "20251110"),
                      _sub(A5, "1001", "10-K/A", "2025-11-10 10:00:00.0", "20251110")]
    nums = Q4_NUMS + [_num(A4, "Assets", "20250930", 0, "50"), _num(A5, "Assets", "20250930", 0, "50"),
                      _num(A4, "Liabilities", "20250930", 0, "20"), _num(A5, "Liabilities", "20250930", 0, "21")]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(subs, nums))
    read = _load(root, date(2025, 12, 20))
    tie = _fact(read, "Assets", "2025-09-30", 0)
    assert tie.latest_tied_filings and not tie.latest_ambiguous and tie.latest_value == 50
    assert (tie.latest_adsh, tie.latest_form) == (A5, "10-K/A")  # every field from the same filing
    clash = _fact(read, "Liabilities", "2025-09-30", 0)
    assert clash.latest_ambiguous and math.isnan(clash.latest_value) and clash.latest_value_exact is None


def test_large_values_are_returned_exactly(tmp_path, monkeypatch):
    nums = Q4_NUMS + [_num(A3, "Assets", "20250930", 0, "12345678901234567.1234")]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(Q4_SUBS, nums))
    row = _fact(_load(root, date(2025, 12, 20)), "Assets", "2025-09-30", 0)
    assert row.latest_value_exact == Decimal("12345678901234567.1234")


def test_acceptance_order_not_zip_order_decides_latest(tmp_path, monkeypatch):
    subs = Q4_SUBS + [_sub(A7, "1001", "10-Q/A", "2025-08-10 10:00:00.0", "20250810")]  # in the later zip, earlier
    nums = Q4_NUMS + [_num(A7, "Revenues", "20250630", 1, "100.7")]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(subs, nums))
    mid = _fact(_load(root, date(2025, 8, 15)), "Revenues", "2025-06-30")
    assert (mid.latest_adsh, mid.latest_value, mid.first_adsh) == (A7, 100.7, A1)
    late = _fact(_load(root, date(2025, 8, 25)), "Revenues", "2025-06-30")
    assert late.latest_adsh == A2 and late.filings_reporting == 3


def test_nothing_public_after_the_cut_is_returned(confirmed):
    before = _load(confirmed, _ny(2025, 8, 21, 5, 59, 59))
    revenue = _fact(before, "Revenues", "2025-06-30")
    assert revenue.latest_value == 100.5 and revenue.filings_reporting == 1
    at = _load(confirmed, _ny(2025, 8, 21, 6, 0))  # inclusive at the public instant
    assert _fact(at, "Revenues", "2025-06-30").latest_value == 101.5
    stamp = _load(confirmed, pd.Timestamp("2025-08-21 10:00", tz="UTC"))  # a pandas Timestamp with its zone
    assert _fact(stamp, "Revenues", "2025-06-30").latest_value == 101.5
    at_acceptance = _load(confirmed, datetime(2025, 8, 5, 20, 6, tzinfo=UTC))
    assert at_acceptance.facts.latest_adsh.unique().tolist() == [A1]


def test_coverage_is_decided_only_by_filings_visible_at_the_cut(confirmed):
    """1003 first files on 2025-12-15 and 9999 never files: at 2025-12-01 the reader cannot tell them apart."""
    for ciks in (("1001", "1003"), ("1001", "9999")):
        with pytest.raises(ValueError, match="no filing public by the cut"):
            _load(confirmed, date(2025, 12, 1), ciks=ciks)
    read = _load(confirmed, date(2025, 12, 1), ciks=("1001", "1003", "9999"), allow_uncovered=True)
    coverage = read.coverage.set_index("cik")
    assert coverage.loc["1003"].to_dict() == coverage.loc["9999"].to_dict() == dict(
        status="no_filing_visible", filings_visible=0, index_filings_missing=0, latest_may_be_stale=False)
    later = _load(confirmed, date(2025, 12, 20), ciks=("1003",))
    assert later.coverage.status.tolist() == ["visible"] and later.facts.ddate.tolist() == [date(2025, 11, 30)]
    with pytest.raises(ValueError):
        _load(confirmed, date(2025, 12, 1), ciks=())


def test_the_reader_refuses_cuts_outside_the_window_and_in_the_warm_up(confirmed):
    _load(confirmed, date(2026, 1, 1))  # midnight New York at the end of the bound's day: allowed
    with pytest.raises(ValueError, match="upper bound"):
        _load(confirmed, _ny(2026, 1, 1, 0, 0, 1))
    with pytest.raises(ValueError, match="first quarter"):
        _load(confirmed, date(2025, 6, 30))
    with pytest.raises(ValueError, match="time zone"):
        _load(confirmed, datetime(2025, 12, 1, 12, 0))
    with pytest.raises(ValueError, match="15 months"):
        _load(confirmed, date(2025, 12, 1), allow_incomplete_history=False)
    read = _load(confirmed, date(2025, 12, 1))
    assert read.history_complete_from_utc == _ny(2026, 10, 1).astimezone(UTC)
    assert sf.history_complete_from("2014q1") == _ny(2015, 4, 1).astimezone(UTC)


def test_one_reader_answers_many_cuts_without_reading_again(confirmed, monkeypatch):
    reader = sf.FundamentalsReader(confirmed, ciks=["1001"], tags=TAGS)
    monkeypatch.setattr(sf, "_verified", lambda *a: pytest.fail("read again"))
    values = [_fact(reader.as_of(d, allow_incomplete_history=True), "Revenues", "2025-06-30").latest_value
              for d in (date(2025, 8, 10), date(2025, 9, 1), date(2025, 12, 1))]
    assert values == [100.5, 101.5, 101.5]


def test_an_unchecked_reading_is_refused_unless_asked(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    with pytest.raises(ValueError, match="2025q3"):
        _load(root, date(2025, 12, 1))
    with pytest.raises(ValueError, match="'2025q4'"):
        _load(root, date(2025, 12, 1), accept_unchecked_quarters=["2025q3"])  # naming one opens only that one
    read = _load(root, date(2025, 12, 1), accept_unchecked_quarters=BOTH)
    assert read.acceptance_check == "unchecked" and read.unchecked_quarters_accepted == BOTH


def test_a_partly_checked_store_needs_only_its_unchecked_quarters_named(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", 2)  # 2025q3 has 3 comparisons, 2025q4 one
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=[_reference(tmp_path / "ref", AGREEING)])
    with pytest.raises(ValueError, match="2025q4"):
        _load(root, date(2025, 12, 1))
    assert _load(root, date(2025, 12, 1), accept_unchecked_quarters=["2025q4"]).unchecked_quarters_accepted == (
        "2025q4",)


def test_the_reader_verifies_every_file_the_manifest_and_the_rules(confirmed, monkeypatch):
    pinned = _load(confirmed, date(2025, 12, 1)).store_sha256
    _load(confirmed, date(2025, 12, 1), expected_store_sha256=pinned)
    with pytest.raises(ValueError, match="pinned"):
        _load(confirmed, date(2025, 12, 1), expected_store_sha256="0" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(sf, "code_hashes", lambda: {name: "0" * 64 for name in sf.CODE_FILES})
        with pytest.raises(ValueError, match="other code"):
            _load(confirmed, date(2025, 12, 1))
    with monkeypatch.context() as patch:  # an imported rule that now behaves differently
        patch.setattr(sf, "public_instant", lambda accepted: accepted)
        sf.rule_fingerprint.cache_clear()
        with pytest.raises(ValueError, match="behaves differently"):
            _load(confirmed, date(2025, 12, 1))
    sf.rule_fingerprint.cache_clear()
    manifest_path = confirmed / "store" / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["upper_bound"] = "2026-12-31"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        _load(confirmed, date(2026, 10, 1))
    for edit in (lambda m: m["outputs"]["facts/2025q3/b09.parquet"].update(sha256="0" * 64),
                 lambda m: m.update(quarantined={"1002": dict(reason="x", effective_from_utc="y")}),
                 lambda m: m["acceptance_check"]["quarters"]["2025q4"].update(compared=10_000)):
        manifest = json.loads(original)
        edit(manifest)
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="store_sha256"):
            _load(confirmed, date(2025, 12, 1), ciks=("1001", "1002"), allow_uncovered=True)
    manifest_path.write_text(original)
    partition = confirmed / "store" / "facts" / "2025q3" / "b09.parquet"
    partition.write_bytes(partition.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="sha256 differs"):
        _load(confirmed, date(2025, 12, 1))


# --- memory: peak resident size of a child process, reset before the work (Arrow memory included) ----------------

CHILD = """
import json, sys
from datetime import date
from pathlib import Path
from ai_trading.tools import sec_fundamentals as sf

def kilobytes(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise LookupError(field)

mode, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sf.rule_fingerprint()
Path("/proc/self/clear_refs").write_text("5")  # reset this process's peak resident size to its current size
base = kilobytes("VmRSS")
if mode == "build":
    sf.build(root, bound="2025-12-31", first_quarter="2025q3", bucket_rows=2000)
else:
    reader = sf.FundamentalsReader(root, ciks=["1000"], tags=["Tag1"], accept_unchecked_quarters=["2025q3", "2025q4"])
    reader.as_of(date(2025, 12, 1), allow_incomplete_history=True)
out.write_text(json.dumps((kilobytes("VmHWM") - base) / 1024))
"""


def _child_growth_mb(tmp_path, mode, root):
    out = tmp_path / f"{mode}-{root.name}.json"
    env = dict(os.environ, PYTHONPATH=str(REPO))
    subprocess.run([sys.executable, "-c", CHILD, mode, str(root), str(out)], check=True, env=env, cwd=tmp_path,
                   capture_output=True)
    return json.loads(out.read_text())


def _wide_zip(companies, facts_each):
    subs = [_sub(f"{1000 + i:010d}-25-000001", str(1000 + i), "10-Q", "2025-08-05 16:05:00.0", "20250805")
            for i in range(companies)]
    nums = [_num(f"{1000 + i:010d}-25-000001", f"Tag{j % 50}", "20250630", j % 5, f"{j}.25")
            for i in range(companies) for j in range(facts_each)]
    return _zip_bytes(subs, nums)


def test_build_memory_is_bounded_by_the_buckets_not_by_num_txt(tmp_path):
    growth = {}
    for name, facts_each in (("small", 400), ("large", 4000)):
        root = _zips(tmp_path / name, q3=_wide_zip(64, facts_each), q4=_zip_bytes([], []))
        growth[name] = _child_growth_mb(tmp_path, "build", root)
        metadata = pq.ParquetFile(root / "store" / "facts" / "2025q3" / "b00.parquet").metadata
        assert max(metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)) <= 2000
    assert growth["large"] < growth["small"] + 30, growth  # ten times the rows (256,000), not ten times the memory


def test_reader_memory_follows_the_facts_read_not_the_store(tmp_path):
    growth = {}
    for name, facts_each in (("small", 400), ("large", 4000)):
        root = _zips(tmp_path / name, q3=_wide_zip(64, facts_each), q4=_zip_bytes([], []))
        sf.build(root, bound=BOUND, first_quarter=FIRST, bucket_rows=5000)
        growth[name] = _child_growth_mb(tmp_path, "read", root)
    assert growth["large"] < growth["small"] + 20, growth


# --- audit ----------------------------------------------------------------------------------------------------------

def _xbrl_index(entries):
    lines = ["Description:           XBRL Index of EDGAR Dissemination Feed", "Last Data Received:    x",
             "Comments:              webmaster@sec.gov", "Anonymous FTP:         ftp://ftp.sec.gov/edgar/", " ", " ",
             sf.XBRL_INDEX_HEADER, "-" * 80]
    lines += [f"{cik}|Synthetic|Name Co|{form}|{filed}|edgar/data/{cik}/{adsh}.txt" for cik, form, filed, adsh in entries]
    return ("\n".join(lines) + "\n").encode("latin-1")


def _form_index(entries):
    header = "Form Type   Company Name                                                  CIK         Date Filed  File Name"
    lines = ["Description:           Master Index of EDGAR Dissemination Feed by Form Type", " ", header, "-" * 140]
    company = header.index("Company Name")
    for cik, form, filed, adsh in entries:
        lines.append(f"{form:<{company - 1}} {'Synthétic Co':<62}{cik:<12}{filed}  edgar/data/{cik}/{adsh}.txt")
    return ("\n".join(lines) + "\n").encode("latin-1")


def test_the_audit_counts_coverage_sizes_duplicates_units_and_scale(confirmed):
    missing = "0000001004-25-000001"
    q3 = [("1001", "10-Q", "2025-08-05", A1), ("1001", "10-Q/A", "2025-08-21", A2), ("1002", "10-Q", "2025-08-08", B1),
          ("1004", "10-Q", "2025-08-09", missing)]
    q4 = [("1001", "10-Q", "2025-11-04", A3), ("1002", "10-Q", "2025-11-06", B2), ("1003", "10-Q", "2025-12-15", C2)]
    _put(confirmed, "full-index/2025/QTR3/xbrl.idx", _xbrl_index(q3))
    _put(confirmed, "full-index/2025/QTR4/xbrl.idx", _xbrl_index(q4))
    _put(confirmed, "full-index/2025/QTR3/form.idx",  # optional; only this quarter has it
         _form_index(q3 + [("1005", "10-Q", "2025-09-01", "0000001005-25-000001"),
                           ("1006", "4", "2025-09-02", "0000001006-25-000001")]))
    result = sf.audit(confirmed)
    row = result["coverage_by_quarter_and_form"]["2025q3"]["10-Q"]
    assert row == dict(fsds=2, form_index=4, form_index_in_fsds=2, xbrl_index=3, xbrl_index_in_fsds=2)
    assert "form_index" not in result["coverage_by_quarter_and_form"]["2025q4"]["10-Q"]
    assert "4" not in result["coverage_by_quarter_and_form"]["2025q3"]
    assert result["coverage_totals"]["fsds_filings"] == 6 and result["coverage_totals"]["fsds_not_in_xbrl_index"] == 0
    assert result["coverage_totals"]["form_index_quarters"] == ["2025q3"]
    assert result["quarter_sizes"]["2025q4"]["named_undersized_in_scoping_report"] is True
    checks = result["duplicates_and_restatements"]
    assert checks["duplicate_keys_in_filing"] == 1 and checks["duplicate_keys_in_filing_differing"] == 1
    assert checks["keys_with_changed_value"] >= 1 and checks["adjacent_period_jumps_over_900x"] == 1
    assert checks["facts_period_end_over_a_year_after_acceptance"] == 0
    assert result["units"]["USD"] == 12 and result["audit_tag_units_other_than_expected"]["Assets"] == {}
    assert result["excluded_facts"]["facts_dimensional"] == 1
    assert json.loads((confirmed / "audit" / "audit.json").read_text())["network_used"] is False


def test_the_audit_refuses_an_index_without_its_receipt_header_or_end(confirmed):
    (confirmed / "raw" / "full-index" / "2025" / "QTR3" / "xbrl.idx").write_bytes(_xbrl_index([]))  # not the receipt's
    with pytest.raises(ValueError, match="receipt"):
        sf.audit(confirmed)
    with pytest.raises(ValueError, match="header"):
        list(sf.parse_index("CIK|Name|Form|Date\n----\n", "xbrl_index", "x"))
    with pytest.raises(ValueError, match="malformed"):
        list(sf.parse_index(_xbrl_index([("1001", "10-Q", "2025/08/05", A1)]).decode(), "xbrl_index", "x"))
    with pytest.raises(ValueError, match="malformed"):
        list(sf.parse_index(_xbrl_index([("1001", "10-Q", "2025-08-05", A1)]).decode()[:-30], "xbrl_index", "x"))
    entries = list(sf.parse_index(_form_index([("1001", "SC 13G/A", "2025-08-05", A1),
                                               ("1002", "N-CSRS/A-LONGER", "2025-08-05", B1)]).decode("latin-1"),
                                  "form_index", "x"))
    assert entries == [sf.IndexEntry("1001", "SC 13G/A", "2025-08-05", A1),
                       sf.IndexEntry("1002", "N-CSRS/A-LONGER", "2025-08-05", B1)]


# --- command line ---------------------------------------------------------------------------------------------------

def test_the_command_line_plans_by_default_and_keeps_the_root_outside_checkouts(tmp_path):
    assert sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST]) == 0
    assert json.loads((tmp_path / "root" / "plan" / "plan.json").read_text())["files"] == 4
    assert sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST, "--form-index-quarter", "2025q4"]) == 0
    assert json.loads((tmp_path / "root" / "plan" / "plan.json").read_text())["files"] == 5
    with pytest.raises(ValueError, match="outside every git checkout"):
        sf.main(["--root", str(REPO / "artifacts" / "sec")])
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(root=str(tmp_path / "root"), master="/somewhere")))
    with pytest.raises(ValueError, match="only the keys"):
        sf.main(["--config", str(config)])
    with pytest.raises(ValueError, match="--root"):
        sf.main([])


def test_build_through_the_command_line_reads_references_from_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", 1)
    root = _zips(tmp_path / "root")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(root=str(root), time_references=[str(_reference(tmp_path / "ref", AGREEING))])))
    assert sf.main(["--config", str(config), "--first-quarter", FIRST, "build"]) == 0
    assert sf.read_manifest(root)[0]["acceptance_check"]["status"] == "confirmed"
    assert sf.main(["--config", str(config), "--first-quarter", FIRST, "audit"]) == 0
    audit = json.loads((root / "audit" / "audit.json").read_text())
    assert audit["coverage_totals"]["quarters_without_xbrl_index"] == [] and audit["quarters_below_coverage_floor"] == []
    assert audit["coverage_totals"]["fsds_not_in_xbrl_index"] == 0 and audit["coverage_totals"]["fsds_filings"] == 6


def test_a_full_build_needs_every_index_and_an_audit_runs_without_one_on_a_format_check(tmp_path):
    root = _zips(tmp_path / "root", index=False)
    with pytest.raises(ValueError, match="xbrl.idx is not on disk"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)
    sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True)
    audit = sf.audit(root, format_check=True)
    assert audit["coverage_totals"]["quarters_without_xbrl_index"] == ["2025q3", "2025q4"]
    assert audit["coverage_totals"]["fsds_not_in_xbrl_index"] == 0
    assert (root / "audit" / "audit-format-check.json").is_file()


# --- the re-check's constructs: nothing returned depends on filings after the cut ---------------------------------

def test_files_read_do_not_depend_on_when_a_company_files(confirmed):
    """1003 files only in 2025q4 and 1019 never; both are in bucket 11. At 2025-09-01 every output is the same."""
    later = _load(confirmed, date(2025, 9, 1), ciks=("1003",), allow_uncovered=True)
    never = _load(confirmed, date(2025, 9, 1), ciks=("1019",), allow_uncovered=True)
    assert later.coverage.drop(columns="cik").equals(never.coverage.drop(columns="cik"))
    assert later.files_read == never.files_read == {
        "submissions.parquet": later.files_read["submissions.parquet"],
        "facts/2025q3/b11.parquet": later.files_read["facts/2025q3/b11.parquet"],
        "facts/2025q4/b11.parquet": later.files_read["facts/2025q4/b11.parquet"],
        "index_missing.parquet": later.files_read["index_missing.parquet"]}
    assert later.facts.empty and never.facts.empty
    for ciks in (("1003",), ("1019",)):
        with pytest.raises(ValueError) as error:
            _load(confirmed, date(2025, 9, 1), ciks=ciks)
        assert str(error.value).replace("1003", "N").replace("1019", "N") == (
            "1 requested company(ies) have no filing public by the cut (e.g. ['N']) and 0 are quarantined by then "
            "(e.g. []); no fact would look like no data. Pass allow_uncovered=True to get them listed in coverage instead")


def test_the_reader_exposes_only_cut_independent_attributes(confirmed):
    reader = sf.FundamentalsReader(confirmed, ciks=["1001", "1003"], tags=["Assets", "Revenues"])
    public = {name for name in vars(reader) if not name.startswith("_")}
    assert public == {"ciks", "tags", "manifest_sha256", "store_sha256", "definition_sha256", "definition",
                      "upper_bound", "first_quarter", "unchecked_quarters_accepted", "known_gaps_acknowledged",
                      "supplements_included"}
    assert not any(isinstance(getattr(reader, name), pd.DataFrame) for name in public)
    assert "quarantined" not in reader.definition and set(reader.files_read) >= {"facts/2025q4/b09.parquet"}


def test_a_listing_conflict_quarantine_starts_no_earlier_than_the_later_zip(tmp_path, monkeypatch):
    subs = [s if s["adsh"] != A2 else dict(s, form="10-K/A") for s in Q4_SUBS]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(subs, Q4_NUMS))
    assert sf.read_quarantine(root)["1001"]["effective_from_utc"] >= sf.zip_public_instant("2025q4").strftime(sf.STAMP)
    assert _load(root, date(2025, 9, 1), ciks=("1001",)).coverage.status.tolist() == ["visible"]


def test_a_format_check_build_writes_no_lasting_quarantine(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", 1)
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", _zip_bytes(Q3_SUBS, Q3_NUMS))
    late = {"1001": [(A1, "2025-08-05T20:07:00.000Z")], "1002": AGREEING["1002"]}
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True,
                        time_references=[_reference(tmp_path / "ref", late)])
    assert sf.read_quarantine(root) == {} and not (root / sf.QUARANTINE_FILE).exists()
    assert set(manifest["quarantine_not_recorded"]) == {"1001"}


def test_a_refuted_build_writes_no_lasting_quarantine(tmp_path, monkeypatch):
    """A clock reading wrong for everything (the field two hours early) refutes the store; nothing is quarantined."""
    early = {"1001": [(A1, "2025-08-05T22:05:00.000Z"), (A2, "2025-08-21T00:00:30.000Z")],
             "1002": [(B1, "2025-08-08T15:00:00.000Z")]}
    root = _build(tmp_path, monkeypatch, refs=early)
    manifest = sf.read_manifest(root)[0]
    assert manifest["acceptance_check"]["status"] == "refuted" and sf.read_quarantine(root) == {}
    assert set(manifest["quarantine_not_recorded"]) == {"1001", "1002"}


def test_before_its_evidence_a_quarantined_company_is_read_at_the_fsds_time(tmp_path, monkeypatch):
    """The stated residual of the quarantine rule: A3 (2025q4) was early, so 1001 is quarantined from A3's corrected
    public instant; at 2025-10-01 its uncompared A1 is still read at the stored reading."""
    monkeypatch.setattr(sf, "MAX_EARLIER_SHARE", 1.0)
    monkeypatch.setattr(sf, "ACCEPTANCE_CONFIRM_SHARE", 0.0)
    refs = {"1001": [(A3, "2025-11-04T21:05:00.000Z")], "1002": AGREEING["1002"]}
    root = _build(tmp_path, monkeypatch, refs=refs)
    assert sf.read_quarantine(root)["1001"]["effective_from_utc"] == "2025-11-04T21:05:00+00:00"
    before = _load(root, date(2025, 10, 1))
    assert before.coverage.status.tolist() == ["visible"] and _fact(before, "Revenues", "2025-06-30").first_adsh == A1
    after = _load(root, date(2025, 11, 5), allow_uncovered=True)
    assert after.coverage.status.tolist() == ["quarantined"] and after.facts.empty


def _fingerprint_with(monkeypatch, changed_day, minute):
    """The pin before and after a change at one minute of one day; the grid is cut to 2020 to keep the test fast (the
    pin's code path is the same)."""
    original = sf.public_instant
    monkeypatch.setattr(sf, "RULE_GRID", (date(2020, 1, 1), date(2020, 12, 31)))
    sf.rule_fingerprint.cache_clear()

    def changed(accepted):
        local = accepted.astimezone(NEW_YORK)
        if local.date() == changed_day and (local.hour, local.minute) == divmod(minute, 60):
            return accepted + pd.Timedelta(days=1)
        return original(accepted)

    base = sf.rule_fingerprint()
    sf.rule_fingerprint.cache_clear()
    monkeypatch.setattr(sf, "public_instant", changed)
    try:
        return base, sf.rule_fingerprint()
    finally:
        sf.rule_fingerprint.cache_clear()
        monkeypatch.setattr(sf, "public_instant", original)


def test_the_behaviour_pin_sees_every_minute_of_special_days_but_not_of_ordinary_ones(monkeypatch):
    base, holiday = _fingerprint_with(monkeypatch, date(2020, 7, 3), 12 * 60 + 7)  # observed Independence Day
    assert holiday != base
    base, ordinary = _fingerprint_with(monkeypatch, date(2020, 3, 10), 12 * 60 + 7)  # the stated residual
    assert ordinary == base
    _, on_grid = _fingerprint_with(monkeypatch, date(2020, 3, 10), 12 * 60 + 15)
    assert on_grid != base


def test_the_behaviour_pin_catches_a_cutoff_change(monkeypatch):
    monkeypatch.setattr(sf, "RULE_GRID", (date(2020, 1, 1), date(2020, 12, 31)))
    sf.rule_fingerprint.cache_clear()
    base = sf.rule_fingerprint()
    sf.rule_fingerprint.cache_clear()
    monkeypatch.setattr(sf.trial, "DISSEMINATION_CUTOFF", clock(17, 31))
    try:
        assert sf.rule_fingerprint() != base
    finally:
        sf.rule_fingerprint.cache_clear()


# --- num.txt rows whose quoted segments value holds tabs (seen in a real 2025 zip) ---------------------------------

def _num_line(fields):
    return "\t".join(fields) + "\n"


QUOTED = [A1, "Assets", "us-gaap/2024", "20250630", "0", "USD", '"LegalEntity=X;Plan=Synthetic', 'Holdings, Example;"',
          "", "880984.0000", ""]  # 11 fields: the segments value holds one tab


def test_a_dimensional_row_whose_quoted_segments_hold_a_tab_is_dropped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MAX_QUOTED_TAB_SHARE", 1.0)
    text = _tsv(sf.NUM_COLUMNS, Q3_NUMS) + _num_line(QUOTED) + _num_line(QUOTED[:6] + ['"A=1', "B=2", 'C=3"'] + QUOTED[8:])
    manifest = sf.build(_zips(tmp_path / "root", q3=_bad_text_zip("num.txt", text)), bound=BOUND, first_quarter=FIRST)
    q3 = manifest["counts"]["2025q3"]
    assert q3["num_rows_quoted_segments_with_tabs"] == 2 and q3["facts_dimensional"] == 3 and q3["facts_kept"] == 8
    assert sf.rejoin_quoted_segments(QUOTED, 6, 10)[6] == '"LegalEntity=X;Plan=Synthetic\tHoldings, Example;"'


def test_too_many_quoted_tab_rows_stop_the_build(tmp_path):
    text = _tsv(sf.NUM_COLUMNS, Q3_NUMS) + _num_line(QUOTED)  # 1 row in 12 is far above the cap
    with pytest.raises(ValueError, match="quoted segments value with tabs"):
        sf.build(_zips(tmp_path / "root", q3=_bad_text_zip("num.txt", text)), bound=BOUND, first_quarter=FIRST)


@pytest.mark.parametrize("fields", [
    QUOTED[:6] + ["LegalEntity=X;Plan=Synthetic", 'Holdings;"'] + QUOTED[8:],  # segments not opened by a quote
    QUOTED[:6] + ['"LegalEntity=X', "Plan", 'Holdings;"'] + QUOTED[8:10],  # the quote closes one field too late
    QUOTED[:6] + ['"LegalEntity=X;"', "Holdings"] + QUOTED[8:],  # the quote closes before the extra field
    [A1, "Assets", "us-gaap/2024", "20250630", "0", "USD", "", "", '"1', '2"', ""],  # a quote in a kept field
    [A1, "Assets", "us-gaap/2024", "20250630", "0", "USD", "", "", "1", "", "", ""],  # a plain extra field
])
def test_any_other_row_of_the_wrong_width_still_stops_the_build(tmp_path, monkeypatch, fields):
    monkeypatch.setattr(sf, "MAX_QUOTED_TAB_SHARE", 1.0)
    text = _tsv(sf.NUM_COLUMNS, Q3_NUMS) + _num_line(fields)
    with pytest.raises(ValueError, match="line 13: 1[12] fields"):
        sf.build(_zips(tmp_path / "root", q3=_bad_text_zip("num.txt", text)), bound=BOUND, first_quarter=FIRST)


# --- diagnosing one zip ---------------------------------------------------------------------------------------------

def test_a_format_check_can_be_limited_to_named_quarters(tmp_path):
    root = _zips(tmp_path / "root")
    with pytest.raises(ValueError, match="format check"):
        sf.build(root, bound=BOUND, first_quarter=FIRST, only_quarters=["2025q4"])
    with pytest.raises(ValueError, match="outside the window"):
        sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True, only_quarters=["2024q4"])
    assert sf.main(["--root", str(root), "--first-quarter", FIRST, "build", "--format-check", "--only-quarter",
                    "2025q4"]) == 0
    manifest = sf.read_manifest(root, format_check=True)[0]
    assert manifest["quarters_built"] == ["2025q4"] and manifest["quarters_missing"] == ["2025q3"]


def test_a_malformed_row_names_its_failing_fields_and_shape_without_identifiers(tmp_path):
    bad = _num(A1, "SomeCompanySpecificTag", "20250630", 0, "12.5", uom="")
    with pytest.raises(ValueError) as error:
        sf.build(_zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + [bad])), bound=BOUND, first_quarter=FIRST)
    message = str(error.value)
    assert "line 13: uom malformed" in message and "'value': '99.9'" in message and "'tag_length': 22" in message
    assert "SomeCompanySpecificTag" not in message and A1 not in message


def test_a_fact_with_a_duration_above_999_quarters_is_skipped_and_counted_never_repaired(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MAX_SKIPPED_FACT_SHARE", 1.0)
    odd = [_num(A1, "Assets", "29230630", 3603, "45491"), _num(A1, "Assets", "29230630", "0003604", "1")]
    manifest = sf.build(_zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + odd)), bound=BOUND, first_quarter=FIRST)
    q3 = manifest["counts"]["2025q3"]
    assert q3["facts_skipped_qtrs_over_999"] == 2 and q3["facts_kept"] == 8
    assert not (_facts_table(tmp_path / "root", "2025q3").to_pandas().ddate == date(2923, 6, 30)).any()


def test_too_many_facts_above_999_quarters_stop_the_build(tmp_path):
    odd = [_num(A1, "Assets", "29230630", 3603, "45491")]  # 1 in 12 rows, far above the cap
    with pytest.raises(ValueError, match="qtrs above 999"):
        sf.build(_zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + odd)), bound=BOUND, first_quarter=FIRST)


@pytest.mark.parametrize("qtrs", ["-1", "1.5", "x", "٣٦٠٣"])  # signs, fractions, letters and non-ASCII digits stop it
def test_a_qtrs_that_is_not_plain_digits_still_stops_the_build(tmp_path, monkeypatch, qtrs):
    monkeypatch.setattr(sf, "MAX_SKIPPED_FACT_SHARE", 1.0)
    with pytest.raises(ValueError, match="qtrs malformed"):
        sf.build(_zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + [_num(A1, "Assets", "20250630", qtrs, "1")])),
                 bound=BOUND, first_quarter=FIRST)


def test_a_fact_whose_period_ends_long_after_its_filing_is_skipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MAX_SKIPPED_FACT_SHARE", 1.0)
    far = [_num(A1, "Assets", "29230630", 0, "45491"), _num(A1, "Assets", "20260831", 0, "1")]  # 2923; 391 days on
    near = _num(A1, "Assets", "20260731", 0, "2")  # 360 days after acceptance: kept
    root = _zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + far + [near]))
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST)
    q3 = manifest["counts"]["2025q3"]
    assert q3["facts_skipped_period_end_after_acceptance"] == 2 and q3["facts_kept"] == 9
    assert sf.audit(root)["duplicates_and_restatements"]["facts_period_end_over_a_year_after_acceptance"] == 0
    side = pq.read_table(root / "audit" / "skipped_facts.parquet").to_pylist()
    assert [(r["reason"], r["ddate"], r["value"]) for r in side] == [
        ("period_end_after_acceptance", "29230630", "45491"), ("period_end_after_acceptance", "20260831", "1")]
    assert manifest["skipped_facts_rows"] == 2 and "audit/skipped_facts.parquet" not in manifest["outputs"]


def test_too_many_far_dated_facts_stop_the_build(tmp_path):
    far = _num(A1, "Assets", "29230630", 0, "45491")  # 1 in 12 rows
    with pytest.raises(ValueError, match="period end long after acceptance"):
        sf.build(_zips(tmp_path / "root", q3=_zip_bytes(Q3_SUBS, Q3_NUMS + [far])), bound=BOUND, first_quarter=FIRST)



def test_a_quarter_of_minute_rounded_stamps_is_confirmed_and_never_stored_early():
    """The real pattern: the field is the acceptance rounded to the nearest minute, half up, so the reference minus the
    reading spreads evenly over -30 s to +29 s; every such quarter is confirmed, and reading plus slack is never early."""
    frame = _frame(600)
    found = {a: datetime(2025, 8, 5, 20, 4, 30, tzinfo=UTC) + pd.Timedelta(seconds=i % 60)
             for i, a in enumerate(frame.adsh)}
    check, classes = sf.acceptance_check(frame, found)
    assert check["status"] == "confirmed" and set(classes.values()) == {"matches_minute_rounding"}
    assert check["quarters"]["2025q3"]["reference_minus_reading_seconds"] == [-30, 29]
    stored = sf.accepted_instant(datetime(2025, 8, 5, 16, 5))
    assert all(stored >= reference for reference in found.values())


# --- after the real data: format checks apart, known gaps, index coverage, audit evidence --------------------------

def test_a_format_check_never_replaces_the_readable_store(tmp_path, monkeypatch):
    root = _build(tmp_path, monkeypatch)
    pinned = sf.read_manifest(root)[0]["store_sha256"]
    before = {p: p.read_bytes() for p in (root / "store").rglob("*") if p.is_file()}
    sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True, only_quarters=["2025q3"])
    assert {p: p.read_bytes() for p in (root / "store").rglob("*") if p.is_file()} == before
    assert sf.read_manifest(root)[0]["store_sha256"] == pinned
    assert _load(root, date(2025, 12, 1)).store_sha256 == pinned
    assert sf.read_manifest(root, format_check=True)[0]["quarters_built"] == ["2025q3"]


def test_a_build_refuses_to_replace_a_manifest_of_the_other_kind(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST, format_check=True)
    (root / "store").mkdir()
    (root / "store" / "manifest.json").write_text((root / "store-format-check" / "manifest.json").read_text())
    with pytest.raises(ValueError, match="format-check manifest"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)


@pytest.mark.parametrize("fields", [
    [A1, "Assets", "us-gaap/2024", "20250630", "0", "USD", "", "", "5.0000", '"note', 'more"'],  # quoted footnote
    [A1, "Assets", "us-gaap/2024", "20250630", "0", "USD", '"A=1', 'Sub"', "", "5.0000", ""],  # closes in coreg
])
def test_the_rejoin_rule_at_its_edges(tmp_path, monkeypatch, fields):
    monkeypatch.setattr(sf, "MAX_QUOTED_TAB_SHARE", 1.0)
    root = _zips(tmp_path / "root", q3=_bad_text_zip("num.txt", _tsv(sf.NUM_COLUMNS, Q3_NUMS) + _num_line(fields)))
    if fields[6] == "":  # a non-dimensional fact: stops
        with pytest.raises(ValueError, match="fields"):
            sf.build(root, bound=BOUND, first_quarter=FIRST)
    else:  # rejoined and dropped as dimensional: the kept facts are unchanged
        assert sf.build(root, bound=BOUND, first_quarter=FIRST)["counts"]["2025q3"]["facts_kept"] == 8


def test_offsets_at_the_class_edges():
    base = datetime(2025, 8, 5, 20, 5, tzinfo=UTC)
    got = {s: sf.classify_acceptance("2025-08-05 16:05:00.0", base + pd.Timedelta(seconds=s))
           for s in (-31, -30, 29, 30, 60, 61)}
    assert got[-30] == got[29] == "matches_minute_rounding" and got[30] == got[60] == "reference_later_within_slack"
    assert got[61] == "reference_later_beyond_slack" and got[-31] == "reference_earlier"


GAP = dict(forms=["10-K", "10-Q"], affected_from="2025-07-01", missing="synthetic", effect="synthetic")
MISSING_10Q = ("1001", "10-Q", "2025-09-10", "0000001001-25-000088")  # in the index, in no zip


def _gap_store(tmp_path, monkeypatch, known=True):
    if known:
        monkeypatch.setitem(sf.KNOWN_GAPS, "2025q3", GAP)
    return _gap_build(tmp_path, monkeypatch, [MISSING_10Q, ("9999", "10-Q", "2025-08-12", "0000009999-25-000001")])


def _gap_build(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", 1)
    root = _zips(tmp_path / "root", extra3=extra)
    sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=[_reference(tmp_path / "ref", AGREEING)])
    return root


def test_a_new_low_coverage_quarter_stops_a_full_build_until_it_is_a_known_gap(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"\['2025q3'\].*KNOWN_GAPS"):
        _gap_store(tmp_path, monkeypatch, known=False)
    sf.build(tmp_path / "root", bound=BOUND, first_quarter=FIRST, format_check=True)  # a format check records it only
    assert sf.read_manifest(tmp_path / "root", format_check=True)[0]["quarters_below_coverage_floor"] == ["2025q3"]


def test_a_known_gap_must_be_acknowledged_and_is_returned_with_every_later_cut(tmp_path, monkeypatch):
    root = _gap_store(tmp_path, monkeypatch)
    manifest = sf.read_manifest(root)[0]
    assert manifest["quarters_below_coverage_floor"] == ["2025q3"] and manifest["outputs"]["index_missing.parquet"]["rows"] == 2
    assert manifest["known_gaps"]["2025q3"]["measured"]["10-Q"] == dict(found=2, entries=4, share=0.5)
    with pytest.raises(ValueError, match="acknowledge_known_gaps"):
        _load(root, date(2025, 12, 1))
    with pytest.raises(ValueError, match="acknowledge_known_gaps"):
        _load(root, date(2025, 12, 1), acknowledge_known_gaps=["2025q3", "2016q3"])
    read = _load(root, date(2025, 12, 1), acknowledge_known_gaps=["2025q3"])
    assert [g["quarter"] for g in read.known_gaps] == ["2025q3"] and read.known_gaps[0]["affected_from"] == "2025-07-01"
    assert set(read.known_gaps[0]) == {"quarter", "forms", "affected_from", "missing", "effect"}  # no measured figure
    reader = sf.FundamentalsReader(root, ciks=["1001"], tags=TAGS, acknowledge_known_gaps=["2025q3"])
    assert reader.known_gaps_acknowledged == ("2025q3",)


def test_missing_index_filings_are_counted_only_once_public_at_the_cut(tmp_path, monkeypatch):
    root = _gap_store(tmp_path, monkeypatch)
    options = dict(acknowledge_known_gaps=["2025q3"], allow_uncovered=True)
    cuts = {date(2025, 9, 10): (0, False), date(2025, 9, 11): (1, True), date(2025, 12, 1): (1, False)}
    for cut, (missing, stale) in cuts.items():  # filed 09-10: counted from midnight after; A3 (11-04) supersedes it
        row = _load(root, cut, ciks=("1001",), **options).coverage.iloc[0]
        assert (row.index_filings_missing, row.latest_may_be_stale) == (missing, stale), cut
    never = _load(root, date(2025, 8, 12), ciks=("9999",), **options).coverage.iloc[0]
    assert (never.status, never.index_filings_missing) == ("no_filing_visible", 0)  # filed 08-12: not yet at its start
    later = _load(root, date(2025, 8, 13), ciks=("9999",), **options).coverage.iloc[0]
    assert (later.status, later.index_filings_missing, later.latest_may_be_stale) == ("no_filing_visible", 1, True)


def test_the_acceptance_check_reports_forms_and_the_largest_margin_before_correction(confirmed):
    check = sf.read_manifest(confirmed)[0]["acceptance_check"]
    assert check["by_form"]["10-Q"] == dict(compared=3, filings=5) and check["by_form"]["10-Q/A"]["compared"] == 1
    assert check["quarters"]["2025q3"]["largest_reference_minus_stored_seconds"] == -60  # A1 and B1 exact: -60 s
    assert check["quarters"]["2025q4"]["largest_reference_minus_stored_seconds"] == -60


def test_the_audit_reports_the_qtrs_histogram_and_the_build_coverage(confirmed):
    result = sf.audit(confirmed)
    assert result["qtrs_histogram"] == {0: 6, 1: 6}
    assert result["quarters_below_coverage_floor"] == [] and result["index_coverage"]["2025q3"]["10-Q"]["share"] == 1.0


def test_unknown_quarter_names_are_refused_by_the_reader(confirmed):
    with pytest.raises(ValueError, match="does not hold"):
        _load(confirmed, date(2025, 12, 1), accept_unchecked_quarters=["2016q3"])


def test_the_rule_pin_covers_the_production_range():
    assert sf.RULE_GRID == (date(2013, 12, 1), date(2026, 1, 31))
    assert sf.RULE_GRID[0] < sf.window_start(sf.DEFAULT_FIRST_QUARTER).date() - pd.Timedelta(days=30)
    assert sf.RULE_GRID[1] >= sf.bound_end(sf.DEFAULT_UPPER_BOUND).date() + pd.Timedelta(days=30)



# --- the last re-check: no measured figure in results, a floor per known gap -----------------------------------------

def test_a_cut_inside_the_gap_quarter_gets_no_whole_quarter_figure(tmp_path, monkeypatch):
    root = _gap_store(tmp_path, monkeypatch)
    read = _load(root, date(2025, 7, 2), acknowledge_known_gaps=["2025q3"], allow_uncovered=True)
    assert read.known_gaps and "measured" not in read.known_gaps[0]
    assert "10-Q" not in json.dumps(read.known_gaps[0].get("measured"))  # nothing counts the 10-Q filed 09-10
    assert sf.read_manifest(root)[0]["known_gaps"]["2025q3"]["measured"]["10-Q"]["entries"] == 4  # kept for the audit


def test_a_known_gap_that_gets_worse_than_its_floor_stops_a_full_build(tmp_path, monkeypatch):
    monkeypatch.setitem(sf.KNOWN_GAPS, "2025q3", dict(GAP, minimum_share={"10-Q": 0.6}))  # measured share is 0.5
    with pytest.raises(ValueError, match="worse than their recorded floor"):
        _gap_build(tmp_path, monkeypatch, [MISSING_10Q, ("9999", "10-Q", "2025-08-12", "0000009999-25-000001")])
    sf.build(tmp_path / "root", bound=BOUND, first_quarter=FIRST, format_check=True)  # a format check records it only
    monkeypatch.setitem(sf.KNOWN_GAPS, "2025q3", dict(GAP, minimum_share={"10-Q": 0.5}))
    assert sf.build(tmp_path / "root", bound=BOUND, first_quarter=FIRST)["quarters_below_coverage_floor"] == ["2025q3"]


def test_a_plain_fact_dated_years_after_its_filing_is_skipped(tmp_path, monkeypatch):
    """A non-dimensional fact with a future period end, as a maturity table tagged with future contexts would be."""
    monkeypatch.setattr(sf, "MAX_SKIPPED_FACT_SHARE", 1.0)
    nums = Q4_NUMS + [_num(A3, "LongTermDebt", "20300930", 0, "500")]
    root = _build(tmp_path, monkeypatch, q4=_zip_bytes(Q4_SUBS, nums))
    assert sf.read_manifest(root)[0]["counts"]["2025q4"]["facts_skipped_period_end_after_acceptance"] == 1


def test_the_2016q3_gap_record_pins_floors_just_under_the_measured_coverage():
    gap = sf.KNOWN_GAPS["2016q3"]
    assert gap["minimum_share"] == {"10-K": 0.60, "10-Q": 0.90} and gap["affected_from"] == "2016-07-01"



# --- supplementary Notes source: plan and fetch ----------------------------------------------------------------------

NOTES_URL = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/2016q3_notes.zip"


def test_only_the_declared_notes_url_is_planned_and_allowed():
    assert [f.name for f in sf.planned_files("2016q3", "2016-09-30") if f.kind == "notes_supplement"] == [
        "notes/2016q3_notes.zip"]
    assert not [f for f in sf.planned_files("2016q4", "2016-12-31") if f.kind == "notes_supplement"]
    sf.check_url(NOTES_URL, "2016-09-30")
    for url in (NOTES_URL.replace("2016q3", "2016q4"), NOTES_URL.replace("2016q3", "2026q1"),
                NOTES_URL + "?x=1", NOTES_URL.replace("https", "http")):
        with pytest.raises(ValueError):
            sf.check_url(url, "2025-12-31")
    with pytest.raises(ValueError):
        sf.check_url(NOTES_URL, "2016-09-29")  # the quarter is not over by the bound


def _notes_zip(members=None, extra=None):
    names = members if members is not None else sf.NOTES_MEMBERS
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in list(names) + list(extra or ()):
            archive.writestr(name, "header\n")
    return buffer.getvalue()


def test_a_notes_body_must_hold_the_eight_tables(tmp_path):
    good = tmp_path / "good.zip"
    good.write_bytes(_notes_zip(extra=["readme.htm", "2016q3_notes-metadata.json"]))
    sf.check_body("notes_supplement", good)
    for body in (_notes_zip(members=sf.NOTES_MEMBERS[:-1]), _notes_zip(extra=["other.tsv"]), b"<html>"):
        bad = tmp_path / "bad.zip"
        bad.write_bytes(body)
        with pytest.raises(ValueError):
            sf.check_body("notes_supplement", bad)


def test_the_fetch_asks_the_notes_url_with_a_receipt_like_every_other_file(tmp_path):
    def body(url):
        return _notes_zip(extra=["readme.htm"]) if "notes" in url else _body(url)
    sec = FakeSEC(default=lambda url: (200, body(url)))
    sf.fetch(tmp_path / "root", _fetcher(sec), bound="2016-09-30", first_quarter="2016q3")
    assert [u for u, _ in sec.calls if "notes" in u] == [NOTES_URL]
    receipt = sf.read_receipts(tmp_path / "root" / "raw" / sf.RECEIVED_FILE)["notes/2016q3_notes.zip"]
    data = (tmp_path / "root" / "raw" / "notes" / "2016q3_notes.zip").read_bytes()
    assert receipt["sha256"] == hashlib.sha256(data).hexdigest() and receipt["url"] == NOTES_URL


# --- filling a known gap from a Notes zip --------------------------------------------------------------------------

M1 = "0000001001-25-000088"  # a 10-Q the quarter's index lists and no FSDS zip holds: filled from the Notes zip
X1 = "0000001009-25-000001"  # in the Notes zip but not missing from the store: never filled
NO_DIM = "0x00000000"
TEST_SUPPLEMENT = dict(quarter="2025q3", url="https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/"
                       "2025q3_notes.zip", name="notes/2025q3_notes.zip", source="synthetic", fills="synthetic",
                       why="synthetic")
FILL_GAP = dict(forms=["10-K", "10-Q"], affected_from="2025-07-01", missing="synthetic", effect="synthetic",
                minimum_share={"10-Q": 0.6}, supplement="2025q3_notes", minimum_share_filled={"10-Q": 0.98})


def _notes_num(adsh, tag, ddate, qtrs, value, dimh=NO_DIM, iprx="0", version="us-gaap/2024", uom="USD", coreg=""):
    return dict(adsh=adsh, tag=tag, version=version, ddate=ddate, qtrs=qtrs, uom=uom, dimh=dimh, iprx=iprx,
                value=value, coreg=coreg)


def _notes_bytes(subs, nums, pres, rens, num_columns=None):
    contents = {"sub.tsv": _tsv(sf.NOTES_SUB_COLUMNS, subs),
                "num.tsv": _tsv(num_columns or sf.NOTES_NUM_COLUMNS, nums),
                "pre.tsv": _tsv(sf.NOTES_PRE_COLUMNS, pres), "ren.tsv": _tsv(sf.NOTES_REN_COLUMNS, rens)}
    contents |= {member: _tsv(columns, []) for member, columns in sf.NOTES_OTHER_COLUMNS.items()}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in contents.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)
    return buffer.getvalue()


NOTES_SUBS = [dict(Q3_SUBS[2]),  # B1: in the FSDS zip too
              _sub(M1, "1001", "10-Q", "2025-08-28 10:00:00.0", "20250828", period="20250731", fp="Q3"),
              _sub(X1, "1009", "10-Q", "2025-08-15 10:00:00.0", "20250815")]
NOTES_NUMS = [_notes_num(B1, "Assets", "20250630", 0, "7"),
              _notes_num(B1, "Assets", "20250630", 0, "7.1", iprx="1"),  # a lower-precision duplicate: left out
              _notes_num(B1, "Assets", "20250630", 0, "3", dimh="0x7cda0000000000000000000000000000"),  # dimensional
              _notes_num(B1, "LeaseNoteDetail", "20250630", 0, "9"),  # shown only in a details report: left out
              _notes_num(M1, "Revenues", "20250630", 1, "100.9"), _notes_num(M1, "Inventory", "20250731", 0, "55"),
              _notes_num(M1, "Inventory", "20250731", 0, "55.2", iprx="1"),
              _notes_num(X1, "Assets", "20250630", 0, "11")]
NOTES_PRES = [dict(adsh=B1, report="2", line="1", stmt="BS", inpth="0", tag="Assets", version="us-gaap/2024"),
              dict(adsh=B1, report="9", line="1", stmt="", inpth="0", tag="LeaseNoteDetail", version="us-gaap/2024"),
              dict(adsh=M1, report="4", line="1", stmt="IS", inpth="0", tag="Revenues", version="us-gaap/2024"),
              dict(adsh=M1, report="2", line="3", stmt="BS", inpth="0", tag="Inventory", version="us-gaap/2024"),
              dict(adsh=X1, report="2", line="1", stmt="BS", inpth="0", tag="Assets", version="us-gaap/2024")]
NOTES_RENS = [dict(adsh=a, report=r, menucat=m) for a, r, m in ((B1, "2", "S"), (B1, "9", "D"), (M1, "2", "S"),
                                                                (M1, "4", "S"), (X1, "2", "S"))]


def _fill_root(tmp_path, monkeypatch, notes=None, with_notes=True, refs=None, gap=FILL_GAP):
    """The two test quarters with 2025q3 a known gap whose index lists M1, a supplement declared for it, and (unless
    ``with_notes`` is false) the Notes zip on disk with its receipt."""
    monkeypatch.setitem(sf.SUPPLEMENTS, "2025q3_notes", TEST_SUPPLEMENT)
    monkeypatch.setitem(sf.KNOWN_GAPS, "2025q3", gap)
    monkeypatch.setattr(sf, "MIN_FILL_OVERLAP_FACTS", 1)
    monkeypatch.setattr(sf, "MIN_FILL_SLICE_FACTS", 1)
    monkeypatch.setattr(sf, "MIN_COMPARISONS_PER_QUARTER", 1)
    root = _zips(tmp_path / "root", extra3=[("1001", "10-Q", "2025-08-28", M1)])
    if with_notes:
        _put(root, "notes/2025q3_notes.zip", notes if notes is not None else _notes_bytes(
            NOTES_SUBS, NOTES_NUMS, NOTES_PRES, NOTES_RENS))
    references = [_reference(tmp_path / "ref", refs)] if refs else []
    sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=references)
    return root


FILL = dict(include_supplements=["2025q3_notes"], tags=TAGS | {"Inventory"})
UNFILLED = dict(acknowledge_known_gaps=["2025q3"], accept_unchecked_quarters=BOTH)


def test_without_the_notes_file_the_gap_is_reported_exactly_as_before(tmp_path, monkeypatch):
    root = _fill_root(tmp_path, monkeypatch, with_notes=False)
    manifest = sf.read_manifest(root)[0]
    assert manifest["supplements_applied"] == {} and manifest["known_gaps"]["2025q3"]["filled"] is None
    assert manifest["quarters_below_coverage_floor"] == ["2025q3"]
    with pytest.raises(ValueError, match="acknowledge_known_gaps"):
        _load(root, date(2025, 9, 11), accept_unchecked_quarters=BOTH)
    with pytest.raises(ValueError, match="does not hold"):
        _load(root, date(2025, 9, 11), include_supplements=["2025q3_notes"], **UNFILLED)
    row = _load(root, date(2025, 8, 29), **UNFILLED).coverage.iloc[0]
    assert (row.index_filings_missing, row.latest_may_be_stale) == (1, True)


def test_the_fill_takes_only_missing_index_filings_and_measures_the_selection_on_the_overlap(tmp_path, monkeypatch):
    root = _fill_root(tmp_path, monkeypatch)
    manifest = sf.read_manifest(root)[0]
    applied = manifest["supplements_applied"]["2025q3_notes"]
    assert applied["filings_filled"] == 1 and applied["facts_filled"] == 2 and applied["candidates"] == 1
    equivalence = applied["equivalence"]
    assert {k: equivalence[k] for k in ("overlap_filings", "store_facts", "reproduced", "store_only", "notes_only",
                                        "value_differs", "within_tolerance")} == dict(
        overlap_filings=1, store_facts=1, reproduced=1, store_only=0, notes_only=0, value_differs=0,
        within_tolerance=True)
    assert equivalence["slices"] == {name: dict(store_facts=1, reproduced=1, value_differs=0, verdict="pass")
                                     for name in ("form:10-Q", "month:2025-08")}
    assert equivalence["mismatch_classes"] == []
    assert set(manifest["headers_seen"]["2025q3_notes"]) >= {"sub.tsv", "num.tsv", "pre.tsv", "ren.tsv", "txt.tsv"}
    assert applied["overlap_fields_differing"] == {}
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.source_kind[M1] == "2025q3_notes" and subs.source_kind[B1] == "fsds" and X1 not in subs.index
    assert list(subs.index).count(B1) == 1  # in both sets: kept once, from the FSDS
    assert manifest["index_coverage"]["2025q3"]["10-Q"]["share"] < 0.98  # the FSDS alone
    assert manifest["index_coverage_filled"]["2025q3"]["10-Q"]["share"] == 1.0
    assert manifest["known_gaps"]["2025q3"]["filled"]["remaining_missing"] == 0
    missing = pq.read_table(root / "store" / "index_missing.parquet").to_pylist()
    assert [(r["accession"], r["filled_by"]) for r in missing] == [(M1, "2025q3_notes")]


def test_the_reader_leaves_the_fill_out_unless_named_and_then_dates_it_like_any_filing(tmp_path, monkeypatch):
    root = _fill_root(tmp_path, monkeypatch)
    plain = _load(root, date(2025, 8, 29), tags=TAGS | {"Inventory"}, **UNFILLED)  # default: as if no fill
    assert plain.supplements_included == () and plain.coverage.iloc[0].index_filings_missing == 1
    assert _fact(plain, "Revenues", "2025-06-30").latest_adsh == A2
    assert plain.facts[plain.facts.tag == "Inventory"].empty and plain.known_gaps[0]["quarter"] == "2025q3"
    with pytest.raises(ValueError, match="acknowledge_known_gaps"):  # fully filled and included: no gap remains
        _load(root, date(2025, 8, 29), acknowledge_known_gaps=["2025q3"], accept_unchecked_quarters=BOTH, **FILL)
    options = dict(accept_unchecked_quarters=["2025q3", "2025q4", "2025q3_notes"], **FILL)
    before = _load(root, date(2025, 8, 28), **options)  # M1 was accepted at 10:00 on 08-28: not public at midnight
    assert _fact(before, "Revenues", "2025-06-30").latest_adsh == A2 and before.facts[before.facts.tag == "Inventory"].empty
    after = _load(root, date(2025, 8, 29), **options)
    revenue = _fact(after, "Revenues", "2025-06-30")
    assert (revenue.latest_adsh, revenue.latest_value, revenue.latest_source) == (M1, 100.9, "2025q3_notes")
    assert (revenue.first_adsh, revenue.first_source, revenue.filings_reporting) == (A1, "fsds", 3)
    inventory = _fact(after, "Inventory", "2025-07-31", qtrs=0)
    assert (inventory.first_adsh, inventory.first_value, inventory.first_source) == (M1, 55, "2025q3_notes")
    assert after.supplements_included == ("2025q3_notes",) and after.known_gaps == ()
    assert after.coverage.iloc[0].index_filings_missing == 0
    assert "facts/2025q3_notes/b09.parquet" in after.files_read and "facts/2025q3_notes/b09.parquet" not in plain.files_read
    late = _load(root, date(2025, 12, 1), **options)  # A3 (11-04) restates it later, as for any filing
    assert _fact(late, "Revenues", "2025-06-30").latest_adsh == A3
    assert _fact(late, "Inventory", "2025-07-31", qtrs=0).first_adsh == M1  # still the first to report it


def test_the_acceptance_check_covers_filled_filings(tmp_path, monkeypatch):
    refs = {"1001": AGREEING["1001"] + [(M1, "2025-08-28T14:00:10.000Z")], "1002": AGREEING["1002"]}
    root = _fill_root(tmp_path, monkeypatch, refs=refs)
    check = sf.read_manifest(root)[0]["acceptance_check"]
    assert check["quarters"]["2025q3_notes"]["compared"] == 1 and check["quarters"]["2025q3_notes"]["status"] == "confirmed"
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.accepted_basis[M1] == "fsds_checked" and subs.public_utc[M1] == pd.Timestamp("2025-08-28T14:01:00Z")


@pytest.mark.parametrize(("change", "message"), [
    (dict(nums=[_notes_num(B1, "Assets", "20250630", 0, "8")] + NOTES_NUMS[1:]), "within tolerance"),  # a value differs
    (dict(nums=NOTES_NUMS + [_notes_num(B1, "Liabilities", "20250630", 0, "4")],
          pres=NOTES_PRES + [dict(adsh=B1, report="2", line="2", stmt="BS", inpth="0", tag="Liabilities",
                                  version="us-gaap/2024")]), "within tolerance"),  # an extra fact the FSDS lacks
    (dict(num_columns=sf.NOTES_NUM_COLUMNS[:-1]), "header"),
])
def test_a_notes_file_that_does_not_reproduce_the_fsds_is_refused(tmp_path, monkeypatch, change, message):
    notes = _notes_bytes(NOTES_SUBS, change.get("nums", NOTES_NUMS), change.get("pres", NOTES_PRES), NOTES_RENS,
                         num_columns=change.get("num_columns"))
    with pytest.raises(ValueError, match=message):
        _fill_root(tmp_path, monkeypatch, notes=notes)


def test_a_filled_gap_is_held_to_its_filled_floor(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="worse than their recorded floor"):
        _fill_root(tmp_path, monkeypatch, gap=dict(FILL_GAP, minimum_share_filled={"10-Q": 1.01}))



# --- the fill review: slices, mismatch classes, the stated choice ----------------------------------------------------

def test_a_slice_the_fill_feeds_without_enough_overlap_refuses_the_fill(tmp_path, monkeypatch):
    september = [dict(n, adsh=M1) for n in NOTES_SUBS if n["adsh"] == M1]
    subs = [n for n in NOTES_SUBS if n["adsh"] != M1] + [dict(september[0], accepted="2025-09-10 10:00:00.0",
                                                               filed="20250910")]
    with pytest.raises(ValueError, match="within tolerance") as error:
        _fill_root(tmp_path, monkeypatch, notes=_notes_bytes(subs, NOTES_NUMS, NOTES_PRES, NOTES_RENS))
    assert "'month:2025-09': {'verdict': 'too_small'}" in str(error.value)
    assert sf._slice_verdict(Counter(store_facts=0), True) == "too_small"
    assert sf._slice_verdict(Counter(store_facts=0), False) == "too_small_no_candidates"
    assert sf._slice_verdict(Counter(store_facts=5000, store_only=6), True) == "fail"
    assert sf._slice_verdict(Counter(store_facts=5000, store_only=5), True) == "pass"


def test_one_sided_facts_are_classified_without_identifiers(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MAX_FILL_KEY_MISMATCH_SHARE", 10.0)  # let the build through to read the classes
    nums = NOTES_NUMS + [_notes_num(B1, "Liabilities", "20250630", 0, "4")]
    pres = NOTES_PRES + [dict(adsh=B1, report="2", line="2", stmt="BS", inpth="0", tag="Liabilities",
                              version="us-gaap/2024")]
    root = _fill_root(tmp_path, monkeypatch, notes=_notes_bytes(NOTES_SUBS, nums, pres, NOTES_RENS))
    classes = sf.read_manifest(root)[0]["supplements_applied"]["2025q3_notes"]["equivalence"]["mismatch_classes"]
    assert classes == [dict(side="notes_only", statements="BS", taxonomy="us-gaap", qtrs=0, custom=False, facts=1)]
    assert B1 not in json.dumps(classes) and "Liabilities" not in json.dumps(classes)


def test_a_store_with_a_fill_names_both_choices(tmp_path, monkeypatch):
    root = _fill_root(tmp_path, monkeypatch)
    with pytest.raises(ValueError) as error:
        _load(root, date(2025, 8, 29), accept_unchecked_quarters=BOTH)
    assert "acknowledge_known_gaps" in str(error.value) and "include_supplements=['2025q3_notes']" in str(error.value)


def test_a_partial_fill_still_needs_the_gap_acknowledged(tmp_path, monkeypatch):
    notes = _notes_bytes([n for n in NOTES_SUBS if n["adsh"] != M1], [n for n in NOTES_NUMS if n["adsh"] != M1],
                         NOTES_PRES, NOTES_RENS)
    root = _fill_root(tmp_path, monkeypatch, notes=notes, gap=dict(FILL_GAP, minimum_share_filled={"10-Q": 0.1}))
    assert sf.read_manifest(root)[0]["known_gaps"]["2025q3"]["filled"]["remaining_missing"] == 1
    options = dict(accept_unchecked_quarters=["2025q3", "2025q4", "2025q3_notes"], **FILL)
    with pytest.raises(ValueError, match="acknowledge_known_gaps"):
        _load(root, date(2025, 8, 29), **options)
    read = _load(root, date(2025, 8, 29), acknowledge_known_gaps=["2025q3"], **options)
    assert read.coverage.iloc[0].index_filings_missing == 1 and read.known_gaps[0].get("filled_by") == "2025q3_notes"
