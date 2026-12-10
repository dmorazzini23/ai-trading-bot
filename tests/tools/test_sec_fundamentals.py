"""SEC fundamentals store: synthetic FSDS zips and index files built here, a fake SEC client, no network, no real data."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import socket
import tracemalloc
import zipfile
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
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
B1, B2 = "0000001002-25-000001", "0000001002-25-000002"
C1, C2 = "0000001003-25-000001", "0000001003-25-000002"
TAGS = {"Revenues", "Liabilities", "MyMetric", "Assets"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket connection in this module is a failure."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# --- synthetic files ------------------------------------------------------------------------------------------------

def _tsv(columns, rows):
    return "\n".join(["\t".join(columns)] + ["\t".join(str(row.get(c, "")) for c in columns) for row in rows]) + "\n"


def _sub(adsh, cik, form, accepted, filed, period="20250630", fy="2025", fp="Q2", **other):
    return dict(adsh=adsh, cik=cik, name="Synthetic Co", sic="1234", form=form, period=period, fy=fy, fp=fp,
                filed=filed, accepted=accepted, prevrpt="0", **other)


def _num(adsh, tag, ddate, qtrs, value, uom="USD", version="us-gaap/2024", segments="", coreg=""):
    return dict(adsh=adsh, tag=tag, version=version, ddate=ddate, qtrs=qtrs, uom=uom, segments=segments, coreg=coreg,
                value=value, footnote="")


def _zip_bytes(subs, nums, *, sub_columns=sf.SUB_COLUMNS, num_columns=sf.NUM_COLUMNS, drop=(), extra=None):
    contents = {"sub.txt": _tsv(sub_columns, subs), "num.txt": _tsv(num_columns, nums),
                "tag.txt": _tsv(sf.TAG_COLUMNS, []), "pre.txt": _tsv(sf.PRE_COLUMNS, [])}
    contents = {k: v for k, v in contents.items() if k not in drop} | (extra or {})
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


def _zips(root: Path, q3=None, q4=None) -> Path:
    _put(root, "fsds/2025q3.zip", q3 if q3 is not None else _zip_bytes(Q3_SUBS, Q3_NUMS))
    _put(root, "fsds/2025q4.zip", q4 if q4 is not None else _zip_bytes(Q4_SUBS, Q4_NUMS))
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


AGREEING = {"1001": [(A1, "2025-08-05T20:05:00.000Z"), (A2, "2025-08-20T22:00:30.000Z"),
                     (A3, "2025-11-04T21:00:00.000Z")],
            "1002": [(B1, "2025-08-08T13:00:00.000Z")]}


@pytest.fixture
def confirmed(monkeypatch, tmp_path):
    """A built store whose acceptance reading was confirmed by a reference store (minimum lowered to 3)."""
    monkeypatch.setattr(sf, "MIN_ACCEPTANCE_COMPARISONS", 3)
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=[_reference(tmp_path / "ref", AGREEING)])
    return root


def _load(root, as_of, ciks=("1001",), tags=TAGS, **options):
    return sf.load_fundamentals(as_of, root=root, ciks=list(ciks), tags=tags, **options)


def _fact(read, tag, ddate, qtrs=1, cik="1001"):
    frame = read.facts
    row = frame[(frame.cik == cik) & (frame.tag == tag) & (frame.ddate == date.fromisoformat(ddate))
                & (frame.qtrs == qtrs)]
    assert len(row) == 1, row
    return row.iloc[0]


def _ny(*parts):
    return datetime(*parts, tzinfo=NEW_YORK)


# --- window and URLs ------------------------------------------------------------------------------------------------

def test_the_upper_bound_must_precede_2026_and_the_holdout():
    assert sf.check_upper_bound("2025-12-31") == "2025-12-31"
    for bad in ("2026-01-01", HOLDOUT[0], "2025-12-31T00:00", "2025-1-31", "2014-03-30"):
        with pytest.raises(ValueError):
            sf.check_upper_bound(bad)
    assert sf.window_quarters("2025q1", "2025-11-30") == ["2025q1", "2025q2", "2025q3"]  # q4 not over by the bound
    with pytest.raises(ValueError):
        sf.parse_quarter("2008q4")


def test_the_default_plan_lists_144_files_on_one_host_and_nothing_after_2025(tmp_path):
    result = sf.plan(tmp_path / "root")
    assert result["files"] == 144 and result["files_by_kind"] == dict(fsds=48, form_index=48, xbrl_index=48)
    assert result["hosts"] == ["www.sec.gov"] and result["network_used"] is False
    assert result["quarters"][0] == "2014q1" and result["latest_quarter"] == "2025q4"
    urls = [row["url"] for row in result["planned"]]
    assert all("2026" not in url for url in urls) and len(set(urls)) == 144
    assert "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip" in urls
    assert "https://www.sec.gov/Archives/edgar/full-index/2025/QTR4/form.idx" in urls
    assert "https://www.sec.gov/Archives/edgar/full-index/2025/QTR4/xbrl.idx" in urls
    assert result["statuses"] == {"missing": 144} and result["requests_to_fetch"] == 144
    assert result["size_figures_from_scoping_report_mb"]["fsds_2014q1_to_2025q4_total"] == 4347.5
    assert json.loads((tmp_path / "root" / "plan" / "plan.json").read_text())["files"] == 144


def test_the_plan_reports_what_is_on_disk(tmp_path):
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", b"zip bytes")
    (root / "raw" / "full-index" / "2025" / "QTR3").mkdir(parents=True)
    (root / "raw" / "full-index" / "2025" / "QTR3" / "xbrl.idx").write_text("no receipt")
    result = sf.plan(root, first_quarter=FIRST)
    assert result["statuses"] == {"missing": 4, "on_disk": 1, "on_disk_without_receipt": 1}


@pytest.mark.parametrize("url", [
    "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2026q1.zip",
    "https://www.sec.gov/Archives/edgar/full-index/2026/QTR3/xbrl.idx",
    "http://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip",
    "https://data.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip",
    "https://www.sec.gov/files/dera/data/financial-statement-data-sets/2014q1.zip?x=1",
    "https://www.sec.gov/Archives/edgar/full-index/2014/QTR1/master.idx",
    "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/2014q1_notes.zip",
])
def test_check_url_refuses_anything_but_the_two_shapes_before_2026(url):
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


def _body(url):
    if url.endswith(".zip"):
        return _zip_bytes(Q3_SUBS, Q3_NUMS)
    return b"Description:           XBRL Index of EDGAR Dissemination Feed\n"


def _fetcher(transport, clock=None, **options):
    clock = clock or Clock()
    return sf.Fetcher(transport, AGENT, clock=clock, sleep=clock.sleep, **options)


def test_fetch_writes_every_planned_file_with_its_receipt_and_resumes(tmp_path):
    clock = Clock()
    sec = FakeSEC(default=lambda url: (200, _body(url)), clock=clock)
    summary = sf.fetch(tmp_path / "root", _fetcher(sec, clock), bound=BOUND, first_quarter=FIRST)
    assert summary["fetched"] == 6 and summary["requests"] == 6 and summary["not_found"] == []
    assert all(headers == {"User-Agent": AGENT} for _, headers in sec.calls)
    assert {urlsplit_host(u) for u, _ in sec.calls} == {"www.sec.gov"}
    assert all(b - a >= 0.5 - 1e-9 for a, b in zip(sec.times, sec.times[1:]))  # 2 per second at most
    receipts = sf.read_receipts(tmp_path / "root" / "raw" / sf.RECEIVED_FILE)
    for name, receipt in receipts.items():
        data = (tmp_path / "root" / "raw" / name).read_bytes()
        assert receipt["sha256"] == hashlib.sha256(data).hexdigest() and receipt["bytes"] == len(data)
        assert receipt["upper_bound"] == BOUND
    assert not list((tmp_path / "root" / "raw" / "tmp").iterdir())
    again = FakeSEC(default=lambda url: (200, _body(url)))
    assert sf.fetch(tmp_path / "root", _fetcher(again), bound=BOUND, first_quarter=FIRST)["already_on_disk"] == 6
    assert again.calls == []


def urlsplit_host(url):
    from urllib.parse import urlsplit
    return urlsplit(url).hostname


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
    assert summary["fetched"] == 6 and summary["status_503"] == 1 and summary["connection_errors"] == 1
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
                                  _zip_bytes(Q3_SUBS, Q3_NUMS, extra={"other.txt": "x"})])
def test_a_body_that_is_not_the_four_tables_is_refused_without_a_receipt(tmp_path, body):
    sec = FakeSEC(default=lambda url: (200, body if url.endswith(".zip") else _body(url)))
    with pytest.raises(FetchRefused):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)
    assert not (tmp_path / "root" / "raw" / sf.RECEIVED_FILE).exists()


def test_an_index_that_is_an_html_page_is_refused(tmp_path):
    sec = FakeSEC(default=lambda url: (200, _body(url) if url.endswith(".zip") else b"<!DOCTYPE html>"))
    with pytest.raises(FetchRefused, match="HTML"):
        sf.fetch(tmp_path / "root", _fetcher(sec), bound=BOUND, first_quarter=FIRST)


def test_a_404_is_recorded_and_the_command_exits_1(tmp_path):
    missing = "https://www.sec.gov/Archives/edgar/full-index/2025/QTR4/form.idx"
    sec = FakeSEC({missing: [(404, b"")]}, default=lambda url: (200, _body(url)))
    agent = tmp_path / "agent.txt"
    agent.write_text(AGENT + "\n")
    code = sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST, "fetch", "--user-agent-file",
                    str(agent)], transport=sec)
    assert code == 1
    summary = json.loads((tmp_path / "root" / "raw" / "fetch_summary.json").read_text())
    assert summary["not_found"] == ["full-index/2025/QTR4/form.idx"] and summary["fetched"] == 5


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
    with sf._exclusive(root / "raw" / sf.FETCH_LOCK, "test"):
        with pytest.raises(ValueError, match="holds"):
            sf.fetch(root, _fetcher(FakeSEC()), bound=BOUND, first_quarter=FIRST)


def test_the_urllib_transport_bypasses_proxies_and_refuses_redirects(monkeypatch):
    seen = {}

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Length": "4", "ETag": "e"}

        def geturl(self):
            return "https://www.sec.gov/x"

    class Opener:
        def open(self, request, timeout):
            seen.update(url=request.full_url, agent=request.get_header("User-agent"), timeout=timeout)
            return Response(b"data")

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return Opener()

    monkeypatch.setattr(sf.urllib.request, "build_opener", build_opener)
    with sf.urllib_transport("https://www.sec.gov/x", {"User-Agent": AGENT}) as reply:
        assert b"".join(reply.chunks) == b"data" and reply.headers["etag"] == "e" and reply.status == 200
    proxy, redirects = seen["handlers"]
    assert isinstance(proxy, sf.urllib.request.ProxyHandler) and proxy.proxies == {}
    assert redirects is sf.RefuseRedirects and seen["agent"] == AGENT


# --- build ----------------------------------------------------------------------------------------------------------

def test_build_keeps_consolidated_facts_and_counts_what_it_drops(tmp_path):
    root = _zips(tmp_path / "root")
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST)
    q3, q4 = manifest["counts"]["2025q3"], manifest["counts"]["2025q4"]
    assert q3["num_rows"] == 11 and q3["facts_kept"] == 8
    assert q3["facts_dimensional"] == q3["facts_coregistrant"] == q3["facts_value_empty"] == 1
    assert q4["submissions_in_earlier_file"] == 1 and q4["facts_in_earlier_file"] == 1
    assert q4["submissions_after_bound"] == 1 and q4["facts_after_bound"] == 1 and q4["facts_kept"] == 4
    facts = pq.read_table(root / "store" / "facts" / "2025q3.parquet")
    assert facts.schema.names == sf.FACT_SCHEMA.names
    frame = facts.to_pandas()
    custom = frame[frame.tag == "MyMetric"].iloc[0]
    assert bool(custom.custom) and not frame[frame.tag != "MyMetric"].custom.any()
    assert str(frame[frame.tag == "Revenues"].value.iloc[0]) == "100.5000"
    assert set(frame.source_file) == {"2025q3.zip"} and frame.source_line.min() == 2
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas()
    assert set(subs.adsh) == {A1, A2, B1, A3, B2, C2}  # C1 accepted after 17:30 on the bound day: public in 2026
    assert subs[subs.adsh == A2].source_file.iloc[0] == "2025q3.zip"
    for leaky in ("prevrpt", "name", "sic", "former", "changed", "countryba"):
        assert leaky not in subs.columns and leaky not in frame.columns
    assert manifest["acceptance_check"]["status"] == "unchecked" and manifest["companies"] == 3


def test_acceptance_is_read_as_new_york_time_made_later_never_earlier(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas().set_index("adsh")
    assert subs.accepted_utc[A1] == pd.Timestamp("2025-08-05T20:06:00Z")  # 16:05 EDT + 60 s
    assert subs.public_utc[A1] == subs.accepted_utc[A1]
    assert subs.public_utc[A2] == pd.Timestamp("2025-08-21T10:00:00Z")  # 18:00: 06:00 New York the next day
    assert subs.accepted_utc[A3] == pd.Timestamp("2025-11-04T21:01:00Z")  # 16:00 EST + 60 s


@pytest.mark.parametrize(("wall", "instant"), [
    (datetime(2025, 11, 2, 1, 30), datetime(2025, 11, 2, 6, 31, tzinfo=UTC)),  # the repeated hour: the second
    (datetime(2025, 3, 9, 2, 30), datetime(2025, 3, 9, 7, 31, tzinfo=UTC)),  # the skipped hour: standard time
    (datetime(2025, 7, 1, 12, 0), datetime(2025, 7, 1, 16, 1, tzinfo=UTC)),
])
def test_the_acceptance_reading_takes_the_later_instant_around_clock_changes(wall, instant):
    assert sf.accepted_instant(wall) == instant


def test_a_stamp_one_minute_before_17_30_is_delayed_to_the_next_morning():
    accepted = sf.accepted_instant(datetime(2025, 8, 5, 17, 29))
    assert sf.public_instant(accepted) == _ny(2025, 8, 6, 6, 0)


def test_a_rebuild_of_the_same_zips_keeps_every_hash(tmp_path):
    root = _zips(tmp_path / "root")
    first = sf.build(root, bound=BOUND, first_quarter=FIRST)
    second = sf.build(root, bound=BOUND, first_quarter=FIRST)
    assert first["store_sha256"] == second["store_sha256"] and first["outputs"] == second["outputs"]


def test_the_leaking_company_fields_change_nothing_stored(tmp_path):
    other = [dict(s, name="Renamed Later Inc", sic="9999", prevrpt="1", former="Old Name", changed="20240101")
             for s in Q3_SUBS]
    sf.build(_zips(tmp_path / "a"), bound=BOUND, first_quarter=FIRST)
    sf.build(_zips(tmp_path / "b", q3=_zip_bytes(other, Q3_NUMS)), bound=BOUND, first_quarter=FIRST)
    for name in ("submissions.parquet", "facts/2025q3.parquet", "facts/2025q4.parquet"):
        plain, changed = (pq.read_table(tmp_path / side / "store" / name).drop_columns(["source_sha256"])
                          for side in ("a", "b"))
        assert plain.equals(changed), name  # only the zip's own hash, kept as provenance, differs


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
    (_zip_bytes([dict(Q3_SUBS[0], accepted="2025-08-05T16:05:00Z")] + Q3_SUBS[1:], Q3_NUMS), "accepted"),
    (_zip_bytes(Q3_SUBS + [Q3_SUBS[0]], Q3_NUMS), "twice"),
])
def test_anything_off_the_documented_format_stops_the_build(tmp_path, q3, message):
    root = _zips(tmp_path / "root", q3=q3)
    with pytest.raises(ValueError, match=message):
        sf.build(root, bound=BOUND, first_quarter=FIRST)


def test_a_row_with_the_wrong_number_of_fields_stops_the_build(tmp_path):
    text = _tsv(sf.NUM_COLUMNS, Q3_NUMS) + "\t".join([A1, "Assets", "us-gaap/2024", "20250630", "0", "USD"]) + "\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in (("sub.txt", _tsv(sf.SUB_COLUMNS, Q3_SUBS)), ("num.txt", text),
                              ("tag.txt", _tsv(sf.TAG_COLUMNS, [])), ("pre.txt", _tsv(sf.PRE_COLUMNS, []))):
            archive.writestr(name, content)
    with pytest.raises(ValueError, match="line 13: 6 fields"):
        sf.build(_zips(tmp_path / "root", q3=buffer.getvalue()), bound=BOUND, first_quarter=FIRST)


def test_a_zip_without_its_receipt_or_changed_since_is_refused(tmp_path):
    root = _zips(tmp_path / "root")
    (root / "raw" / "fsds" / "2025q4.zip").write_bytes(_zip_bytes(Q4_SUBS[:1], Q4_NUMS[:1]))
    with pytest.raises(ValueError, match="receipt"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)
    lonely = tmp_path / "lonely"
    (lonely / "raw" / "fsds").mkdir(parents=True)
    for quarter in ("2025q3", "2025q4"):
        (lonely / "raw" / "fsds" / f"{quarter}.zip").write_bytes(_zip_bytes(Q3_SUBS, Q3_NUMS))
    with pytest.raises(ValueError, match="without a receipt"):
        sf.build(lonely, bound=BOUND, first_quarter=FIRST)


def test_every_quarter_of_the_window_must_be_on_disk(tmp_path):
    root = tmp_path / "root"
    _put(root, "fsds/2025q3.zip", _zip_bytes(Q3_SUBS, Q3_NUMS))
    with pytest.raises(ValueError, match="not on disk"):
        sf.build(root, bound=BOUND, first_quarter=FIRST)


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


def test_build_and_audit_refuse_to_run_beside_a_fetch(tmp_path):
    root = _zips(tmp_path / "root")
    with sf._exclusive(root / "raw" / sf.FETCH_LOCK, "fetch"):
        with pytest.raises(ValueError, match="holds"):
            sf.build(root, bound=BOUND, first_quarter=FIRST)


def test_build_memory_is_bounded_by_the_batch_not_by_num_txt(tmp_path):
    """Ten times the rows must not take ten times the memory; every row group holds at most one batch."""
    def zipped(rows):
        nums = [_num(A1, f"Tag{i % 997}", "20250630", i % 5, str(i)) for i in range(rows)]
        return _zip_bytes(Q3_SUBS, nums)

    peaks = []
    for rows, name in ((3_000, "small"), (30_000, "large")):
        root = _zips(tmp_path / name, q3=zipped(rows))
        tracemalloc.start()
        sf.build(root, bound=BOUND, first_quarter=FIRST, batch_rows=500)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        metadata = pq.ParquetFile(root / "store" / "facts" / "2025q3.parquet").metadata
        assert metadata.num_rows == rows
        assert max(metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)) <= 500
    assert peaks[1] < peaks[0] * 1.5 + 2_000_000, peaks


# --- acceptance check -----------------------------------------------------------------------------------------------

def test_a_reference_store_confirms_the_new_york_reading(confirmed):
    manifest, _ = sf.read_manifest(confirmed)
    check = manifest["acceptance_check"]
    assert check["status"] == "confirmed" and check["compared"] == 4
    assert check["classes"]["new_york_wall_time"] == 4 and manifest["quarantined"] == {}


def test_a_utc_clock_in_the_field_refutes_the_reading_and_the_reader_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_ACCEPTANCE_COMPARISONS", 3)
    utc = {"1001": [(A1, "2025-08-05T16:05:00.000Z"), (A2, "2025-08-20T18:00:00.000Z"),
                    (A3, "2025-11-04T16:00:00.000Z")], "1002": [(B1, "2025-08-08T09:00:00.000Z")]}
    root = _zips(tmp_path / "root")
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=[_reference(tmp_path / "ref", utc)])
    assert manifest["acceptance_check"]["status"] == "refuted"
    assert manifest["acceptance_check"]["classes"]["reads_utc"] == 4
    with pytest.raises(ValueError, match="refuted"):
        _load(root, date(2025, 12, 1), allow_unchecked_acceptance=True)


def test_a_company_whose_real_acceptance_is_later_is_quarantined_and_stays_so(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_ACCEPTANCE_COMPARISONS", 3)
    late = {"1001": [(A1, "2025-08-05T20:07:00.000Z")] + AGREEING["1001"][1:], "1002": AGREEING["1002"]}
    root = _zips(tmp_path / "root")
    manifest = sf.build(root, bound=BOUND, first_quarter=FIRST, time_references=[_reference(tmp_path / "ref", late)])
    assert set(manifest["quarantined"]) == {"1001"} and manifest["acceptance_check"]["classes"]["earlier"] == 1
    again = sf.build(root, bound=BOUND, first_quarter=FIRST)  # no reference this time: the quarantine is kept
    assert again["quarantined"]["1001"]["carried_from_earlier_build"] is True
    with pytest.raises(ValueError, match="quarantined"):
        _load(root, date(2025, 12, 1), allow_unchecked_acceptance=True)
    read = _load(root, date(2025, 12, 1), ciks=("1001", "1002"), allow_unchecked_acceptance=True,
                 allow_uncovered=True)
    assert set(read.facts.cik) == {"1002"}
    assert read.coverage.set_index("cik").status.to_dict() == {"1001": "quarantined", "1002": "visible"}


@pytest.mark.parametrize(("accepted", "reference", "kind"), [
    ("2025-08-05 16:05:00.0", "2025-08-05T20:05:00.000Z", "new_york_wall_time"),
    ("2025-08-05 16:05:00", "2025-08-05T20:05:59.000Z", "new_york_wall_time"),  # truncated to the minute
    ("2025-08-05 16:05:00.0", "2025-08-05T20:06:01.000Z", "earlier"),
    ("2025-08-05 16:05:00.0", "2025-08-05T16:05:00.000Z", "reads_utc"),
    ("2025-08-05 16:05:00.0", "2025-08-05T18:00:00.000Z", "later_other"),
])
def test_acceptance_classes(accepted, reference, kind):
    assert sf.classify_acceptance(accepted, reference) == kind


# --- reader ---------------------------------------------------------------------------------------------------------

def test_the_reader_returns_the_latest_and_first_values_known_at_the_cut(confirmed):
    read = _load(confirmed, date(2025, 12, 20))
    revenue = _fact(read, "Revenues", "2025-06-30")
    assert revenue.latest_value == 101.5 and revenue.latest_adsh == A3 and revenue.latest_form == "10-Q"
    assert revenue.first_value == 100.5 and revenue.first_adsh == A1 and revenue.filings_reporting == 3
    assert revenue.latest_public_utc == pd.Timestamp("2025-11-04T21:01:00Z")
    assert _fact(read, "Revenues", "2024-06-30").latest_value == 90
    custom = _fact(read, "MyMetric", "2025-06-30")
    assert bool(custom.custom) and custom.latest_value == 5
    liabilities = _fact(read, "Liabilities", "2025-06-30", qtrs=0)
    assert liabilities.latest_ambiguous and math.isnan(liabilities.latest_value) and liabilities.first_ambiguous
    assert read.acceptance_check == "confirmed" and len(read.store_sha256) == 64
    assert set(read.files_read) == {"submissions.parquet", "facts/2025q3.parquet", "facts/2025q4.parquet"}


def test_nothing_public_after_the_cut_is_returned(confirmed):
    before = _load(confirmed, _ny(2025, 8, 21, 5, 59, 59))
    revenue = _fact(before, "Revenues", "2025-06-30")
    assert revenue.latest_value == 100.5 and revenue.filings_reporting == 1
    assert "facts/2025q4.parquet" not in before.files_read
    at = _load(confirmed, _ny(2025, 8, 21, 6, 0))  # inclusive at the public instant
    assert _fact(at, "Revenues", "2025-06-30").latest_value == 101.5
    first_day = _load(confirmed, date(2025, 8, 5))
    assert first_day.facts.empty and first_day.coverage.status.tolist() == ["none_visible_yet"]
    at_acceptance = _load(confirmed, datetime(2025, 8, 5, 20, 6, tzinfo=UTC))
    assert len(at_acceptance.facts) and at_acceptance.facts.latest_adsh.unique().tolist() == [A1]


def test_coverage_is_explicit_for_every_requested_company(confirmed):
    with pytest.raises(ValueError, match="no filing in the store"):
        _load(confirmed, date(2025, 12, 1), ciks=("1001", "9999"))
    read = _load(confirmed, date(2025, 12, 1), ciks=("1001", "1003", "9999"), allow_uncovered=True)
    assert read.coverage.set_index("cik").status.to_dict() == {
        "1001": "visible", "1003": "none_visible_yet", "9999": "not_in_store"}
    assert set(read.facts.cik) == {"1001"}
    later = _load(confirmed, date(2025, 12, 20), ciks=("1003",))
    assert later.coverage.status.tolist() == ["visible"] and later.facts.ddate.tolist() == [date(2025, 11, 30)]
    with pytest.raises(ValueError):
        _load(confirmed, date(2025, 12, 1), ciks=())


def test_the_reader_refuses_cuts_outside_the_window(confirmed):
    _load(confirmed, date(2026, 1, 1))  # midnight New York at the end of the bound's day: allowed
    with pytest.raises(ValueError, match="upper bound"):
        _load(confirmed, _ny(2026, 1, 1, 0, 0, 1))
    with pytest.raises(ValueError, match="first quarter"):
        _load(confirmed, date(2025, 6, 30))
    with pytest.raises(ValueError, match="time zone"):
        _load(confirmed, datetime(2025, 12, 1, 12, 0))


def test_an_unchecked_reading_is_refused_unless_asked(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    with pytest.raises(ValueError, match="unchecked"):
        _load(root, date(2025, 12, 1))
    assert _load(root, date(2025, 12, 1), allow_unchecked_acceptance=True).acceptance_check == "unchecked"


def test_the_reader_verifies_every_file_the_manifest_and_the_code(confirmed, monkeypatch):
    pinned = _load(confirmed, date(2025, 12, 1)).store_sha256
    _load(confirmed, date(2025, 12, 1), expected_store_sha256=pinned)
    with pytest.raises(ValueError, match="pinned"):
        _load(confirmed, date(2025, 12, 1), expected_store_sha256="0" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(sf, "code_hashes", lambda: {name: "0" * 64 for name in sf.CODE_FILES})
        with pytest.raises(ValueError, match="other code"):
            _load(confirmed, date(2025, 12, 1))
    manifest_path = confirmed / "store" / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["upper_bound"] = "2026-12-31"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        _load(confirmed, date(2026, 10, 1))
    for edit in (lambda m: m["outputs"]["facts/2025q3.parquet"].update(sha256="0" * 64),
                 lambda m: m.update(quarantined={"1002": dict(reason="x", since="y")}),
                 lambda m: m["acceptance_check"].update(compared=10_000)):
        manifest = json.loads(original)
        edit(manifest)
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="store_sha256"):
            _load(confirmed, date(2025, 12, 1), ciks=("1001", "1002"), allow_uncovered=True)
    manifest_path.write_text(original)
    partition = confirmed / "store" / "facts" / "2025q3.parquet"
    partition.write_bytes(partition.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="sha256 differs"):
        _load(confirmed, date(2025, 12, 1))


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
        lines.append(f"{form:<{company}}{'Synthétic Co':<62}{cik:<12}{filed}  edgar/data/{cik}/{adsh}.txt")
    return ("\n".join(lines) + "\n").encode("latin-1")


def test_the_audit_counts_coverage_sizes_duplicates_units_and_scale(confirmed):
    missing = "0000001004-25-000001"
    q3 = [("1001", "10-Q", "2025-08-05", A1), ("1001", "10-Q/A", "2025-08-21", A2), ("1002", "10-Q", "2025-08-08", B1),
          ("1004", "10-Q", "2025-08-09", missing)]
    q4 = [("1001", "10-Q", "2025-11-04", A3), ("1002", "10-Q", "2025-11-06", B2), ("1003", "10-Q", "2025-12-15", C2)]
    for quarter, entries in (("QTR3", q3), ("QTR4", q4)):
        _put(confirmed, f"full-index/2025/{quarter}/xbrl.idx", _xbrl_index(entries))
        _put(confirmed, f"full-index/2025/{quarter}/form.idx",
             _form_index(entries + [("1005", "10-Q", "2025-09-01", "0000001005-25-000001"),
                                    ("1006", "4", "2025-09-02", "0000001006-25-000001")]))
    result = sf.audit(confirmed, shards=2)
    row = result["coverage_by_quarter_and_form"]["2025q3"]["10-Q"]
    assert row == dict(fsds=2, form_index=4, form_index_in_fsds=2, xbrl_index=3, xbrl_index_in_fsds=2)
    assert "4" not in result["coverage_by_quarter_and_form"]["2025q3"]
    assert result["coverage_totals"]["fsds_filings"] == 6 and result["coverage_totals"]["fsds_in_no_index"] == 0
    assert result["quarter_sizes"]["2025q4"]["named_undersized_in_scoping_report"] is True
    checks = result["duplicates_and_restatements"]
    assert checks["duplicate_keys_in_filing"] == 1 and checks["duplicate_keys_in_filing_differing"] == 1
    assert checks["keys_with_changed_value"] >= 1 and checks["adjacent_period_jumps_over_900x"] == 1
    assert result["units"]["USD"] == 12 and result["audit_tag_units_other_than_expected"]["Assets"] == {}
    assert result["excluded_facts"]["facts_dimensional"] == 1
    assert json.loads((confirmed / "audit" / "audit.json").read_text())["network_used"] is False


def test_the_audit_refuses_an_index_without_its_receipt_or_header(confirmed):
    (confirmed / "raw" / "full-index" / "2025" / "QTR3").mkdir(parents=True)
    (confirmed / "raw" / "full-index" / "2025" / "QTR3" / "xbrl.idx").write_bytes(_xbrl_index([]))
    with pytest.raises(ValueError, match="receipt"):
        sf.audit(confirmed)
    with pytest.raises(ValueError, match="header"):
        list(sf.parse_index("CIK|Name|Form|Date\n----\n", "xbrl_index", "x"))
    with pytest.raises(ValueError, match="malformed"):
        list(sf.parse_index(_xbrl_index([("1001", "10-Q", "2025/08/05", A1)]).decode(), "xbrl_index", "x"))
    entries = list(sf.parse_index(_form_index([("1001", "SC 13G/A", "2025-08-05", A1)]).decode("latin-1"),
                                  "form_index", "x"))
    assert entries == [sf.IndexEntry("1001", "SC 13G/A", "2025-08-05", A1)]


# --- command line ---------------------------------------------------------------------------------------------------

def test_the_command_line_plans_by_default_and_keeps_the_root_outside_checkouts(tmp_path):
    assert sf.main(["--root", str(tmp_path / "root"), "--first-quarter", FIRST]) == 0
    assert json.loads((tmp_path / "root" / "plan" / "plan.json").read_text())["files"] == 6
    with pytest.raises(ValueError, match="outside every git checkout"):
        sf.main(["--root", str(REPO / "artifacts" / "sec")])
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(root=str(tmp_path / "root"), master="/somewhere")))
    with pytest.raises(ValueError, match="only the keys"):
        sf.main(["--config", str(config)])
    with pytest.raises(ValueError, match="--root"):
        sf.main([])


def test_build_through_the_command_line_reads_references_from_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MIN_ACCEPTANCE_COMPARISONS", 3)
    root = _zips(tmp_path / "root")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(root=str(root), time_references=[str(_reference(tmp_path / "ref", AGREEING))])))
    assert sf.main(["--config", str(config), "--first-quarter", FIRST, "build"]) == 0
    assert sf.read_manifest(root)[0]["acceptance_check"]["status"] == "confirmed"
    with pytest.raises(ValueError, match="not on disk"):
        sf.main(["--config", str(config), "--first-quarter", FIRST, "audit"])


def test_the_store_window_never_reaches_the_bound_day_after(tmp_path):
    root = _zips(tmp_path / "root")
    sf.build(root, bound=BOUND, first_quarter=FIRST)
    subs = pq.read_table(root / "store" / "submissions.parquet").to_pandas()
    end = sf.bound_end(BOUND)
    assert (subs.public_utc <= pd.Timestamp(end)).all() and (subs.filed <= date(2025, 12, 31)).all()
    assert end == _ny(2026, 1, 1).astimezone(UTC) and end - timedelta(seconds=1) < end
