"""Point-in-time earnings-announcement calendar from SEC Form 8-K Item 2.02 filings, kept in one store.

One maintained research input: per company (keyed by the SEC's company number, the CIK), every Form 8-K that lists
Item 2.02 (Results of Operations and Financial Condition), with the instant it was accepted by EDGAR, the instant it
is treated as public, the first exchange session a trade could act on it, its accession number and where it came
from. Item 2.02 took effect on August 23, 2004 (``ITEM_202_START``); the calendar starts there. An Item 2.02 filing is
an earnings-related disclosure, not always a scheduled quarterly release (pre-announcements and investor-day results
are filed under it too), and the filing can follow the company's press release by minutes or more. The acceptance
time is therefore an upper bound on when the news was out, which is the safe side for a point-in-time reader.

It reuses the EDGAR code of the earnings trial as it stands (``earnings_trial_edgar`` reads and checks the files,
``earnings_trial_edgar_fetch`` holds the paced SEC client and the resumable store). Those modules are imported, not
changed: the trial's provenance records name their code hashes, so moving code out of them would invalidate inputs
already parsed under a registered contract.

Stages (``python -m ai_trading.tools.earnings_calendar <stage>``):

* ``plan`` (the default; no network): reads the securities master and every raw store on disk and writes, under
  ``<root>/plan/``, the companies in scope, which of them are already on disk, which are known not to exist at the
  SEC, which are missing (``missing_ciks.txt``), and what a fetch of the missing ones would request.
* ``fetch`` (network; run only on the owner's word): for the missing companies only, the submissions file and the
  overflow pages that can hold a filing inside the window, into ``<root>/raw/`` (the fetch tool's layout, paced and
  resumable). Each submissions body is cut to the rows inside the window before it is written (``bounded_extract``),
  so nothing dated after the upper bound is kept; the SEC body's SHA-256 and size are recorded in
  ``raw/received.jsonl``. Filing headers are asked for only with ``--headers``, and only for qualifying filings
  inside the window. The User-Agent is read from ``--user-agent-file`` inside the fetch process, sent only to the
  SEC hosts, and never logged or written.
* ``parse`` (no network): every raw store, the earlier fetches' and this calendar's own, into
  ``<root>/calendar/calendar.csv`` with ``sources.csv`` (every raw file read, with its SHA-256) and ``manifest.json``.
  A company's files come from the first store that holds its main file; a company held by several stores is parsed
  from each and the rows must agree. A raw file whose hash changed since the last parse stops it.
* ``audit`` (no network): coverage counts against the securities master, and a row-by-row comparison with earlier
  parses (``--reference-parse``) after checking their recorded hashes, into ``<root>/audit/audit.json``.

Rules, fixed by ``PARSER_VERSION``:

* Window: a filing is kept when its acceptance falls on or after ``ITEM_202_START`` and its acceptance date, in UTC
  and in New York, and its period of report all fall on or before the upper bound (default ``DEFAULT_UPPER_BOUND``).
  The bound must precede ``HOLDOUT_YEAR_START`` and the research holdout of ``config/research_reset.json``.
* Acceptance instant: the submissions file's ``acceptanceDateTime`` read as UTC (the earlier fetch found it UTC for
  every filing whose header was compared). Where the filing's own header is on disk in any store, its
  ``ACCEPTANCE-DATETIME`` (New York wall time) is compared; when they differ, the later instant is used and the row
  says so (``time_source``, ``header_check``). The parse stops when more than ``MAX_UNEXPLAINED_OFFSET_SHARE`` of the
  compared filings differ by anything other than New York's UTC offset that day.
* Public instant (``public_at_utc``): the acceptance, except that a filing accepted after 17:30 New York time or on a
  day that is not a federal business day is treated as public at 06:00 New York time on the next federal business day
  (the earnings trial's conservative EDGAR dissemination reading; it can only delay).
* First tradable session: the first New York Stock Exchange session whose regular open is strictly after the public
  instant. A release before the open trades that day; one during or after the session trades the next session. It
  never lets an order reach a session's opening auction before the news was public, at the cost of treating an
  intraday release as unknown until the next open.
* Point in time: ``load_calendar`` returns only rows whose public instant is at or before the "as of" instant, after
  checking the stored file against its manifest, and refuses an "as of" past the upper bound.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.runtime.atomic_io import atomic_write_text
from ai_trading.tools import (
    earnings_preannouncement_trial as trial,
    earnings_trial_edgar as edgar,
    earnings_trial_edgar_fetch as fetch_tool,
    earnings_trial_sharadar as sharadar,
)
from ai_trading.tools.registered_strategy_trial import digest, write_json
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START, NEW_YORK

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PARSER_VERSION = "earnings_calendar_v1"
MANIFEST_SCHEMA = "earnings_calendar_manifest_v1"
FORMS = ("8-K",)
ITEMS = ("2.02",)
ITEM_202_START = "2004-08-23"  # Form 8-K Item 2.02 took effect on August 23, 2004
DEFAULT_UPPER_BOUND = "2025-12-31"
DEFAULT_ROOT = Path("/home/aiuser/research-inputs/earnings-calendar")
DEFAULT_MASTER = Path("/home/aiuser/sharadar-data/TICKERS.csv")
# Earlier fetches in the fetch tool's layout, in the order a company's files are taken from them.
DEFAULT_SOURCE_STORES = (Path("/home/aiuser/edgar-data/full"), Path("/home/aiuser/onp-edgar-extension/raw"),
                         Path("/home/aiuser/edgar-data/probe"))
# Earlier parses (filings.csv with filings_provenance.json) the audit compares the calendar with.
DEFAULT_REFERENCE_PARSES = (Path("/home/aiuser/earnings-inputs/earnings_announcement_trial_20261207"),
                            Path("/home/aiuser/onp-edgar-extension/parsed"))
DEFAULT_CATEGORIES = ("Domestic Common Stock", "Domestic Common Stock Primary Class",
                      "Domestic Common Stock Secondary Class")
DEFAULT_EXCHANGES = ("NYSE", "NASDAQ", "NYSEMKT")
MAX_UNEXPLAINED_OFFSET_SHARE = 0.01
# An overflow page whose first filing date is this many days past the bound cannot hold an acceptance inside it: a
# filing accepted after 17:30, or before a long weekend, is dated a few business days after its acceptance at most.
PAGE_FILING_DATE_SLACK_DAYS = 7
RAW_DIR, PLAN_DIR, CALENDAR_DIR, AUDIT_DIR = "raw", "plan", "calendar", "audit"
CALENDAR_FILE, SOURCES_FILE, MANIFEST_FILE = "calendar.csv", "sources.csv", "manifest.json"
RECEIVED_FILE, MISSING_FILE, LOCK_FILE = "received.jsonl", "missing_ciks.txt", "calendar.lock"
CALENDAR_COLUMNS = ["cik", "accession", "form", "items", "period_of_report", "accepted_at_utc", "public_at_utc",
                    "first_tradable_session", "time_source", "header_check", "source_store", "source_file",
                    "source_sha256", "header_sha256", "parser_version"]
SOURCE_COLUMNS = ["store", "file", "sha256", "bytes"]
JSON_TIME, HEADER_TIME = "submissions_json_utc", "filing_header_new_york"
HEADER_CHECKS = ("agrees", "differs_later_used", "no_header")
ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
STAMP = "%Y-%m-%dT%H:%M:%S+00:00"


# --- window ---------------------------------------------------------------------------------------------------------

def check_upper_bound(bound: str, root: Path = REPOSITORY_ROOT) -> str:
    """The upper bound on filing dates: a strict ISO date before 2026 and before the research holdout."""
    if not ISO_DAY.fullmatch(str(bound)):
        raise ValueError(f"upper bound must be an ISO date (YYYY-MM-DD): {bound!r}")
    date.fromisoformat(bound)
    holdout = trial.policy_holdout(root)
    if not bound < HOLDOUT_YEAR_START or not bound < holdout[0]:
        raise ValueError(f"upper bound {bound} must fall before {HOLDOUT_YEAR_START} and before the research holdout "
                         f"{holdout[0]}..{holdout[1]}; nothing after it is ever requested or kept")
    if bound < ITEM_202_START:
        raise ValueError(f"upper bound {bound} falls before Item 2.02 took effect ({ITEM_202_START})")
    return bound


def definition(bound: str) -> dict[str, Any]:
    """What a calendar built under this bound means; its hash identifies the calendar."""
    return dict(parser_version=PARSER_VERSION, forms=list(FORMS), items=list(ITEMS), first_day=ITEM_202_START,
                upper_bound=bound, acceptance="submissions_json_utc_checked_against_header_later_instant_if_different",
                public=trial.LATE_ACCEPTANCE_RULE, first_tradable_session="first_xnys_regular_open_after_public_instant")


def definition_hash(bound: str) -> str:
    return hashlib.sha256(json.dumps(definition(bound), sort_keys=True).encode()).hexdigest()


def edgar_settings(bound: str) -> edgar.EdgarSettings:
    """The trial parser's settings for this calendar: JSON times read as UTC, late rows dropped after loading (the
    earlier fetches hold whole files), the bound as the end of the window. The invalid-header limits are unused here:
    headers only check the JSON time."""
    return edgar.EdgarSettings(forms=FORMS, items=ITEMS, release_history_start=ITEM_202_START, development_end=bound,
                               holdout=trial.policy_holdout(REPOSITORY_ROOT), acceptance_time_basis="utc_instant",
                               rows_after_development_end="drop_after_loading_whole_file",
                               maximum_unexplained_offset_share=MAX_UNEXPLAINED_OFFSET_SHARE,
                               maximum_invalid_header_share=0.0, maximum_invalid_headers_per_cik=0,
                               co_registrant_filings="keep_under_every_cik", contract_sha256=definition_hash(bound))


def _shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def pages_in_window(payload: Any, cik: str, main_name: str, bound: str) -> tuple[list[str], list[str]]:
    """A main file's listed overflow pages split into those that can hold a filing inside the window and those that
    cannot by their ``filingFrom``/``filingTo`` dates (a page without the date is always needed)."""
    names = edgar.listed_pages(payload, cik, main_name)
    entries = {str(e["name"]): e for e in payload["filings"].get("files", [])}
    first, last = edgar.header_first_day(ITEM_202_START), _shift(bound, PAGE_FILING_DATE_SLACK_DAYS)
    needed: list[str] = []
    outside: list[str] = []
    for name in names:
        low, high = entries[name].get("filingFrom"), entries[name].get("filingTo")
        before = isinstance(high, str) and bool(ISO_DAY.fullmatch(high)) and high < first
        after = isinstance(low, str) and bool(ISO_DAY.fullmatch(low)) and low > last
        (outside if before or after else needed).append(name)
    return needed, outside


def bounded_extract(payload: Any, cik: str, bound: str, *, main: bool) -> dict[str, Any]:
    """Only what the parser reads, and only rows inside the bound: the filing arrays cut to rows whose acceptance date
    (UTC) and period of report fall on or before ``bound``; a main file keeps its CIK and the page list, without any
    page that lies wholly after the bound and without any page date after it. Company details (names, tickers,
    addresses) are not kept: they describe the company on the day of the fetch."""
    columns = edgar.submission_columns(payload, cik)
    edgar.scan_dates(cik, columns)
    keep = [i for i, (stamp, report) in enumerate(zip(columns["acceptanceDateTime"], columns["reportDate"]))
            if str(stamp or "")[:10] <= bound and str(report or "")[:10] <= bound]
    arrays = {key: [values[i] for i in keep] for key, values in columns.items()}
    if not main:
        return arrays
    _, outside = pages_in_window(payload, cik, f"CIK{int(cik):010d}.json", bound)
    files = []
    for entry in payload["filings"].get("files", []):
        if entry["name"] in outside and str(entry.get("filingFrom", "")) > bound:
            continue
        kept = {key: entry[key] for key in ("name", "filingFrom", "filingTo")
                if key in entry and (key == "name" or str(entry[key]) <= bound)}
        files.append(kept)
    return dict(cik=str(payload.get("cik", cik)), filings=dict(recent=arrays, files=files))


# --- times ----------------------------------------------------------------------------------------------------------

def public_instant(accepted: datetime) -> datetime:
    """When a filing is treated as public: its acceptance, or 06:00 New York time on the next federal business day
    when it was accepted after 17:30 New York time or on a day that is not a federal business day."""
    local = accepted.astimezone(NEW_YORK)
    if trial.is_federal_business_day(local.date()) and local.time() <= trial.DISSEMINATION_CUTOFF:
        return accepted
    opening = datetime.combine(trial.next_federal_business_day(local.date()), trial.DISSEMINATION_START, NEW_YORK)
    return max(accepted, opening.astimezone(UTC))


@dataclass(frozen=True)
class Sessions:
    """New York Stock Exchange sessions with their regular opens (UTC), from the exchange calendar library."""

    days: tuple[str, ...]
    opens: tuple[datetime, ...]

    def first_open_after(self, instant: datetime) -> str:
        index = bisect_right(self.opens, instant)
        if index >= len(self.opens):
            raise ValueError(f"no exchange session after {instant.isoformat()} in the loaded calendar")
        return self.days[index]


def exchange_sessions(first: date, last: date) -> Sessions:
    """Sessions from ``first`` to ``last`` from the XNYS calendar; the rule-based fallback is refused (it misdates
    unscheduled closures)."""
    from ai_trading.utils import market_calendar

    calendar = market_calendar._get_calendar()
    if calendar is None:
        raise ValueError("exchange calendar unavailable; the rule-based fallback is not accepted for the calendar")
    schedule = calendar.schedule(start_date=first.isoformat(), end_date=last.isoformat())
    opens = tuple(stamp.to_pydatetime().astimezone(UTC) for stamp in schedule["market_open"])
    return Sessions(days=tuple(day.date().isoformat() for day in schedule.index), opens=opens)


# --- raw stores -----------------------------------------------------------------------------------------------------

@dataclass
class RawStore:
    """A directory in the fetch tool's layout: ``submissions/``, optional ``headers/``, and its records."""

    path: Path
    mains: dict[str, Path] = field(default_factory=dict)
    pages: dict[str, Path] = field(default_factory=dict)
    headers: Path | None = None
    not_found: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    extract_bounds: dict[str, str] = field(default_factory=dict)


def open_store(path: Path) -> RawStore:
    """A raw store read back: its files by CIK and its fetch records, checked against each other
    (``earnings_trial_edgar.fetch_records``). A store that does not exist yet is empty."""
    resolved = trial.local_data_directory(path, REPOSITORY_ROOT)
    store = RawStore(path=resolved)
    submissions = resolved / "submissions"
    if submissions.is_dir() and any(submissions.iterdir()):
        store.mains, store.pages = edgar.submission_files(submissions)
    if (resolved / "headers").is_dir():
        store.headers = resolved / "headers"
    if resolved.is_dir():
        records = edgar.fetch_records(resolved, set(store.mains), store.headers)
        store.not_found, store.invalid = records["ciks_not_found_at_fetch"], records["ciks_invalid_at_fetch"]
    received = resolved / RECEIVED_FILE
    if received.is_file():
        for line in received.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                store.extract_bounds[str(entry["file"])] = str(entry["upper_bound"])
    return store


def source_stores(root: Path, stores: list[Path]) -> list[Path]:
    """The given stores followed by the calendar's own; each named once."""
    own = trial.outside_every_checkout(root) / RAW_DIR
    paths = [p.resolve() for p in stores] + [own]
    if len(set(paths)) != len(paths):
        raise ValueError("a raw store is named twice (the calendar's own store is always read last)")
    return paths


def store_statistics(stores: list[RawStore]) -> dict[str, Any]:
    """File counts and mean sizes of the stores on disk (names and sizes only): the basis of the request estimate."""
    mains = [p for s in stores for p in s.mains.values()]
    pages = [p for s in stores for p in s.pages.values()]
    with_headers = [s for s in stores if s.headers is not None]
    header_count = sum(len(os.listdir(s.headers)) for s in with_headers if s.headers is not None)
    main_bytes = sum(p.stat().st_size for p in mains)
    page_bytes = sum(p.stat().st_size for p in pages)
    header_mains = sum(len(s.mains) for s in with_headers)
    return dict(main_files=len(mains), overflow_pages=len(pages), headers=header_count,
                main_mean_bytes=main_bytes / len(mains) if mains else 0.0,
                page_mean_bytes=page_bytes / len(pages) if pages else 0.0,
                pages_per_company=len(pages) / len(mains) if mains else 0.0,
                headers_per_company=header_count / header_mains if header_mains else 0.0)


# --- plan -----------------------------------------------------------------------------------------------------------

MASTER_COLUMNS = ("table", "category", "exchange", "firstpricedate", "lastpricedate", "secfilings")


def scope_ciks(master: Path, bound: str, categories: tuple[str, ...], exchanges: tuple[str, ...]) -> tuple[set[str], Counter[str]]:
    """CIKs of the master's stock-price securities in the given categories and exchanges (their last recorded labels)
    priced at some time between ``ITEM_202_START`` and ``bound``. Only labels and the first and last price dates are
    read; dates after the bound are only compared with it."""
    frame = pd.read_csv(master, usecols=list(MASTER_COLUMNS), dtype=str, keep_default_na=False)
    frame = frame[frame["table"] == sharadar.PRICE_TABLE]
    for column in ("firstpricedate", "lastpricedate"):
        bad = frame[column][(frame[column] != "") & ~frame[column].str.fullmatch(ISO_DAY.pattern)]
        if len(bad):
            raise ValueError(f"securities master {column} is not an ISO date: {bad.iloc[0]}")
    labelled = frame[frame.category.isin(categories) & frame.exchange.isin(exchanges)]
    alive = (labelled.firstpricedate != "") & (labelled.firstpricedate <= bound) & (
        (labelled.lastpricedate == "") | (labelled.lastpricedate >= ITEM_202_START))
    chosen = labelled[alive]
    ciks = chosen.secfilings.map(sharadar.cik_from_secfilings)
    counts: Counter[str] = Counter(securities_in_scope=len(chosen), securities_without_cik=int((ciks == "").sum()))
    return {c for c in ciks if c}, counts


def plan(root: Path, *, master: Path, stores: list[Path], bound: str, categories: tuple[str, ...],
         exchanges: tuple[str, ...], headers: bool = False,
         rate: float = fetch_tool.MAX_REQUESTS_PER_SECOND) -> dict[str, Any]:
    """Write ``plan/plan.json`` and ``plan/missing_ciks.txt``; nothing is requested."""
    bound = check_upper_bound(bound)
    if not 0 < rate <= fetch_tool.MAX_REQUESTS_PER_SECOND:
        raise ValueError(f"requests per second must be in (0, {fetch_tool.MAX_REQUESTS_PER_SECOND:g}]")
    opened = [open_store(path) for path in source_stores(root, stores)]
    scope, counts = scope_ciks(master, bound, categories, exchanges)
    on_disk = {cik for store in opened for cik in store.mains}
    not_found = {cik for store in opened for cik in store.not_found} - on_disk
    invalid = {cik for store in opened for cik in store.invalid} - on_disk - not_found
    missing = sorted(scope - on_disk - not_found - invalid, key=int)
    calendar_ciks: set[str] = set()
    manifest_path = trial.outside_every_checkout(root) / CALENDAR_DIR / MANIFEST_FILE
    if manifest_path.is_file():
        calendar_ciks = set(json.loads(manifest_path.read_text()).get("parsed_ciks", []))
    stats = store_statistics(opened)
    pages = round(len(missing) * stats["pages_per_company"])
    header_requests = round(len(missing) * stats["headers_per_company"]) if headers else 0
    total = len(missing) + pages + header_requests
    size = len(missing) * stats["main_mean_bytes"] + pages * stats["page_mean_bytes"] + header_requests * 4_000
    result: dict[str, Any] = dict(
        upper_bound=bound, network_used=False, categories=list(categories), exchanges=list(exchanges),
        securities_in_scope=counts["securities_in_scope"], securities_without_cik=counts["securities_without_cik"],
        ciks_in_scope=len(scope), ciks_on_disk=len(scope & on_disk), ciks_in_calendar=len(scope & calendar_ciks),
        ciks_known_not_found=len(scope & not_found), ciks_known_invalid=len(scope & invalid), ciks_to_fetch=len(missing),
        stores=[str(s.path) for s in opened], store_statistics=stats,
        fetch_estimate=dict(hosts=["data.sec.gov"] + (["www.sec.gov"] if headers else []),
                            submissions_requests=len(missing), overflow_page_requests_estimated=pages,
                            header_requests_estimated=header_requests, requests_estimated=total,
                            bytes_estimated=int(size), requests_per_second=rate,
                            hours_estimated=round(total / rate / 3600, 3),
                            basis="pages and headers per company and mean file sizes of the stores on disk; "
                                  "headers estimated at 4 kB; retries not counted"))
    out = trial.outside_every_checkout(root) / PLAN_DIR
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / MISSING_FILE, "".join(f"{cik}\n" for cik in missing))
    write_json(out / "plan.json", result)
    return result


# --- fetch ----------------------------------------------------------------------------------------------------------

class BoundedStore(fetch_tool.Store):
    """The fetch tool's store, except that a submissions body is cut to the window before it is written
    (``bounded_extract``) and its receipt (the SEC body's SHA-256 and size, the bound) is recorded first."""

    def __init__(self, root: Path, bound: str):
        super().__init__(root)
        self.bound = bound
        self.received = self.root / RECEIVED_FILE

    def write(self, target: Path, body: bytes) -> None:
        if target.parent != self.submissions:
            super().write(target, body)
            return
        main = edgar.MAIN_FILE.fullmatch(target.name)
        page = edgar.OVERFLOW_PAGE.fullmatch(target.name)
        match = main or page
        if match is None:
            raise ValueError(f"not a submissions file name: {target.name}")
        cik = str(int(match.group(1)))
        text = json.dumps(bounded_extract(json.loads(body), cik, self.bound, main=main is not None), sort_keys=True)
        entry = dict(file=target.name, sec_sha256=hashlib.sha256(body).hexdigest(), sec_bytes=len(body),
                     written_sha256=hashlib.sha256(text.encode()).hexdigest(), upper_bound=self.bound,
                     received_at_utc=datetime.now(UTC).strftime(STAMP))
        with self.received.open("a") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
        super().write(target, text.encode())


def fetch_missing(ciks: list[str], raw_dir: Path, fetcher: fetch_tool.Fetcher, bound: str, *, headers: bool = False,
                  retry_invalid: bool = False) -> dict[str, int]:
    """Fetch the given companies' submissions and the overflow pages inside the window into ``raw_dir``; with
    ``headers``, also the header of each qualifying filing inside the window. Resumable: a file on disk, a known 404
    and a recorded invalid body are not asked again (``earnings_trial_edgar_fetch``)."""
    bound = check_upper_bound(bound)
    first_day = edgar.header_first_day(ITEM_202_START)
    with BoundedStore(raw_dir, bound) as store:
        counts: Counter[str] = Counter()
        for cik in ciks:
            name = f"CIK{int(cik):010d}.json"
            main = store.submissions / name
            if not fetch_tool._obtain(fetcher, store, fetch_tool.submissions_url(cik), main, counts, "submissions",
                                      f"submissions of CIK {cik}", fetch_tool.check_main(cik, name), dict(cik=cik),
                                      retry_invalid=retry_invalid):
                continue
            payload = json.loads(main.read_text())
            needed, outside = pages_in_window(payload, cik, name, bound)
            counts["overflow_pages_outside_window"] += len(outside)
            sources = [payload]
            for page_name in needed:
                page = store.submissions / page_name
                if fetch_tool._obtain(fetcher, store, fetch_tool.overflow_url(page_name), page, counts, "overflow_pages",
                                      f"overflow page {page_name} of CIK {cik}", fetch_tool.check_page(cik),
                                      dict(cik=cik, page=page_name), retry_invalid=retry_invalid):
                    sources.append(json.loads(page.read_text()))
            for content in sources if headers else []:
                columns = edgar.submission_columns(content, cik)
                for row in edgar.qualifying_rows(columns, FORMS, ITEMS, first_day, bound):
                    accession = str(columns["accessionNumber"][row])
                    fetch_tool._obtain(fetcher, store, fetch_tool.header_url(cik, accession),
                                       store.headers / edgar.header_file_name(accession), counts, "headers",
                                       f"header of accession {accession} (CIK {cik})", fetch_tool.check_header(accession),
                                       dict(cik=cik, accession=accession), retry_invalid=retry_invalid)
            counts["ciks_done"] += 1
        summary = dict(sorted((counts + fetcher.counts).items()), invalid_recorded=len(store.invalid))
        write_json(store.root / "fetch_summary.json", summary)
        return summary


def fetch_list(root: Path, cik_file: Path, stores: list[Path]) -> list[str]:
    """The CIKs to fetch: the plan's list, refused when any of them is already on disk in another store."""
    ciks = fetch_tool.read_ciks(cik_file)
    *earlier, own = source_stores(root, stores)
    held = {cik for path in earlier for cik in open_store(path).mains}
    again = sorted(set(ciks) & held, key=int)
    if again:
        raise ValueError(f"{len(again)} listed CIK(s) are already on disk in an earlier store; rerun plan (e.g. "
                         f"{again[0]}); the calendar never fetches a company twice")
    LOGGER.info("EARNINGS_CALENDAR_FETCH_LIST", extra=dict(ciks=len(ciks), raw_store=str(own)))
    return ciks


# --- parse ----------------------------------------------------------------------------------------------------------

class CalendarLock:
    """One parse or audit per calendar directory at a time."""

    def __init__(self, root: Path):
        self.path = trial.outside_every_checkout(root) / LOCK_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a")
        try:
            fcntl.flock(self._stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._stream.close()
            raise ValueError(f"another run holds {self.path}") from None

    def __enter__(self) -> CalendarLock:
        return self

    def __exit__(self, *exc: object) -> None:
        fcntl.flock(self._stream, fcntl.LOCK_UN)
        self._stream.close()


def parse_company(store: RawStore, cik: str, settings: edgar.EdgarSettings, counts: Counter[str],
                  sources: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    """One company's qualifying filings from one store (main file, then each overflow page inside the window) in the
    trial parser's columns plus the source file and its hash. An absent page inside the window stops the parse."""
    main = store.mains[cik]
    bound = settings.development_end
    if main.name in store.extract_bounds and store.extract_bounds[main.name] < bound:
        raise ValueError(f"{main.name} in {store.path} was cut at {store.extract_bounds[main.name]}, before the upper "
                         f"bound {bound}; fetch it again before widening the bound")
    payload = json.loads(main.read_bytes())
    needed, outside = pages_in_window(payload, cik, main.name, bound)
    counts["overflow_pages_outside_window"] += len(outside)
    absent = [name for name in needed if name not in store.pages]
    if absent:
        raise ValueError(f"{main.name} in {store.path} lists overflow page(s) inside the window that are not on disk: "
                         f"{', '.join(absent)}")
    frames = []
    for path, content in [(main, payload)] + [(store.pages[name], None) for name in needed]:
        data = path.read_bytes() if content is None else None
        loaded = json.loads(data) if data is not None else content
        sha = digest(path)
        sources.append((str(store.path), path.name, sha, path.stat().st_size))
        frame = edgar.parse_submission(cik, edgar.submission_columns(loaded, cik), settings, counts)
        frames.append(frame.assign(source_store=str(store.path), source_file=path.name, source_sha256=sha))
        counts["files_read"] += 1
    result = pd.concat(frames, ignore_index=True)
    twice = result.accession[result.accession.duplicated()]
    if len(twice):
        raise ValueError(f"accession {twice.iloc[0]} appears twice for CIK {cik} in {store.path}")
    return result


def header_index(stores: list[RawStore]) -> dict[str, Path]:
    """Every header file on disk by accession; a header held by two stores must be the same file."""
    found: dict[str, Path] = {}
    for store in stores:
        if store.headers is None:
            continue
        for entry in sorted(os.scandir(store.headers), key=lambda e: e.name):
            accession = entry.name.removesuffix(".hdr.sgml")
            if not entry.is_file() or not edgar.ACCESSION.fullmatch(accession):
                raise ValueError(f"unexpected entry in {store.headers}: {entry.name}")
            path = Path(entry.path)
            if accession in found and digest(found[accession]) != digest(path):
                raise ValueError(f"header of {accession} differs between {found[accession]} and {path}")
            found.setdefault(accession, path)
    return found


def _times(frame: pd.DataFrame, headers: dict[str, Path], classes: Counter[str]) -> pd.DataFrame:
    """Acceptance instants: the JSON time as UTC, checked against the header where one is on disk; the later of the two
    when they differ."""
    rows: list[tuple[datetime, str, str, str]] = []
    for accession, text in zip(frame.accession, frame.accepted_at):
        json_instant = datetime.strptime(text, STAMP).replace(tzinfo=UTC)
        path = headers.get(accession)
        if path is None:
            rows.append((json_instant, JSON_TIME, "no_header", ""))
            continue
        wall = edgar.header_acceptance(path.read_bytes().decode("utf-8", errors="replace"), accession)
        classes[edgar.json_clock_class(text[:19] + "Z", wall)] += 1
        header_instant = edgar.new_york_instant(wall)
        if header_instant == json_instant:
            rows.append((json_instant, JSON_TIME, "agrees", digest(path)))
        else:
            later = header_instant > json_instant
            rows.append((max(json_instant, header_instant), HEADER_TIME if later else JSON_TIME, "differs_later_used",
                         digest(path)))
    accepted, source, check, header_sha = (list(column) for column in zip(*rows)) if rows else ([], [], [], [])
    return frame.assign(accepted=accepted, time_source=source, header_check=check, header_sha256=header_sha)


def _comparable(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    keys = ["accession", "form", "items", "accepted_at", "period_of_report"]
    return sorted(tuple(str(v) for v in row) for row in frame[keys].itertuples(index=False))


def _previous_sources(directory: Path) -> dict[tuple[str, str], str]:
    path = directory / SOURCES_FILE
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {(s, f): h for s, f, h in zip(frame.store, frame.file, frame.sha256)}


def parse(root: Path, *, stores: list[Path], bound: str) -> dict[str, Any]:
    """Build ``calendar/calendar.csv``, ``sources.csv`` and ``manifest.json`` from every raw store; no network."""
    bound = check_upper_bound(bound)
    settings = edgar_settings(bound)
    out = trial.outside_every_checkout(root) / CALENDAR_DIR
    with CalendarLock(root):
        opened = [open_store(path) for path in source_stores(root, stores)]
        counts: Counter[str] = Counter()
        sources: list[tuple[str, str, str, int]] = []
        owner: dict[str, RawStore] = {}
        for store in opened:
            for cik in store.mains:
                owner.setdefault(cik, store)
        frames = []
        for cik in sorted(owner, key=int):
            frame = parse_company(owner[cik], cik, settings, counts, sources)
            for other in opened:
                if other is not owner[cik] and cik in other.mains:
                    again = parse_company(other, cik, settings, Counter(), [])
                    if _comparable(again) != _comparable(frame):
                        raise ValueError(f"CIK {cik}: {other.path} and {owner[cik].path} disagree on the filings inside "
                                         "the window")
                    counts["ciks_cross_checked_between_stores"] += 1
            frames.append(frame)
        filings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=trial.FILING_COLUMNS + ["source_store", "source_file", "source_sha256"])
        times = filings.groupby("accession").accepted_at.nunique()
        if (times > 1).any():
            raise ValueError(f"co-registrant accession {times[times > 1].index[0]} has different acceptance times "
                             "under its CIKs")
        counts["co_registrant_accessions"] = int((filings.groupby("accession").cik.nunique() > 1).sum())
        classes: Counter[str] = Counter()
        headers = header_index(opened)
        filings = _times(filings, headers, classes)
        unexplained = edgar.unexplained_offset_share(classes)
        if unexplained > MAX_UNEXPLAINED_OFFSET_SHARE:
            raise ValueError(f"{unexplained:.4f} of the filings with a header differ from their JSON time by neither 0 "
                             f"nor New York's UTC offset, above {MAX_UNEXPLAINED_OFFSET_SHARE}: {dict(classes)}")
        late = [s.astimezone(UTC).date().isoformat() > bound or s.astimezone(NEW_YORK).date().isoformat() > bound
                for s in filings.accepted]
        counts["dropped_after_bound_by_header_time"] = sum(late)
        filings = filings[[not x for x in late]]
        public = [public_instant(s) for s in filings.accepted]
        counts["public_later_than_acceptance"] = sum(p != s for p, s in zip(public, filings.accepted))
        first = min((p.astimezone(NEW_YORK).date() for p in public), default=date.fromisoformat(bound))
        sessions = exchange_sessions(first - timedelta(days=7), date.fromisoformat(bound) + timedelta(days=14))
        calendar = pd.DataFrame(dict(
            cik=filings.cik.astype(str), accession=filings.accession, form=filings.form, items=filings["items"],
            period_of_report=filings.period_of_report,
            accepted_at_utc=[s.astimezone(UTC).strftime(STAMP) for s in filings.accepted],
            public_at_utc=[p.astimezone(UTC).strftime(STAMP) for p in public],
            first_tradable_session=[sessions.first_open_after(p) for p in public],
            time_source=filings.time_source, header_check=filings.header_check, source_store=filings.source_store,
            source_file=filings.source_file, source_sha256=filings.source_sha256,
            header_sha256=filings.header_sha256, parser_version=PARSER_VERSION))
        calendar = calendar.assign(order=calendar.cik.map(int)).sort_values(
            ["order", "accepted_at_utc", "accession"], kind="stable")[CALENDAR_COLUMNS].reset_index(drop=True)
        used = sorted({a for a, sha in zip(calendar.accession, calendar.header_sha256) if sha})
        header_rows = [(str(headers[a].parent.parent), headers[a].name, digest(headers[a]), headers[a].stat().st_size)
                       for a in used]
        source_frame = pd.DataFrame(sorted(set(sources)) + sorted(set(header_rows)), columns=SOURCE_COLUMNS)
        previous = _previous_sources(out)
        changed = [(s, f) for s, f, h in zip(source_frame.store, source_frame.file, source_frame.sha256)
                   if previous.get((s, f), h) != h]
        if changed:
            raise ValueError(f"{len(changed)} raw file(s) changed since the last parse, e.g. {changed[0][1]} in "
                             f"{changed[0][0]}; raw files are never replaced: find out why before rebuilding")
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / CALENDAR_FILE, calendar)
        _write_csv(out / SOURCES_FILE, source_frame)
        parsed = sorted(owner, key=int)
        manifest = dict(
            schema=MANIFEST_SCHEMA, parser_version=PARSER_VERSION, definition=definition(bound),
            definition_sha256=definition_hash(bound), upper_bound=bound, network_used=False,
            built_at_utc=datetime.now(UTC).strftime(STAMP),
            code_sha256={name: digest(REPOSITORY_ROOT / "ai_trading" / "tools" / name)
                         for name in ("earnings_calendar.py", "earnings_trial_edgar.py")},
            stores=[dict(path=str(s.path), main_files=len(s.mains), overflow_pages=len(s.pages),
                         companies_taken=sum(1 for c in owner if owner[c] is s), ciks_not_found_at_fetch=s.not_found,
                         ciks_invalid_at_fetch=s.invalid) for s in opened],
            outputs={CALENDAR_FILE: dict(sha256=digest(out / CALENDAR_FILE), rows=len(calendar)),
                     SOURCES_FILE: dict(sha256=digest(out / SOURCES_FILE), rows=len(source_frame))},
            parsed_ciks=parsed, ciks_with_rows=int(calendar.cik.nunique()), header_clock_classes=dict(sorted(classes.items())),
            counts=dict(sorted(counts.items())))
        write_json(out / MANIFEST_FILE, manifest)
    return manifest


def _write_csv(target: Path, frame: pd.DataFrame) -> None:
    partial = target.with_name(f".{target.name}.partial")
    frame.to_csv(partial, index=False)
    os.replace(partial, target)


# --- read -----------------------------------------------------------------------------------------------------------

def read_manifest(root: Path) -> dict[str, Any]:
    """The calendar's manifest, with the calendar and sources files checked against their recorded hashes."""
    directory = root.resolve() / CALENDAR_DIR
    manifest: dict[str, Any] = json.loads((directory / MANIFEST_FILE).read_text())
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{directory / MANIFEST_FILE} is not a {MANIFEST_SCHEMA} manifest")
    for name, recorded in manifest["outputs"].items():
        if digest(directory / name) != recorded["sha256"]:
            raise ValueError(f"{directory / name} is not the file the parse wrote (sha256 differs); rerun parse")
    return manifest


def as_of_instant(as_of: date | datetime) -> datetime:
    """A date is the start of that day in New York; a datetime must carry its time zone."""
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("an as-of datetime must carry a time zone")
        return as_of.astimezone(UTC)
    return datetime.combine(as_of, time(0), NEW_YORK).astimezone(UTC)


def load_calendar(as_of: date | datetime, *, root: Path = DEFAULT_ROOT, ciks: set[str] | None = None) -> pd.DataFrame:
    """The calendar rows public at or before ``as_of`` (``as_of_instant``), optionally for some CIKs only. An as-of
    past the end of the upper bound's day in New York is refused: the calendar holds nothing after it."""
    manifest = read_manifest(root)
    cutoff = as_of_instant(as_of)
    end = datetime.combine(date.fromisoformat(manifest["upper_bound"]) + timedelta(days=1), time(0), NEW_YORK)
    if cutoff > end:
        raise ValueError(f"as of {cutoff.isoformat()} is after the calendar's upper bound {manifest['upper_bound']}; "
                         "rows after it were never kept, so the answer would be incomplete")
    frame = pd.read_csv(root.resolve() / CALENDAR_DIR / CALENDAR_FILE, dtype=str, keep_default_na=False)
    public = pd.to_datetime(frame.public_at_utc, utc=True, format="ISO8601")
    keep = public <= pd.Timestamp(cutoff)
    if ciks is not None:
        keep &= frame.cik.isin({str(int(c)) for c in ciks})
    return frame[keep].reset_index(drop=True)


# --- audit ----------------------------------------------------------------------------------------------------------

def compare_reference(calendar: pd.DataFrame, reference: Path) -> dict[str, Any]:
    """An earlier parse's ``filings.csv``, checked against its provenance record, compared row by row with the
    calendar over that parse's companies and window."""
    record = json.loads((reference / "filings_provenance.json").read_text())
    output = (record.get("outputs") or {}).get("filings") or {}
    target = reference / str(output.get("file", ""))
    if output.get("file") != "filings.csv" or digest(target) != output.get("sha256"):
        raise ValueError(f"{reference}/filings.csv is not the file its parser recorded (sha256 differs)")
    parsed, _ = trial.edgar_coverage(record, reference)
    details = record.get("details") or {}
    first, last = str(details["release_history_start"]), str(details["development_end"])
    theirs = pd.read_csv(target, dtype=str, keep_default_na=False)
    mine = calendar[calendar.cik.isin(parsed)]
    day = mine.accepted_at_utc.str[:10]
    mine = mine[(day >= first) & (day <= last)]
    left = dict(zip(zip(theirs.cik, theirs.accession), theirs.accepted_at))
    right = dict(zip(zip(mine.cik, mine.accession), mine.accepted_at_utc))
    both = set(left) & set(right)
    return dict(reference=str(reference), window=[first, last], reference_ciks=len(parsed), reference_rows=len(left),
                calendar_rows=len(right), same_time=sum(left[k] == right[k] for k in both),
                different_time=sum(left[k] != right[k] for k in both), only_in_reference=len(set(left) - set(right)),
                only_in_calendar=len(set(right) - set(left)), reference_file_sha256_verified=True)


def audit(root: Path, *, master: Path, categories: tuple[str, ...], exchanges: tuple[str, ...],
          references: list[Path]) -> dict[str, Any]:
    """Coverage counts and reference comparisons into ``audit/audit.json``; no network."""
    with CalendarLock(root):
        manifest = read_manifest(root)
        bound = check_upper_bound(manifest["upper_bound"])
        calendar = pd.read_csv(root.resolve() / CALENDAR_DIR / CALENDAR_FILE, dtype=str, keep_default_na=False)
        scope, counts = scope_ciks(master, bound, categories, exchanges)
        parsed = set(manifest["parsed_ciks"])
        not_found = {c for s in manifest["stores"] for c in s["ciks_not_found_at_fetch"]} - parsed
        with_rows = set(calendar.cik)
        result: dict[str, Any] = dict(
            upper_bound=bound, network_used=False, rows=len(calendar), ciks_parsed=len(parsed),
            ciks_with_rows=len(with_rows), ciks_parsed_without_rows=len(parsed - with_rows),
            securities_in_scope=counts["securities_in_scope"], ciks_in_scope=len(scope),
            ciks_in_scope_parsed=len(scope & parsed), ciks_in_scope_with_rows=len(scope & with_rows),
            ciks_in_scope_not_found=len(scope & not_found), ciks_in_scope_missing=len(scope - parsed - not_found),
            rows_by_year=dict(sorted(Counter(calendar.accepted_at_utc.str[:4]).items())),
            time_source=dict(sorted(Counter(calendar.time_source).items())),
            header_check=dict(sorted(Counter(calendar.header_check).items())),
            public_later_than_acceptance=int((calendar.public_at_utc != calendar.accepted_at_utc).sum()),
            references=[compare_reference(calendar, r.resolve()) for r in references])
        out = trial.outside_every_checkout(root) / AUDIT_DIR
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "audit.json", result)
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None, *, transport: fetch_tool.Transport = fetch_tool.urllib_transport) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the calendar's directory, outside every checkout")
    parser.add_argument("--upper-bound", default=DEFAULT_UPPER_BOUND, help="last filing date requested or kept")
    parser.add_argument("--source-store", type=Path, action="append",
                        help="an earlier fetch directory (repeat; default: the known stores); the calendar's own "
                             "raw/ is always read last")
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER, help="the securities master (TICKERS export)")
    parser.add_argument("--category", action="append", help="master category in scope (repeat)")
    parser.add_argument("--exchange", action="append", help="master exchange in scope (repeat)")
    modes = parser.add_subparsers(dest="mode")
    planning = modes.add_parser("plan", allow_abbrev=False, help="list what is missing and what a fetch would ask (default)")
    planning.add_argument("--headers", action="store_true", help="estimate header requests as well")
    fetching = modes.add_parser("fetch", allow_abbrev=False, help="fetch the missing companies (the owner's word only)")
    fetching.add_argument("--user-agent-file", type=Path, required=True,
                          help="the owner's private file holding the SEC User-Agent (one line); never logged")
    fetching.add_argument("--cik-file", type=Path, help="default: <root>/plan/missing_ciks.txt")
    fetching.add_argument("--headers", action="store_true", help="also fetch the qualifying filings' headers")
    fetching.add_argument("--retry-invalid", action="store_true")
    fetching.add_argument("--requests-per-second", type=float, default=fetch_tool.MAX_REQUESTS_PER_SECOND)
    modes.add_parser("parse", allow_abbrev=False, help="build the calendar from every raw store")
    auditing = modes.add_parser("audit", allow_abbrev=False, help="coverage counts and reference comparisons")
    auditing.add_argument("--reference-parse", type=Path, action="append",
                          help="an earlier parse directory (repeat; default: the known parses)")
    args = parser.parse_args(argv)
    mode = args.mode or "plan"
    stores = args.source_store or list(DEFAULT_SOURCE_STORES)
    categories = tuple(args.category or DEFAULT_CATEGORIES)
    exchanges = tuple(args.exchange or DEFAULT_EXCHANGES)
    root = trial.outside_every_checkout(args.root)
    if mode == "plan":
        result = plan(root, master=args.master, stores=stores, bound=args.upper_bound, categories=categories,
                      exchanges=exchanges, headers=getattr(args, "headers", False))
        LOGGER.info("EARNINGS_CALENDAR_PLANNED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
        return 0
    if mode == "fetch":
        ciks = fetch_list(root, args.cik_file or root / PLAN_DIR / MISSING_FILE, stores)
        user_agent = fetch_tool.read_user_agent(args.user_agent_file)
        fetcher = fetch_tool.Fetcher(transport, user_agent, rate=args.requests_per_second)
        summary = fetch_missing(ciks, root / RAW_DIR, fetcher, args.upper_bound, headers=args.headers,
                                retry_invalid=args.retry_invalid)
        LOGGER.info("EARNINGS_CALENDAR_FETCHED", extra=summary)
        return 1 if summary.get("invalid_recorded") or summary.get("overflow_pages_not_found") else 0
    if mode == "parse":
        manifest = parse(root, stores=stores, bound=args.upper_bound)
        LOGGER.info("EARNINGS_CALENDAR_PARSED", extra=dict(rows=manifest["outputs"][CALENDAR_FILE]["rows"],
                                                           ciks=len(manifest["parsed_ciks"])))
        return 0
    result = audit(root, master=args.master, categories=categories, exchanges=exchanges,
                   references=args.reference_parse or list(DEFAULT_REFERENCE_PARSES))
    LOGGER.info("EARNINGS_CALENDAR_AUDITED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
