"""Point-in-time earnings-announcement calendar from SEC Form 8-K Item 2.02 filings, kept in one store.

One maintained research input: per company (keyed by the SEC's company number, the CIK), every Form 8-K that lists
Item 2.02 (Results of Operations and Financial Condition), with the instant it was accepted by EDGAR, the instant it
is treated as public, the first exchange session a trade could act on it, its accession number and where it came
from. Item 2.02 took effect on August 23, 2004 (``ITEM_202_START``); the calendar starts there.

What a row is, and is not:

* An Item 2.02 filing is an earnings-related disclosure, not always a scheduled quarterly release (pre-announcements
  and investor-day results are filed under it too), and it can follow the company's press release by minutes or more.
  The acceptance time is an upper bound on when the news was out, the safe side for a point-in-time reader.
* No row means no Item 2.02 Form 8-K, not no earnings. Left out by construction: amendments (``8-K/A``; the form must
  match ``8-K`` exactly), results furnished only under Items 7.01 or 8.01, and companies that never file Item 2.02
  (most foreign private issuers, which file 6-K). A company the calendar never parsed has no rows either:
  ``load_calendar`` therefore refuses a company it does not cover unless asked to list it.
* ``period_of_report`` is the report date the filer gave; it must not be used as the event date (it can fall days
  after the acceptance when the filing date rolls forward). A filing whose report date falls after the upper bound is
  left out even when it was accepted before it (incomplete at the edge, never early).

It reuses the EDGAR code of the earnings trial as it stands (``earnings_trial_edgar`` reads and checks the files,
``earnings_trial_edgar_fetch`` holds the paced SEC client and the resumable store). Those modules are imported, not
changed: the trial's provenance records name their code hashes, so moving code out of them would invalidate inputs
already parsed under a registered contract.

Stages (``python -m ai_trading.tools.earnings_calendar --config FILE <stage>``; the config file, kept outside the
repository, names the calendar root, the securities master, the earlier raw stores and earlier parses):

* ``plan`` (the default; no network): reads the securities master and every raw store on disk and writes, under
  ``<root>/plan/``, the companies in scope, which of them are already on disk, which are known not to exist at the
  SEC, which are missing (``missing_ciks.txt``), and what a fetch of the missing ones would request.
* ``fetch`` (network; run only on the owner's word): for the missing companies only, the submissions file, the
  overflow pages that can hold a filing inside the window, and a sample of filing headers (``--header-sample``,
  default ``DEFAULT_HEADER_SAMPLE``: the earliest, the middle and the latest qualifying filing inside the window), into
  ``<root>/raw/`` (the fetch tool's layout, paced and resumable). Each submissions body is cut to the rows inside the
  window before it is written (``bounded_extract``), so nothing dated after the upper bound is kept; the receipt (the
  SEC body's SHA-256 and size, the written file's SHA-256 and the bound) goes to ``raw/received.jsonl`` first, one
  line appended and synced per file. The User-Agent is read from ``--user-agent-file`` inside the fetch process, sent
  only to the SEC hosts, and never logged or written.
* ``parse`` (no network): every raw store into ``<root>/calendar/calendar.csv`` with ``sources.csv`` (every raw file
  read, with the SHA-256 of the bytes parsed) and ``manifest.json``. It holds the raw store's ``fetch.lock``, so it
  never runs beside a fetch. A company's files come from the first store that holds its main file; a company held by
  several stores is parsed from each and the rows must agree. It stops when a raw file changed since the last parse,
  when a file or company read last time is gone (unless ``--allow-removal``, recorded), when a fetched extract differs
  from its receipt or was cut at an earlier bound, and when ``calendar.csv`` sits without the manifest or sources its
  checks compare with (unless ``--rebuild``, recorded). A company with a compared header that disagrees with its JSON
  time is quarantined (rows withheld, reason in the manifest and the log, kept on every later parse); the parse
  finishes for every other company.
* ``audit`` (no network): coverage counts against the securities master, and a row-by-row comparison with earlier
  parses after checking their recorded hashes, into ``<root>/audit/audit.json``.

Rules, fixed by ``PARSER_VERSION`` and recorded in ``definition``:

* Window: a filing is kept when its acceptance falls on or after ``ITEM_202_START`` and its acceptance date, in UTC
  and in New York, and its period of report all fall on or before the upper bound (default ``DEFAULT_UPPER_BOUND``).
  The bound must precede ``HOLDOUT_YEAR_START`` and the research holdout of ``config/research_reset.json``.
* Acceptance instant: the submissions file's ``acceptanceDateTime`` read as UTC. Wherever the filing's own header is on
  disk in any store, its ``ACCEPTANCE-DATETIME`` (New York wall time) must give the same instant; any other result,
  including a JSON clock that reads New York time, quarantines the company. Each row says whether its
  company's reading was confirmed by a header for all of its rows, for a sample, or for none (``time_reading``).
* Public instant (``public_at_utc``): the acceptance, except that a filing accepted at or after 17:30:00 New York time
  (stamps are truncated to the second, so 17:30:00 may be later than 17:30) or on a day that is not a federal business
  day is treated as public at 06:00 New York time on the next federal business day (the earnings trial's conservative
  EDGAR dissemination reading; it can only delay). Federal closures by executive order count as business days, so such
  a filing can become "public" at 06:00 on a day EDGAR was closed: later than its acceptance, never earlier.
* First tradable session: the first New York Stock Exchange session whose regular open is strictly after the public
  instant. A release before the open trades that day; one during or after the session trades the next session. It
  never lets an order reach a session's opening auction before the news was public, at the cost of treating an
  intraday release as unknown until the next open.
* Point in time: ``load_calendar`` reads the stored file once, checks it against the manifest (and the caller's pinned
  hashes), refuses a manifest whose bound, definition, parser version or code differs from the running code, and
  returns only rows whose public instant is at or before the "as of" instant. Pin ``calendar_sha256`` (a re-parse of
  the same inputs keeps it), not the manifest's hash. Any edit to a file in ``CODE_FILES`` (``market_calendar.py``
  included) blocks reading until ``parse`` is rerun, which needs every raw store still on disk: keep them. A plain
  date as of means midnight New
  York at the start of that day, so a release at 07:00 that day is not included: pass a timezone-aware datetime for an
  intraday cut.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from importlib import metadata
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
PARSER_VERSION = "earnings_calendar_v2"
MANIFEST_SCHEMA = "earnings_calendar_manifest_v3"
FORMS = ("8-K",)
ITEMS = ("2.02",)
ITEM_202_START = "2004-08-23"  # Form 8-K Item 2.02 took effect on August 23, 2004
DEFAULT_UPPER_BOUND = "2025-12-31"
DEFAULT_CATEGORIES = ("Domestic Common Stock", "Domestic Common Stock Primary Class",
                      "Domestic Common Stock Secondary Class")
DEFAULT_EXCHANGES = ("NYSE", "NASDAQ", "NYSEMKT")
# Headers fetched per newly fetched company: the earliest, the middle and the latest qualifying filing in the window.
DEFAULT_HEADER_SAMPLE = 3
HEADER_BYTES_ESTIMATE = 4_000
# Every file whose code decides a row; the manifest records their hashes and the reader refuses a difference.
CODE_FILES = ("tools/earnings_calendar.py", "tools/earnings_trial_edgar.py", "tools/earnings_preannouncement_trial.py",
              "utils/market_calendar.py")
CALENDAR_LIBRARY = "pandas_market_calendars"
# An overflow page whose first filing date is this many days past the bound cannot hold an acceptance inside it: a
# filing accepted after 17:30, or before a long weekend, is dated a few business days after its acceptance at most.
PAGE_FILING_DATE_SLACK_DAYS = 7
RAW_DIR, PLAN_DIR, CALENDAR_DIR, AUDIT_DIR = "raw", "plan", "calendar", "audit"
CALENDAR_FILE, SOURCES_FILE, MANIFEST_FILE = "calendar.csv", "sources.csv", "manifest.json"
PARSE_STAMP_PLACEHOLDER = "this parse"
RECEIVED_FILE, MISSING_FILE, LOCK_FILE, FETCH_LOCK = "received.jsonl", "missing_ciks.txt", "calendar.lock", "fetch.lock"
CALENDAR_COLUMNS = ["cik", "accession", "form", "items", "period_of_report", "accepted_at_utc", "public_at_utc",
                    "first_tradable_session", "header_check", "time_reading", "source_store", "source_file",
                    "source_sha256", "header_sha256", "parser_version"]
SOURCE_COLUMNS = ["store", "file", "sha256", "bytes"]
TIME_READINGS = ("all", "sampled", "none")  # how many of a company's rows a header confirmed
COVERAGE_STATUSES = ("parsed", "quarantined", "not_found_at_fetch", "not_covered")
ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
STAMP = "%Y-%m-%dT%H:%M:%S+00:00"
CONFIG_KEYS = {"root", "master", "source_stores", "reference_parses"}


class TornReceipt(ValueError):
    """``received.jsonl`` ends in a partial line: a fetch stopped while recording a receipt."""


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


def calendar_library_version() -> str:
    return metadata.version(CALENDAR_LIBRARY)


def definition(bound: str) -> dict[str, Any]:
    """What a calendar built under this bound means, including the exchange-calendar library that dates sessions; its
    hash identifies the calendar."""
    return dict(parser_version=PARSER_VERSION, forms=list(FORMS), items=list(ITEMS), first_day=ITEM_202_START,
                upper_bound=bound, acceptance="submissions_json_utc_every_compared_header_must_agree",
                public="at_or_after_17_30_00_or_not_federal_business_day_next_federal_business_day_06_00",
                first_tradable_session="first_xnys_regular_open_strictly_after_public_instant",
                exchange_calendar=f"{CALENDAR_LIBRARY}=={calendar_library_version()}")


def definition_hash(bound: str) -> str:
    return hashlib.sha256(json.dumps(definition(bound), sort_keys=True).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {name: digest(REPOSITORY_ROOT / "ai_trading" / name) for name in CODE_FILES}


def edgar_settings(bound: str) -> edgar.EdgarSettings:
    """The trial parser's settings for this calendar: JSON times read as UTC, late rows dropped after loading (the
    earlier fetches hold whole files), the bound as the end of the window. The invalid-header limits are unused here:
    headers only check the JSON time."""
    return edgar.EdgarSettings(forms=FORMS, items=ITEMS, release_history_start=ITEM_202_START, development_end=bound,
                               holdout=trial.policy_holdout(REPOSITORY_ROOT), acceptance_time_basis="utc_instant",
                               rows_after_development_end="drop_after_loading_whole_file",
                               maximum_unexplained_offset_share=0.0, maximum_invalid_header_share=0.0,
                               maximum_invalid_headers_per_cik=0, co_registrant_filings="keep_under_every_cik",
                               contract_sha256=definition_hash(bound))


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
    when it was accepted at or after 17:30:00 New York time or on a day that is not a federal business day."""
    local = accepted.astimezone(NEW_YORK)
    if trial.is_federal_business_day(local.date()) and local.time() < trial.DISSEMINATION_CUTOFF:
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


# --- locks and receipts ---------------------------------------------------------------------------------------------

@contextmanager
def _exclusive(path: Path, label: str) -> Iterator[None]:
    """A non-blocking exclusive ``flock`` on ``path`` (created if absent) for the block; refused when held."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a")
    try:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another {label} holds {path}") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
    finally:
        stream.close()


def calendar_lock(root: Path) -> Any:
    """One parse or audit per calendar directory at a time."""
    return _exclusive(trial.outside_every_checkout(root) / LOCK_FILE, "calendar run")


def read_receipts(path: Path) -> dict[str, dict[str, Any]]:
    """The latest receipt per file from ``received.jsonl``. A final line without its newline is a torn receipt: it is
    reported, never skipped (the file it names may be on disk without a usable receipt)."""
    if not path.is_file():
        return {}
    text = path.read_bytes().decode("utf-8")
    if text and not text.endswith("\n"):
        raise TornReceipt(f"{path} ends in a partial line (a fetch stopped while recording a receipt): remove that last "
                          "line, delete the submissions file it names if it is on disk, and run the fetch again")
    receipts: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            raise TornReceipt(f"{path} line {number} is not a receipt; the file is damaged") from None
        receipts[str(entry["file"])] = entry
    return receipts


def append_receipt(path: Path, entry: dict[str, Any]) -> None:
    """One line appended with a single write on an append-only descriptor, then synced; a torn earlier line refuses."""
    read_receipts(path)
    line = (json.dumps(entry, sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(descriptor, line) != len(line):
            raise OSError(f"short write to {path}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


# --- raw stores -----------------------------------------------------------------------------------------------------

@dataclass
class RawStore:
    """A directory in the fetch tool's layout: ``submissions/``, optional ``headers/``, and its records. ``bounded``
    marks the calendar's own store, whose every submissions file must match a receipt."""

    path: Path
    bounded: bool = False
    mains: dict[str, Path] = field(default_factory=dict)
    pages: dict[str, Path] = field(default_factory=dict)
    headers: Path | None = None
    not_found: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    receipts: dict[str, dict[str, Any]] = field(default_factory=dict)


def open_store(path: Path, *, bounded: bool = False) -> RawStore:
    """A raw store read back: its files by CIK and its fetch records, checked against each other
    (``earnings_trial_edgar.fetch_records``). A store that does not exist yet is empty."""
    resolved = trial.local_data_directory(path, REPOSITORY_ROOT)
    store = RawStore(path=resolved, bounded=bounded)
    submissions = resolved / "submissions"
    if submissions.is_dir() and any(submissions.iterdir()):
        store.mains, store.pages = edgar.submission_files(submissions)
    if (resolved / "headers").is_dir():
        store.headers = resolved / "headers"
    if resolved.is_dir():
        records = edgar.fetch_records(resolved, set(store.mains), store.headers)
        store.not_found, store.invalid = records["ciks_not_found_at_fetch"], records["ciks_invalid_at_fetch"]
    store.receipts = read_receipts(resolved / RECEIVED_FILE)
    return store


def source_stores(root: Path, stores: list[Path]) -> list[tuple[Path, bool]]:
    """The given stores followed by the calendar's own (``bounded``); each named once."""
    own = trial.outside_every_checkout(root) / RAW_DIR
    paths = [p.resolve() for p in stores] + [own]
    if len(set(paths)) != len(paths):
        raise ValueError("a raw store is named twice (the calendar's own store is always read last)")
    return [(p, p == own) for p in paths]


def open_stores(root: Path, stores: list[Path]) -> list[RawStore]:
    return [open_store(path, bounded=bounded) for path, bounded in source_stores(root, stores)]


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


def _check_sample(header_sample: int | None) -> None:
    """``None`` asks for every qualifying header; a sample takes at least the earliest and the latest."""
    if header_sample is not None and (isinstance(header_sample, bool) or header_sample < 2):
        raise ValueError("the header sample must be at least 2 (the earliest and the latest filing in the window)")


def plan(root: Path, *, master: Path, stores: list[Path], bound: str, categories: tuple[str, ...],
         exchanges: tuple[str, ...], header_sample: int | None = DEFAULT_HEADER_SAMPLE,
         rate: float = fetch_tool.MAX_REQUESTS_PER_SECOND) -> dict[str, Any]:
    """Write ``plan/plan.json`` and ``plan/missing_ciks.txt``; nothing is requested. ``header_sample`` matches the
    fetch's (``None``: every qualifying header)."""
    bound = check_upper_bound(bound)
    _check_sample(header_sample)
    if not 0 < rate <= fetch_tool.MAX_REQUESTS_PER_SECOND:
        raise ValueError(f"requests per second must be in (0, {fetch_tool.MAX_REQUESTS_PER_SECOND:g}]")
    opened = open_stores(root, stores)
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
    per_company = stats["headers_per_company"] if header_sample is None else header_sample
    header_requests = round(len(missing) * per_company)
    total = len(missing) + pages + header_requests
    size = len(missing) * stats["main_mean_bytes"] + pages * stats["page_mean_bytes"] + header_requests * HEADER_BYTES_ESTIMATE
    result: dict[str, Any] = dict(
        upper_bound=bound, network_used=False, categories=list(categories), exchanges=list(exchanges),
        securities_in_scope=counts["securities_in_scope"], securities_without_cik=counts["securities_without_cik"],
        ciks_in_scope=len(scope), ciks_on_disk=len(scope & on_disk), ciks_in_calendar=len(scope & calendar_ciks),
        ciks_known_not_found=len(scope & not_found), ciks_known_invalid=len(scope & invalid), ciks_to_fetch=len(missing),
        stores=[str(s.path) for s in opened], store_statistics=stats,
        fetch_estimate=dict(hosts=["data.sec.gov"] + (["www.sec.gov"] if header_requests else []),
                            submissions_requests=len(missing), overflow_page_requests_estimated=pages,
                            header_sample="all" if header_sample is None else header_sample,
                            header_requests_at_most=header_requests, requests_estimated=total,
                            bytes_estimated=int(size), requests_per_second=rate,
                            hours_estimated=round(total / rate / 3600, 3),
                            basis="pages per company and mean file sizes of the stores on disk; a sample of N headers "
                                  f"per company is at most N requests; headers at {HEADER_BYTES_ESTIMATE} bytes; "
                                  "retries not counted"))
    out = trial.outside_every_checkout(root) / PLAN_DIR
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / MISSING_FILE, "".join(f"{cik}\n" for cik in missing))
    write_json(out / "plan.json", result)
    return result


# --- fetch ----------------------------------------------------------------------------------------------------------

class BoundedStore(fetch_tool.Store):
    """The fetch tool's store, except that a submissions body is cut to the window before it is written
    (``bounded_extract``) and its receipt (the SEC body's SHA-256 and size, the written file's SHA-256, the bound) is
    appended first. A receipt whose file never landed (a stop between the two) is harmless: the latest receipt of a
    file wins, and a file on disk without a matching receipt is refused by the parse."""

    def __init__(self, root: Path, bound: str):
        super().__init__(root)
        self.bound = bound
        self.received = self.root / RECEIVED_FILE
        self.receipts = read_receipts(self.received)

    def __enter__(self) -> BoundedStore:
        return self

    def check_on_disk(self, target: Path) -> None:
        """A submissions file already on disk must have its receipt, match it, and be cut at this bound or later."""
        if not target.is_file():
            return
        receipt = self.receipts.get(target.name)
        if receipt is None or receipt.get("written_sha256") != digest(target):
            raise ValueError(f"{target} has no matching receipt in {self.received}; delete the company's main file and "
                             "all its pages and fetch again")
        if str(receipt["upper_bound"]) < self.bound:
            raise ValueError(f"{target.name} was cut at {receipt['upper_bound']}, before the bound {self.bound}; delete "
                             "the company's main file and all its pages, then fetch again")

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
        append_receipt(self.received, entry)
        self.receipts[target.name] = entry
        super().write(target, text.encode())


def header_sample_rows(sources: list[Any], cik: str, bound: str, sample: int | None) -> list[str]:
    """Accessions of the qualifying filings inside the window whose headers are fetched, in acceptance order: all of
    them, or ``sample`` spread evenly from the earliest to the latest (both always included)."""
    first_day = edgar.header_first_day(ITEM_202_START)
    found: list[tuple[str, str]] = []
    for content in sources:
        columns = edgar.submission_columns(content, cik)
        for row in edgar.qualifying_rows(columns, FORMS, ITEMS, first_day, bound):
            found.append((str(columns["acceptanceDateTime"][row]), str(columns["accessionNumber"][row])))
    found.sort()
    if sample is None or len(found) <= sample:
        return [accession for _, accession in found]
    picks = sorted({round(i * (len(found) - 1) / (sample - 1)) for i in range(sample)})
    return [found[i][1] for i in picks]


def fetch_missing(ciks: list[str], raw_dir: Path, fetcher: fetch_tool.Fetcher, bound: str, *,
                  header_sample: int | None = DEFAULT_HEADER_SAMPLE, retry_invalid: bool = False) -> dict[str, int]:
    """Fetch the given companies' submissions, the overflow pages inside the window, and the headers of a sample of
    their qualifying filings inside the window (``header_sample``; ``None`` for all) into ``raw_dir``. Resumable: a
    file on disk, a known 404 and a recorded invalid body are not asked again (``earnings_trial_edgar_fetch``)."""
    bound = check_upper_bound(bound)
    _check_sample(header_sample)
    with BoundedStore(raw_dir, bound) as store:
        counts: Counter[str] = Counter()
        for cik in ciks:
            name = f"CIK{int(cik):010d}.json"
            main = store.submissions / name
            store.check_on_disk(main)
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
                store.check_on_disk(page)
                if fetch_tool._obtain(fetcher, store, fetch_tool.overflow_url(page_name), page, counts, "overflow_pages",
                                      f"overflow page {page_name} of CIK {cik}", fetch_tool.check_page(cik),
                                      dict(cik=cik, page=page_name), retry_invalid=retry_invalid):
                    sources.append(json.loads(page.read_text()))
            for accession in header_sample_rows(sources, cik, bound, header_sample):
                fetch_tool._obtain(fetcher, store, fetch_tool.header_url(cik, accession),
                                   store.headers / edgar.header_file_name(accession), counts, "headers",
                                   f"header of accession {accession} (CIK {cik})", fetch_tool.check_header(accession),
                                   dict(cik=cik, accession=accession), retry_invalid=retry_invalid)
            counts["ciks_done"] += 1
        summary = dict(sorted((counts + fetcher.counts).items()), invalid_recorded=len(store.invalid))
        write_json(store.root / "fetch_summary.json", summary)
        return summary


def fetch_incomplete(summary: dict[str, int]) -> bool:
    """True when a fetch left a company incomplete: a body recorded invalid, or an overflow page or a sampled header
    not found now or on an earlier run (the parse would refuse the company, or its times would go unconfirmed)."""
    return any(summary.get(key) for key in ("invalid_recorded", "overflow_pages_not_found",
                                            "overflow_pages_known_not_found", "headers_not_found",
                                            "headers_known_not_found"))


def fetch_list(root: Path, cik_file: Path, stores: list[Path]) -> list[str]:
    """The CIKs to fetch: the plan's list, refused when any of them is already on disk in another store."""
    ciks = fetch_tool.read_ciks(cik_file)
    held = {cik for path, bounded in source_stores(root, stores) if not bounded for cik in open_store(path).mains}
    again = sorted(set(ciks) & held, key=int)
    if again:
        raise ValueError(f"{len(again)} listed CIK(s) are already on disk in an earlier store; rerun plan (e.g. "
                         f"{again[0]}); the calendar never fetches a company twice")
    LOGGER.info("EARNINGS_CALENDAR_FETCH_LIST", extra=dict(ciks=len(ciks)))
    return ciks


# --- parse ----------------------------------------------------------------------------------------------------------

def _read(path: Path) -> tuple[bytes, str]:
    """A file's bytes and the SHA-256 of exactly those bytes: what is hashed is what is parsed."""
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _check_receipt(store: RawStore, path: Path, sha: str, bound: str) -> None:
    """A file of the calendar's own store must match its latest receipt and be cut at ``bound`` or later."""
    if not store.bounded:
        return
    receipt = store.receipts.get(path.name)
    if receipt is None:
        raise ValueError(f"{path} has no receipt in {store.path / RECEIVED_FILE}; a file the fetch did not write is "
                         "refused")
    if receipt.get("written_sha256") != sha:
        raise ValueError(f"{path} differs from the file the fetch wrote (sha256 differs from its receipt)")
    if str(receipt["upper_bound"]) < bound:
        raise ValueError(f"{path.name} in {store.path} was cut at {receipt['upper_bound']}, before the upper bound "
                         f"{bound}; delete the company's main file and all its pages, then fetch again")


def parse_company(store: RawStore, cik: str, settings: edgar.EdgarSettings, counts: Counter[str],
                  sources: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    """One company's qualifying filings from one store (main file, then each overflow page inside the window) in the
    trial parser's columns plus the source file and the hash of the bytes parsed. An absent page inside the window
    stops the parse."""
    main = store.mains[cik]
    bound = settings.development_end
    data, sha = _read(main)
    _check_receipt(store, main, sha, bound)
    payload = json.loads(data)
    needed, outside = pages_in_window(payload, cik, main.name, bound)
    counts["overflow_pages_outside_window"] += len(outside)
    absent = [name for name in needed if name not in store.pages]
    if absent:
        raise ValueError(f"{main.name} in {store.path} lists overflow page(s) inside the window that are not on disk: "
                         f"{', '.join(absent)}")
    frames = []
    for index, path in enumerate([main] + [store.pages[name] for name in needed]):
        if index:
            data, sha = _read(path)
            _check_receipt(store, path, sha, bound)
            payload = json.loads(data)
        sources.append((str(store.path), path.name, sha, len(data)))
        frame = edgar.parse_submission(cik, edgar.submission_columns(payload, cik), settings, counts)
        frames.append(frame.assign(source_store=str(store.path), source_file=path.name, source_sha256=sha))
        counts["files_read"] += 1
    result = pd.concat(frames, ignore_index=True)
    twice = result.accession[result.accession.duplicated()]
    if len(twice):
        raise ValueError(f"accession {twice.iloc[0]} appears twice for CIK {cik} in {store.path}")
    return result


def _header_instant(path: Path, accession: str) -> datetime:
    return edgar.new_york_instant(edgar.header_acceptance(path.read_bytes().decode("utf-8", errors="replace"), accession))


def header_index(stores: list[RawStore], counts: Counter[str]) -> dict[str, Path]:
    """Every header file on disk by accession, the first store's copy. A copy in a later store must give the same
    acceptance instant; a copy that differs only in its bytes (the SEC reformatted the file) is counted
    (``header_copies_differing_bytes``)."""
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
                if _header_instant(found[accession], accession) != _header_instant(path, accession):
                    raise ValueError(f"header copies of {accession} give different acceptance times: "
                                     f"{found[accession]} and {path}")
                counts["header_copies_differing_bytes"] += 1
            found.setdefault(accession, path)
    return found


def check_times(frame: pd.DataFrame, headers: dict[str, Path], classes: Counter[str],
                sources: list[tuple[str, str, str, int]], disagreements: dict[str, list[str]]) -> pd.DataFrame:
    """Each row's JSON time (UTC) against its filing header where one is on disk. A compared header that does not give
    the same instant (a JSON clock reading New York time, or any other gap) is recorded in ``disagreements`` under the
    company, which the parse then quarantines whole: its rows without a header would otherwise inherit an unchecked
    reading. Every header read is hash-tracked. Adds ``accepted``, ``header_check``, ``header_sha256`` and the company's
    ``time_reading``."""
    accepted, check, header_sha = [], [], []
    for cik, accession, text in zip(frame.cik, frame.accession, frame.accepted_at):
        json_instant = datetime.strptime(text, STAMP).replace(tzinfo=UTC)
        accepted.append(json_instant)
        path = headers.get(accession)
        if path is None:
            check.append("no_header")
            header_sha.append("")
            continue
        data, sha = _read(path)
        wall = edgar.header_acceptance(data.decode("utf-8", errors="replace"), accession)
        clock = edgar.json_clock_class(text[:19] + "Z", wall)
        classes[clock] += 1
        sources.append((str(path.parent.parent), path.name, sha, len(data)))
        header_sha.append(sha)
        if clock != "json_reads_utc" or edgar.new_york_instant(wall) != json_instant:
            disagreements.setdefault(str(cik), []).append(
                f"the header of {accession} gives {wall.isoformat()} New York time, which is not the JSON time {text} "
                f"read as UTC ({clock})")
            check.append("disagrees")
            continue
        check.append("agrees")
    result = frame.assign(accepted=accepted, header_check=check, header_sha256=header_sha)
    confirmed = result.groupby("cik").header_check.agg(lambda c: (c == "agrees").sum() / len(c))
    readings = {cik: "all" if share == 1 else "sampled" if share > 0 else "none" for cik, share in confirmed.items()}
    return result.assign(time_reading=result.cik.map(readings))


def _comparable(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    keys = ["accession", "form", "items", "accepted_at", "period_of_report"]
    return sorted(tuple(str(v) for v in row) for row in frame[keys].itertuples(index=False))


def _previous(directory: Path) -> tuple[dict[tuple[str, str], str], dict[str, Any]]:
    """The last parse's sources and manifest (empty when there was none)."""
    sources_path, manifest_path = directory / SOURCES_FILE, directory / MANIFEST_FILE
    if not sources_path.is_file() or not manifest_path.is_file():
        return {}, {}
    frame = pd.read_csv(sources_path, dtype=str, keep_default_na=False)
    return ({(s, f): h for s, f, h in zip(frame.store, frame.file, frame.sha256)},
            json.loads(manifest_path.read_text()))


def check_against_previous(directory: Path, source_frame: pd.DataFrame, parsed: list[str], bound: str, *,
                           allow_removal: bool) -> dict[str, Any]:
    """Raw files never change and never vanish: a file read last time with another hash stops the parse; a company
    parsed last time that is gone, or (under the same bound) a file read last time that was not read now, stops it
    unless ``allow_removal``, and is then recorded. Returns what was removed."""
    previous, manifest = _previous(directory)
    now = {(s, f): h for s, f, h in zip(source_frame.store, source_frame.file, source_frame.sha256)}
    changed = [key for key, sha in now.items() if previous.get(key, sha) != sha]
    if changed:
        raise ValueError(f"{len(changed)} raw file(s) changed since the last parse, e.g. {changed[0][1]} in "
                         f"{changed[0][0]}; raw files are never replaced: find out why before rebuilding")
    gone_ciks = sorted(set(manifest.get("parsed_ciks", [])) - set(parsed), key=int)
    gone_files = sorted(set(previous) - set(now)) if manifest.get("upper_bound") == bound else []
    if (gone_ciks or gone_files) and not allow_removal:
        example = f"CIK {gone_ciks[0]}" if gone_ciks else f"{gone_files[0][1]} in {gone_files[0][0]}"
        raise ValueError(f"{len(gone_ciks)} company(ies) and {len(gone_files)} raw file(s) read by the last parse are "
                         f"gone (e.g. {example}); restore them, or rebuild with --allow-removal, which is recorded")
    return dict(ciks=gone_ciks, files=[f"{s}/{f}" for s, f in gone_files])


def parse(root: Path, *, stores: list[Path], bound: str, allow_removal: bool = False,
          rebuild: bool = False) -> dict[str, Any]:
    """Build ``calendar/calendar.csv``, ``sources.csv`` and ``manifest.json`` from every raw store; no network. Holds
    the calendar lock and the calendar's raw store's fetch lock throughout.

    A company with any compared header that disagrees with its JSON time is quarantined: parsed, its files tracked, its
    rows withheld, the reason recorded in the manifest and logged; the parse finishes for every other company. A
    quarantine is kept on every later parse (deleting the header or the company's files is caught by the removal check).
    A calendar directory that holds ``calendar.csv`` without its manifest or sources (the history the change and removal
    checks read) is refused unless ``rebuild``, which is recorded."""
    bound = check_upper_bound(bound)
    settings = edgar_settings(bound)
    root = trial.outside_every_checkout(root)
    out = root / CALENDAR_DIR
    with calendar_lock(root), _exclusive(root / RAW_DIR / FETCH_LOCK, "fetch or parse"):
        history = [(out / name).is_file() for name in (MANIFEST_FILE, SOURCES_FILE)]
        without_history = (out / CALENDAR_FILE).is_file() and not all(history)
        if without_history and not rebuild:
            raise ValueError(f"{out} holds {CALENDAR_FILE} without its {MANIFEST_FILE} or {SOURCES_FILE}, so the change "
                             "and removal checks have nothing to compare with; restore them, or rebuild with --rebuild, "
                             "which is recorded")
        _, previous_manifest = _previous(out)
        opened = open_stores(root, stores)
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
                    again = parse_company(other, cik, settings, Counter(), sources)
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
        disagreements: dict[str, list[str]] = {}
        filings = check_times(filings, header_index(opened, counts), classes, sources, disagreements)
        quarantined = {cik: dict(reason=reasons[0], headers_disagreeing=len(reasons), since=PARSE_STAMP_PLACEHOLDER)
                       for cik, reasons in sorted(disagreements.items(), key=lambda item: int(item[0]))}
        for cik, entry in (previous_manifest.get("quarantined") or {}).items():
            if cik in quarantined:
                quarantined[cik]["since"] = entry["since"]
            else:  # sticky: the evidence may since have been deleted, but the quarantine is not lifted
                quarantined[cik] = dict(entry, carried_from_earlier_parse=True)
        built = datetime.now(UTC).strftime(STAMP)
        for entry in quarantined.values():
            if entry["since"] == PARSE_STAMP_PLACEHOLDER:
                entry["since"] = built
        if quarantined:
            LOGGER.warning("EARNINGS_CALENDAR_QUARANTINED", extra=dict(
                companies=len(quarantined), ciks=",".join(sorted(quarantined, key=int)[:20])))
        withheld = filings.cik.isin(set(quarantined))
        counts["rows_withheld_quarantine"] = int(withheld.sum())
        filings = filings[~withheld]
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
            header_check=filings.header_check, time_reading=filings.time_reading, source_store=filings.source_store,
            source_file=filings.source_file, source_sha256=filings.source_sha256,
            header_sha256=filings.header_sha256, parser_version=PARSER_VERSION))
        calendar = calendar.assign(order=calendar.cik.map(int)).sort_values(
            ["order", "accepted_at_utc", "accession"], kind="stable")[CALENDAR_COLUMNS].reset_index(drop=True)
        source_frame = pd.DataFrame(sorted(set(sources)), columns=SOURCE_COLUMNS)
        parsed = sorted(set(owner) | set(quarantined), key=int)
        removed = check_against_previous(out, source_frame, parsed, bound, allow_removal=allow_removal)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / CALENDAR_FILE, calendar)
        _write_csv(out / SOURCES_FILE, source_frame)
        readings = dict(zip(calendar.cik, calendar.time_reading))

        def company(cik: str) -> dict[str, str]:
            status = "quarantined" if cik in quarantined else "parsed"
            return dict(store=str(owner[cik].path) if cik in owner else "", status=status,
                        time_reading=readings.get(cik, "no_rows"))
        manifest = dict(
            schema=MANIFEST_SCHEMA, parser_version=PARSER_VERSION, definition=definition(bound),
            definition_sha256=definition_hash(bound), upper_bound=bound, network_used=False,
            built_at_utc=built, code_sha256=code_hashes(), rebuilt_without_history=without_history,
            stores=[dict(path=str(s.path), bounded=s.bounded, main_files=len(s.mains), overflow_pages=len(s.pages),
                         companies_taken=sum(1 for c in owner if owner[c] is s), ciks_not_found_at_fetch=s.not_found,
                         ciks_invalid_at_fetch=s.invalid) for s in opened],
            outputs={CALENDAR_FILE: dict(sha256=digest(out / CALENDAR_FILE), rows=len(calendar)),
                     SOURCES_FILE: dict(sha256=digest(out / SOURCES_FILE), rows=len(source_frame))},
            parsed_ciks=parsed,
            companies={cik: company(cik) for cik in parsed}, quarantined=quarantined,
            ciks_with_rows=int(calendar.cik.nunique()), header_clock_classes=dict(sorted(classes.items())),
            removal_allowed=allow_removal, removed=removed, counts=dict(sorted(counts.items())))
        write_json(out / MANIFEST_FILE, manifest)
    return manifest


def _write_csv(target: Path, frame: pd.DataFrame) -> None:
    partial = target.with_name(f".{target.name}.partial")
    frame.to_csv(partial, index=False)
    os.replace(partial, target)


# --- read -----------------------------------------------------------------------------------------------------------

def read_manifest(root: Path) -> tuple[dict[str, Any], str]:
    """The calendar's manifest and the SHA-256 of its bytes, refused unless its bound passes ``check_upper_bound`` and
    its schema, parser version, definition and code hashes are those of the running code (else: rerun parse)."""
    data, sha = _read(root.resolve() / CALENDAR_DIR / MANIFEST_FILE)
    manifest: dict[str, Any] = json.loads(data)
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("parser_version") != PARSER_VERSION:
        raise ValueError(f"the calendar manifest is not a {MANIFEST_SCHEMA} / {PARSER_VERSION} manifest; rerun parse")
    bound = check_upper_bound(str(manifest.get("upper_bound")))
    if manifest.get("definition_sha256") != definition_hash(bound) or manifest.get("definition") != definition(bound):
        raise ValueError("the calendar was built under another definition (parser rules or exchange-calendar library "
                         f"version; now {CALENDAR_LIBRARY}=={calendar_library_version()}); rerun parse to rebuild it")
    stale = sorted(name for name, sha256 in code_hashes().items() if (manifest.get("code_sha256") or {}).get(name) != sha256)
    if stale:
        raise ValueError(f"the calendar was built by other code ({', '.join(stale)} differ); rerun parse to rebuild it")
    if digest(root.resolve() / CALENDAR_DIR / SOURCES_FILE) != manifest["outputs"][SOURCES_FILE]["sha256"]:
        raise ValueError("sources.csv is not the file the parse wrote (sha256 differs); rerun parse")
    return manifest, sha


@dataclass(frozen=True)
class CalendarRead:
    """What ``load_calendar`` returns: the rows public as of the cut, the coverage of every requested company, and the
    hashes a trial pins."""

    rows: pd.DataFrame
    coverage: pd.DataFrame  # cik, status (COVERAGE_STATUSES), store, time_reading
    as_of_utc: datetime
    calendar_sha256: str
    manifest_sha256: str
    definition_sha256: str


def as_of_instant(as_of: date | datetime) -> datetime:
    """A date is midnight New York at the start of that day; a datetime (``pd.Timestamp`` included) must carry its time
    zone."""
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("an as-of datetime must carry a time zone")
        return as_of.astimezone(UTC)
    return datetime.combine(as_of, time(0), NEW_YORK).astimezone(UTC)


def load_calendar(as_of: date | datetime, *, root: Path, ciks: set[str], allow_uncovered: bool = False,
                  allow_unconfirmed_times: bool = False, expected_calendar_sha256: str | None = None,
                  expected_manifest_sha256: str | None = None) -> CalendarRead:
    """The rows of ``ciks`` whose public instant is at or before ``as_of`` (``as_of_instant``).

    No row means no Item 2.02 Form 8-K, not no earnings, and only for a company the calendar covers. A requested company
    that was never parsed (``not_covered``), that the SEC had no submissions file for (``not_found_at_fetch``) or whose
    headers disagreed with its JSON times (``quarantined``, rows withheld) is refused, unless ``allow_uncovered``, when
    it is listed in ``coverage`` with no rows. A company with rows but no header that confirmed its times
    (``time_reading`` ``none``) is refused unless ``allow_unconfirmed_times``. The stored file is read once and its hash
    checked against the manifest and, when given, the caller's pinned hashes: pin ``calendar_sha256``, which a re-parse
    of the same inputs keeps; the manifest's hash changes with every parse. An as-of past the end of the upper bound's
    day in New York is refused: the calendar holds nothing after it."""
    if not ciks:
        raise ValueError("name the companies (ciks): the calendar covers only the companies it parsed")
    manifest, manifest_sha = read_manifest(root)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ValueError(f"the calendar manifest is not the pinned one ({manifest_sha} != {expected_manifest_sha256})")
    data, calendar_sha = _read(root.resolve() / CALENDAR_DIR / CALENDAR_FILE)
    if calendar_sha != manifest["outputs"][CALENDAR_FILE]["sha256"]:
        raise ValueError("calendar.csv is not the file the parse wrote (sha256 differs); rerun parse")
    if expected_calendar_sha256 is not None and calendar_sha != expected_calendar_sha256:
        raise ValueError(f"calendar.csv is not the pinned file ({calendar_sha} != {expected_calendar_sha256})")
    cutoff = as_of_instant(as_of)
    end = datetime.combine(date.fromisoformat(manifest["upper_bound"]) + timedelta(days=1), time(0), NEW_YORK)
    if cutoff > end:
        raise ValueError(f"as of {cutoff.isoformat()} is after the calendar's upper bound {manifest['upper_bound']}; "
                         "rows after it were never kept, so the answer would be incomplete")
    wanted = sorted({str(int(c)) for c in ciks}, key=int)
    companies = manifest["companies"]
    not_found = {c for s in manifest["stores"] for c in s["ciks_not_found_at_fetch"]}
    coverage = pd.DataFrame(dict(
        cik=wanted,
        status=[companies[c]["status"] if c in companies else "not_found_at_fetch" if c in not_found else "not_covered"
                for c in wanted],
        store=[companies.get(c, {}).get("store", "") for c in wanted],
        time_reading=[companies.get(c, {}).get("time_reading", "") for c in wanted]))
    uncovered = coverage[coverage.status != "parsed"]
    if len(uncovered) and not allow_uncovered:
        missing = uncovered[uncovered.status == "not_covered"].cik.tolist()
        absent = uncovered[uncovered.status == "not_found_at_fetch"].cik.tolist()
        held = uncovered[uncovered.status == "quarantined"].cik.tolist()
        raise ValueError(f"{len(missing)} requested company(ies) were never parsed (e.g. {missing[:3]}), {len(absent)} "
                         f"had no SEC submissions file (e.g. {absent[:3]}) and {len(held)} are quarantined because a "
                         f"header disagreed with their JSON times (e.g. {held[:3]}); no row would look like no "
                         "announcement. Pass allow_uncovered=True to get them listed in coverage instead")
    unconfirmed = coverage[(coverage.status == "parsed") & (coverage.time_reading == "none")].cik.tolist()
    if unconfirmed and not allow_unconfirmed_times:
        raise ValueError(f"{len(unconfirmed)} requested company(ies) have rows whose JSON times no header confirmed (e.g. "
                         f"{unconfirmed[:3]}); fetch their sampled headers, or pass allow_unconfirmed_times=True")
    frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    public = pd.to_datetime(frame.public_at_utc, utc=True, format="ISO8601")
    keep = (public <= pd.Timestamp(cutoff)) & frame.cik.isin(set(coverage.cik[coverage.status == "parsed"]))
    return CalendarRead(rows=frame[keep].reset_index(drop=True), coverage=coverage, as_of_utc=cutoff,
                        calendar_sha256=calendar_sha, manifest_sha256=manifest_sha,
                        definition_sha256=str(manifest["definition_sha256"]))


# --- audit ----------------------------------------------------------------------------------------------------------

def compare_reference(calendar: pd.DataFrame, reference: Path) -> dict[str, Any]:
    """An earlier parse's ``filings.csv``, checked against its provenance record, compared row by row with the
    calendar over that parse's companies and window."""
    record = json.loads((reference / "filings_provenance.json").read_text())
    output = (record.get("outputs") or {}).get("filings") or {}
    if output.get("file") != "filings.csv":
        raise ValueError(f"{reference}/filings_provenance.json names no filings.csv")
    data, sha = _read(reference / "filings.csv")
    if sha != output.get("sha256"):
        raise ValueError(f"{reference}/filings.csv is not the file its parser recorded (sha256 differs)")
    parsed, _ = trial.edgar_coverage(record, reference)
    details = record.get("details") or {}
    first, last = str(details["release_history_start"]), str(details["development_end"])
    theirs = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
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
    with calendar_lock(root):
        manifest, manifest_sha = read_manifest(root)
        bound = manifest["upper_bound"]
        data, calendar_sha = _read(root.resolve() / CALENDAR_DIR / CALENDAR_FILE)
        if calendar_sha != manifest["outputs"][CALENDAR_FILE]["sha256"]:
            raise ValueError("calendar.csv is not the file the parse wrote (sha256 differs); rerun parse")
        calendar = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        scope, counts = scope_ciks(master, bound, categories, exchanges)
        parsed = set(manifest["parsed_ciks"])
        not_found = {c for s in manifest["stores"] for c in s["ciks_not_found_at_fetch"]} - parsed
        with_rows = set(calendar.cik)
        result: dict[str, Any] = dict(
            upper_bound=bound, network_used=False, calendar_sha256=calendar_sha, manifest_sha256=manifest_sha,
            rows=len(calendar), ciks_parsed=len(parsed),
            ciks_with_rows=len(with_rows), ciks_parsed_without_rows=len(parsed - with_rows),
            securities_in_scope=counts["securities_in_scope"], ciks_in_scope=len(scope),
            ciks_in_scope_parsed=len(scope & parsed), ciks_in_scope_with_rows=len(scope & with_rows),
            ciks_in_scope_not_found=len(scope & not_found), ciks_in_scope_missing=len(scope - parsed - not_found),
            rows_by_year=dict(sorted(Counter(calendar.accepted_at_utc.str[:4]).items())),
            header_check=dict(sorted(Counter(calendar.header_check).items())),
            time_reading_companies=dict(sorted(Counter(c["time_reading"] for c in manifest["companies"].values()).items())),
            quarantined=len(manifest["quarantined"]),
            public_later_than_acceptance=int((calendar.public_at_utc != calendar.accepted_at_utc).sum()),
            references=[compare_reference(calendar, r.resolve()) for r in references])
        out = trial.outside_every_checkout(root) / AUDIT_DIR
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "audit.json", result)
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def read_config(path: Path | None) -> dict[str, Any]:
    """The private configuration (JSON, kept outside the repository): ``root``, ``master``, ``source_stores`` and
    ``reference_parses`` as paths; any of them may be given on the command line instead."""
    if path is None:
        return {}
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError(f"{path} must be a JSON object with only the keys {sorted(CONFIG_KEYS)}")
    return config


def main(argv: list[str] | None = None, *, transport: fetch_tool.Transport = fetch_tool.urllib_transport) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="private JSON configuration outside the repository")
    parser.add_argument("--root", type=Path, help="the calendar's directory, outside every checkout")
    parser.add_argument("--upper-bound", default=DEFAULT_UPPER_BOUND, help="last filing date requested or kept")
    parser.add_argument("--source-store", type=Path, action="append",
                        help="an earlier fetch directory (repeat); the calendar's own raw/ is always read last")
    parser.add_argument("--master", type=Path, help="the securities master export (plan and audit)")
    parser.add_argument("--category", action="append", help="master category in scope (repeat)")
    parser.add_argument("--exchange", action="append", help="master exchange in scope (repeat)")
    parser.add_argument("--reference-parse", type=Path, action="append", help="an earlier parse directory (audit)")
    sample = argparse.ArgumentParser(add_help=False)
    sample.add_argument("--header-sample", type=int, default=DEFAULT_HEADER_SAMPLE,
                        help=f"headers per new company, at least 2 (default {DEFAULT_HEADER_SAMPLE})")
    sample.add_argument("--all-headers", action="store_true", help="every qualifying header instead of a sample")
    modes = parser.add_subparsers(dest="mode")
    modes.add_parser("plan", parents=[sample], allow_abbrev=False,
                     help="list what is missing and what a fetch would ask (default)")
    fetching = modes.add_parser("fetch", parents=[sample], allow_abbrev=False,
                                help="fetch the missing companies (the owner's word only)")
    fetching.add_argument("--user-agent-file", type=Path, required=True,
                          help="the owner's private file holding the SEC User-Agent (one line); never logged")
    fetching.add_argument("--cik-file", type=Path, help="default: <root>/plan/missing_ciks.txt")
    fetching.add_argument("--retry-invalid", action="store_true")
    fetching.add_argument("--requests-per-second", type=float, default=fetch_tool.MAX_REQUESTS_PER_SECOND)
    parsing = modes.add_parser("parse", allow_abbrev=False, help="build the calendar from every raw store")
    parsing.add_argument("--allow-removal", action="store_true",
                         help="accept companies or files read last time that are gone (recorded in the manifest)")
    parsing.add_argument("--rebuild", action="store_true",
                         help="build although calendar.csv sits without its manifest or sources (recorded)")
    modes.add_parser("audit", allow_abbrev=False, help="coverage counts and reference comparisons")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    mode = args.mode or "plan"
    if args.root is None and "root" not in config:
        raise ValueError("give --root or a --config naming root")
    root = trial.outside_every_checkout(args.root or Path(config["root"]))
    stores = args.source_store if args.source_store is not None else [Path(p) for p in config.get("source_stores", [])]
    master = args.master or (Path(config["master"]) if "master" in config else None)
    categories = tuple(args.category or DEFAULT_CATEGORIES)
    exchanges = tuple(args.exchange or DEFAULT_EXCHANGES)
    header_sample = None if getattr(args, "all_headers", False) else getattr(args, "header_sample", DEFAULT_HEADER_SAMPLE)
    if mode in ("plan", "audit") and master is None:
        raise ValueError(f"{mode} needs the securities master: --master or a --config naming master")
    if mode == "plan" and master is not None:
        result = plan(root, master=master, stores=stores, bound=args.upper_bound, categories=categories,
                      exchanges=exchanges, header_sample=header_sample)
        LOGGER.info("EARNINGS_CALENDAR_PLANNED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
        return 0
    if mode == "fetch":
        ciks = fetch_list(root, args.cik_file or root / PLAN_DIR / MISSING_FILE, stores)
        user_agent = fetch_tool.read_user_agent(args.user_agent_file)
        fetcher = fetch_tool.Fetcher(transport, user_agent, rate=args.requests_per_second)
        summary = fetch_missing(ciks, root / RAW_DIR, fetcher, args.upper_bound, header_sample=header_sample,
                                retry_invalid=args.retry_invalid)
        LOGGER.info("EARNINGS_CALENDAR_FETCHED", extra=summary)
        return 1 if fetch_incomplete(summary) else 0
    if mode == "parse":
        manifest = parse(root, stores=stores, bound=args.upper_bound, allow_removal=args.allow_removal,
                         rebuild=args.rebuild)
        LOGGER.info("EARNINGS_CALENDAR_PARSED", extra=dict(rows=manifest["outputs"][CALENDAR_FILE]["rows"],
                                                           ciks=len(manifest["parsed_ciks"]),
                                                           quarantined=len(manifest["quarantined"])))
        return 0
    if master is None:
        raise ValueError("audit needs the securities master")
    references = args.reference_parse if args.reference_parse is not None else [
        Path(p) for p in config.get("reference_parses", [])]
    result = audit(root, master=master, categories=categories, exchanges=exchanges, references=references)
    LOGGER.info("EARNINGS_CALENDAR_AUDITED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
