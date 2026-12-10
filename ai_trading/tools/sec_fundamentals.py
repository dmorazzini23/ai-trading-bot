"""Point-in-time company fundamentals from the SEC's Financial Statement Data Sets (FSDS), kept in one private store.

One research input: every numeric fact the SEC extracted from XBRL financial statements (10-K, 10-Q, 20-F, 40-F and
their amendments), per filing, as filed, keyed by the SEC company number (CIK) and the filing's accession number, with
the instant the filing was accepted by EDGAR and the instant it is treated as public. A restatement is a new row under
the later filing; nothing is overwritten. Source: the quarterly zips ``{YYYY}q{N}.zip`` (``sub.txt``, ``num.txt``,
``tag.txt``, ``pre.txt``) at ``FSDS_URL``, and the EDGAR quarterly full-index files ``xbrl.idx`` and ``form.idx`` as
the coverage denominator.

Stages (``python -m ai_trading.tools.sec_fundamentals [--config FILE] [--root DIR] <stage>``; the root, outside every
checkout, holds everything; the private config file may name ``root`` and ``time_references``):

* ``plan`` (the default; no network): the exact files a fetch would request (``planned_files``: one FSDS zip, one
  ``xbrl.idx`` and one ``form.idx`` per quarter from ``--first-quarter``, default ``DEFAULT_FIRST_QUARTER``, to the
  last quarter that ends on or before the upper bound), their URLs (all on ``SEC_HOST``), which are already on disk with
  a matching receipt, and the size figures of the scoping report, into ``<root>/plan/plan.json``.
* ``fetch`` (network; run only on the owner's word): the planned files not yet on disk, one process (a lock), paced
  (default ``DEFAULT_REQUESTS_PER_SECOND``), resumable. Each body is streamed to ``raw/tmp/``, checked (a zip with the
  four tables; an index that is not an HTML page), its receipt (URL, SHA-256, size, Last-Modified, ETag, bound) is
  appended and synced to ``raw/received.jsonl``, and only then is it moved into place. Redirects are refused, proxies
  are bypassed, every URL is checked against the two allowed shapes on ``SEC_HOST`` and the bound before it is asked
  (``check_url``: a 2026 file is impossible), and any reply from another URL stops the run. A 403 or a 429 stops the run
  at once; 500/502/503/504 and broken connections are retried a few times with backoff. A 404 is recorded and the run
  ends with exit 1. The User-Agent is read from ``--user-agent-file`` inside the fetch process into the request header
  only: it is never logged, written, or put into an error message.
* ``build`` (no network): every planned zip into ``<root>/store/``. Streaming: each zip is opened once, hashed through
  that same descriptor and checked against its receipt, and its tables are read as streams of the archive; ``num.txt``
  is read row by row and written in batches of ``DEFAULT_BATCH_ROWS`` rows, so memory is bounded by the batch and by
  one quarter's ``sub.txt`` (a few thousand filings), never by the size of ``num.txt`` (about 150 MB of Python objects
  at the default batch, whatever the file size). Every table's header must hold exactly the documented columns and
  every row exactly that many fields; anything else stops the build, naming the file and line.
* ``audit`` (no network): coverage of the stored filings against ``xbrl.idx`` and ``form.idx`` by quarter and form,
  the size and filing counts of every quarter against its neighbours (the 2025q2 and 2025q4 files the scoping report
  calls undersized are named), duplicate facts within a filing, restatements across filings, and unit and scale
  anomalies for ``AUDIT_TAGS``, into ``<root>/audit/audit.json`` (private: it names companies).

The rules, fixed by ``PARSER_VERSION`` and recorded in ``definition``:

* Acceptance instant: ``sub.accepted`` (``2014-01-02 16:31:00`` or with ``.0``; its time zone is not documented) is
  read as New York wall time, the EDGAR clock, which is the safe side: if the field were UTC this reading is 4 or 5
  hours late, never early. Of the two readings a daylight-saving change allows, the later is taken, and
  ``ACCEPTED_SLACK_SECONDS`` are added in case the field is truncated to the minute. The reading is checked on real
  data at build: every filing that also appears in a submissions JSON store of the earnings work (``--time-reference``;
  their ``acceptanceDateTime`` is UTC, confirmed by filing headers there) is compared; ``acceptance_check`` records the
  classes, a company with any filing whose instant here would be earlier than the JSON's is quarantined (its facts are
  withheld by the reader, the quarantine is kept on later builds), and the check is ``confirmed`` only when at least
  ``MIN_ACCEPTANCE_COMPARISONS`` filings were compared and at least ``ACCEPTANCE_CONFIRM_SHARE`` of them agree with the
  New York reading. The reader refuses a store whose check is ``refuted``, and one that is ``unchecked`` unless asked.
* Public instant: the earnings calendar's rule, imported (``earnings_calendar.public_instant``): the acceptance, except
  that a filing accepted at or after 17:30:00 New York time or on a day that is not a federal business day is treated
  as public at 06:00 New York time on the next federal business day.
* Kept filings: a filing whose public instant falls on or before the end of the upper bound's day in New York and whose
  filing date is on or before the bound; any other is dropped and only counted. A filing listed in two zips is kept
  from the earlier zip.
* Kept facts: ``num.txt`` rows with empty ``segments`` (no dimensions) and empty ``coreg`` (the consolidated entity)
  and a nonempty value; the others are counted per zip. Kept per fact: CIK, accession, form, acceptance instant, fiscal
  year and period (``fy``, ``fp``) and the balance-sheet date (``period``), tag, version, ``custom`` (the version is the
  accession: a company's own tag), ``ddate`` (period end, rounded to a month end by the SEC), ``qtrs`` (duration in
  quarters, 0 for an instant), unit, value (exact, four decimals), and the source zip, its SHA-256 and the line.
* Never read: ``prevrpt`` (set when a filing is later amended) and the EDGAR-derived company fields of ``sub.txt``
  (name, SIC, addresses, former names), which describe the company as of the file's build, not the filing. Only the
  columns in ``SUB_FIELDS_READ`` are read.

Reading: ``load_fundamentals(as_of, root=..., ciks=..., tags=...)`` checks the manifest against the running code (schema,
definition, code hashes of ``CODE_FILES``) and every file it reads against the manifest (each read once and hashed from
the same bytes), refuses an ``as_of`` after the end of the bound's day or before the window starts, and returns for
each (company, tag, own-tag flag, period end, duration, unit) the latest value and the first-reported value among the
filings public at or before ``as_of``, never anything later, with explicit coverage of every requested company (one
with no filing in the store, or quarantined, is refused unless ``allow_uncovered``) and the hashes a trial pins
(``store_sha256``: a rebuild of the same inputs by the same code keeps it). Facts known only before the first quarter
of the window are not in the store: early in the window "latest known" can miss a value filed before it.

Any edit to a file in ``CODE_FILES`` blocks reading until ``build`` is rerun, which needs the raw zips: keep them.

Seams left for later work, not done here: mapping CIKs to the licensed price file's securities; discrete quarters
derived from year-to-date values; ratios; any special handling of IFRS filers (their facts are stored as filed).

FORMAT ASSUMPTIONS, NOT VERIFIED ON A REAL FILE (the scoping work could not download one); each fails loudly if wrong:
``FSDS_MEMBERS`` and ``FSDS_OPTIONAL_MEMBERS``, ``SUB_COLUMNS``, ``NUM_COLUMNS``, ``TAG_COLUMNS``, ``PRE_COLUMNS``,
tab-separated UTF-8 without quoting and with a header row, ``ACCEPTED_TEXT``, ``YYYYMMDD`` dates, ``FY_TEXT``,
``FP_TEXT``, ``VALUE_TEXT``, ``QTRS_TEXT``, every ``num.txt`` accession present in the same zip's ``sub.txt``, and the
index layouts (``XBRL_INDEX_HEADER``, ``FORM_INDEX_HEADER``, ``INDEX_FILENAME``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools.earnings_calendar import (
    _exclusive,
    append_receipt,
    as_of_instant,
    public_instant,
    read_receipts,
)
from ai_trading.tools.earnings_trial_edgar_fetch import CONNECTION_ERRORS, FetchRefused, RefuseRedirects
from ai_trading.tools.registered_strategy_trial import digest, write_json
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START, NEW_YORK

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PARSER_VERSION = "sec_fundamentals_v1"
MANIFEST_SCHEMA = "sec_fundamentals_manifest_v1"
DEFAULT_FIRST_QUARTER = "2014q1"
FIRST_FSDS_YEAR = 2009
DEFAULT_UPPER_BOUND = "2025-12-31"
# Every file whose code decides a stored value or what the reader returns; the manifest records their hashes.
CODE_FILES = ("tools/sec_fundamentals.py", "tools/earnings_calendar.py", "tools/earnings_preannouncement_trial.py")

SEC_HOST = "www.sec.gov"
FSDS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{quarter}.zip"
INDEX_URL = "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{number}/{name}"
FSDS_URL_SHAPE = re.compile(r"https://www\.sec\.gov/files/dera/data/financial-statement-data-sets/(\d{4})q([1-4])\.zip")
INDEX_URL_SHAPE = re.compile(r"https://www\.sec\.gov/Archives/edgar/full-index/(\d{4})/QTR([1-4])/(?:xbrl|form)\.idx")
KINDS = ("fsds", "xbrl_index", "form_index")
DEFAULT_REQUESTS_PER_SECOND = 2.0
MAX_REQUESTS_PER_SECOND = 5.0  # half the SEC's published limit of 10 per second
STOP_STATUSES = (403, 429)
RETRY_STATUSES = (500, 502, 503, 504)
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 30.0
REQUEST_TIMEOUT_SECONDS = 120.0
CHUNK_BYTES = 1 << 20
MAX_BYTES = {"fsds": 600 << 20, "xbrl_index": 300 << 20, "form_index": 300 << 20}
# From the scoping report (sizes read on the SEC listing page on 2026-12-10, not by this tool); index sizes unknown.
SCOPING_SIZES_MB = {"fsds_2014q1_to_2025q4_total": 4347.5, "fsds_2016q1_to_2025q4_total": 3673.7,
                    "fsds_2025q1": 121.85, "fsds_2025q2": 75.32, "fsds_2025q3": 121.92, "fsds_2025q4": 62.78}
SCOPING_UNDERSIZED = ("2025q2", "2025q4")

# --- the documented tables (MUST BE VERIFIED ON THE FIRST REAL FILE) ---
FSDS_MEMBERS = ("sub.txt", "num.txt", "tag.txt", "pre.txt")
FSDS_OPTIONAL_MEMBERS = ("readme.htm",)
SUB_COLUMNS = ("adsh", "cik", "name", "sic", "countryba", "stprba", "cityba", "zipba", "bas1", "bas2", "baph",
               "countryma", "stprma", "cityma", "zipma", "mas1", "mas2", "countryinc", "stprinc", "ein", "former",
               "changed", "afs", "wksi", "fye", "form", "period", "fy", "fp", "filed", "accepted", "prevrpt", "detail",
               "instance", "nciks", "aciks")
SUB_FIELDS_READ = ("adsh", "cik", "form", "period", "fy", "fp", "filed", "accepted")
NUM_COLUMNS = ("adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value", "footnote")
TAG_COLUMNS = ("tag", "version", "custom", "abstract", "datatype", "iord", "crdr", "tlabel", "doc")
PRE_COLUMNS = ("adsh", "report", "line", "stmt", "inpth", "rfile", "tag", "version", "plabel", "negating")
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")
CIK_TEXT = re.compile(r"\d{1,10}")
ACCEPTED_TEXT = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.0{1,6})?")
YYYYMMDD = re.compile(r"\d{8}")
FY_TEXT = re.compile(r"(?:\d{4})?")
FP_TEXT = re.compile(r"[A-Za-z0-9]{0,8}")
QTRS_TEXT = re.compile(r"\d{1,3}")
VALUE_TEXT = re.compile(r"-?\d{1,30}(?:\.\d{1,4})?")
ACCEPTED_SLACK_SECONDS = 60
DEFAULT_BATCH_ROWS = 100_000
MIN_ACCEPTANCE_COMPARISONS = 500
ACCEPTANCE_CONFIRM_SHARE = 0.99
ACCEPTANCE_CLASSES = ("new_york_wall_time", "reads_utc", "later_other", "earlier")
XBRL_INDEX_HEADER = "CIK|Company Name|Form Type|Date Filed|Filename"
FORM_INDEX_HEADER = re.compile(r"Form Type +Company Name +CIK +Date Filed +File Name")
INDEX_FILENAME = re.compile(r"edgar/data/(\d{1,10})/(\d{10}-\d{2}-\d{6})\.txt")
ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
QUARTER_TEXT = re.compile(r"(\d{4})q([1-4])")

# Core us-gaap tags (names from the scoping report, unverified) and the unit each is expected in, for the audit.
AUDIT_TAGS = {"Assets": "USD", "Liabilities": "USD", "StockholdersEquity": "USD", "Revenues": "USD",
              "NetIncomeLoss": "USD", "NetCashProvidedByUsedInOperatingActivities": "USD",
              "EarningsPerShareBasic": "USD/shares", "EarningsPerShareDiluted": "USD/shares",
              "WeightedAverageNumberOfSharesOutstandingBasic": "shares", "CommonStockSharesOutstanding": "shares"}
SCALE_JUMP = 900.0
DEFAULT_AUDIT_SHARDS = 4
AUDIT_EXAMPLES = 20

RAW_DIR, PLAN_DIR, STORE_DIR, AUDIT_DIR, TMP_DIR = "raw", "plan", "store", "audit", "tmp"
RECEIVED_FILE, FETCH_LOCK, LOCK_FILE, MANIFEST_FILE = "received.jsonl", "fetch.lock", "fundamentals.lock", "manifest.json"
SUBMISSIONS_FILE, FACTS_DIR = "submissions.parquet", "facts"
CONFIG_KEYS = {"root", "time_references"}
COVERAGE_STATUSES = ("visible", "none_visible_yet", "quarantined", "not_in_store")
STAMP = "%Y-%m-%dT%H:%M:%S+00:00"
TIMESTAMP = pa.timestamp("s", tz="UTC")
VALUE_TYPE = pa.decimal128(38, 4)
SUBMISSION_SCHEMA = pa.schema([
    ("cik", pa.int64()), ("adsh", pa.string()), ("form", pa.string()), ("accepted_text", pa.string()),
    ("accepted_utc", TIMESTAMP), ("public_utc", TIMESTAMP), ("filed", pa.date32()), ("period", pa.date32()),
    ("fy", pa.int32()), ("fp", pa.string()), ("source_file", pa.string()), ("source_sha256", pa.string()),
    ("source_line", pa.int64())])
FACT_SCHEMA = pa.schema([
    ("cik", pa.int64()), ("adsh", pa.string()), ("form", pa.string()), ("accepted_utc", TIMESTAMP),
    ("fy", pa.int32()), ("fp", pa.string()), ("period", pa.date32()), ("tag", pa.string()), ("version", pa.string()),
    ("custom", pa.bool_()), ("ddate", pa.date32()), ("qtrs", pa.int32()), ("uom", pa.string()), ("value", VALUE_TYPE),
    ("source_file", pa.string()), ("source_sha256", pa.string()), ("source_line", pa.int64())])
FACT_KEY = ["cik", "tag", "custom", "ddate", "qtrs", "uom"]


# --- window ---------------------------------------------------------------------------------------------------------

def parse_quarter(text: str) -> tuple[int, int]:
    match = QUARTER_TEXT.fullmatch(str(text))
    if match is None:
        raise ValueError(f"a quarter is written like 2014q1: {text!r}")
    year, number = int(match.group(1)), int(match.group(2))
    if year < FIRST_FSDS_YEAR:
        raise ValueError(f"the data sets start in {FIRST_FSDS_YEAR}: {text}")
    return year, number


def quarter_name(year: int, number: int) -> str:
    return f"{year}q{number}"


def quarter_first_day(year: int, number: int) -> date:
    return date(year, 3 * number - 2, 1)


def quarter_last_day(year: int, number: int) -> date:
    return (date(year + 1, 1, 1) if number == 4 else date(year, 3 * number + 1, 1)) - timedelta(days=1)


def check_upper_bound(bound: str, first_quarter: str = DEFAULT_FIRST_QUARTER, root: Path = REPOSITORY_ROOT) -> str:
    """The upper bound: an ISO date before 2026 and before the research holdout, on or after the end of the first
    quarter. Nothing filed after it is requested or kept."""
    if not ISO_DAY.fullmatch(str(bound)):
        raise ValueError(f"upper bound must be an ISO date (YYYY-MM-DD): {bound!r}")
    day = date.fromisoformat(bound)
    holdout = trial.policy_holdout(root)
    if not bound < HOLDOUT_YEAR_START or not bound < holdout[0]:
        raise ValueError(f"upper bound {bound} must fall before {HOLDOUT_YEAR_START} and before the research holdout "
                         f"{holdout[0]}..{holdout[1]}; nothing after it is ever requested or kept")
    if day < quarter_last_day(*parse_quarter(first_quarter)):
        raise ValueError(f"upper bound {bound} falls before the end of the first quarter {first_quarter}")
    return bound


def window_quarters(first_quarter: str, bound: str) -> list[str]:
    """Every quarter from ``first_quarter`` whose last day falls on or before ``bound``."""
    year, number = parse_quarter(first_quarter)
    last = date.fromisoformat(check_upper_bound(bound, first_quarter))
    found = []
    while quarter_last_day(year, number) <= last:
        found.append(quarter_name(year, number))
        year, number = (year + 1, 1) if number == 4 else (year, number + 1)
    return found


def bound_end(bound: str) -> datetime:
    """The end of the bound's day in New York, as a UTC instant."""
    return datetime.combine(date.fromisoformat(bound) + timedelta(days=1), datetime.min.time(), NEW_YORK).astimezone(UTC)


def window_start(first_quarter: str) -> datetime:
    return datetime.combine(quarter_first_day(*parse_quarter(first_quarter)), datetime.min.time(),
                            NEW_YORK).astimezone(UTC)


def definition(bound: str, first_quarter: str) -> dict[str, Any]:
    """What a store built under this window means; its hash identifies the rules."""
    return dict(parser_version=PARSER_VERSION, source="sec_financial_statement_data_sets",
                first_quarter=first_quarter, upper_bound=bound, quarters=window_quarters(first_quarter, bound),
                accepted=f"sub_accepted_as_new_york_wall_time_later_of_two_dst_readings_plus_{ACCEPTED_SLACK_SECONDS}s",
                public="earnings_calendar_public_instant_at_or_after_17_30_00_or_not_federal_business_day_"
                       "next_federal_business_day_06_00",
                kept_filings="public_instant_on_or_before_end_of_bound_day_new_york_and_filed_on_or_before_bound_"
                             "first_zip_wins",
                kept_facts="segments_empty_and_coreg_empty_and_value_nonempty",
                custom="version_equals_adsh", sub_fields_read=list(SUB_FIELDS_READ),
                acceptance_check=dict(minimum=MIN_ACCEPTANCE_COMPARISONS, confirm_share=ACCEPTANCE_CONFIRM_SHARE),
                reader_key=FACT_KEY)


def definition_hash(bound: str, first_quarter: str) -> str:
    return hashlib.sha256(json.dumps(definition(bound, first_quarter), sort_keys=True).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {name: digest(REPOSITORY_ROOT / "ai_trading" / name) for name in CODE_FILES}


# --- plan -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PlannedFile:
    kind: str
    quarter: str
    url: str
    name: str  # the path under raw/, also the receipt's key


def planned_files(first_quarter: str, bound: str) -> list[PlannedFile]:
    """One FSDS zip, one ``xbrl.idx`` and one ``form.idx`` per quarter of the window, every URL checked."""
    files = []
    for quarter in window_quarters(first_quarter, bound):
        year, number = parse_quarter(quarter)
        files.append(PlannedFile("fsds", quarter, FSDS_URL.format(quarter=quarter), f"fsds/{quarter}.zip"))
        for kind, name in (("xbrl_index", "xbrl.idx"), ("form_index", "form.idx")):
            files.append(PlannedFile(kind, quarter, INDEX_URL.format(year=year, number=number, name=name),
                                     f"full-index/{year}/QTR{number}/{name}"))
    for planned in files:
        check_url(planned.url, bound)
    return files


def check_url(url: str, bound: str) -> None:
    """Only the two planned URL shapes on ``SEC_HOST`` over https, for a quarter that ends on or before ``bound`` and
    lies before 2026, whatever the bound says."""
    match = FSDS_URL_SHAPE.fullmatch(url) or INDEX_URL_SHAPE.fullmatch(url)
    if match is None:
        raise ValueError(f"not a planned SEC file URL: {url}")
    year, number = int(match.group(1)), int(match.group(2))
    last = quarter_last_day(year, number).isoformat()
    if not last < HOLDOUT_YEAR_START or not last <= bound:
        raise ValueError(f"{url} covers a quarter ending {last}, after the upper bound {bound} or in 2026; refused")


def _raw(root: Path) -> Path:
    return trial.outside_every_checkout(root) / RAW_DIR


def disk_status(raw: Path, planned: PlannedFile, receipts: dict[str, dict[str, Any]]) -> str:
    """``on_disk`` (the receipt's size matches; the hash is checked by build), ``missing``, ``on_disk_without_receipt``
    or ``on_disk_size_differs``."""
    path = raw / planned.name
    if not path.is_file():
        return "missing"
    receipt = receipts.get(planned.name)
    if receipt is None:
        return "on_disk_without_receipt"
    return "on_disk" if int(receipt["bytes"]) == path.stat().st_size else "on_disk_size_differs"


def plan(root: Path, *, bound: str = DEFAULT_UPPER_BOUND, first_quarter: str = DEFAULT_FIRST_QUARTER,
         rate: float = DEFAULT_REQUESTS_PER_SECOND) -> dict[str, Any]:
    """Write ``plan/plan.json``; nothing is requested."""
    bound = check_upper_bound(bound, first_quarter)
    if not 0 < rate <= MAX_REQUESTS_PER_SECOND:
        raise ValueError(f"requests per second must be in (0, {MAX_REQUESTS_PER_SECOND:g}]")
    raw = _raw(root)
    receipts = read_receipts(raw / RECEIVED_FILE)
    files = planned_files(first_quarter, bound)
    rows = [dict(kind=f.kind, quarter=f.quarter, url=f.url, name=f.name, status=disk_status(raw, f, receipts))
            for f in files]
    statuses = Counter(row["status"] for row in rows)
    missing = sum(1 for row in rows if row["status"] == "missing")
    result: dict[str, Any] = dict(
        upper_bound=bound, first_quarter=first_quarter, network_used=False,
        quarters=window_quarters(first_quarter, bound), files=len(rows),
        files_by_kind=dict(sorted(Counter(f.kind for f in files).items())),
        hosts=sorted({urlsplit(f.url).hostname or "" for f in files}), statuses=dict(sorted(statuses.items())),
        requests_to_fetch=missing, requests_per_second=rate, minimum_seconds_of_pacing=round(missing / rate, 1),
        latest_quarter=files[-1].quarter if files else None,
        size_figures_from_scoping_report_mb=SCOPING_SIZES_MB,
        size_note="FSDS sizes as listed by the SEC on 2026-12-10 per the scoping report; the index files' sizes were "
                  "not measured (form.idx lists every EDGAR filing of a quarter and may be tens of MB each)",
        planned=rows)
    write_json(trial.outside_every_checkout(root) / PLAN_DIR / "plan.json", result)
    return result


# --- fetch ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Reply:
    status: int
    url: str
    headers: dict[str, str]  # lower-case names
    chunks: Iterable[bytes]


Transport = Callable[[str, dict[str, str]], AbstractContextManager[Reply]]


@contextmanager
def urllib_transport(url: str, headers: dict[str, str]) -> Iterator[Reply]:
    """One HTTPS GET with the standard library: no proxy (``ProxyHandler({})``: the request goes to the SEC host
    itself), no redirect (``RefuseRedirects`` stops the run), the body streamed in chunks. An HTTP error status is
    returned, not raised."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RefuseRedirects)
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        response = opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        try:
            yield Reply(int(error.code), error.geturl(), {k.lower(): v for k, v in error.headers.items()}, ())
        finally:
            error.close()
        return
    with response:
        yield Reply(int(response.status), response.geturl(), {k.lower(): v for k, v in response.headers.items()},
                    iter(lambda: response.read(CHUNK_BYTES), b""))


def read_user_agent(path: Path) -> str:
    """The owner's SEC User-Agent: one nonblank line of printable ASCII naming a contact address. Errors never quote
    the path or the text (an operator may pass the agent itself by mistake)."""
    if not path.is_file():
        raise ValueError("the file given to --user-agent-file does not exist; the owner supplies it")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("the User-Agent file must hold exactly one nonblank line")
    agent = lines[0]
    if not agent.isascii() or not agent.isprintable() or "@" not in agent:
        raise ValueError("the User-Agent must be printable ASCII naming the requester and a contact email")
    return agent


@dataclass(frozen=True)
class Download:
    sha256: str
    size: int
    last_modified: str
    etag: str


class Fetcher:
    """Paced GETs to ``SEC_HOST`` with the owner's User-Agent, streamed to disk; counts requests and replies, never the
    agent."""

    def __init__(self, transport: Transport, user_agent: str, *, rate: float = DEFAULT_REQUESTS_PER_SECOND,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 max_attempts: int = MAX_ATTEMPTS, backoff: float = BACKOFF_SECONDS):
        if not 0 < rate <= MAX_REQUESTS_PER_SECOND:
            raise ValueError(f"the request rate must be above 0 and at most {MAX_REQUESTS_PER_SECOND:g} per second")
        if not user_agent.strip():
            raise ValueError("the owner's User-Agent is required")
        self._transport, self._headers = transport, {"User-Agent": user_agent}
        self._interval, self._clock, self._sleep = 1.0 / rate, clock, sleep
        self._max_attempts, self._backoff = max_attempts, backoff
        self._last: float | None = None
        self.counts: Counter[str] = Counter()

    def _pace(self) -> None:
        now = self._clock()
        if self._last is not None and now - self._last < self._interval:
            self._sleep(self._interval - (now - self._last))
        self._last = self._clock()

    def download(self, url: str, partial: Path, *, max_bytes: int, label: str) -> Download | None:
        """The body of a 200 reply streamed into ``partial``; ``None`` for a 404. A 403 or 429 stops the run at once;
        500/502/503/504, a broken connection or a short body is retried within ``max_attempts``; anything else, a reply
        from another URL, a compressed or oversized body, stops the run, naming ``label``."""
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname != SEC_HOST:
            raise ValueError(f"only https requests to {SEC_HOST} are made: {url}")
        for attempt in range(self._max_attempts):
            self._pace()
            self.counts["requests"] += 1
            try:
                with self._transport(url, dict(self._headers)) as reply:
                    self.counts[f"status_{reply.status}"] += 1
                    if reply.url != url:
                        raise FetchRefused(f"{label}: the reply came from {reply.url}, not the URL asked; refused")
                    if reply.status in STOP_STATUSES:
                        raise FetchRefused(f"{label}: the SEC replied {reply.status}; the run stops (rate limit or a "
                                           "refused User-Agent). Wait at least ten minutes and check the User-Agent "
                                           "before running again")
                    if reply.status == 404:
                        return None
                    if reply.status == 200:
                        result = self._stream(reply, partial, max_bytes, label)
                        if result is not None:
                            return result
                    elif reply.status not in RETRY_STATUSES:
                        raise FetchRefused(f"{label}: the SEC replied {reply.status}; not retried")
                    LOGGER.warning("SEC_FUNDAMENTALS_FETCH_RETRY", extra=dict(target=label, status=reply.status,
                                                                              attempt=attempt + 1))
            except CONNECTION_ERRORS as error:
                self.counts["connection_errors"] += 1
                LOGGER.warning("SEC_FUNDAMENTALS_FETCH_RETRY", extra=dict(target=label, error=type(error).__name__,
                                                                          attempt=attempt + 1))
            if attempt + 1 < self._max_attempts:
                self._sleep(self._backoff * 2 ** attempt)
        partial.unlink(missing_ok=True)
        raise FetchRefused(f"{label}: no complete reply after {self._max_attempts} attempts; stop and try later")

    def _stream(self, reply: Reply, partial: Path, max_bytes: int, label: str) -> Download | None:
        """The body written to ``partial`` and hashed as written; ``None`` when it is shorter than its declared
        length (a dropped connection: retried)."""
        encoding = reply.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise FetchRefused(f"{label}: the reply is {encoding}-encoded; only the file's own bytes are accepted")
        declared = reply.headers.get("content-length")
        if declared is not None and (not declared.strip().isdigit() or int(declared) > max_bytes):
            raise FetchRefused(f"{label}: declared length {declared!r} is not a size up to {max_bytes} bytes")
        partial.parent.mkdir(parents=True, exist_ok=True)
        hasher, size = hashlib.sha256(), 0
        try:
            with partial.open("wb") as stream:
                for chunk in reply.chunks:
                    size += len(chunk)
                    if size > max_bytes:
                        raise FetchRefused(f"{label}: the body exceeds {max_bytes} bytes; refused")
                    hasher.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        except FetchRefused:
            partial.unlink(missing_ok=True)
            raise
        if declared is not None and size != int(declared):
            self.counts["short_bodies"] += 1
            partial.unlink(missing_ok=True)
            return None
        return Download(hasher.hexdigest(), size, reply.headers.get("last-modified", ""), reply.headers.get("etag", ""))


def check_body(kind: str, path: Path) -> None:
    """The structure only, so that a file the build will refuse can still be inspected: a zip that holds the four
    tables, or an index that is text, not an HTML page."""
    if kind == "fsds":
        try:
            with zipfile.ZipFile(path) as archive:
                check_members(archive.namelist(), path.name)
        except zipfile.BadZipFile as error:
            raise ValueError(f"not a zip archive: {error}") from None
        return
    with path.open("rb") as stream:
        start = stream.read(512).lstrip()
    if not start or start[:1] == b"<":
        raise ValueError("the index body is empty or an HTML page")


def check_members(names: list[str], label: str) -> None:
    unexpected = sorted(set(names) - set(FSDS_MEMBERS) - set(FSDS_OPTIONAL_MEMBERS))
    absent = sorted(set(FSDS_MEMBERS) - set(names))
    if unexpected or absent or len(set(names)) != len(names):
        raise ValueError(f"{label} must hold {', '.join(FSDS_MEMBERS)} (and optionally {', '.join(FSDS_OPTIONAL_MEMBERS)}) "
                         f"once each; unexpected {unexpected}, absent {absent}")


def _verify_receipt(path: Path, receipt: dict[str, Any] | None, label: str) -> str:
    """The file's SHA-256, refused unless it matches its latest receipt in hash and size."""
    if receipt is None:
        raise ValueError(f"{label} is on disk without a receipt in {RECEIVED_FILE}; a file the fetch did not write is "
                         "refused: delete it and fetch again")
    sha = digest(path)
    if sha != receipt.get("sha256") or path.stat().st_size != int(receipt.get("bytes", -1)):
        raise ValueError(f"{label} differs from the file the fetch wrote (sha256 or size differs from its receipt)")
    return sha


def fetch(root: Path, fetcher: Fetcher, *, bound: str = DEFAULT_UPPER_BOUND,
          first_quarter: str = DEFAULT_FIRST_QUARTER) -> dict[str, Any]:
    """Fetch every planned file not yet on disk into ``<root>/raw/`` (see the module docstring). Resumable: a file on
    disk is checked against its receipt and never asked again."""
    bound = check_upper_bound(bound, first_quarter)
    files = planned_files(first_quarter, bound)
    raw = _raw(root)
    raw.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    not_found: list[str] = []
    with _exclusive(raw / FETCH_LOCK, "fetch or build"):
        receipts = read_receipts(raw / RECEIVED_FILE)
        for planned in files:
            check_url(planned.url, bound)
            target = raw / planned.name
            if target.exists():
                _verify_receipt(target, receipts.get(planned.name), planned.name)
                counts["already_on_disk"] += 1
                continue
            partial = raw / TMP_DIR / (planned.name.replace("/", "__") + ".partial")
            result = fetcher.download(planned.url, partial, max_bytes=MAX_BYTES[planned.kind], label=planned.name)
            if result is None:
                counts["not_found"] += 1
                not_found.append(planned.name)
                LOGGER.warning("SEC_FUNDAMENTALS_FETCH_NOT_FOUND", extra=dict(file=planned.name))
                continue
            try:
                check_body(planned.kind, partial)
            except ValueError as error:
                partial.unlink(missing_ok=True)
                raise FetchRefused(f"{planned.name}: {error}") from None
            entry = dict(file=planned.name, url=planned.url, sha256=result.sha256, bytes=result.size,
                         last_modified=result.last_modified, etag=result.etag, upper_bound=bound,
                         received_at_utc=datetime.now(UTC).strftime(STAMP))
            append_receipt(raw / RECEIVED_FILE, entry)
            receipts[planned.name] = entry
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, target)
            directory = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            counts["fetched"] += 1
            counts["bytes_fetched"] += result.size
            LOGGER.info("SEC_FUNDAMENTALS_FETCHED_FILE", extra=dict(file=planned.name, bytes=result.size))
        summary: dict[str, Any] = dict(sorted((counts + fetcher.counts).items()), not_found=not_found,
                                       planned=len(files), upper_bound=bound)
        write_json(raw / "fetch_summary.json", summary)
    return summary


# --- build ----------------------------------------------------------------------------------------------------------

def accepted_instant(wall: datetime) -> datetime:
    """The conservative instant of an acceptance stamp read as New York wall time: the later of the two readings a
    daylight-saving change allows (a repeated hour: the second; a skipped one: the standard-time reading), plus
    ``ACCEPTED_SLACK_SECONDS``."""
    readings = [wall.replace(tzinfo=NEW_YORK, fold=fold).astimezone(UTC) for fold in (0, 1)]
    return max(readings) + timedelta(seconds=ACCEPTED_SLACK_SECONDS)


def _day(text: str, label: str) -> date:
    if not YYYYMMDD.fullmatch(text):
        raise ValueError(f"{label}: not a YYYYMMDD date: {text!r}")
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        raise ValueError(f"{label}: not a valid date: {text!r}") from None


def _table(archive: zipfile.ZipFile, member: str, columns: tuple[str, ...], label: str) -> tuple[Iterator[list[str]], dict[str, int], IO[bytes]]:
    """A member's rows as a stream, after its header was checked to hold exactly ``columns`` (in any order, once
    each). Tab-separated UTF-8 without quoting."""
    raw = archive.open(member)
    text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
    reader = csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
    header = next(reader, None)
    if header is None or len(header) != len(set(header)) or set(header) != set(columns):
        raw.close()
        found = None if header is None else sorted(header)
        raise ValueError(f"{label}/{member}: the header must hold exactly {sorted(columns)}; found {found}")
    return reader, {name: i for i, name in enumerate(header)}, raw


def read_submissions(archive: zipfile.ZipFile, label: str, sha: str, bound: str, seen: dict[str, str],
                     counts: Counter[str]) -> tuple[pa.Table, dict[str, str]]:
    """The zip's ``sub.txt``: kept filings as a table in ``SUBMISSION_SCHEMA`` order, and the accessions dropped with
    their reason (``after_bound`` or ``in_earlier_file``). Only ``SUB_FIELDS_READ`` are read."""
    reader, index, raw = _table(archive, "sub.txt", SUB_COLUMNS, label)
    width, end = len(SUB_COLUMNS), bound_end(bound)
    columns: dict[str, list[Any]] = {name: [] for name in SUBMISSION_SCHEMA.names}
    dropped: dict[str, str] = {}
    listed: set[str] = set()
    with raw:
        for line, row in enumerate(reader, start=2):
            where = f"{label}/sub.txt line {line}"
            if len(row) != width:
                raise ValueError(f"{where}: {len(row)} fields, the header has {width}")
            adsh, cik, form = row[index["adsh"]], row[index["cik"]], row[index["form"]]
            if not ACCESSION.fullmatch(adsh) or not CIK_TEXT.fullmatch(cik) or int(cik) == 0 or not form.strip():
                raise ValueError(f"{where}: accession {adsh!r}, cik {cik!r} or form {form!r} is malformed")
            if adsh in listed:
                raise ValueError(f"{where}: accession {adsh} is listed twice in sub.txt")
            listed.add(adsh)
            counts["submissions_read"] += 1
            if adsh in seen:
                dropped[adsh] = "in_earlier_file"
                counts["submissions_in_earlier_file"] += 1
                continue
            accepted_text = row[index["accepted"]]
            match = ACCEPTED_TEXT.fullmatch(accepted_text)
            if match is None:
                raise ValueError(f"{where}: accepted {accepted_text!r} is not like 2014-01-02 16:31:00[.0]")
            accepted = accepted_instant(datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S"))
            filed = _day(row[index["filed"]], f"{where} filed")
            public = public_instant(accepted)
            if public > end or filed.isoformat() > bound:
                dropped[adsh] = "after_bound"
                counts["submissions_after_bound"] += 1
                continue
            fy, fp, period = row[index["fy"]], row[index["fp"]], row[index["period"]]
            if not FY_TEXT.fullmatch(fy) or not FP_TEXT.fullmatch(fp):
                raise ValueError(f"{where}: fy {fy!r} or fp {fp!r} is malformed")
            for name, value in (("cik", int(cik)), ("adsh", adsh), ("form", form), ("accepted_text", accepted_text),
                                ("accepted_utc", accepted), ("public_utc", public), ("filed", filed),
                                ("period", _day(period, f"{where} period") if period else None),
                                ("fy", int(fy) if fy else None), ("fp", fp), ("source_file", label),
                                ("source_sha256", sha), ("source_line", line)):
                columns[name].append(value)
            counts["submissions_kept"] += 1
    table = pa.table(columns, schema=SUBMISSION_SCHEMA)
    return table, dropped


def _fact_batch(submissions: pa.Table, rows: dict[str, list[Any]], label: str, sha: str) -> pa.RecordBatch:
    """A batch of kept ``num.txt`` rows joined to their filing's fields by position."""
    picked = submissions.take(pa.array(rows["sub"], pa.int64()))
    adsh = picked.column("adsh").combine_chunks()
    version = pa.array(rows["version"], pa.string())
    count = len(rows["sub"])
    arrays = [picked.column("cik").combine_chunks(), adsh, picked.column("form").combine_chunks(),
              picked.column("accepted_utc").combine_chunks(), picked.column("fy").combine_chunks(),
              picked.column("fp").combine_chunks(), picked.column("period").combine_chunks(),
              pa.array(rows["tag"], pa.string()), version, pc.equal(version, adsh),
              pa.array(rows["ddate"], pa.date32()), pa.array(rows["qtrs"], pa.int32()),
              pa.array(rows["uom"], pa.string()), pa.array(rows["value"], pa.string()).cast(VALUE_TYPE),
              pa.array([label] * count, pa.string()), pa.array([sha] * count, pa.string()),
              pa.array(rows["line"], pa.int64())]
    return pa.RecordBatch.from_arrays(arrays, schema=FACT_SCHEMA)


def write_facts(archive: zipfile.ZipFile, label: str, sha: str, submissions: pa.Table, dropped: dict[str, str],
                target: Path, counts: Counter[str], batch_rows: int) -> int:
    """Stream ``num.txt`` into the facts partition ``target`` (written to a partial file, then moved), ``batch_rows``
    rows at a time. Returns the number of facts kept."""
    position = {adsh: i for i, adsh in enumerate(submissions.column("adsh").to_pylist())}
    reader, index, raw = _table(archive, "num.txt", NUM_COLUMNS, label)
    width = len(NUM_COLUMNS)
    i_adsh, i_tag, i_version, i_ddate, i_qtrs, i_uom, i_segments, i_coreg, i_value = (
        index[name] for name in ("adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value"))
    days: dict[str, date] = {}
    names = ("sub", "tag", "version", "ddate", "qtrs", "uom", "value", "line")
    rows: dict[str, list[Any]] = {name: [] for name in names}
    partial = target.with_name(f".{target.name}.partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with raw, pq.ParquetWriter(partial, FACT_SCHEMA, compression="zstd") as writer:
        for line, row in enumerate(reader, start=2):
            if len(row) != width:
                raise ValueError(f"{label}/num.txt line {line}: {len(row)} fields, the header has {width}")
            counts["num_rows"] += 1
            adsh = row[i_adsh]
            sub = position.get(adsh)
            if sub is None:
                reason = dropped.get(adsh)
                if reason is None:
                    raise ValueError(f"{label}/num.txt line {line}: accession {adsh!r} is not in the zip's sub.txt")
                counts[f"facts_{reason}"] += 1
                continue
            if row[i_segments]:
                counts["facts_dimensional"] += 1
                continue
            if row[i_coreg]:
                counts["facts_coregistrant"] += 1
                continue
            value = row[i_value]
            if not value:
                counts["facts_value_empty"] += 1
                continue
            tag, version, uom, qtrs, ddate = row[i_tag], row[i_version], row[i_uom], row[i_qtrs], row[i_ddate]
            if not VALUE_TEXT.fullmatch(value) or not QTRS_TEXT.fullmatch(qtrs) or not tag or not version or not uom:
                raise ValueError(f"{label}/num.txt line {line}: value {value!r}, qtrs {qtrs!r}, tag, version or unit "
                                 "is malformed")
            day = days.get(ddate)
            if day is None:
                day = days[ddate] = _day(ddate, f"{label}/num.txt line {line} ddate")
            for name, item in zip(names, (sub, tag, version, day, int(qtrs), uom, value, line)):
                rows[name].append(item)
            if len(rows["sub"]) >= batch_rows:
                writer.write_batch(_fact_batch(submissions, rows, label, sha))
                kept += len(rows["sub"])
                rows = {name: [] for name in names}
        if rows["sub"]:
            writer.write_batch(_fact_batch(submissions, rows, label, sha))
            kept += len(rows["sub"])
    os.replace(partial, target)
    counts["facts_kept"] += kept
    return kept


def read_zip(path: Path, receipt: dict[str, Any] | None, quarter: str, bound: str, seen: dict[str, str],
             facts_target: Path, batch_rows: int, *, previous_sha: str | None = None,
             accept_changed: bool = False) -> tuple[pa.Table, Counter[str], str, int]:
    """One zip: opened once, hashed through that descriptor and checked against its receipt and against the hash the
    last build read (before anything is written), then read from the same descriptor (what is hashed is parsed)."""
    label = f"{quarter}.zip"
    counts: Counter[str] = Counter()
    if receipt is None:
        raise ValueError(f"{label} is on disk without a receipt; a file the fetch did not write is refused")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        size = stream.tell()
        if sha != receipt.get("sha256") or size != int(receipt.get("bytes", -1)):
            raise ValueError(f"{label} differs from the file the fetch wrote (sha256 or size differs from its receipt)")
        if previous_sha is not None and sha != previous_sha and not accept_changed:
            raise ValueError(f"{label} differs from the zip the last build read; the SEC re-posts files: find out why, "
                             "then rebuild with --accept-changed-sources (recorded)")
        stream.seek(0)
        try:
            archive = zipfile.ZipFile(stream)
        except zipfile.BadZipFile as error:
            raise ValueError(f"{label} is not a zip archive: {error}") from None
        with archive:
            check_members(archive.namelist(), label)
            for member, columns in (("tag.txt", TAG_COLUMNS), ("pre.txt", PRE_COLUMNS)):
                _table(archive, member, columns, label)[2].close()
            submissions, dropped = read_submissions(archive, label, sha, bound, seen, counts)
            kept = write_facts(archive, label, sha, submissions, dropped, facts_target, counts, batch_rows)
    return submissions, counts, sha, kept


def reference_times(references: list[Path], wanted: set[str]) -> tuple[dict[str, str], Counter[str]]:
    """``acceptanceDateTime`` (UTC text) of every wanted accession found in submissions JSON stores (each a directory
    holding ``submissions/``, the earnings fetch layout). The first store that lists an accession wins."""
    found: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for reference in references:
        directory = reference.resolve() / "submissions"
        if not directory.is_dir():
            raise ValueError(f"time reference {reference} holds no submissions/ directory")
        mains, pages = edgar.submission_files(directory)
        files = [(cik, path) for cik, path in mains.items()]
        files += [(str(int(match.group(1))), path) for name, path in pages.items()
                  if (match := edgar.OVERFLOW_PAGE.fullmatch(name)) is not None]
        for cik, path in sorted(files, key=lambda item: item[1].name):
            columns = edgar.submission_columns(json.loads(path.read_bytes()), cik)
            counts["reference_files_read"] += 1
            for accession, stamp in zip(columns["accessionNumber"], columns["acceptanceDateTime"]):
                if accession in wanted and accession not in found:
                    if not edgar.ACCEPTANCE_TEXT.fullmatch(str(stamp)):
                        counts["reference_times_malformed"] += 1
                        continue
                    found[str(accession)] = str(stamp)
    return found, counts


def classify_acceptance(accepted_text: str, reference_utc_text: str) -> str:
    """How the stored reading of ``sub.accepted`` compares with the JSON's UTC acceptance: ``new_york_wall_time``
    (the reading holds: the JSON instant lies between the New York reading and that reading plus the slack),
    ``reads_utc`` (the field is the UTC clock), ``later_other`` (safe, unexplained) or ``earlier`` (the stored instant
    would precede the real acceptance: unsafe)."""
    match = ACCEPTED_TEXT.fullmatch(accepted_text)
    if match is None:
        raise ValueError(f"malformed accepted text: {accepted_text!r}")
    wall = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    truth = datetime.fromisoformat(reference_utc_text[:19]).replace(tzinfo=UTC)
    stored = accepted_instant(wall)
    earliest = min(wall.replace(tzinfo=NEW_YORK, fold=fold).astimezone(UTC) for fold in (0, 1))
    if truth > stored:
        return "earlier"
    if earliest <= truth:
        return "new_york_wall_time"
    if abs((wall.replace(tzinfo=UTC) - truth).total_seconds()) < ACCEPTED_SLACK_SECONDS:
        return "reads_utc"
    return "later_other"


def acceptance_check(submissions: pd.DataFrame, references: list[Path]) -> tuple[dict[str, Any], dict[str, str]]:
    """The stored acceptance reading compared with the reference stores; the companies to quarantine (an ``earlier``
    filing) with the reason."""
    wanted = dict(zip(submissions.adsh, submissions.accepted_text))
    ciks = dict(zip(submissions.adsh, submissions.cik.astype(str)))
    found, counts = reference_times(references, set(wanted))
    classes: Counter[str] = Counter()
    quarantine: dict[str, str] = {}
    for accession in sorted(found):
        kind = classify_acceptance(wanted[accession], found[accession])
        classes[kind] += 1
        if kind == "earlier":
            quarantine.setdefault(ciks[accession], f"accession {accession}: accepted {wanted[accession]!r} read as New "
                                                    f"York time precedes the JSON acceptance {found[accession]}")
    compared = sum(classes.values())
    share = classes["new_york_wall_time"] / compared if compared else 0.0
    status = ("unchecked" if compared < MIN_ACCEPTANCE_COMPARISONS
              else "confirmed" if share >= ACCEPTANCE_CONFIRM_SHARE else "refuted")
    summary = dict(status=status, compared=compared, new_york_share=round(share, 6),
                   classes={k: classes[k] for k in ACCEPTANCE_CLASSES}, references=[str(r) for r in references],
                   **dict(sorted(counts.items())))
    return summary, quarantine


def store_hash(definition_sha: str, outputs: dict[str, dict[str, Any]], quarantined: dict[str, Any],
               check: dict[str, Any]) -> str:
    """What a trial pins: the rules, every stored file's hash, the quarantined companies and the acceptance check's
    result (not build times, code hashes or paths, so a rebuild of the same inputs by the same rules keeps it)."""
    payload = dict(definition=definition_sha, files={k: v["sha256"] for k, v in sorted(outputs.items())},
                   quarantined=sorted(quarantined, key=int),
                   acceptance=dict(status=check.get("status"), compared=check.get("compared"),
                                   classes=check.get("classes")))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _store(root: Path) -> Path:
    return trial.outside_every_checkout(root) / STORE_DIR


def build(root: Path, *, bound: str = DEFAULT_UPPER_BOUND, first_quarter: str = DEFAULT_FIRST_QUARTER,
          time_references: list[Path] | None = None, accept_changed_sources: bool = False,
          batch_rows: int = DEFAULT_BATCH_ROWS) -> dict[str, Any]:
    """Build ``store/`` from every planned zip; no network. Holds the store lock and the raw store's fetch lock. Every
    quarter of the window must be on disk with its receipt (the store never holds part of the window). A zip whose hash
    differs from the one the last build read stops the build unless ``accept_changed_sources`` (recorded)."""
    bound = check_upper_bound(bound, first_quarter)
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    references = list(time_references or [])
    root = trial.outside_every_checkout(root)
    raw, out = root / RAW_DIR, root / STORE_DIR
    quarters = window_quarters(first_quarter, bound)
    with _exclusive(root / LOCK_FILE, "build or audit"), _exclusive(raw / FETCH_LOCK, "fetch or build"):
        receipts = read_receipts(raw / RECEIVED_FILE)
        absent = [q for q in quarters if not (raw / "fsds" / f"{q}.zip").is_file()]
        if absent:
            raise ValueError(f"{len(absent)} quarter zip(s) of the window are not on disk (e.g. {absent[0]}); run fetch "
                             "first: the store never holds part of the window")
        previous = _previous_manifest(out)
        seen: dict[str, str] = {}
        tables, per_zip, sources, outputs = [], {}, [], {}
        for quarter in quarters:
            name = f"fsds/{quarter}.zip"
            target = out / FACTS_DIR / f"{quarter}.parquet"
            table, counts, sha, kept = read_zip(raw / name, receipts.get(name), quarter, bound, seen, target,
                                                batch_rows, previous_sha=previous.get("sources", {}).get(name),
                                                accept_changed=accept_changed_sources)
            for adsh in table.column("adsh").to_pylist():
                seen[adsh] = quarter
            tables.append(table)
            per_zip[quarter] = dict(sorted(counts.items()))
            sources.append(dict(file=name, sha256=sha, bytes=int(receipts[name]["bytes"]),
                                last_modified=receipts[name].get("last_modified", ""),
                                received_at_utc=receipts[name].get("received_at_utc", "")))
            publics = table.column("public_utc")
            outputs[f"{FACTS_DIR}/{quarter}.parquet"] = dict(
                sha256=digest(target), rows=kept,
                first_public_utc=_stamp(pc.min(publics).as_py()), last_public_utc=_stamp(pc.max(publics).as_py()))
            LOGGER.info("SEC_FUNDAMENTALS_BUILT_QUARTER", extra=dict(quarter=quarter, facts=kept,
                                                                      filings=table.num_rows))
        changed = [s["file"] for s in sources if previous.get("sources", {}).get(s["file"], s["sha256"]) != s["sha256"]]
        submissions = pa.concat_tables(tables).sort_by([("accepted_utc", "ascending"), ("adsh", "ascending")])
        _write_parquet(out / SUBMISSIONS_FILE, submissions)
        outputs[SUBMISSIONS_FILE] = dict(sha256=digest(out / SUBMISSIONS_FILE), rows=submissions.num_rows)
        frame = submissions.select(["adsh", "cik", "accepted_text"]).to_pandas()
        check, found = acceptance_check(frame, references)
        built = datetime.now(UTC).strftime(STAMP)
        quarantined: dict[str, Any] = {cik: dict(reason=reason, since=built) for cik, reason in found.items()}
        for cik, entry in (previous.get("quarantined") or {}).items():
            if cik in quarantined:
                quarantined[cik]["since"] = entry["since"]
            else:  # sticky: a later build without the evidence does not lift it
                quarantined[cik] = dict(entry, carried_from_earlier_build=True)
        if quarantined:
            LOGGER.warning("SEC_FUNDAMENTALS_QUARANTINED", extra=dict(companies=len(quarantined)))
        if check["status"] != "confirmed":
            LOGGER.warning("SEC_FUNDAMENTALS_ACCEPTANCE_NOT_CONFIRMED", extra=dict(status=check["status"],
                                                                                   compared=check["compared"]))
        definition_sha = definition_hash(bound, first_quarter)
        manifest = dict(
            schema=MANIFEST_SCHEMA, parser_version=PARSER_VERSION, definition=definition(bound, first_quarter),
            definition_sha256=definition_sha, upper_bound=bound, first_quarter=first_quarter, network_used=False,
            built_at_utc=built, code_sha256=code_hashes(), batch_rows=batch_rows,
            sources={s["file"]: s["sha256"] for s in sources}, source_details=sources,
            sources_changed=changed, accept_changed_sources=accept_changed_sources, outputs=outputs,
            store_sha256=store_hash(definition_sha, outputs, quarantined, check), quarantined=quarantined,
            acceptance_check=check, companies=len(set(frame.cik)), counts=per_zip,
            totals=dict(sorted(sum((Counter(c) for c in per_zip.values()), Counter()).items())))
        write_json(out / MANIFEST_FILE, manifest)
    return manifest


def _stamp(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).strftime(STAMP)


def _write_parquet(target: Path, table: pa.Table) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial")
    pq.write_table(table, partial, compression="zstd")
    os.replace(partial, target)


def _previous_manifest(out: Path) -> dict[str, Any]:
    path = out / MANIFEST_FILE
    manifest: dict[str, Any] = json.loads(path.read_text()) if path.is_file() else {}
    return manifest


# --- read -----------------------------------------------------------------------------------------------------------

def read_manifest(root: Path) -> tuple[dict[str, Any], str]:
    """The store's manifest and the SHA-256 of its bytes, refused unless its bound passes ``check_upper_bound`` and its
    schema, parser version, definition and code hashes are those of the running code (else: rerun build)."""
    data = (root.resolve() / STORE_DIR / MANIFEST_FILE).read_bytes()
    manifest: dict[str, Any] = json.loads(data)
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("parser_version") != PARSER_VERSION:
        raise ValueError(f"the store manifest is not a {MANIFEST_SCHEMA} / {PARSER_VERSION} manifest; rerun build")
    first = str(manifest.get("first_quarter"))
    bound = check_upper_bound(str(manifest.get("upper_bound")), first)
    if manifest.get("definition_sha256") != definition_hash(bound, first) or manifest.get("definition") != definition(
            bound, first):
        raise ValueError("the store was built under another definition; rerun build")
    stale = sorted(n for n, sha in code_hashes().items() if (manifest.get("code_sha256") or {}).get(n) != sha)
    if stale:
        raise ValueError(f"the store was built by other code ({', '.join(stale)} differ); rerun build")
    if manifest.get("store_sha256") != store_hash(manifest["definition_sha256"], manifest["outputs"],
                                                  manifest.get("quarantined") or {}, manifest["acceptance_check"]):
        raise ValueError("the manifest's store_sha256 does not match its own outputs; rerun build")
    return manifest, hashlib.sha256(data).hexdigest()


def _verified(root: Path, manifest: dict[str, Any], name: str) -> bytes:
    """A stored file's bytes, read once and refused unless their hash is the manifest's."""
    data = (root.resolve() / STORE_DIR / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["outputs"][name]["sha256"]:
        raise ValueError(f"{name} is not the file the build wrote (sha256 differs); rerun build")
    return data


@dataclass(frozen=True)
class FundamentalsRead:
    """What ``load_fundamentals`` returns: one row per fact key known at the cut, the coverage of every requested
    company, and the hashes a trial pins."""

    facts: pd.DataFrame
    coverage: pd.DataFrame  # cik, status (COVERAGE_STATUSES), filings_visible
    as_of_utc: datetime
    store_sha256: str
    manifest_sha256: str
    definition_sha256: str
    acceptance_check: str
    files_read: dict[str, str]


def _pick(frame: pd.DataFrame, chooser: str, prefix: str) -> pd.DataFrame:
    """Per fact key, the filing(s) at the latest (``max``) or earliest (``min``) acceptance: their value, or none when
    they disagree (``<prefix>_ambiguous``)."""
    edge = frame.groupby(FACT_KEY, sort=False).accepted_utc.transform(chooser)
    chosen = frame[frame.accepted_utc == edge]
    grouped = chosen.groupby(FACT_KEY, sort=False)
    result = grouped.agg(value_text=("value_text", "first"), distinct=("value_text", "nunique"),
                         adsh=("adsh", "min"), filings=("adsh", "nunique"), form=("form", "first"),
                         accepted_utc=("accepted_utc", "first"), public_utc=("public_utc", "first"),
                         fy=("fy", "first"), fp=("fp", "first"), period=("period", "first"))
    ambiguous = result.distinct > 1
    values = pd.to_numeric(result.value_text, errors="raise").where(~ambiguous)
    result = result.assign(value=values, ambiguous=ambiguous, tied_filings=result.filings > 1)
    result = result.drop(columns=["value_text", "distinct", "filings"])
    return result.add_prefix(f"{prefix}_")


def load_fundamentals(as_of: date | datetime, *, root: Path, ciks: Iterable[str | int], tags: Iterable[str],
                      allow_uncovered: bool = False, allow_unchecked_acceptance: bool = False,
                      expected_store_sha256: str | None = None) -> FundamentalsRead:
    """For the requested companies and tags, per (cik, tag, custom, ddate, qtrs, uom): the latest value and the
    first-reported value among the filings whose public instant is at or before ``as_of`` (a date is midnight New York
    at its start; a datetime must carry its time zone), with the filing that gave each and how many filings reported
    the key by then. A key whose chosen filing(s) disagree has no value and ``*_ambiguous`` set.

    Coverage: a requested company with no filing in the store (``not_in_store``) or quarantined is refused unless
    ``allow_uncovered``, which lists it in ``coverage`` with no facts; a company in the store whose filings all fall
    after ``as_of`` is listed as ``none_visible_yet``. An ``as_of`` after the end of the bound's day, or before the first
    quarter starts, is refused. A store whose acceptance reading was refuted is refused; one never checked is refused
    unless ``allow_unchecked_acceptance``."""
    wanted = sorted({str(int(str(c))) for c in ciks}, key=int)
    wanted_tags = sorted({str(t) for t in tags})
    if not wanted or not wanted_tags:
        raise ValueError("name the companies (ciks) and the tags: the store is read for them only")
    manifest, manifest_sha = read_manifest(root)
    if expected_store_sha256 is not None and manifest["store_sha256"] != expected_store_sha256:
        raise ValueError(f"the store is not the pinned one ({manifest['store_sha256']} != {expected_store_sha256})")
    status = manifest["acceptance_check"]["status"]
    if status == "refuted" or (status != "confirmed" and not allow_unchecked_acceptance):
        raise ValueError(f"the acceptance-time reading of this store is {status}: compare it with reference "
                         "submissions stores at build (--time-reference); a refuted reading is never read")
    cutoff = as_of_instant(as_of)
    if cutoff > bound_end(manifest["upper_bound"]):
        raise ValueError(f"as of {cutoff.isoformat()} is after the store's upper bound {manifest['upper_bound']}; "
                         "filings after it were never kept, so the answer would be incomplete")
    if cutoff < window_start(manifest["first_quarter"]):
        raise ValueError(f"as of {cutoff.isoformat()} is before the store's first quarter {manifest['first_quarter']}")
    files_read = {SUBMISSIONS_FILE: manifest["outputs"][SUBMISSIONS_FILE]["sha256"]}
    submissions = pq.read_table(pa.BufferReader(_verified(root, manifest, SUBMISSIONS_FILE))).to_pandas()
    submissions = submissions.assign(cik=submissions.cik.astype(str))
    in_store = set(submissions.cik)
    quarantined = set(manifest.get("quarantined") or {})
    visible = submissions[submissions.cik.isin(set(wanted) - quarantined)
                          & (submissions.public_utc <= pd.Timestamp(cutoff))]
    counts = visible.groupby("cik").size()
    statuses = ["quarantined" if c in quarantined else "not_in_store" if c not in in_store
                else "visible" if counts.get(c, 0) else "none_visible_yet" for c in wanted]
    coverage = pd.DataFrame(dict(cik=wanted, status=statuses, filings_visible=[int(counts.get(c, 0)) for c in wanted]))
    refused = coverage[coverage.status.isin(["quarantined", "not_in_store"])]
    if len(refused) and not allow_uncovered:
        absent = refused[refused.status == "not_in_store"].cik.tolist()
        held = refused[refused.status == "quarantined"].cik.tolist()
        raise ValueError(f"{len(absent)} requested company(ies) have no filing in the store (e.g. {absent[:3]}) and "
                         f"{len(held)} are quarantined (e.g. {held[:3]}); no fact would look like no data. Pass "
                         "allow_uncovered=True to get them listed in coverage instead")
    frames = []
    keep = set(visible.adsh)
    for source in sorted(set(visible.source_file)):
        name = f"{FACTS_DIR}/{source.removesuffix('.zip')}.parquet"
        data = _verified(root, manifest, name)
        files_read[name] = manifest["outputs"][name]["sha256"]
        table = pq.read_table(pa.BufferReader(data), filters=[("cik", "in", [int(c) for c in wanted]),
                                                              ("tag", "in", wanted_tags)])
        table = table.append_column("value_text", table.column("value").cast(pa.string())).drop_columns(["value"])
        part = table.to_pandas()
        frames.append(part[part.adsh.isin(keep)])
    columns = [n for n in FACT_SCHEMA.names if n != "value"] + ["value_text"]
    facts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    facts = facts.assign(cik=facts.cik.astype(str)).merge(visible[["adsh", "public_utc"]], on="adsh", how="left")
    if len(facts):
        result = _pick(facts, "max", "latest").join(_pick(facts, "min", "first"))
        reported = facts.groupby(FACT_KEY, sort=False).adsh.nunique().rename("filings_reporting")
        result = result.join(reported).reset_index().sort_values(FACT_KEY, kind="stable").reset_index(drop=True)
    else:
        result = pd.DataFrame(columns=FACT_KEY)
    return FundamentalsRead(facts=result, coverage=coverage, as_of_utc=cutoff, store_sha256=manifest["store_sha256"],
                            manifest_sha256=manifest_sha, definition_sha256=manifest["definition_sha256"],
                            acceptance_check=status, files_read=files_read)


# --- audit ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class IndexEntry:
    cik: str
    form: str
    filed: str
    accession: str


def parse_index(text: str, kind: str, label: str) -> Iterator[IndexEntry]:
    """The entries of an EDGAR full-index file: ``xbrl.idx`` (``|``-separated) or ``form.idx`` (fixed columns; the
    form is the text before the company-name column). The header line and the dashes under it must be present; every
    entry must carry a CIK, an ISO filing date and a file name holding the same CIK and an accession."""
    lines = text.splitlines()
    if kind == "xbrl_index":
        starts = [i for i, line in enumerate(lines) if line.rstrip() == XBRL_INDEX_HEADER]
    else:
        starts = [i for i, line in enumerate(lines) if FORM_INDEX_HEADER.fullmatch(line.rstrip())]
    if len(starts) != 1 or starts[0] + 1 >= len(lines) or set(lines[starts[0] + 1].strip()) != {"-"}:
        raise ValueError(f"{label}: the column header and the dashes line under it were not found once")
    header = lines[starts[0]]
    company_column = header.index("Company Name")
    for number, line in enumerate(lines[starts[0] + 2:], start=starts[0] + 3):
        if not line.strip():
            continue
        if kind == "xbrl_index":
            parts = line.split("|")
            if len(parts) < 5:
                raise ValueError(f"{label} line {number}: fewer than five fields")
            cik, form, filed, filename = parts[0].strip(), parts[-3].strip(), parts[-2].strip(), parts[-1].strip()
        else:
            parts = line.rsplit(None, 3)
            if len(parts) != 4:
                raise ValueError(f"{label} line {number}: not form, company, CIK, date and file")
            _, cik, filed, filename = parts
            form = line[:company_column].strip() if line[company_column - 1:company_column] == " " else (
                re.split(r"\s{2,}", line, maxsplit=1)[0].strip())
        match = INDEX_FILENAME.fullmatch(filename)
        if (not CIK_TEXT.fullmatch(cik) or not ISO_DAY.fullmatch(filed) or not form or match is None
                or int(match.group(1)) != int(cik)):
            raise ValueError(f"{label} line {number}: CIK {cik!r}, date {filed!r}, form {form!r} or file {filename!r} "
                             "is malformed")
        yield IndexEntry(str(int(cik)), form, filed, match.group(2))


def _index_entries(raw: Path, name: str, receipts: dict[str, dict[str, Any]], kind: str) -> list[IndexEntry]:
    """An index file read once, checked against its receipt, decoded as Latin-1 (company names may not be UTF-8; only
    ASCII fields are used)."""
    if not (raw / name).is_file():
        raise ValueError(f"{name} is not on disk; run fetch first: the audit compares every quarter with its index")
    data = (raw / name).read_bytes()
    receipt = receipts.get(name)
    if receipt is None or hashlib.sha256(data).hexdigest() != receipt.get("sha256"):
        raise ValueError(f"{name} has no matching receipt; fetch it again")
    return list(parse_index(data.decode("latin-1"), kind, name))


def _neighbour_ratios(values: dict[str, float]) -> dict[str, float | None]:
    """Each quarter's value over the median of up to two quarters on each side."""
    names = list(values)
    ratios: dict[str, float | None] = {}
    for i, name in enumerate(names):
        around = [values[n] for n in names[max(0, i - 2):i] + names[i + 1:i + 3]]
        middle = statistics.median(around) if around else 0
        ratios[name] = round(values[name] / middle, 4) if middle else None
    return ratios


def _shard_expression(shard: int, shards: int) -> pc.Expression:
    """The companies whose CIK is ``shard`` modulo ``shards`` (a power of two)."""
    return pc.bit_wise_and(pc.field("cik"), pa.scalar(shards - 1, pa.int64())) == shard


def _shard_frame(root: Path, manifest: dict[str, Any], shard: int, shards: int) -> pd.DataFrame:
    """Facts of ``AUDIT_TAGS`` for the companies of one shard (CIK modulo ``shards``), from every partition."""
    frames = []
    expression = pc.field("tag").isin(list(AUDIT_TAGS)) & _shard_expression(shard, shards)
    for name in sorted(n for n in manifest["outputs"] if n.startswith(f"{FACTS_DIR}/")):
        table = pq.read_table(pa.BufferReader(_verified(root, manifest, name)), filters=expression,
                              columns=["cik", "adsh", "tag", "custom", "ddate", "qtrs", "uom", "value", "accepted_utc"])
        frames.append(table.to_pandas())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def cross_filing_checks(frame: pd.DataFrame, examples: dict[str, list[Any]], counts: Counter[str]) -> None:
    """Restatements (a key reported by several filings with another value), restatements by a factor near 1,000 (a
    scale correction), and jumps of more than ``SCALE_JUMP`` times between adjacent periods of the first-reported
    series; counts and a few examples."""
    if frame.empty:
        return
    frame = frame.assign(value=frame.value.astype(float)).sort_values(FACT_KEY + ["accepted_utc", "adsh"])
    grouped = frame.groupby(FACT_KEY, sort=False)
    first = grouped.first()
    stats = grouped.agg(filings=("adsh", "nunique"), lowest=("value", "min"), highest=("value", "max"))
    counts["keys"] += len(stats)
    counts["keys_reported_by_several_filings"] += int((stats.filings > 1).sum())
    counts["keys_with_changed_value"] += int((stats.lowest != stats.highest).sum())
    last = grouped.last()
    ratio = (last.value / first.value.where(first.value != 0)).abs()
    scale = ratio[((ratio > 900) & (ratio < 1100)) | ((ratio > 1 / 1100) & (ratio < 1 / 900))]
    counts["keys_restated_by_about_1000x"] += len(scale)
    examples["restated_by_about_1000x"].extend([list(map(str, k)) for k in scale.index[:AUDIT_EXAMPLES]])
    series = first.reset_index().sort_values(["cik", "tag", "custom", "qtrs", "uom", "ddate"])
    same = series[["cik", "tag", "custom", "qtrs", "uom"]].eq(series[["cik", "tag", "custom", "qtrs", "uom"]].shift()).all(axis=1)
    previous = series.value.shift()
    jump = (series.value / previous.where(previous != 0)).abs()
    flagged = series[same & ((jump > SCALE_JUMP) | (jump < 1 / SCALE_JUMP)) & (series.value != 0)]
    counts["adjacent_period_jumps_over_900x"] += len(flagged)
    examples["adjacent_period_jumps_over_900x"].extend(
        flagged[["cik", "tag", "ddate", "qtrs", "uom"]].astype(str).values.tolist()[:AUDIT_EXAMPLES])


def audit(root: Path, *, shards: int = DEFAULT_AUDIT_SHARDS) -> dict[str, Any]:
    """Coverage, sizes, duplicates, restatements, units and scale into ``audit/audit.json``; no network. Memory: one
    index file, one facts partition's key columns, or one shard of the ``AUDIT_TAGS`` facts at a time."""
    if shards < 1 or shards & (shards - 1):
        raise ValueError("shards must be a power of two")
    root = trial.outside_every_checkout(root)
    raw = root / RAW_DIR
    with _exclusive(root / LOCK_FILE, "build or audit"):
        manifest, manifest_sha = read_manifest(root)
        receipts = read_receipts(raw / RECEIVED_FILE)
        quarters = manifest["definition"]["quarters"]
        submissions = pq.read_table(pa.BufferReader(_verified(root, manifest, SUBMISSIONS_FILE)),
                                    columns=["adsh", "form", "source_file"]).to_pandas()
        fsds_quarter = dict(zip(submissions.adsh, submissions.source_file.str.removesuffix(".zip")))
        fsds_counts = Counter(zip(submissions.source_file.str.removesuffix(".zip"), submissions.form))
        forms = set(submissions.form)
        coverage: dict[str, dict[str, dict[str, int]]] = {}
        xbrl_accessions: set[str] = set()
        form_accessions: set[str] = set()
        for quarter in quarters:
            year, number = parse_quarter(quarter)
            by_form: dict[str, Counter[str]] = {}
            for kind, file in (("xbrl_index", "xbrl.idx"), ("form_index", "form.idx")):
                entries = _index_entries(raw, f"full-index/{year}/QTR{number}/{file}", receipts, kind)
                for entry in entries:
                    if kind == "xbrl_index":
                        forms.add(entry.form)
                    if entry.form not in forms:
                        continue
                    row = by_form.setdefault(entry.form, Counter())
                    row[kind] += 1
                    row[f"{kind}_in_fsds"] += entry.accession in fsds_quarter
                    (xbrl_accessions if kind == "xbrl_index" else form_accessions).add(entry.accession)
            for (source, form), count in fsds_counts.items():
                if source == quarter:
                    by_form.setdefault(form, Counter())["fsds"] += count
            coverage[quarter] = {form: dict(sorted(c.items())) for form, c in sorted(by_form.items())}
        fsds_all = set(fsds_quarter)
        totals = dict(fsds_filings=len(fsds_all), fsds_in_xbrl_index=len(fsds_all & xbrl_accessions),
                      fsds_in_form_index=len(fsds_all & form_accessions),
                      fsds_in_no_index=len(fsds_all - xbrl_accessions - form_accessions))
        sizes = {s["file"].removeprefix("fsds/").removesuffix(".zip"): float(s["bytes"]) for s in manifest["source_details"]}
        filings = {q: float(manifest["counts"][q].get("submissions_kept", 0)) for q in quarters}
        size_ratio, filing_ratio = _neighbour_ratios(sizes), _neighbour_ratios(filings)
        quarter_sizes = {q: dict(bytes=int(sizes[q]), bytes_over_neighbours=size_ratio[q], filings=int(filings[q]),
                                 filings_over_neighbours=filing_ratio[q],
                                 facts=int(manifest["counts"][q].get("facts_kept", 0)),
                                 named_undersized_in_scoping_report=q in SCOPING_UNDERSIZED) for q in quarters}
        flagged = [q for q in quarters if (size_ratio[q] or 1) < 0.75 or (filing_ratio[q] or 1) < 0.75]
        counts: Counter[str] = Counter()
        units: Counter[str] = Counter()
        tag_units: dict[str, Counter[str]] = {tag: Counter() for tag in AUDIT_TAGS}
        for name in sorted(n for n in manifest["outputs"] if n.startswith(f"{FACTS_DIR}/")):
            data = _verified(root, manifest, name)
            for shard in range(shards):
                table = pq.read_table(pa.BufferReader(data), filters=_shard_expression(shard, shards),
                                      columns=["adsh", "tag", "version", "ddate", "qtrs", "uom", "value"])
                keys = ["adsh", "tag", "version", "ddate", "qtrs", "uom"]
                grouped = table.group_by(keys).aggregate([("value", "count"), ("value", "count_distinct")])
                duplicate = pc.greater(grouped.column("value_count"), 1)
                counts["duplicate_keys_in_filing"] += pc.sum(duplicate).as_py() or 0
                counts["duplicate_keys_in_filing_differing"] += pc.sum(
                    pc.greater(grouped.column("value_count_distinct"), 1)).as_py() or 0
                for row in table.group_by(["uom"]).aggregate([("uom", "count")]).to_pylist():
                    units[str(row["uom"])] += int(row["uom_count"])
                for row in table.filter(pc.field("tag").isin(list(AUDIT_TAGS))).group_by(["tag", "uom"]).aggregate(
                        [("uom", "count")]).to_pylist():
                    tag_units[str(row["tag"])][str(row["uom"])] += int(row["uom_count"])
        examples: dict[str, list[Any]] = {"restated_by_about_1000x": [], "adjacent_period_jumps_over_900x": []}
        for shard in range(shards):
            cross_filing_checks(_shard_frame(root, manifest, shard, shards), examples, counts)
        unexpected_units = {tag: {u: n for u, n in sorted(c.items()) if u != AUDIT_TAGS[tag]}
                            for tag, c in tag_units.items()}
        result: dict[str, Any] = dict(
            network_used=False, store_sha256=manifest["store_sha256"], manifest_sha256=manifest_sha,
            upper_bound=manifest["upper_bound"], first_quarter=manifest["first_quarter"],
            coverage_by_quarter_and_form=coverage, coverage_totals=totals, quarter_sizes=quarter_sizes,
            quarters_below_three_quarters_of_neighbours=flagged,
            excluded_facts={k: v for k, v in manifest["totals"].items() if k.startswith("facts_") and k != "facts_kept"},
            acceptance_check=manifest["acceptance_check"], quarantined=len(manifest.get("quarantined") or {}),
            duplicates_and_restatements=dict(sorted(counts.items())), examples=examples,
            units=dict(units.most_common(50)), audit_tag_units_other_than_expected=unexpected_units,
            audit_tags=AUDIT_TAGS)
        write_json(root / AUDIT_DIR / "audit.json", result)
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def read_config(path: Path | None) -> dict[str, Any]:
    """The private configuration (JSON, outside the repository): ``root`` and ``time_references`` (paths)."""
    if path is None:
        return {}
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError(f"{path} must be a JSON object with only the keys {sorted(CONFIG_KEYS)}")
    return config


def main(argv: list[str] | None = None, *, transport: Transport = urllib_transport) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="private JSON configuration outside the repository")
    parser.add_argument("--root", type=Path, help="the store's directory, outside every checkout")
    parser.add_argument("--upper-bound", default=DEFAULT_UPPER_BOUND, help="last day filed or kept")
    parser.add_argument("--first-quarter", default=DEFAULT_FIRST_QUARTER, help="first quarter of the window")
    modes = parser.add_subparsers(dest="mode")
    modes.add_parser("plan", allow_abbrev=False, help="list the files a fetch would request (default)")
    fetching = modes.add_parser("fetch", allow_abbrev=False, help="fetch the missing files (the owner's word only)")
    fetching.add_argument("--user-agent-file", type=Path, required=True,
                          help="the owner's private file holding the SEC User-Agent (one line); never logged")
    fetching.add_argument("--requests-per-second", type=float, default=DEFAULT_REQUESTS_PER_SECOND)
    building = modes.add_parser("build", allow_abbrev=False, help="build the store from the zips on disk")
    building.add_argument("--time-reference", type=Path, action="append",
                          help="a submissions JSON store (earnings fetch layout) to check acceptance times (repeat)")
    building.add_argument("--accept-changed-sources", action="store_true",
                          help="accept zips that differ from the last build's (recorded)")
    auditing = modes.add_parser("audit", allow_abbrev=False, help="coverage, sizes, duplicates, units and scale")
    auditing.add_argument("--shards", type=int, default=DEFAULT_AUDIT_SHARDS)
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.root is None and "root" not in config:
        raise ValueError("give --root or a --config naming root")
    root = trial.outside_every_checkout(args.root or Path(config["root"]))
    mode = args.mode or "plan"
    if mode == "plan":
        result = plan(root, bound=args.upper_bound, first_quarter=args.first_quarter)
        LOGGER.info("SEC_FUNDAMENTALS_PLANNED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
        return 0
    if mode == "fetch":
        check_upper_bound(args.upper_bound, args.first_quarter)
        fetcher = Fetcher(transport, read_user_agent(args.user_agent_file), rate=args.requests_per_second)
        summary = fetch(root, fetcher, bound=args.upper_bound, first_quarter=args.first_quarter)
        LOGGER.info("SEC_FUNDAMENTALS_FETCHED", extra={k: v for k, v in summary.items() if isinstance(v, int | str)})
        return 1 if summary.get("not_found") else 0
    if mode == "build":
        references = args.time_reference if args.time_reference is not None else [
            Path(p) for p in config.get("time_references", [])]
        manifest = build(root, bound=args.upper_bound, first_quarter=args.first_quarter, time_references=references,
                         accept_changed_sources=args.accept_changed_sources)
        LOGGER.info("SEC_FUNDAMENTALS_BUILT", extra=dict(companies=manifest["companies"],
                                                         acceptance=manifest["acceptance_check"]["status"],
                                                         quarantined=len(manifest["quarantined"])))
        return 0
    result = audit(root, shards=args.shards)
    LOGGER.info("SEC_FUNDAMENTALS_AUDITED", extra=dict(flagged=len(result["quarters_below_three_quarters_of_neighbours"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
