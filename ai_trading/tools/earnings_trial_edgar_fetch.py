"""Acquisition of the earnings trial's EDGAR inputs: company submissions JSON and qualifying filing headers.

RUN ONLY ON THE OWNER'S WORD. This is the only earnings-trial tool that talks to the SEC. Nothing imports it to
run at import time, no test lets it reach the network (tests pass a local fake transport), and it never runs on
a schedule.

Two modes:

* ``list-ciks`` writes the CIKs to fetch, reading no price and contacting nothing:

  - by default, every CIK of a security in the Sharadar parser's ``securities.csv`` whose category and exchange
    are the contract's universe labels and whose dated existence overlaps the release history
    (``release_history_start`` to ``development_end``);
  - with ``--ever-in-universe``, only the CIKs of securities that are ever members of the monthly universe, ranked
    by the contract's own rule on as-traded close times volume (dates, labels, close and volume; no adjusted close,
    no return). This mode needs the parser's ``prices.csv`` and a complete contract, so it is for after
    registration, under the registered contract; the inputs must have been parsed for that contract.
* ``fetch`` takes a CIK file, an output directory outside every git checkout, and the path of the owner's
  private User-Agent file (one line; a missing or empty file is refused, there is no default, and the text is
  never logged or written: only counts are). For each CIK it fetches the company's submissions JSON and every
  overflow page the JSON lists, then the header of each filing the parser will need
  (``earnings_trial_edgar.qualifying_rows``: a contract form listing a contract item, JSON acceptance date from
  the day before ``release_history_start`` to ``development_end``).

Requests are paced to at most ``MAX_REQUESTS_PER_SECOND`` (5; the SEC publishes a limit of 10 per user). Redirects
are refused, and a reply must come from an allowed host over https. A 429 or 5xx gateway reply (500, 502, 503,
504), or a dropped or broken connection, is retried after a ``Retry-After`` or an exponential backoff, a few times,
then the run stops, naming the kind of file and its CIK or accession. Every body is checked before it is written (a
main file: JSON, its listed pages and filing arrays; an overflow page: its filing arrays; a header: its acceptance
stamp and accession), so a file on disk is always one the parser can read. A body that fails its check is fetched
once more after a short wait; if it fails again it is recorded in ``invalid.json`` (kind, CIK or accession and the
check's message), the run goes on, and it ends with a nonzero exit and the counts. A recorded file is not asked
again on a later run unless ``--retry-invalid`` is given. A 404 is recorded in ``not_found.json`` and not asked
again. Files are written to ``tmp/`` and moved into place when complete, so a
stopped run resumes where it stopped and nothing on disk is fetched again. A lock file keeps a second run out of
the same directory.

A submissions file runs to the day it is fetched, so it holds 2026 rows, holdout dates included; the contract's
IR2 reading (``drop_after_loading_whole_file``) covers them. Only their dates are read here, to skip them: no
header is ever fetched for a filing dated after development end.

Layout written: ``<output>/submissions/`` (the parser's ``--data-dir``), ``<output>/headers/`` (its
``--header-dir``), ``<output>/not_found.json`` and ``<output>/invalid.json`` (the parser's ``--fetch-dir`` reads
both), ``<output>/fetch_summary.json`` and ``<output>/fetch.lock``.

The URL shapes (``submissions_url``, ``overflow_url``, ``header_url``) come from public SEC documentation as
quoted by search results and third-party descriptions, not from a request; each is marked to be verified on the
first real request.
"""
from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools.registered_strategy_trial import digest
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START

LOGGER = get_logger(__name__)
MAX_REQUESTS_PER_SECOND = 5.0
RETRY_STATUSES = (429, 500, 502, 503, 504)  # throttling and transient server or gateway errors
MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 10.0
# A body that fails its content check is fetched at most this many times in all, with a short fixed wait between:
# a wrong guess about a file's layout fails the same way every time, so it is not worth the transport backoff.
INVALID_BODY_ATTEMPTS = 2
INVALID_BODY_WAIT_SECONDS = 2.0
ALLOWED_HOSTS = ("data.sec.gov", "www.sec.gov")
CIK = re.compile(r"\d{1,10}")
# Failures of a connection or of reading a reply, retried like a 503.
CONNECTION_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ssl.SSLError)
outside_every_checkout = trial.outside_every_checkout


class FetchRefused(RuntimeError):
    """The SEC answered in a way this tool does not accept, or kept failing after every retry."""


class InvalidBody(FetchRefused):
    """A body kept failing its content check after its own retry budget; the run records it and goes on."""


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    retry_after: float | None = None
    url: str | None = None  # the URL that answered, when the transport knows it


Transport = Callable[[str, dict[str, str]], Reply]
Check = Callable[[bytes], None]


def read_user_agent(path: Path) -> str:
    """The owner's SEC User-Agent from its private file: one nonblank line. A missing or empty file is refused; the
    text is never logged or written anywhere by this tool."""
    if not path.is_file():
        raise ValueError(f"SEC User-Agent file not found: {path}; the owner supplies it")
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"SEC User-Agent file must hold exactly one nonblank line: {path}")
    return lines[0]


def submissions_url(cik: str) -> str:
    """TO VERIFY ON THE FIRST REAL REQUEST: a company's submissions JSON (SEC "EDGAR Application Programming
    Interfaces" page: ``https://data.sec.gov/submissions/CIK##########.json``)."""
    return f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"


def overflow_url(name: str) -> str:
    """TO VERIFY ON THE FIRST REAL REQUEST: an overflow page named in ``filings.files`` (third-party descriptions:
    ``https://data.sec.gov/submissions/<name>``)."""
    if not edgar.OVERFLOW_PAGE.fullmatch(name):
        raise ValueError(f"not an overflow page name:{name}")
    return f"https://data.sec.gov/submissions/{name}"


def header_url(cik: str, accession: str) -> str:
    """TO VERIFY ON THE FIRST REAL REQUEST: a filing's SGML header, ``<accession>.hdr.sgml`` in the filing's folder
    (named by the accession without dashes) under the company's CIK (SEC developer guidance, as quoted by search
    results)."""
    name = edgar.header_file_name(accession)
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{name}"


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.hostname in ALLOWED_HOSTS


def _retry_after(value: str | None) -> float | None:
    """Seconds from a ``Retry-After`` header given in seconds; a date or anything else falls back to the backoff."""
    return float(value) if value is not None and value.strip().isdigit() else None


class RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Any redirect stops the run: the tool asks only for the URLs it built."""

    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str, headers: Any,
                         newurl: str) -> urllib.request.Request | None:
        del fp, newurl  # the handler's signature is fixed by urllib; neither is needed to refuse
        raise FetchRefused(f"SEC redirected {req.full_url} ({code}); redirects are refused")


OPENER = urllib.request.build_opener(RefuseRedirects)


def urllib_transport(url: str, headers: dict[str, str]) -> Reply:
    """One HTTPS GET with the standard library and no redirects; an HTTP error status is returned, not raised."""
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with OPENER.open(request, timeout=60) as response:
            return Reply(int(response.status), response.read(), url=response.geturl())
    except urllib.error.HTTPError as error:
        return Reply(int(error.code), error.read(), _retry_after(error.headers.get("Retry-After")), url=error.geturl())


class Fetcher:
    """Paced GETs to the two SEC hosts with the owner's User-Agent; counts requests and replies, never the agent."""

    def __init__(self, transport: Transport, user_agent: str, *, rate: float = MAX_REQUESTS_PER_SECOND,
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

    def get(self, url: str, *, label: str, check: Check | None = None) -> bytes | None:
        """The body of a 200 reply that passes ``check``; ``None`` for a 404. A ``RETRY_STATUSES`` reply, or a dropped or broken
        connection, is retried with backoff within ``max_attempts``; a body that fails its check is fetched at most
        ``INVALID_BODY_ATTEMPTS`` times in all, ``INVALID_BODY_WAIT_SECONDS`` apart, a budget of its own. No wait
        follows a final attempt. A redirect, any other status, a reply from elsewhere, or a spent budget stops the
        run, naming ``label``."""
        if not _allowed(url):
            raise ValueError(f"only https requests to {', '.join(ALLOWED_HOSTS)} are made: {url}")
        attempt = invalid = 0
        while attempt < self._max_attempts:
            wait = self._backoff * 2 ** attempt
            self._pace()
            self.counts["requests"] += 1
            try:
                reply = self._transport(url, dict(self._headers))
            except CONNECTION_ERRORS as error:
                self.counts["connection_errors"] += 1
                LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_RETRY", extra=dict(target=label, error=type(error).__name__,
                                                                              attempt=attempt + 1))
            else:
                self.counts[f"status_{reply.status}"] += 1
                if reply.url is not None and not _allowed(reply.url):
                    raise FetchRefused(f"{label}: the reply came from {reply.url}, not an allowed https host")
                if reply.status == 404:
                    return None
                if reply.status == 200:
                    try:
                        if check is not None:
                            check(reply.body)
                        return reply.body
                    except ValueError as error:  # json, unicode and layout errors are all ValueErrors
                        self.counts["invalid_bodies"] += 1
                        invalid += 1
                        LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_INVALID", extra=dict(target=label, attempt=invalid,
                                                                                       error=str(error)[:200]))
                        if invalid >= INVALID_BODY_ATTEMPTS:
                            raise InvalidBody(f"{label}: no valid reply: the body failed its check {invalid} times "
                                               f"({str(error)[:200]})") from None
                        self._sleep(INVALID_BODY_WAIT_SECONDS)
                        continue
                elif reply.status in RETRY_STATUSES:
                    wait = max(reply.retry_after or 0.0, wait)
                    LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_RETRY", extra=dict(target=label, status=reply.status,
                                                                                  attempt=attempt + 1))
                else:
                    raise FetchRefused(f"{label}: SEC replied {reply.status}; not retried")
            attempt += 1
            if attempt < self._max_attempts:
                self._sleep(wait)
        raise FetchRefused(f"{label}: no valid reply after {self._max_attempts} attempts; stop and try later")


@dataclass(frozen=True)
class Bounds:
    """What the contract says about the filings to fetch; the dates never reach 2026."""

    forms: tuple[str, ...]
    items: tuple[str, ...]
    first_day: str
    last_day: str


def contract_bounds(contract: dict[str, Any], root: Path) -> Bounds:
    """Forms, items and the release-history dates from a contract (draft or registered: the fetch for the IR1 probe
    comes before registration), checked against the research policy's holdout."""
    trial.check_contract_holdout(contract, trial.policy_holdout(root))
    source = contract.get("event_source") or {}
    forms, items = source.get("forms"), source.get("items")
    for name, values in (("event_source.forms", forms), ("event_source.items", items)):
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{name} must be a nonempty list of strings")
    start, end = str(contract.get("release_history_start")), str(contract.get("development_end"))
    for name, value in (("release_history_start", start), ("development_end", end)):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{name} must be an ISO date") from None
    if not start <= end < HOLDOUT_YEAR_START:
        raise ValueError("release_history_start must not follow development_end, which must fall before 2026")
    return Bounds(forms=tuple(forms), items=tuple(items), first_day=edgar.header_first_day(start), last_day=end)


def read_ciks(path: Path) -> list[str]:
    """One CIK per line (leading zeros allowed); blank lines are skipped, anything else is refused."""
    ciks = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        if not CIK.fullmatch(text) or int(text) == 0:
            raise ValueError(f"{path.name} line {number} is not a CIK:{text}")
        ciks.append(str(int(text)))
    if not ciks:
        raise ValueError(f"{path.name} lists no CIK")
    return sorted(set(ciks), key=int)


def universe_ciks(securities: pd.DataFrame, contract: dict[str, Any]) -> list[str]:
    """CIKs of securities in the contract's universe labels whose dated existence overlaps the release history."""
    universe = contract.get("universe") or {}
    categories, exchanges = set(universe.get("categories") or []), set(universe.get("exchanges") or [])
    if not categories or not exchanges:
        raise ValueError("the contract's universe.categories and universe.exchanges are required")
    start, end = str(contract["release_history_start"]), str(contract["development_end"])
    frame = securities.fillna("")
    alive = (frame.valid_from <= end) & ((frame.valid_to == "") | (frame.valid_to >= start))
    chosen = frame[frame.category.isin(categories) & frame.exchange.isin(exchanges) & alive & (frame.cik != "")]
    return sorted({str(int(c)) for c in chosen.cik}, key=int)


def ever_in_universe_ciks(inputs: Path, contract: dict[str, Any], root: Path) -> list[str]:
    """CIKs of securities that are members of at least one month's universe, by the contract's own ranking on the
    Sharadar parser's ``securities.csv`` and ``prices.csv`` (as-traded close and volume only), which must have been
    parsed for this very contract. Reads no adjusted close and computes no return."""
    trial.check_contract_holdout(contract, trial.policy_holdout(root))
    spec = trial.contract_spec(contract)
    record = json.loads((inputs / "sharadar_provenance.json").read_text())
    if record.get("contract_sha256") != trial.contract_hash(contract):
        raise ValueError("the Sharadar inputs were parsed for another contract; rerun the parser on this one")
    for name in ("securities", "prices"):
        output = (record.get("outputs") or {}).get(name) or {}
        if output.get("file") != f"{name}.csv" or output.get("sha256") != digest(inputs / f"{name}.csv"):
            raise ValueError(f"{name}.csv is not the file the Sharadar parser wrote")
    calendar = trial.session_calendar(contract)
    master_frame = pd.read_csv(inputs / "securities.csv", dtype=str, keep_default_na=False, na_values=[""])
    trial.check_master_history(master_frame, spec, spec.master_basis)
    securities = sorted(master_frame.security_id.astype(str).unique())
    sessions = {s: i for i, s in enumerate(calendar.sessions)}
    columns = {s: i for i, s in enumerate(securities)}
    present = np.zeros((len(sessions), len(securities)), dtype=bool)
    close = np.full(present.shape, np.nan)
    volume = np.full(present.shape, np.nan, dtype=np.float32)
    for chunk in pd.read_csv(inputs / "prices.csv", usecols=["security_id", "session", "close_unadjusted", "volume_unadjusted"],
                             dtype={"security_id": str, "session": str}, keep_default_na=False, na_values=[""],
                             chunksize=trial.CHUNK_ROWS):
        days = trial.strict_dates(chunk.session, "prices.session", kind="date", required=True)
        trial.refuse_holdout_rows(days, trial.policy_holdout(root), "prices.session")
        rows, cols = chunk.session.map(sessions), chunk.security_id.map(columns)
        if rows.isna().any() or cols.isna().any():
            raise ValueError("prices.csv holds a row outside the calendar or for a security missing from securities.csv")
        r, k = rows.to_numpy(dtype=np.int64), cols.to_numpy(dtype=np.int64)
        present[r, k] = True
        close[r, k] = chunk.close_unadjusted.to_numpy(dtype=float)
        volume[r, k] = chunk.volume_unadjusted.to_numpy(dtype=float)
    panel = trial.DatesPanel(calendar=calendar, securities=tuple(securities), master=trial.Master(master_frame, securities),
                             present=present, close_unadjusted=close, volume=volume, invalid_input_rows=0, filings={},
                             filing_counts={})
    members = {int(sec) for values in trial.build_universe(panel, spec).values() for sec in values.tolist()}
    ciks = {row.cik for sec in members for row in panel.master.rows.get(sec, []) if row.cik is not None}
    return sorted(ciks, key=int)


def _write_atomically(target: Path, text: str) -> None:
    partial = target.with_name(f".{target.name}.partial")
    partial.write_text(text)
    os.replace(partial, target)


class Store:
    """The output directory, held under a lock for one run: files written whole or not at all, and the 404s seen."""

    def __init__(self, root: Path):
        self.root = outside_every_checkout(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = (self.root / "fetch.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise FetchRefused(f"another fetch holds {self.root / 'fetch.lock'}; one run per directory") from None
        self.submissions, self.headers, self.tmp = self.root / "submissions", self.root / "headers", self.root / "tmp"
        for folder in (self.submissions, self.headers, self.tmp):
            folder.mkdir(parents=True, exist_ok=True)
        for leftover in self.tmp.iterdir():  # only a stopped run's: the lock keeps any live run out
            leftover.unlink()
        self._missing_path = self.root / edgar.NOT_FOUND_RECORD
        self.not_found: set[str] = set(json.loads(self._missing_path.read_text())) if self._missing_path.is_file() else set()
        self._invalid_path = self.root / edgar.INVALID_RECORD
        entries = json.loads(self._invalid_path.read_text()) if self._invalid_path.is_file() else []
        self.invalid: dict[str, dict[str, str]] = {str(entry["url"]): entry for entry in entries}

    def close(self) -> None:
        fcntl.flock(self._lock, fcntl.LOCK_UN)
        self._lock.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def write(self, target: Path, body: bytes) -> None:
        partial = self.tmp / target.name
        partial.write_bytes(body)
        os.replace(partial, target)

    def missing(self, url: str) -> None:
        self.not_found.add(url)
        partial = self.tmp / self._missing_path.name
        partial.write_text(json.dumps(sorted(self.not_found), indent=1))
        os.replace(partial, self._missing_path)

    def set_invalid(self, url: str, entry: dict[str, str] | None) -> None:
        """Record a body that failed its check after its retry budget, or clear the record once a retry passes."""
        if entry is None:
            self.invalid.pop(url, None)
        else:
            self.invalid[url] = dict(entry, url=url)
        partial = self.tmp / self._invalid_path.name
        partial.write_text(json.dumps([self.invalid[k] for k in sorted(self.invalid)], indent=1))
        os.replace(partial, self._invalid_path)


def _obtain(fetcher: Fetcher, store: Store, url: str, target: Path, counts: Counter[str], kind: str, label: str,
            check: Check, entry: dict[str, str], *, retry_invalid: bool = False) -> bool:
    """True when ``target`` is on disk afterwards; fetched only if absent, not a 404 before and not recorded invalid
    before (unless ``retry_invalid``), and written only after ``check`` passes. A body still failing its check after
    its retry budget is recorded in ``invalid.json`` (``entry`` plus the message) and the run goes on; a transport
    failure after the full retry budget still stops it."""
    if target.is_file():
        counts[f"{kind}_already_on_disk"] += 1
        return True
    if url in store.not_found:
        counts[f"{kind}_known_not_found"] += 1
        return False
    if url in store.invalid and not retry_invalid:
        counts[f"{kind}_known_invalid"] += 1
        return False
    try:
        body = fetcher.get(url, label=label, check=check)
    except InvalidBody as error:
        counts[f"{kind}_invalid"] += 1
        store.set_invalid(url, dict(entry, kind=kind, message=str(error)[:300]))
        LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_RECORDED_INVALID", extra=dict(target=label))
        return False
    if url in store.invalid:
        store.set_invalid(url, None)
    if body is None:
        counts[f"{kind}_not_found"] += 1
        store.missing(url)
        return False
    store.write(target, body)
    counts[f"{kind}_fetched"] += 1
    return True


def check_main(cik: str, name: str) -> Check:
    def check(body: bytes) -> None:
        payload = json.loads(body)
        edgar.listed_pages(payload, cik, name)
        edgar.scan_dates(cik, edgar.submission_columns(payload, cik))
    return check


def check_page(cik: str) -> Check:
    def check(body: bytes) -> None:
        edgar.scan_dates(cik, edgar.submission_columns(json.loads(body), cik))
    return check


def check_header(accession: str) -> Check:
    def check(body: bytes) -> None:
        edgar.header_acceptance(body.decode("utf-8", errors="replace"), accession)
    return check


def fetch(ciks: list[str], output_dir: Path, fetcher: Fetcher, bounds: Bounds, *, retry_invalid: bool = False) -> dict[str, int]:
    """Fetch every CIK's submissions, its overflow pages and the headers of its qualifying filings; return counts,
    including ``invalid_recorded``, the entries ``invalid.json`` holds at the end."""
    with Store(output_dir) as store:
        counts: Counter[str] = Counter()
        for cik in ciks:
            name = f"CIK{int(cik):010d}.json"
            main = store.submissions / name
            if not _obtain(fetcher, store, submissions_url(cik), main, counts, "submissions", f"submissions of CIK {cik}",
                           check_main(cik, name), dict(cik=cik), retry_invalid=retry_invalid):
                continue
            payload = json.loads(main.read_text())
            sources = [payload]
            for page_name in edgar.listed_pages(payload, cik, main.name):
                page = store.submissions / page_name
                if _obtain(fetcher, store, overflow_url(page_name), page, counts, "overflow_pages",
                           f"overflow page {page_name} of CIK {cik}", check_page(cik), dict(cik=cik, page=page_name),
                           retry_invalid=retry_invalid):
                    sources.append(json.loads(page.read_text()))
            for content in sources:
                columns = edgar.submission_columns(content, cik)
                edgar.scan_dates(cik, columns)
                for row in edgar.qualifying_rows(columns, bounds.forms, bounds.items, bounds.first_day, bounds.last_day):
                    accession = str(columns["accessionNumber"][row])
                    _obtain(fetcher, store, header_url(cik, accession), store.headers / edgar.header_file_name(accession),
                            counts, "headers", f"header of accession {accession} (CIK {cik})", check_header(accession),
                            dict(cik=cik, accession=accession), retry_invalid=retry_invalid)
            counts["ciks_done"] += 1
        summary = dict(sorted((counts + fetcher.counts).items()), invalid_recorded=len(store.invalid))
        partial = store.tmp / "fetch_summary.json"
        partial.write_text(json.dumps(summary, indent=1))
        os.replace(partial, store.root / "fetch_summary.json")
        return summary


def main(argv: list[str] | None = None, *, transport: Transport = urllib_transport) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    listing = modes.add_parser("list-ciks", allow_abbrev=False, help="write the CIK file from the Sharadar parser's outputs")
    listing.add_argument("--repository-root", type=Path, required=True)
    listing.add_argument("--contract", type=Path, required=True)
    listing.add_argument("--securities", type=Path, help="securities.csv written by the Sharadar parser (full scope)")
    listing.add_argument("--ever-in-universe", type=Path, metavar="INPUTS_DIR",
                         help="the Sharadar parser's output directory: list only CIKs ever in the monthly universe "
                              "(after registration, under the registered contract)")
    listing.add_argument("--output", type=Path, required=True, help="the CIK file to write (outside every git checkout)")
    fetching = modes.add_parser("fetch", allow_abbrev=False, help="fetch submissions and qualifying headers (the owner's word only)")
    fetching.add_argument("--repository-root", type=Path, required=True)
    fetching.add_argument("--contract", type=Path, required=True, help="forms, items and the release-history dates")
    fetching.add_argument("--cik-file", type=Path, required=True, help="one CIK per line")
    fetching.add_argument("--output-dir", type=Path, required=True, help="outside every git checkout")
    fetching.add_argument("--user-agent-file", type=Path, required=True,
                          help="the owner's private file holding the SEC User-Agent (one line); never logged")
    fetching.add_argument("--retry-invalid", action="store_true",
                          help="fetch again the files invalid.json records (they are otherwise never asked again)")
    fetching.add_argument("--requests-per-second", type=float, default=MAX_REQUESTS_PER_SECOND,
                          help=f"at most {MAX_REQUESTS_PER_SECOND:g}")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    bounds = contract_bounds(contract, root)
    if args.mode == "list-ciks":
        if (args.securities is None) == (args.ever_in_universe is None):
            raise ValueError("give exactly one of --securities (full scope) and --ever-in-universe (members only)")
        target = args.output.resolve()
        outside_every_checkout(target.parent)
        if args.securities is not None:
            securities = pd.read_csv(args.securities, dtype=str, keep_default_na=False, na_values=[""])
            ciks = universe_ciks(securities, contract)
        else:
            ciks = ever_in_universe_ciks(args.ever_in_universe.resolve(), contract, root)
        _write_atomically(target, "".join(f"{cik}\n" for cik in ciks))
        LOGGER.info("EARNINGS_TRIAL_EDGAR_CIKS_LISTED", extra=dict(ciks=len(ciks), first_day=bounds.first_day,
                                                                   last_day=bounds.last_day,
                                                                   ever_in_universe=args.ever_in_universe is not None))
        return 0
    user_agent = read_user_agent(args.user_agent_file)
    fetcher = Fetcher(transport, user_agent, rate=args.requests_per_second)
    summary = fetch(read_ciks(args.cik_file), args.output_dir, fetcher, bounds, retry_invalid=args.retry_invalid)
    LOGGER.info("EARNINGS_TRIAL_EDGAR_FETCHED", extra=summary)
    return 1 if (summary.get("invalid_recorded") or summary.get("overflow_pages_not_found")
                 or summary.get("overflow_pages_known_not_found")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
