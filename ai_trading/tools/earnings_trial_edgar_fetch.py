"""Acquisition of the earnings trial's EDGAR inputs: company submissions JSON and qualifying filing headers.

RUN ONLY ON THE OWNER'S WORD. This is the only earnings-trial tool that talks to the SEC. Nothing imports it to
run at import time, no test lets it reach the network (tests pass a local fake transport), and it never runs on
a schedule.

Two modes:

* ``list-ciks`` writes the CIKs to fetch: every CIK of a security in the Sharadar parser's ``securities.csv``
  whose category and exchange are the contract's universe labels and whose dated existence overlaps the release
  history (``release_history_start`` to ``development_end``). It reads no price and contacts nothing.
* ``fetch`` takes that CIK file, an output directory outside every git checkout, and the path of the owner's
  private User-Agent file (one line; a missing or empty file is refused, there is no default, and the text is
  never logged or written: only counts are). For each CIK it fetches the company's submissions JSON and every
  overflow page the JSON lists, then the header of each filing the parser will need
  (``earnings_trial_edgar.qualifying_rows``: a contract form listing a contract item, JSON acceptance date from
  the day before ``release_history_start`` to ``development_end``).

Requests are paced to at most ``MAX_REQUESTS_PER_SECOND`` (5; the SEC publishes a limit of 10 per user). A 429 or
503 reply is retried after its ``Retry-After`` or an exponential backoff, a few times, then the run stops. A
404 is recorded in ``not_found.json`` and not asked again. Every file is written to ``tmp/`` and moved into place
only when complete, so a stopped run resumes where it stopped and nothing on disk is fetched again.

A submissions file runs to the day it is fetched, so it holds 2026 rows, holdout dates included; the contract's
IR2 reading (``drop_after_loading_whole_file``) covers them. Only their dates are read here, to skip them: no
header is ever fetched for a filing dated after development end.

Layout written: ``<output>/submissions/`` (the parser's ``--data-dir``), ``<output>/headers/`` (its
``--header-dir``), ``<output>/not_found.json`` and ``<output>/fetch_summary.json``.

The URL shapes (``submissions_url``, ``overflow_url``, ``header_url``) come from public SEC documentation as
quoted by search results and third-party descriptions, not from a request; each is marked to be verified on the
first real request.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START

LOGGER = get_logger(__name__)
MAX_REQUESTS_PER_SECOND = 5.0
RETRY_STATUSES = (429, 503)
MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 10.0
ALLOWED_HOSTS = ("data.sec.gov", "www.sec.gov")
CIK = re.compile(r"\d{1,10}")


class FetchRefused(RuntimeError):
    """The SEC answered in a way this tool does not retry, or kept refusing after every retry."""


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    retry_after: float | None = None


Transport = Callable[[str, dict[str, str]], Reply]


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


def _retry_after(value: str | None) -> float | None:
    """Seconds from a ``Retry-After`` header given in seconds; a date or anything else falls back to the backoff."""
    return float(value) if value is not None and value.strip().isdigit() else None


def urllib_transport(url: str, headers: dict[str, str]) -> Reply:
    """One HTTPS GET with the standard library; an HTTP error status is returned, not raised."""
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return Reply(int(response.status), response.read())
    except urllib.error.HTTPError as error:
        return Reply(int(error.code), error.read(), _retry_after(error.headers.get("Retry-After")))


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

    def get(self, url: str) -> bytes | None:
        """The body of a 200 reply; ``None`` for a 404. A 429 or 503 (or a dropped connection) is retried with
        backoff; any other status, or too many retries, stops the run."""
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
            raise ValueError(f"only https requests to {', '.join(ALLOWED_HOSTS)} are made: {url}")
        for attempt in range(self._max_attempts):
            self._pace()
            self.counts["requests"] += 1
            try:
                reply = self._transport(url, dict(self._headers))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                self.counts["connection_errors"] += 1
                LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_RETRY", extra=dict(url=url, error=type(error).__name__,
                                                                              attempt=attempt + 1))
                self._sleep(self._backoff * 2 ** attempt)
                continue
            self.counts[f"status_{reply.status}"] += 1
            if reply.status == 200:
                return reply.body
            if reply.status == 404:
                return None
            if reply.status not in RETRY_STATUSES:
                raise FetchRefused(f"SEC replied {reply.status} to {url}; not retried")
            wait = max(reply.retry_after or 0.0, self._backoff * 2 ** attempt)
            LOGGER.warning("EARNINGS_TRIAL_EDGAR_FETCH_RETRY", extra=dict(url=url, status=reply.status, wait_seconds=wait,
                                                                          attempt=attempt + 1))
            self._sleep(wait)
        raise FetchRefused(f"SEC kept refusing {url} after {self._max_attempts} attempts; stop and try later")


def outside_every_checkout(path: Path) -> Path:
    """The output directory, refused inside any git checkout or a protected root: EDGAR files are acquired data."""
    resolved = path.resolve()
    for folder in (resolved, *resolved.parents):
        if (folder / ".git").exists():
            raise ValueError(f"the EDGAR output directory must be outside every git checkout: {resolved} is inside {folder}")
    for protected in trial.PROTECTED_OUTPUT_ROOTS:
        if resolved == protected or protected in resolved.parents:
            raise ValueError(f"the EDGAR output directory may not be inside {protected}")
    return resolved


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


class Store:
    """Files written whole or not at all, and the 404s already seen; nothing on disk is fetched again."""

    def __init__(self, root: Path):
        self.root = root
        self.submissions, self.headers, self.tmp = root / "submissions", root / "headers", root / "tmp"
        for folder in (self.submissions, self.headers, self.tmp):
            folder.mkdir(parents=True, exist_ok=True)
        for leftover in self.tmp.iterdir():  # a run stopped mid-write
            leftover.unlink()
        self._missing_path = root / "not_found.json"
        self.not_found: set[str] = set(json.loads(self._missing_path.read_text())) if self._missing_path.is_file() else set()

    def write(self, target: Path, body: bytes) -> None:
        partial = self.tmp / target.name
        partial.write_bytes(body)
        os.replace(partial, target)

    def missing(self, url: str) -> None:
        self.not_found.add(url)
        partial = self.tmp / self._missing_path.name
        partial.write_text(json.dumps(sorted(self.not_found), indent=1))
        os.replace(partial, self._missing_path)


def _obtain(fetcher: Fetcher, store: Store, url: str, target: Path, counts: Counter[str], kind: str) -> bool:
    """True when ``target`` is on disk afterwards; fetched only if it is absent and was not a 404 before."""
    if target.is_file():
        counts[f"{kind}_already_on_disk"] += 1
        return True
    if url in store.not_found:
        counts[f"{kind}_known_not_found"] += 1
        return False
    body = fetcher.get(url)
    if body is None:
        counts[f"{kind}_not_found"] += 1
        store.missing(url)
        return False
    store.write(target, body)
    counts[f"{kind}_fetched"] += 1
    return True


def fetch(ciks: list[str], output_dir: Path, fetcher: Fetcher, bounds: Bounds) -> dict[str, int]:
    """Fetch every CIK's submissions, its overflow pages and the headers of its qualifying filings; return counts."""
    store = Store(outside_every_checkout(output_dir))
    counts: Counter[str] = Counter()
    for cik in ciks:
        main = store.submissions / f"CIK{int(cik):010d}.json"
        if not _obtain(fetcher, store, submissions_url(cik), main, counts, "submissions"):
            continue
        payload = json.loads(main.read_text())
        sources = [payload]
        for name in edgar.listed_pages(payload, cik, main.name):
            page = store.submissions / name
            if _obtain(fetcher, store, overflow_url(name), page, counts, "overflow_pages"):
                sources.append(json.loads(page.read_text()))
        for content in sources:
            columns = edgar.submission_columns(content, cik)
            edgar.scan_dates(cik, columns)
            for row in edgar.qualifying_rows(columns, bounds.forms, bounds.items, bounds.first_day, bounds.last_day):
                accession = str(columns["accessionNumber"][row])
                _obtain(fetcher, store, header_url(cik, accession), store.headers / edgar.header_file_name(accession),
                        counts, "headers")
        counts["ciks_done"] += 1
    summary = dict(sorted((counts + fetcher.counts).items()))
    partial = store.tmp / "fetch_summary.json"
    partial.write_text(json.dumps(summary, indent=1))
    os.replace(partial, store.root / "fetch_summary.json")
    return summary


def main(argv: list[str] | None = None, *, transport: Transport = urllib_transport) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    listing = modes.add_parser("list-ciks", allow_abbrev=False, help="write the CIK file from the Sharadar parser's securities.csv")
    listing.add_argument("--repository-root", type=Path, required=True)
    listing.add_argument("--contract", type=Path, required=True)
    listing.add_argument("--securities", type=Path, required=True, help="securities.csv written by the Sharadar parser")
    listing.add_argument("--output", type=Path, required=True, help="the CIK file to write (outside every git checkout)")
    fetching = modes.add_parser("fetch", allow_abbrev=False, help="fetch submissions and qualifying headers (the owner's word only)")
    fetching.add_argument("--repository-root", type=Path, required=True)
    fetching.add_argument("--contract", type=Path, required=True, help="forms, items and the release-history dates")
    fetching.add_argument("--cik-file", type=Path, required=True, help="one CIK per line")
    fetching.add_argument("--output-dir", type=Path, required=True, help="outside every git checkout")
    fetching.add_argument("--user-agent-file", type=Path, required=True,
                          help="the owner's private file holding the SEC User-Agent (one line); never logged")
    fetching.add_argument("--requests-per-second", type=float, default=MAX_REQUESTS_PER_SECOND,
                          help=f"at most {MAX_REQUESTS_PER_SECOND:g}")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    bounds = contract_bounds(contract, root)
    if args.mode == "list-ciks":
        target = args.output.resolve()
        outside_every_checkout(target.parent)
        securities = pd.read_csv(args.securities, dtype=str, keep_default_na=False, na_values=[""])
        ciks = universe_ciks(securities, contract)
        target.write_text("".join(f"{cik}\n" for cik in ciks))
        LOGGER.info("EARNINGS_TRIAL_EDGAR_CIKS_LISTED", extra=dict(ciks=len(ciks), first_day=bounds.first_day,
                                                                   last_day=bounds.last_day))
        return 0
    user_agent = edgar.read_user_agent(args.user_agent_file)
    fetcher = Fetcher(transport, user_agent, rate=args.requests_per_second)
    summary = fetch(read_ciks(args.cik_file), args.output_dir, fetcher, bounds)
    LOGGER.info("EARNINGS_TRIAL_EDGAR_FETCHED", extra=summary)
    return 1 if summary.get("overflow_pages_not_found") or summary.get("overflow_pages_known_not_found") else 0


if __name__ == "__main__":
    raise SystemExit(main())
