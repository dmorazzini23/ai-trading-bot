"""Research tool: the SEC company number (CIK) of each security in a licensed daily price file's ticker master.

One research input, kept in a hash-pinned store outside every checkout, that lets the SEC fundamentals store
(``sec_fundamentals``) and the earnings calendar (``earnings_calendar``), both keyed by CIK, be joined to the price
file's securities, keyed by the master's permanent security id (``permaticker``), point in time. Nothing here is read
by the running bot; nothing is fetched.

Inputs: the master export (``MASTER_COLUMNS``; a Sharadar TICKERS CSV, read once and hashed from the same bytes it
parses) and, optionally, the directory of daily price files (one headerless CSV per date named ``YYYY-MM-DD.csv``,
whose first two fields are the price ticker and the date), used only for the dates on which each ticker has a row.
No price is read and nothing is computed from prices.

Stages (``python -m ai_trading.tools.cik_security_map --root DIR <stage>``; the root is outside every checkout):

* ``build --master FILE [--price-days-dir DIR] [--upper-bound DAY]``: the map into ``<root>/map/securities.csv`` with
  ``manifest.json`` (inputs and their hashes, this module's hash, the rule counts, ``map_sha256``).
* ``validate --expected-map-sha256 X --master FILE [--price-days-dir DIR]``: reads the store through the reader (every
  check below), then rebuilds the map in memory from the inputs and refuses any difference (inputs changed, or a
  build that is not deterministic).
* ``coverage --expected-map-sha256 X --fundamentals-root DIR --expected-fundamentals-sha256 Y [--include-supplement
  NAME] [--calendar-root DIR --expected-calendar-sha256 Z]``: whole-window counts, into the private
  ``<root>/coverage/coverage.json``, of how the SEC stores' companies and the map's securities cover each other. It is
  a diagnostic over the whole window (it uses each security's eventual last date and each company's later filings)
  and must never feed a trial's selection.

The map (one row per master security whose ``table`` is ``sharadar.PRICE_TABLE``; ``MAP_COLUMNS``):

* ``security_id`` is the permanent id; ``price_ticker`` the master's ticker, the key of the daily files. Among the
  securities first priced by the upper bound, the id and the ticker must each be unique (refused otherwise, naming
  master line numbers, never values): a dated ticker history is not a format this builder knows.
* ``cik`` is read from the ``secfilings`` link by ``earnings_trial_sharadar.cik_from_secfilings`` (the master has no
  CIK column); blank when the link is absent, holds no CIK or holds CIK 0 (counted).
* ``first_price_date`` and ``last_price_date`` are the master's own fields. A security first priced after the upper
  bound is left out and counted. A last price date on or after the bound is stored blank (priced through the bound),
  so no date after the bound, holdout dates included, reaches the store; that date is only compared with the bound.
  The reader refuses a stored date after the bound.
* With ``--price-days-dir``, ``observed_first_price_date`` and ``observed_last_price_date`` are the first and last
  file in which the security's ticker has a row. The file names are checked first: a directory without files, a name
  that is not an ISO date, or a date after the bound stops the build before any file is opened (the refusal names no
  late date). Every row must carry its file's date. Disagreements with the master are counted, never repaired; the
  join uses the master's span.

Facts after the bound: no date after it reaches ``securities.csv``, a view or the coverage report, and none decides
which securities are kept or refused. A few manifest counts are of the export as a whole and so reflect later facts:
``master_rows_read`` and ``master_dropped_first_priced_after_bound`` (listings after the bound), and the label and
CUSIP counts, which use last recorded values. They are provenance, never read by a join.

Rules for the hard cases, each counted in the manifest (``counts``) and each with a refusal or a stated default:

* (a) Several securities on one CIK (share classes, units, preferreds, a relisting under a new id). A company's filing
  or announcement attaches to the securities of its CIK that are priced on the day and that the caller's policy
  admits, under ``JoinPolicy.shared_cik``, which has no default: ``all_flagged`` (every one, flagged ``shared``),
  ``unique_only`` (only when exactly one remains, else unmapped ``ambiguous_shared_cik``) or
  ``prefer_primary_class_label`` (exactly one remains, or exactly one of them carries a category ending in "Primary
  Class"; else unmapped). Counted: CIKs with one and with several securities, and how many of the latter have
  securities priced on a common day (within common stock, or with a preferred) or only one after another.
* (b) A security whose registrant changed (holding-company reorganisation, redomicile, a merger the ticker survives).
  The master holds one CIK per security, its current one, so earlier filings sit under another CIK the master does
  not name. What held data can show without guessing is that the named CIK had no filing in the fundamentals store by
  the day: given the caller's own ``FundamentalsRead`` as of the day (midnight New York at its start, exactly) as
  ``evidence``, such a security is unmapped, missing data and never a later filing. The reason says what the evidence
  shows: ``cik_filing_indexed_not_in_store`` when the EDGAR index lists filings of the CIK filed by then that the
  store lacks; otherwise ``cik_no_filing_visible``, which has three causes the held data cannot tell apart on the day:
  a new listing awaiting its first periodic report, a later registrant (earlier reports under another CIK), or a CIK
  whose reports the store never holds (forms or filers outside the XBRL financial statement data sets). Whether the
  store ever holds a CIK is a fact about later filings, so it is never a reason; the coverage stage counts it. A CIK
  with a visible filing whose latest may be stale (the index lists a newer one the store lacks) stays mapped and says
  so. Before the store's history is complete (``FundamentalsRead.history_complete_from_utc``) the check is not
  possible and the result says so (``before_evidence_history``). The limit, stated plainly: an earlier registrant is
  never identified, and a security attached to a CIK that was already filing for another business before the change
  (a reverse merger) is not detected unless another security shares that CIK on the day (rule a). Undated signals in
  the master (a CUSIP list with several issuer codes; a CIK whose securities follow one another) are counted only:
  they carry no date, so no span can be located, and using them as a filter would be hindsight.
* (c) Securities with no CIK are kept with a blank CIK and never mapped (``no_cik_in_master``). A CIK of an SEC store
  that no security carries maps to nothing (``no_security_known_by_day``); the coverage stage counts both directions.
* (d) Ticker reuse. The map is keyed by the permanent id; the ticker is the master's last recorded one, a snapshot
  key the daily files share, never a dated identity. Duplicated tickers are refused; the price-days check counts
  tickers with rows that the map does not hold and rows dated outside the master's span of their security.
* (e) Categories and foreign issuers. Category and exchange filtering is the caller's explicit choice
  (``JoinPolicy.categories`` and ``exchanges``: the labels admitted, or ``ANY``). The policies are named once when the
  reader opens and checked there against every label of the map, so the check is the same for every day; a view
  answers only for those policies. The labels are the master's last recorded ones. Foreign private issuers file 20-F
  or 40-F rather than 10-K or 10-Q; the point-in-time way to tell them is the form of the filing that gave a
  fundamentals row (``latest_form``), not the label; the coverage stage counts CIKs by the forms they filed.

Point in time. The master is one current snapshot, not a dated history. Knowable at a past day D: that a security
existed and was first priced on or before D, that it was priced on D (its last price date is on or after D) or that
its pricing had ended before D (and on which day). "Priced on D" means D falls inside the master's span; a bar
missing inside the span (a halt, a gap) is not seen here, only in the daily files. Hindsight, unavoidable and named
(``HINDSIGHT_FLAGS``): the CIK link (``snapshot_cik_link``), the ticker (``snapshot_price_ticker``) and the category
and exchange labels (``last_recorded_labels``). Every join result carries the flags it depends on in ``hindsight``;
``MapView.securities`` is a frame and cannot, so ``MapView.hindsight`` names all three for it. Never returned for D: a
security first priced after D (an id unknown by D and an id first priced later are not told apart:
``not_known_by_day``), a security's last price date after D, its observed dates, or anything after the bound.
``CikSecurityMapReader.as_of(D)`` returns a ``MapView`` holding only that (views are built only there); the reader's private state holds the whole
map and its public attributes do not depend on any day.

Pinning: ``map_sha256`` covers the definition, which holds ``join_fingerprint`` (every answer of the join code over a
fixed synthetic map, so join behaviour is pinned, as ``sec_fundamentals.rule_fingerprint`` pins its rules), the
stored file's hash, the inputs' hashes and sizes and the rule counts (not the build time or the input paths). A
rebuild of the same inputs by the same rules keeps it; a change in join behaviour changes it. The reader refuses a
manifest whose schema, definition or code hashes (``CODE_FILES``) differ from the running code (rerun build), any
manifest field under the hash that was edited, a store file whose hash is not the manifest's, and a ``map_sha256``
that is not the caller's.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_calendar as cal
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_sharadar as sharadar
from ai_trading.tools import sec_fundamentals as sf
from ai_trading.tools.registered_strategy_trial import digest, write_json
from ai_trading.tools.research_feasibility import NEW_YORK

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BUILDER_VERSION = "cik_security_map_v2"
MANIFEST_SCHEMA = "cik_security_map_manifest_v2"
CODE_FILES = ("tools/cik_security_map.py", "tools/earnings_trial_sharadar.py")
DEFAULT_UPPER_BOUND = "2025-12-31"
MAP_DIR, COVERAGE_DIR = "map", "coverage"
SECURITIES_FILE, MANIFEST_FILE, COVERAGE_FILE = "securities.csv", "manifest.json", "coverage.json"
MASTER_COLUMNS = ("table", "permaticker", "ticker", "category", "exchange", "firstpricedate", "lastpricedate",
                  "secfilings", "cusips")
MAP_COLUMNS = ["security_id", "price_ticker", "cik", "category", "exchange", "first_price_date", "last_price_date",
               "observed_first_price_date", "observed_last_price_date"]
VIEW_COLUMNS = ["security_id", "price_ticker", "cik", "category", "exchange", "first_price_date", "last_price_date"]
DATE_COLUMNS = ("first_price_date", "last_price_date", "observed_first_price_date", "observed_last_price_date")
HASHED_MANIFEST_FIELDS = ("definition_sha256", "outputs", "inputs", "counts")
PRICE_DAY_FILE = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv")
CUSIP_ISSUER_LENGTH = 6
PRIMARY_CLASS_SUFFIX = "Primary Class"
ANY: Literal["any"] = "any"
SHARED_CIK_POLICIES = ("all_flagged", "unique_only", "prefer_primary_class_label")
FOREIGN_FORMS = ("20-F", "20-F/A", "40-F", "40-F/A")
NEW_LISTING_DAYS = 120  # coverage diagnostic only: a first periodic report due within about four months of a listing
STALE_FILER_DAYS = 400  # coverage diagnostic only: priced this long after the CIK's last held filing
HINDSIGHT_FLAGS = {
    "snapshot_cik_link": "the CIK is the master's current link for the security; at a past day its registrant may "
                         "have been another CIK",
    "snapshot_price_ticker": "the ticker is the security's last recorded ticker, the daily files' key; at a past day "
                             "it may have traded under another",
    "last_recorded_labels": "category and exchange are the security's last recorded labels; the policy filtered or "
                            "chose by them",
}
CIK_TO_SECURITY_REASONS = {
    "unique": "exactly one security of the CIK is priced on the day within the policy",
    "shared_all_flagged": "several securities of the CIK are priced on the day within the policy; all are returned",
    "primary_class_label": "several remain; exactly one carries a primary-class category label and is returned",
    "ambiguous_shared_cik": "several remain and the policy returns none of them",
    "left_out_by_labels": "securities of the CIK are priced on the day, but the policy's labels admit none of them",
    "no_security_priced_on_day": "the CIK's securities known by the day are no longer priced on it",
    "no_security_known_by_day": "the map holds no security of the CIK first priced on or before the day (none at "
                                "all, or only later: not told apart)",
}
SECURITY_TO_CIK_REASONS = {
    "mapped": "the security is priced on the day and carries a CIK",
    "not_known_by_day": "the map holds no security with this id first priced on or before the day (unknown, or only "
                        "later: not told apart)",
    "after_last_price_date": "the security's pricing ended before the day",
    "no_cik_in_master": "the master gives the security no CIK",
    "cik_no_filing_visible": "the evidence holds no filing of the CIK public by the day and its index shows none "
                             "missing; three causes the held data cannot tell apart on the day: a new listing "
                             "awaiting its first periodic report, a later registrant (earlier reports under another "
                             "CIK), or a CIK whose reports the store never holds (forms or filers outside the XBRL "
                             "financial statement data sets)",
    "cik_filing_indexed_not_in_store": "the evidence holds no filing of the CIK public by the day, but the EDGAR "
                                       "index lists filings of it filed by then that the store lacks (missing data)",
    "cik_quarantined_in_fundamentals": "the fundamentals store has quarantined the CIK by the day",
}
REGISTRANT_CHECKS = ("not_checked", "cik_filing_visible", "cik_filing_visible_latest_may_be_stale",
                     "cik_no_filing_visible", "cik_filing_indexed_not_in_store", "before_evidence_history")


# --- definition -----------------------------------------------------------------------------------------------------

def definition(bound: str) -> dict[str, Any]:
    """What a map built under this bound means; its hash identifies the rules, join behaviour included."""
    return dict(builder_version=BUILDER_VERSION, upper_bound=bound, source="sharadar_tickers_snapshot",
                price_table=sharadar.PRICE_TABLE, master_columns=list(MASTER_COLUMNS), map_columns=MAP_COLUMNS,
                cik="cik_from_secfilings_query_value_blank_when_absent_or_zero",
                key="permaticker_unique_ticker_unique_among_securities_first_priced_by_bound_refused_otherwise",
                span="master_first_and_last_price_dates_first_after_bound_left_out_last_on_or_after_bound_blank",
                observed="price_day_files_ticker_presence_names_checked_first_none_after_bound_rows_carry_file_date",
                shared_cik_policies=list(SHARED_CIK_POLICIES), primary_class_suffix=PRIMARY_CLASS_SUFFIX,
                registrant="evidence_exactly_as_of_start_of_day_unmapped_when_no_filing_visible_index_gap_told_apart",
                hindsight_flags=HINDSIGHT_FLAGS, cik_to_security_reasons=sorted(CIK_TO_SECURITY_REASONS),
                security_to_cik_reasons=sorted(SECURITY_TO_CIK_REASONS), registrant_checks=list(REGISTRANT_CHECKS),
                cusip_issuer_length=CUSIP_ISSUER_LENGTH, hashed_manifest_fields=list(HASHED_MANIFEST_FIELDS),
                join_fingerprint=join_fingerprint())


def definition_hash(bound: str) -> str:
    return hashlib.sha256(json.dumps(definition(bound), sort_keys=True).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {name: digest(REPOSITORY_ROOT / "ai_trading" / name) for name in CODE_FILES}


def map_hash(manifest: Mapping[str, Any]) -> str:
    """What a caller pins: the manifest's ``HASHED_MANIFEST_FIELDS`` (the definition's hash, the stored file's hash and
    rows, the inputs' hashes and sizes, the rule counts)."""
    payload = {name: manifest[name] for name in HASHED_MANIFEST_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def normal_cik(cik: str | int) -> str:
    """A CIK as the SEC stores key it: digits without leading zeros."""
    text = str(cik).strip()
    if not sf.CIK_TEXT.fullmatch(text) or int(text) == 0:
        raise ValueError(f"not a CIK: {cik!r}")
    return str(int(text))


# --- build ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PriceDays:
    """The first and last daily file in which each ticker has a row, and what was read."""

    first_seen: Mapping[str, str]
    last_seen: Mapping[str, str]
    details: Mapping[str, Any]
    directory: str


def scan_price_days(directory: Path, bound: str) -> PriceDays:
    """Ticker presence by date in the daily files. Every file name is checked before any file is opened: no file at
    all, a name that is not ``YYYY-MM-DD.csv`` or a date after the bound stops the scan. Only the first two fields of a
    row are read; a row whose second field is not its file's date stops it too."""
    names = sorted(path.name for path in directory.iterdir())
    if not names:
        raise ValueError("the price-day directory holds no file; nothing could be checked")
    days = []
    for name in names:
        match = PRICE_DAY_FILE.fullmatch(name)
        if match is None:
            raise ValueError("the price-day directory holds a file not named YYYY-MM-DD.csv")
        days.append(match.group(1))
    trial.strict_dates(pd.Series(days, dtype=object), "price-day file name", kind="date", required=True)
    late = sum(day > bound for day in days)
    if late:
        raise ValueError(f"{late} price-day file(s) are dated after the upper bound {bound}; no file after the bound may "
                         "sit in the directory, and none was opened")
    first: dict[bytes, str] = {}
    last: dict[bytes, str] = {}
    files = hashlib.sha256()
    rows = empty = 0
    for day in days:
        data = (directory / f"{day}.csv").read_bytes()
        files.update(f"{day}.csv {hashlib.sha256(data).hexdigest()}\n".encode())
        stamp, count = day.encode(), 0
        for number, line in enumerate(data.split(b"\n"), start=1):
            if not line:
                continue
            parts = line.split(b",", 2)
            if len(parts) < 3 or parts[1] != stamp or not parts[0]:
                raise ValueError(f"price-day file {day}.csv line {number} does not start with a ticker and its own date")
            first.setdefault(parts[0], day)
            last[parts[0]] = day
            count += 1
        rows += count
        empty += int(count == 0)
    details = dict(files=len(days), empty_files=empty, rows=rows, first_file_date=days[0], last_file_date=days[-1],
                   sha256=files.hexdigest())
    return PriceDays(first_seen={k.decode(): v for k, v in first.items()},
                     last_seen={k.decode(): v for k, v in last.items()}, details=details,
                     directory=str(directory.resolve()))


def read_master(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The master's ``MASTER_COLUMNS`` from one read of its bytes; its price dates are checked as strict ISO dates
    before any other column is parsed. The frame's index is the master's line number."""
    data = path.read_bytes()
    header = list(pd.read_csv(io.BytesIO(data), nrows=0).columns)
    missing = [c for c in MASTER_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"the master lacks columns:{','.join(missing)}")
    dates = pd.read_csv(io.BytesIO(data), usecols=["firstpricedate", "lastpricedate"], dtype=str,
                        keep_default_na=False, na_values=[""])
    for column in ("firstpricedate", "lastpricedate"):
        trial.strict_dates(dates[column], f"master.{column}", kind="date", required=False)
    frame = pd.read_csv(io.BytesIO(data), usecols=list(MASTER_COLUMNS), dtype=str, keep_default_na=False)
    frame.index = frame.index + 2  # line 1 is the header
    return frame, dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def _issuer_codes(cusips: str) -> int:
    return len({code[:CUSIP_ISSUER_LENGTH] for code in cusips.split() if code})


def _overlap(spans: list[tuple[str, str, str]], bound: str) -> list[tuple[str, str]]:
    """The category pairs of securities priced on a common day; a blank last date runs to the bound."""
    pairs = []
    for i, (first_a, last_a, label_a) in enumerate(spans):
        for first_b, last_b, label_b in spans[i + 1:]:
            if first_a <= (last_b or bound) and first_b <= (last_a or bound):
                pairs.append((label_a, label_b))
    return pairs


def sharing_counts(table: pd.DataFrame, bound: str) -> dict[str, int]:
    """Rule (a) and the undated rule (b) signal of securities following one another on one CIK."""
    with_cik = table[table.cik != ""]
    sizes = with_cik.groupby("cik").size()
    several = set(sizes[sizes > 1].index)
    counts = Counter(a_ciks_with_one_security=int((sizes == 1).sum()), a_ciks_with_several_securities=len(several),
                     a_securities_on_ciks_with_several=int(sizes[sizes > 1].sum()))
    for _, group in with_cik[with_cik.cik.isin(several)].groupby("cik"):
        pairs = _overlap(list(zip(group.first_price_date, group.last_price_date, group.category)), bound)
        if not pairs:
            counts["b_ciks_with_securities_one_after_another_only"] += 1
            continue
        counts["a_ciks_with_securities_priced_on_a_common_day"] += 1
        counts["a_of_which_two_common_stock_labels"] += int(any("Common Stock" in a and "Common Stock" in b
                                                                for a, b in pairs))
        counts["a_of_which_a_preferred_label"] += int(any("Preferred" in a or "Preferred" in b for a, b in pairs))
    return dict(sorted(counts.items()))


def _refuse_repeats(values: pd.Series, label: str) -> None:
    """Refuse a blank or repeated value, naming master line numbers and a count, never a value."""
    blank = values[values == ""]
    if len(blank):
        raise ValueError(f"{len(blank)} {sharadar.PRICE_TABLE} row(s) of the master have no {label} (first on line "
                         f"{blank.index[0]})")
    repeated = values[values.duplicated(keep=False)]
    if len(repeated):
        raise ValueError(f"{len(repeated)} {sharadar.PRICE_TABLE} rows of the master priced by the bound share a "
                         f"{label} (first on lines {repeated.index[0]} and {repeated.index[1]}); a dated history is "
                         "not a format this builder knows")


def compute_map(master: Path, price_days_dir: Path | None, bound: str) -> tuple[pd.DataFrame, dict[str, Any],
                                                                                    dict[str, Any], dict[str, str]]:
    """The map, its inputs' provenance, the rule counts and the input paths; deterministic for the same inputs."""
    frame, master_input = read_master(master)
    counts: Counter[str] = Counter(master_rows_read=len(frame))
    rows = frame[frame["table"] == sharadar.PRICE_TABLE]
    counts["master_dropped_other_tables"] += len(frame) - len(rows)
    unpriced = rows.firstpricedate == ""
    later = ~unpriced & (rows.firstpricedate > bound)
    counts["master_dropped_without_first_price_date"] += int(unpriced.sum())
    counts["master_dropped_first_priced_after_bound"] += int(later.sum())
    rows = rows[~(unpriced | later)]
    _refuse_repeats(rows.permaticker.str.strip(), "permanent security id (permaticker)")
    _refuse_repeats(rows.ticker.str.strip(), "ticker")
    first, last = rows.firstpricedate, rows.lastpricedate
    backwards = (last != "") & (last < first)
    if backwards.any():
        raise ValueError(f"{int(backwards.sum())} master row(s) have a last price date before the first (first on line "
                         f"{backwards[backwards].index[0]})")
    open_at_bound = (last == "") | (last >= bound)
    counts["last_price_date_blank_or_on_or_after_bound_stored_blank"] += int(open_at_bound.sum())
    links = rows.secfilings.str.strip()
    ciks = rows.secfilings.map(sharadar.cik_from_secfilings)
    counts["c_securities_without_secfilings_link"] += int((links == "").sum())
    counts["c_securities_with_link_but_no_cik"] += int(((links != "") & (ciks == "")).sum())
    counts["c_securities_with_cik_zero_blanked"] += int((ciks == "0").sum())
    ciks = ciks.where(ciks != "0", "")
    counts["b_securities_with_several_cusip_issuer_codes"] += int((rows.cusips.map(_issuer_codes) > 1).sum())
    table = pd.DataFrame(dict(security_id=rows.permaticker.str.strip(), price_ticker=rows.ticker.str.strip(), cik=ciks,
                              category=rows.category.str.strip(), exchange=rows.exchange.str.strip(),
                              first_price_date=first, last_price_date=last.where(~open_at_bound, ""),
                              observed_first_price_date="", observed_last_price_date=""))
    inputs: dict[str, Any] = dict(master=master_input, price_days=None)
    paths = dict(master=str(master.resolve()))
    if price_days_dir is not None:
        days = scan_price_days(price_days_dir, bound)
        inputs["price_days"] = dict(days.details)
        paths["price_days"] = days.directory
        counts.update(price_day_counts(table, days))
        table["observed_first_price_date"] = table.price_ticker.map(days.first_seen).fillna("")
        table["observed_last_price_date"] = table.price_ticker.map(days.last_seen).fillna("")
    table = table.assign(order=pd.to_numeric(table.security_id, errors="coerce")).sort_values(
        ["order", "security_id"], kind="stable").drop(columns="order").reset_index(drop=True)
    counts["securities_written"] = len(table)
    counts.update(sharing_counts(table, bound))
    if counts["master_rows_read"] != counts["securities_written"] + sum(
            v for k, v in counts.items() if k.startswith("master_dropped_")):
        raise ValueError("master row accounting does not balance")
    labels = {column: {str(k): int(v) for k, v in sorted(table[column].value_counts().items())}
              for column in ("category", "exchange")}
    return table[MAP_COLUMNS], inputs, dict(sorted(counts.items())) | dict(e_securities_by_label=labels), paths


def price_day_counts(table: pd.DataFrame, days: PriceDays) -> dict[str, int]:
    """Rule (d): daily-file tickers the map does not hold, and the master's spans against the files' presence, compared
    only inside the files' own date range."""
    start, end = str(days.details["first_file_date"]), str(days.details["last_file_date"])
    seen_first = table.price_ticker.map(days.first_seen).fillna("")
    seen_last = table.price_ticker.map(days.last_seen).fillna("")
    seen = seen_first != ""
    first, last = table.first_price_date, table.last_price_date
    inside = (first <= end) & ((last == "") | (last >= start))
    return dict(
        d_price_tickers_not_in_map=len(set(days.first_seen) - set(table.price_ticker)),
        d_securities_with_rows_before_master_first_date=int((seen & (seen_first < first)).sum()),
        d_securities_with_rows_after_master_last_date=int((seen & (last != "") & (seen_last > last)).sum()),
        d_securities_first_row_later_than_master_first_date=int((seen & (first >= start) & (seen_first > first)).sum()),
        d_securities_last_row_earlier_than_master_last_date=int(
            (seen & (last != "") & (last <= end) & (seen_last < last)).sum()),
        d_securities_without_rows_inside_file_range=int((inside & ~seen).sum()))


def build(root: Path, *, master: Path, price_days_dir: Path | None = None, bound: str = DEFAULT_UPPER_BOUND,
          repository_root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Write ``<root>/map/securities.csv`` and its manifest; nothing is fetched."""
    bound = cal.check_upper_bound(bound, repository_root)
    out = trial.outside_every_checkout(root) / MAP_DIR
    if not master.is_file():
        raise ValueError(f"the master export is not a file: {master}")
    trial.local_data_directory(master.resolve().parent, repository_root)
    if price_days_dir is not None:
        trial.local_data_directory(price_days_dir.resolve(), repository_root)
    table, inputs, counts, paths = compute_map(master, price_days_dir, bound)
    out.mkdir(parents=True, exist_ok=True)
    data = table.to_csv(index=False).encode()
    partial = out / f".{SECURITIES_FILE}.partial"
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as stream:  # owner-only, like the manifest: the rows come from licensed data
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)
    os.replace(partial, out / SECURITIES_FILE)
    manifest: dict[str, Any] = dict(
        schema=MANIFEST_SCHEMA, builder_version=BUILDER_VERSION, upper_bound=bound, definition=definition(bound),
        definition_sha256=definition_hash(bound), code_sha256=code_hashes(), inputs=inputs, input_paths=paths,
        counts=counts, outputs={SECURITIES_FILE: dict(sha256=hashlib.sha256(data).hexdigest(), rows=len(table))},
        network_used=False, built_at_utc=datetime.now(UTC).strftime(sf.STAMP))
    manifest = json.loads(json.dumps(manifest))
    manifest["map_sha256"] = map_hash(manifest)
    write_json(out / MANIFEST_FILE, manifest)
    return manifest


# --- read -----------------------------------------------------------------------------------------------------------

def read_manifest(root: Path) -> tuple[dict[str, Any], str]:
    """The map's manifest and the SHA-256 of its bytes, refused unless its schema, bound, definition and code hashes
    are those of the running code (else: rerun build) and its own ``map_sha256`` verifies over the hashed fields."""
    data = (root.resolve() / MAP_DIR / MANIFEST_FILE).read_bytes()
    manifest: dict[str, Any] = json.loads(data)
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("builder_version") != BUILDER_VERSION:
        raise ValueError(f"the map manifest is not a {MANIFEST_SCHEMA} / {BUILDER_VERSION} manifest; rerun build")
    bound = cal.check_upper_bound(str(manifest.get("upper_bound")))
    if manifest.get("definition_sha256") != definition_hash(bound) or manifest.get("definition") != definition(bound):
        raise ValueError("the map was built under another definition (or the join code now behaves differently); "
                         "rerun build")
    stale = sorted(n for n, sha in code_hashes().items() if (manifest.get("code_sha256") or {}).get(n) != sha)
    if stale:
        raise ValueError(f"the map was built by other code ({', '.join(stale)} differ); rerun build")
    if manifest.get("map_sha256") != map_hash(manifest):
        raise ValueError("the manifest's map_sha256 does not match its own contents; rerun build")
    days = manifest["inputs"].get("price_days")
    if days and not days["last_file_date"] <= bound:
        raise ValueError("the manifest records a price-day file after the bound; rerun build")
    return manifest, hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class JoinPolicy:
    """The caller's explicit choices; none has a default. ``categories`` and ``exchanges`` are the master labels
    admitted (their last recorded values), or ``ANY``; ``shared_cik`` is one of ``SHARED_CIK_POLICIES``."""

    categories: tuple[str, ...] | Literal["any"]
    exchanges: tuple[str, ...] | Literal["any"]
    shared_cik: str

    def __post_init__(self) -> None:
        for name in ("categories", "exchanges"):
            value = getattr(self, name)
            if isinstance(value, str):
                if value != ANY:
                    raise ValueError(f"{name} must be a tuple of labels or ANY, not {value!r}")
            elif not isinstance(value, tuple) or not value or not all(isinstance(v, str) and v for v in value):
                raise ValueError(f"{name} must be a non-empty tuple of labels, or ANY")
        if self.shared_cik not in SHARED_CIK_POLICIES:
            raise ValueError(f"shared_cik must be one of {', '.join(SHARED_CIK_POLICIES)}; there is no default")

    @property
    def hindsight(self) -> tuple[str, ...]:
        uses_labels = (self.categories != ANY or self.exchanges != ANY
                       or self.shared_cik == "prefer_primary_class_label")
        return ("snapshot_cik_link", "last_recorded_labels") if uses_labels else ("snapshot_cik_link",)

    def admits(self, category: str, exchange: str) -> bool:
        return ((self.categories == ANY or category in self.categories)
                and (self.exchanges == ANY or exchange in self.exchanges))


def resolve_shared(candidates: list[tuple[str, str]], policy: JoinPolicy) -> tuple[str, str, tuple[str, ...]]:
    """Status, reason and securities for the (security id, category) pairs a policy admits on one day."""
    if len(candidates) == 1:
        return "mapped", "unique", (candidates[0][0],)
    if policy.shared_cik == "all_flagged":
        return "mapped", "shared_all_flagged", tuple(sec for sec, _ in candidates)
    if policy.shared_cik == "prefer_primary_class_label":
        primary = [sec for sec, category in candidates if category.endswith(PRIMARY_CLASS_SUFFIX)]
        if len(primary) == 1:
            return "mapped", "primary_class_label", (primary[0],)
    return "unmapped", "ambiguous_shared_cik", ()


@dataclass(frozen=True)
class SecuritiesForCik:
    """The securities a CIK's filing or announcement attaches to on one day under one policy."""

    cik: str
    day: date
    policy: JoinPolicy
    status: str  # "mapped" or "unmapped"
    reason: str  # CIK_TO_SECURITY_REASONS
    securities: tuple[str, ...]
    candidates: tuple[str, ...]  # the CIK's securities priced on the day that the policy's labels admit
    left_out_by_labels: int  # the CIK's securities priced on the day that the labels leave out
    shared: bool
    hindsight: tuple[str, ...]
    map_sha256: str


@dataclass(frozen=True)
class CikForSecurity:
    """A security's CIK on one day, or why it has none."""

    security_id: str
    day: date
    status: str  # "mapped" or "unmapped"
    reason: str  # SECURITY_TO_CIK_REASONS
    cik: str | None
    shared_with: tuple[str, ...]  # other securities priced on the day on the same CIK, whatever their labels
    registrant_check: str  # REGISTRANT_CHECKS
    evidence_as_of_utc: datetime | None  # the evidence's cut: midnight New York at the start of the day, or None
    evidence_store_sha256: str | None
    hindsight: tuple[str, ...]
    map_sha256: str


@dataclass(frozen=True)
class PriceTickerMatch:
    """The security a daily file's ticker names on one day, or ``None``."""

    ticker: str
    day: date
    security_id: str | None
    hindsight: tuple[str, ...]
    map_sha256: str


@dataclass(frozen=True)
class ViewRow:
    security_id: str
    price_ticker: str
    cik: str
    category: str
    exchange: str
    first_price_date: str
    last_price_date: str  # blank while priced on the view's day; else the day pricing ended, before it

    @property
    def priced(self) -> bool:
        return self.last_price_date == ""


@dataclass(frozen=True)
class MapView:
    """The map as of one day: only securities first priced on or before it, a last price date only when it falls
    before the day, and nothing from the price-day files. ``securities`` (``VIEW_COLUMNS``) is a frame and cannot carry
    flags; ``hindsight`` names what it depends on. ``securities_for_cik`` answers only for the policies the reader was
    opened with."""

    day: date
    securities: pd.DataFrame
    hindsight: tuple[str, ...]
    upper_bound: str
    map_sha256: str
    manifest_sha256: str
    policies: tuple[JoinPolicy, ...]
    _rows: Mapping[str, ViewRow] = field(repr=False)
    _by_cik: Mapping[str, tuple[str, ...]] = field(repr=False)
    _by_ticker: Mapping[str, str] = field(repr=False)

    def securities_for_cik(self, cik: str | int, policy: JoinPolicy) -> SecuritiesForCik:
        """Rule (a): the securities of ``cik`` priced on the day that ``policy`` attaches its filing to."""
        if policy not in self.policies:
            raise ValueError("name the policy when opening the reader (policies=...), where its labels are checked "
                             "once for the whole map")
        key = normal_cik(cik)
        known = [self._rows[sec] for sec in self._by_cik.get(key, ())]
        priced = [row for row in known if row.priced]
        admitted = [(row.security_id, row.category) for row in priced if policy.admits(row.category, row.exchange)]
        if admitted:
            status, reason, chosen = resolve_shared(admitted, policy)
        else:
            status, chosen = "unmapped", ()
            reason = ("left_out_by_labels" if priced else "no_security_priced_on_day" if known
                      else "no_security_known_by_day")
        return SecuritiesForCik(cik=key, day=self.day, policy=policy, status=status, reason=reason, securities=chosen,
                                candidates=tuple(sec for sec, _ in admitted),
                                left_out_by_labels=len(priced) - len(admitted), shared=len(admitted) > 1,
                                hindsight=policy.hindsight, map_sha256=self.map_sha256)

    def cik_for_security(self, security_id: str, *, evidence: sf.FundamentalsRead | None) -> CikForSecurity:
        """The security's CIK on the day, or the reason it has none. ``evidence`` is the caller's ``FundamentalsRead``
        as of the view's day (exactly midnight New York at its start, the repository's reading of a date) covering the
        CIKs concerned, or ``None`` to skip the registrant check (rule b) explicitly. Any other cut is refused: a later
        one would show filings made after the day began, an earlier one would miss filings."""
        sec = str(security_id).strip()
        row = self._rows.get(sec)

        def result(status: str, reason: str, cik: str | None = None, check: str = "not_checked",
                   shared: tuple[str, ...] = (), hindsight: tuple[str, ...] = ("snapshot_cik_link",)) -> CikForSecurity:
            return CikForSecurity(security_id=sec, day=self.day, status=status, reason=reason, cik=cik,
                                  shared_with=shared, registrant_check=check,
                                  evidence_as_of_utc=None if evidence is None else evidence.as_of_utc.astimezone(UTC),
                                  evidence_store_sha256=None if evidence is None else evidence.store_sha256,
                                  hindsight=hindsight, map_sha256=self.map_sha256)

        if evidence is not None and evidence.as_of_utc != cal.as_of_instant(self.day):
            raise ValueError(f"the evidence is as of {evidence.as_of_utc.isoformat()}; it must be the fundamentals read "
                             f"as of the view's day {self.day} (midnight New York at its start, "
                             f"{cal.as_of_instant(self.day).isoformat()})")
        if row is None:
            return result("unmapped", "not_known_by_day", hindsight=())
        if not row.priced:
            return result("unmapped", "after_last_price_date", hindsight=())
        if not row.cik:
            return result("unmapped", "no_cik_in_master")
        shared = tuple(other for other in self._by_cik[row.cik] if other != sec and self._rows[other].priced)
        if evidence is None:
            return result("mapped", "mapped", row.cik, shared=shared)
        coverage = evidence.coverage[evidence.coverage.cik.astype(str) == row.cik]
        if coverage.empty:
            raise ValueError("the evidence does not cover this security's CIK; read the fundamentals for it")
        entry = coverage.iloc[0]
        status = str(entry.status)
        if status == "quarantined":  # no check is made for a quarantined company
            return result("unmapped", "cik_quarantined_in_fundamentals", shared=shared)
        if evidence.as_of_utc < evidence.history_complete_from_utc:
            return result("mapped", "mapped", row.cik, check="before_evidence_history", shared=shared)
        if status == "no_filing_visible":
            reason = "cik_filing_indexed_not_in_store" if int(entry.index_filings_missing) else "cik_no_filing_visible"
            return result("unmapped", reason, check=reason, shared=shared)
        check = "cik_filing_visible_latest_may_be_stale" if bool(entry.latest_may_be_stale) else "cik_filing_visible"
        return result("mapped", "mapped", row.cik, check=check, shared=shared)

    def security_for_price_ticker(self, ticker: str) -> PriceTickerMatch:
        """The security a daily file's ticker names on the day (a snapshot key, so flagged), or ``security_id=None``
        when no security priced on the day carries it."""
        text = str(ticker).strip()
        return PriceTickerMatch(ticker=text, day=self.day, security_id=self._by_ticker.get(text),
                                hindsight=("snapshot_price_ticker",), map_sha256=self.map_sha256)


def _view_of(frame: pd.DataFrame, day: date, *, upper_bound: str, map_sha256: str, manifest_sha256: str,
            policies: tuple[JoinPolicy, ...]) -> MapView:
    """The ``MapView`` of a map frame (``MAP_COLUMNS``) as known on ``day``."""
    if isinstance(day, datetime) or not isinstance(day, date):
        raise ValueError("the map is by day: pass a date, not a datetime")
    iso = day.isoformat()
    if iso > upper_bound:
        raise ValueError(f"{iso} is after the map's upper bound {upper_bound}")
    known = frame[frame.first_price_date <= iso]
    ended = (known.last_price_date != "") & (known.last_price_date < iso)
    view = known.assign(last_price_date=known.last_price_date.where(ended, ""))[VIEW_COLUMNS].reset_index(drop=True)
    rows = {values[0]: ViewRow(*values) for values in view.itertuples(index=False, name=None)}
    by_cik: dict[str, list[str]] = defaultdict(list)
    for row in rows.values():
        if row.cik:
            by_cik[row.cik].append(row.security_id)
    return MapView(day=day, securities=view, hindsight=tuple(HINDSIGHT_FLAGS), upper_bound=upper_bound,
                   map_sha256=map_sha256, manifest_sha256=manifest_sha256, policies=policies, _rows=rows,
                   _by_cik={k: tuple(v) for k, v in by_cik.items()},
                   _by_ticker={r.price_ticker: r.security_id for r in rows.values() if r.priced})


def _check_policies(policies: Iterable[JoinPolicy], category_labels: tuple[str, ...],
                    exchange_labels: tuple[str, ...]) -> tuple[JoinPolicy, ...]:
    """The caller's policies, refused unless each is a ``JoinPolicy`` whose labels the map holds."""
    chosen = tuple(dict.fromkeys(policies))
    for policy in chosen:
        if not isinstance(policy, JoinPolicy):
            raise ValueError("policies must be JoinPolicy objects")
        for name, labels in (("categories", category_labels), ("exchanges", exchange_labels)):
            value = getattr(policy, name)
            unknown = [] if value == ANY else sorted(set(value) - set(labels))
            if unknown:
                raise ValueError(f"policy {name} names labels the map does not hold: {unknown}")
    return chosen


class CikSecurityMapReader:
    """The map read once and checked: the manifest against the running code and the caller's pinned ``map_sha256``,
    the stored file against the manifest, and the caller's join policies against every label of the map (once, so
    the check is the same for every day). Only ``as_of`` results are point in time; the private state holds the whole
    map, and the public attributes do not depend on any day."""

    def __init__(self, root: Path, *, expected_map_sha256: str, policies: Iterable[JoinPolicy] = ()):
        if not re.fullmatch(r"[0-9a-f]{64}", str(expected_map_sha256)):
            raise ValueError("expected_map_sha256 must be the 64-hex map_sha256 the caller pins")
        manifest, self.manifest_sha256 = read_manifest(root)
        if manifest["map_sha256"] != expected_map_sha256:
            raise ValueError(f"the map is not the pinned one ({manifest['map_sha256']} != {expected_map_sha256})")
        data = (root.resolve() / MAP_DIR / SECURITIES_FILE).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["outputs"][SECURITIES_FILE]["sha256"]:
            raise ValueError(f"{SECURITIES_FILE} is not the file the build wrote (sha256 differs); rerun build")
        frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        if list(frame.columns) != MAP_COLUMNS:
            raise ValueError(f"{SECURITIES_FILE} columns are not {MAP_COLUMNS}")
        self.upper_bound = str(manifest["upper_bound"])
        for column in DATE_COLUMNS:
            values = frame[column][frame[column] != ""]
            if not values.str.fullmatch(cal.ISO_DAY.pattern).all() or (values > self.upper_bound).any():
                raise ValueError(f"{SECURITIES_FILE} {column} holds a value that is not an ISO date on or before the "
                                 "bound; rerun build")
        self.map_sha256 = str(manifest["map_sha256"])
        self.definition_sha256 = str(manifest["definition_sha256"])
        self.category_labels = tuple(sorted(set(frame.category)))
        self.exchange_labels = tuple(sorted(set(frame.exchange)))
        self.policies = _check_policies(policies, self.category_labels, self.exchange_labels)
        self._manifest = manifest
        self._frame = frame

    def as_of(self, day: date) -> MapView:
        """The map as known on ``day`` (a date, on or before the bound)."""
        return _view_of(self._frame, day, upper_bound=self.upper_bound, map_sha256=self.map_sha256,
                       manifest_sha256=self.manifest_sha256, policies=self.policies)


def _reason(call: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    return str(call(*args, **kwargs).reason)


def _count(call: Callable[..., Any], *args: Any, **kwargs: Any) -> int:
    return len(call(*args, **kwargs))


def _probe(call: Callable[..., Any], *args: Any, **kwargs: Any) -> list[Any]:
    """One fingerprint probe: its answer (plain values only, never a repr that names a class), or its refusal and the
    refusal's text."""
    try:
        return ["answer", call(*args, **kwargs)]
    except ValueError as refused:
        return ["refused", str(refused)]


@functools.cache
def join_fingerprint() -> str:
    """The join rules by behaviour: every answer of ``MapView`` over a fixed synthetic map (shared CIKs, share-class
    labels, a preferred, a security without CIK, one ended and one later), on days around its changes, for every
    policy kind and every kind of evidence, and every refusal rule probed (evidence cut a second either side of the
    day's start, at its end or without a time zone; an unnamed policy; an unknown label or a non-policy when the
    reader checks its policies; a day after the bound; a datetime day), each recorded as its answer or its refusal.
    Any change in what a join returns or refuses changes it."""
    primary, secondary, common = "Domestic Common Stock Primary Class", "Domestic Common Stock Secondary Class", \
        "Domestic Common Stock"
    rows = [("1", "FP_A", "11", primary, "NYSE", "2015-01-02", ""),
            ("2", "FP_B", "11", secondary, "NYSE", "2015-01-02", ""),
            ("3", "FP_C", "11", "Domestic Preferred Stock", "NYSE", "2015-06-01", "2015-12-31"),
            ("4", "FP_D", "22", common, "NASDAQ", "2015-01-02", "2015-06-30"),
            ("5", "FP_E", "22", common, "NASDAQ", "2015-07-01", ""),
            ("6", "FP_F", "", common, "NYSE", "2015-01-02", ""),
            ("7", "FP_G", "33", "ADR Common Stock", "NYSE", "2016-01-04", ""),
            ("8", "FP_H", "44", primary, "NYSE", "2015-01-02", ""),
            ("9", "FP_I", "44", primary, "NYSE", "2015-01-02", "")]
    frame = pd.DataFrame(rows, columns=VIEW_COLUMNS).assign(observed_first_price_date="",
                                                            observed_last_price_date="")[MAP_COLUMNS]
    policies = tuple(JoinPolicy(categories=c, exchanges=e, shared_cik=s) for s in SHARED_CIK_POLICIES
                     for c, e in ((ANY, ANY), ((primary, secondary), ("NYSE",)), (("Domestic Preferred Stock",), ANY)))
    statuses = ("visible", "no_filing_visible", "quarantined")
    answers: list[Any] = []
    for iso in ("2014-12-31", "2015-01-02", "2015-06-30", "2015-07-01", "2016-01-04"):
        day = date.fromisoformat(iso)
        view = _view_of(frame, day, upper_bound="2016-12-31", map_sha256="0" * 64, manifest_sha256="0" * 64,
                       policies=policies)
        for cik in ("11", "22", "33", "44", "55"):
            for policy in policies:
                r = view.securities_for_cik(cik, policy)
                answers.append([iso, cik, repr(policy), r.status, r.reason, r.securities, r.candidates,
                                r.left_out_by_labels, r.shared, r.hindsight])
        for status, missing, stale, complete in [(s, m, t, c) for s in statuses for m in (0, 1) for t in (False, True)
                                                 for c in ("2014-01-01", "2017-01-01")]:
            ciks = ["11", "22", "33", "44"]
            evidence = sf.FundamentalsRead(
                facts=pd.DataFrame(), coverage=pd.DataFrame(dict(
                    cik=ciks, status=[status] * 4, filings_visible=[0] * 4, index_filings_missing=[missing] * 4,
                    latest_may_be_stale=[stale] * 4)), as_of_utc=cal.as_of_instant(day),
                history_complete_from_utc=cal.as_of_instant(date.fromisoformat(complete)), store_sha256="0" * 64,
                manifest_sha256="0" * 64, definition_sha256="0" * 64, acceptance_check="confirmed",
                unchecked_quarters_accepted=(), supplements_included=(), known_gaps=(), files_read={})
            for sec in ("1", "2", "3", "4", "5", "6", "7", "8", "99"):
                for given in (None, evidence):
                    c = view.cik_for_security(sec, evidence=given)
                    answers.append([iso, sec, status, missing, stale, complete, given is None, c.status, c.reason,
                                    c.cik, c.shared_with, c.registrant_check, c.hindsight, c.evidence_as_of_utc])
            start = cal.as_of_instant(day)
            for cut in (start - timedelta(seconds=1), start + timedelta(seconds=1),
                        cal.as_of_instant(day + timedelta(days=1)), start.astimezone(NEW_YORK).replace(tzinfo=None)):
                shifted = dataclasses.replace(evidence, as_of_utc=cut)
                answers.append([iso, status, missing, stale, complete, str(cut),
                                _probe(_reason, view.cik_for_security, "5", evidence=shifted)])
        for ticker in ("FP_A", "FP_D", "FP_E", "FP_G", "FP_Z"):
            t = view.security_for_price_ticker(ticker)
            answers.append([iso, ticker, t.security_id, t.hindsight])
        answers.append([iso, view.securities.to_csv(index=False), view.hindsight])
        unnamed = JoinPolicy(categories=(common,), exchanges=ANY, shared_cik="unique_only")
        answers.append([iso, "unnamed_policy", _probe(_reason, view.securities_for_cik, "22", unnamed)])
    labels = (tuple(sorted(set(frame.category))), tuple(sorted(set(frame.exchange))))
    choices: list[tuple[Any, ...]] = [
        policies, (JoinPolicy(categories=("Domestic Common Stocks",), exchanges=ANY, shared_cik="unique_only"),),
        (JoinPolicy(categories=ANY, exchanges=("NYSE ",), shared_cik="unique_only"),), ("unique_only",)]
    for chosen in choices:
        answers.append(["policies", repr(chosen), _probe(_count, _check_policies, chosen, *labels)])

    def view_rows(day_given: date) -> int:
        return len(_view_of(frame, day_given, upper_bound="2016-12-31", map_sha256="0" * 64,
                            manifest_sha256="0" * 64, policies=policies).securities)

    for day_given in (date(2016, 12, 31), date(2017, 1, 2), datetime(2015, 7, 1, tzinfo=NEW_YORK)):
        answers.append(["day", day_given.isoformat(), _probe(view_rows, day_given)])
    return hashlib.sha256(json.dumps(answers, sort_keys=True, default=str).encode()).hexdigest()


# --- validate -------------------------------------------------------------------------------------------------------

def validate(root: Path, *, expected_map_sha256: str, master: Path, price_days_dir: Path | None = None) -> dict[str, Any]:
    """The store read through the reader, then the map rebuilt in memory from the inputs and compared field by field."""
    reader = CikSecurityMapReader(root, expected_map_sha256=expected_map_sha256)
    manifest = reader._manifest
    table, inputs, counts, _ = compute_map(master, price_days_dir, reader.upper_bound)
    rebuilt = json.loads(json.dumps(dict(inputs=inputs, counts=counts)))
    differences = []
    if rebuilt["inputs"]["master"] != manifest["inputs"]["master"]:
        differences.append("master")
    if rebuilt["inputs"]["price_days"] != manifest["inputs"]["price_days"]:
        differences.append("price_days")
    if hashlib.sha256(table.to_csv(index=False).encode()).hexdigest() != manifest["outputs"][SECURITIES_FILE]["sha256"]:
        differences.append(SECURITIES_FILE)
    if rebuilt["counts"] != manifest["counts"]:
        differences.append("counts")
    if differences:
        raise ValueError(f"the rebuilt map differs from the stored one in: {', '.join(differences)}")
    return dict(map_sha256=reader.map_sha256, manifest_sha256=reader.manifest_sha256, rebuilt_identical=True,
                securities=len(table), price_days_checked=inputs["price_days"] is not None)


# --- coverage -------------------------------------------------------------------------------------------------------

def fundamentals_filings(root: Path, *, expected_store_sha256: str,
                         include_supplements: Iterable[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every filing of the fundamentals store (CIK, form, public day in New York), read from its verified
    ``submissions.parquet`` after the store's own manifest checks; a supplement's filings only when named.

    ``sec_fundamentals`` has no public reader of whole submissions, and any edit to that file changes the code hash
    its store checks, so its private ``_verified`` (hash-checked bytes of a stored file) is called here with the
    manifest ``read_manifest`` just verified; a test pins both signatures. As a whole-window count this does not apply
    the reader's per-trial choices (unchecked acceptance quarters, quarantines, known-gap acknowledgement)."""
    manifest, manifest_sha = sf.read_manifest(root)
    if manifest["store_sha256"] != expected_store_sha256:
        raise ValueError(f"the fundamentals store is not the pinned one ({manifest['store_sha256']} != "
                         f"{expected_store_sha256})")
    applied = set(manifest.get("supplements_applied") or {})
    included = {str(name) for name in include_supplements}
    if included - applied:
        raise ValueError(f"include_supplements names supplements the store does not hold: {sorted(included - applied)}")
    table = pq.read_table(pa.BufferReader(sf._verified(root, manifest, sf.SUBMISSIONS_FILE)),
                          columns=["cik", "form", "public_utc", "source_kind"]).to_pandas()
    table = table[table.source_kind.isin({"fsds"} | included)]
    public = pd.to_datetime(table.public_utc, utc=True).dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    frame = pd.DataFrame(dict(cik=table.cik.astype(str), form=table.form.astype(str), public_day=public))
    complete = sf.history_complete_from(str(manifest["first_quarter"])).astimezone(NEW_YORK).date().isoformat()
    details = dict(store_sha256=manifest["store_sha256"], manifest_sha256=manifest_sha,
                   first_quarter=manifest["first_quarter"], upper_bound=manifest["upper_bound"],
                   history_complete_from=complete, supplements_included=sorted(included),
                   known_gaps=sorted(manifest["definition"]["known_gaps"]), filings=len(frame))
    return frame.reset_index(drop=True), details


def calendar_events(root: Path, *, expected_calendar_sha256: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every calendar row (CIK, first tradable session) through ``load_calendar`` at the end of its bound, and each
    company's status."""
    manifest, _ = cal.read_manifest(root)
    parsed = {str(c) for c in manifest["parsed_ciks"]}
    if not parsed:
        raise ValueError("the calendar has parsed no company")
    end = cal.as_of_instant(date.fromisoformat(manifest["upper_bound"]) + timedelta(days=1))
    read = cal.load_calendar(end, root=root, ciks=parsed, allow_uncovered=True, allow_unconfirmed_times=True,
                             expected_calendar_sha256=expected_calendar_sha256)
    not_found = {str(c) for s in manifest["stores"] for c in s["ciks_not_found_at_fetch"]} - parsed
    details = dict(calendar_sha256=read.calendar_sha256, manifest_sha256=read.manifest_sha256,
                   upper_bound=manifest["upper_bound"], ciks_parsed=len(parsed),
                   coverage_statuses=dict(sorted(Counter(read.coverage.status).items())),
                   ciks_not_found_at_fetch=len(not_found), rows=len(read.rows))
    frame = pd.DataFrame(dict(cik=read.rows.cik.astype(str), session=read.rows.first_tradable_session.astype(str)))
    return frame, details | dict(parsed=sorted(parsed, key=int))


@dataclass(frozen=True)
class _Span:
    security_id: str
    first: str
    last: str  # blank: priced through the bound
    category: str
    exchange: str


def _spans(frame: pd.DataFrame) -> dict[str, list[_Span]]:
    spans: dict[str, list[_Span]] = defaultdict(list)
    for r in frame[frame.cik != ""].itertuples(index=False):
        spans[str(r.cik)].append(_Span(str(r.security_id), str(r.first_price_date), str(r.last_price_date),
                                       str(r.category), str(r.exchange)))
    return spans


def _attach(spans: dict[str, list[_Span]], cik: str, day: str, policy: JoinPolicy, bound: str) -> str:
    """Whole-window counterpart of ``MapView.securities_for_cik`` (the coverage report only), as ``status:reason``."""
    if day > bound:
        return "unmapped:after_map_bound"
    known = [s for s in spans.get(cik, []) if s.first <= day]
    priced = [s for s in known if s.last == "" or s.last >= day]
    admitted = [(s.security_id, s.category) for s in priced if policy.admits(s.category, s.exchange)]
    if admitted:
        status, reason, _ = resolve_shared(admitted, policy)
        return f"{status}:{reason}"
    return "unmapped:" + ("left_out_by_labels" if priced else "no_security_priced_on_day" if known
                          else "no_security_known_by_day")


def _month_days(first: str, last: str) -> list[str]:
    """The first weekday of each month from ``first``'s month to ``last``."""
    day, out = date.fromisoformat(first[:8] + "01"), []
    while day.isoformat() <= last:
        weekday = day + timedelta(days=(7 - day.weekday()) % 7 if day.weekday() >= 5 else 0)
        if first <= weekday.isoformat() <= last:
            out.append(weekday.isoformat())
        day = date(day.year + day.month // 12, day.month % 12 + 1, 1)
    return out


def coverage(root: Path, *, expected_map_sha256: str, fundamentals_root: Path, expected_fundamentals_sha256: str,
             include_supplements: Iterable[str] = (), calendar_root: Path | None = None,
             expected_calendar_sha256: str | None = None) -> dict[str, Any]:
    """Whole-window counts of how the SEC stores and the map cover each other, into ``<root>/coverage/coverage.json``.
    A diagnostic, never point in time; counts only, no identifiers. Two fixed reporting policies: every label with
    ``all_flagged``, and the calendar's scope (``earnings_calendar.DEFAULT_CATEGORIES`` and ``DEFAULT_EXCHANGES``)
    with ``unique_only``; the month-start resolved share counts a security resolved when its CIK attaches to it alone.
    A filing or event dated after the map's bound is counted apart (``after_map_bound``)."""
    if (calendar_root is None) != (expected_calendar_sha256 is None):
        raise ValueError("give both the calendar root and its pinned expected_calendar_sha256, or neither")
    reader = CikSecurityMapReader(root, expected_map_sha256=expected_map_sha256)
    frame, bound = reader._frame, reader.upper_bound
    spans = _spans(frame)
    any_policy = JoinPolicy(categories=ANY, exchanges=ANY, shared_cik="all_flagged")
    calendar_scope = JoinPolicy(categories=cal.DEFAULT_CATEGORIES, exchanges=cal.DEFAULT_EXCHANGES,
                                shared_cik="unique_only")
    filings, store = fundamentals_filings(fundamentals_root, expected_store_sha256=expected_fundamentals_sha256,
                                          include_supplements=include_supplements)
    window_start = sf.quarter_first_day(*sf.parse_quarter(str(store["first_quarter"]))).isoformat()
    complete = str(store["history_complete_from"])
    store_ciks, map_ciks = set(filings.cik), set(spans)
    forms = filings.assign(foreign=filings.form.isin(FOREIGN_FORMS)).groupby("cik").foreign.agg(["all", "any"])
    foreign_only = set(forms.index[forms["all"]])
    by_filing: Counter[str] = Counter()
    for cik, day in zip(filings.cik, filings.public_day):
        by_filing[f"any_labels_all_flagged:{_attach(spans, cik, day, any_policy, bound)}"] += 1
        by_filing[f"calendar_scope_unique_only:{_attach(spans, cik, day, calendar_scope, bound)}"] += 1
    first_filing = filings.groupby("cik").public_day.min()
    last_filing = filings.groupby("cik").public_day.max()
    registrant: Counter[str] = Counter()
    for r in frame[frame.cik != ""].itertuples(index=False):
        end = str(r.last_price_date) or bound
        if end < window_start:
            continue
        if r.cik not in first_filing.index:
            registrant["securities_priced_in_window_cik_not_in_store"] += 1
            continue
        start = max(str(r.first_price_date), complete)
        found = str(first_filing[r.cik])
        if start <= end and start < found:
            registrant["securities_with_a_priced_span_before_cik_first_filing_after_complete_history"] += 1
            gap = (date.fromisoformat(found) - date.fromisoformat(str(r.first_price_date))).days
            key = ("listed_after_complete_history_first_filing_within_new_listing_days"
                   if str(r.first_price_date) >= complete and gap <= NEW_LISTING_DAYS else "longer_or_listed_earlier")
            registrant[f"of_which_{key}"] += 1
        if (date.fromisoformat(end) - date.fromisoformat(str(last_filing[r.cik]))).days > STALE_FILER_DAYS:
            registrant[f"securities_priced_over_{STALE_FILER_DAYS}_days_after_cik_last_filing"] += 1
    foreign_labels = Counter(s.category for cik in foreign_only & map_ciks for s in spans[cik])
    resolved = members = 0
    for day in _month_days(complete, bound):
        for sec, cik, category, exchange, first, last in zip(frame.security_id, frame.cik, frame.category,
                                                              frame.exchange, frame.first_price_date,
                                                              frame.last_price_date):
            if first <= day and (last == "" or last >= day) and calendar_scope.admits(category, exchange):
                members += 1
                if cik:
                    admitted = [s.security_id for s in spans[cik] if s.first <= day and (s.last == "" or s.last >= day)
                                and calendar_scope.admits(s.category, s.exchange)]
                    resolved += int(admitted == [sec])
    result: dict[str, Any] = dict(
        map_sha256=reader.map_sha256, upper_bound=bound, network_used=False, fundamentals=store,
        fundamentals_ciks=len(store_ciks), fundamentals_ciks_with_a_security=len(store_ciks & map_ciks),
        c_fundamentals_ciks_without_a_security=len(store_ciks - map_ciks),
        c_fundamentals_ciks_without_a_security_foreign_forms_only=len((store_ciks - map_ciks) & foreign_only),
        map_ciks=len(map_ciks), map_ciks_in_fundamentals=len(map_ciks & store_ciks),
        map_ciks_not_in_fundamentals=len(map_ciks - store_ciks),
        e_fundamentals_ciks_foreign_forms_only=len(foreign_only),
        e_fundamentals_ciks_foreign_forms_only_with_a_security=len(foreign_only & map_ciks),
        e_securities_of_foreign_forms_only_ciks_by_label=dict(sorted(foreign_labels.items())),
        filings_by_attachment_on_public_day=dict(sorted(by_filing.items())), b_registrant=dict(sorted(registrant.items())),
        calendar_scope_month_start_members=members,
        calendar_scope_month_start_resolved_share=resolved / members if members else 0.0,
        policies=dict(any_labels_all_flagged=dict(categories=ANY, exchanges=ANY, shared_cik="all_flagged"),
                      calendar_scope_unique_only=dict(categories=list(cal.DEFAULT_CATEGORIES),
                                                  exchanges=list(cal.DEFAULT_EXCHANGES), shared_cik="unique_only")))
    if calendar_root is not None and expected_calendar_sha256 is not None:
        events, details = calendar_events(calendar_root, expected_calendar_sha256=expected_calendar_sha256)
        parsed = set(details.pop("parsed"))
        by_event: Counter[str] = Counter()
        for cik, session in zip(events.cik, events.session):
            by_event[f"any_labels_all_flagged:{_attach(spans, cik, session, any_policy, bound)}"] += 1
            by_event[f"calendar_scope_unique_only:{_attach(spans, cik, session, calendar_scope, bound)}"] += 1
        alive = (frame.first_price_date <= str(details["upper_bound"])) & (
            (frame.last_price_date == "") | (frame.last_price_date >= cal.ITEM_202_START))
        labelled = [calendar_scope.admits(c, e) for c, e in zip(frame.category, frame.exchange)]
        scope = set(frame.cik[alive & pd.Series(labelled, index=frame.index) & (frame.cik != "")])
        result["calendar"] = details | dict(
            parsed_ciks_with_a_security=len(parsed & map_ciks), c_parsed_ciks_without_a_security=len(parsed - map_ciks),
            calendar_scope_ciks=len(scope), calendar_scope_ciks_parsed=len(scope & parsed),
            events_by_attachment_on_first_tradable_session=dict(sorted(by_event.items())))
    out = trial.outside_every_checkout(root) / COVERAGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / COVERAGE_FILE, result)
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True, help="the map's directory, outside every checkout")
    modes = parser.add_subparsers(dest="mode", required=True)
    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument("--master", type=Path, required=True, help="the ticker master export (outside the repository)")
    inputs.add_argument("--price-days-dir", type=Path, help="the daily price files, for the presence cross-check")
    building = modes.add_parser("build", parents=[inputs], allow_abbrev=False, help="build the map")
    building.add_argument("--upper-bound", default=DEFAULT_UPPER_BOUND, help="last day kept; before the holdout")
    validating = modes.add_parser("validate", parents=[inputs], allow_abbrev=False,
                                  help="read the pinned map and rebuild it in memory to compare")
    validating.add_argument("--expected-map-sha256", required=True)
    covering = modes.add_parser("coverage", allow_abbrev=False, help="whole-window coverage counts (a diagnostic)")
    covering.add_argument("--expected-map-sha256", required=True)
    covering.add_argument("--fundamentals-root", type=Path, required=True)
    covering.add_argument("--expected-fundamentals-sha256", required=True)
    covering.add_argument("--include-supplement", action="append", default=[], help="a fundamentals supplement to read")
    covering.add_argument("--calendar-root", type=Path, help="with --expected-calendar-sha256")
    covering.add_argument("--expected-calendar-sha256", help="with --calendar-root")
    args = parser.parse_args(argv)
    root = trial.outside_every_checkout(args.root)
    if args.mode == "build":
        manifest = build(root, master=args.master, price_days_dir=args.price_days_dir, bound=args.upper_bound)
        LOGGER.info("CIK_SECURITY_MAP_BUILT", extra=dict(map_sha256=manifest["map_sha256"],
                                                         securities=manifest["outputs"][SECURITIES_FILE]["rows"],
                                                         price_days_checked=manifest["inputs"]["price_days"] is not None))
        return 0
    if args.mode == "validate":
        result = validate(root, expected_map_sha256=args.expected_map_sha256, master=args.master,
                          price_days_dir=args.price_days_dir)
        LOGGER.info("CIK_SECURITY_MAP_VALIDATED", extra=result)
        return 0
    report = coverage(root, expected_map_sha256=args.expected_map_sha256, fundamentals_root=args.fundamentals_root,
                      expected_fundamentals_sha256=args.expected_fundamentals_sha256,
                      include_supplements=args.include_supplement, calendar_root=args.calendar_root,
                      expected_calendar_sha256=args.expected_calendar_sha256)
    LOGGER.info("CIK_SECURITY_MAP_COVERAGE", extra={k: v for k, v in report.items() if isinstance(v, int | float | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
