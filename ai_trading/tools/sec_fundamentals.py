"""Point-in-time company fundamentals from the SEC's Financial Statement Data Sets (FSDS), kept in one private store.

One research input: every numeric fact the SEC extracted from XBRL financial statements (10-K, 10-Q, 20-F, 40-F and
their amendments), per filing, as filed, keyed by the SEC company number (CIK) and the filing's accession number, with
the instant the filing was accepted by EDGAR and the instant it is treated as public. A restatement is a new row under
the later filing; nothing is overwritten. Source: the quarterly zips ``{YYYY}q{N}.zip`` (``sub.txt``, ``num.txt``,
``tag.txt``, ``pre.txt``) at ``FSDS_URL``, and the EDGAR quarterly full-index ``xbrl.idx`` as the coverage denominator
(FSDS can only hold XBRL filings, and ``xbrl.idx`` lists exactly those). ``form.idx`` is optional and off by default
(``--form-index-quarter``, repeatable): it adds only non-XBRL filings and costs tens of MB per quarter.

Stages (``python -m ai_trading.tools.sec_fundamentals [--config FILE] [--root DIR] <stage>``; the root, outside every
checkout, holds everything; the private config file may name ``root`` and ``time_references``):

* ``plan`` (the default; no network): the exact files a fetch would request (``planned_files``: one FSDS zip and one
  ``xbrl.idx`` per quarter from ``--first-quarter``, default ``DEFAULT_FIRST_QUARTER``, to the last quarter that ends
  on or before the upper bound, plus ``form.idx`` for the quarters asked), their URLs (all on ``SEC_HOST``), which are
  already on disk with a matching receipt, and the size figures of the scoping report, into ``<root>/plan/plan.json``.
* ``fetch`` (network; run only on the owner's word): the planned files not yet on disk, one process (a lock), paced
  (default ``DEFAULT_REQUESTS_PER_SECOND``), resumable. Each body is streamed to ``raw/tmp/``, checked (a zip with the
  four tables; an index that is not an HTML page; a body shorter than its declared length is retried, and a body
  that fails its check is kept under ``raw/rejected/`` for inspection and never read), its receipt (URL, SHA-256, size,
  Last-Modified, ETag, bound) is appended and synced to ``raw/received.jsonl``, and only then is it moved into place.
  Redirects are refused, proxies are bypassed, every URL is checked against the allowed shapes on ``SEC_HOST`` and the
  bound before it is asked (``check_url``: a 2026 file is impossible), and any reply from another URL stops the run. A
  403 or a 429 stops the run at once; 500/502/503/504 and broken connections are retried a few times with backoff. A
  404 is recorded and the run ends with exit 1; ``MAX_CONSECUTIVE_NOT_FOUND`` 404s in a row stop it (a wrong URL
  shape). The User-Agent is read from ``--user-agent-file`` inside the fetch process into the request header only: it
  is never logged, written, or put into an error message. To fetch two quarters for a format check, run fetch twice
  with narrow windows (``--first-quarter 2014q1 --upper-bound 2014-03-31`` and ``--first-quarter 2025q4``); receipts
  are kept by file name, so a later full fetch keeps them.
* ``build`` (no network): the planned zips into ``<root>/store/``. Every quarter of the window must be on disk with
  its ``xbrl.idx``, unless ``--format-check``: then the quarters on disk are built into the separate
  ``<root>/store-format-check/`` (never into ``store/``, so a readable store is never replaced), the manifest says
  ``format_check`` and lists the quarters missing, and no reader opens it (only ``audit --format-check`` does). Each
  quarter's ``xbrl.idx`` is compared with the zips: the 10-K and 10-Q coverage is recorded, a quarter below
  ``COVERAGE_FLOOR`` that is not in ``KNOWN_GAPS`` stops a full build, and the index entries of ``MISSING_INDEX_FORMS``
  that are in no zip are stored (``index_missing.parquet``: CIK, form, filing date, accession). Streaming: each zip is opened once, hashed
  through that same descriptor and checked against its receipt and against the last build's hash, and its tables are
  read as streams of the archive. ``sub.txt`` (a few thousand filings) is read whole; ``num.txt`` is read row by row
  into ``FACT_BUCKETS`` CIK buckets, each flushed to its own Parquet file every ``DEFAULT_BUCKET_ROWS`` rows, so at most
  ``FACT_BUCKETS * DEFAULT_BUCKET_ROWS`` rows are buffered whatever the size of ``num.txt``. The four headers must each
  hold exactly the documented columns (recorded in the manifest as seen); every row of ``sub.txt`` and ``num.txt`` must
  hold exactly that many fields (``tag.txt`` and ``pre.txt`` are not read past their header). One exception, seen in
  real files: a ``num.txt`` row whose ``segments`` value is quoted and holds tabs (``rejoin_quoted_segments``) is
  dimensional, so it is dropped and counted (``num_rows_quoted_segments_with_tabs``); more than
  ``MAX_QUOTED_TAB_SHARE`` of a zip's rows stops the build. A second exception: a fact whose ``qtrs`` is all digits
  but above 999 is skipped and counted (``facts_skipped_qtrs_over_999``, capped by ``MAX_SKIPPED_FACT_SHARE``), never
  repaired. Anything else stops the build, naming the file, the line and the row's shape (``row_shape``, which holds
  no identifier); ``--only-quarter`` limits a format check to named quarters to diagnose one zip cheaply.
* ``audit`` (no network): coverage of the stored filings against ``xbrl.idx`` (and ``form.idx`` where on disk) by
  quarter and form, the size and filing counts of every quarter against its neighbours (the 2025q2 and 2025q4 files
  the scoping report calls undersized are named), duplicate facts within a filing, restatements across filings, and
  unit and scale anomalies for ``AUDIT_TAGS``, into ``<root>/audit/audit.json`` (private: it names companies).
* ``lift-quarantine --cik N --reason TEXT``: the only way to lift a quarantine; it is appended to the log.

The rules, fixed by ``PARSER_VERSION`` and recorded in ``definition``:

* Acceptance instant: ``sub.accepted`` (``2014-01-02 16:31:00`` or with ``.0``; its time zone is not documented) is
  read as New York wall time, the EDGAR clock, which is the safe side: if the field were UTC this reading is 4 or 5
  hours late, never early. Of the two readings a daylight-saving change allows, the later is taken, and
  ``ACCEPTED_SLACK_SECONDS`` are added: the field is the acceptance rounded to the nearest minute, half up (checked on
  every real zip against the reference times), so the real acceptance can be up to ``ROUNDING_SECONDS`` later than the
  reading. An accession listed in two zips keeps the later of its two readings.
* Acceptance check, per source quarter: every filing that also appears in a submissions JSON store of the earnings work
  (``--time-reference``; its ``acceptanceDateTime`` is UTC, confirmed by filing headers there; rows at or after the end
  of the bound are dropped before matching, and two references that disagree give the later instant) is classed
  (``ACCEPTANCE_CLASSES``, by reference minus the New York reading of the field, before any slack):
  ``matches_minute_rounding`` (from -30 s to under +30 s: the field is the reference rounded, as documented above),
  ``reference_later_within_slack`` (+30 s up to the slack: a disagreement, but the stored instant is still not early),
  ``reference_later_beyond_slack`` (the stored instant would precede the real acceptance: unsafe), ``reads_utc`` (the
  field is the UTC clock) and ``reference_earlier`` (any other: a disagreement on the safe side). A compared filing whose
  reference instant is later than the stored one takes the reference instant (``accepted_basis`` ``reference``; the
  other bases are ``fsds_checked``, ``fsds_unchecked`` and ``later_listing``: an accession listed in two zips whose later
  listing reads a later acceptance), so
  after the check no compared filing's stored acceptance precedes its reference; the build verifies that per quarter.
  A quarter is ``confirmed`` when at least ``MIN_COMPARISONS_PER_QUARTER`` of its filings were compared, at least
  ``ACCEPTANCE_CONFIRM_SHARE`` of them match the minute rounding and at most ``MAX_EARLIER_SHARE`` were beyond the
  slack; ``refuted`` when it has enough comparisons but fails either share; ``unchecked`` with fewer comparisons. The store is ``refuted`` if any quarter is, ``confirmed`` if every quarter is, else
  ``unchecked``. The reader refuses a refuted store, and an unchecked quarter unless the caller names it.
* Public instant: the later of the earnings calendar's rule, imported (``earnings_calendar.public_instant``: the
  acceptance, except that a filing accepted at or after 17:30:00 New York time or on a day that is not a federal
  business day is public at 06:00 New York time on the next federal business day) and 06:00 New York time on the SEC's
  own filing date (``filed``), so a filing accepted on a day the SEC closed by executive order is never public before its
  filing date.
* Kept filings: a filing whose public instant falls on or before the end of the upper bound's day in New York and whose
  filing date is on or before the bound; any other is dropped and only counted. An accession listed in two zips is kept
  from the earlier zip; its two listings are compared field by field (``conflicts`` in the manifest).
* Kept facts: ``num.txt`` rows with empty ``segments`` (no dimensions) and empty ``coreg`` (the consolidated entity)
  and a nonempty value, less two kinds of data error skipped and counted per zip under ``MAX_SKIPPED_FACT_SHARE``: a
  ``qtrs`` above 999, and a period end more than ``MAX_PERIOD_END_AFTER_ACCEPTANCE_DAYS`` after the filing's
  acceptance (not an as-filed amount); the others are counted per zip. The skipped rows are written, for inspection
  only, to ``<root>/audit/skipped_facts.parquet`` (never read by the reader, not part of the store hash). Kept per fact: CIK, accession, taxonomy (the version's prefix,
  such as ``us-gaap`` or ``ifrs``, or ``custom`` when the version is an accession: a company's own tag), tag, version,
  ``ddate`` (period end, rounded to a month end by the SEC), ``qtrs`` (duration in quarters, 0 for an instant), unit,
  value (exact, four decimals) and the line in ``num.txt``. The filing's fields (form, acceptance and public instants,
  ``fy``, ``fp``, ``period``) are in ``submissions.parquet``, joined by accession; the source zip and its SHA-256 are
  recorded per stored file in the manifest and per filing in ``submissions.parquet``.
* Never read: ``prevrpt`` (set when a filing is later amended) and the EDGAR-derived company fields of ``sub.txt``
  (name, SIC, addresses, former names, fiscal-year end), which can describe the company as of the file's build. Only
  the columns in ``SUB_FIELDS_READ`` are read.
* Quarantine (append-only ``<root>/quarantine.jsonl``, which survives a deleted manifest): a company with a compared
  filing whose real acceptance was later than the stored reading is quarantined from that filing's corrected public
  instant; the companies of an accession whose two zip listings disagree on anything but the acceptance are quarantined
  from the later of the filing's public instant and the later zip's posting (``zip_public_instant``: 06:00 New York,
  ``FSDS_POSTING_LAG_DAYS`` after its quarter ends; the SEC states no posting date, so this is a conservative upper
  bound). Before that instant (``effective_from_utc``) the company is read like any other, because a trial at that cut
  could not know of the quarantine; from it on, the reader reports it ``quarantined`` and returns none of its facts.
  So the quarantine never acts on a cut before its own evidence was public, and it is never a look-ahead universe
  filter. Only a full (not format-check) build whose acceptance check is not refuted writes the log; any other build
  lists what it would have written under ``quarantine_not_recorded`` (a refuted reading makes the evidence itself
  unreliable). Residual risk of this choice: before the evidence instant, a quarantined company's uncompared filings
  are read at the stored FSDS reading, which for this company was shown wrong once; every compared filing is
  corrected, and the per-quarter cap of ``MAX_EARLIER_SHARE`` early readings bounds how often that reading is wrong.

Supplementary fill (``SUPPLEMENTS``): the SEC's Financial Statement and Notes data set for a gap quarter, declared with
its exact URL and fetched like every file. A build that finds it on disk measures, on the filings the quarter's FSDS
zip also holds, that a fixed selection of its rows (``NOTES_STATEMENT_CODES`` and the constants beside it: no
dimensions, no co-registrant, top precision rank, shown on a statement) reproduces the FSDS facts on the reader's key and
value within ``MAX_FILL_KEY_MISMATCH_SHARE`` with no value differing, pooled and in every slice (``fill_slices``:
form group and filing month; a slice the fill feeds with fewer than ``MIN_FILL_SLICE_FACTS`` compared facts refuses the
fill), and refuses the fill otherwise. The measurement, per slice, and the classes of the facts found on one side
only (statement, taxonomy, duration, own tag; no identifiers) are in the manifest. It then keeps only filings that the quarter's index lists, that no FSDS zip holds and that the Notes
file holds, under the same rules as any filing (acceptance read and checked the same way, public instant by the same
rule, the same kept-fact rules); their facts are a separate partition and every filed filing and fact names its source
(``source_kind``, ``*_source``). A reader leaves filled data out unless it names the supplement in
``include_supplements`` (decided once): a registered trial then states the choice, and a store read without it gives
what the FSDS alone holds. With the fill included and nothing of the gap left missing, the gap no longer needs
acknowledging; otherwise it does. A build without the supplementary file reports the gap exactly as before.

Known gaps: the SEC's 2016q3 zip lacks many 10-K and 10-Q filings that its index lists (``KNOWN_GAPS``). A reader
must name every known gap of the store in ``acknowledge_known_gaps`` (decided once, before any cut); every result whose
cut is on or after a gap's ``affected_from`` returns its record, and coverage reports per company the index entries
missing from the store that were filed by the cut (``index_filings_missing``; an entry counts from midnight New York
after its filing date, when it was certainly public) and whether one of them is newer than the company's latest
visible filing (``latest_may_be_stale``). This also covers the scattered misses of other quarters. Results carry
the gap's record only (quarter, forms, dates, prose); its measured whole-quarter coverage stays in the manifest and the
audit, because inside the quarter it would count filings made after the cut. Each known gap also pins a
``minimum_share`` per form just under what was measured, and a full build refuses a quarter that has got worse. Residual,
accepted: the SEC can grant a filing date earlier than the acceptance (a filing-date adjustment under Regulation S-T);
the index then lists the filing under that earlier date, and ``index_filings_missing`` and ``latest_may_be_stale`` can
show up to that many days early for it. They are coverage flags, never values; a stricter rule would need acceptance
times, which ``xbrl.idx`` does not carry.

Reading: ``FundamentalsReader(root, ciks=..., tags=...)`` checks the manifest against the running code (schema,
definition with ``rule_fingerprint``, the hash of this file) and reads, once each and hashed from the same bytes it
parses, the submissions and the requested companies' buckets of every built quarter (the same files whatever the
companies' filings), keeping only the requested tags and the columns it uses (memory is proportional to the facts kept,
not to the store). Only ``as_of`` results are point in time: the reader's private state holds the whole window, and its
public attributes are cut-independent. ``.as_of(t)`` (or ``load_fundamentals(t, ...)`` for one cut)
returns, for each (cik, taxonomy, tag, ddate, qtrs, uom), the latest value and the first-reported value among the
filings public at or before ``t`` (exact ``Decimal`` and float), each with the fields of the one filing that gave it,
never anything later. Coverage is decided only from filings public at the cut: a requested company with no such filing
(``no_filing_visible``; whether it files later is not revealed) or quarantined by then is refused unless
``allow_uncovered``. A cut after the end of the bound's day, before the window, or within ``WARM_UP_MONTHS`` of the
window's start (values filed before the window are missing there) is refused; the last unless
``allow_incomplete_history``. Pin ``store_sha256``: a rebuild of the same inputs by the same rules keeps it.

Pinning: the manifest pins this file's hash and, by behaviour, the rules imported from elsewhere (``rule_fingerprint``:
``public_instant`` at every minute of the special days, every holiday and the day after, daylight-saving change days
and the first of each month, and every 15 minutes plus the 06:00 and 17:30 edge seconds of every other day, from
2013-12-01 to 2026-01-31; ``as_of_instant`` on every date; the federal holidays of 2013-2026; about 6 s once per
process). Outside the pin: a change confined to an off-grid minute of an ordinary day, and inputs outside that range.
An unrelated edit to another module does not block reading; an edit that changes a rule does, until ``build`` is rerun,
which needs the raw zips: keep them.

Seams left for later work, not done here: mapping CIKs to the licensed price file's securities; discrete quarters
derived from year-to-date values; ratios; any special handling of IFRS filers (their facts are stored as filed, under
their own taxonomy).

FORMAT ASSUMPTIONS, checked on all 48 real zips of 2014q1-2025q4 and their xbrl.idx files (form.idx not yet seen on
a real file); each fails loudly if wrong:
``FSDS_MEMBERS`` and ``FSDS_OPTIONAL_MEMBERS``, ``SUB_COLUMNS``, ``NUM_COLUMNS`` (with ``segments``: older eras may lack
it), ``TAG_COLUMNS``, ``PRE_COLUMNS``, tab-separated UTF-8 without quoting and with a header row, ``ACCEPTED_TEXT``,
``YYYYMMDD`` dates, ``FY_TEXT``, ``FP_TEXT``, ``VALUE_TEXT``, ``QTRS_TEXT``, ``VERSION_TEXT``, every ``num.txt``
accession present in the same zip's ``sub.txt``, and the index layouts (``XBRL_INDEX_HEADER``, ``FORM_INDEX_HEADER``,
``INDEX_FILENAME``). A blank line is skipped and counted. Fields are not quoted in the columns the build keeps;
other columns (``segments``, ``coreg``, ``footnote`` and unread company and label fields) can hold double quotes, which
are kept as text, never parsed.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import functools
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
from datetime import time as clock_time
from decimal import Decimal
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.earnings_calendar import append_receipt, as_of_instant, public_instant, read_receipts
from ai_trading.tools.earnings_trial_edgar_fetch import CONNECTION_ERRORS, FetchRefused, RefuseRedirects
from ai_trading.tools.registered_strategy_trial import digest, write_json
from ai_trading.tools.research_feasibility import HOLDOUT_YEAR_START, NEW_YORK

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PARSER_VERSION = "sec_fundamentals_v2"
MANIFEST_SCHEMA = "sec_fundamentals_manifest_v2"
DEFAULT_FIRST_QUARTER = "2014q1"
FIRST_FSDS_YEAR = 2009
DEFAULT_UPPER_BOUND = "2025-12-31"
# The files whose code decides a stored value or what the reader returns; imported rules are pinned by behaviour.
CODE_FILES = ("tools/sec_fundamentals.py",)
RULE_GRID = (date(2013, 12, 1), date(2026, 1, 31))
RULE_GRID_EDGES = (clock_time(5, 59, 59), clock_time(17, 29, 59), clock_time(17, 30, 0), clock_time(17, 30, 1),
                   clock_time(23, 59, 59))
FILED_DAY_OPEN = clock_time(6, 0)
# A quarterly zip is treated as public this many days after its quarter ends, at 06:00 New York (see zip_public_instant).
FSDS_POSTING_LAG_DAYS = 60

SEC_HOST = "www.sec.gov"
FSDS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{quarter}.zip"
INDEX_URL = "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{number}/{name}"
FSDS_URL_SHAPE = re.compile(r"https://www\.sec\.gov/files/dera/data/financial-statement-data-sets/(\d{4})q([1-4])\.zip")
INDEX_URL_SHAPE = re.compile(r"https://www\.sec\.gov/Archives/edgar/full-index/(\d{4})/QTR([1-4])/(?:xbrl|form)\.idx")
KINDS = ("fsds", "xbrl_index", "form_index", "notes_supplement")
DEFAULT_REQUESTS_PER_SECOND = 2.0
MAX_REQUESTS_PER_SECOND = 5.0  # half the SEC's published limit of 10 per second
STOP_STATUSES = (403, 429)
RETRY_STATUSES = (500, 502, 503, 504)
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 30.0
MAX_CONSECUTIVE_NOT_FOUND = 3
REQUEST_TIMEOUT_SECONDS = 120.0
CHUNK_BYTES = 1 << 20
MAX_BYTES = {"fsds": 600 << 20, "xbrl_index": 300 << 20, "form_index": 300 << 20, "notes_supplement": 1 << 30}
# Supplementary sources, each declared once here (the definition hashes them): the SEC's Financial Statement and Notes
# data set for a quarter whose FSDS zip lacks filings the quarter's index lists. Only the URL given is ever asked.
SUPPLEMENTS: dict[str, dict[str, Any]] = {
    "2016q3_notes": dict(
        quarter="2016q3", url="https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/2016q3_notes.zip",
        fills="index entries of MISSING_INDEX_FORMS for the quarter that are in no FSDS zip and are in this file",
        name="notes/2016q3_notes.zip", source="sec_financial_statement_and_notes_data_set",
        why="fills the 2016q3 known gap: filings that the quarter's xbrl.idx lists and no FSDS zip holds")}
NOTES_MEMBERS = ("sub.tsv", "num.tsv", "pre.tsv", "ren.tsv", "tag.tsv", "dim.tsv", "cal.tsv", "txt.tsv")
# The Notes tables (MUST BE VERIFIED on each new file; checked on the 2016q3 file): sub.tsv is sub.txt plus four float
# columns; num.tsv keys facts by a dimension hash (no dimensions: NOTES_NO_DIMENSIONS) and a precision rank iprx.
NOTES_SUB_COLUMNS = ("adsh", "cik", "name", "sic", "countryba", "stprba", "cityba", "zipba", "bas1", "bas2", "baph",
                     "countryma", "stprma", "cityma", "zipma", "mas1", "mas2", "countryinc", "stprinc", "ein", "former",
                     "changed", "afs", "wksi", "fye", "form", "period", "fy", "fp", "filed", "accepted", "prevrpt",
                     "detail", "instance", "nciks", "aciks", "pubfloatusd", "floatdate", "floataxis", "floatmems")
NOTES_NUM_COLUMNS = ("adsh", "tag", "version", "ddate", "qtrs", "uom", "dimh", "iprx", "value", "footnote", "footlen",
                     "dimn", "coreg", "durp", "datp", "dcml")
NOTES_PRE_COLUMNS = ("adsh", "report", "line", "stmt", "inpth", "tag", "version", "prole", "plabel", "negating")
NOTES_REN_COLUMNS = ("adsh", "report", "rfile", "menucat", "shortname", "longname", "roleuri", "parentroleuri",
                     "parentreport", "ultparentrpt")
NOTES_OTHER_COLUMNS = {
    "tag.tsv": ("tag", "version", "custom", "abstract", "datatype", "iord", "crdr", "tlabel", "doc"),
    "dim.tsv": ("dimhash", "segments", "segt"),
    "cal.tsv": ("adsh", "grp", "arc", "negative", "ptag", "pversion", "ctag", "cversion"),
    "txt.tsv": ("adsh", "tag", "version", "ddate", "qtrs", "iprx", "lang", "dcml", "durp", "datp", "dimh", "dimn", "coreg",
                "escaped", "srclen", "txtlen", "footnote", "footlen", "context", "value")}
NOTES_NO_DIMENSIONS = "0x00000000"
# The selection that reproduces the FSDS from the Notes (measured on the filings both 2016q3 sets hold): a fact with no
# dimensions, no co-registrant, a value and the top precision rank (iprx 0), presented on a line of a primary statement
# or an unclassified statement (stmt in NOTES_STATEMENT_CODES), or on a cover-page line of a report the renderer files
# under Statements (stmt CP, menucat S). Facts shown only under notes, details, tables or policies are left out.
NOTES_STATEMENT_CODES = ("BS", "IS", "CF", "EQ", "CI", "UN")
# Every build re-measures the selection on the filings both sets hold and refuses the fill unless, against the FSDS
# facts of those filings, at most this share is missing from the selection, at most this share is extra, and no value
# differs; at least MIN_FILL_OVERLAP_FACTS facts must be compared.
MAX_FILL_KEY_MISMATCH_SHARE = 0.001
MIN_FILL_OVERLAP_FACTS = 10_000
# The same limits hold in every slice (fill_slices: form group and filing month) with at least this many compared
# facts; a slice holding filings to fill that has fewer refuses the fill (it cannot pass by being empty).
MIN_FILL_SLICE_FACTS = 1_000
MAX_MISMATCHES_CLASSIFIED = 10_000  # one-sided facts classified per build, far above what the limits let through
NOTES_OPTIONAL_MEMBER = re.compile(r"readme\.htm|\d{4}q[1-4]_notes-metadata\.json")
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
REFERENCE_TEXT = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d{1,6})?Z")
REFERENCE_FILE = re.compile(r"CIK\d{10}(?:-submissions-\d{3})?\.json")
YYYYMMDD = re.compile(r"\d{8}")
FY_TEXT = re.compile(r"(?:\d{4})?")
FP_TEXT = re.compile(r"[A-Za-z0-9]{0,8}")
QTRS_TEXT = re.compile(r"\d{1,3}")
VALUE_TEXT = re.compile(r"-?\d{1,30}(?:\.\d{1,4})?")
VERSION_TEXT = re.compile(r"([A-Za-z][A-Za-z0-9._-]*)/[A-Za-z0-9._-]+")
CUSTOM_TAXONOMY = "custom"
# The SEC rounds sub.accepted to the nearest minute, half up (shown on all 48 real zips against the reference times:
# reference minus field is always in [-30 s, +29 s]), so the field agrees with a reference within that interval.
ROUNDING_SECONDS = 30
# Added to the field's reading: at least the half minute rounding can hide on the late side; 60 s leaves a margin.
ACCEPTED_SLACK_SECONDS = 60
# A num.txt row with more fields than the header is skipped only when it is a dimensional row whose quoted segments
# value holds tabs (``rejoin_quoted_segments``); more than this share of a zip's rows stops the build.
MAX_QUOTED_TAB_SHARE = 0.0001
# A kept fact whose qtrs is all digits but longer than three (a duration above 999 quarters, about 250 years: no real
# period) is a data error in that one fact: it is skipped and counted (``facts_skipped_qtrs_over_999``), never
# repaired; more than this share of a zip's rows stops the build. A qtrs that is not all digits still stops it.
MAX_SKIPPED_FACT_SHARE = 0.0001
# A kept fact whose period ends more than this many days after its filing's acceptance (as the zip reads it) cannot be
# an as-filed amount: it is a tagging error (real files hold period ends in 2201 and 2923). It is skipped and counted
# (``facts_skipped_period_end_after_acceptance``) under the same cap as the qtrs rule, never repaired, so a trial that
# takes a company's latest period end is never led to one.
MAX_PERIOD_END_AFTER_ACCEPTANCE_DAYS = 366
# The skipped rows are written, for inspection only, to <root>/audit/skipped_facts.parquet (never read by the reader,
# not part of the store hash); this many per zip and reason at most, far above what the cap lets through.
MAX_SKIPPED_ROWS_KEPT = 10_000
SKIPPED_FACTS_SCHEMA = pa.schema([("quarter", pa.string()), ("line", pa.int64()), ("reason", pa.string()),
                                  ("adsh", pa.string()), ("tag", pa.string()), ("version", pa.string()),
                                  ("ddate", pa.string()), ("qtrs", pa.string()), ("uom", pa.string()),
                                  ("value", pa.string())])
FACT_BUCKETS = 16
DEFAULT_BUCKET_ROWS = 20_000
WARM_UP_MONTHS = 15
MIN_COMPARISONS_PER_QUARTER = 100
ACCEPTANCE_CONFIRM_SHARE = 0.99
MAX_EARLIER_SHARE = 0.001
ACCEPTANCE_CLASSES = ("matches_minute_rounding", "reference_later_within_slack", "reference_later_beyond_slack",
                      "reference_earlier", "reads_utc")
ACCEPTED_BASES = ("fsds_unchecked", "fsds_checked", "reference", "later_listing")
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
AUDIT_EXAMPLES = 20

RAW_DIR, PLAN_DIR, STORE_DIR, AUDIT_DIR, TMP_DIR, REJECTED_DIR = "raw", "plan", "store", "audit", "tmp", "rejected"
FORMAT_CHECK_DIR = "store-format-check"  # a format check never writes into store/
INDEX_MISSING_FILE = "index_missing.parquet"
# Coverage against xbrl.idx (index entries found in any zip) below this share for a form flags the quarter; a full
# build refuses a flagged quarter that is not a known gap, so a new gap cannot pass silently.
COVERAGE_FLOOR = 0.98
COVERAGE_FORMS = ("10-K", "10-Q")
# Index entries of these forms missing from every zip are stored (index data, public on their filing date) so the
# reader can say which companies' values may be stale.
MISSING_INDEX_FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A", "20-F", "20-F/A",
                       "40-F", "40-F/A")
# Gaps in the SEC's data set, measured against xbrl.idx and recorded here (the definition hashes them). A reader must
# acknowledge each one it reads past; every result whose cut is on or after ``affected_from`` returns the record.
KNOWN_GAPS: dict[str, dict[str, Any]] = {
    "2016q3": dict(
        forms=["10-K", "10-Q"], affected_from="2016-07-01",
        # just under the coverage measured on the posted zip (10-K 0.627, 10-Q 0.933): a worse re-post stops a build
        minimum_share={"10-K": 0.60, "10-Q": 0.90},
        # filled from the Notes data set (SUPPLEMENTS), the quarter is held to the general floor instead
        supplement="2016q3_notes", minimum_share_filled={"10-K": COVERAGE_FLOOR, "10-Q": COVERAGE_FLOOR},
        missing="10-K and 10-Q filings listed in the EDGAR xbrl.idx of 2016 QTR3, most of them filed in September 2016, "
                "are in no FSDS zip (measured coverage in the manifest's known_gaps)",
        effect="a company's latest values can be stale from the missing filing's date on; first-reported values for "
               "periods that a missing filing first reported come from a later filing's comparative column, at every "
               "later cut; coverage reports the missing index entries per company")}
INDEX_MISSING_SCHEMA = pa.schema([("cik", pa.int64()), ("form", pa.string()), ("filed", pa.date32()),
                                  ("accession", pa.string()), ("index_quarter", pa.string()),
                                  ("filled_by", pa.string())])  # the supplement that filled the entry, or empty
RECEIVED_FILE, FETCH_LOCK, LOCK_FILE, MANIFEST_FILE = "received.jsonl", "fetch.lock", "fundamentals.lock", "manifest.json"
SUBMISSIONS_FILE, FACTS_DIR, QUARANTINE_FILE = "submissions.parquet", "facts", "quarantine.jsonl"
CONFIG_KEYS = {"root", "time_references"}
COVERAGE_STATUSES = ("visible", "no_filing_visible", "quarantined")
STAMP = "%Y-%m-%dT%H:%M:%S+00:00"
TIMESTAMP = pa.timestamp("s", tz="UTC")
VALUE_TYPE = pa.decimal128(38, 4)
SUBMISSION_SCHEMA = pa.schema([
    ("cik", pa.int64()), ("adsh", pa.string()), ("form", pa.string()), ("accepted_text", pa.string()),
    ("accepted_utc", TIMESTAMP), ("accepted_basis", pa.string()), ("public_utc", TIMESTAMP), ("filed", pa.date32()),
    ("period", pa.date32()), ("fy", pa.int32()), ("fp", pa.string()), ("source_file", pa.string()),
    ("source_sha256", pa.string()), ("source_line", pa.int64()),
    ("source_kind", pa.string())])  # "fsds", or the supplement (SUPPLEMENTS) the filing was filled from
FACT_SCHEMA = pa.schema([
    ("cik", pa.int64()), ("adsh", pa.string()), ("taxonomy", pa.string()), ("tag", pa.string()),
    ("version", pa.string()), ("custom", pa.bool_()), ("ddate", pa.date32()), ("qtrs", pa.int32()),
    ("uom", pa.string()), ("value", VALUE_TYPE), ("source_line", pa.int64())])
FACT_KEY = ["cik", "taxonomy", "tag", "ddate", "qtrs", "uom"]
READ_COLUMNS = ["cik", "adsh", "taxonomy", "tag", "version", "ddate", "qtrs", "uom", "value"]
FILING_FIELDS = ["adsh", "form", "accepted_utc", "public_utc", "accepted_basis", "fy", "fp", "period", "source_kind"]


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


def _new_york_midnight(day: date) -> datetime:
    return datetime.combine(day, clock_time(0), NEW_YORK).astimezone(UTC)


def bound_end(bound: str) -> datetime:
    """The end of the bound's day in New York, as a UTC instant."""
    return _new_york_midnight(date.fromisoformat(bound) + timedelta(days=1))


def window_start(first_quarter: str) -> datetime:
    return _new_york_midnight(quarter_first_day(*parse_quarter(first_quarter)))


def history_complete_from(first_quarter: str) -> datetime:
    """``WARM_UP_MONTHS`` after the window starts: from here on a value filed before the window is superseded by a
    filing inside it for any company filing on time (an annual report is due within about three months of a year end)."""
    start = quarter_first_day(*parse_quarter(first_quarter))
    months = start.month - 1 + WARM_UP_MONTHS
    return _new_york_midnight(date(start.year + months // 12, months % 12 + 1, 1))


def _fine_days() -> set[date]:
    """The days of ``RULE_GRID`` on which the rules behave specially: every federal holiday and the day after it, every
    day whose New York UTC offset changes, and the first of every month."""
    days: set[date] = set()
    for year in range(RULE_GRID[0].year, RULE_GRID[1].year + 1):
        for holiday in trial.federal_holidays(year):
            days |= {holiday, holiday + timedelta(days=1)}
        days |= {date(year, month, 1) for month in range(1, 13)}
    day = RULE_GRID[0]
    while day <= RULE_GRID[1]:
        if datetime.combine(day, clock_time(0), NEW_YORK).utcoffset() != datetime.combine(
                day + timedelta(days=1), clock_time(0), NEW_YORK).utcoffset():
            days.add(day)
        day += timedelta(days=1)
    return {d for d in days if RULE_GRID[0] <= d <= RULE_GRID[1]}


@functools.lru_cache(maxsize=1)
def rule_fingerprint() -> str:
    """The behaviour of the imported rules on a fixed grid, computed once per process (a few seconds):
    ``public_instant`` at every minute of the special days (``_fine_days``) and every 15 minutes plus the 06:00 and
    17:30 edge seconds (``RULE_GRID_EDGES``) of every other New York day of ``RULE_GRID``; ``as_of_instant`` on every
    date and on fixed aware datetimes; the federal holidays of every year. Outside the pin: a change confined to an
    off-grid minute of an ordinary day, and inputs before or after ``RULE_GRID`` (a filing accepted before 2013-12 or
    after 2026-01 cannot be kept). A full minute grid was measured at about 40 s per process and not adopted."""
    hasher = hashlib.sha256()
    fine_days = _fine_days()
    day = RULE_GRID[0]
    while day <= RULE_GRID[1]:
        midnight = datetime.combine(day, clock_time(0), NEW_YORK).astimezone(UTC)
        length = int((datetime.combine(day + timedelta(days=1), clock_time(0), NEW_YORK).astimezone(UTC)
                      - midnight).total_seconds() // 60)  # 1,380, 1,440 or 1,500 minutes
        step = 1 if day in fine_days else 15
        instants = [midnight + timedelta(minutes=m) for m in range(0, length, step)]
        instants += [datetime.combine(day, edge, NEW_YORK).astimezone(UTC) for edge in RULE_GRID_EDGES]
        hasher.update(f"{day}|{as_of_instant(day).timestamp():.0f}|".encode())
        hasher.update(",".join(f"{public_instant(i).timestamp():.0f}" for i in instants).encode())
        day += timedelta(days=1)
    for year in range(RULE_GRID[0].year, RULE_GRID[1].year + 1):
        hasher.update(",".join(sorted(d.isoformat() for d in trial.federal_holidays(year))).encode())
    for sample in (datetime(2020, 3, 9, 1, 30, tzinfo=UTC), datetime(2021, 11, 7, 1, 30, tzinfo=NEW_YORK),
                   datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)):
        hasher.update(as_of_instant(sample).isoformat().encode())
    return hasher.hexdigest()


def definition(bound: str, first_quarter: str) -> dict[str, Any]:
    """What a store built under this window means; its hash identifies the rules."""
    return dict(parser_version=PARSER_VERSION, source="sec_financial_statement_data_sets",
                first_quarter=first_quarter, upper_bound=bound, quarters=window_quarters(first_quarter, bound),
                accepted=f"sub_accepted_rounded_minute_as_new_york_wall_time_later_of_two_dst_readings_plus_"
                         f"{ACCEPTED_SLACK_SECONDS}s_"
                         "later_of_two_zip_listings_later_reference_instant_when_compared",
                public="later_of_earnings_calendar_public_instant_and_06_00_new_york_on_filed_date",
                rule_fingerprint=rule_fingerprint(),
                kept_filings="public_instant_on_or_before_end_of_bound_day_new_york_and_filed_on_or_before_bound_"
                             "first_zip_wins",
                kept_facts="segments_empty_and_coreg_empty_and_value_nonempty",
                taxonomy="version_prefix_or_custom_when_version_is_an_accession", sub_fields_read=list(SUB_FIELDS_READ),
                acceptance_check=dict(per="source_quarter", minimum=MIN_COMPARISONS_PER_QUARTER,
                                      confirm_share=ACCEPTANCE_CONFIRM_SHARE, max_earlier_share=MAX_EARLIER_SHARE,
                                      rounding_seconds=ROUNDING_SECONDS, classes=list(ACCEPTANCE_CLASSES)),
                quarantine="from_public_instant_of_evidence_no_facts_from_then_on_listing_conflicts_no_earlier_than_"
                           f"later_zip_posting_quarter_end_plus_{FSDS_POSTING_LAG_DAYS}d_0600_new_york_"
                           "recorded_only_by_full_non_refuted_builds",
                buckets=FACT_BUCKETS,
                warm_up_months=WARM_UP_MONTHS, reader_key=FACT_KEY,
                facts_skipped=dict(qtrs_over=999, period_end_after_acceptance_days=MAX_PERIOD_END_AFTER_ACCEPTANCE_DAYS,
                                   max_share=MAX_SKIPPED_FACT_SHARE),
                index=dict(coverage_floor=COVERAGE_FLOOR, coverage_forms=list(COVERAGE_FORMS),
                           missing_forms=list(MISSING_INDEX_FORMS), missing_visible_from="midnight_new_york_after_filed"),
                known_gaps={q: KNOWN_GAPS[q] for q in window_quarters(first_quarter, bound) if q in KNOWN_GAPS},
                supplements={k: v for k, v in SUPPLEMENTS.items() if v["quarter"] in window_quarters(first_quarter,
                                                                                                   bound)},
                notes_selection=dict(no_dimensions=NOTES_NO_DIMENSIONS, coreg="empty", iprx="0",
                                     statement_codes=list(NOTES_STATEMENT_CODES), cover_page="CP_under_menucat_S",
                                     max_key_mismatch_share=MAX_FILL_KEY_MISMATCH_SHARE, value_differences=0,
                                     min_overlap_facts=MIN_FILL_OVERLAP_FACTS,
                                     slices="form_10K_10Q_other_and_filing_month_each_held_to_the_same_limits",
                                     min_slice_facts=MIN_FILL_SLICE_FACTS,
                                     small_slice="refuses_the_fill_when_it_holds_filings_to_fill"))


def definition_hash(bound: str, first_quarter: str) -> str:
    return hashlib.sha256(json.dumps(definition(bound, first_quarter), sort_keys=True).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {name: digest(REPOSITORY_ROOT / "ai_trading" / name) for name in CODE_FILES}


@contextmanager
def _lock(path: Path, label: str) -> Iterator[None]:
    """A non-blocking exclusive ``flock`` on ``path`` (created if absent) for the block; refused when held."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another {label} holds {path}") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


# --- plan -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PlannedFile:
    kind: str
    quarter: str
    url: str
    name: str  # the path under raw/, also the receipt's key


def planned_files(first_quarter: str, bound: str, form_index_quarters: Iterable[str] = ()) -> list[PlannedFile]:
    """One FSDS zip and one ``xbrl.idx`` per quarter of the window, ``form.idx`` for the quarters asked (each must be
    in the window), and each declared supplement (``SUPPLEMENTS``) whose quarter is in the window; every URL checked."""
    quarters = window_quarters(first_quarter, bound)
    with_form = set(form_index_quarters)
    outside = sorted(with_form - set(quarters))
    if outside:
        raise ValueError(f"form.idx asked for quarters outside the window: {outside}")
    files = []
    for quarter in quarters:
        year, number = parse_quarter(quarter)
        files.append(PlannedFile("fsds", quarter, FSDS_URL.format(quarter=quarter), f"fsds/{quarter}.zip"))
        kinds = [("xbrl_index", "xbrl.idx")] + ([("form_index", "form.idx")] if quarter in with_form else [])
        for kind, name in kinds:
            files.append(PlannedFile(kind, quarter, INDEX_URL.format(year=year, number=number, name=name),
                                     f"full-index/{year}/QTR{number}/{name}"))
        for supplement in SUPPLEMENTS.values():
            if supplement["quarter"] == quarter:
                files.append(PlannedFile("notes_supplement", quarter, supplement["url"], supplement["name"]))
    for planned in files:
        check_url(planned.url, bound)
    return files


def check_url(url: str, bound: str) -> None:
    """Only the planned URL shapes on ``SEC_HOST`` over https, or a supplement's exact declared URL, for a quarter that
    ends on or before ``bound`` and lies before 2026, whatever the bound says."""
    match = FSDS_URL_SHAPE.fullmatch(url) or INDEX_URL_SHAPE.fullmatch(url)
    supplement = next((s for s in SUPPLEMENTS.values() if s["url"] == url), None)  # an exact declared URL only
    if match is not None:
        year, number = int(match.group(1)), int(match.group(2))
    elif supplement is not None:
        year, number = parse_quarter(str(supplement["quarter"]))
    else:
        raise ValueError(f"not a planned SEC file URL: {url}")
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
         form_index_quarters: Iterable[str] = (), rate: float = DEFAULT_REQUESTS_PER_SECOND) -> dict[str, Any]:
    """Write ``plan/plan.json`` (with the full file list); nothing is requested."""
    bound = check_upper_bound(bound, first_quarter)
    if not 0 < rate <= MAX_REQUESTS_PER_SECOND:
        raise ValueError(f"requests per second must be in (0, {MAX_REQUESTS_PER_SECOND:g}]")
    raw = _raw(root)
    receipts = read_receipts(raw / RECEIVED_FILE)
    files = planned_files(first_quarter, bound, form_index_quarters)
    rows = [dict(kind=f.kind, quarter=f.quarter, url=f.url, name=f.name, status=disk_status(raw, f, receipts))
            for f in files]
    missing = sum(1 for row in rows if row["status"] == "missing")
    result: dict[str, Any] = dict(
        upper_bound=bound, first_quarter=first_quarter, network_used=False,
        quarters=window_quarters(first_quarter, bound), form_index_quarters=sorted(set(form_index_quarters)),
        files=len(rows), files_by_kind=dict(sorted(Counter(f.kind for f in files).items())),
        hosts=sorted({urlsplit(f.url).hostname or "" for f in files}),
        statuses=dict(sorted(Counter(row["status"] for row in rows).items())),
        requests_to_fetch=missing, requests_per_second=rate, minimum_seconds_of_pacing=round(missing / rate, 1),
        latest_quarter=files[-1].quarter if files else None,
        size_figures_from_scoping_report_mb=SCOPING_SIZES_MB,
        size_note="FSDS sizes as listed by the SEC on 2026-12-10 per the scoping report; xbrl.idx sizes were not "
                  "measured (estimated at a few MB each); form.idx, when asked, is tens of MB each",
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
    tables, or an index that is text, not an HTML page. Whether a body was cut short is decided by the transport (a
    declared length against the bytes received, or a broken connection), not by its last byte: an index may end
    without a newline, and ``parse_index`` checks its last line like every other."""
    if kind in ("fsds", "notes_supplement"):
        try:
            with zipfile.ZipFile(path) as archive:
                if kind == "fsds":
                    check_members(archive.namelist(), path.name)
                else:
                    check_notes_members(archive.namelist(), path.name)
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


def check_notes_members(names: list[str], label: str) -> None:
    unexpected = sorted(n for n in set(names) - set(NOTES_MEMBERS) if not NOTES_OPTIONAL_MEMBER.fullmatch(n))
    absent = sorted(set(NOTES_MEMBERS) - set(names))
    if unexpected or absent or len(set(names)) != len(names):
        raise ValueError(f"{label} must hold {', '.join(NOTES_MEMBERS)} (and optionally readme.htm and a metadata "
                         f"file) once each; unexpected {unexpected}, absent {absent}")


def _verify_receipt(path: Path, receipt: dict[str, Any] | None, label: str) -> str:
    """The file's SHA-256, refused unless it matches its latest receipt in hash and size."""
    if receipt is None:
        raise ValueError(f"{label} is on disk without a receipt in {RECEIVED_FILE}; a file the fetch did not write is "
                         "refused: delete it and fetch again")
    sha = digest(path)
    if sha != receipt.get("sha256") or path.stat().st_size != int(receipt.get("bytes", -1)):
        raise ValueError(f"{label} differs from the file the fetch wrote (sha256 or size differs from its receipt)")
    return sha


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fetch(root: Path, fetcher: Fetcher, *, bound: str = DEFAULT_UPPER_BOUND, first_quarter: str = DEFAULT_FIRST_QUARTER,
          form_index_quarters: Iterable[str] = ()) -> dict[str, Any]:
    """Fetch every planned file not yet on disk into ``<root>/raw/`` (see the module docstring). Resumable: a file on
    disk is checked against its receipt and never asked again."""
    bound = check_upper_bound(bound, first_quarter)
    files = planned_files(first_quarter, bound, form_index_quarters)
    raw = _raw(root)
    raw.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    not_found: list[str] = []
    in_a_row = 0
    with _lock(raw / FETCH_LOCK, "fetch or build"):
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
                in_a_row += 1
                LOGGER.warning("SEC_FUNDAMENTALS_FETCH_NOT_FOUND", extra=dict(file=planned.name))
                if in_a_row >= MAX_CONSECUTIVE_NOT_FOUND:
                    raise FetchRefused(f"{in_a_row} files in a row were not found (last {planned.name}); the URL shape "
                                       "is probably wrong: the run stops")
                continue
            in_a_row = 0
            try:
                check_body(planned.kind, partial)
            except ValueError as error:
                kept = raw / REJECTED_DIR / (planned.name.replace("/", "__") + "." + datetime.now(UTC).strftime(
                    "%Y%m%dT%H%M%SZ"))
                kept.parent.mkdir(parents=True, exist_ok=True)
                os.replace(partial, kept)
                raise FetchRefused(f"{planned.name}: {error}; the body is kept for inspection in {kept} (never read "
                                   "by build)") from None
            entry = dict(file=planned.name, url=planned.url, sha256=result.sha256, bytes=result.size,
                         last_modified=result.last_modified, etag=result.etag, upper_bound=bound,
                         received_at_utc=datetime.now(UTC).strftime(STAMP))
            append_receipt(raw / RECEIVED_FILE, entry)
            receipts[planned.name] = entry
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(partial, target)
            _sync_directory(target.parent)
            counts["fetched"] += 1
            counts["bytes_fetched"] += result.size
            LOGGER.info("SEC_FUNDAMENTALS_FETCHED_FILE", extra=dict(file=planned.name, bytes=result.size))
        summary: dict[str, Any] = dict(sorted((counts + fetcher.counts).items()), not_found=not_found,
                                       planned=len(files), upper_bound=bound)
        write_json(raw / "fetch_summary.json", summary)
    return summary


# --- quarantine log -------------------------------------------------------------------------------------------------

def read_quarantine(root: Path) -> dict[str, dict[str, Any]]:
    """The companies quarantined now: every ``add`` entry of the append-only log, folded per CIK to the earliest
    ``effective_from_utc``, less those a later ``lift`` entry removed. A torn last line is refused."""
    path = trial.outside_every_checkout(root) / QUARANTINE_FILE
    if not path.is_file():
        return {}
    text = path.read_bytes().decode("utf-8")
    if text and not text.endswith("\n"):
        raise ValueError(f"{path} ends in a partial line; repair it by hand (never delete it: it holds quarantines)")
    active: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        entry = json.loads(line)
        cik = str(int(entry["cik"]))
        if entry["action"] == "lift":
            active.pop(cik, None)
        elif entry["action"] == "add":
            if cik not in active or entry["effective_from_utc"] < active[cik]["effective_from_utc"]:
                active[cik] = dict(reason=entry["reason"], effective_from_utc=entry["effective_from_utc"])
        else:
            raise ValueError(f"{path}: unknown action {entry['action']!r}")
    return active


def append_quarantine(root: Path, entry: dict[str, Any]) -> None:
    """One line appended with a single write on an append-only descriptor, then synced."""
    path = trial.outside_every_checkout(root) / QUARANTINE_FILE
    read_quarantine(root)
    line = (json.dumps(dict(entry, recorded_at_utc=datetime.now(UTC).strftime(STAMP)), sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(descriptor, line) != len(line):
            raise OSError(f"short write to {path}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def lift_quarantine(root: Path, cik: str, reason: str) -> None:
    """Lift a company's quarantine, recorded with the reason; the next build reads it."""
    cik = str(int(cik))
    if not reason.strip():
        raise ValueError("give the reason for lifting the quarantine")
    with _lock(trial.outside_every_checkout(root) / LOCK_FILE, "build or audit"):
        if cik not in read_quarantine(root):
            raise ValueError(f"CIK {cik} is not quarantined")
        append_quarantine(root, dict(action="lift", cik=cik, reason=reason))


# --- build ----------------------------------------------------------------------------------------------------------

def accepted_instant(wall: datetime) -> datetime:
    """The conservative instant of an acceptance stamp read as New York wall time: the later of the two readings a
    daylight-saving change allows (a repeated hour: the second; a skipped one: the standard-time reading), plus
    ``ACCEPTED_SLACK_SECONDS``."""
    readings = [wall.replace(tzinfo=NEW_YORK, fold=fold).astimezone(UTC) for fold in (0, 1)]
    return max(readings) + timedelta(seconds=ACCEPTED_SLACK_SECONDS)


def zip_public_instant(quarter: str) -> datetime:
    """When a quarterly zip is treated as public: 06:00 New York, ``FSDS_POSTING_LAG_DAYS`` after its quarter ends.
    The SEC documents no posting date (filings after a quarter's last business day go to the next posting); quarterly
    zips appear some weeks after quarter end (not verified here), so 60 days is a conservative upper bound. Evidence
    that exists only in a zip is never used before this instant."""
    day = quarter_last_day(*parse_quarter(quarter)) + timedelta(days=FSDS_POSTING_LAG_DAYS)
    return datetime.combine(day, FILED_DAY_OPEN, NEW_YORK).astimezone(UTC)


def filing_public_instant(accepted: datetime, filed: date) -> datetime:
    """The later of the earnings calendar's public instant and 06:00 New York on the SEC's filing date."""
    return max(public_instant(accepted), datetime.combine(filed, FILED_DAY_OPEN, NEW_YORK).astimezone(UTC))


def _day(text: str, label: str) -> date:
    if not YYYYMMDD.fullmatch(text):
        raise ValueError(f"{label}: not a YYYYMMDD date: {text!r}")
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        raise ValueError(f"{label}: not a valid date: {text!r}") from None


def _table(archive: zipfile.ZipFile, member: str, columns: tuple[str, ...], label: str) -> tuple[Any, dict[str, int], IO[bytes], list[str]]:
    """A member's csv reader, after its header was checked to hold exactly ``columns`` (in any order, once each), with
    the column positions and the header as found. Tab-separated UTF-8 without quoting."""
    raw = archive.open(member)
    text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
    reader = csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
    try:
        header = next(reader, None)
    except UnicodeDecodeError as error:
        raw.close()
        raise ValueError(f"{label}/{member} is not valid UTF-8 ({error})") from None
    except csv.Error as error:
        raw.close()
        raise ValueError(f"{label}/{member} header: {error}") from None
    if header is None or len(header) != len(set(header)) or set(header) != set(columns):
        raw.close()
        raise ValueError(f"{label}/{member}: the header must hold exactly {sorted(columns)}; found {header}")
    return reader, {name: i for i, name in enumerate(header)}, raw, header


def _rows(reader: Any, where: str, counts: Counter[str]) -> Iterator[tuple[int, list[str]]]:
    """The rows with their line numbers; a csv error names the line, a decoding error the file (text is decoded in
    blocks, so its line is not known); a blank line is skipped and counted."""
    iterator = iter(reader)
    while True:
        try:
            row = next(iterator)
        except StopIteration:
            return
        except UnicodeDecodeError as error:
            raise ValueError(f"{where} is not valid UTF-8 ({error})") from None
        except csv.Error as error:
            raise ValueError(f"{where} line {reader.line_num + 1}: {error}") from None
        if not row:
            counts["blank_lines"] += 1
            continue
        yield reader.line_num, row


@dataclass
class Listing:
    """A filing's fields as one zip lists them."""

    adsh: str
    cik: int
    form: str
    accepted_text: str
    accepted_utc: datetime
    public_utc: datetime
    filed: date
    period: date | None
    fy: int | None
    fp: str
    quarter: str
    line: int

    def compared(self) -> tuple[Any, ...]:
        return (self.cik, self.form, self.filed, self.period, self.fy, self.fp)


@dataclass(frozen=True)
class Layout:
    """Where a source zip keeps its filings and facts: the FSDS (``sub.txt``, ``num.txt`` with ``segments``) or the
    Notes data set (``sub.tsv``, ``num.tsv`` with a dimension hash and a precision rank)."""

    sub_member: str
    sub_columns: tuple[str, ...]
    num_member: str
    num_columns: tuple[str, ...]
    notes: bool


FSDS_LAYOUT = Layout("sub.txt", SUB_COLUMNS, "num.txt", NUM_COLUMNS, False)
NOTES_LAYOUT = Layout("sub.tsv", NOTES_SUB_COLUMNS, "num.tsv", NOTES_NUM_COLUMNS, True)


def read_submissions(archive: zipfile.ZipFile, label: str, quarter: str, bound: str, seen: set[str],
                     counts: Counter[str], *, layout: Layout = FSDS_LAYOUT, only: set[str] | None = None,
                     compare: dict[str, Listing] | None = None,
                     ) -> tuple[list[Listing], list[Listing], dict[str, str], list[str]]:
    """The zip's submissions table: kept listings, listings of accessions an earlier zip kept (compared later), the
    accessions dropped with their reason (``after_bound``, ``in_earlier_file`` or, outside ``only``, ``not_filled``),
    and the header. Every row is parsed and checked; only ``SUB_FIELDS_READ`` are read. A row outside ``only`` whose
    accession is in ``compare`` has its fields compared with that listing (``overlap_fields_differing_<field>``)."""
    member = layout.sub_member
    reader, index, raw, header = _table(archive, member, layout.sub_columns, label)
    width, end = len(layout.sub_columns), bound_end(bound)
    kept: list[Listing] = []
    relisted: list[Listing] = []
    dropped: dict[str, str] = {}
    listed: set[str] = set()
    with raw:
        for line, row in _rows(reader, f"{label}/{member}", counts):
            where = f"{label}/{member} line {line}"
            if len(row) != width:
                raise ValueError(f"{where}: {len(row)} fields, the header has {width}")
            adsh, cik, form = row[index["adsh"]], row[index["cik"]], row[index["form"]]
            if not ACCESSION.fullmatch(adsh) or not CIK_TEXT.fullmatch(cik) or int(cik) == 0 or not form.strip():
                raise ValueError(f"{where}: accession {adsh!r}, cik {cik!r} or form {form!r} is malformed")
            if adsh in listed:
                raise ValueError(f"{where}: accession {adsh} is listed twice in {member}")
            listed.add(adsh)
            counts["submissions_read"] += 1
            accepted_text = row[index["accepted"]]
            match = ACCEPTED_TEXT.fullmatch(accepted_text)
            if match is None:
                raise ValueError(f"{where}: accepted {accepted_text!r} is not like 2014-01-02 16:31:00[.0]")
            accepted = accepted_instant(datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S"))
            filed = _day(row[index["filed"]], f"{where} filed")
            fy, fp, period = row[index["fy"]], row[index["fp"]], row[index["period"]]
            if not FY_TEXT.fullmatch(fy) or not FP_TEXT.fullmatch(fp):
                raise ValueError(f"{where}: fy {fy!r} or fp {fp!r} is malformed")
            listing = Listing(adsh, int(cik), form, accepted_text, accepted, filing_public_instant(accepted, filed),
                              filed, _day(period, f"{where} period") if period else None, int(fy) if fy else None, fp,
                              quarter, line)
            if only is not None and adsh not in only:
                dropped[adsh] = "not_filled"
                counts["submissions_not_filled"] += 1
                if compare is not None and adsh in compare:
                    counts["overlap_filings"] += 1
                    for name in _differs(compare[adsh], listing):
                        counts[f"overlap_fields_differing_{name}"] += 1
                continue
            if adsh in seen:
                dropped[adsh] = "in_earlier_file"
                counts["submissions_in_earlier_file"] += 1
                relisted.append(listing)
                continue
            if listing.public_utc > end or filed.isoformat() > bound:
                dropped[adsh] = "after_bound"
                counts["submissions_after_bound"] += 1
                continue
            if listing.public_utc > public_instant(accepted):
                counts["submissions_public_set_by_filed_date"] += 1
            kept.append(listing)
            counts["submissions_kept"] += 1
    return kept, relisted, dropped, header


def _taxonomy(version: str, adsh: str, taxonomies: dict[str, str], counts: Counter[str], where: str) -> str:
    """``custom`` for a version that is an accession (this filing's, or another's: an amendment reusing an extension);
    otherwise the version's prefix (``us-gaap/2024`` gives ``us-gaap``)."""
    if version == adsh:
        return CUSTOM_TAXONOMY
    known = taxonomies.get(version)
    if known is not None:
        return known
    if ACCESSION.fullmatch(version):
        counts["facts_version_other_accession"] += 1
        return CUSTOM_TAXONOMY
    match = VERSION_TEXT.fullmatch(version)
    if match is None:
        raise ValueError(f"{where}: version {version!r} is neither an accession nor like us-gaap/2024")
    taxonomies[version] = match.group(1)
    return match.group(1)


def _fact_batch(rows: dict[str, list[Any]]) -> pa.RecordBatch:
    taxonomy = pa.array(rows["taxonomy"], pa.string())
    arrays = [pa.array(rows["cik"], pa.int64()), pa.array(rows["adsh"], pa.string()), taxonomy,
              pa.array(rows["tag"], pa.string()), pa.array(rows["version"], pa.string()),
              pc.equal(taxonomy, CUSTOM_TAXONOMY), pa.array(rows["ddate"], pa.date32()),
              pa.array(rows["qtrs"], pa.int32()), pa.array(rows["uom"], pa.string()),
              pa.array(rows["value"], pa.string()).cast(VALUE_TYPE), pa.array(rows["line"], pa.int64())]
    return pa.RecordBatch.from_arrays(arrays, schema=FACT_SCHEMA)


def bucket_name(quarter: str, bucket: int) -> str:
    return f"{FACTS_DIR}/{quarter}/b{bucket:02d}.parquet"


def row_shape(row: list[str], index: dict[str, int]) -> dict[str, Any]:
    """A ``num.txt`` row described without identifying anyone, for error messages: the field count, the value with
    every digit written as 9, the period end, duration and unit, the version's kind (an accession or its taxonomy
    prefix), the tag's length, and whether ``segments`` and ``coreg`` are empty."""
    def field(name: str) -> str:
        return row[index[name]] if name in index and index[name] < len(row) else ""
    version = field("version")
    return dict(fields=len(row), value=re.sub(r"\d", "9", field("value"))[:24], qtrs=field("qtrs")[:8],
                ddate=field("ddate")[:10], uom=field("uom")[:16],
                version="accession" if ACCESSION.fullmatch(version) else version.split("/")[0][:16],
                tag_length=len(field("tag")), segments_empty=not field("segments"), coreg_empty=not field("coreg"))


def rejoin_quoted_segments(row: list[str], segments: int, width: int) -> list[str] | None:
    """The row with its ``segments`` value rejoined, when the field count is off only because that value is quoted and
    holds tabs: the field at the ``segments`` position starts with a double quote, the first later field that ends with
    a double quote is exactly where the extra fields end, and rejoining that span with tabs gives the header's width.
    Such a row is dimensional (its ``segments`` is not empty), so the build drops it. ``None`` for any other row."""
    extra = len(row) - width
    if extra < 1 or len(row) <= segments or not row[segments].startswith('"'):
        return None
    close = next((j for j in range(segments + 1, len(row)) if row[j].endswith('"')), None)
    if close != segments + extra:
        return None
    return row[:segments] + ["\t".join(row[segments:close + 1])] + row[close + 1:]


def write_facts(archive: zipfile.ZipFile, label: str, quarter: str, kept: dict[str, tuple[int, int]],
                dropped: dict[str, str], out: Path, counts: Counter[str], bucket_rows: int,
                skipped: list[dict[str, Any]] | None = None, *, layout: Layout = FSDS_LAYOUT,
                presented: set[int] | None = None) -> tuple[dict[int, int], list[str]]:
    """Stream ``num.txt`` into ``FACT_BUCKETS`` files by CIK (each written to a partial file, then moved), flushing a
    bucket every ``bucket_rows`` rows. Rows skipped as data errors are appended to ``skipped`` for inspection (at most
    ``MAX_SKIPPED_ROWS_KEPT`` per zip). Returns the rows per bucket and the header."""
    def keep_skipped(reason: str, line: int, row: list[str]) -> None:
        if skipped is not None and counts[f"facts_skipped_{reason}"] <= MAX_SKIPPED_ROWS_KEPT:
            skipped.append(dict(quarter=quarter, line=line, reason=reason,
                                **{name: row[index[name]] for name in ("adsh", "tag", "version", "ddate", "qtrs", "uom",
                                                                       "value")}))
    member = layout.num_member
    reader, index, raw, header = _table(archive, member, layout.num_columns, label)
    width = len(layout.num_columns)
    i_adsh, i_tag, i_version, i_ddate, i_qtrs, i_uom, i_coreg, i_value = (
        index[name] for name in ("adsh", "tag", "version", "ddate", "qtrs", "uom", "coreg", "value"))
    i_dimensions = index["dimh" if layout.notes else "segments"]
    i_rank = index["iprx"] if layout.notes else -1
    days: dict[str, date] = {}
    taxonomies: dict[str, str] = {}
    names = ("cik", "adsh", "taxonomy", "tag", "version", "ddate", "qtrs", "uom", "value", "line")
    buffers: list[dict[str, list[Any]]] = [{name: [] for name in names} for _ in range(FACT_BUCKETS)]
    written = dict.fromkeys(range(FACT_BUCKETS), 0)
    targets = [out / bucket_name(quarter, b) for b in range(FACT_BUCKETS)]
    partials = [t.with_name(f".{t.name}.partial") for t in targets]
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    with raw, contextlib.ExitStack() as stack:
        writers = [stack.enter_context(pq.ParquetWriter(p, FACT_SCHEMA, compression="zstd")) for p in partials]
        for line, row in _rows(reader, f"{label}/{member}", counts):
            if len(row) != width:
                rejoined = None if layout.notes else rejoin_quoted_segments(row, i_dimensions, width)
                if rejoined is None:
                    raise ValueError(f"{label}/{member} line {line}: {len(row)} fields, the header has {width}; shape "
                                     f"{row_shape(row, index)}")
                counts["num_rows_quoted_segments_with_tabs"] += 1
                row = rejoined
            counts["num_rows"] += 1
            adsh = row[i_adsh]
            filing = kept.get(adsh)
            if filing is None:
                reason = dropped.get(adsh)
                if reason is None:
                    raise ValueError(f"{label}/{member} line {line}: accession {adsh!r} is not in the zip's "
                                     f"{layout.sub_member}")
                counts[f"facts_{reason}"] += 1
                continue
            if (row[i_dimensions] != NOTES_NO_DIMENSIONS) if layout.notes else row[i_dimensions]:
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
            if layout.notes:  # the selection that reproduces the FSDS (NOTES_STATEMENT_CODES)
                if row[i_rank] != "0":
                    counts["facts_lower_precision_duplicate"] += 1
                    continue
                if presented is None or hash((adsh, tag, version)) not in presented:
                    counts["facts_not_on_statements"] += 1
                    continue
            if len(qtrs) > 3 and qtrs.isascii() and qtrs.isdigit():
                counts["facts_skipped_qtrs_over_999"] += 1
                keep_skipped("qtrs_over_999", line, row)
                continue
            failed = [name for name, ok in (("value", VALUE_TEXT.fullmatch(value)), ("qtrs", QTRS_TEXT.fullmatch(qtrs)),
                                            ("tag", tag), ("version", version), ("uom", uom)) if not ok]
            if failed:
                raise ValueError(f"{label}/{member} line {line}: {', '.join(failed)} malformed; shape "
                                 f"{row_shape(row, index)}")
            taxonomy = _taxonomy(version, adsh, taxonomies, counts, f"{label}/{member} line {line}")
            day = days.get(ddate)
            if day is None:
                day = days[ddate] = _day(ddate, f"{label}/{member} line {line} ddate")
            cik, accepted_day = filing
            if day.toordinal() > accepted_day + MAX_PERIOD_END_AFTER_ACCEPTANCE_DAYS:
                counts["facts_skipped_period_end_after_acceptance"] += 1
                keep_skipped("period_end_after_acceptance", line, row)
                continue
            bucket = cik % FACT_BUCKETS
            buffer = buffers[bucket]
            for name, item in zip(names, (cik, adsh, taxonomy, tag, version, day, int(qtrs), uom, value, line)):
                buffer[name].append(item)
            if len(buffer["cik"]) >= bucket_rows:
                writers[bucket].write_batch(_fact_batch(buffer))
                written[bucket] += len(buffer["cik"])
                buffers[bucket] = {name: [] for name in names}
        for bucket, buffer in enumerate(buffers):
            if buffer["cik"]:
                writers[bucket].write_batch(_fact_batch(buffer))
                written[bucket] += len(buffer["cik"])
    quoted = counts["num_rows_quoted_segments_with_tabs"]
    if quoted > MAX_QUOTED_TAB_SHARE * counts["num_rows"]:
        raise ValueError(f"{label}/{member}: {quoted} of {counts['num_rows']} rows hold a quoted segments value with tabs, "
                         f"more than {MAX_QUOTED_TAB_SHARE:.2%}; the layout is not the one this build reads")
    errors = counts["facts_skipped_qtrs_over_999"] + counts["facts_skipped_period_end_after_acceptance"]
    if errors > MAX_SKIPPED_FACT_SHARE * counts["num_rows"]:
        raise ValueError(f"{label}/{member}: {errors} of {counts['num_rows']} rows were skipped as data errors (a qtrs "
                         f"above 999 or a period end long after acceptance), more than {MAX_SKIPPED_FACT_SHARE:.2%}; "
                         "that is not a stray data error")
    for partial, target in zip(partials, targets):
        os.replace(partial, target)
    counts["facts_kept"] += sum(written.values())
    return written, header


@dataclass
class ZipRead:
    kept: list[Listing]
    relisted: list[Listing]
    listed: set[str]
    counts: Counter[str]
    sha256: str
    rows: dict[int, int]
    headers: dict[str, list[str]]


@contextmanager
def verified_archive(path: Path, receipt: dict[str, Any] | None, label: str, previous_sha: str | None,
                     accept_changed: bool) -> Iterator[tuple[zipfile.ZipFile, str]]:
    """A zip opened once, hashed through that descriptor and checked against its receipt and against the hash the last
    build read (before anything is written); the archive is then read from the same descriptor (what is hashed is
    parsed)."""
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
            yield archive, sha


def read_zip(path: Path, receipt: dict[str, Any] | None, quarter: str, bound: str, seen: set[str], out: Path,
             bucket_rows: int, *, previous_sha: str | None = None, accept_changed: bool = False,
             skipped: list[dict[str, Any]] | None = None) -> ZipRead:
    """One zip: opened once, hashed through that descriptor and checked against its receipt and against the hash the
    last build read (before anything is written), then read from the same descriptor (what is hashed is parsed)."""
    label = f"{quarter}.zip"
    counts: Counter[str] = Counter()
    with verified_archive(path, receipt, label, previous_sha, accept_changed) as (archive, sha):
        check_members(archive.namelist(), label)
        headers = {}
        for member, columns in (("tag.txt", TAG_COLUMNS), ("pre.txt", PRE_COLUMNS)):
            _, _, raw, header = _table(archive, member, columns, label)
            raw.close()
            headers[member] = header
        kept, relisted, dropped, headers["sub.txt"] = read_submissions(archive, label, quarter, bound, seen, counts)
        filings = {k.adsh: (k.cik, k.accepted_utc.date().toordinal()) for k in kept}
        rows, headers["num.txt"] = write_facts(archive, label, quarter, filings, dropped, out, counts, bucket_rows,
                                               skipped)
    listed = {k.adsh for k in kept} | {k.adsh for k in relisted} | set(dropped)
    return ZipRead(kept, relisted, listed, counts, sha, rows, headers)


def _strict_rows(archive: zipfile.ZipFile, member: str, columns: tuple[str, ...], label: str, counts: Counter[str],
                 headers: dict[str, list[str]] | None = None) -> Iterator[tuple[dict[str, int], list[str]]]:
    """Every row of a Notes table with its column positions (the header, as found, recorded in ``headers``); a row of
    the wrong width stops the build."""
    reader, index, raw, header = _table(archive, member, columns, label)
    if headers is not None:
        headers[member] = header
    with raw:
        for line, row in _rows(reader, f"{label}/{member}", counts):
            if len(row) != len(columns):
                raise ValueError(f"{label}/{member} line {line}: {len(row)} fields, the header has {len(columns)}")
            yield index, row


def notes_presentation(archive: zipfile.ZipFile, label: str, accessions: set[str], counts: Counter[str],
                       headers: dict[str, list[str]]) -> tuple[set[int], set[int]]:
    """The (accession, tag, version) keys, hashed, that the given filings present on a line of a primary or
    unclassified statement, or on a cover-page line of a report the renderer files under Statements; and the
    (accession, report) pairs, hashed, filed under Statements."""
    statements_menu: set[int] = set()
    for index, row in _strict_rows(archive, "ren.tsv", NOTES_REN_COLUMNS, label, counts, headers):
        if row[index["adsh"]] in accessions and row[index["menucat"]] == "S":
            statements_menu.add(hash((row[index["adsh"]], row[index["report"]])))
    presented: set[int] = set()
    for index, row in _strict_rows(archive, "pre.tsv", NOTES_PRE_COLUMNS, label, counts, headers):
        adsh, stmt = row[index["adsh"]], row[index["stmt"]]
        if adsh in accessions and (stmt in NOTES_STATEMENT_CODES or (
                stmt == "CP" and hash((adsh, row[index["report"]])) in statements_menu)):
            presented.add(hash((adsh, row[index["tag"]], row[index["version"]])))
    return presented, statements_menu


def fill_slices(form: str, filed: date) -> tuple[str, str]:
    """The two slices a filing is measured in: its form group (10-K with 10-KT, 10-Q with 10-QT, and every other form,
    amendments included, pooled as ``other``) and its filing month."""
    group = "10-K" if form in ("10-K", "10-KT") else "10-Q" if form in ("10-Q", "10-QT") else "other"
    return f"form:{group}", f"month:{filed.strftime('%Y-%m')}"


def _slice_verdict(tally: Counter[str], has_candidates: bool) -> str:
    """``pass`` or ``fail`` against the limits when at least MIN_FILL_SLICE_FACTS facts were compared; below that,
    ``too_small``, which refuses the fill when the slice holds filings to fill (it cannot pass by being empty) and is
    only recorded otherwise (``too_small_no_candidates``)."""
    compared = tally["store_facts"]
    if compared < MIN_FILL_SLICE_FACTS:
        return "too_small" if has_candidates else "too_small_no_candidates"
    within = (tally["value_differs"] == 0 and tally["store_only"] <= MAX_FILL_KEY_MISMATCH_SHARE * compared
              and tally["notes_only"] <= MAX_FILL_KEY_MISMATCH_SHARE * compared)
    return "pass" if within else "fail"


def notes_equivalence(archive: zipfile.ZipFile, label: str, out: Path, quarter: str,
                      overlap: dict[str, tuple[int, tuple[str, str]]], presented: set[int], statements_menu: set[int],
                      candidate_slices: set[str], counts: Counter[str]) -> dict[str, Any]:
    """The selection measured on the filings both sets hold (``overlap``: accession to its acceptance day and its two
    slices): the store's facts of those filings, as just built from the FSDS zip of ``quarter``, against the facts the
    selection yields from the Notes file under the same kept-fact rules, on the key (accession, tag, version, period
    end, duration, unit) and the exact value; pooled and per slice (``fill_slices``), each held to the same limits. The
    facts found on one side only are classified (statement, taxonomy, duration, own tag) without identifiers."""
    store: dict[int, tuple[Decimal, tuple[str, str]]] = {}
    wanted = pa.array(sorted(overlap), pa.string())
    for bucket in range(FACT_BUCKETS):
        table = pq.read_table(out / bucket_name(quarter, bucket),
                              columns=["adsh", "tag", "version", "ddate", "qtrs", "uom", "value"])
        table = table.filter(pc.is_in(table.column("adsh"), wanted))
        values = table.column("value").cast(pa.string()).to_pylist()
        for adsh, tag, version, ddate, qtrs, uom, value in zip(*(table.column(c).to_pylist() for c in (
                "adsh", "tag", "version", "ddate", "qtrs", "uom")), values):
            store[hash((adsh, tag, version, ddate.strftime("%Y%m%d"), int(qtrs), uom))] = (Decimal(value),
                                                                                          overlap[adsh][1])
    tallies: dict[str, Counter[str]] = {}
    for _, slices in store.values():
        for name in ("all",) + slices:
            tallies.setdefault(name, Counter())["store_facts"] += 1
    extras: list[tuple[str, str, str, int]] = []
    for index, row in _strict_rows(archive, "num.tsv", NOTES_NUM_COLUMNS, label, counts):
        adsh = row[index["adsh"]]
        filing = overlap.get(adsh)
        if filing is None or row[index["dimh"]] != NOTES_NO_DIMENSIONS or row[index["coreg"]] or not row[index["value"]]:
            continue
        tag, version, qtrs, ddate = row[index["tag"]], row[index["version"]], row[index["qtrs"]], row[index["ddate"]]
        if row[index["iprx"]] != "0" or hash((adsh, tag, version)) not in presented:
            continue
        if not QTRS_TEXT.fullmatch(qtrs) or not YYYYMMDD.fullmatch(ddate):
            continue  # the build stops or skips such a row under the kept-fact rules; it is never stored
        if _day(ddate, label).toordinal() > filing[0] + MAX_PERIOD_END_AFTER_ACCEPTANCE_DAYS:
            continue
        stored = store.pop(hash((adsh, tag, version, ddate, int(qtrs), row[index["uom"]])), None)
        names = ("all",) + filing[1]
        if stored is None:
            for name in names:
                tallies.setdefault(name, Counter())["notes_only"] += 1
            if len(extras) < MAX_MISMATCHES_CLASSIFIED:
                extras.append((adsh, tag, version, int(qtrs)))
            continue
        for name in names:
            tallies[name]["reproduced"] += 1
            tallies[name]["value_differs"] += Decimal(row[index["value"]]) != stored[0]
    for _, slices in store.values():  # what is left is in the store only
        for name in ("all",) + slices:
            tallies[name]["store_only"] += 1
    missing = _store_only_identities(out, quarter, wanted, set(store)) if store else []
    for name in candidate_slices:  # a slice the fill feeds is recorded even with nothing to compare in it
        tallies.setdefault(name, Counter())
    by_slice = {name: dict(sorted(t.items()), verdict=_slice_verdict(t, name in candidate_slices))
                for name, t in sorted(tallies.items()) if name != "all"}
    pooled = tallies.get("all", Counter())
    compared = pooled["store_facts"]
    result: dict[str, Any] = dict(
        overlap_filings=len(overlap), store_facts=compared, reproduced=pooled["reproduced"],
        store_only=pooled["store_only"], notes_only=pooled["notes_only"], value_differs=pooled["value_differs"],
        store_only_share=round(pooled["store_only"] / compared, 6) if compared else None,
        notes_only_share=round(pooled["notes_only"] / compared, 6) if compared else None, slices=by_slice,
        mismatch_classes=_mismatch_classes(archive, label, counts, extras, missing, statements_menu))
    result["within_tolerance"] = bool(
        compared >= MIN_FILL_OVERLAP_FACTS and _slice_verdict(pooled, True) == "pass"
        and all(entry["verdict"] in ("pass", "too_small_no_candidates") for entry in by_slice.values())
        and all(name in by_slice and by_slice[name]["verdict"] == "pass" for name in candidate_slices))
    return result


def _store_only_identities(out: Path, quarter: str, wanted: pa.Array, keys: set[int]) -> list[tuple[str, str, str, int]]:
    """The (accession, tag, version, duration) of the store facts left unmatched, found again by their hashed key."""
    found = []
    for bucket in range(FACT_BUCKETS):
        table = pq.read_table(out / bucket_name(quarter, bucket), columns=["adsh", "tag", "version", "ddate", "qtrs", "uom"])
        table = table.filter(pc.is_in(table.column("adsh"), wanted))
        for adsh, tag, version, ddate, qtrs, uom in zip(*(table.column(c).to_pylist() for c in table.column_names)):
            if hash((adsh, tag, version, ddate.strftime("%Y%m%d"), int(qtrs), uom)) in keys:
                found.append((adsh, tag, version, int(qtrs)))
    return found[:MAX_MISMATCHES_CLASSIFIED]


def _mismatch_classes(archive: zipfile.ZipFile, label: str, counts: Counter[str], extras: list[tuple[str, str, str, int]],
                      missing: list[tuple[str, str, str, int]], statements_menu: set[int]) -> list[dict[str, Any]]:
    """Counts of the one-sided facts by side, the statements their tag is shown on in the Notes file (``CP:S`` a
    cover-page line under the Statements menu; ``none`` when not shown), taxonomy, duration and whether the tag is the
    company's own; no identifiers."""
    wanted = {(a, t, v) for a, t, v, _ in extras + missing}
    shown: dict[tuple[str, str, str], set[str]] = {key: set() for key in wanted}
    if wanted:
        accessions = {a for a, _, _ in wanted}
        for index, row in _strict_rows(archive, "pre.tsv", NOTES_PRE_COLUMNS, label, Counter()):
            adsh = row[index["adsh"]]
            key = (adsh, row[index["tag"]], row[index["version"]])
            if adsh in accessions and key in shown:
                stmt = row[index["stmt"]] or "none"
                menu = ":S" if hash((adsh, row[index["report"]])) in statements_menu else ""
                shown[key].add(stmt + menu if stmt in ("CP", "none") else stmt)
    tally: Counter[tuple[str, str, str, int, bool]] = Counter()
    for side, rows in (("notes_only", extras), ("store_only", missing)):
        for adsh, tag, version, qtrs in rows:
            custom = bool(ACCESSION.fullmatch(version))
            taxonomy = CUSTOM_TAXONOMY if custom else version.split("/")[0]
            tally[(side, "+".join(sorted(shown[(adsh, tag, version)])) or "none", taxonomy, qtrs, custom)] += 1
    return [dict(side=side, statements=statements, taxonomy=taxonomy, qtrs=qtrs, custom=custom, facts=n)
            for (side, statements, taxonomy, qtrs, custom), n in sorted(tally.items(), key=lambda item: -item[1])]


@dataclass
class NotesFill:
    kept: list[Listing]
    counts: Counter[str]
    sha256: str
    rows: dict[int, int]
    headers: dict[str, list[str]]
    equivalence: dict[str, Any]


def read_notes(path: Path, receipt: dict[str, Any] | None, key: str, supplement: dict[str, Any], bound: str,
               candidates: set[str], fsds: dict[str, Listing], out: Path, bucket_rows: int,
               skipped: list[dict[str, Any]], *, previous_sha: str | None = None,
               accept_changed: bool = False) -> NotesFill:
    """A supplementary Notes zip, verified like every zip: its tables' headers checked; the selection measured on the
    filings the FSDS zip of the same quarter also holds (refused outside tolerance); then only ``candidates`` (index
    entries in no FSDS zip) are kept, their facts selected by the same rule and stored as the partition ``key``."""
    label = f"{key}.zip"
    quarter = str(supplement["quarter"])
    counts: Counter[str] = Counter()
    with verified_archive(path, receipt, label, previous_sha, accept_changed) as (archive, sha):
        check_notes_members(archive.namelist(), label)
        headers: dict[str, list[str]] = {}
        for member, columns in NOTES_OTHER_COLUMNS.items():
            _, _, raw, header = _table(archive, member, columns, label)
            raw.close()
            headers[member] = header
        in_quarter = {a: listing for a, listing in fsds.items() if listing.quarter == quarter}
        kept, _, dropped, headers["sub.tsv"] = read_submissions(
            archive, label, key, bound, set(), counts, layout=NOTES_LAYOUT, only=candidates, compare=in_quarter)
        overlap = {a: (in_quarter[a].accepted_utc.date().toordinal(), fill_slices(in_quarter[a].form,
                                                                                    in_quarter[a].filed))
                   for a in dropped if a in in_quarter}
        candidate_slices = {name for k in kept for name in fill_slices(k.form, k.filed)}
        presented, statements_menu = notes_presentation(archive, label, {k.adsh for k in kept} | set(overlap), counts,
                                                        headers)
        equivalence = notes_equivalence(archive, label, out, quarter, overlap, presented, statements_menu,
                                        candidate_slices, counts)
        if not equivalence["within_tolerance"]:
            raise ValueError(f"{label}: the selection does not reproduce the FSDS facts of the filings both sets hold "
                             f"within tolerance ({equivalence}); the fill is refused")
        filings = {k.adsh: (k.cik, k.accepted_utc.date().toordinal()) for k in kept}
        rows, headers["num.tsv"] = write_facts(archive, label, key, filings, dropped, out, counts, bucket_rows,
                                               skipped, layout=NOTES_LAYOUT, presented=presented)
    return NotesFill(kept, counts, sha, rows, headers, equivalence)


def _reference_rows(path: Path) -> tuple[list[Any], list[Any]]:
    """Accession numbers and acceptance times from one submissions JSON file: a main file nests the arrays under
    ``filings.recent``, an overflow page holds them at the top level."""
    payload = json.loads(path.read_bytes())
    if isinstance(payload, dict) and isinstance(payload.get("filings"), dict):
        payload = payload["filings"].get("recent")
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} holds no filing arrays")
    accessions, stamps = payload.get("accessionNumber"), payload.get("acceptanceDateTime")
    if not isinstance(accessions, list) or not isinstance(stamps, list) or len(accessions) != len(stamps):
        raise ValueError(f"{path.name}: accessionNumber and acceptanceDateTime must be lists of one length")
    return accessions, stamps


def reference_times(references: list[Path], wanted: set[str], end: datetime) -> tuple[dict[str, datetime], dict[str, Any]]:
    """The acceptance instant (UTC) of every wanted accession found in submissions JSON stores (each a directory holding
    ``submissions/``, the earnings fetch layout). Rows at or after ``end`` are dropped before matching (no later
    instant is ever kept); two stores that disagree give the later instant, and are counted."""
    found: dict[str, datetime] = {}
    summary: dict[str, Any] = dict(references=[], reference_disagreements=0, reference_times_malformed=0)
    for reference in references:
        directory = reference.resolve() / "submissions"
        if not directory.is_dir():
            raise ValueError(f"time reference {reference} holds no submissions/ directory")
        files = sorted(directory.iterdir())
        strange = [p.name for p in files if not p.is_file() or not REFERENCE_FILE.fullmatch(p.name)]
        if strange:
            raise ValueError(f"unexpected entry in {directory}: {strange[0]}")
        later_rows = False
        for path in files:
            accessions, stamps = _reference_rows(path)
            for accession, stamp in zip(accessions, stamps):
                match = REFERENCE_TEXT.fullmatch(str(stamp))
                if match is None:
                    if accession in wanted:
                        summary["reference_times_malformed"] += 1
                    continue
                instant = datetime.fromisoformat(match.group(1)).replace(tzinfo=UTC)
                if instant >= end:
                    later_rows = True
                    continue
                if accession in wanted:
                    known = found.get(accession)
                    if known is not None and known != instant:
                        summary["reference_disagreements"] += 1
                    found[accession] = instant if known is None else max(known, instant)
        summary["references"].append(dict(path=str(reference), files=len(files), bounded=not later_rows))
    return found, summary


def reference_offset(accepted_text: str, reference: datetime) -> float:
    """Reference minus the field read as New York wall time, in seconds, before any slack (of the two readings a
    daylight-saving change allows, the one nearer the reference)."""
    match = ACCEPTED_TEXT.fullmatch(accepted_text)
    if match is None:
        raise ValueError(f"malformed accepted text: {accepted_text!r}")
    wall = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    offsets = [(reference - wall.replace(tzinfo=NEW_YORK, fold=fold).astimezone(UTC)).total_seconds() for fold in (0, 1)]
    return min(offsets, key=abs)


def classify_acceptance(accepted_text: str, reference: datetime) -> str:
    """How the field compares with the reference's UTC acceptance (see ``ACCEPTANCE_CLASSES`` in the module
    docstring): measured as the reference minus the New York reading of the field, before any slack. Only
    ``reference_later_beyond_slack`` means a stored instant would be early."""
    match = ACCEPTED_TEXT.fullmatch(accepted_text)
    if match is None:
        raise ValueError(f"malformed accepted text: {accepted_text!r}")
    wall = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    if reference > accepted_instant(wall):
        return "reference_later_beyond_slack"
    offset = reference_offset(accepted_text, reference)
    if -ROUNDING_SECONDS <= offset < ROUNDING_SECONDS:
        return "matches_minute_rounding"
    if offset >= ROUNDING_SECONDS:
        return "reference_later_within_slack"
    if abs((wall.replace(tzinfo=UTC) - reference).total_seconds()) < ACCEPTED_SLACK_SECONDS:
        return "reads_utc"
    return "reference_earlier"


def quarter_status(classes: Counter[str]) -> str:
    compared = sum(classes.values())
    if compared < MIN_COMPARISONS_PER_QUARTER:
        return "unchecked"
    if (classes["matches_minute_rounding"] / compared < ACCEPTANCE_CONFIRM_SHARE
            or classes["reference_later_beyond_slack"] / compared > MAX_EARLIER_SHARE):
        return "refuted"
    return "confirmed"


def acceptance_check(frame: pd.DataFrame, found: dict[str, datetime],
                     quarters_built: Iterable[str] = ()) -> tuple[dict[str, Any], dict[str, str]]:
    """Per source quarter (every built quarter, one without filings included), the classes of the compared filings and
    the quarter's status, and the store's status; with the class of every compared accession. ``frame`` holds
    ``adsh``, ``accepted_text``, ``source_file`` and optionally ``form``."""
    names = set(frame.source_file.str.removesuffix(".zip")) | set(quarters_built)
    per: dict[str, Counter[str]] = {q: Counter() for q in sorted(names)}
    spans: dict[str, list[float]] = {}
    margins: dict[str, float] = {}
    classes: dict[str, str] = {}
    forms = frame.form if "form" in frame else pd.Series([""] * len(frame), index=frame.index)
    by_form: dict[str, Counter[str]] = {}
    for adsh, text, source, form in zip(frame.adsh, frame.accepted_text, frame.source_file, forms):
        tally = by_form.setdefault(str(form), Counter())
        tally["filings"] += 1
        reference = found.get(adsh)
        if reference is None:
            continue
        tally["compared"] += 1
        kind = classify_acceptance(text, reference)
        classes[adsh] = kind
        quarter = source.removesuffix(".zip")
        per[quarter][kind] += 1
        offset = reference_offset(text, reference)
        span = spans.setdefault(quarter, [offset, offset])
        span[0], span[1] = min(span[0], offset), max(span[1], offset)
        wall = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
        margin = (reference - accepted_instant(wall)).total_seconds()  # before any correction; at most -31 s if safe
        margins[quarter] = max(margins.get(quarter, margin), margin)
    quarters = {q: dict(status=quarter_status(c), compared=sum(c.values()),
                        classes={k: c[k] for k in ACCEPTANCE_CLASSES},
                        reference_minus_reading_seconds=[int(v) for v in spans[q]] if q in spans else None,
                        largest_reference_minus_stored_seconds=int(margins[q]) if q in margins else None)
                for q, c in per.items()}
    statuses = {entry["status"] for entry in quarters.values()}
    status = ("refuted" if "refuted" in statuses else "confirmed" if statuses == {"confirmed"} else "unchecked")
    return dict(status=status, quarters=quarters, compared=sum(q["compared"] for q in quarters.values()),
                by_form={f: dict(sorted(c.items())) for f, c in sorted(by_form.items())}), classes


def store_hash(definition_sha: str, outputs: dict[str, dict[str, Any]], quarantined: dict[str, Any],
               check: dict[str, Any], format_check: bool) -> str:
    """What a trial pins: the rules, every stored file's hash, the quarantine, the acceptance check's result and whether
    this is a format-check build (not build times, code hashes or paths, so a rebuild of the same inputs by the same
    rules keeps it)."""
    payload = dict(definition=definition_sha, files={k: v["sha256"] for k, v in sorted(outputs.items())},
                   quarantined={k: quarantined[k] for k in sorted(quarantined, key=int)},
                   acceptance=dict(status=check.get("status"), quarters=check.get("quarters")),
                   format_check=format_check)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _previous_manifest(out: Path) -> dict[str, Any]:
    """The last build's manifest, refused when its own ``store_sha256`` does not verify (it was edited)."""
    path = out / MANIFEST_FILE
    if not path.is_file():
        return {}
    manifest: dict[str, Any] = json.loads(path.read_text())
    if manifest.get("schema") == MANIFEST_SCHEMA and manifest.get("store_sha256") != store_hash(
            manifest["definition_sha256"], manifest["outputs"], manifest.get("quarantined") or {},
            manifest["acceptance_check"], bool(manifest.get("format_check"))):
        raise ValueError(f"{path} was edited (its store_sha256 does not verify); move it aside to rebuild, which loses "
                         "the changed-source check against it")
    return manifest


def _differs(first: Listing, second: Listing) -> list[str]:
    names = ("cik", "form", "filed", "period", "fy", "fp")
    return [n for n, a, b in zip(names, first.compared(), second.compared()) if a != b] + (
        ["accepted"] if first.accepted_text != second.accepted_text else [])


def build(root: Path, *, bound: str = DEFAULT_UPPER_BOUND, first_quarter: str = DEFAULT_FIRST_QUARTER,
          time_references: list[Path] | None = None, accept_changed_sources: bool = False, format_check: bool = False,
          only_quarters: Iterable[str] = (), bucket_rows: int = DEFAULT_BUCKET_ROWS) -> dict[str, Any]:
    """Build ``store/`` from the planned zips on disk; no network. Holds the store lock and the raw store's fetch lock.
    Every quarter of the window must be on disk with its receipt unless ``format_check`` (the store is then marked
    and never read by a trial); a format check may also be limited to ``only_quarters``, to diagnose one zip cheaply. A
    zip whose hash differs from the one the last build read stops the build before anything is written, unless
    ``accept_changed_sources`` (recorded)."""
    bound = check_upper_bound(bound, first_quarter)
    if bucket_rows < 1:
        raise ValueError("bucket_rows must be positive")
    references = list(time_references or [])
    root = trial.outside_every_checkout(root)
    raw, out = root / RAW_DIR, root / (FORMAT_CHECK_DIR if format_check else STORE_DIR)
    quarters = window_quarters(first_quarter, bound)
    end = bound_end(bound)
    with _lock(root / LOCK_FILE, "build or audit"), _lock(raw / FETCH_LOCK, "fetch or build"):
        receipts = read_receipts(raw / RECEIVED_FILE)
        only = {str(q) for q in only_quarters}
        if only and not format_check:
            raise ValueError("only_quarters is for a format check: build with --format-check")
        if sorted(only - set(quarters)):
            raise ValueError(f"only_quarters outside the window: {sorted(only - set(quarters))}")
        present = [q for q in quarters if (raw / "fsds" / f"{q}.zip").is_file() and (not only or q in only)]
        missing = [q for q in quarters if q not in present]
        if missing and not format_check:
            raise ValueError(f"{len(missing)} quarter zip(s) of the window are not on disk (e.g. {missing[0]}); run fetch "
                             "first, or build with --format-check (never readable by a trial)")
        if not present:
            raise ValueError("no quarter zip of the window is on disk")
        without_index = [q for q in present if not (raw / index_name(q)).is_file()]
        if without_index and not format_check:
            raise ValueError(f"xbrl.idx is not on disk for {len(without_index)} quarter(s) (e.g. {without_index[0]}); a "
                             "full build compares every quarter with its index: run fetch first")
        previous = _previous_manifest(out)
        if previous and bool(previous.get("format_check")) != format_check:
            raise ValueError(f"{out} holds a {'format-check' if previous.get('format_check') else 'full'} manifest; this "
                             "build would replace it with the other kind: refused")
        seen: set[str] = set()
        listed: set[str] = set()
        kept: list[Listing] = []
        relisted: list[Listing] = []
        per_zip: dict[str, dict[str, int]] = {}
        sources: list[dict[str, Any]] = []
        outputs: dict[str, dict[str, Any]] = {}
        headers: dict[str, dict[str, list[str]]] = {}
        skipped: list[dict[str, Any]] = []
        for quarter in present:
            name = f"fsds/{quarter}.zip"
            result = read_zip(raw / name, receipts.get(name), quarter, bound, seen, out, bucket_rows,
                              previous_sha=(previous.get("sources") or {}).get(name),
                              accept_changed=accept_changed_sources, skipped=skipped)
            seen.update(k.adsh for k in result.kept)
            listed |= result.listed
            kept.extend(result.kept)
            relisted.extend(result.relisted)
            per_zip[quarter] = dict(sorted(result.counts.items()))
            headers[quarter] = result.headers
            sources.append(dict(file=name, sha256=result.sha256, bytes=int(receipts[name]["bytes"]),
                                last_modified=receipts[name].get("last_modified", ""),
                                received_at_utc=receipts[name].get("received_at_utc", "")))
            for bucket, rows in result.rows.items():
                target = bucket_name(quarter, bucket)
                outputs[target] = dict(sha256=digest(out / target), rows=rows, source_file=f"{quarter}.zip",
                                       source_sha256=result.sha256)
            LOGGER.info("SEC_FUNDAMENTALS_BUILT_QUARTER", extra=dict(quarter=quarter, facts=sum(result.rows.values()),
                                                                      filings=len(result.kept)))
        indexed = [q for q in present if q not in without_index]
        coverage, missing_rows = index_against_store(raw, receipts, indexed, listed)
        supplements: dict[str, dict[str, Any]] = {}
        filled_by: dict[str, str] = {}
        fsds_listings = {k.adsh: k for k in kept}
        for key, supplement in SUPPLEMENTS.items():
            name = str(supplement["name"])
            if supplement["quarter"] not in indexed or not (raw / name).is_file():
                continue
            fill_candidates = {r["accession"] for r in missing_rows if r["index_quarter"] == supplement["quarter"]}
            fill = read_notes(raw / name, receipts.get(name), key, supplement, bound, fill_candidates, fsds_listings, out,
                              bucket_rows, skipped, previous_sha=(previous.get("sources") or {}).get(name),
                              accept_changed=accept_changed_sources)
            kept.extend(fill.kept)
            filled_by.update({k.adsh: key for k in fill.kept})
            per_zip[key] = dict(sorted(fill.counts.items()))
            headers[key] = fill.headers
            sources.append(dict(file=name, sha256=fill.sha256, bytes=int(receipts[name]["bytes"]),
                                last_modified=receipts[name].get("last_modified", ""),
                                received_at_utc=receipts[name].get("received_at_utc", "")))
            for bucket, rows in fill.rows.items():
                target = bucket_name(key, bucket)
                outputs[target] = dict(sha256=digest(out / target), rows=rows, source_file=f"{key}.zip",
                                       source_sha256=fill.sha256)
            supplements[key] = dict(quarter=supplement["quarter"], file=name, sha256=fill.sha256,
                                    candidates=len(fill_candidates), filings_filled=len(fill.kept),
                                    facts_filled=sum(fill.rows.values()), equivalence=fill.equivalence,
                                    overlap_fields_differing={k.removeprefix("overlap_fields_differing_"): v
                                                              for k, v in fill.counts.items()
                                                              if k.startswith("overlap_fields_differing_")})
            LOGGER.info("SEC_FUNDAMENTALS_FILLED", extra=dict(supplement=key, filings=len(fill.kept),
                                                              facts=sum(fill.rows.values())))
        coverage_filled = (index_against_store(raw, receipts, indexed, listed | set(filled_by))[0] if filled_by
                           else coverage)
        changed = [s["file"] for s in sources if (previous.get("sources") or {}).get(s["file"], s["sha256"]) != s["sha256"]]
        side = root / AUDIT_DIR / ("skipped_facts-format-check.parquet" if format_check else "skipped_facts.parquet")
        side.parent.mkdir(parents=True, exist_ok=True)
        partial = side.with_name(f".{side.name}.partial")
        pq.write_table(pa.Table.from_pylist(skipped, schema=SKIPPED_FACTS_SCHEMA), partial, compression="zstd")
        os.replace(partial, side)
        flagged = [q for q, forms in coverage.items()
                   if any(v["share"] is not None and v["share"] < COVERAGE_FLOOR for v in forms.values())]
        unknown_gaps = [q for q in flagged if q not in KNOWN_GAPS]
        if unknown_gaps and not format_check:
            raise ValueError(f"quarter(s) {unknown_gaps} cover less than {COVERAGE_FLOOR:.0%} of their 10-K or 10-Q "
                             "index entries and are not known gaps: investigate, then record them in KNOWN_GAPS")
        if unknown_gaps:
            LOGGER.warning("SEC_FUNDAMENTALS_UNKNOWN_GAP", extra=dict(quarters=",".join(unknown_gaps)))
        worse = []  # a filled gap is held to its floors on the filled coverage, an unfilled one to its own floors
        for q in (q for q in coverage if q in KNOWN_GAPS):
            filled = KNOWN_GAPS[q].get("supplement") in supplements
            measured = coverage_filled[q] if filled else coverage[q]
            floors = KNOWN_GAPS[q].get("minimum_share_filled" if filled else "minimum_share", {})
            worse += [(q, form, v["share"], floor) for form, floor in floors.items()
                      if (v := measured.get(form, {})).get("share") is not None and v["share"] < floor]
        if worse and not format_check:
            raise ValueError(f"known gap(s) got worse than their recorded floor (quarter, form, share, floor): {worse}; "
                             "find out why before updating KNOWN_GAPS")
        if worse:
            LOGGER.warning("SEC_FUNDAMENTALS_KNOWN_GAP_WORSE", extra=dict(gaps=len(worse)))
        by_adsh = {k.adsh: k for k in kept}
        basis = dict.fromkeys(by_adsh, "fsds_unchecked")
        evidence: dict[str, tuple[str, datetime]] = {}
        conflicts = []
        for listing in relisted:
            first = by_adsh.get(listing.adsh)
            if first is None:
                continue
            fields = _differs(first, listing)
            if not fields:
                continue
            conflicts.append(dict(adsh=listing.adsh, quarters=[first.quarter, listing.quarter], fields=fields))
            if "accepted" in fields and listing.accepted_utc > first.accepted_utc:
                first.accepted_utc = listing.accepted_utc
                basis[first.adsh] = "later_listing"
            if set(fields) - {"accepted"}:  # the evidence is the later zip: never used before it was posted
                when = max(first.public_utc, listing.public_utc, zip_public_instant(listing.quarter))
                for company in {first.cik, listing.cik}:
                    _note(evidence, str(company), f"accession {listing.adsh} is listed differently in {first.quarter} and "
                                              f"{listing.quarter} ({', '.join(fields)})", when)
        if conflicts:
            LOGGER.warning("SEC_FUNDAMENTALS_LISTING_CONFLICTS", extra=dict(conflicts=len(conflicts)))
        frame = pd.DataFrame(dict(adsh=[k.adsh for k in kept], accepted_text=[k.accepted_text for k in kept],
                                  form=[k.form for k in kept],
                                  source_file=[f"{k.quarter}.zip" for k in kept]))
        found, reference_summary = reference_times(references, set(by_adsh), end)
        check, classes = acceptance_check(frame, found, present + list(supplements))
        check.update(reference_summary)
        for adsh, kind in classes.items():
            listing = by_adsh[adsh]
            if found[adsh] > listing.accepted_utc:
                listing.accepted_utc = found[adsh]
                basis[adsh] = "reference"
            elif basis[adsh] == "fsds_unchecked":
                basis[adsh] = "fsds_checked"
        early = [adsh for adsh in classes if by_adsh[adsh].accepted_utc < found[adsh]]
        if early:  # cannot happen after the correction above; checked because the reader relies on it
            raise ValueError(f"{len(early)} compared filing(s) would keep a stored acceptance before the reference")
        check["stored_never_before_reference"] = True
        counts: Counter[str] = Counter()
        readable: list[Listing] = []
        for listing in kept:
            listing.public_utc = filing_public_instant(listing.accepted_utc, listing.filed)
            if listing.public_utc > end:
                counts["submissions_after_bound_after_correction"] += 1
                continue
            if classes.get(listing.adsh) == "reference_later_beyond_slack":
                _note(evidence, str(listing.cik), f"accession {listing.adsh}: accepted {listing.accepted_text!r} read "
                                                  "as New York time precedes the reference acceptance",
                      listing.public_utc)
            readable.append(listing)
        active = read_quarantine(root)
        candidates = {cik: dict(reason=reason, effective_from_utc=when.strftime(STAMP))
                      for cik, (reason, when) in sorted(evidence.items(), key=lambda item: int(item[0]))}
        record = not format_check and check["status"] != "refuted"
        for cik, entry in candidates.items() if record else ():
            if cik not in active or entry["effective_from_utc"] < active[cik]["effective_from_utc"]:
                append_quarantine(root, dict(action="add", cik=cik, **entry))
        quarantined = read_quarantine(root)
        if quarantined:
            LOGGER.warning("SEC_FUNDAMENTALS_QUARANTINED", extra=dict(companies=len(quarantined)))
        if check["status"] != "confirmed":
            LOGGER.warning("SEC_FUNDAMENTALS_ACCEPTANCE_NOT_CONFIRMED", extra=dict(status=check["status"],
                                                                                   compared=check["compared"]))
        zip_sha = {Path(s["file"]).stem: s["sha256"] for s in sources}
        table = pa.table(dict(
            cik=[r.cik for r in readable], adsh=[r.adsh for r in readable], form=[r.form for r in readable],
            accepted_text=[r.accepted_text for r in readable], accepted_utc=[r.accepted_utc for r in readable],
            accepted_basis=[basis[r.adsh] for r in readable], public_utc=[r.public_utc for r in readable],
            filed=[r.filed for r in readable], period=[r.period for r in readable], fy=[r.fy for r in readable],
            fp=[r.fp for r in readable], source_file=[f"{r.quarter}.zip" for r in readable],
            source_sha256=[zip_sha[r.quarter] for r in readable],
            source_line=[r.line for r in readable],
            source_kind=[r.quarter if r.quarter in SUPPLEMENTS else "fsds" for r in readable]), schema=SUBMISSION_SCHEMA)
        table = table.sort_by([("accepted_utc", "ascending"), ("adsh", "ascending")])
        out.mkdir(parents=True, exist_ok=True)
        partial = out / f".{SUBMISSIONS_FILE}.partial"
        pq.write_table(table, partial, compression="zstd")
        os.replace(partial, out / SUBMISSIONS_FILE)
        outputs[SUBMISSIONS_FILE] = dict(sha256=digest(out / SUBMISSIONS_FILE), rows=table.num_rows)
        for row in missing_rows:
            row["filled_by"] = filled_by.get(row["accession"], "")
        missing_table = pa.Table.from_pylist(missing_rows, schema=INDEX_MISSING_SCHEMA).sort_by(
            [("cik", "ascending"), ("filed", "ascending"), ("accession", "ascending")])
        partial = out / f".{INDEX_MISSING_FILE}.partial"
        pq.write_table(missing_table, partial, compression="zstd")
        os.replace(partial, out / INDEX_MISSING_FILE)
        outputs[INDEX_MISSING_FILE] = dict(sha256=digest(out / INDEX_MISSING_FILE), rows=missing_table.num_rows)
        definition_sha = definition_hash(bound, first_quarter)
        totals = sum((Counter(c) for c in per_zip.values()), Counter()) + counts
        manifest = dict(
            schema=MANIFEST_SCHEMA, parser_version=PARSER_VERSION, definition=definition(bound, first_quarter),
            definition_sha256=definition_sha, upper_bound=bound, first_quarter=first_quarter, network_used=False,
            format_check=format_check, quarters_built=present, quarters_missing=missing,
            built_at_utc=datetime.now(UTC).strftime(STAMP), code_sha256=code_hashes(), pyarrow_version=pa.__version__,
            bucket_rows=bucket_rows, sources={s["file"]: s["sha256"] for s in sources}, source_details=sources,
            sources_changed=changed, accept_changed_sources=accept_changed_sources, headers_seen=headers,
            index_coverage=coverage, quarters_below_coverage_floor=flagged, quarters_without_xbrl_index=without_index,
            skipped_facts_file=str(side.relative_to(root)), skipped_facts_rows=len(skipped),
            known_gaps={q: dict(KNOWN_GAPS[q], measured=coverage.get(q), filled=dict(
                supplement=KNOWN_GAPS[q]["supplement"], measured=coverage_filled.get(q),
                remaining_missing=sum(1 for r in missing_rows if r["index_quarter"] == q and not r["filled_by"]
                                      and r["form"] in COVERAGE_FORMS),
                remaining_missing_all_forms=sum(1 for r in missing_rows if r["index_quarter"] == q
                                                and not r["filled_by"]))
                if KNOWN_GAPS[q].get("supplement") in supplements else None) for q in present if q in KNOWN_GAPS},
            supplements_applied=supplements, index_coverage_filled=coverage_filled if supplements else None,
            outputs=outputs, store_sha256=store_hash(definition_sha, outputs, quarantined, check, format_check),
            quarantined=quarantined, quarantine_not_recorded={} if record else candidates, conflicts=conflicts,
            acceptance_check=check,
            accepted_basis=dict(Counter(basis[r.adsh] for r in readable)), companies=len({r.cik for r in readable}),
            counts=per_zip, totals=dict(sorted(totals.items())))
        write_json(out / MANIFEST_FILE, manifest)
    return manifest


def _note(evidence: dict[str, tuple[str, datetime]], cik: str, reason: str, when: datetime) -> None:
    """Quarantine evidence for a company: the earliest instant wins."""
    if cik not in evidence or when < evidence[cik][1]:
        evidence[cik] = (reason, when)


# --- read -----------------------------------------------------------------------------------------------------------

def _directory(root: Path, format_check: bool) -> Path:
    return root.resolve() / (FORMAT_CHECK_DIR if format_check else STORE_DIR)


def read_manifest(root: Path, *, format_check: bool = False) -> tuple[dict[str, Any], str]:
    """The manifest of ``store/`` (or, with ``format_check``, of the separate format-check directory, which only
    ``audit`` reads) and the SHA-256 of its bytes, refused unless it is of the kind asked, its bound passes
    ``check_upper_bound``, its schema, parser version, definition (with the rule fingerprint) and code hash are those of
    the running code (else: rerun build), and its own ``store_sha256`` verifies."""
    path = _directory(root, format_check) / MANIFEST_FILE
    if not path.is_file() and not format_check and (_directory(root, True) / MANIFEST_FILE).is_file():
        raise ValueError("this root holds only a format-check build of part of the window; it is never read by a trial")
    data = path.read_bytes()
    manifest: dict[str, Any] = json.loads(data)
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("parser_version") != PARSER_VERSION:
        raise ValueError(f"the store manifest is not a {MANIFEST_SCHEMA} / {PARSER_VERSION} manifest; rerun build")
    if bool(manifest.get("format_check")) != format_check:
        raise ValueError("this store is a format-check build of part of the window; it is never read by a trial"
                         if manifest.get("format_check") else "a full store's manifest sits in the format-check place")
    first = str(manifest.get("first_quarter"))
    bound = check_upper_bound(str(manifest.get("upper_bound")), first)
    if manifest.get("definition_sha256") != definition_hash(bound, first) or manifest.get("definition") != definition(
            bound, first):
        raise ValueError("the store was built under another definition (or an imported rule now behaves differently); "
                         "rerun build")
    stale = sorted(n for n, sha in code_hashes().items() if (manifest.get("code_sha256") or {}).get(n) != sha)
    if stale:
        raise ValueError(f"the store was built by other code ({', '.join(stale)} differ); rerun build")
    if manifest.get("store_sha256") != store_hash(manifest["definition_sha256"], manifest["outputs"],
                                                  manifest.get("quarantined") or {}, manifest["acceptance_check"],
                                                  bool(manifest.get("format_check"))):
        raise ValueError("the manifest's store_sha256 does not match its own contents; rerun build")
    return manifest, hashlib.sha256(data).hexdigest()


def _verified(root: Path, manifest: dict[str, Any], name: str) -> bytes:
    """A stored file's bytes, read once and refused unless their hash is the manifest's."""
    data = (_directory(root, bool(manifest.get("format_check"))) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["outputs"][name]["sha256"]:
        raise ValueError(f"{name} is not the file the build wrote (sha256 differs); rerun build")
    return data


@dataclass(frozen=True)
class FundamentalsRead:
    """What a cut returns: one row per fact key known at the cut, the coverage of every requested company, and the
    hashes a trial pins."""

    facts: pd.DataFrame
    # cik, status (COVERAGE_STATUSES), filings_visible, index_filings_missing (xbrl.idx entries of MISSING_INDEX_FORMS
    # filed by the cut that are in no zip), latest_may_be_stale (one of them is newer than the latest visible filing)
    coverage: pd.DataFrame
    as_of_utc: datetime
    history_complete_from_utc: datetime
    store_sha256: str
    manifest_sha256: str
    definition_sha256: str
    acceptance_check: str
    unchecked_quarters_accepted: tuple[str, ...]
    supplements_included: tuple[str, ...]  # filled data read (SUPPLEMENTS); every fact row names its source too
    known_gaps: tuple[dict[str, Any], ...]  # the acknowledged gaps whose effect has begun by the cut
    files_read: dict[str, str]


def _side(frame: pd.DataFrame, edge: str, prefix: str) -> pd.DataFrame:
    """Per fact key, the earliest (``first``) or latest (``last``) row by (acceptance, accession), all fields from that
    one row; ``ambiguous`` (no value) when the filings at that acceptance instant disagree, ``tied_filings`` when more
    than one filing shares it."""
    chosen = frame.drop_duplicates(FACT_KEY, keep=edge).set_index(FACT_KEY)
    bound = frame.groupby(FACT_KEY, sort=False).accepted_utc.transform("min" if edge == "first" else "max")
    stats = frame[frame.accepted_utc == bound].groupby(FACT_KEY, sort=False).agg(
        values=("value_text", "nunique"), filings=("adsh", "nunique"))
    chosen = chosen.join(stats)
    ambiguous = chosen["values"] > 1
    result = pd.DataFrame(dict(
        value=pd.to_numeric(chosen.value_text).where(~ambiguous),
        value_exact=[None if a else Decimal(v) for a, v in zip(ambiguous, chosen.value_text)],
        ambiguous=ambiguous, tied_filings=chosen.filings > 1, adsh=chosen.adsh, form=chosen.form,
        version=chosen.version, accepted_utc=chosen.accepted_utc, public_utc=chosen.public_utc,
        accepted_basis=chosen.accepted_basis, fy=chosen.fy, fp=chosen.fp, period=chosen.period,
        source=chosen.source_kind), index=chosen.index)
    return result.add_prefix(f"{prefix}_")


class FundamentalsReader:
    """The store read once for some companies and tags: the manifest checked, then the requested companies' CIK
    buckets of every built quarter read once each (whatever the companies' filings: which files are read reveals
    nothing about when a company files) and checked against the manifest, keeping only the requested tags and the used
    columns. ``as_of`` then answers any number of cuts from memory; memory is proportional to the facts kept.

    Only ``as_of`` results are point in time. The object's private attributes hold the whole window, filings and
    quarantines after any cut included; its public attributes (``ciks``, ``tags``, ``files_read`` and the hashes, bound
    and definition) do not depend on any cut.

    Custom (company-defined) tags are left out unless ``include_custom``. A refuted acceptance reading in any quarter is
    always refused; a quarter whose reading was not checked (too few comparisons) is refused unless the caller names it
    in ``accept_unchecked_quarters`` (the result says which were accepted). The decision is taken here, once, for the
    whole window, so it never depends on the cut."""

    def __init__(self, root: Path, *, ciks: Iterable[str | int], tags: Iterable[str], include_custom: bool = False,
                 accept_unchecked_quarters: Iterable[str] = (), acknowledge_known_gaps: Iterable[str] = (),
                 include_supplements: Iterable[str] = (), expected_store_sha256: str | None = None):
        self.ciks = sorted({str(int(str(c))) for c in ciks}, key=int)
        self.tags = sorted({str(t) for t in tags})
        if not self.ciks or not self.tags:
            raise ValueError("name the companies (ciks) and the tags: the store is read for them only")
        manifest, self.manifest_sha256 = read_manifest(root)
        if expected_store_sha256 is not None and manifest["store_sha256"] != expected_store_sha256:
            raise ValueError(f"the store is not the pinned one ({manifest['store_sha256']} != {expected_store_sha256})")
        self.store_sha256 = str(manifest["store_sha256"])
        self.definition_sha256 = str(manifest["definition_sha256"])
        self.definition: dict[str, Any] = json.loads(json.dumps(manifest["definition"]))
        self.upper_bound, self.first_quarter = str(manifest["upper_bound"]), str(manifest["first_quarter"])
        applied = dict(manifest.get("supplements_applied") or {})
        included = {str(k) for k in include_supplements}
        if sorted(included - set(applied)):
            raise ValueError(f"include_supplements names supplements this store does not hold: "
                             f"{sorted(included - set(applied))} (it holds {sorted(applied)})")
        self.supplements_included = tuple(sorted(included))
        quarters = {q: str(entry["status"]) for q, entry in manifest["acceptance_check"]["quarters"].items()
                    if q not in applied or q in included}  # a supplement left out is not read, so not judged
        refuted = sorted(q for q, status in quarters.items() if status == "refuted")
        if refuted:
            raise ValueError(f"the acceptance-time reading of this store is refuted in {refuted}; it is never read")
        accepted = {str(q) for q in accept_unchecked_quarters}
        if sorted(accepted - set(quarters)):
            raise ValueError(f"accept_unchecked_quarters names quarters this store does not hold: "
                             f"{sorted(accepted - set(quarters))}")
        defined = manifest["definition"]["known_gaps"]
        fills = {q: (entry or {}).get("filled") for q, entry in (manifest.get("known_gaps") or {}).items()}
        # A gap stops applying to this reader only when its fill is included and nothing of it remains missing.
        gaps = {q: record for q, record in defined.items()
                if not (fills.get(q) and fills[q]["supplement"] in included and fills[q]["remaining_missing"] == 0)}
        acknowledged = {str(q) for q in acknowledge_known_gaps}
        if sorted(acknowledged - set(gaps)) or sorted(set(gaps) - acknowledged):
            fillable = sorted({str(fills[q]["supplement"]) for q in gaps if fills.get(q)} - included)
            raise ValueError(f"this store has known gaps {sorted(gaps)} for this reader (see KNOWN_GAPS: what is missing "
                             f"and how it affects later values). Either name each in acknowledge_known_gaps to read "
                             f"without what is missing, and only those (given {sorted(acknowledged)})"
                             + (f", or include the fill with include_supplements={fillable}" if fillable else "")
                             + "; the choice is the trial's and is shown in every result")
        self.known_gaps_acknowledged = tuple(sorted(acknowledged))
        # The record only: quarter, forms, dates and prose, and the fill if this reader includes it. The measured
        # whole-quarter counts stay in the manifest and the audit, because at a cut inside the quarter they would count
        # filings made after it.
        self._gaps = tuple(dict(quarter=q, **{k: v for k, v in gaps[q].items()
                                              if k in ("forms", "affected_from", "missing", "effect")},
                                **({"filled_by": gaps[q]["supplement"]} if gaps[q].get("supplement") in included
                                   else {}))
                           for q in sorted(gaps))
        unchecked = sorted(q for q, status in quarters.items() if status == "unchecked")
        if sorted(set(unchecked) - accepted):
            raise ValueError(f"the acceptance-time reading of quarters {sorted(set(unchecked) - accepted)} was not "
                             "checked (too few comparisons with --time-reference stores); name them in "
                             "accept_unchecked_quarters to read them anyway")
        self.unchecked_quarters_accepted = tuple(unchecked)
        self._acceptance = str(manifest["acceptance_check"]["status"])
        self._quarantined: dict[str, dict[str, Any]] = dict(manifest.get("quarantined") or {})
        numbers = [int(c) for c in self.ciks]
        files_read = {SUBMISSIONS_FILE: manifest["outputs"][SUBMISSIONS_FILE]["sha256"]}
        submissions = pq.read_table(pa.BufferReader(_verified(root, manifest, SUBMISSIONS_FILE)),
                                    filters=[("cik", "in", numbers)]).to_pandas()
        submissions = submissions[submissions.source_kind.isin({"fsds"} | included)]
        self._submissions = submissions.assign(cik=submissions.cik.astype(str))
        filters = [("cik", "in", numbers), ("tag", "in", self.tags)]
        if not include_custom:
            filters.append(("taxonomy", "!=", CUSTOM_TAXONOMY))
        tables = []
        buckets = sorted({n % FACT_BUCKETS for n in numbers})
        for quarter in list(manifest["quarters_built"]) + sorted(included):
            for bucket in buckets:
                name = bucket_name(quarter, bucket)
                table = pq.read_table(pa.BufferReader(_verified(root, manifest, name)), columns=READ_COLUMNS,
                                      filters=filters)
                files_read[name] = manifest["outputs"][name]["sha256"]
                tables.append(table.set_column(table.schema.get_field_index("value"), "value_text",
                                               table.column("value").cast(pa.string())))
        index = pq.read_table(pa.BufferReader(_verified(root, manifest, INDEX_MISSING_FILE)),
                              filters=[("cik", "in", numbers)], columns=["cik", "filed", "filled_by"]).to_pandas()
        index = index[~index.filled_by.isin(included)]  # an entry filled by an included supplement is not missing
        files_read[INDEX_MISSING_FILE] = manifest["outputs"][INDEX_MISSING_FILE]["sha256"]
        visible_from = [_new_york_midnight(day + timedelta(days=1)) for day in index.filed]
        self._index_missing = pd.DataFrame(dict(cik=index.cik.astype(str), visible_from=pd.to_datetime(
            visible_from, utc=True) if visible_from else pd.Series([], dtype="datetime64[ns, UTC]")))
        self._files_read = files_read
        schema = pa.schema([f if f.name != "value" else pa.field("value_text", pa.string())
                            for f in FACT_SCHEMA if f.name in READ_COLUMNS])
        facts = pa.concat_tables(tables) if tables else schema.empty_table()
        frame = facts.to_pandas()
        frame = frame.assign(cik=frame.cik.astype(str)).merge(
            self._submissions[["cik"] + FILING_FIELDS], on=["cik", "adsh"], how="inner")
        self._facts = frame.sort_values(FACT_KEY + ["accepted_utc", "adsh"], kind="stable").reset_index(drop=True)

    @property
    def files_read(self) -> dict[str, str]:
        """Every stored file read and its hash: the submissions and the requested buckets of every built quarter."""
        return dict(self._files_read)

    def as_of(self, as_of: date | datetime, *, allow_uncovered: bool = False,
              allow_incomplete_history: bool = False) -> FundamentalsRead:
        """The facts known at the cut (a date is midnight New York at its start; a datetime must carry its time zone):
        per (cik, taxonomy, tag, ddate, qtrs, uom), the latest and the first-reported value among the filings public at
        or before it, with the fields of the filing that gave each and how many filings had reported the key."""
        cutoff = as_of_instant(as_of)
        complete = history_complete_from(self.first_quarter)
        if cutoff > bound_end(self.upper_bound):
            raise ValueError(f"as of {cutoff.isoformat()} is after the store's upper bound {self.upper_bound}; "
                             "filings after it were never kept, so the answer would be incomplete")
        if cutoff < window_start(self.first_quarter):
            raise ValueError(f"as of {cutoff.isoformat()} is before the store's first quarter {self.first_quarter}")
        if cutoff < complete and not allow_incomplete_history:
            raise ValueError(f"as of {cutoff.isoformat()} is within {WARM_UP_MONTHS} months of the window's start "
                             f"(complete from {complete.isoformat()}): values filed before the window are missing; pass "
                             "allow_incomplete_history=True to read anyway")
        stamp = pd.Timestamp(cutoff)
        visible = self._submissions[self._submissions.public_utc <= stamp]
        counts = visible.groupby("cik").size()
        held = {c for c, e in self._quarantined.items() if pd.Timestamp(e["effective_from_utc"]) <= stamp}
        statuses = ["quarantined" if c in held else "visible" if counts.get(c, 0) else "no_filing_visible"
                    for c in self.ciks]
        latest = visible.groupby("cik").public_utc.max()
        known = self._index_missing[self._index_missing.visible_from <= stamp]  # filed by the cut, so public then
        missing = known.groupby("cik").size()
        newest = known.groupby("cik").visible_from.max()
        coverage = pd.DataFrame(dict(
            cik=self.ciks, status=statuses, filings_visible=[int(counts.get(c, 0)) for c in self.ciks],
            index_filings_missing=[int(missing.get(c, 0)) for c in self.ciks],
            latest_may_be_stale=[bool(c in newest.index and (c not in latest.index or newest[c] > latest[c]))
                                 for c in self.ciks]))
        refused = coverage[coverage.status != "visible"]
        if len(refused) and not allow_uncovered:
            none = refused[refused.status == "no_filing_visible"].cik.tolist()
            quarantined = refused[refused.status == "quarantined"].cik.tolist()
            raise ValueError(f"{len(none)} requested company(ies) have no filing public by the cut (e.g. {none[:3]}) and "
                             f"{len(quarantined)} are quarantined by then (e.g. {quarantined[:3]}); no fact would look "
                             "like no data. Pass allow_uncovered=True to get them listed in coverage instead")
        readable = set(coverage.cik[coverage.status == "visible"])
        facts = self._facts[(self._facts.public_utc <= stamp) & self._facts.cik.isin(readable)]
        if len(facts):
            reported = facts.groupby(FACT_KEY, sort=False).adsh.nunique().rename("filings_reporting")
            result = _side(facts, "last", "latest").join(_side(facts, "first", "first")).join(reported)
            result = result.reset_index().sort_values(FACT_KEY, kind="stable").reset_index(drop=True)
        else:
            result = pd.DataFrame(columns=FACT_KEY)
        return FundamentalsRead(facts=result, coverage=coverage, as_of_utc=cutoff, history_complete_from_utc=complete,
                                store_sha256=self.store_sha256, manifest_sha256=self.manifest_sha256,
                                definition_sha256=self.definition_sha256, acceptance_check=self._acceptance,
                                unchecked_quarters_accepted=self.unchecked_quarters_accepted,
                                supplements_included=self.supplements_included,
                                known_gaps=tuple(g for g in self._gaps
                                                 if cutoff >= _new_york_midnight(date.fromisoformat(g["affected_from"]))),
                                files_read=self.files_read)


def load_fundamentals(as_of: date | datetime, *, root: Path, ciks: Iterable[str | int], tags: Iterable[str],
                      include_custom: bool = False, allow_uncovered: bool = False,
                      accept_unchecked_quarters: Iterable[str] = (), acknowledge_known_gaps: Iterable[str] = (),
                      include_supplements: Iterable[str] = (), allow_incomplete_history: bool = False,
                      expected_store_sha256: str | None = None) -> FundamentalsRead:
    """One cut: ``FundamentalsReader(...).as_of(as_of)``. For many cuts, keep one ``FundamentalsReader``."""
    reader = FundamentalsReader(root, ciks=ciks, tags=tags, include_custom=include_custom,
                                accept_unchecked_quarters=accept_unchecked_quarters,
                                acknowledge_known_gaps=acknowledge_known_gaps, include_supplements=include_supplements,
                                expected_store_sha256=expected_store_sha256)
    return reader.as_of(as_of, allow_uncovered=allow_uncovered, allow_incomplete_history=allow_incomplete_history)


# --- audit ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class IndexEntry:
    cik: str
    form: str
    filed: str
    accession: str


def parse_index(text: str, kind: str, label: str) -> Iterator[IndexEntry]:
    """The entries of an EDGAR full-index file: ``xbrl.idx`` (``|``-separated) or ``form.idx`` (fixed columns; the
    form is the text before the company-name column). The header line and the dashes under it must be present, and
    every entry, the last one included whether or not a newline follows it, must carry a CIK, an ISO filing date and a
    file name holding the same CIK and an accession (a line cut short fails that check)."""
    lines = text.splitlines()
    if kind == "xbrl_index":
        starts = [i for i, line in enumerate(lines) if line.rstrip() == XBRL_INDEX_HEADER]
    else:
        starts = [i for i, line in enumerate(lines) if FORM_INDEX_HEADER.fullmatch(line.rstrip())]
    if len(starts) != 1 or starts[0] + 1 >= len(lines) or set(lines[starts[0] + 1].strip()) != {"-"}:
        raise ValueError(f"{label}: the column header and the dashes line under it were not found once")
    company_column = lines[starts[0]].index("Company Name")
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
            if line[company_column - 1:company_column] == " ":
                form = line[:company_column].strip()
            else:  # a form type longer than its column runs to the first space after the column's end
                stop = line.find(" ", company_column - 1)
                form = line[:stop if stop >= 0 else len(line)].strip()
        match = INDEX_FILENAME.fullmatch(filename)
        if (not CIK_TEXT.fullmatch(cik) or not ISO_DAY.fullmatch(filed) or not form or match is None
                or int(match.group(1)) != int(cik)):
            raise ValueError(f"{label} line {number}: CIK {cik!r}, date {filed!r}, form {form!r} or file {filename!r} "
                             "is malformed")
        yield IndexEntry(str(int(cik)), form, filed, match.group(2))


def index_name(quarter: str) -> str:
    year, number = parse_quarter(quarter)
    return f"full-index/{year}/QTR{number}/xbrl.idx"


def index_against_store(raw: Path, receipts: dict[str, dict[str, Any]], quarters: list[str],
                        listed: set[str]) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Per quarter and ``COVERAGE_FORMS`` form, the ``xbrl.idx`` entries found in any zip; and every entry of
    ``MISSING_INDEX_FORMS`` found in none (one index file in memory at a time)."""
    coverage: dict[str, dict[str, dict[str, Any]]] = {}
    missing: list[dict[str, Any]] = []
    for quarter in quarters:
        tally = {form: [0, 0] for form in COVERAGE_FORMS}
        for entry in _index_entries(raw, index_name(quarter), receipts, "xbrl_index"):
            found = entry.accession in listed
            if entry.form in tally:
                tally[entry.form][0] += found
                tally[entry.form][1] += 1
            if entry.form in MISSING_INDEX_FORMS and not found:
                missing.append(dict(cik=int(entry.cik), form=entry.form, filed=date.fromisoformat(entry.filed),
                                    accession=entry.accession, index_quarter=quarter))
        coverage[quarter] = {form: dict(found=a, entries=b, share=round(a / b, 6) if b else None)
                             for form, (a, b) in tally.items()}
    return coverage, missing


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


AUDIT_KEY = ["cik", "taxonomy", "tag", "ddate", "qtrs", "uom"]


def cross_filing_checks(frame: pd.DataFrame, examples: dict[str, list[Any]], counts: Counter[str]) -> None:
    """Restatements (a key reported by several filings with another value), restatements by a factor near 1,000 (a
    scale correction), and jumps of more than ``SCALE_JUMP`` times between adjacent periods of the first-reported
    series; counts and a few examples. ``ddate`` and ``qtrs`` are rounded by the SEC, so 52/53-week filers inflate the
    restatement count."""
    if frame.empty:
        return
    frame = frame.assign(value=frame.value.astype(float)).sort_values(AUDIT_KEY + ["accepted_utc", "adsh"])
    grouped = frame.groupby(AUDIT_KEY, sort=False)
    first, last = grouped.first(), grouped.last()
    stats = grouped.agg(filings=("adsh", "nunique"), lowest=("value", "min"), highest=("value", "max"))
    counts["keys"] += len(stats)
    counts["keys_reported_by_several_filings"] += int((stats.filings > 1).sum())
    counts["keys_with_changed_value"] += int((stats.lowest != stats.highest).sum())
    ratio = (last.value / first.value.where(first.value != 0)).abs()
    scale = ratio[((ratio > 900) & (ratio < 1100)) | ((ratio > 1 / 1100) & (ratio < 1 / 900))]
    counts["keys_restated_by_about_1000x"] += len(scale)
    examples["restated_by_about_1000x"].extend([list(map(str, k)) for k in scale.index[:AUDIT_EXAMPLES]])
    series_key = ["cik", "taxonomy", "tag", "qtrs", "uom"]
    series = first.reset_index().sort_values(series_key + ["ddate"])
    same = series[series_key].eq(series[series_key].shift()).all(axis=1)
    previous = series.value.shift()
    jump = (series.value / previous.where(previous != 0)).abs()
    flagged = series[same & ((jump > SCALE_JUMP) | (jump < 1 / SCALE_JUMP)) & (series.value != 0)]
    counts["adjacent_period_jumps_over_900x"] += len(flagged)
    examples["adjacent_period_jumps_over_900x"].extend(
        flagged[["cik", "tag", "ddate", "qtrs", "uom"]].astype(str).values.tolist()[:AUDIT_EXAMPLES])


def audit(root: Path, *, format_check: bool = False) -> dict[str, Any]:
    """Coverage, sizes, duplicates, restatements, units and scale into ``audit/audit.json``; no network. Reads a
    format-check build too (its quarters only). A quarter whose ``xbrl.idx`` is not on disk is listed
    (``quarters_without_xbrl_index``) and left out of the coverage comparison. Memory: one index file, or one CIK bucket of one quarter, or one CIK
    bucket of the ``AUDIT_TAGS`` facts across quarters, at a time."""
    root = trial.outside_every_checkout(root)
    raw = root / RAW_DIR
    with _lock(root / LOCK_FILE, "build or audit"):
        manifest, manifest_sha = read_manifest(root, format_check=format_check)
        receipts = read_receipts(raw / RECEIVED_FILE)
        quarters = manifest["quarters_built"]
        submissions = pq.read_table(pa.BufferReader(_verified(root, manifest, SUBMISSIONS_FILE)),
                                    columns=["adsh", "form", "source_file", "accepted_utc"]).to_pandas()
        fsds_quarter = dict(zip(submissions.adsh, submissions.source_file.str.removesuffix(".zip")))
        fsds_counts = Counter(zip(submissions.source_file.str.removesuffix(".zip"), submissions.form))
        forms = set(submissions.form)
        coverage: dict[str, dict[str, dict[str, int]]] = {}
        xbrl_accessions: set[str] = set()
        form_quarters, without_index = [], []
        for quarter in quarters:
            year, number = parse_quarter(quarter)
            by_form: dict[str, Counter[str]] = {}
            files = [("xbrl_index", "xbrl.idx")]
            if not (raw / f"full-index/{year}/QTR{number}/xbrl.idx").is_file():
                without_index.append(quarter)
                files = []
            if (raw / f"full-index/{year}/QTR{number}/form.idx").is_file():
                files.append(("form_index", "form.idx"))
                form_quarters.append(quarter)
            for kind, file in files:
                for entry in _index_entries(raw, f"full-index/{year}/QTR{number}/{file}", receipts, kind):
                    if kind == "xbrl_index":
                        forms.add(entry.form)
                        xbrl_accessions.add(entry.accession)
                    if entry.form not in forms:
                        continue
                    row = by_form.setdefault(entry.form, Counter())
                    row[kind] += 1
                    row[f"{kind}_in_fsds"] += entry.accession in fsds_quarter
            for (source, form), count in fsds_counts.items():
                if source == quarter:
                    by_form.setdefault(form, Counter())["fsds"] += count
            coverage[quarter] = {form: dict(sorted(c.items())) for form, c in sorted(by_form.items())}
        fsds_all = {adsh for adsh, quarter in fsds_quarter.items() if quarter not in without_index}  # comparable ones
        totals = dict(fsds_filings=len(fsds_quarter), fsds_filings_in_quarters_with_xbrl_index=len(fsds_all),
                      fsds_in_xbrl_index=len(fsds_all & xbrl_accessions),
                      fsds_not_in_xbrl_index=len(fsds_all - xbrl_accessions), form_index_quarters=form_quarters,
                      quarters_without_xbrl_index=without_index)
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
        durations: Counter[int] = Counter()
        tag_units: dict[str, Counter[str]] = {tag: Counter() for tag in AUDIT_TAGS}
        examples: dict[str, list[Any]] = {"restated_by_about_1000x": [], "adjacent_period_jumps_over_900x": []}
        accepted = submissions[["adsh", "accepted_utc"]]
        accepted_days = pa.table(dict(adsh=pa.array(submissions.adsh, pa.string()), accepted_day=pc.cast(
            pa.array(submissions.accepted_utc, TIMESTAMP), pa.date32())))
        partitions = list(quarters) + list(manifest.get("supplements_applied") or {})  # filled facts audited alike
        for bucket in range(FACT_BUCKETS):
            core = []
            for quarter in partitions:
                table = pq.read_table(pa.BufferReader(_verified(root, manifest, bucket_name(quarter, bucket))))
                keys = ["adsh", "tag", "version", "ddate", "qtrs", "uom"]
                grouped = table.group_by(keys).aggregate([("value", "count"), ("value", "count_distinct")])
                counts["duplicate_keys_in_filing"] += pc.sum(pc.greater(grouped.column("value_count"), 1)).as_py() or 0
                counts["duplicate_keys_in_filing_differing"] += pc.sum(
                    pc.greater(grouped.column("value_count_distinct"), 1)).as_py() or 0
                for row in table.group_by(["uom"]).aggregate([("uom", "count")]).to_pylist():
                    units[str(row["uom"])] += int(row["uom_count"])
                for row in table.group_by(["qtrs"]).aggregate([("qtrs", "count")]).to_pylist():
                    durations[int(row["qtrs"])] += int(row["qtrs_count"])
                dated = table.select(["adsh", "ddate"]).join(accepted_days, "adsh", join_type="inner")
                ends = pc.cast(dated.column("ddate"), pa.int32())  # days since 1970: no year range limit
                limit = pc.add(pc.cast(dated.column("accepted_day"), pa.int32()), 366)
                counts["facts_period_end_over_a_year_after_acceptance"] += pc.sum(pc.greater(ends, limit)).as_py() or 0
                selected = table.filter(pc.field("tag").isin(list(AUDIT_TAGS)))
                for row in selected.group_by(["tag", "uom"]).aggregate([("uom", "count")]).to_pylist():
                    tag_units[str(row["tag"])][str(row["uom"])] += int(row["uom_count"])
                core.append(selected.select(["cik", "adsh", "taxonomy", "tag", "ddate", "qtrs", "uom", "value"]))
            frame = pa.concat_tables(core).to_pandas().merge(accepted, on="adsh", how="inner")
            cross_filing_checks(frame, examples, counts)
        unexpected_units = {tag: {u: n for u, n in sorted(c.items()) if u != AUDIT_TAGS[tag]}
                            for tag, c in tag_units.items()}
        result: dict[str, Any] = dict(
            network_used=False, store_sha256=manifest["store_sha256"], manifest_sha256=manifest_sha,
            format_check=bool(manifest.get("format_check")), quarters_built=quarters,
            upper_bound=manifest["upper_bound"], first_quarter=manifest["first_quarter"],
            headers_seen=manifest["headers_seen"], coverage_by_quarter_and_form=coverage, coverage_totals=totals,
            quarter_sizes=quarter_sizes, quarters_below_three_quarters_of_neighbours=flagged,
            index_coverage=manifest.get("index_coverage"),  # entries found in any zip, as the build measured them
            quarters_below_coverage_floor=manifest.get("quarters_below_coverage_floor"),
            known_gaps=manifest.get("known_gaps"), qtrs_histogram=dict(sorted(durations.items())),
            supplements_applied=manifest.get("supplements_applied"), index_coverage_filled=manifest.get(
                "index_coverage_filled"),
            index_entries_missing=manifest["outputs"][INDEX_MISSING_FILE]["rows"],
            excluded_facts={k: v for k, v in manifest["totals"].items() if k.startswith("facts_") and k != "facts_kept"},
            acceptance_check=manifest["acceptance_check"], quarantined=manifest.get("quarantined") or {},
            conflicts=len(manifest.get("conflicts") or []), duplicates_and_restatements=dict(sorted(counts.items())),
            examples=examples, units=dict(units.most_common(50)),
            audit_tag_units_other_than_expected=unexpected_units, audit_tags=AUDIT_TAGS)
        write_json(root / AUDIT_DIR / ("audit-format-check.json" if format_check else "audit.json"), result)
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
    parser.add_argument("--form-index-quarter", action="append", default=[],
                        help="also plan and fetch form.idx for this quarter (repeat; none by default)")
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
    building.add_argument("--format-check", action="store_true",
                          help="build the quarters on disk only; the store is marked and never read by a trial")
    building.add_argument("--only-quarter", action="append", default=[],
                          help="with --format-check: build only this quarter (repeat)")
    auditing = modes.add_parser("audit", allow_abbrev=False, help="coverage, sizes, duplicates, units and scale")
    auditing.add_argument("--format-check", action="store_true", help="audit the format-check store instead")
    lifting = modes.add_parser("lift-quarantine", allow_abbrev=False, help="lift a company's quarantine (recorded)")
    lifting.add_argument("--cik", required=True)
    lifting.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.root is None and "root" not in config:
        raise ValueError("give --root or a --config naming root")
    root = trial.outside_every_checkout(args.root or Path(config["root"]))
    mode = args.mode or "plan"
    if mode == "plan":
        result = plan(root, bound=args.upper_bound, first_quarter=args.first_quarter,
                      form_index_quarters=args.form_index_quarter)
        LOGGER.info("SEC_FUNDAMENTALS_PLANNED", extra={k: v for k, v in result.items() if isinstance(v, int | str)})
        return 0
    if mode == "fetch":
        check_upper_bound(args.upper_bound, args.first_quarter)
        fetcher = Fetcher(transport, read_user_agent(args.user_agent_file), rate=args.requests_per_second)
        summary = fetch(root, fetcher, bound=args.upper_bound, first_quarter=args.first_quarter,
                        form_index_quarters=args.form_index_quarter)
        LOGGER.info("SEC_FUNDAMENTALS_FETCHED", extra={k: v for k, v in summary.items() if isinstance(v, int | str)})
        return 1 if summary.get("not_found") else 0
    if mode == "build":
        references = args.time_reference if args.time_reference is not None else [
            Path(p) for p in config.get("time_references", [])]
        manifest = build(root, bound=args.upper_bound, first_quarter=args.first_quarter, time_references=references,
                         accept_changed_sources=args.accept_changed_sources, format_check=args.format_check,
                         only_quarters=args.only_quarter)
        LOGGER.info("SEC_FUNDAMENTALS_BUILT", extra=dict(companies=manifest["companies"],
                                                         acceptance=manifest["acceptance_check"]["status"],
                                                         format_check=manifest["format_check"],
                                                         quarantined=len(manifest["quarantined"])))
        return 0
    if mode == "lift-quarantine":
        lift_quarantine(root, args.cik, args.reason)
        LOGGER.info("SEC_FUNDAMENTALS_QUARANTINE_LIFTED", extra=dict(cik=str(int(args.cik))))
        return 0
    result = audit(root, format_check=args.format_check)
    LOGGER.info("SEC_FUNDAMENTALS_AUDITED", extra=dict(flagged=len(result["quarters_below_three_quarters_of_neighbours"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
