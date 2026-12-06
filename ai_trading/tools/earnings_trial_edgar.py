"""Offline parser: SEC EDGAR submissions files already on local disk to the earnings runner's ``filings`` input.

It never downloads anything, holds no download code and never reads the owner's User-Agent: the files
are acquired separately, on the owner's word, by ``earnings_trial_edgar_fetch.py``. It reads the
per-company submissions JSON files from a local data directory, and, when the contract says so, each
qualifying filing's own header from a second directory; inside the repository both must sit under the
git-ignored ``data/`` or ``artifacts/``. It writes ``filings.csv`` with the runner's ``FILING_COLUMNS``
plus ``filings_provenance.json`` into a directory outside every git checkout. Only filings of the
contract's forms that list one of its items are written.

Each guess about the real file layout sits behind one named object, tested only on synthetic
fixtures, and must be verified against real files before registration: ``MAIN_FILE`` and
``OVERFLOW_PAGE`` (file names), ``submission_columns`` (where the per-filing arrays sit),
``acceptance_instants`` (the JSON acceptance-time text), ``runner_items`` (how items are separated),
``header_file_name`` and ``header_acceptance`` (the header's file name and layout).

Six readings come from the contract's ``input_readings`` (no default) and are recorded in
``filings_provenance.json``, which the runner checks against the contract:

* ``edgar_acceptance_time_basis`` (IR1) chooses where the acceptance time comes from and how it is
  read: ``utc_instant`` reads the submissions JSON ``acceptanceDateTime`` as a true UTC instant;
  ``new_york_wall_time`` reads each qualifying filing's own header ``ACCEPTANCE-DATETIME`` as New
  York wall time (public reports say the JSON time is UTC in some company files and New York time in
  others; ``earnings_trial_edgar_probe.py`` measures that). A New York time that the clock skips or
  repeats at a daylight-saving change is refused, because its instant cannot be known;
* ``edgar_maximum_unexplained_offset_share``: under header times, every filing's JSON clock is
  classed against its header time (``json_clock_class``): a gap of 0 (the JSON reads New York time) or
  of New York's UTC offset in force that day (4 hours in daylight time, 5 in standard time; the JSON
  reads UTC) is explained, and the parse stops when the share of any other gap exceeds this value;
* ``edgar_maximum_invalid_header_share``: under header times, a qualifying filing whose header the
  fetch recorded as invalid (it has no acceptance time) is left out of ``filings.csv``, counted and
  listed with its CIK; the parse stops when their share of the qualifying filings exceeds this value,
  counting distinct accessions (those written plus those left out), so a co-registrant copy counts once.
  A left-out filing produces no event and is missing from its company's release history. A header that
  is missing (not found at fetch) is not tolerated: the parse stops on it;
* ``edgar_maximum_invalid_headers_per_cik``: the parse also stops when any one company has more
  left-out filings than this (a co-registrant accession counts against each of its CIKs), so a
  systematic failure in one company cannot hide under the overall share;
* ``edgar_co_registrant_filings`` (only ``keep_under_every_cik``): a filing listed under more than one
  company's CIK (a co-registrant filing, such as a parent and its subsidiary) is written once for each of
  those CIKs, with the same acceptance time; the parse stops if the copies' acceptance times disagree.
  The fetch stores one header per accession, so both rows read the same header;
* ``edgar_rows_after_development_end``: a submissions file runs to the day it was fetched, so it
  holds filings dated in 2026 and in the holdout. ``refuse`` stops on any such row (the file must
  be bounded by date at acquisition or trimmed before it reaches this parser);
  ``drop_after_loading_whole_file`` loads the whole file with ``json.loads``, so every field of
  every row, the late ones included, is parsed into memory; the late rows are then dropped by date
  before any other field of theirs is used, and counted.


Company coverage. ``filings_ciks.txt`` (written next to ``filings.csv``; its count and hash are in the
provenance) lists every CIK whose main submissions file was parsed; the runner blocks the support audit
when a universe member's CIK is not in it. With ``fetch_dir`` (the fetch tool's output directory) the
parser also reads the fetch's records, ``not_found.json`` and ``invalid.json``:

* a company whose main file was not found (404) or failed its content check was never parsed; it is
  listed in the provenance (``ciks_not_found_at_fetch``, ``ciks_invalid_at_fetch``) and the runner's
  coverage counts and blocks cover it, so the parse goes on;
* an overflow page recorded as invalid for a company whose main file was parsed is not covered by those
  counts (part of the company's history would be unknown), so the parse is refused until the fetch is
  rerun with ``--retry-invalid``; a page or header recorded as not found is refused the same way, as an
  absent file;
* a filing header recorded as invalid for a parsed company is handled by
  ``edgar_maximum_invalid_header_share`` (above) when the filing qualifies, and counted as not needed
  when it does not;
* a record that disagrees with the files on disk (a file recorded invalid that is nevertheless present,
  a record whose kind or CIK does not match its URL, or a header record naming an accession absent from
  the company's submissions) stops the parse.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.registered_strategy_trial import digest, write_json

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE_BASES = ("utc_instant", "new_york_wall_time")
ACCEPTANCE_SOURCES = {"utc_instant": "submissions_json_acceptanceDateTime",
                      "new_york_wall_time": "filing_header_ACCEPTANCE-DATETIME"}
LATE_ROW_RULES = ("refuse", "drop_after_loading_whole_file")
CO_REGISTRANT_RULES = ("keep_under_every_cik",)
# MUST BE VERIFIED AGAINST REAL FILES: a company's main file, and the overflow pages its ``filings.files`` lists.
MAIN_FILE = re.compile(r"CIK(\d{10})\.json")
OVERFLOW_PAGE = re.compile(r"CIK(\d{10})-submissions-\d{3}\.json")
COMPRESSED_SUFFIXES = (".gz", ".zip", ".bz2", ".xz", ".zst")
DROP_REASONS = ("after_development_end", "other_forms", "other_items", "before_release_history_start",
                "header_invalid_at_fetch")
SUBMISSION_ARRAYS = ("accessionNumber", "form", "items", "acceptanceDateTime", "reportDate")
# MUST BE VERIFIED AGAINST REAL FILES: e.g. 2024-01-25T16:05:12.000Z; a nonzero fraction is refused.
ACCEPTANCE_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0{1,6})?Z")
# MUST BE VERIFIED AGAINST REAL FILES: the header's acceptance stamp and accession (``header_acceptance``); the
# accession may be a tag (``<ACCESSION-NUMBER>``, the standalone .hdr.sgml) or a text line (``ACCESSION NUMBER:``).
HEADER_ACCEPTANCE = re.compile(r"<ACCEPTANCE-DATETIME>[ \t]*(\d{14})")
HEADER_ACCESSION = re.compile(r"(?:<ACCESSION-NUMBER>|ACCESSION NUMBER:)[ \t]*(\d{10}-\d{2}-\d{6})")
CLOCK_CLASSES = ("json_reads_utc", "json_reads_new_york", "other")
PARSED_CIKS_FILE = "filings_ciks.txt"
NOT_FOUND_RECORD, INVALID_RECORD = "not_found.json", "invalid.json"
# The fetch tool's URL shapes, read back from its records (earnings_trial_edgar_fetch.submissions_url and friends).
MAIN_URL = re.compile(r"https://data\.sec\.gov/submissions/CIK(\d{10})\.json")
PAGE_URL = re.compile(r"https://data\.sec\.gov/submissions/CIK(\d{10})-submissions-\d{3}\.json")
HEADER_URL = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/(\d{1,10})/\d{18}/(\d{10}-\d{2}-\d{6})\.hdr\.sgml")
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")


@dataclass(frozen=True)
class EdgarSettings:
    """What the parser needs; the open readings have no default."""

    forms: tuple[str, ...]
    items: tuple[str, ...]
    release_history_start: str
    development_end: str
    holdout: tuple[str, str]
    acceptance_time_basis: str
    rows_after_development_end: str
    maximum_unexplained_offset_share: float
    maximum_invalid_header_share: float
    maximum_invalid_headers_per_cik: int
    co_registrant_filings: str
    contract_sha256: str
    header_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.acceptance_time_basis not in ACCEPTANCE_BASES:
            raise ValueError(f"acceptance_time_basis is an open owner decision and must be one of {', '.join(ACCEPTANCE_BASES)}")
        if self.rows_after_development_end not in LATE_ROW_RULES:
            raise ValueError(f"rows_after_development_end is an open owner decision and must be one of {', '.join(LATE_ROW_RULES)}")
        if not 0 <= self.maximum_unexplained_offset_share <= 1:
            raise ValueError("maximum_unexplained_offset_share must be a share between 0 and 1")
        if not 0 <= self.maximum_invalid_header_share <= 1:
            raise ValueError("maximum_invalid_header_share must be a share between 0 and 1")
        if isinstance(self.maximum_invalid_headers_per_cik, bool) or not isinstance(self.maximum_invalid_headers_per_cik, int) \
                or self.maximum_invalid_headers_per_cik < 0:
            raise ValueError("maximum_invalid_headers_per_cik must be a whole number of filings, 0 or more")
        if self.co_registrant_filings not in CO_REGISTRANT_RULES:
            raise ValueError(f"co_registrant_filings must be one of {', '.join(CO_REGISTRANT_RULES)}")
        if not self.forms or not all(isinstance(f, str) and f for f in self.forms):
            raise ValueError("forms must be a nonempty list of form types")
        if not self.items or not all(isinstance(i, str) and i for i in self.items):
            raise ValueError("items must be a nonempty list of item numbers")
        if (self.header_dir is not None) != (self.acceptance_time_basis == "new_york_wall_time"):
            raise ValueError("a header directory is required when edgar_acceptance_time_basis is new_york_wall_time "
                             "(the filing headers' times) and refused under utc_instant (the submissions JSON times)")
        if not re.fullmatch(r"[0-9a-f]{64}", self.contract_sha256):
            raise ValueError("contract_sha256 must be the sha256 of the contract the filings are parsed for")
        if not self.release_history_start <= self.development_end < self.holdout[0]:
            raise ValueError("release_history_start must not follow development_end, which must fall before the holdout")


def settings_from_contract(contract: dict[str, Any], root: Path, *, header_dir: Path | None = None) -> EdgarSettings:
    """Forms, items, dates and the input readings from the validated contract, the holdout from
    ``<root>/config/research_reset.json``."""
    holdout = trial.policy_holdout(root)
    trial.check_contract_holdout(contract, holdout)
    spec = trial.contract_spec(contract)
    return EdgarSettings(forms=spec.forms, items=spec.items, release_history_start=spec.release_history_start,
                         development_end=spec.development_end, holdout=holdout,
                         acceptance_time_basis=spec.acceptance_time_basis, rows_after_development_end=spec.late_row_rule,
                         maximum_unexplained_offset_share=spec.max_unexplained_offset_share,
                         maximum_invalid_header_share=spec.max_invalid_header_share,
                         maximum_invalid_headers_per_cik=spec.max_invalid_headers_per_cik,
                         co_registrant_filings=spec.co_registrant_filings,
                         contract_sha256=trial.contract_hash(contract), header_dir=header_dir)


def submission_files(data_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Main files by CIK and overflow pages by name. Every entry of the directory must be one of them: a compressed
    file (``.json.gz`` and the like), any other file and any subdirectory stop the parse, naming the entry."""
    mains: dict[str, Path] = {}
    pages: dict[str, Path] = {}
    for path in sorted(data_dir.iterdir()):
        if path.name.lower().endswith(COMPRESSED_SUFFIXES):
            raise ValueError(f"compressed file in the EDGAR data directory is not read:{path.name}; decompress it "
                             "first so every listed page is parsed")
        if not path.is_file():
            raise ValueError(f"unexpected entry in the EDGAR data directory (not a file):{path.name}")
        main, page = MAIN_FILE.fullmatch(path.name), OVERFLOW_PAGE.fullmatch(path.name)
        if main is not None:
            mains[str(int(main.group(1)))] = path
        elif page is not None:
            pages[path.name] = path
        else:
            raise ValueError(f"unexpected file in the EDGAR data directory:{path.name}")
    if not mains:
        raise ValueError(f"no EDGAR submissions main files in {data_dir}")
    return mains, pages


def listed_pages(payload: Any, cik: str, main_name: str) -> list[str]:
    """The overflow pages a main file lists in ``filings.files`` (MUST BE VERIFIED AGAINST REAL FILES: each entry
    names one page; no ``files`` key means no pages). Each must be this company's page, listed once."""
    filings = payload.get("filings") if isinstance(payload, dict) else None
    if not isinstance(filings, dict):
        raise ValueError(f"{main_name} holds no filings object")
    files = filings.get("files", [])
    if not isinstance(files, list) or not all(isinstance(f, dict) and isinstance(f.get("name"), str) for f in files):
        raise ValueError(f"{main_name}: filings.files must be a list of objects that each name a page")
    names = [str(f["name"]) for f in files]
    for name in names:
        match = OVERFLOW_PAGE.fullmatch(name)
        if match is None or str(int(match.group(1))) != cik:
            raise ValueError(f"{main_name} lists an overflow page that is not this company's:{name}")
    if len(set(names)) != len(names):
        raise ValueError(f"{main_name} lists an overflow page twice")
    return names


def submission_columns(payload: Any, cik: str) -> dict[str, list[Any]]:
    """The per-filing arrays. MUST BE VERIFIED AGAINST REAL FILES: a main file nests them under
    ``filings.recent`` and states its ``cik``; an overflow page holds them at the top level."""
    if isinstance(payload, dict) and isinstance(payload.get("filings"), dict):
        if "cik" in payload and str(int(str(payload["cik"]))) != cik:
            raise ValueError(f"submissions file cik {payload['cik']} differs from its file name ({cik})")
        payload = payload["filings"].get("recent")
    if not isinstance(payload, dict):
        raise ValueError(f"submissions file for CIK {cik} holds no filing arrays")
    missing = [key for key in SUBMISSION_ARRAYS if key not in payload]
    if missing:
        raise ValueError(f"submissions file for CIK {cik} lacks {', '.join(missing)}")
    arrays = {key: payload[key] for key in SUBMISSION_ARRAYS}
    if not all(isinstance(v, list) for v in arrays.values()) or len({len(v) for v in arrays.values()}) != 1:
        raise ValueError(f"submissions file for CIK {cik} has filing arrays of unequal length")
    return {key: list(value) for key, value in arrays.items()}


def acceptance_instants(texts: pd.Series, basis: str) -> pd.Series:
    """UTC instants from the acceptance-time text, under the owner's declared basis.

    MUST BE VERIFIED AGAINST REAL FILES: the text format, and whether its ``Z`` is true. Under
    ``new_york_wall_time`` a clock reading that New York skips or repeats (daylight-saving changes)
    is refused, because its instant cannot be known.
    """
    text = texts.astype(str)
    bad = text[~text.map(lambda s: bool(ACCEPTANCE_TEXT.fullmatch(s)))]
    if len(bad):
        raise ValueError(f"EDGAR acceptanceDateTime must look like 2024-01-25T16:05:12.000Z:{bad.iloc[0]}")
    walls = [datetime.fromisoformat(s[:19]) for s in text]
    if basis == "utc_instant":
        return pd.Series([w.replace(tzinfo=UTC) for w in walls], index=texts.index, dtype="datetime64[ns, UTC]")
    return pd.Series([new_york_instant(wall) for wall in walls], index=texts.index, dtype="datetime64[ns, UTC]")


def new_york_instant(wall: datetime) -> datetime:
    """The UTC instant of a New York wall time; a time the clock skips or repeats is refused."""
    first, second = wall.replace(tzinfo=trial.NEW_YORK, fold=0), wall.replace(tzinfo=trial.NEW_YORK, fold=1)
    utc = first.astimezone(UTC)
    if utc.astimezone(trial.NEW_YORK).replace(tzinfo=None) != wall:
        raise ValueError(f"New York wall time {wall.isoformat()} does not exist (daylight-saving change)")
    if first.utcoffset() != second.utcoffset():
        raise ValueError(f"New York wall time {wall.isoformat()} occurs twice (daylight-saving change); its instant is unknown")
    return utc


def header_file_name(accession: str) -> str:
    """MUST BE VERIFIED ON THE FIRST REAL REQUEST: the name a filing's header is saved under, the last part of the
    URL ``earnings_trial_edgar_fetch.header_url`` fetches."""
    if not ACCESSION.fullmatch(accession):
        raise ValueError(f"not an EDGAR accession number:{accession}")
    return f"{accession}.hdr.sgml"


def header_acceptance(text: str, accession: str) -> datetime:
    """The New York wall time in a filing header's ``<ACCEPTANCE-DATETIME>YYYYMMDDHHMMSS`` stamp.

    MUST BE VERIFIED ON THE FIRST REAL REQUEST: the layout, taken from public descriptions of EDGAR's SGML header
    (the ``.hdr.sgml`` file; an HTML-escaped copy is read the same way). The header must hold exactly one stamp and
    name exactly this accession, as an ``<ACCESSION-NUMBER>`` tag or an ``ACCESSION NUMBER:`` line, or it is
    refused."""
    plain = html.unescape(text)
    stamps = HEADER_ACCEPTANCE.findall(plain)
    if len(stamps) != 1:
        raise ValueError(f"header of {accession} must hold exactly one ACCEPTANCE-DATETIME stamp; it holds {len(stamps)}")
    named = set(HEADER_ACCESSION.findall(plain))
    if named != {accession}:
        raise ValueError(f"header saved for {accession} names accession(s) {sorted(named) or 'none'}")
    try:
        return datetime.strptime(stamps[0], "%Y%m%d%H%M%S")
    except ValueError:
        raise ValueError(f"header of {accession} has an impossible ACCEPTANCE-DATETIME:{stamps[0]}") from None


def qualifying_rows(columns: dict[str, list[Any]], forms: tuple[str, ...], items: tuple[str, ...], first_day: str,
                    last_day: str) -> list[int]:
    """Rows whose JSON acceptance date lies in [first_day, last_day], read first, then whose form is one of ``forms``
    and whose items include one of ``items``. The fetch tool asks for exactly these rows' headers and the parser
    needs exactly these, so a header is never fetched for a row the parser drops by date before reading it."""
    days = [str(v or "")[:10] for v in columns["acceptanceDateTime"]]
    inside = [i for i, day in enumerate(days) if first_day <= day <= last_day]
    return [i for i in inside if str(columns["form"][i]) in forms and has_item(columns["items"][i], items)]


def has_item(text: Any, items: tuple[str, ...]) -> bool:
    return bool(set(runner_items(text).split(";")) & set(items))


def header_first_day(release_history_start: str) -> str:
    """One day before the release history: a JSON time read on the wrong clock is off by hours, not days."""
    return (date.fromisoformat(release_history_start) - timedelta(days=1)).isoformat()


def json_clock_class(json_text: str, header_wall: datetime) -> str:
    """How a filing's JSON ``acceptanceDateTime`` clock reads against its header's New York wall time:
    ``json_reads_new_york`` (no gap), ``json_reads_utc`` (the gap is New York's UTC offset in force on that date:
    4 hours in daylight time, 5 in standard time) or ``other``."""
    if not ACCEPTANCE_TEXT.fullmatch(json_text):
        raise ValueError(f"EDGAR acceptanceDateTime must look like 2024-01-25T16:05:12.000Z:{json_text}")
    gap = (datetime.fromisoformat(json_text[:19]) - header_wall).total_seconds()
    offset = new_york_instant(header_wall).astimezone(trial.NEW_YORK).utcoffset()
    if gap == 0:
        return "json_reads_new_york"
    if offset is not None and gap == -offset.total_seconds():
        return "json_reads_utc"
    return "other"


def unexplained_offset_share(classes: Counter[str]) -> float:
    """The share of classed filings whose JSON clock is ``other`` (0.0 when none is classed)."""
    total = sum(classes[k] for k in CLOCK_CLASSES)
    return classes["other"] / total if total else 0.0


def header_instants(cik: str, accessions: list[str], written: pd.Series, settings: EdgarSettings,
                    context: dict[str, Any]) -> pd.Series:
    """UTC instants from each filing's own header, read as New York wall time; a missing header stops the parse. The
    JSON time's offset from the header time is tallied (``json_minus_header_hours``) and classed (``json_clock_class``)
    but never used as a time."""
    if settings.header_dir is None:
        raise ValueError("header times need a header directory")
    instants = []
    for accession, text in zip(accessions, written.astype(str)):
        path = settings.header_dir / header_file_name(accession)
        if not path.is_file():
            raise ValueError(f"header missing for accession {accession} (CIK {cik}): {path.name}; fetch it with "
                             "earnings_trial_edgar_fetch.py")
        context["hashes"].append((path.name, digest(path)))
        wall = header_acceptance(path.read_bytes().decode("utf-8", errors="replace"), accession)
        instants.append(new_york_instant(wall))
        offset = (datetime.fromisoformat(text[:19]) - wall).total_seconds() / 3600
        context["offsets"][f"{offset:g}"] += 1
        context["classes"][json_clock_class(text, wall)] += 1
    return pd.Series(instants, index=written.index, dtype="datetime64[ns, UTC]")


def runner_items(text: Any) -> str:
    """MUST BE VERIFIED AGAINST REAL FILES: items are comma separated (``2.02,9.01``); the runner wants ``;``."""
    return ";".join(part.strip() for part in str(text or "").split(",") if part.strip())


def _after(days: pd.Series, development_end: str) -> pd.Series:
    return days.astype(str).str[:10] > development_end


def _late_rows(late: pd.Series, dated: list[pd.Series], settings: EdgarSettings, label: str) -> None:
    """Under ``refuse``, any row dated after development end stops the parse; holdout rows say so."""
    if settings.rows_after_development_end != "refuse" or not late.any():
        return
    for days in dated:
        trial.refuse_holdout_rows(days[late], settings.holdout, label)
    raise ValueError(f"EDGAR rows dated after development_end {settings.development_end}:{label}; bound the file by date "
                     "at acquisition or trim it (input_readings.edgar_rows_after_development_end is refuse)")


def _date_texts(values: list[Any]) -> pd.Series:
    """JSON values as text for the strict date scan: null and empty are blank, any other non-string is refused."""
    return pd.Series([None if v is None or v == "" else v if isinstance(v, str) else repr(v) for v in values], dtype=object)


def scan_dates(cik: str, columns: dict[str, list[Any]]) -> None:
    """Every row's dates, strictly, before any other field is used: an acceptance time not shaped like
    ``ACCEPTANCE_TEXT`` (or blank), or a report date that is not ``YYYY-MM-DD`` (blank is allowed here and refused
    later for a qualifying form), stops the parse."""
    trial.strict_dates(_date_texts(columns["acceptanceDateTime"]), f"CIK{cik}.acceptanceDateTime", kind="timestamp",
                       required=True, pattern=ACCEPTANCE_TEXT)
    trial.strict_dates(_date_texts(columns["reportDate"]), f"CIK{cik}.reportDate", kind="date", required=False)


def parse_submission(cik: str, columns: dict[str, list[Any]], settings: EdgarSettings, counts: Counter[str],
                     context: dict[str, Any] | None = None) -> pd.DataFrame:
    """One file's qualifying rows (a contract form listing a contract item) in the runner's schema; rows are dated
    before anything else of theirs is read. The acceptance time comes from the source IR1 names."""
    context = context if context is not None else _context()
    scan_dates(cik, columns)
    context["accessions"].update(str(a) for a in columns["accessionNumber"])
    counts["rows_read"] += len(columns["acceptanceDateTime"])
    written = pd.Series(columns["acceptanceDateTime"], dtype=object).fillna("").astype(str)
    late = _after(written, settings.development_end)
    _late_rows(late, [written], settings, f"CIK{cik}.acceptanceDateTime")
    keep = ~late
    counts["dropped_after_development_end"] += int(late.sum())
    forms = pd.Series(columns["form"], dtype=object).astype(str)
    chosen = keep & forms.isin(settings.forms)
    counts["dropped_other_forms"] += int((keep & ~chosen).sum())
    listed = pd.Series([bool(chosen[i]) and has_item(columns["items"][i], settings.items) for i in chosen.index],
                       index=chosen.index, dtype=bool)  # items are read only for rows of a contract form
    counts["dropped_other_items"] += int((chosen & ~listed).sum())
    if settings.acceptance_time_basis == "new_york_wall_time":  # no header is needed for a row far before the history
        old = listed & (written.str[:10] < header_first_day(settings.release_history_start))
        counts["dropped_before_release_history_start"] += int(old.sum())
        listed &= ~old
    index = listed[listed].index
    if settings.acceptance_time_basis == "new_york_wall_time" and context["invalid_headers"]:
        # A qualifying filing whose header the fetch recorded as invalid has no acceptance time: left out, counted.
        excluded = [i for i in index if str(columns["accessionNumber"][i]) in context["invalid_headers"]]
        context["excluded"].extend(dict(accession=str(columns["accessionNumber"][i]), cik=cik) for i in excluded)
        counts["dropped_header_invalid_at_fetch"] += len(excluded)
        index = index.difference(pd.Index(excluded), sort=False)
    if not len(index):
        return pd.DataFrame(columns=trial.FILING_COLUMNS)
    if settings.acceptance_time_basis == "utc_instant":
        instants = acceptance_instants(written[index], settings.acceptance_time_basis)
    else:
        instants = header_instants(cik, [str(columns["accessionNumber"][i]) for i in index], written[index], settings,
                                   context)
    utc_day = instants.dt.strftime("%Y-%m-%d")
    ny_day = instants.dt.tz_convert(trial.NEW_YORK).dt.strftime("%Y-%m-%d")
    report = pd.Series([columns["reportDate"][i] for i in index], index=index, dtype=object).fillna("").astype(str)
    late = _after(utc_day, settings.development_end) | _after(ny_day, settings.development_end) | _after(report, settings.development_end)
    _late_rows(late, [utc_day, ny_day, report], settings, f"CIK{cik}")
    counts["dropped_after_development_end"] += int(late.sum())
    early = (utc_day < settings.release_history_start) | (ny_day < settings.release_history_start)
    counts["dropped_before_release_history_start"] += int((early & ~late).sum())
    index = index[~(late | early).to_numpy()]
    if not len(index):
        return pd.DataFrame(columns=trial.FILING_COLUMNS)
    blank = report[index].str.strip() == ""
    if blank.any():
        accession = columns["accessionNumber"][int(blank[blank].index[0])]
        raise ValueError(f"EDGAR {settings.forms} row without reportDate:{accession}; the acceptance-lag rule needs it")
    frame = pd.DataFrame(dict(accession=[str(columns["accessionNumber"][i]) for i in index], cik=cik,
                              form=forms[index].to_numpy(), items=[runner_items(columns["items"][i]) for i in index],
                              accepted_at=instants[index].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00").to_numpy(),
                              period_of_report=report[index].to_numpy()))
    return frame[trial.FILING_COLUMNS]


def _context(invalid_headers: dict[str, str] | None = None) -> dict[str, Any]:
    """What one file's parse collects: header hashes, clock tallies, the accessions it holds, and the filings left out
    because their header was recorded invalid at fetch (``invalid_headers``: accession to CIK)."""
    return dict(hashes=[], offsets=Counter(), classes=Counter(), accessions=set(), excluded=[],
                invalid_headers=invalid_headers or {})


def iter_filings(data_dir: Path, settings: EdgarSettings, counts: Counter[str], hashes: list[tuple[str, str]],
                 offsets: Counter[str] | None = None, classes: Counter[str] | None = None,
                 parsed: list[str] | None = None, records: dict[str, Any] | None = None) -> Iterator[pd.DataFrame]:
    """Runner-schema filings per company: its main file, then each overflow page it lists, in listed order.

    A listed page that is absent stops the parse before any of that company's rows is read, naming the page; a page
    no main file lists stops it at the end. An accession written under more than one CIK (a co-registrant filing) is
    kept under each of them (``edgar_co_registrant_filings: keep_under_every_cik``) and counted in ``records``; their
    acceptance times must agree. An accession written twice under one CIK is counted and then refused.
    """
    mains, pages = submission_files(data_dir)
    consumed: set[str] = set()
    seen: dict[str, str] = {}
    first_time: dict[str, str] = {}
    co_registrant: dict[str, set[str]] = {}
    duplicates: list[str] = []
    for cik in sorted(mains, key=int):
        main = mains[cik]
        hashes.append((main.name, digest(main)))
        payload = json.loads(main.read_text())
        names = listed_pages(payload, cik, main.name)
        absent = [name for name in names if name not in pages]
        if absent:
            raise ValueError(f"{main.name} lists overflow page(s) absent from the EDGAR data directory: {', '.join(absent)}; "
                             "the older filings they hold would be lost")
        sources: list[tuple[Path, Any]] = [(main, payload)] + [(pages[name], None) for name in names]
        for path, content in sources:
            if content is None:
                hashes.append((path.name, digest(path)))
                content = json.loads(path.read_text())
            invalid_headers = (records or {}).get("invalid_headers", {})
            context = _context(invalid_headers)  # a co-registrant accession is left out under every CIK listing it
            frame = parse_submission(cik, submission_columns(content, cik), settings, counts, context)
            if records is not None:
                records.setdefault("excluded", []).extend(context["excluded"])
                records.setdefault("accessions", {}).setdefault(cik, set()).update(context["accessions"])
            hashes.extend(context["hashes"])
            if offsets is not None:
                offsets.update(context["offsets"])
            if classes is not None:
                classes.update(context["classes"])
            for accession, accepted in zip(frame.accession, frame.accepted_at):
                if accession in seen and seen[accession] != cik:
                    if cik in co_registrant.get(accession, set()):
                        duplicates.append(accession)
                    co_registrant.setdefault(accession, {seen[accession]}).add(cik)
                    if accepted != first_time[accession]:
                        raise ValueError(f"co-registrant accession {accession} has acceptance time {accepted} under CIK {cik} "
                                         f"but {first_time[accession]} under CIK {seen[accession]}; the copies disagree")
                elif accession in seen:
                    duplicates.append(accession)
                seen.setdefault(accession, cik)
                first_time.setdefault(accession, accepted)
            consumed.add(path.name)
            counts["files_read"] += 1
            yield frame
        if parsed is not None:
            parsed.append(cik)
    unlisted = sorted(set(pages) - consumed)
    if unlisted:
        raise ValueError(f"{len(unlisted)} overflow page(s) are listed by no main file in the directory: {', '.join(unlisted)}")
    if records is not None:
        groups = Counter(tuple(sorted(ciks, key=int)) for ciks in co_registrant.values())
        records["co_registrant"] = dict(
            accessions=len(co_registrant), rows_written=sum(len(ciks) for ciks in co_registrant.values()),
            cik_groups=[dict(ciks=list(group), accessions=n) for group, n in sorted(groups.items())])
    if duplicates:
        raise ValueError(f"{len(duplicates)} accession(s) appear twice under one CIK, e.g. {duplicates[0]}")


def fetch_records(fetch_dir: Path, mains: set[str], header_dir: Path | None) -> dict[str, Any]:
    """The fetch's records read back and checked against the files on disk.

    Companies whose main file was not found or invalid were never parsed (``ciks_not_found_at_fetch``,
    ``ciks_invalid_at_fetch``). Headers recorded invalid for parsed companies (``invalid_headers``, accession to CIK)
    are left to the parse (``edgar_maximum_invalid_header_share``). An overflow page recorded invalid for a parsed
    company stops the parse (part of its history would be unknown), and so does any record that disagrees with the
    files on disk."""
    not_found = json.loads((fetch_dir / NOT_FOUND_RECORD).read_text()) if (fetch_dir / NOT_FOUND_RECORD).is_file() else []
    invalid = json.loads((fetch_dir / INVALID_RECORD).read_text()) if (fetch_dir / INVALID_RECORD).is_file() else []
    if not isinstance(not_found, list) or not isinstance(invalid, list) or not all(isinstance(e, dict) for e in invalid):
        raise ValueError(f"fetch records in {fetch_dir} are not the fetch tool's lists")
    missing_main = sorted({str(int(m.group(1))) for url in not_found if (m := MAIN_URL.fullmatch(str(url)))}, key=int)
    invalid_main: set[str] = set()
    invalid_headers: dict[str, str] = {}
    blocking = []
    for entry in invalid:
        url = str(entry.get("url", ""))
        main, page, header = MAIN_URL.fullmatch(url), PAGE_URL.fullmatch(url), HEADER_URL.fullmatch(url)
        match = main or page or header
        if match is None:
            raise ValueError(f"fetch record {INVALID_RECORD} names a URL the fetch tool never builds: {url}")
        cik = str(int(match.group(1)))
        kind = "submissions" if main else "overflow_pages" if page else "headers"
        if entry.get("kind") != kind or str(entry.get("cik", cik)) != cik:
            raise ValueError(f"fetch record {INVALID_RECORD} disagrees with its URL (kind {entry.get('kind')!r}, CIK "
                             f"{entry.get('cik')!r}): {url}")
        if main is not None:
            if cik in mains:
                raise ValueError(f"{INVALID_RECORD} records the submissions of CIK {cik} as invalid, yet its main file is "
                                 "on disk; the records and the files disagree")
            invalid_main.add(cik)
        elif page is not None and cik in mains:
            blocking.append(f"overflow_pages {url.rsplit('/', 1)[-1]} (CIK {cik})")
        elif header is not None and cik in mains:
            accession = header.group(2)
            if str(entry.get("accession", accession)) != accession:
                raise ValueError(f"fetch record {INVALID_RECORD} disagrees with its URL (accession {entry.get('accession')!r}): {url}")
            if header_dir is not None and (header_dir / header_file_name(accession)).exists():
                raise ValueError(f"{INVALID_RECORD} records the header of accession {accession} (CIK {cik}) as invalid, yet "
                                 "a header file for it is on disk; the records and the files disagree")
            invalid_headers[accession] = cik
    if blocking:
        raise ValueError(f"{len(blocking)} overflow page(s) of parsed companies failed their content check at fetch, e.g. "
                         f"{blocking[0]}; part of their history would be unknown: rerun the fetch with --retry-invalid "
                         "before parsing")
    return dict(ciks_not_found_at_fetch=missing_main, ciks_invalid_at_fetch=sorted(invalid_main, key=int),
                invalid_headers=invalid_headers)


def write_filings(data_dir: Path, output_dir: Path, settings: EdgarSettings, *, root: Path = REPOSITORY_ROOT,
                  fetch_dir: Path | None = None) -> dict[str, Any]:
    """Write ``filings.csv``, ``filings_ciks.txt`` and ``filings_provenance.json``; nothing is fetched. With
    ``fetch_dir`` the fetch's records are read first (``fetch_records``)."""
    source = trial.local_data_directory(data_dir, root)
    out = trial.outside_every_checkout(output_dir)
    if not source.is_dir():
        raise ValueError(f"EDGAR data directory does not exist: {source}")
    if settings.header_dir is not None:
        headers = trial.local_data_directory(settings.header_dir, root)
        if not headers.is_dir() or headers == source:
            raise ValueError(f"EDGAR header directory must exist and differ from the submissions directory: {headers}")
    mains, _ = submission_files(source)
    records: dict[str, Any] = (fetch_records(fetch_dir.resolve(), set(mains), settings.header_dir) if fetch_dir is not None
                               else dict(ciks_not_found_at_fetch=[], ciks_invalid_at_fetch=[], invalid_headers={}))
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    hashes: list[tuple[str, str]] = []
    offsets: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    parsed: list[str] = []
    written_accessions: set[str] = set()
    target, partial = out / "filings.csv", out / "filings.csv.partial"
    target.unlink(missing_ok=True)
    finished = False
    try:
        with partial.open("w") as stream:
            stream.write(",".join(trial.FILING_COLUMNS) + "\n")
            for frame in iter_filings(source, settings, counts, hashes, offsets, classes, parsed, records):
                counts["rows_written"] += len(frame)
                written_accessions.update(frame.accession)
                frame.to_csv(stream, header=False, index=False)
        dropped = {reason: counts[f"dropped_{reason}"] for reason in DROP_REASONS}
        if counts["rows_read"] != counts["rows_written"] + sum(dropped.values()):
            raise ValueError(f"EDGAR row accounting does not balance: read {counts['rows_read']}, wrote "
                             f"{counts['rows_written']}, dropped {dropped}")
        excluded = records.get("excluded", [])
        needed = {e["accession"] for e in excluded}
        for accession, cik in sorted(records["invalid_headers"].items()):
            if accession not in records.get("accessions", {}).get(cik, set()):
                raise ValueError(f"{INVALID_RECORD} records the header of accession {accession} (CIK {cik}) as invalid, but "
                                 "no submissions file of that company lists the accession; the records and the files "
                                 "disagree")
        not_needed = len(set(records["invalid_headers"]) - needed)
        left_out = {e["accession"] for e in excluded}  # distinct accessions: a co-registrant copy counts once
        qualifying = len(written_accessions | left_out)
        invalid_share = len(left_out) / qualifying if qualifying else 0.0
        if invalid_share > settings.maximum_invalid_header_share:
            raise ValueError(f"{len(left_out)} of {qualifying} qualifying filings ({invalid_share:.5f}) have a header the "
                             f"fetch recorded as invalid, above edgar_maximum_invalid_header_share "
                             f"{settings.maximum_invalid_header_share}; e.g. {excluded[0]['accession']} (CIK {excluded[0]['cik']})")
        per_cik = Counter(e["cik"] for e in excluded)
        worst = max(per_cik.items(), key=lambda item: (item[1], -int(item[0])), default=("", 0))
        if worst[1] > settings.maximum_invalid_headers_per_cik:
            raise ValueError(f"CIK {worst[0]} has {worst[1]} qualifying filings whose header the fetch recorded as invalid, "
                             f"above edgar_maximum_invalid_headers_per_cik {settings.maximum_invalid_headers_per_cik}")
        unexplained = unexplained_offset_share(classes)
        if settings.acceptance_time_basis == "new_york_wall_time" and unexplained > settings.maximum_unexplained_offset_share:
            raise ValueError(f"{unexplained:.4f} of the filings' JSON times differ from their header times by neither 0 nor "
                             f"New York's UTC offset that day, above edgar_maximum_unexplained_offset_share "
                             f"{settings.maximum_unexplained_offset_share}; classes {dict(sorted(classes.items()))}, "
                             f"hours {dict(sorted(offsets.items()))}")
        partial.replace(target)
        finished = True
    finally:
        if not finished:
            partial.unlink(missing_ok=True)
    ciks_file = out / PARSED_CIKS_FILE
    ciks_file.write_text("".join(f"{cik}\n" for cik in sorted(parsed, key=int)))
    provenance = trial.input_provenance(
        adapter=trial.EDGAR_ADAPTER, contract_sha256=settings.contract_sha256, outputs={"filings": target},
        declarations={"filings": dict(accepted_at_basis="utc_instant", event_provider="sec_edgar")},
        readings=dict(edgar_acceptance_time_basis=settings.acceptance_time_basis,
                      edgar_co_registrant_filings=settings.co_registrant_filings,
                      edgar_rows_after_development_end=settings.rows_after_development_end,
                      edgar_maximum_unexplained_offset_share=settings.maximum_unexplained_offset_share,
                      edgar_maximum_invalid_header_share=settings.maximum_invalid_header_share,
                      edgar_maximum_invalid_headers_per_cik=settings.maximum_invalid_headers_per_cik),
        details=dict(source_format="sec_edgar_submissions_json",
                     acceptance_time_source=ACCEPTANCE_SOURCES[settings.acceptance_time_basis], files=len(hashes),
                     files_sha256=hashlib.sha256(json.dumps(hashes).encode()).hexdigest(), forms=list(settings.forms),
                     release_history_start=settings.release_history_start, development_end=settings.development_end,
                     holdout=list(settings.holdout),
                     files_read=counts["files_read"], rows_read=counts["rows_read"], rows_written=counts["rows_written"],
                     rows_dropped={reason: counts[f"dropped_{reason}"] for reason in DROP_REASONS},
                     json_minus_header_hours=dict(sorted(offsets.items())),
                     json_clock_classes=dict(sorted(classes.items())),
                     unexplained_offset_share=unexplained_offset_share(classes),
                     parsed_ciks=len(parsed), parsed_ciks_file=ciks_file.name, parsed_ciks_sha256=digest(ciks_file),
                     fetch_records_read=fetch_dir is not None,
                     ciks_not_found_at_fetch=records["ciks_not_found_at_fetch"],
                     ciks_invalid_at_fetch=records["ciks_invalid_at_fetch"],
                     qualifying_filings_excluded_invalid_header=len(left_out),
                     qualifying_filings_distinct=qualifying,
                     qualifying_filing_rows_excluded_invalid_header=len(excluded),
                     ciks_with_excluded_invalid_header=len(per_cik),
                     qualifying_filings_excluded_invalid_header_share=invalid_share,
                     excluded_invalid_header_filings=sorted(excluded, key=lambda e: e["accession"]),
                     invalid_headers_not_needed=not_needed,
                     co_registrant_filings=records.get("co_registrant", dict(accessions=0, rows_written=0, cik_groups=[]))))
    write_json(out / "filings_provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--repository-root", type=Path, required=True, help="the git top-level of the running code; holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True, help="the contract: forms and the release history window")
    parser.add_argument("--data-dir", type=Path, required=True, help="local submissions JSON files (git-ignored)")
    parser.add_argument("--output-dir", type=Path, required=True, help="where filings.csv is written (outside every git checkout)")
    parser.add_argument("--header-dir", type=Path,
                        help="local filing headers (git-ignored); required when IR1 is new_york_wall_time")
    parser.add_argument("--fetch-dir", type=Path, required=True,
                        help="the fetch tool's output directory, holding its not_found.json and invalid.json records")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    settings = settings_from_contract(contract, root, header_dir=args.header_dir)
    provenance = write_filings(args.data_dir, args.output_dir, settings, root=root, fetch_dir=args.fetch_dir)
    LOGGER.info("EARNINGS_TRIAL_EDGAR_PARSED", extra={k: v for k, v in provenance["details"].items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
