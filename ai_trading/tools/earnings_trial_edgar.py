"""Offline parser: SEC EDGAR submissions files already on local disk to the earnings runner's ``filings`` input.

It never downloads anything and holds no download code. The files are acquired separately, on the
owner's word, declaring the User-Agent the owner supplies; this parser only records a hash of that
declaration. It reads the per-company submissions JSON files from a local data directory, which
inside the repository must sit under the git-ignored ``data/`` or ``artifacts/``, and writes
``filings.csv`` with the runner's ``FILING_COLUMNS`` plus ``filings_provenance.json``.

Each guess about the real file layout sits behind one named object, tested only on synthetic
fixtures, and must be verified against real files before registration: ``SUBMISSION_FILE`` (file
names), ``submission_columns`` (where the per-filing arrays sit), ``acceptance_instants`` (the
acceptance-time text) and ``runner_items`` (how items are separated).

Three settings are open owner decisions, so they are required and have no default:

* ``acceptance_time_basis``: whether the acceptance time's trailing ``Z`` is a true UTC instant
  (``utc_instant``) or New York wall time labelled ``Z`` (``new_york_wall_time``);
* ``rows_after_development_end``: a submissions file runs to the day it was fetched, so it holds
  filings dated in 2026 and in the holdout. ``refuse`` stops on any such row (the file must be
  trimmed before it reaches this parser); ``drop_by_date_before_reading_other_fields`` reads only
  those rows' dates and drops them before any other field of theirs is parsed;
* ``sec_user_agent``: the User-Agent the files were fetched with; only its hash is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.registered_strategy_trial import digest, write_json

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE_BASES = ("utc_instant", "new_york_wall_time")
LATE_ROW_RULES = ("refuse", "drop_by_date_before_reading_other_fields")
# MUST BE VERIFIED AGAINST REAL FILES: a company's main file and its overflow pages.
SUBMISSION_FILE = re.compile(r"CIK(\d{10})(?:-submissions-\d{3})?\.json")
SUBMISSION_ARRAYS = ("accessionNumber", "form", "items", "acceptanceDateTime", "reportDate")
# MUST BE VERIFIED AGAINST REAL FILES: e.g. 2024-01-25T16:05:12.000Z; a nonzero fraction is refused.
ACCEPTANCE_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0{1,6})?Z")


@dataclass(frozen=True)
class EdgarSettings:
    """What the parser needs; the three open readings have no default."""

    forms: tuple[str, ...]
    release_history_start: str
    development_end: str
    holdout: tuple[str, str]
    acceptance_time_basis: str
    rows_after_development_end: str
    sec_user_agent: str

    def __post_init__(self) -> None:
        if self.acceptance_time_basis not in ACCEPTANCE_BASES:
            raise ValueError(f"acceptance_time_basis is an open owner decision and must be one of {', '.join(ACCEPTANCE_BASES)}")
        if self.rows_after_development_end not in LATE_ROW_RULES:
            raise ValueError(f"rows_after_development_end is an open owner decision and must be one of {', '.join(LATE_ROW_RULES)}")
        if not self.sec_user_agent.strip():
            raise ValueError("sec_user_agent is required: the owner supplies the User-Agent the files were fetched with; "
                             "there is no default")
        if not self.forms or not all(isinstance(f, str) and f for f in self.forms):
            raise ValueError("forms must be a nonempty list of form types")
        if not self.release_history_start <= self.development_end < self.holdout[0]:
            raise ValueError("release_history_start must not follow development_end, which must fall before the holdout")


def settings_from_contract(contract: dict[str, Any], root: Path, *, acceptance_time_basis: str,
                           rows_after_development_end: str, sec_user_agent: str) -> EdgarSettings:
    """Forms and dates from the contract, the holdout from ``<root>/config/research_reset.json``."""
    holdout = trial.policy_holdout(root)
    trial.check_contract_holdout(contract, holdout)
    forms = trial._get(contract, "event_source.forms")
    if not isinstance(forms, list):
        raise ValueError("event_source.forms must be a list")
    return EdgarSettings(forms=tuple(str(f) for f in forms),
                         release_history_start=str(trial._get(contract, "release_history_start")),
                         development_end=str(trial._get(contract, "development_end")), holdout=holdout,
                         acceptance_time_basis=acceptance_time_basis,
                         rows_after_development_end=rows_after_development_end, sec_user_agent=sec_user_agent)


def submission_files(data_dir: Path) -> list[tuple[str, Path]]:
    """(CIK, path) for every submissions file, in name order; any other JSON file is an error."""
    found = []
    for path in sorted(data_dir.glob("*.json")):
        match = SUBMISSION_FILE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"unexpected file in the EDGAR data directory:{path.name}")
        found.append((str(int(match.group(1))), path))
    if not found:
        raise ValueError(f"no EDGAR submissions files in {data_dir}")
    return found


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
    instants = []
    for wall in walls:
        first, second = wall.replace(tzinfo=trial.NEW_YORK, fold=0), wall.replace(tzinfo=trial.NEW_YORK, fold=1)
        utc = first.astimezone(UTC)
        if utc.astimezone(trial.NEW_YORK).replace(tzinfo=None) != wall:
            raise ValueError(f"New York wall time {wall.isoformat()} does not exist (daylight-saving change)")
        if first.utcoffset() != second.utcoffset():
            raise ValueError(f"New York wall time {wall.isoformat()} occurs twice (daylight-saving change); its instant is unknown")
        instants.append(utc)
    return pd.Series(instants, index=texts.index, dtype="datetime64[ns, UTC]")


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
    raise ValueError(f"EDGAR rows dated after development_end {settings.development_end}:{label}; trim the file or choose "
                     "drop_by_date_before_reading_other_fields")


def parse_submission(cik: str, columns: dict[str, list[Any]], settings: EdgarSettings, counts: Counter[str]) -> pd.DataFrame:
    """One file's qualifying-form rows in the runner's schema; rows are dated before anything else of theirs is read."""
    written = pd.Series(columns["acceptanceDateTime"], dtype=object).fillna("").astype(str)
    late = _after(written, settings.development_end)
    _late_rows(late, [written], settings, f"CIK{cik}.acceptanceDateTime")
    keep = ~late
    counts["rows_dropped_after_development_end"] += int(late.sum())
    forms = pd.Series(columns["form"], dtype=object).astype(str)
    chosen = keep & forms.isin(settings.forms)
    counts["rows_other_forms"] += int((keep & ~chosen).sum())
    index = chosen[chosen].index
    if not len(index):
        return pd.DataFrame(columns=trial.FILING_COLUMNS)
    instants = acceptance_instants(written[index], settings.acceptance_time_basis)
    utc_day = instants.dt.strftime("%Y-%m-%d")
    ny_day = instants.dt.tz_convert(trial.NEW_YORK).dt.strftime("%Y-%m-%d")
    report = pd.Series([columns["reportDate"][i] for i in index], index=index, dtype=object).fillna("").astype(str)
    late = _after(utc_day, settings.development_end) | _after(ny_day, settings.development_end) | _after(report, settings.development_end)
    _late_rows(late, [utc_day, ny_day, report], settings, f"CIK{cik}")
    counts["rows_dropped_after_development_end"] += int(late.sum())
    early = (utc_day < settings.release_history_start) | (ny_day < settings.release_history_start)
    counts["rows_dropped_before_release_history_start"] += int((early & ~late).sum())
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


def iter_filings(data_dir: Path, settings: EdgarSettings, counts: Counter[str], hashes: list[tuple[str, str]]) -> Iterator[pd.DataFrame]:
    """Runner-schema filings per submissions file; a co-registrant accession seen under two CIKs is refused."""
    seen: dict[str, str] = {}
    for cik, path in submission_files(data_dir):
        hashes.append((path.name, digest(path)))
        frame = parse_submission(cik, submission_columns(json.loads(path.read_text()), cik), settings, counts)
        for accession in frame.accession:
            if accession in seen and seen[accession] != cik:
                raise ValueError(f"accession {accession} is filed under CIK {seen[accession]} and CIK {cik} (a co-registrant "
                                 "filing); the runner keys filings by accession, so how to count it is an open decision")
            if accession in seen:
                raise ValueError(f"duplicate accession {accession} for CIK {cik}")
            seen[accession] = cik
        counts["files_read"] += 1
        yield frame


def write_filings(data_dir: Path, output_dir: Path, settings: EdgarSettings, *, root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Write ``filings.csv`` and ``filings_provenance.json``; nothing is fetched."""
    source = trial.local_data_directory(data_dir, root)
    out = trial.local_data_directory(output_dir, root)
    if not source.is_dir():
        raise ValueError(f"EDGAR data directory does not exist: {source}")
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    hashes: list[tuple[str, str]] = []
    target = out / "filings.csv"
    with target.open("w") as stream:
        stream.write(",".join(trial.FILING_COLUMNS) + "\n")
        for frame in iter_filings(source, settings, counts, hashes):
            counts["rows_written"] += len(frame)
            frame.to_csv(stream, header=False, index=False)
    provenance = dict(adapter="ai_trading/tools/earnings_trial_edgar.py", source_format="sec_edgar_submissions_json",
                      network_used=False, files=len(hashes),
                      files_sha256=hashlib.sha256(json.dumps(hashes).encode()).hexdigest(),
                      acceptance_time_basis=settings.acceptance_time_basis,
                      rows_after_development_end=settings.rows_after_development_end, forms=list(settings.forms),
                      release_history_start=settings.release_history_start, development_end=settings.development_end,
                      holdout=list(settings.holdout),
                      sec_user_agent_sha256=hashlib.sha256(settings.sec_user_agent.encode()).hexdigest(),
                      output_sha256=digest(target), declarations=dict(accepted_at_basis="utc_instant", event_provider="sec_edgar"),
                      **dict(sorted(counts.items())))
    write_json(out / "filings_provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-root", type=Path, required=True, help="holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True, help="the contract: forms and the release history window")
    parser.add_argument("--data-dir", type=Path, required=True, help="local submissions JSON files (git-ignored)")
    parser.add_argument("--output-dir", type=Path, required=True, help="where filings.csv is written (git-ignored)")
    parser.add_argument("--acceptance-time-basis", choices=ACCEPTANCE_BASES, required=True)
    parser.add_argument("--rows-after-development-end", choices=LATE_ROW_RULES, required=True)
    parser.add_argument("--sec-user-agent", required=True, help="the User-Agent the files were fetched with (owner supplied)")
    args = parser.parse_args(argv)
    root = args.repository_root.resolve()
    contract = json.loads((root / args.contract).resolve().read_text())
    settings = settings_from_contract(contract, root, acceptance_time_basis=args.acceptance_time_basis,
                                      rows_after_development_end=args.rows_after_development_end,
                                      sec_user_agent=args.sec_user_agent)
    provenance = write_filings(args.data_dir, args.output_dir, settings, root=root)
    LOGGER.info("EARNINGS_TRIAL_EDGAR_PARSED", extra={k: v for k, v in provenance.items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
