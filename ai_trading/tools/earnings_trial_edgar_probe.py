"""IR1 probe: does each filing header's acceptance time read as New York time, as the contract's IR1 assumes?

The contract's IR1 is ``new_york_wall_time``: acceptance times come from each filing's own header, read as New
York wall time (owner-delegated, December 5, 2026). This probe verifies that reading on a sample before the full
fetch: if headers are New York time, every company file's JSON clock sits either on the header time or 4 or 5
hours after it (the JSON in UTC), and ``other`` gaps are rare.

Offline. It reads files already fetched by ``earnings_trial_edgar_fetch.py`` and contacts nothing. For a sample
of company files it compares, filing by filing, the JSON ``acceptanceDateTime`` (its clock reading, with the
``Z`` ignored) with the time in the filing's own header (``ACCEPTANCE-DATETIME``, New York wall time). Each
filing is classed:

* ``json_reads_utc``: the JSON clock is the header time plus New York's UTC offset that day (4 or 5 hours);
* ``json_reads_new_york``: the JSON clock equals the header time;
* ``other``: any other gap.

A company file (its main file and overflow pages) is ``utc``, ``new_york`` or ``mixed`` by its filings, or
``no_headers`` when none of its qualifying filings has a header on disk. The report holds dates, times and counts
only; it reads no price, and it uses the same qualifying rows and dates as the fetch tool (``contract_bounds``),
so no row after development end is compared. Many ``other`` gaps mean the header reading needs another look before
the full fetch; the EDGAR parser stops on its own when they exceed the contract's
``edgar_maximum_unexplained_offset_share``.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import earnings_trial_edgar as edgar
from ai_trading.tools.earnings_trial_edgar_fetch import Bounds, contract_bounds, outside_every_checkout
from ai_trading.tools.registered_strategy_trial import write_json

LOGGER = get_logger(__name__)
CLASSES = ("json_reads_utc", "json_reads_new_york", "other")


def classify(json_text: str, header_wall: datetime) -> str:
    """One filing's class from its JSON acceptance text and its header's New York wall time."""
    if not edgar.ACCEPTANCE_TEXT.fullmatch(json_text):
        raise ValueError(f"EDGAR acceptanceDateTime must look like 2024-01-25T16:05:12.000Z:{json_text}")
    json_wall = datetime.fromisoformat(json_text[:19])
    gap = (json_wall - header_wall).total_seconds()
    offset = edgar.new_york_instant(header_wall).astimezone(trial.NEW_YORK).utcoffset()
    if gap == 0:
        return "json_reads_new_york"
    if offset is not None and gap == -offset.total_seconds():
        return "json_reads_utc"
    return "other"


def probe_company(cik: str, main: Path, submissions: Path, headers: Path, bounds: Bounds) -> dict[str, Any]:
    """Per-class counts for one company's qualifying filings with a header on disk, and the file's verdict."""
    payload = json.loads(main.read_text())
    contents = [payload] + [json.loads((submissions / name).read_text())
                            for name in edgar.listed_pages(payload, cik, main.name) if (submissions / name).is_file()]
    counts: Counter[str] = Counter()
    first: dict[str, str] = {}
    for content in contents:
        columns = edgar.submission_columns(content, cik)
        edgar.scan_dates(cik, columns)
        for row in edgar.qualifying_rows(columns, bounds.forms, bounds.items, bounds.first_day, bounds.last_day):
            accession = str(columns["accessionNumber"][row])
            path = headers / edgar.header_file_name(accession)
            if not path.is_file():
                counts["without_header"] += 1
                continue
            header = edgar.header_acceptance(path.read_bytes().decode("utf-8", errors="replace"), accession)
            label = classify(str(columns["acceptanceDateTime"][row]), header)
            counts[label] += 1
            first.setdefault(label, accession)
    seen = [label for label in CLASSES if counts[label]]
    verdict = ("no_headers" if not seen else "utc" if seen == ["json_reads_utc"]
               else "new_york" if seen == ["json_reads_new_york"] else "mixed")
    return dict(cik=cik, verdict=verdict, counts=dict(sorted(counts.items())), example_accession=first)


def probe(submissions: Path, headers: Path, bounds: Bounds, *, sample: int, seed: int) -> dict[str, Any]:
    """A seeded sample of company files, each probed; the overall tally by verdict and by filing class."""
    mains = {str(int(match.group(1))): path for path in sorted(submissions.iterdir())
             if (match := edgar.MAIN_FILE.fullmatch(path.name)) is not None}
    if not mains:
        raise ValueError(f"no submissions main files in {submissions}")
    chosen = sorted(random.Random(seed).sample(sorted(mains, key=int), min(sample, len(mains))), key=int)
    companies = [probe_company(cik, mains[cik], submissions, headers, bounds) for cik in chosen]
    filings: Counter[str] = Counter()
    for company in companies:
        filings.update(company["counts"])
    return dict(sample=len(chosen), files_available=len(mains), seed=seed, first_day=bounds.first_day,
                last_day=bounds.last_day, verdicts=dict(sorted(Counter(c["verdict"] for c in companies).items())),
                filings=dict(sorted(filings.items())), companies=companies, prices_read=False,
                other_share=(filings["other"] / sum(filings[k] for k in CLASSES)) if sum(filings[k] for k in CLASSES) else 0.0,
                reading=("IR1 is new_york_wall_time (header times). This probe checks that reading: the JSON clock should "
                         "sit on the header time or 4 or 5 hours after it; a high other_share means the header layout "
                         "or its time zone needs another look before the full fetch."))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True, help="forms, items and the release-history dates")
    parser.add_argument("--submissions-dir", type=Path, required=True)
    parser.add_argument("--header-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="the report (outside every git checkout)")
    parser.add_argument("--sample", type=int, default=50, help="company files to probe")
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    bounds = contract_bounds(json.loads((root / args.contract).resolve().read_text()), root)
    target = args.output.resolve()
    outside_every_checkout(target.parent)
    if args.sample < 1:
        raise ValueError("--sample must be at least 1")
    report = probe(args.submissions_dir.resolve(), args.header_dir.resolve(), bounds, sample=args.sample, seed=args.seed)
    write_json(target, report)
    LOGGER.info("EARNINGS_TRIAL_EDGAR_PROBED", extra=dict(sample=report["sample"], **report["verdicts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
