"""Offline parser: a Sharadar fund-prices export already on local disk to the earnings runner's ``benchmark``.

It never downloads anything and holds no download code. It reads one CSV export of the vendor's fund-prices
table (the ``funds`` table; per vendor documentation its ``closeadj`` is adjusted for splits, stock dividends,
cash dividends and spinoffs and ``close`` for splits and stock dividends only, as in the stocks table) from a
local data directory, which inside the repository must sit under the git-ignored ``data/`` or ``artifacts/``,
and writes, into a directory outside every git checkout, ``benchmark.csv`` (``BENCHMARK_COLUMNS``) and ``benchmark_provenance.json``, the provenance record
the runner verifies. The adjusted close is the column the contract's ``prices.return_basis`` (OD13) names, so
the benchmark always carries the same adjustment basis as the stock returns.

The export's dates are scanned alone first: a blank or non-ISO date, a row inside the research holdout or
any row after development end stops the parse before any price is read. Rows of other tickers and rows before
the price history start are dropped and counted. The benchmark must then have exactly one row per exchange
session from the price history start to development end: a row on a day that is not a session, a second row
for a session or a missing session stops the parse, as does a close that is not a positive number.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.registered_strategy_trial import digest, write_json

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
KEYS = ("ticker", "date")


@dataclass(frozen=True)
class FundsSettings:
    """What the parser needs, all from the contract and the research policy."""

    symbol: str
    price_history_start: str
    development_end: str
    holdout: tuple[str, str]
    return_basis: str
    sessions: tuple[str, ...]
    funds_file: str
    contract_sha256: str

    def __post_init__(self) -> None:
        if self.return_basis not in trial.SHARADAR_RETURN_COLUMN:
            raise ValueError(f"return_basis (OD13) must be one of {', '.join(trial.SHARADAR_RETURN_COLUMN)}")
        if not self.symbol:
            raise ValueError("the benchmark symbol is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.contract_sha256):
            raise ValueError("contract_sha256 must be the sha256 of the contract the benchmark is parsed for")
        if not self.price_history_start <= self.development_end < self.holdout[0]:
            raise ValueError("price_history_start must not follow development_end, which must fall before the holdout")
        if not self.sessions or list(self.sessions) != sorted(set(self.sessions)):
            raise ValueError("sessions must be the exchange sessions in order, each once")
        if self.sessions[0] < self.price_history_start or self.sessions[-1] > self.development_end:
            raise ValueError("sessions must lie between price_history_start and development_end")

    @property
    def column(self) -> str:
        return trial.SHARADAR_RETURN_COLUMN[self.return_basis]


def settings_from_contract(contract: dict[str, Any], root: Path, *, funds_file: str) -> FundsSettings:
    """Symbol, dates and the return basis from the validated contract, the holdout from
    ``<root>/config/research_reset.json``, and the sessions from the exchange calendar (its rule-based fallback is
    refused)."""
    holdout = trial.policy_holdout(root)
    trial.check_contract_holdout(contract, holdout)
    spec = trial.contract_spec(contract)
    sessions = tuple(day for day in trial.session_calendar(contract).sessions if day >= spec.price_history_start)
    return FundsSettings(symbol=spec.benchmark_symbol, price_history_start=spec.price_history_start,
                         development_end=spec.development_end, holdout=holdout, return_basis=spec.return_basis,
                         sessions=sessions, funds_file=funds_file, contract_sha256=trial.contract_hash(contract))


def scan_dates(path: Path, settings: FundsSettings) -> None:
    """Read the dates alone: a blank or non-ISO date, a holdout row or a row after development end stops the parse."""
    for chunk in pd.read_csv(path, usecols=["date"], dtype=str, keep_default_na=False, na_values=[""],
                             chunksize=trial.CHUNK_ROWS):
        days = trial.strict_dates(chunk["date"], "funds.date", kind="date", required=True)
        trial.refuse_holdout_rows(days, settings.holdout, "funds.date")
        late = days[days > settings.development_end]
        if len(late):
            raise ValueError(f"funds row dated after development_end {settings.development_end}:{late.iloc[0]}; "
                             "re-export the table bounded by that date")


def benchmark_rows(path: Path, settings: FundsSettings, counts: Counter[str]) -> pd.DataFrame:
    """The benchmark's rows after the date scan: one per session, each with a positive finite close."""
    header = list(pd.read_csv(path, nrows=0).columns)
    absent = [c for c in (*KEYS, settings.column) if c not in header]
    if absent:
        raise ValueError(f"funds export lacks columns:{','.join(absent)}")
    scan_dates(path, settings)
    kept = []
    for chunk in pd.read_csv(path, usecols=[*KEYS, settings.column], dtype={"ticker": str, "date": str},
                             keep_default_na=False, na_values=[""], chunksize=trial.CHUNK_ROWS):
        counts["rows_read"] += len(chunk)
        other = chunk.ticker != settings.symbol
        early = ~other & (chunk.date < settings.price_history_start)
        counts["dropped_other_symbols"] += int(other.sum())
        counts["dropped_before_price_history_start"] += int(early.sum())
        kept.append(chunk[~(other | early)])
    rows = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=[*KEYS, settings.column])
    sessions = set(settings.sessions)
    off = rows.date[~rows.date.isin(sessions)]
    if len(off):
        raise ValueError(f"{settings.symbol} row on a day that is not an exchange session:{off.iloc[0]}")
    if rows.date.duplicated().any():
        raise ValueError(f"{settings.symbol} has more than one row for session {rows.date[rows.date.duplicated()].iloc[0]}")
    missing = sorted(sessions - set(rows.date))
    if missing:
        raise ValueError(f"{settings.symbol} lacks {len(missing)} exchange session(s) between {settings.price_history_start} "
                         f"and {settings.development_end}, e.g. {missing[0]}")
    closes = pd.to_numeric(rows[settings.column], errors="coerce")
    bad = rows.date[~closes.map(lambda v: math.isfinite(v) and v > 0)]
    if len(bad):
        raise ValueError(f"{settings.symbol} {settings.column} is not a positive number on {bad.iloc[0]}")
    counts["rows_written"] += len(rows)
    out = pd.DataFrame(dict(symbol=settings.symbol, session=rows.date, close_adjusted=closes.astype(float)))
    return out.sort_values("session", kind="stable").reset_index(drop=True)[trial.BENCHMARK_COLUMNS]


def write_benchmark(data_dir: Path, output_dir: Path, settings: FundsSettings, *, root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Write ``benchmark.csv`` and ``benchmark_provenance.json``; nothing is fetched."""
    source = trial.local_data_directory(data_dir, root)
    out = trial.outside_every_checkout(output_dir)
    path = source / settings.funds_file
    if not path.is_file() or path.parent != source:
        raise ValueError(f"funds export must be a file directly inside {source}: {path.name}")
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    before = digest(path)
    rows = benchmark_rows(path, settings, counts)
    if digest(path) != before:
        raise ValueError("funds export changed during the parse")
    dropped = {key[len("dropped_"):]: value for key, value in sorted(counts.items()) if key.startswith("dropped_")}
    if counts["rows_read"] != counts["rows_written"] + sum(dropped.values()):
        raise ValueError(f"funds row accounting does not balance: read {counts['rows_read']}, wrote "
                         f"{counts['rows_written']}, dropped {dropped}")
    target = out / "benchmark.csv"
    rows.to_csv(target, index=False)
    provenance = trial.input_provenance(
        adapter=trial.FUNDS_ADAPTER, contract_sha256=settings.contract_sha256, outputs={"benchmark": target},
        declarations={"benchmark": dict(symbol=settings.symbol, close_adjusted=settings.return_basis)}, readings={},
        details=dict(source_format="sharadar_fund_prices_csv", source_sha256={path.name: before},
                     source_column=settings.column, price_history_start=settings.price_history_start,
                     development_end=settings.development_end, holdout=list(settings.holdout),
                     first_session=str(rows.session.iloc[0]), last_session=str(rows.session.iloc[-1]),
                     rows_read=counts["rows_read"], rows_written=counts["rows_written"], rows_dropped=dropped))
    write_json(out / "benchmark_provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--repository-root", type=Path, required=True,
                        help="the git top-level of the running code; holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True,
                        help="the contract: benchmark symbol, price window and prices.return_basis")
    parser.add_argument("--data-dir", type=Path, required=True, help="local Sharadar exports (never in git)")
    parser.add_argument("--output-dir", type=Path, required=True, help="where benchmark.csv is written (outside every git checkout)")
    parser.add_argument("--funds-file", required=True, help="fund-prices export file name inside --data-dir")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    settings = settings_from_contract(contract, root, funds_file=args.funds_file)
    provenance = write_benchmark(args.data_dir, args.output_dir, settings, root=root)
    LOGGER.info("EARNINGS_TRIAL_BENCHMARK_PARSED",
                extra={k: v for k, v in provenance["details"].items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
