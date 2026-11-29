"""Offline parser: Sharadar TICKERS and SEP exports already on local disk to the runner's ``securities`` and ``prices``.

It never downloads anything and holds no download code. It reads two CSV exports from a local data
directory, which inside the repository must sit under the git-ignored ``data/`` or ``artifacts/``,
and writes ``securities.csv`` (``SECURITY_COLUMNS``), ``prices.csv`` (``PRICE_COLUMNS``) and
``sharadar_provenance.json`` with the manifest declarations the runner checks.

Each guess about the real exports sits behind one named object, tested only on synthetic fixtures,
and must be verified against real files before registration: ``TICKERS_COLUMNS`` and
``securities_from_tickers`` (one row per SEP security, keyed by ``permaticker``, ticker unique),
``cik_from_secfilings`` (the CIK inside the ``secfilings`` link), ``SEP_COLUMNS`` and
``RETURN_COLUMN`` (which SEP column holds which close) and ``as_traded_volume``.

A TICKERS export has one row per security and no dated history of exchange or category, so the
securities it yields are declared ``static_snapshot``, which the runner refuses: a point-in-time
master is an open item, and its format is unknown. Two further open items are required settings
with no default: ``return_basis`` (OD13: which adjusted close) and ``volume_reading`` (whether the
SEP volume column is as traded, or split-adjusted and rescaled here by the close ratio).

The SEP export's dates are scanned alone first: a row dated inside the research holdout, or after
development end, stops the parse before any price of it is read. Sharadar exports can be bounded
by date at acquisition, so such rows are never dropped quietly.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trading.logging import get_logger
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.registered_strategy_trial import digest, write_json

LOGGER = get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MASTER_BASIS = "static_snapshot"
VOLUME_READINGS = ("column_is_as_traded", "split_adjusted_rescaled_by_close_ratio")
# MUST BE VERIFIED AGAINST REAL FILES: the export's columns and the table code of daily equity prices.
TICKERS_COLUMNS = ("table", "permaticker", "ticker", "category", "exchange", "sector", "isdelisted", "firstpricedate",
                   "lastpricedate", "secfilings")
PRICE_TABLE = "SEP"
SEP_COLUMNS = ("ticker", "date", "close", "closeadj", "closeunadj")
# MUST BE VERIFIED AGAINST REAL FILES (OD13 is open): ``closeadj`` adjusted for splits and dividends,
# ``close`` for splits only, ``closeunadj`` as traded.
RETURN_COLUMN = {"total_return_adjusted_close": "closeadj", "price_return_dividends_omitted": "close"}
CIK_IN_LINK = re.compile(r"[?&]CIK=(\d{1,10})(?:&|$)", re.IGNORECASE)


@dataclass(frozen=True)
class SharadarSettings:
    """What the parser needs; the open readings have no default."""

    price_history_start: str
    development_end: str
    holdout: tuple[str, str]
    return_basis: str
    volume_reading: str
    volume_column: str
    tickers_file: str
    prices_file: str

    def __post_init__(self) -> None:
        if self.return_basis not in RETURN_COLUMN:
            raise ValueError(f"return_basis is open (OD13) and must be one of {', '.join(RETURN_COLUMN)}")
        if self.volume_reading not in VOLUME_READINGS:
            raise ValueError(f"volume_reading is open (Sharadar volume basis) and must be one of {', '.join(VOLUME_READINGS)}")
        if not self.volume_column:
            raise ValueError("volume_column is required")
        if not self.price_history_start <= self.development_end < self.holdout[0]:
            raise ValueError("price_history_start must not follow development_end, which must fall before the holdout")


def settings_from_contract(contract: dict[str, Any], root: Path, *, volume_reading: str, volume_column: str,
                           tickers_file: str, prices_file: str) -> SharadarSettings:
    """Dates and the return basis from the contract, the holdout from ``<root>/config/research_reset.json``."""
    holdout = trial.policy_holdout(root)
    trial.check_contract_holdout(contract, holdout)
    return SharadarSettings(price_history_start=str(trial._get(contract, "price_history_start")),
                            development_end=str(trial._get(contract, "development_end")), holdout=holdout,
                            return_basis=str(trial._get(contract, "prices.return_basis")), volume_reading=volume_reading,
                            volume_column=volume_column, tickers_file=tickers_file, prices_file=prices_file)


def cik_from_secfilings(link: Any) -> str:
    """MUST BE VERIFIED AGAINST REAL FILES: the SEC company id as the ``CIK=`` query value of the link; blank when absent."""
    if link is None or (isinstance(link, float) and np.isnan(link)):
        return ""
    match = CIK_IN_LINK.search(str(link))
    return str(int(match.group(1))) if match else ""


def securities_from_tickers(frame: pd.DataFrame, settings: SharadarSettings, counts: Counter[str]) -> pd.DataFrame:
    """One runner row per SEP security. ``valid_to`` is the last price date of a delisted security, and empty for one
    still trading on development end; a security first priced after development end is left out (dates only)."""
    missing = [c for c in TICKERS_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"TICKERS export lacks columns:{','.join(missing)}")
    counts["tickers_rows_read"] += len(frame)
    rows = frame[frame["table"].astype(str) == PRICE_TABLE]
    counts["tickers_dropped_other_tables"] += len(frame) - len(rows)
    if rows.permaticker.duplicated().any():
        raise ValueError(f"TICKERS has more than one {PRICE_TABLE} row for permaticker {rows.permaticker[rows.permaticker.duplicated()].iloc[0]}; "
                         "a dated history is not a format this parser knows")
    if rows.ticker.duplicated().any():
        raise ValueError(f"TICKERS ticker {rows.ticker[rows.ticker.duplicated()].iloc[0]} names two {PRICE_TABLE} securities; "
                         "SEP rows could not be joined to one security")
    first = rows.firstpricedate.fillna("").astype(str)
    last = rows.lastpricedate.fillna("").astype(str)
    unpriced = first.str.strip() == ""
    later = ~unpriced & (first > settings.development_end)
    counts["tickers_dropped_without_price_dates"] += int(unpriced.sum())
    counts["tickers_dropped_first_priced_after_development_end"] += int(later.sum())
    rows, first, last = rows[~(unpriced | later)], first[~(unpriced | later)], last[~(unpriced | later)]
    delisted = (rows.isdelisted.astype(str) == "Y") & (last != "") & (last <= settings.development_end)
    out = pd.DataFrame(dict(security_id=rows.permaticker.astype(str), ticker=rows.ticker.astype(str),
                            cik=rows.secfilings.map(cik_from_secfilings), category=rows.category.astype(str),
                            exchange=rows.exchange.astype(str), sector=rows.sector.fillna("").astype(str),
                            valid_from=first, valid_to=np.where(delisted, last, "")))
    counts["securities_without_cik"] += int((out.cik == "").sum())
    counts["tickers_rows_written"] += len(out)
    return out[trial.SECURITY_COLUMNS].reset_index(drop=True)


def label_counts(securities: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Securities written per vendor category and exchange label, so a label the contract misspells shows up."""
    return {column: {str(k): int(v) for k, v in sorted(securities[column].value_counts().items())}
            for column in ("category", "exchange")}


def _balance(counts: Counter[str], prefix: str) -> dict[str, int]:
    """The dropped rows by reason; read must equal written plus dropped, or the parse stops."""
    dropped = {key[len(prefix) + len("_dropped_"):]: value for key, value in sorted(counts.items())
               if key.startswith(f"{prefix}_dropped_")}
    if counts[f"{prefix}_rows_read"] != counts[f"{prefix}_rows_written"] + sum(dropped.values()):
        raise ValueError(f"Sharadar {prefix} row accounting does not balance: read {counts[f'{prefix}_rows_read']}, "
                         f"wrote {counts[f'{prefix}_rows_written']}, dropped {dropped}")
    return dropped


def as_traded_volume(chunk: pd.DataFrame, settings: SharadarSettings) -> pd.Series:
    """MUST BE VERIFIED AGAINST REAL FILES. ``column_is_as_traded`` takes the column as it is;
    ``split_adjusted_rescaled_by_close_ratio`` undoes a later split with the split-adjusted over the as-traded close."""
    volume = chunk[settings.volume_column].astype(float)
    if settings.volume_reading == "column_is_as_traded":
        return volume
    return volume * chunk["close"].astype(float) / chunk["closeunadj"].astype(float)


def scan_ticker_dates(path: Path) -> None:
    """Read the TICKERS price dates alone: a value that is not a strict ISO date stops the parse before any other
    column is read. A blank price date is allowed here (that security is counted and left out)."""
    columns = ["firstpricedate", "lastpricedate"]
    for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, na_values=[""], chunksize=trial.CHUNK_ROWS):
        for column in columns:
            trial.strict_dates(chunk[column], f"TICKERS.{column}", kind="date", required=False)


def scan_price_dates(path: Path, settings: SharadarSettings) -> None:
    """Read the SEP dates alone: a blank or non-ISO date, a holdout row, or any row after development end stops the
    parse before any price is read."""
    for chunk in pd.read_csv(path, usecols=["date"], dtype=str, keep_default_na=False, na_values=[""],
                             chunksize=trial.CHUNK_ROWS):
        days = trial.strict_dates(chunk["date"], "SEP.date", kind="date", required=True)
        trial.refuse_holdout_rows(days, settings.holdout, "SEP.date")
        late = days[days.str[:10] > settings.development_end]
        if len(late):
            raise ValueError(f"SEP row dated after development_end {settings.development_end}:{late.iloc[0]}; "
                             "re-export the table bounded by that date")


def iter_prices(path: Path, settings: SharadarSettings, ids: dict[str, str], counts: Counter[str]) -> Iterator[pd.DataFrame]:
    """Runner price rows, chunk by chunk, after the date scan; a ticker missing from TICKERS is an error."""
    header = list(pd.read_csv(path, nrows=0).columns)
    needed = list(dict.fromkeys([*SEP_COLUMNS, settings.volume_column]))
    absent = [c for c in needed if c not in header]
    if absent:
        raise ValueError(f"SEP export lacks columns:{','.join(absent)}")
    scan_price_dates(path, settings)
    for chunk in pd.read_csv(path, usecols=needed, dtype={"ticker": str, "date": str}, chunksize=trial.CHUNK_ROWS):
        counts["sep_rows_read"] += len(chunk)
        early = chunk["date"] < settings.price_history_start
        counts["sep_dropped_before_price_history_start"] += int(early.sum())
        chunk = chunk[~early]
        security = chunk.ticker.map(ids)
        if security.isna().any():
            raise ValueError(f"SEP ticker missing from the TICKERS {PRICE_TABLE} rows:{chunk.ticker[security.isna()].iloc[0]}")
        counts["sep_rows_written"] += len(chunk)
        yield pd.DataFrame(dict(security_id=security, session=chunk["date"], close_unadjusted=chunk["closeunadj"].astype(float),
                                volume_unadjusted=as_traded_volume(chunk, settings),
                                close_adjusted=chunk[RETURN_COLUMN[settings.return_basis]].astype(float)))[trial.PRICE_COLUMNS]


def write_inputs(data_dir: Path, output_dir: Path, settings: SharadarSettings, *, root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Write ``securities.csv``, ``prices.csv`` and ``sharadar_provenance.json``; nothing is fetched."""
    source = trial.local_data_directory(data_dir, root)
    out = trial.local_data_directory(output_dir, root)
    tickers_path, prices_path = source / settings.tickers_file, source / settings.prices_file
    for path in (tickers_path, prices_path):
        if not path.is_file() or path.parent != source:
            raise ValueError(f"Sharadar export must be a file directly inside {source}: {path.name}")
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    hashes = {path.name: digest(path) for path in (tickers_path, prices_path)}
    scan_ticker_dates(tickers_path)
    securities = securities_from_tickers(pd.read_csv(tickers_path, dtype=str, keep_default_na=False, na_values=[""]),
                                         settings, counts)
    securities.to_csv(out / "securities.csv", index=False)
    ids = dict(zip(securities.ticker, securities.security_id))
    with (out / "prices.csv").open("w") as stream:
        stream.write(",".join(trial.PRICE_COLUMNS) + "\n")
        for chunk in iter_prices(prices_path, settings, ids, counts):
            chunk.to_csv(stream, header=False, index=False)
    if hashes != {path.name: digest(path) for path in (tickers_path, prices_path)}:
        raise ValueError("Sharadar export changed during the parse")
    provenance = dict(adapter="ai_trading/tools/earnings_trial_sharadar.py", source_format="sharadar_tickers_and_sep_csv",
                      network_used=False, source_sha256=hashes, volume_reading=settings.volume_reading,
                      volume_column=settings.volume_column, return_column=RETURN_COLUMN[settings.return_basis],
                      price_history_start=settings.price_history_start, development_end=settings.development_end,
                      holdout=list(settings.holdout), securities=len(securities),
                      output_sha256={name: digest(out / name) for name in ("securities.csv", "prices.csv")},
                      declarations=dict(price_basis=dict(close_unadjusted="as_traded", volume_unadjusted="as_traded",
                                                         close_adjusted=settings.return_basis),
                                        securities_master_basis=MASTER_BASIS),
                      tickers_rows_read=counts["tickers_rows_read"], securities_written=counts["tickers_rows_written"],
                      tickers_rows_dropped=_balance(counts, "tickers"), securities_without_cik=counts["securities_without_cik"],
                      sep_rows_read=counts["sep_rows_read"], price_rows_written=counts["sep_rows_written"],
                      sep_rows_dropped=_balance(counts, "sep"), securities_by_label=label_counts(securities))
    write_json(out / "sharadar_provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-root", type=Path, required=True, help="holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True, help="the contract: price window and prices.return_basis")
    parser.add_argument("--data-dir", type=Path, required=True, help="local Sharadar exports (git-ignored)")
    parser.add_argument("--output-dir", type=Path, required=True, help="where the runner inputs are written (git-ignored)")
    parser.add_argument("--tickers-file", required=True, help="TICKERS export file name inside --data-dir")
    parser.add_argument("--prices-file", required=True, help="SEP export file name inside --data-dir")
    parser.add_argument("--volume-reading", choices=VOLUME_READINGS, required=True)
    parser.add_argument("--volume-column", required=True, help="the SEP column read as volume")
    args = parser.parse_args(argv)
    root = args.repository_root.resolve()
    contract = json.loads((root / args.contract).resolve().read_text())
    settings = settings_from_contract(contract, root, volume_reading=args.volume_reading, volume_column=args.volume_column,
                                      tickers_file=args.tickers_file, prices_file=args.prices_file)
    provenance = write_inputs(args.data_dir, args.output_dir, settings, root=root)
    LOGGER.info("EARNINGS_TRIAL_SHARADAR_PARSED", extra={k: v for k, v in provenance.items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
