"""Offline parser: Sharadar TICKERS and SEP exports already on local disk to the runner's ``securities`` and ``prices``.

It never downloads anything and holds no download code. It reads two CSV exports from a local data
directory, which inside the repository must sit under the git-ignored ``data/`` or ``artifacts/``,
and writes, into a directory outside every git checkout, ``securities.csv`` (``SECURITY_COLUMNS``), ``prices.csv`` (``PRICE_COLUMNS``) and
``sharadar_provenance.json``, the provenance record (``trial.input_provenance``) the runner verifies.

Each reading of the exports sits behind one named object, tested on synthetic fixtures only:
``TICKERS_COLUMNS`` and ``securities_from_tickers`` (one row per stock-price security, keyed by
``permaticker``, ticker unique), ``cik_from_secfilings`` (TICKERS has no CIK column; per vendor
documentation the ``secfilings`` link carries the CIK), the contract's
``input_readings.sharadar_sep_columns`` (which SEP column holds which close and volume) and
``as_traded_volume``. The column names, the ``table`` label, the link's shape and the split
behaviour of ``close``, ``closeunadj`` and ``volume`` were checked structurally against a real export on
December 5, 2026.

Per vendor documentation a TICKERS export is a snapshot with one row per security, its last recorded
ticker, category, exchange and sector, and no dated history of them. Under the owner's ruling of
December 5, 2026 the securities it yields are declared ``dated_existence_last_recorded_attributes``:
one row per security, valid from its first price date, closed on its last price date when it was
delisted by development end, carrying its last recorded attributes over its whole life. The runner
carries that limitation into every result. The snapshot is taken on its export day, so it can hold
dates after development end, holdout dates included; only the first and last price dates are read,
and only to compare them with development end, so no such date reaches the output:

* a security first priced after development end is left out (counted);
* a security delisted after development end was still trading on it, so its row stays open (counted);
* a security not marked delisted whose last price falls before development end also stays open (counted):
  the runner sees its missing bars, not a delisting.

Per the same documentation SEP volume is split-adjusted and SEP has no as-traded volume column, so
volume is never read as traded: it is always rebuilt, by the method the contract's
``input_readings.as_traded_volume_rebuild`` names (only ``split_adjusted_rescaled_by_close_ratio`` is
implemented), and declared as rebuilt. The adjusted close follows ``prices.return_basis`` (OD13).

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
MASTER_BASIS = trial.DATED_EXISTENCE
VOLUME_REBUILDS = ("split_adjusted_rescaled_by_close_ratio",)
# The export's columns read here, and the ``table`` label of stock-price rows (vendor documentation lists
# fundamentals, stocks, funds, insiders and holdings_investor; the SEP rows are labelled ``stocks``).
TICKERS_COLUMNS = ("table", "permaticker", "ticker", "category", "exchange", "sector", "isdelisted", "firstpricedate",
                   "lastpricedate", "secfilings")
PRICE_TABLE = "stocks"
SEP_KEYS = ("ticker", "date")
CIK_IN_LINK = re.compile(r"[?&]CIK=(\d{1,10})(?:&|$)", re.IGNORECASE)


@dataclass(frozen=True)
class SharadarSettings:
    """What the parser needs; the open readings have no default."""

    price_history_start: str
    development_end: str
    holdout: tuple[str, str]
    return_basis: str
    volume_rebuild: str
    sep_columns: tuple[tuple[str, str], ...]
    tickers_file: str
    prices_file: str
    contract_sha256: str

    def __post_init__(self) -> None:
        if self.return_basis not in trial.SHARADAR_RETURN_COLUMN:
            raise ValueError(f"return_basis is open (OD13) and must be one of {', '.join(trial.SHARADAR_RETURN_COLUMN)}")
        if self.volume_rebuild not in VOLUME_REBUILDS:
            raise ValueError("as_traded_volume_rebuild is an open owner decision (SEP volume is split-adjusted) and must "
                             f"be one of {', '.join(VOLUME_REBUILDS)}")
        expected = trial.SHARADAR_SEP_COLUMNS | {"close_adjusted": trial.SHARADAR_RETURN_COLUMN[self.return_basis]}
        if dict(self.sep_columns) != expected:
            raise ValueError(f"sharadar_sep_columns must be {expected}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.contract_sha256):
            raise ValueError("contract_sha256 must be the sha256 of the contract the inputs are parsed for")
        if not self.price_history_start <= self.development_end < self.holdout[0]:
            raise ValueError("price_history_start must not follow development_end, which must fall before the holdout")


def settings_from_contract(contract: dict[str, Any], root: Path, *, tickers_file: str, prices_file: str) -> SharadarSettings:
    """Dates, the return basis and the input readings from the validated contract, the holdout from
    ``<root>/config/research_reset.json``."""
    holdout = trial.policy_holdout(root)
    trial.check_contract_holdout(contract, holdout)
    spec = trial.contract_spec(contract)
    return SharadarSettings(price_history_start=spec.price_history_start, development_end=spec.development_end,
                            holdout=holdout, return_basis=spec.return_basis, volume_rebuild=spec.volume_rebuild,
                            sep_columns=spec.sep_columns, tickers_file=tickers_file, prices_file=prices_file,
                            contract_sha256=trial.contract_hash(contract))


def cik_from_secfilings(link: Any) -> str:
    """The SEC company id as the ``CIK=`` query value of the ``secfilings`` link; blank when absent."""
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
    marked = rows.isdelisted.astype(str) == "Y"
    delisted = marked & (last != "") & (last <= settings.development_end)
    counts["securities_delisted_after_development_end_kept_open"] += int((marked & ~delisted).sum())
    counts["securities_not_delisted_last_priced_before_development_end_kept_open"] += int(
        (~marked & (last != "") & (last < settings.development_end)).sum())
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
    """As-traded volume rebuilt from SEP's split-adjusted volume; the column is never taken as traded.

    ``split_adjusted_rescaled_by_close_ratio`` undoes later splits with the split-adjusted close over the as-traded
    close; rounding of the closes carries into the result."""
    columns = dict(settings.sep_columns)
    if settings.volume_rebuild != "split_adjusted_rescaled_by_close_ratio":
        raise ValueError(f"as_traded_volume_rebuild {settings.volume_rebuild!r} is not implemented")
    return (chunk[columns["split_adjusted_volume"]].astype(float) * chunk[columns["split_adjusted_close"]].astype(float)
            / chunk[columns["close_unadjusted"]].astype(float))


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
    """Runner price rows, chunk by chunk, after the date scan; a ticker missing from TICKERS is an error. Only a blank
    field is missing: a ticker such as ``NA`` or ``NULL`` is a ticker, not a missing value."""
    header = list(pd.read_csv(path, nrows=0).columns)
    columns = dict(settings.sep_columns)
    needed = list(dict.fromkeys([*SEP_KEYS, *(columns[key] for key in sorted(columns))]))
    absent = [c for c in needed if c not in header]
    if absent:
        raise ValueError(f"SEP export lacks columns:{','.join(absent)}")
    scan_price_dates(path, settings)
    for chunk in pd.read_csv(path, usecols=needed, dtype={"ticker": str, "date": str}, keep_default_na=False,
                             na_values=[""], chunksize=trial.CHUNK_ROWS):
        counts["sep_rows_read"] += len(chunk)
        early = chunk["date"] < settings.price_history_start
        counts["sep_dropped_before_price_history_start"] += int(early.sum())
        chunk = chunk[~early]
        security = chunk.ticker.map(ids)
        if security.isna().any():
            raise ValueError(f"SEP ticker missing from the TICKERS {PRICE_TABLE} rows:{chunk.ticker[security.isna()].iloc[0]}")
        counts["sep_rows_written"] += len(chunk)
        yield pd.DataFrame(dict(security_id=security, session=chunk["date"],
                                close_unadjusted=chunk[columns["close_unadjusted"]].astype(float),
                                volume_unadjusted=as_traded_volume(chunk, settings),
                                close_adjusted=chunk[columns["close_adjusted"]].astype(float)))[trial.PRICE_COLUMNS]


def write_inputs(data_dir: Path, output_dir: Path, settings: SharadarSettings, *, root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Write ``securities.csv``, ``prices.csv`` and ``sharadar_provenance.json``; nothing is fetched."""
    source = trial.local_data_directory(data_dir, root)
    out = trial.outside_every_checkout(output_dir)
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
    provenance = trial.input_provenance(
        adapter=trial.SHARADAR_ADAPTER, contract_sha256=settings.contract_sha256,
        outputs={"securities": out / "securities.csv", "prices": out / "prices.csv"},
        declarations={"securities": dict(securities_master_basis=MASTER_BASIS),
                      "prices": dict(close_unadjusted="as_traded", volume_unadjusted=f"as_traded_rebuilt_by:{settings.volume_rebuild}",
                                     close_adjusted=settings.return_basis)},
        readings=dict(sharadar_sep_columns=dict(settings.sep_columns), as_traded_volume_rebuild=settings.volume_rebuild),
        details=dict(source_format="sharadar_tickers_and_sep_csv", source_sha256=hashes,
                     price_history_start=settings.price_history_start, development_end=settings.development_end,
                     holdout=list(settings.holdout), tickers_rows_read=counts["tickers_rows_read"],
                     securities_written=counts["tickers_rows_written"], tickers_rows_dropped=_balance(counts, "tickers"),
                     securities_without_cik=counts["securities_without_cik"],
                     securities_delisted_after_development_end_kept_open=counts[
                         "securities_delisted_after_development_end_kept_open"],
                     securities_not_delisted_last_priced_before_development_end_kept_open=counts[
                         "securities_not_delisted_last_priced_before_development_end_kept_open"],
                     sep_rows_read=counts["sep_rows_read"],
                     price_rows_written=counts["sep_rows_written"], sep_rows_dropped=_balance(counts, "sep"),
                     securities_by_label=label_counts(securities)))
    write_json(out / "sharadar_provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-root", type=Path, required=True,
                        help="the git top-level of the running code; holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True,
                        help="the contract: price window, prices.return_basis and input_readings")
    parser.add_argument("--data-dir", type=Path, required=True, help="local Sharadar exports (git-ignored)")
    parser.add_argument("--output-dir", type=Path, required=True, help="where the runner inputs are written (outside every git checkout)")
    parser.add_argument("--tickers-file", required=True, help="TICKERS export file name inside --data-dir")
    parser.add_argument("--prices-file", required=True, help="SEP export file name inside --data-dir")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    settings = settings_from_contract(contract, root, tickers_file=args.tickers_file, prices_file=args.prices_file)
    provenance = write_inputs(args.data_dir, args.output_dir, settings, root=root)
    LOGGER.info("EARNINGS_TRIAL_SHARADAR_PARSED", extra={k: v for k, v in provenance["details"].items() if isinstance(v, int | str)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
