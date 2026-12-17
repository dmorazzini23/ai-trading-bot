"""Dated paper cash reports from local evidence, independent of trading gates."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from ai_trading.analytics.paper_session_accounting import paper_session_accounting
from ai_trading.logging import get_logger
from ai_trading.runtime.atomic_io import atomic_write_text
from ai_trading.utils.market_calendar import is_trading_day, session_info

logger = get_logger(__name__)


def publish(runtime: Path, output: Path, now: datetime) -> int:
    """Only publish today's exchange session after its observation window."""
    if now.utcoffset() is None:
        raise ValueError("Time zone required")
    day = now.astimezone(ZoneInfo("America/New_York")).date()
    if not is_trading_day(day):
        return 0
    close = session_info(day).end_utc
    if now < close + timedelta(minutes=15):
        logger.warning("PAPER_CLOSE_TOO_EARLY")
        return 2

    import pyarrow as pa
    import pyarrow.parquet as pq

    key = day.isoformat()
    # A Parquet rewrite or a partial JSONL append can overlap the read.
    # Retry the whole snapshot once, never a failed reconciliation.
    path = runtime / "trade_history.parquet"
    for attempt in range(2):
        if attempt:
            time.sleep(1)
        try:
            before = path.stat()
            with pq.ParquetFile(path) as history:
                sessions, skipped = paper_session_accounting(
                    fills=runtime / "fill_events.jsonl",
                    boundaries=runtime / "broker_position_boundaries.jsonl",
                    history=(row for batch in history.iter_batches() for row in batch.to_pylist()),
                    broker_account=None,
                    only_day=key,
                )
            after = path.stat()
            if (before.st_ino, before.st_mtime_ns, before.st_size) != (
                after.st_ino, after.st_mtime_ns, after.st_size
            ):
                sessions, skipped = {}, {key: "history_changed_during_read"}
            elif skipped.get("source") != "unreadable_session_evidence":
                break
        except (OSError, pa.ArrowException):
            sessions, skipped = {}, {key: "history_read_failed"}
    cash = sessions.get(key)
    reason = skipped.get(key) or skipped.get("source")
    status = "matched" if cash else "unavailable" if reason else "no_fill_records"
    report = {
        "schema_version": 1,
        "source": "paper_close_local_ledgers",
        "session_date": key,
        "session_close": close.isoformat(),
        "generated_at": now.astimezone(UTC).isoformat(),
        "status": status,
        "reason": reason,
        "session_accounting": cash,
    }
    atomic_write_text(
        output / f"paper-close-{key}.json",
        json.dumps(report, sort_keys=True, allow_nan=False) + "\n",
    )
    logger.info("PAPER_CLOSE_REPORT", extra={"session_date": key, "report_status": status, "reason": reason})
    return 1 if reason else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return publish(args.runtime, args.output, datetime.now(UTC))


if __name__ == "__main__":
    raise SystemExit(main())
