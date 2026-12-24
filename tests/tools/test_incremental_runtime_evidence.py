"""Synthetic regressions for incremental execution evidence reads."""

from datetime import UTC, datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_trading.tools import _incremental_jsonl
from ai_trading.tools import broker_accounting_evidence as broker
from ai_trading.tools import runtime_performance_report as report


def _row(**fields: object) -> bytes:
    return json.dumps(fields).encode("utf-8")


def _append(path: Path, data: bytes) -> None:
    with path.open("ab") as handle:
        handle.write(data)


def test_order_sources_fold_only_new_records_and_revisit_partial_tail(tmp_path, monkeypatch):
    path = tmp_path / "order_events.jsonl"
    live = _row(order_id="first", source="poll", ts="2026-12-23T12:00:00Z")
    backfill = _row(order_id="first", source="backfill", ts="2026-12-23T13:00:00Z")
    tail = _row(order_id="second", source="backfill")
    path.write_bytes(live + b"\r\nmalformed\r[]\n" + tail)
    fold_line = Mock(wraps=report._fold_order_source)
    monkeypatch.setattr(report._ORDER_SOURCE_FOLD, "_fold_line", fold_line)

    expected = {"first": "live", "second": "reconcile_backfill"}
    assert report._build_order_source_lookup(path) == expected
    initial_count = fold_line.call_count
    assert report._build_order_source_lookup(path) == expected
    assert fold_line.call_count == initial_count

    # Appending directly to the valid unterminated row makes only that row invalid.
    _append(path, b"extra\n" + backfill + b"\n")
    assert report._build_order_source_lookup(path) == {"first": "live"}
    assert fold_line.call_count == initial_count + 2


def test_order_sources_invalidate_on_prefix_edits_truncation_and_rotation(tmp_path, monkeypatch):
    # Some filesystems give multiple edits the same ctime within one clock tick.
    actual_signature = _incremental_jsonl._signature

    def coarse_signature(stat):
        return (*actual_signature(stat)[:-1], 0)

    monkeypatch.setattr(_incremental_jsonl, "_signature", coarse_signature)
    path = tmp_path / "order_events.jsonl"
    old = _row(order_id="before", source="poll") + b"\n"
    new = _row(order_id="edited", source="poll") + b"\n"
    padding = b" " * 2048 + b"\n"
    path.write_bytes(old + padding)
    assert report._build_order_source_lookup(path) == {"before": "live"}

    times = path.stat()
    with path.open("r+b") as handle:
        handle.write(new)
    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert coarse_signature(path.stat()) == coarse_signature(times)
    assert report._build_order_source_lookup(path) == {"edited": "live"}

    with path.open("r+b") as handle:
        handle.write(old)
    _append(path, _row(order_id="added", source="poll") + b"\n")
    assert report._build_order_source_lookup(path) == {"before": "live", "added": "live"}

    path.write_bytes(new)
    assert report._build_order_source_lookup(path) == {"edited": "live"}
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(old)
    replacement.replace(path)
    assert report._build_order_source_lookup(path) == {"before": "live"}
    path.unlink()
    with pytest.raises(FileNotFoundError):
        report._build_order_source_lookup(path)


def test_order_sources_retry_if_file_is_replaced_during_read(tmp_path, monkeypatch):
    path = tmp_path / "order_events.jsonl"
    path.write_bytes(_row(order_id="old", source="poll") + b"\n")
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(_row(order_id="current", source="poll") + b"\n")

    def fold(selected, line):
        if replacement.exists():
            replacement.replace(path)
        report._fold_order_source(selected, line)

    monkeypatch.setattr(report._ORDER_SOURCE_FOLD, "_fold_line", fold)
    assert report._build_order_source_lookup(path) == {"current": "live"}
    _append(path, b"\xff\n")
    with pytest.raises(UnicodeDecodeError):
        report._build_order_source_lookup(path)


def _boundary(timestamp: str, *, account: str = "paper") -> bytes:
    return _row(
        timestamp=timestamp,
        account_id=account,
        trading_mode="paper",
        positions={},
        positions_complete=True,
        invalid_positions=0,
        identity_verified=True,
        source="broker_sync",
    )


class _PaperClient:
    def get_account(self):
        return SimpleNamespace(id="paper")

    def get_all_positions(self):
        return []

    def get(self, path, *, data):
        assert path == "/account/activities"
        assert "after" in data
        return []


def test_position_boundary_reparses_tail_checks_history_and_resets_session(tmp_path):
    path = tmp_path / "broker_position_boundaries.jsonl"
    old = _boundary("2026-12-22T14:28:00Z")
    newer = _boundary("2026-12-22T14:29:00Z")
    equal = _boundary("2026-12-22T14:29:00Z", account="other")
    tomorrow = _boundary("2026-12-23T14:27:00Z")
    before_open = datetime(2026, 12, 22, 14, 29, tzinfo=UTC)
    after_open = datetime(2026, 12, 22, 15, tzinfo=UTC)
    after_next_open = datetime(2026, 12, 23, 15, tzinfo=UTC)

    def capture(now: datetime) -> dict:
        output = broker.capture_paper_position_gate_evidence(
            _PaperClient(), boundaries_path=path, output_dir=tmp_path / "evidence", now=now
        )
        return json.loads(output.read_text(encoding="utf-8"))

    fragment_at = len(newer) // 2
    path.write_bytes(old + b"\n" + newer[:fragment_at])
    with pytest.raises(ValueError, match="prior same-day pre-open"):
        capture(before_open)
    with pytest.raises(ValueError, match="log is malformed"):
        capture(after_open)
    _append(path, newer[fragment_at:] + b"\n" + equal + b"\n" + tomorrow)
    assert capture(after_open)["opening"]["timestamp"] == "2026-12-22T14:29:00Z"
    assert capture(after_next_open)["opening"]["timestamp"] == "2026-12-23T14:27:00Z"

    with path.open("r+b") as handle:
        handle.write(b"[" + old[1:])
    _append(path, b"\n")
    with pytest.raises(ValueError, match="log is malformed"):
        capture(after_next_open)

    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(old)
    replacement.replace(path)
    with pytest.raises(ValueError, match="boundary missing"):
        capture(after_next_open)
    assert capture(after_open)["opening"]["timestamp"] == "2026-12-22T14:28:00Z"


def test_position_boundary_append_validates_only_new_rows(tmp_path, monkeypatch):
    path = tmp_path / "broker_position_boundaries.jsonl"
    today = datetime(2026, 12, 22, 15, tzinfo=UTC)
    path.write_bytes(_boundary("2026-12-22T14:27:00Z") + b"\n")

    def capture():
        return broker.capture_paper_position_gate_evidence(
            _PaperClient(), boundaries_path=path, output_dir=tmp_path / "evidence", now=today
        )

    capture()
    fold = broker._preopen_boundary_fold(
        datetime(2026, 12, 22, 5, tzinfo=UTC), datetime(2026, 12, 22, 14, 30, tzinfo=UTC)
    )
    fold_line = Mock(wraps=fold._fold_line)
    monkeypatch.setattr(fold, "_fold_line", fold_line)
    capture()
    fold_line.assert_not_called()
    _append(path, _boundary("2026-12-22T14:28:00Z") + b"\n")
    output = capture()
    assert json.loads(output.read_text(encoding="utf-8"))["opening"]["timestamp"] == (
        "2026-12-22T14:28:00Z"
    )
    fold_line.assert_called_once()
    _append(path, b'{"timestamp": "2026-12-22"}\n')
    with pytest.raises(ValueError, match="timestamp is invalid"):
        capture()
