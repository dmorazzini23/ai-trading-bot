"""Incremental paper accounting against synthetic evidence only."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_trading.analytics import paper_session_accounting as accounting

DAY = "2026-12-15"
Row = dict[str, Any]


def _fill(side: str, price: int, time: str) -> Row:
    return {
        "ts": f"{DAY}T{time}:00Z",
        "fill_id": time,
        "account_id": "paper-test",
        "trading_mode": "paper",
        "symbol": "TEST",
        "side": side,
        "qty": 1,
        "fill_price": price,
    }


def _boundary(time: str) -> Row:
    return {
        "timestamp": f"{DAY}T{time}:00Z",
        "account_id": "paper-test",
        "trading_mode": "paper",
        "positions": {},
        "positions_complete": True,
        "positions_read_verified": True,
        "source": "broker_sync",
        "identity_verified": True,
        "invalid_positions": 0,
    }


def _line(row: Row) -> bytes:
    return json.dumps(row).encode()


@pytest.fixture
def evidence(tmp_path: Path) -> tuple[Path, Path, list[Row]]:
    fills = tmp_path / "fills.jsonl"
    boundaries = tmp_path / "boundaries.jsonl"
    history = [_fill("buy", 101, "15:00"), _fill("sell", 103, "20:00")]
    fills.write_bytes(_line(history[0]) + b"\r\n" + _line(history[1]) + b"\n")
    boundaries.write_bytes(_line(_boundary("14:29")) + b"\r" + _line(_boundary("21:01")) + b"\n")
    return fills, boundaries, history


def _report(fills: Path, boundaries: Path, history: list[Row], **kwargs: Any):
    return accounting.paper_session_accounting(
        fills=fills, boundaries=boundaries, history=iter(history), broker_account="paper-test",
        **kwargs,
    )


def test_prepared_report_only_parses_new_evidence(evidence, monkeypatch: pytest.MonkeyPatch):
    fills, boundaries, history = evidence
    decoded = []

    def loads(line: str) -> Row:
        decoded.append(line)
        return json.loads(line)

    monkeypatch.setattr(accounting, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    assert accounting.prepare_paper_session_accounting(fills=fills, boundaries=boundaries)
    assert len(decoded) == 4
    initial, skipped = _report(*evidence)
    assert initial[DAY]["gross_pnl"] == 2 and not skipped
    assert len(decoded) == 4

    # New evidence can arrive out of timestamp order, including on an already matched day.
    late = [_fill("buy", 104, "14:45"), _fill("sell", 105, "19:00")]
    with fills.open("ab") as stream:
        stream.write(b"\n".join(map(_line, late)) + b"\n")
    history.extend(late)
    updated, skipped = _report(*evidence)
    assert updated[DAY]["gross_pnl"] == 3 and updated[DAY]["fill_count"] == 4 and not skipped
    assert len(decoded) == 6

    # The caller's ledger is always read again, even after an identical file read.
    history[-1] = {**history[-1], "fill_price": 106}
    assert _report(*evidence) == ({}, {DAY: "trade_history_disagrees"})
    assert len(decoded) == 6


def test_corrections_partial_rows_and_replacement_invalidate(evidence, tmp_path: Path):
    fills, boundaries, history = evidence
    assert _report(*evidence)[0][DAY]["gross_pnl"] == 2
    seen = fills.stat()
    before = fills.read_bytes()
    after = before.replace(b'"fill_price": 103', b'"fill_price": 105')
    with fills.open("r+b") as stream:
        stream.write(after)
    os.utime(fills, ns=(seen.st_atime_ns, seen.st_mtime_ns))
    assert _report(*evidence) == ({}, {DAY: "trade_history_disagrees"})
    history[-1] = {**history[-1], "fill_price": 105}
    assert _report(*evidence)[0][DAY]["gross_pnl"] == 4

    # A valid final row need not end in a newline. A subsequent append can invalidate it.
    opening = _line(_boundary("14:29"))
    closing = _line(_boundary("21:01"))
    boundaries.write_bytes(opening + b"\n" + closing[:-1])
    unreadable = ({}, {"source": "unreadable_session_evidence"})
    assert _report(*evidence) == unreadable
    with boundaries.open("ab") as stream:
        stream.write(closing[-1:])
    assert _report(*evidence)[0][DAY]["gross_pnl"] == 4
    with boundaries.open("ab") as stream:
        stream.write(b"x")
    assert _report(*evidence) == unreadable

    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(opening)
    replacement.replace(boundaries)
    assert _report(*evidence) == ({}, {DAY: "awaiting_close_observation"})
    fills.write_bytes(b"")
    assert _report(*evidence, only_day=DAY) == ({}, {DAY: "history_without_fills"})


def test_malformed_outside_selected_day_is_still_unreadable(evidence, monkeypatch):
    def unexpected(_path):
        pytest.fail("single-day reports must not populate full-history checkpoints")

    monkeypatch.setattr(accounting._FILL_EVIDENCE, "read", unexpected)
    monkeypatch.setattr(accounting._BOUNDARY_EVIDENCE, "read", unexpected)
    _, boundaries, _ = evidence
    assert _report(*evidence, only_day=DAY)[0][DAY]["gross_pnl"] == 2
    with boundaries.open("ab") as stream:
        stream.write(b'{"timestamp": "2026-12-16T20:00:00Z"}\n[]\n')
    assert _report(*evidence, only_day=DAY) == ({}, {"source": "unreadable_session_evidence"})


def test_checkpoint_limit_does_not_limit_report_rows(evidence, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(accounting, "_MAX_CHECKPOINT_BYTES", 1)
    fold = accounting._evidence_fold("ts")
    monkeypatch.setattr(accounting, "_FILL_EVIDENCE", fold)
    fills, boundaries, _ = evidence
    assert not accounting.prepare_paper_session_accounting(fills=fills, boundaries=boundaries)
    monkeypatch.setattr(accounting._BOUNDARY_EVIDENCE, "read", lambda path: pytest.fail("oversize index"))
    assert _report(*evidence)[0][DAY]["gross_pnl"] == 2
    assert fold._checkpoint is None
