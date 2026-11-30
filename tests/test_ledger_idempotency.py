import logging
from datetime import UTC, datetime
from pathlib import Path

from ai_trading.oms.ledger import LedgerEntry, OrderLedger, deterministic_client_order_id


def test_ledger_idempotency(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = OrderLedger(str(path), lookback_hours=24.0)
    client_order_id = deterministic_client_order_id(
        salt="seed",
        symbol="AAPL",
        bar_ts="2024-01-01T10:00:00Z",
        side="buy",
        qty=10,
        limit_price=100.0,
    )
    entry = LedgerEntry(
        client_order_id=client_order_id,
        symbol="AAPL",
        bar_ts="2024-01-01T10:00:00Z",
        qty=10,
        side="buy",
        limit_price=100.0,
        ts=datetime.now(UTC).isoformat(),
        broker_order_id="oid",
        status="submitted",
    )
    ledger.record(entry)
    reloaded = OrderLedger(str(path), lookback_hours=24.0)
    assert reloaded.seen_client_order_id(client_order_id)


def test_ledger_row_carries_sent_order_fields(tmp_path):
    import json

    path = tmp_path / "ledger.jsonl"
    ledger = OrderLedger(str(path), lookback_hours=24.0)
    ledger.record(
        LedgerEntry(
            client_order_id="cid-sent",
            symbol="MSFT",
            bar_ts="2026-11-20T15:00:00+00:00",
            qty=1.0,
            side="buy",
            limit_price=484.47,
            ts=datetime.now(UTC).isoformat(),
            requested_qty=32.0,
            limit_price_source="broker_order",
        )
    )
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["qty"] == 1.0
    assert row["limit_price"] == 484.47
    assert row["requested_qty"] == 32.0
    assert row["limit_price_source"] == "broker_order"


def test_ledger_record_permission_error_is_logged(monkeypatch, tmp_path, caplog):
    path = tmp_path / "ledger.jsonl"
    ledger = OrderLedger(str(path), lookback_hours=24.0)
    entry = LedgerEntry(
        client_order_id="cid-1",
        symbol="AAPL",
        bar_ts="2024-01-01T10:00:00Z",
        qty=1.0,
        side="buy",
        limit_price=100.0,
        ts=datetime.now(UTC).isoformat(),
    )

    def _deny_open(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "open", _deny_open)
    with caplog.at_level(logging.WARNING):
        ledger.record(entry)

    assert not ledger.seen_client_order_id("cid-1")
    assert any(record.getMessage() == "LEDGER_RECORD_FAILED" for record in caplog.records)
