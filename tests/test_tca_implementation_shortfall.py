from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ai_trading.analytics.tca import (
    ExecutionBenchmark,
    FillSummary,
    build_tca_record,
    finalize_stale_pending_tca,
    implementation_shortfall_bps,
    reconcile_pending_tca_with_fill,
    resolve_pending_tca_from_fill,
)


def test_fuzzy_fill_match_cannot_compact_another_pending_order(tmp_path):
    now = datetime(2026, 10, 8, 19, 18, tzinfo=UTC)
    pending = {"ts": now.isoformat(), "symbol": "AMZN", "side": "buy", "qty": 1,
               "order_id": "new-order", "client_order_id": "new-client", "pending_event": True, "decision_price": 254.92}
    path = tmp_path / "tca.jsonl"
    path.write_text(json.dumps(pending)+"\n")
    original = path.read_bytes()
    fills = tmp_path / "fills.jsonl"
    fills.write_text(json.dumps({"ts": "2026-10-07T19:27:00Z", "symbol": "AMZN", "side": "buy", "fill_qty": 1, "order_id": "other-order", "client_order_id": "other-client"})+"\n")
    result = finalize_stale_pending_tca(str(path), stale_after_seconds=3600, now=now,
                                       fill_events_path=str(fills), compact_matched_pending=True)
    assert result["compacted_fill_event_matches"] == 0
    assert path.read_bytes() == original


@pytest.mark.parametrize("change", [{}, {"account_id": "other"}, {"trading_mode": "live"},
                                   {"order_id": "other"}, {"client_order_id": "other"},
                                   {"symbol": "MSFT"}, {"side": "sell"}, {"fill_qty": 2},
                                   {"fill_ts": None}, {"fill_ts": datetime(2026, 10, 8, 19, 18, 12)},
                                   {"fill_ts": datetime(2026, 10, 8, 19, 17, tzinfo=UTC)}])
@pytest.mark.parametrize("pending_mode", [None, "paper"])
def test_compacted_request_recovery_requires_native_causal_fill_evidence(tmp_path, change, pending_mode):
    pending = {"ts": "2026-10-08T19:17:38Z", "symbol": "AMZN", "side": "buy", "qty": 1,
               "order_id": "order", "client_order_id": "client", "account_id": "account",
               "trading_mode": pending_mode, "decision_price": 254.92, "pending_event": False, "pending_compacted": True,
               "pending_terminal_nonfill": False, "pending_compaction_kind": "fill_event_fallback_match"}
    path = tmp_path / "tca.jsonl"
    path.write_text(json.dumps(pending)+"\n")
    original = path.read_text().splitlines()[0]
    kwargs = dict(client_order_id="client", order_id="order", account_id="account", trading_mode="paper",
                  symbol="AMZN", side="buy", fill_qty=1, fill_price=254.92, status="filled",
                  fill_ts=datetime(2026, 10, 8, 19, 18, 12, tzinfo=UTC))
    kwargs.update(change)
    success, _ = reconcile_pending_tca_with_fill(str(path), **kwargs)
    # A known conflicting mode is rejected; absent original mode is supplied
    # only by the actual same-account/native-order fill, never by a filename.
    expected = not change or (pending_mode is None and change == {"trading_mode": "live"})
    assert success is expected
    rows = path.read_text().splitlines()
    assert rows[0] == original
    if success:
        resolved = json.loads(rows[-1])
        assert resolved["fill_price"] == 254.92 and resolved["resolved_fill_qty"] == 1
        assert resolved["compacted_request_recovered"] is True
        assert resolved["total_fee_verified"] is False and resolved["fee_amount"] is None
        assert resolved["promotion_eligible"] is False and resolved["fill_latency_ms"] is None
        assert resolved["fill_ts"] == kwargs["fill_ts"].isoformat()
        assert reconcile_pending_tca_with_fill(str(path), **kwargs)[0] is False
    else:
        assert len(rows) == 1


def test_known_native_identity_cannot_resolve_a_different_fuzzy_request(tmp_path):
    path = tmp_path / "tca.jsonl"
    pending = {"ts": "2026-10-08T19:17:38Z", "symbol": "AMZN", "side": "buy", "qty": 1,
               "order_id": "other-order", "client_order_id": "other-client", "pending_event": True,
               "decision_price": 254.92}
    path.write_text(json.dumps(pending)+"\n")
    original = path.read_bytes()
    result = reconcile_pending_tca_with_fill(str(path), order_id="actual-order", client_order_id="actual-client",
        symbol="AMZN", side="buy", fill_qty=1, fill_price=254.92, status="filled",
        fill_ts=datetime(2026, 10, 8, 19, 18, tzinfo=UTC))
    assert result == (False, "pending_record_missing")
    assert path.read_bytes() == original


def test_implementation_shortfall_buy_direction() -> None:
    # Buy worse fill than decision price should be positive cost bps
    value = implementation_shortfall_bps("buy", 100.0, 101.0, fees=0.0, qty=10)
    assert round(value, 6) == 100.0


def test_implementation_shortfall_sell_direction() -> None:
    # Sell worse fill than decision price should also be positive cost bps
    value = implementation_shortfall_bps("sell", 100.0, 99.0, fees=0.0, qty=10)
    assert round(value, 6) == 100.0


def test_implementation_shortfall_cover_direction_is_buy_like() -> None:
    value = implementation_shortfall_bps("buy_to_cover", 100.0, 101.0, fees=0.0, qty=10)
    assert round(value, 6) == 100.0


def test_tca_record_includes_canonical_price_fields() -> None:
    ts = datetime(2025, 1, 1, 14, 30, tzinfo=UTC)
    record = build_tca_record(
        client_order_id="cid-1",
        symbol="AAPL",
        side="buy",
        benchmark=ExecutionBenchmark(
            arrival_price=100.0,
            mid_at_arrival=100.2,
            decision_ts=ts,
            submit_ts=ts,
            first_fill_ts=ts,
        ),
        fill=FillSummary(fill_vwap=100.5, total_qty=10, fees=0.0, status="filled"),
        model_id="ml-main",
        model_version="v1",
        config_snapshot_hash="cfg-1",
        rank_reason="EDGE_RANKED",
        rank_reasons=["EDGE_RANKED", "CAPTURE_OK"],
        broker_order_id="oid-1",
        order_type="limit",
        time_in_force="day",
        session="opening",
        decision_quote_age_ms=150.0,
        decision_spread_bps=2.0,
        regime_profile="balanced",
        execution_profile="balanced",
        market_regime="sideways",
        volatility_regime="low",
        trend_regime="flat",
    )
    assert record["decision_price"] == 100.0
    assert record["submit_price_reference"] == 100.2
    assert record["fill_price"] == 100.5
    assert record["order_side"] == "buy"
    assert record["model_id"] == "ml-main"
    assert record["model_version"] == "v1"
    assert record["config_snapshot_hash"] == "cfg-1"
    assert record["rank_reason"] == "EDGE_RANKED"
    assert record["rank_reasons"] == ["EDGE_RANKED", "CAPTURE_OK"]
    assert record["order_id"] == "oid-1"
    assert record["broker_order_id"] == "oid-1"
    assert record["order_type"] == "limit"
    assert record["time_in_force"] == "day"
    assert record["session"] == "opening"
    assert record["quote_age_ms"] == 150.0
    assert record["spread_bps"] == 2.0
    assert record["execution_profile"] == "balanced"
    assert record["regime_profile"] == "balanced"
    assert record["market_regime"] == "sideways"
    assert record["volatility_regime"] == "low"
    assert record["trend_regime"] == "flat"


def test_resolve_pending_tca_from_fill_updates_pending_fields() -> None:
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    fill_ts = datetime(2026, 3, 13, 15, 0, 2, tzinfo=UTC)
    pending = {
        "client_order_id": "cid-1",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 100.0,
        "qty": 10.0,
        "fees": 0.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 100.0, "submit_ts": submit_ts.isoformat()},
    }

    resolved = resolve_pending_tca_from_fill(
        pending_record=pending,
        fill_price=100.5,
        fill_qty=10.0,
        status="filled",
        fill_ts=fill_ts,
        source="unit_test",
    )

    assert resolved["pending_event"] is False
    assert resolved["pending_resolved"] is True
    assert resolved["fill_price"] == 100.5
    assert resolved["fill_vwap"] == 100.5
    assert resolved["resolved_fill_price"] == 100.5
    assert resolved["fill_latency_ms"] == 2000
    assert resolved["benchmark"]["first_fill_ts"] == fill_ts.isoformat()
    assert resolved["pending_resolved_source"] == "unit_test"


def test_resolve_pending_tca_keeps_cycle_clock_latency_basis_for_new_rows() -> None:
    cycle_ts = datetime(2026, 11, 30, 20, 5, 47, tzinfo=UTC)
    submit_ts = datetime(2026, 11, 30, 20, 5, 57, tzinfo=UTC)
    fill_ts = datetime(2026, 11, 30, 20, 5, 59, tzinfo=UTC)
    pending = {
        "client_order_id": "cid-new",
        "symbol": "AMZN",
        "side": "sell",
        "decision_price": 256.32,
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {
            "mid_at_arrival": 256.69,
            "submit_ts": submit_ts.isoformat(),
            "cycle_ts": cycle_ts.isoformat(),
            "decision_ts": "2026-11-30T20:05:56+00:00",
            "bar_ts": "2026-11-30T20:00:00+00:00",
        },
    }

    resolved = resolve_pending_tca_from_fill(
        pending_record=pending, fill_price=256.98, fill_qty=1.0, status="filled", fill_ts=fill_ts
    )

    assert resolved["fill_latency_ms"] == 12_000
    benchmark = resolved["benchmark"]
    assert benchmark["submit_ts"] == submit_ts.isoformat()
    assert benchmark["cycle_ts"] == cycle_ts.isoformat()
    assert benchmark["decision_ts"] == "2026-11-30T20:05:56+00:00"
    assert benchmark["bar_ts"] == "2026-11-30T20:00:00+00:00"


def test_build_tca_record_bar_and_cycle_times_and_latency_basis() -> None:
    cycle_ts = datetime(2026, 11, 30, 20, 5, 47, tzinfo=UTC)
    submit_ts = datetime(2026, 11, 30, 20, 5, 57, tzinfo=UTC)
    first_fill_ts = datetime(2026, 11, 30, 20, 5, 59, tzinfo=UTC)
    fill = FillSummary(fill_vwap=100.1, total_qty=1.0, fees=0.0, status="filled")

    new_style = build_tca_record(
        client_order_id="cid-new",
        symbol="AAPL",
        side="buy",
        benchmark=ExecutionBenchmark(
            arrival_price=100.0,
            submit_ts=submit_ts,
            first_fill_ts=first_fill_ts,
            bar_ts=datetime(2026, 11, 30, 20, 0, tzinfo=UTC),
            cycle_ts=cycle_ts,
        ),
        fill=fill,
    )
    assert new_style["benchmark"]["bar_ts"] == "2026-11-30T20:00:00+00:00"
    assert new_style["benchmark"]["cycle_ts"] == cycle_ts.isoformat()
    assert new_style["fill_latency_ms"] == 12_000  # measured from cycle_ts

    # Without them (the replay engine's records) the keys stay absent and the
    # latency is measured from submit_ts, as before.
    replay_style = build_tca_record(
        client_order_id="cid-replay",
        symbol="AAPL",
        side="buy",
        benchmark=ExecutionBenchmark(
            arrival_price=100.0, submit_ts=submit_ts, first_fill_ts=first_fill_ts
        ),
        fill=fill,
    )
    assert "bar_ts" not in replay_style["benchmark"]
    assert "cycle_ts" not in replay_style["benchmark"]
    assert "submit_ts_source" not in replay_style["benchmark"]
    assert "submit_attempt_ts" not in replay_style["benchmark"]
    assert replay_style["fill_latency_ms"] == 2_000


def test_build_tca_record_labels_submit_time_source_without_moving_latency() -> None:
    cycle_ts = datetime(2026, 12, 1, 15, 15, 30, tzinfo=UTC)
    submit_attempt_ts = datetime(2026, 12, 1, 15, 15, 42, 700000, tzinfo=UTC)
    broker_send_ts = datetime(2026, 12, 1, 15, 15, 58, 500000, tzinfo=UTC)
    first_fill_ts = datetime(2026, 12, 1, 15, 16, 30, tzinfo=UTC)
    fill = FillSummary(fill_vwap=351.38, total_qty=1.0, fees=0.0, status="filled")

    record = build_tca_record(
        client_order_id="cid-broker-send",
        symbol="AAPL",
        side="buy",
        benchmark=ExecutionBenchmark(
            arrival_price=351.55,
            submit_ts=broker_send_ts,
            first_fill_ts=first_fill_ts,
            cycle_ts=cycle_ts,
            submit_ts_source="engine_broker_send",
            submit_attempt_ts=submit_attempt_ts,
        ),
        fill=fill,
    )

    benchmark = record["benchmark"]
    assert benchmark["submit_ts"] == broker_send_ts.isoformat()
    assert benchmark["submit_ts_source"] == "engine_broker_send"
    assert benchmark["submit_attempt_ts"] == submit_attempt_ts.isoformat()
    # Still measured from the cycle clock, whatever submit_ts holds.
    assert record["fill_latency_ms"] == 60_000

    resolved = resolve_pending_tca_from_fill(
        pending_record={**record, "decision_price": 351.55, "qty": 1.0, "pending_event": True},
        fill_price=351.38,
        fill_qty=1.0,
        status="filled",
        fill_ts=first_fill_ts,
    )
    assert resolved["fill_latency_ms"] == 60_000
    assert resolved["benchmark"]["submit_ts"] == broker_send_ts.isoformat()
    assert resolved["benchmark"]["submit_ts_source"] == "engine_broker_send"
    assert resolved["benchmark"]["submit_attempt_ts"] == submit_attempt_ts.isoformat()


def test_resolve_pending_tca_old_row_measures_latency_from_submit_ts() -> None:
    # Rows written before the recording fixes have no cycle_ts; their
    # submit_ts is the cycle clock, so latency keeps that basis.
    pending = {
        "client_order_id": "cid-old",
        "symbol": "AMZN",
        "side": "buy",
        "decision_price": 100.0,
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {
            "mid_at_arrival": 100.0,
            "decision_ts": "2026-11-20T15:00:00+00:00",
            "submit_ts": "2026-11-20T15:05:30+00:00",
        },
    }

    resolved = resolve_pending_tca_from_fill(
        pending_record=pending,
        fill_price=100.2,
        fill_qty=1.0,
        status="filled",
        fill_ts=datetime(2026, 11, 20, 15, 6, 0, tzinfo=UTC),
    )

    assert resolved["fill_latency_ms"] == 30_000
    assert "cycle_ts" not in resolved["benchmark"]


@pytest.mark.parametrize("fee", [None, 0.0, 0.03])
def test_operational_exit_fill_preserves_unknown_benchmark_and_fee_total(fee) -> None:
    pending = {
        "client_order_id": "eod-1", "account_id": "paper-account",
        "decision_ts": "2026-10-02T19:55:00+00:00",
        "decision_ts_basis": "runtime_eod_flatten_trigger",
        "evidence_type": "operational_exit_request", "promotion_eligible": False,
        "pending_event": True, "fees": None,
    }
    fill_ts = datetime(2026, 10, 2, 19, 55, 1, tzinfo=UTC)
    resolved = resolve_pending_tca_from_fill(
        pending_record=pending, fill_price=251.48, fill_qty=1,
        status="filled", fill_ts=fill_ts, fee_amount=fee, source="broker_stream",
    )
    assert resolved["fill_price"] == 251.48
    assert resolved["account_id"] == "paper-account"
    assert resolved["decision_ts"] == pending["decision_ts"]
    assert resolved["pending_resolved_ts"] == fill_ts.isoformat()
    assert resolved["fees"] == fee
    assert resolved["total_fee_verified"] is False
    assert resolved["promotion_eligible"] is False
    for field in ("decision_price", "arrival_price", "is_bps", "spread_paid_bps", "fill_latency_ms"):
        assert resolved[field] is None
    with pytest.raises(ValueError, match="operational_exit_fill_timestamp_missing"):
        resolve_pending_tca_from_fill(pending_record=pending, fill_price=251.48, fill_qty=1, status="filled")
    ordinary = {**pending, "evidence_type": "model_request", "promotion_eligible": True}
    with pytest.raises(ValueError, match="pending_record_missing_decision_price"):
        resolve_pending_tca_from_fill(pending_record=ordinary, fill_price=251.48, fill_qty=1, status="filled", fill_ts=fill_ts)


def test_operational_exit_partial_fill_can_advance_without_duplicate_or_stale_evidence(tmp_path: Path) -> None:
    path = tmp_path / "tca.jsonl"
    pending = {
        "client_order_id": "eod-1", "pending_event": True,
        "decision_ts_basis": "runtime_eod_flatten_trigger",
        "evidence_type": "operational_exit_request", "promotion_eligible": False,
    }
    path.write_text(json.dumps(pending) + "\n")
    def reconcile(qty, status, second):
        return reconcile_pending_tca_with_fill(
            str(path), client_order_id="eod-1", fill_price=251.48,
            fill_qty=qty, status=status,
            fill_ts=datetime(2026, 10, 2, 19, 55, second, tzinfo=UTC),
        )
    assert reconcile(1, "partially_filled", 1) == (True, "reconciled")
    assert reconcile(1, "partially_filled", 1) == (False, "already_resolved")
    assert reconcile(2, "filled", 0) == (False, "already_resolved")
    assert reconcile(2, "filled", 2) == (True, "reconciled")
    assert reconcile(2, "filled", 2) == (False, "already_resolved")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0] == pending and rows[1]["partial_fill"] is True
    assert rows[2]["resolved_fill_qty"] == 2 and rows[2]["partial_fill"] is False
    assert rows[2]["fees"] is None and rows[2]["promotion_eligible"] is False


def test_resolve_pending_tca_from_fill_cover_slippage_is_not_inverted() -> None:
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    fill_ts = datetime(2026, 3, 13, 15, 0, 2, tzinfo=UTC)
    pending = {
        "client_order_id": "cid-cover",
        "symbol": "AAPL",
        "side": "cover",
        "decision_price": 100.0,
        "qty": 10.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 100.0, "submit_ts": submit_ts.isoformat()},
    }

    resolved = resolve_pending_tca_from_fill(
        pending_record=pending,
        fill_price=101.0,
        fill_qty=10.0,
        status="filled",
        fill_ts=fill_ts,
        source="unit_test",
    )

    assert resolved["is_bps"] == 100.0
    assert resolved["spread_paid_bps"] == 100.0


def test_reconcile_pending_tca_with_fill_appends_resolved_row(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    pending = {
        "ts": submit_ts.isoformat(),
        "client_order_id": "cid-2",
        "order_id": "oid-2",
        "symbol": "MSFT",
        "side": "sell",
        "decision_price": 200.0,
        "qty": 5.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 200.0, "submit_ts": submit_ts.isoformat()},
    }
    path.write_text(json.dumps(pending) + "\n", encoding="utf-8")

    reconciled, reason = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id="cid-2",
        order_id="oid-2",
        fill_price=199.0,
        fill_qty=5.0,
        status="filled",
        fill_ts=datetime(2026, 3, 13, 15, 0, 3, tzinfo=UTC),
        source="unit_test",
    )

    assert reconciled is True
    assert reason == "reconciled"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    resolved = rows[-1]
    assert resolved["pending_event"] is False
    assert resolved["status"] == "filled"
    assert resolved["resolved_fill_price"] == 199.0
    assert resolved["client_order_id"] == "cid-2"


def test_reconcile_pending_tca_disambiguates_children_with_same_correlation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tca_records.jsonl"
    submit_ts = datetime(2026, 7, 21, 15, 0, tzinfo=UTC)
    common = {
        "ts": submit_ts.isoformat(),
        "correlation_id": "opp-shared",
        "symbol": "AAPL",
        "side": "buy",
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {
            "mid_at_arrival": 100.0,
            "submit_ts": submit_ts.isoformat(),
        },
    }
    path.write_text(
        json.dumps(
            {
                **common,
                "client_order_id": "child-1",
                "decision_price": 100.0,
            }
        )
        + "\n"
        + json.dumps(
            {
                **common,
                "client_order_id": "child-2",
                "decision_price": 200.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    reconciled, reason = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id="child-2",
        correlation_id="opp-shared",
        fill_price=198.0,
        fill_qty=1.0,
        status="filled",
        fill_ts=submit_ts,
        symbol="AAPL",
        side="buy",
    )

    assert reconciled is True
    assert reason == "reconciled"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[-1]["client_order_id"] == "child-2"
    assert rows[-1]["decision_price"] == 200.0
    assert rows[-1]["correlation_id"] == "opp-shared"
    assert rows[-1]["fill_based_evidence"] is True


def test_reconcile_pending_tca_with_fill_ignores_already_resolved(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    pending = {
        "ts": submit_ts.isoformat(),
        "client_order_id": "cid-3",
        "order_id": "oid-3",
        "symbol": "NVDA",
        "side": "buy",
        "decision_price": 300.0,
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 300.0, "submit_ts": submit_ts.isoformat()},
    }
    resolved = {
        **pending,
        "pending_event": False,
        "status": "filled",
        "fill_price": 301.0,
        "fill_vwap": 301.0,
    }
    path.write_text(
        json.dumps(pending) + "\n" + json.dumps(resolved) + "\n",
        encoding="utf-8",
    )

    reconciled, reason = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id="cid-3",
        order_id="oid-3",
        fill_price=302.0,
        fill_qty=1.0,
        status="filled",
    )

    assert reconciled is False
    assert reason == "already_resolved"
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2


def test_reconcile_pending_tca_with_fill_supports_fallback_identifiers(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    pending = {
        "ts": submit_ts.isoformat(),
        "broker_order_id": "broker-oid-77",
        "symbol": "META",
        "side": "buy",
        "decision_price": 450.0,
        "qty": 2.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 450.0, "submit_ts": submit_ts.isoformat()},
    }
    path.write_text(json.dumps(pending) + "\n", encoding="utf-8")

    reconciled, reason = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id=None,
        order_id=None,
        fallback_identifiers=["broker-oid-77"],
        symbol="META",
        side="buy",
        fill_price=451.0,
        fill_qty=2.0,
        status="filled",
        fill_ts=datetime(2026, 3, 13, 15, 0, 2, tzinfo=UTC),
        source="unit_test",
    )

    assert reconciled is True
    assert reason == "reconciled"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[-1]["pending_event"] is False
    assert rows[-1]["fill_price"] == 451.0


def test_reconcile_pending_tca_never_resolves_on_correlation_alone(tmp_path: Path) -> None:
    # A fill that carries only symbol, side, size and a shared correlation id
    # (no order identity) is not evidence about this order. Before the
    # recording fixes the correlation id alone resolved the row.
    correlation_id = "opp-shared"
    path = tmp_path / "tca_records.jsonl"
    submit_ts = datetime(2026, 3, 13, 15, 0, tzinfo=UTC)
    pending = {
        "ts": submit_ts.isoformat(),
        "client_order_id": "cid-cancelled",
        "order_id": "oid-cancelled",
        "correlation_id": "opp-shared",
        "symbol": "TSLA",
        "side": "sell_short",
        "order_side": "sell_short",
        "decision_price": 250.0,
        "qty": 3.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 250.0, "submit_ts": submit_ts.isoformat()},
    }
    path.write_text(json.dumps(pending) + "\n", encoding="utf-8")
    original = path.read_bytes()

    reconciled, reason = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id=None,
        order_id=None,
        correlation_id=correlation_id,
        symbol="TSLA",
        side="short",
        fill_price=249.0,
        fill_qty=3.0,
        status="filled",
        fill_ts=datetime(2026, 3, 13, 15, 0, 2, tzinfo=UTC),
        source="unit_test",
    )

    assert (reconciled, reason) == (False, "missing_identifiers")
    assert path.read_bytes() == original


def test_finalize_stale_pending_tca_appends_terminal_nonfill_row(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    old_ts = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    pending = {
        "ts": old_ts.isoformat(),
        "client_order_id": "cid-100",
        "order_id": "oid-100",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 101.0,
        "qty": 12.0,
        "pending_event": True,
        "pending_reason": "no_fill",
        "benchmark": {"mid_at_arrival": 101.0, "submit_ts": old_ts.isoformat()},
    }
    path.write_text(json.dumps(pending) + "\n", encoding="utf-8")

    summary = finalize_stale_pending_tca(
        str(path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 3, 18, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_finalize",
    )

    assert summary["ok"] is True
    assert summary["finalized"] == 1
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    terminal = rows[0]
    assert terminal["pending_event"] is False
    assert terminal["tca_finalization_kind"] == "nonfill_terminal"
    assert terminal["pending_terminal_nonfill"] is True
    assert terminal["pending_resolved_source"] == "unit_finalize"
    assert terminal["fill_price"] is None
    assert terminal["fill_vwap"] is None
    assert terminal["qty"] == 0.0
    assert terminal["requested_qty"] == 12.0


def test_finalize_stale_pending_tca_skips_when_fill_already_resolved(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    ts = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    pending = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-101",
        "order_id": "oid-101",
        "symbol": "MSFT",
        "side": "sell",
        "decision_price": 200.0,
        "qty": 5.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 200.0, "submit_ts": ts.isoformat()},
    }
    resolved = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-101",
        "order_id": "oid-101",
        "symbol": "MSFT",
        "side": "sell",
        "pending_event": False,
        "status": "filled",
        "fill_price": 199.0,
        "fill_vwap": 199.0,
        "qty": 5.0,
    }
    path.write_text(
        json.dumps(pending) + "\n" + json.dumps(resolved) + "\n",
        encoding="utf-8",
    )

    summary = finalize_stale_pending_tca(
        str(path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 3, 18, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_finalize",
    )

    assert summary["ok"] is True
    assert summary["finalized"] == 0
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2


def test_finalize_stale_pending_tca_skips_when_fill_events_contains_match(tmp_path: Path) -> None:
    tca_path = tmp_path / "tca_records.jsonl"
    fill_events_path = tmp_path / "fill_events.jsonl"
    ts = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    pending = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-900",
        "order_id": "oid-900",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 100.0,
        "qty": 10.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 100.0, "submit_ts": ts.isoformat()},
    }
    fill_event = {
        "ts": datetime(2026, 3, 17, 10, 2, tzinfo=UTC).isoformat(),
        "event": "fill_recorded",
        "symbol": "AAPL",
        "side": "buy",
        "client_order_id": "cid-900",
        "order_id": "oid-900",
        "fill_price": 100.5,
        "fill_qty": 10.0,
    }
    tca_path.write_text(json.dumps(pending) + "\n", encoding="utf-8")
    fill_events_path.write_text(json.dumps(fill_event) + "\n", encoding="utf-8")

    summary = finalize_stale_pending_tca(
        str(tca_path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 3, 18, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_finalize",
        fill_events_path=str(fill_events_path),
    )

    assert summary["ok"] is True
    assert summary["finalized"] == 0
    assert summary["skipped_fill_event_match"] == 1


@pytest.mark.parametrize("other_fill_ids", [{}, {"client_order_id": "cid-other", "order_id": "oid-other"}])
def test_finalize_stale_pending_tca_cancelled_order_ignores_unrelated_same_size_fill(
    tmp_path: Path, other_fill_ids: dict[str, str]
) -> None:
    # November 25 case: a cancelled AAPL buy of one share stayed pending
    # because a different order's AAPL buy of one share filled within 24 h.
    tca_path = tmp_path / "tca_records.jsonl"
    fill_events_path = tmp_path / "fill_events.jsonl"
    ts = datetime(2026, 11, 25, 16, 21, 12, tzinfo=UTC)
    pending = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-cancelled",
        "order_id": "oid-cancelled",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 347.0,
        "qty": 1.0,
        "pending_event": True,
        "order_status": "orderstatus.pending_new",
        "benchmark": {"mid_at_arrival": 347.0, "submit_ts": ts.isoformat()},
    }
    fill_event = {
        "ts": datetime(2026, 11, 24, 16, 36, 28, tzinfo=UTC).isoformat(),
        "event": "fill_recorded",
        "symbol": "AAPL",
        "side": "buy",
        "entry_time": datetime(2026, 11, 24, 16, 36, 28, tzinfo=UTC).isoformat(),
        "fill_price": 346.5,
        "fill_qty": 1.0,
        **other_fill_ids,
    }
    tca_path.write_text(json.dumps(pending) + "\n", encoding="utf-8")
    fill_events_path.write_text(json.dumps(fill_event) + "\n", encoding="utf-8")

    summary = finalize_stale_pending_tca(
        str(tca_path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 11, 30, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_finalize",
        fill_events_path=str(fill_events_path),
        compact_matched_pending=True,
    )

    assert summary["ok"] is True
    assert summary["finalized"] == 1
    assert summary["skipped_fill_event_match"] == 0
    assert summary["compacted_fill_event_matches"] == 0
    rows = [json.loads(line) for line in tca_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    terminal = rows[0]
    assert terminal["client_order_id"] == "cid-cancelled"
    assert terminal["pending_terminal_nonfill"] is True
    assert terminal["fill_price"] is None
    assert terminal["resolved_fill_price"] is None
    assert terminal["resolved_fill_qty"] == 0.0
    assert terminal["requested_qty"] == 1.0


def test_finalize_stale_pending_tca_compacts_matched_pending_rows(tmp_path: Path) -> None:
    tca_path = tmp_path / "tca_records.jsonl"
    fill_events_path = tmp_path / "fill_events.jsonl"
    ts = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    pending_resolved = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-compact-1",
        "order_id": "oid-compact-1",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 100.0,
        "qty": 10.0,
        "pending_event": True,
    }
    resolved = {
        "ts": datetime(2026, 3, 17, 10, 1, tzinfo=UTC).isoformat(),
        "client_order_id": "cid-compact-1",
        "order_id": "oid-compact-1",
        "symbol": "AAPL",
        "side": "buy",
        "pending_event": False,
        "status": "filled",
        "fill_price": 100.5,
        "fill_vwap": 100.5,
    }
    pending_fill_event = {
        "ts": ts.isoformat(),
        "client_order_id": "cid-compact-2",
        "order_id": "oid-compact-2",
        "symbol": "MSFT",
        "side": "sell",
        "decision_price": 200.0,
        "qty": 5.0,
        "pending_event": True,
    }
    fill_event = {
        "ts": datetime(2026, 3, 17, 10, 2, tzinfo=UTC).isoformat(),
        "event": "fill_recorded",
        "symbol": "MSFT",
        "side": "sell",
        "client_order_id": "cid-compact-2",
        "order_id": "oid-compact-2",
        "fill_price": 199.5,
        "fill_qty": 5.0,
    }
    tca_path.write_text(
        "\n".join(
            [
                json.dumps(pending_resolved),
                json.dumps(resolved),
                json.dumps(pending_fill_event),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fill_events_path.write_text(json.dumps(fill_event) + "\n", encoding="utf-8")

    summary = finalize_stale_pending_tca(
        str(tca_path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 3, 18, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_compact",
        fill_events_path=str(fill_events_path),
        compact_matched_pending=True,
    )

    assert summary["ok"] is True
    assert summary["finalized"] == 0
    assert summary["compacted_resolved_matches"] == 1
    assert summary["compacted_fill_event_matches"] == 1
    assert summary["pending_remaining"] == 0
    rows = [json.loads(line) for line in tca_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    compacted = [row for row in rows if row.get("pending_compacted") is True]
    assert len(compacted) == 2
    assert all(row.get("pending_event") is False for row in compacted)


def _reprice_root_of(client_order_id: str) -> str | None:
    from ai_trading.execution.passive_reprice import passive_reprice_root_client_order_id

    return passive_reprice_root_client_order_id(client_order_id)


def _root_pending_row(ts: datetime) -> dict[str, object]:
    return {
        "ts": ts.isoformat(),
        "client_order_id": "f39b6cabe6f70842",
        "order_id": "broker-root",
        "broker_order_id": "broker-root",
        "correlation_id": "opp-root",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 347.0,
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {"mid_at_arrival": 347.0, "submit_ts": ts.isoformat(), "cycle_ts": ts.isoformat()},
    }


@pytest.mark.parametrize(
    ("child_client_id", "explicit_root"),
    [
        ("f39b6cabe6f70842-pr1", "f39b6cabe6f70842"),
        ("f39b6cabe6f70842-pr1", None),
        ("f39b6cabe6f70842-pr2", None),
    ],
)
def test_reprice_child_fill_resolves_root_order_row(
    tmp_path: Path, child_client_id: str, explicit_root: str | None
) -> None:
    path = tmp_path / "tca_records.jsonl"
    ts = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    path.write_text(json.dumps(_root_pending_row(ts)) + "\n", encoding="utf-8")
    kwargs = dict(
        client_order_id=child_client_id,
        order_id="broker-child",
        correlation_id="opp-root",
        symbol="AAPL",
        side="buy",
        fill_price=346.9,
        fill_qty=1.0,
        status="filled",
        fill_ts=datetime(2026, 12, 1, 15, 2, tzinfo=UTC),
        source="broker_reconcile",
        root_client_order_id=explicit_root,
        reprice_root_of=_reprice_root_of,
    )

    assert reconcile_pending_tca_with_fill(str(path), **kwargs) == (True, "reconciled")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    resolved = rows[-1]
    assert resolved["client_order_id"] == "f39b6cabe6f70842"
    assert resolved["order_id"] == "broker-root"
    assert resolved["fill_price"] == 346.9
    assert resolved["resolved_fill_qty"] == 1.0
    assert resolved["filled_by_client_order_id"] == child_client_id
    assert resolved["filled_by_order_id"] == "broker-child"
    assert resolved["fill_identity_basis"] == "passive_reprice_root"
    assert resolved["paper_sampling_reservation_root"] == "f39b6cabe6f70842"
    assert resolved["passive_reprice_count"] == int(child_client_id.rsplit("-pr", 1)[1])
    # The same child fill seen again (backfill) is not applied twice.
    assert reconcile_pending_tca_with_fill(str(path), **kwargs) == (False, "already_resolved")


def _dec4_root_pending_row() -> dict[str, object]:
    # December 4 AAPL sample: root sent 15:26:01, cancelled, re-posted as -pr1.
    return {
        "ts": "2026-12-04T15:26:01.541828+00:00",
        "client_order_id": "fe3b3e29da28894d",
        "order_id": "broker-root",
        "broker_order_id": "broker-root",
        "correlation_id": "opp-dec4",
        "symbol": "AAPL",
        "side": "buy",
        "decision_price": 347.36,
        "arrival_price": 347.36,
        "qty": 1.0,
        "pending_event": True,
        "benchmark": {
            "mid_at_arrival": 347.32,
            "bid_at_arrival": 347.28,
            "ask_at_arrival": 347.36,
            "cycle_ts": "2026-12-04T15:25:39.154133+00:00",
            "submit_ts": "2026-12-04T15:26:01.233895+00:00",
            "submit_ts_source": "engine_broker_send",
        },
    }


def _dec4_child_fill(path: Path, fill_row: dict[str, object] | None) -> dict[str, object]:
    path.write_text(json.dumps(_dec4_root_pending_row()) + "\n", encoding="utf-8")
    result = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id="fe3b3e29da28894d-pr1",
        order_id="broker-child",
        correlation_id="opp-dec4",
        symbol="AAPL",
        side="buy",
        fill_price=347.68,
        fill_qty=1.0,
        status="filled",
        fill_ts=datetime(2026, 12, 4, 15, 27, 38, 722475, tzinfo=UTC),
        source="broker_reconcile",
        root_client_order_id="fe3b3e29da28894d",
        reprice_root_of=_reprice_root_of,
        fill_row=fill_row,
    )
    assert result == (True, "reconciled")
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def test_reprice_child_fill_records_the_filling_orders_own_send(tmp_path: Path) -> None:
    resolved = _dec4_child_fill(
        tmp_path / "tca_records.jsonl",
        {
            "client_order_id": "fe3b3e29da28894d-pr1",
            "paper_sampling_child_submit_ts": "2026-12-04T15:27:35.680000+00:00",
            "paper_sampling_child_limit_price": 347.69,
            "paper_sampling_child_bid": 347.69,
            "paper_sampling_child_ask": 347.74,
        },
    )

    assert resolved["filled_by_client_order_id"] == "fe3b3e29da28894d-pr1"
    assert resolved["passive_reprice_count"] == 1
    assert resolved["filled_by_submit_ts"] == "2026-12-04T15:27:35.680000+00:00"
    assert resolved["filled_by_submit_to_fill_ms"] == 3042
    assert resolved["filled_by_limit_price"] == 347.69
    assert resolved["filled_by_bid_at_submit"] == 347.69
    assert resolved["filled_by_ask_at_submit"] == 347.74
    # Bought below the re-post's quoted mid: no spread paid by the child.
    assert resolved["filled_by_spread_paid_bps"] == 0.0
    # The chain's own measures keep their meaning: root send, root arrival
    # quote, cycle-clock latency.
    assert resolved["benchmark"]["submit_ts"] == "2026-12-04T15:26:01.233895+00:00"
    assert resolved["fill_latency_ms"] == 119568
    assert resolved["is_bps"] == pytest.approx(9.212344541685662)
    assert resolved["spread_paid_bps"] == pytest.approx(10.365081193136406)


def test_reprice_child_fill_without_send_facts_writes_only_the_count(tmp_path: Path) -> None:
    resolved = _dec4_child_fill(tmp_path / "tca_records.jsonl", None)

    assert resolved["passive_reprice_count"] == 1
    assert not [key for key in resolved if key.startswith("filled_by_") and key not in {
        "filled_by_client_order_id",
        "filled_by_order_id",
    }]


def test_direct_fill_never_gets_reprice_child_fields(tmp_path: Path) -> None:
    path = tmp_path / "tca_records.jsonl"
    path.write_text(json.dumps(_dec4_root_pending_row()) + "\n", encoding="utf-8")

    assert reconcile_pending_tca_with_fill(
        str(path),
        client_order_id="fe3b3e29da28894d",
        order_id="broker-root",
        symbol="AAPL",
        side="buy",
        fill_price=347.3,
        fill_qty=1.0,
        status="filled",
        fill_ts=datetime(2026, 12, 4, 15, 26, 30, tzinfo=UTC),
        reprice_root_of=_reprice_root_of,
        fill_row={"paper_sampling_child_limit_price": 347.69},
    ) == (True, "reconciled")

    resolved = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert "passive_reprice_count" not in resolved
    assert not [key for key in resolved if key.startswith("filled_by_")]


@pytest.mark.parametrize(
    ("child_client_id", "explicit_root", "symbol"),
    [
        ("0ef430ce4c06856a-pr1", None, "AAPL"),  # another chain's child
        ("0ef430ce4c06856a-pr1", "0ef430ce4c06856a", "AAPL"),
        ("f39b6cabe6f70842-pr1", None, "MSFT"),  # same root, different symbol
        ("f39b6cabe6f70842-pr0", None, "AAPL"),  # not a child id format
        ("f39b6cabe6f70842-prx", None, "AAPL"),
    ],
)
def test_reprice_child_fill_never_resolves_a_different_chain(
    tmp_path: Path, child_client_id: str, explicit_root: str | None, symbol: str
) -> None:
    path = tmp_path / "tca_records.jsonl"
    ts = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    path.write_text(json.dumps(_root_pending_row(ts)) + "\n", encoding="utf-8")
    original = path.read_bytes()

    result = reconcile_pending_tca_with_fill(
        str(path),
        client_order_id=child_client_id,
        order_id="broker-child",
        symbol=symbol,
        side="buy",
        fill_price=346.9,
        fill_qty=1.0,
        status="filled",
        fill_ts=datetime(2026, 12, 1, 15, 2, tzinfo=UTC),
        root_client_order_id=explicit_root,
        reprice_root_of=_reprice_root_of,
    )

    assert result == (False, "pending_record_missing")
    assert path.read_bytes() == original


def _finalize_root_with_fill_events(tmp_path: Path, fill_events: list[dict[str, object]]) -> tuple[dict, list[dict]]:
    tca_path = tmp_path / "tca_records.jsonl"
    fill_events_path = tmp_path / "fill_events.jsonl"
    ts = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    tca_path.write_text(json.dumps(_root_pending_row(ts)) + "\n", encoding="utf-8")
    fill_events_path.write_text(
        "".join(json.dumps(row) + "\n" for row in fill_events), encoding="utf-8"
    )
    summary = finalize_stale_pending_tca(
        str(tca_path),
        stale_after_seconds=3600.0,
        now=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        max_records=10,
        source="unit_finalize",
        fill_events_path=str(fill_events_path),
        compact_matched_pending=True,
        reprice_root_of=_reprice_root_of,
    )
    rows = [json.loads(line) for line in tca_path.read_text(encoding="utf-8").splitlines()]
    return summary, rows


def _child_fill_event(client_order_id: str, **extra: object) -> dict[str, object]:
    return {
        "ts": "2026-12-01T15:02:00+00:00",
        "event": "fill_recorded",
        "symbol": "AAPL",
        "side": "buy",
        "client_order_id": client_order_id,
        "order_id": "broker-child",
        "fill_price": 346.9,
        "fill_qty": 1.0,
        **extra,
    }


@pytest.mark.parametrize(
    "fill_event",
    [
        _child_fill_event("f39b6cabe6f70842-pr1", paper_sampling_reservation_root="f39b6cabe6f70842"),
        _child_fill_event("f39b6cabe6f70842-pr2"),
    ],
)
def test_finalize_keeps_root_row_whose_reprice_child_filled(
    tmp_path: Path, fill_event: dict[str, object]
) -> None:
    summary, rows = _finalize_root_with_fill_events(tmp_path, [fill_event])

    assert summary["finalized"] == 0
    assert summary["compacted_fill_event_matches"] == 1
    assert rows[0]["pending_compaction_kind"] == "fill_event_reprice_root_match"
    assert rows[0]["pending_terminal_nonfill"] is False


@pytest.mark.parametrize(
    "fill_events",
    [
        [],  # cancelled chain, no fill anywhere
        [_child_fill_event("0ef430ce4c06856a-pr1")],  # another chain's child
    ],
)
def test_finalize_cancelled_reprice_chain_without_its_fill_is_nonfill(
    tmp_path: Path, fill_events: list[dict[str, object]]
) -> None:
    summary, rows = _finalize_root_with_fill_events(tmp_path, fill_events)

    assert summary["finalized"] == 1
    assert rows[0]["pending_terminal_nonfill"] is True
    assert rows[0]["fill_price"] is None


def test_reprice_generation_rejects_non_ascii_digits() -> None:
    from ai_trading.analytics.tca import _reprice_generation

    assert _reprice_generation("f39b6cabe6f70842-pr²", "f39b6cabe6f70842") is None
