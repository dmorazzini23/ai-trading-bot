"""Synthetic paper-entry pipeline, including the broker synchronization path."""

from datetime import UTC, datetime, timedelta
from unittest.mock import DEFAULT, Mock
from zoneinfo import ZoneInfo

import pytest

from ai_trading.execution import live_trading as live
from ai_trading.execution.quote_freshness import PassiveQuoteCheck
from ai_trading.utils import base
from tests.execution.test_limit_price_reaches_broker import _make_engine, _sent
from tests.execution.test_paper_quote_freshness import _quote, _send


@pytest.mark.parametrize("case", [
    "fresh", "unsupported", "cash_missing", "slow", "no_sync", "late", "position",
    "open_order", "reduction", "reduction_failure",
])
def test_reuse_only_current_verified_precheck(monkeypatch, case):
    engine = _make_engine(monkeypatch)
    for name in (
        "_reconcile_durable_intents", "_reconcile_pending_order_runtime_artifacts",
        "_backfill_pending_tca_from_fill_events", "_finalize_stale_pending_tca_events",
        "_maybe_recover_order_ack_timeout", "_prioritize_losing_short_reduction",
    ):
        monkeypatch.setattr(engine, name, Mock())
    engine._prioritize_losing_short_reduction.return_value = int(case == "reduction")
    if case == "reduction_failure":
        engine._prioritize_losing_short_reduction.side_effect = RuntimeError("failed")
    rows = [{"symbol": "MSFT", "qty": "2"}] if case == "position" else []
    engine._last_successful_position_rows = None if case == "unsupported" else rows
    orders = [{"symbol": "MSFT", "side": "buy", "qty": "1"}] if case == "open_order" else []
    broker = Mock(return_value=(orders, rows))
    account = Mock(return_value=(engine._cycle_account, None if case == "cash_missing" else 900.0))
    monkeypatch.setattr(engine, "_fetch_broker_state", broker)
    monkeypatch.setattr(engine, "_fetch_account_state", account)
    observed = []
    clock = Mock(wraps=live.time.monotonic)
    monkeypatch.setattr(live, "time", Mock(wraps=live.time, monotonic=clock))

    def checks(order):
        active = live._entry_probe.get()
        if active:
            assert active[0] is engine
            observed.append(active[1])
            if case != "no_sync":
                if case == "slow":
                    clock.return_value = 10.0
                    monkeypatch.setattr(engine, "_reconcile_durable_intents",
                                        lambda **kw: setattr(clock, "return_value", 20.0))
                engine.synchronize_broker_state()
                clock.return_value = DEFAULT
        return True

    monkeypatch.setattr(engine, "_pre_execution_order_checks", checks)
    if case == "late":
        def delay(func, data):
            data["_passive_check"].baseline_started -= 20
            return func(data)
        monkeypatch.setattr(engine, "_execute_with_retry", delay)
    monkeypatch.setattr(engine, "_refresh_passive_quote", lambda symbol: _quote())
    monkeypatch.setattr(engine, "_paper_sampling_reprice_entry_block", lambda **kw: None)
    _send(engine, _quote(ts=datetime.now(UTC) - timedelta(seconds=15)))
    assert live._entry_probe.get() is None
    assert _sent(engine).client_order_id == "freshness-order"
    check, = observed
    assert check.baseline == ({"MSFT": 2.0} if rows else {}, account.return_value[1])
    assert ("baseline_fallback" in check.stages_ms) == (case != "fresh")
    assert broker.call_count == account.call_count == (2 if case in {"fresh", "no_sync"} else 3)
    if case == "fresh":
        stages = check.timing(None)["stages_ms"]
        assert all(stages[k] >= 0 for k in (
            "calendar", "initial_checks", "before_quote_check", "broker_reads",
            "broker_reconciliation", "through_capacity", "through_intent",
            "limit_precheck", "before_broker_quote_check", "through_safety_recheck",
            "durable_reconciliation", "pending_reconciliation",
        ))
        assert stages["initial_age"] >= 15000
        assert 0 <= check.refresh_age_ms <= check.max_age_ms


def test_prepare_does_not_extend_cache_or_authorize_order(monkeypatch, tmp_path):
    from ai_trading.tools import broker_accounting_evidence as broker
    from ai_trading.tools import runtime_performance_report as report

    engine = _make_engine(monkeypatch)
    orders = tmp_path / "order_events.jsonl"
    orders.write_text('{"order_id":"old","source":"live"}\n')
    boundaries = tmp_path / "boundaries.jsonl"
    boundaries.write_text('{"timestamp":"2026-12-23T10:00:00Z"}\n')
    monkeypatch.setattr(engine, "_runtime_trade_history_path", lambda: tmp_path / "trade.parquet")
    monkeypatch.setattr(engine, "_runtime_boundaries_path", lambda: boundaries)
    history = Mock(wraps=broker.prepare_position_history)
    monkeypatch.setattr(broker, "prepare_position_history", history)
    monkeypatch.setattr(live, "_resolve_bool_env", lambda key: True)
    monkeypatch.setattr(live, "monotonic_time", lambda: 20.0)
    gate = Mock(return_value=(False, {"reason": "blocked"}))
    monkeypatch.setattr(engine, "_runtime_gonogo_openings_allowed", gate)
    engine.execution_mode = "live"
    engine.prepare_paper_entry_report("AAPL")
    engine.execution_mode = "paper"
    engine._runtime_gonogo_cache_until_mono = 21.0
    engine.prepare_paper_entry_report("AAPL")
    assert engine._runtime_gonogo_cache_until_mono == 21.0
    gate.assert_not_called()
    history.assert_not_called()
    engine._runtime_gonogo_cache_until_mono = 20.0
    assert engine.prepare_paper_entry_report("AAPL") is None
    history.assert_called_once_with(boundaries)
    orders.write_text('{"order_id":"new","source":"live"}\n')
    assert report._build_order_source_lookup(orders) == {"new": "live"}
    boundaries.write_text("malformed\n")
    engine.prepare_paper_entry_report("AAPL")
    with pytest.raises(ValueError, match="malformed"):
        broker.prepare_position_history(boundaries)
    resolve = Mock(side_effect=RuntimeError("symlink loop"))
    monkeypatch.setattr(engine, "_runtime_boundaries_path", resolve)
    engine.prepare_paper_entry_report("AAPL")
    resolve.assert_called_once_with()
    monkeypatch.setattr(engine, "_runtime_requires_position_reconciliation", lambda: False)
    engine.prepare_paper_entry_report("AAPL")
    resolve.assert_called_once_with()
    assert engine._runtime_gonogo_cache_until_mono == 20.0
    gate.assert_not_called()
    assert not engine.trading_client.submitted


@pytest.mark.parametrize("block,qty,allowed", [(False, 0, True), (True, 0, False), (True, 1, True)])
def test_capture_position_read_only_when_required(monkeypatch, block, qty, allowed):
    engine = _make_engine(monkeypatch)
    read = Mock(return_value=qty)
    monkeypatch.setattr(engine, "_position_quantity", read)
    guard = {"enabled": True, "active": True, "block_new_symbols": block, "order_qty_scale": 0.5}
    order = {"symbol": "AAPL", "quantity": 4}
    result, _ = engine._apply_runtime_execution_capture_derisk(
        order=order, gonogo_context={"execution_capture_guard": guard},
    )
    assert result is allowed
    assert order["quantity"] == (2 if allowed else 4)
    assert read.call_count == int(block)


def test_expiry_during_sdk_preparation_is_reported(monkeypatch):
    engine = _make_engine(monkeypatch)
    info = Mock(wraps=live.logger.info)
    monkeypatch.setattr(live.logger, "info", info)

    def pause(func, payload):
        def prepare(client):
            payload["_passive_check"].timestamp -= timedelta(seconds=30)
            return client.submit_order
        monkeypatch.setattr(live, "single_attempt_submit", prepare)
        return func(payload)

    monkeypatch.setattr(engine, "_execute_with_retry", pause)
    assert _send(engine, _quote()) is None
    assert not engine.trading_client.submitted
    final, = [call.kwargs["extra"] for call in info.call_args_list
              if call.args and call.args[0] == "PAPER_ENTRY_FINAL_EXPIRY"]
    assert final["reason"] == "passive_quote_expired"
    assert final["age_ms"] > final["max_age_ms"]


def test_changed_book_reports_both_ages():
    check = PassiveQuoteCheck.from_quote("AAPL", _quote(ts="2020-01-01T00:00:00Z"), 2000)
    assert check
    result = check.validate(lambda: _quote(ask=100.2))
    assert result == "book_changed"
    timing = check.timing(result)
    assert timing["age_ms"] > 2000 > timing["refresh_age_ms"] >= 0


def test_session_bounds_reuse_rechecks_clock_and_date(monkeypatch):
    mcal = pytest.importorskip("pandas_market_calendars")
    factory = Mock(wraps=mcal.get_calendar)
    monkeypatch.setattr(mcal, "get_calendar", factory)
    monkeypatch.setenv("FORCE_MARKET_OPEN", "false")
    monkeypatch.setattr(base, "_LAST_MARKET_CLOSED_DATE", None)
    ny = ZoneInfo("America/New_York")
    assert base.is_market_open(datetime(2026, 12, 24, 12, 59, tzinfo=ny))
    assert not base.is_market_open(datetime(2026, 12, 24, 13, 1, tzinfo=ny))
    assert factory.call_count == 1
    assert base.is_market_open(datetime(2026, 12, 28, 15, 30, tzinfo=ny))
    assert factory.call_count == 2
