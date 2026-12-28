"""Synthetic cycle, evidence reuse, and diagnostics checks."""
from unittest.mock import Mock

import pytest

from ai_trading.execution import live_trading as live
from ai_trading.telemetry import paper_pretrade as metrics
from ai_trading.tools import runtime_performance_report as report
from tests.execution.test_limit_price_reaches_broker import _make_engine
from tests.execution.test_paper_quote_freshness import _quote, _send


@pytest.mark.parametrize("phase", ["initial", "limit"])
def test_failed_prechecks_retain_timings_without_submission(monkeypatch, phase):
    engine = _make_engine(monkeypatch)
    engine.execution_mode = "paper"
    info = Mock()
    monkeypatch.setattr(live.logger, "info", info)

    def check(order):
        with metrics.measure("report"):
            return phase == "limit" and live._entry_probe.get() is None

    monkeypatch.setattr(engine, "_pre_execution_order_checks", check)
    _send(engine, _quote())
    assert not engine.trading_client.submitted
    event, = [call.kwargs["extra"] for call in info.call_args_list
              if call.args[0] == "PAPER_PRECHECK_REJECTED_TIMING"]
    assert event["phase"] == phase and event["stages_ms"][f"{phase}_report"] >= 0


@pytest.mark.parametrize("mode,paired", [("paper", True), ("paper", False), ("live", True)])
def test_only_periodic_maintenance_moves_to_paper_cycle_end(monkeypatch, mode, paired):
    engine = _make_engine(monkeypatch)
    engine.execution_mode = mode
    for name in (
        "_refresh_execution_daily_autotune", "_ensure_close_session_execution_artifacts",
        "_refresh_cycle_account", "_apply_pending_new_timeout_policy", "_emit_cycle_execution_kpis",
        "_reconcile_durable_intents", "_reconcile_pending_order_runtime_artifacts",
        "_backfill_pending_tca_from_fill_events", "_finalize_stale_pending_tca_events",
        "_maybe_recover_order_ack_timeout", "_prioritize_losing_short_reduction",
    ):
        monkeypatch.setattr(engine, name, Mock(return_value=0))
    host = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(metrics, "host_sample", host)
    engine._backfill_pending_tca_from_fill_events.side_effect = RuntimeError("synthetic")
    monkeypatch.setattr(engine, "_fetch_broker_state", Mock(return_value=([], [])))
    monkeypatch.setattr(engine, "_fetch_account_state", Mock(return_value=(engine._cycle_account, 90)))
    if paired:
        engine.start_cycle()
    stages = {}
    with metrics.recording("initial", stages):
        for _ in range(2):
            engine.synchronize_broker_state()
    deferred = paired and mode == "paper"
    assert engine._fetch_broker_state.call_count == engine._fetch_account_state.call_count == 2
    assert engine._reconcile_durable_intents.call_count == 2
    assert engine._reconcile_pending_order_runtime_artifacts.call_count == 2
    assert engine._prioritize_losing_short_reduction.call_count == 2
    assert engine._maybe_recover_order_ack_timeout.call_count == 2
    assert engine._backfill_pending_tca_from_fill_events.call_count == (0 if deferred else 2)
    assert engine._finalize_stale_pending_tca_events.call_count == (0 if deferred else 2)
    assert {"initial_durable_intents", "initial_pending_orders", "initial_snapshot_update"} <= stages.keys()
    host.assert_not_called()
    if paired:
        engine.end_cycle()
    assert host.call_count == int(deferred)
    assert engine._backfill_pending_tca_from_fill_events.call_count == (1 if deferred else 2)
    assert engine._finalize_stale_pending_tca_events.call_count == (1 if deferred else 2)
    engine.synchronize_broker_state()
    assert engine._finalize_stale_pending_tca_events.call_count == (2 if deferred else 3)


@pytest.mark.parametrize("case", ["changed", "denied", "live", "tracker", "exit", "flat"])
def test_adjacent_capture_guards(monkeypatch, case):
    engine = _make_engine(monkeypatch)
    engine.execution_mode = "live" if case == "live" else "paper"
    monkeypatch.setattr(live, "_resolve_bool_env", lambda key: True)
    first = {"symbol": "AAPL", "qty": "0" if case == "flat" else "3"}
    engine._position_tracker = {"AAPL": 3}
    read = Mock(side_effect=[None if case == "tracker" else first, {"symbol": "AAPL", "qty": "0"}])
    engine.trading_client.get_open_position = read
    guards = {
        "execution_capture_guard": {"enabled": True, "active": True, "block_new_symbols": True,
                                    "order_qty_scale": 0.5, "passive_only": True},
        "symbol_tca_guard": {"active": True, "blocked_symbols": ["AAPL"], "only_new_symbols": case != "denied"},
    }
    order = {"symbol": "AAPL", "quantity": 4, "closing_position": case == "exit"}
    allowed, detail = engine._apply_runtime_execution_capture_derisk(order=order, gonogo_context=guards)
    if case == "exit":
        assert allowed and order["quantity"] == 4
        read.assert_not_called()
    elif case == "denied":
        assert not allowed and detail["reason"] == "symbol_tca_guard_block"
        assert detail["position_qty"] is None
        read.assert_not_called()
    elif case == "flat":
        assert not allowed and detail["reason"] == "symbol_tca_guard_block"
        read.assert_called_once_with("AAPL")
    else:
        assert not allowed and detail["reason"] == "capture_guard_block_new_symbol"
        assert read.call_count == 2


def test_host_counters_partial_reset_and_unavailable(tmp_path):
    pressure = tmp_path / "pressure"
    pressure.mkdir()
    (pressure / "cpu").write_text("some avg10=2 total=15\nfull total=80\n")
    (pressure / "memory").write_text("some total=invalid\n")
    (tmp_path / "meminfo").write_text("MemAvailable: 20 kB\n")
    sample = metrics.host_sample(tmp_path)
    assert sample["cpu_stall_us"] == 15
    assert "io_stall_us" not in sample and "memory_stall_us" not in sample
    assert metrics.host_delta({}, sample) == {"available_kib": 20}
    after = dict(sample, cpu_stall_us=25, monotonic_s=sample["monotonic_s"] + 2, process_cpu_s=-1)
    assert metrics.host_delta(sample, after) == {"interval_s": 2, "cpu_stall_us": 10, "available_kib": 20}


def test_timings_nested_and_scoped(monkeypatch, tmp_path):
    engine = _make_engine(monkeypatch)
    stages = {}
    monkeypatch.setattr(report, "_summarize_broker_open_positions", lambda: {})
    with metrics.recording("initial", stages):
        report.summarize_trade_history(tmp_path / "missing")
        with pytest.raises(ValueError), metrics.recording("limit", stages), metrics.measure("exception"):
            raise ValueError("test")
        assert engine._execute_broker_read_with_retry("account", lambda: 42)[1] == 42
    with metrics.measure("outside"):
        pass
    assert set(stages) == {"initial_report_broker_snapshot", "limit_exception", "initial_broker_account"}
    assert min(stages.values()) >= 0
