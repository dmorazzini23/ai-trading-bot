"""Synthetic paper accounting, including report-to-recap coverage."""

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

import pytest

from ai_trading.tools import paper_close_report
from ai_trading.tools import runtime_performance_report as report
from tools import mcp_slack_alerts_server as recap

DAY = "2026-12-15"


def fill(side: str, price: float, time: str, qty: float = 1.0) -> dict[str, Any]:
    return dict(
        symbol="TEST",
        fill_id=f"execution-{time}",
        side=side,
        qty=qty,
        fill_price=price,
        ts=f"{DAY}T{time}:00Z",
        account_id="paper-one",
        trading_mode="paper",
        slippage_bps=-25.0,
    )


def boundary(time: str) -> dict[str, Any]:
    return dict(
        timestamp=f"{DAY}T{time}:00Z",
        account_id="paper-one",
        trading_mode="paper",
        positions={},
        positions_complete=True,
        positions_read_verified=True,
        source="broker_sync",
        identity_verified=True,
        invalid_positions=0,
    )


def write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        report,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_account_id": "paper-one",
            "broker_open_positions_available": True,
            "broker_open_positions": {},
        },
    )
    monkeypatch.setattr(report, "_runtime_gonogo_symbol_scope", lambda: set())
    monkeypatch.setattr(recap, "_runtime_root", lambda args: tmp_path)
    monkeypatch.delenv("AI_TRADING_FILL_EVENTS_PATH", raising=False)
    monkeypatch.setenv(
        "AI_TRADING_BROKER_POSITION_BOUNDARIES_PATH", str(tmp_path / "broker_position_boundaries.jsonl")
    )
    monkeypatch.setenv("AI_TRADING_TRADE_HISTORY_PATH", str(tmp_path / "trade_history.parquet"))
    fills = [fill("buy", 101, "15:00"), fill("buy", 103, "16:00"), fill("sell", 100, "20:20", 2)]
    old = {**fill("sell", 150, "19:00"), "ts": "2026-12-14T19:00:00Z"}
    write(tmp_path / "fill_events.jsonl", fills)
    write(tmp_path / "broker_position_boundaries.jsonl", [boundary("14:29"), boundary("21:01")])
    return write(tmp_path / "trades.jsonl", [old, *fills])


@pytest.fixture
def close_root(session: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [json.loads(line) for line in session.read_text().splitlines()]
    pq.write_table(pa.Table.from_pylist(rows), session.parent / "trade_history.parquet")
    return session.parent


def test_close_is_separate_and_dated(close_root: Path) -> None:
    output = close_root / "close"
    for name in ("runtime_performance_report_latest.json", "daily_performance_report.json",
                 "replay_governance_refresh_latest.json"):
        (close_root / name).write_text("preserve")
    before = {p: p.read_bytes() for p in close_root.iterdir() if p.is_file()}
    # After UTC midnight it is still the 15th on the exchange.
    now = datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
    assert paper_close_report.publish(close_root, output, now) == 0
    path = output / f"paper-close-{DAY}.json"
    result = json.loads(path.read_text())
    assert result["session_date"] == DAY and result["status"] == "matched"
    assert result["session_accounting"]["gross_pnl"] == -4
    assert result["session_accounting"]["net_pnl"] is None
    assert "paper-one" not in path.read_text()
    assert {p: p.read_bytes() for p in close_root.iterdir() if p.is_file()} == before
    assert list(output.iterdir()) == [path]


def test_close_requires_completed_window(close_root: Path) -> None:
    output = close_root / "close"
    for day, hour, minute, code in [(15, 21, 14, 2), (19, 22, 0, 0), (25, 22, 0, 0)]:
        now = datetime(2026, 12, day, hour, minute, tzinfo=UTC)
        assert paper_close_report.publish(close_root, output, now) == code
        assert not output.exists()


def test_close_incomplete_is_never_zero(close_root: Path) -> None:
    output = close_root / "close"
    now = datetime(2026, 12, 15, 21, 20, tzinfo=UTC)
    write(close_root / "broker_position_boundaries.jsonl", [boundary("14:29")])
    assert paper_close_report.publish(close_root, output, now) == 1
    result = json.loads((output / f"paper-close-{DAY}.json").read_text())
    assert result["reason"] == "awaiting_close_observation"
    assert result["status"] == "unavailable" and result["session_accounting"] is None


@pytest.mark.parametrize("failure", ["missing", "corrupt", "history_only"])
def test_close_replaces_prior_match_on_evidence_failure(close_root: Path, failure: str) -> None:
    output = close_root / "close"
    now = datetime(2026, 12, 15, 21, 20, tzinfo=UTC)
    assert paper_close_report.publish(close_root, output, now) == 0
    history = close_root / "trade_history.parquet"
    if failure == "missing":
        history.unlink()
    elif failure == "corrupt":
        history.write_bytes(b"bad parquet")
    else:
        write(close_root / "fill_events.jsonl", [])
    assert paper_close_report.publish(close_root, output, now) == 1
    result = json.loads((output / f"paper-close-{DAY}.json").read_text())
    assert result["reason"] == ("history_without_fills" if failure == "history_only" else "history_read_failed")
    assert result["status"] == "unavailable" and result["session_accounting"] is None


@pytest.mark.parametrize("filename", ["trade_history.parquet", "broker_position_boundaries.jsonl"])
def test_close_retries_transient_read(close_root: Path, monkeypatch: pytest.MonkeyPatch, filename: str) -> None:
    source = close_root / filename
    original = source.read_bytes()
    source.write_bytes(b"partial")
    waits = []

    def finish_write(seconds: int) -> None:
        waits.append(seconds)
        source.write_bytes(original)

    monkeypatch.setattr(paper_close_report.time, "sleep", finish_write)
    now = datetime(2026, 12, 15, 21, 20, tzinfo=UTC)
    assert paper_close_report.publish(close_root, close_root / "close", now) == 0
    assert waits == [1]


def test_close_continuous_history_replacement_fails_closed(close_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = close_root / "trade_history.parquet"
    reconcile = paper_close_report.paper_session_accounting
    waits: list[int] = []

    def replace_history(**kwargs: Any) -> Any:
        result = reconcile(**kwargs)
        replacement = close_root / "replacement.parquet"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return result

    monkeypatch.setattr(paper_close_report, "paper_session_accounting", replace_history)
    monkeypatch.setattr(paper_close_report.time, "sleep", waits.append)
    now = datetime(2026, 12, 15, 21, 20, tzinfo=UTC)
    output = close_root / "close"
    assert paper_close_report.publish(close_root, output, now) == 1
    assert waits == [1]
    result = json.loads((output / f"paper-close-{DAY}.json").read_text())
    assert result["reason"] == "history_changed_during_read"
    assert result["session_accounting"] is None


def test_close_early_session_and_empty_day(close_root: Path) -> None:
    output = close_root / "close"
    now = datetime(2026, 11, 27, 18, 20, tzinfo=UTC)
    assert paper_close_report.publish(close_root, output, now) == 0
    result = json.loads((output / "paper-close-2026-11-27.json").read_text())
    assert result["status"] == "no_fill_records" and result["session_accounting"] is None


def test_report_to_recap_preserves_unresolved_inventory(session: Path) -> None:
    summary = report.summarize_trade_history(session)
    cash = summary["session_accounting"][DAY]
    assert cash["gross_pnl"] == -4
    assert cash["net_pnl"] is None and cash["fee_cost"] is None
    assert cash["closed_trades"] == 2
    assert summary["open_positions"] == {"TEST": -1}
    observed = recap._same_day_fill_round_trip_summary({}, DAY)
    payload = recap._normalized_runtime_report_payload(
        {"generated_at": DAY + "T21:02:00Z", "report": {"trade_history": summary}}
    )
    compared = recap._accounting_pnl_comparison(payload, DAY, observed)
    assert compared and compared["status"] == "matched"
    assert compared["accounting_gross_pnl"] == -4
    assert "before fees -4.0000" in report.format_text_report({"trade_history": summary})
    # Reporting must leave all inventory, risk inputs and fee estimates untouched.
    (session.parent / "broker_position_boundaries.jsonl").rename(session.parent / "unavailable")
    original = report.summarize_trade_history(session)
    for key in ("session_accounting", "session_accounting_skipped"):
        original.pop(key)
        summary.pop(key)
    assert original == summary


@pytest.mark.parametrize(
    "change",
    [
        {"positions": {"TEST": 1}},
        {"positions_complete": False},
        {"positions_read_verified": False},
        {"source": "cached"},
        {"identity_verified": False},
        {"invalid_positions": 1},
        {"account_id": "other"},
        {"trading_mode": "live"},
        {"timestamp": DAY + "T14:14:00Z"},
        {"timestamp": DAY + "T14:31:00Z"},
        {"timestamp": "bad"},
    ],
)
def test_unverified_open_does_not_reset_inventory(session: Path, change: dict[str, Any]) -> None:
    write(
        session.parent / "broker_position_boundaries.jsonl",
        [{**boundary("14:29"), **change}, boundary("21:00")],
    )
    summary = report.summarize_trade_history(session)
    assert summary["session_accounting"] == {}
    assert summary["session_accounting_skipped"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing_close",
        "early_close",
        "open_close",
        "mixed_account",
        "duplicate",
        "bad_json",
        "mismatch",
        "unbalanced",
    ],
)
def test_incomplete_evidence_is_never_final(session: Path, problem: str) -> None:
    folder = session.parent
    fills = folder / "fill_events.jsonl"
    rows = [json.loads(l) for l in fills.read_text().splitlines()]
    if problem == "missing_close":
        write(folder / "broker_position_boundaries.jsonl", [boundary("14:30")])
    elif problem == "early_close":
        write(folder / "broker_position_boundaries.jsonl", [boundary("14:30"), boundary("20:59")])
    elif problem == "open_close":
        write(
            folder / "broker_position_boundaries.jsonl",
            [boundary("14:30"), {**boundary("21:01"), "positions": {"TEST": 1}}],
        )
    elif problem == "mixed_account":
        rows[0]["account_id"] = "other"
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "mismatch":
        rows[0]["fill_price"] = 99
    elif problem == "unbalanced":
        rows.pop()
        write(session, rows)
    write(fills, rows)
    if problem == "bad_json":
        fills.write_text(fills.read_text() + "malformed\n")
    assert report.summarize_trade_history(session)["session_accounting"] == {}


@pytest.mark.parametrize("slippage", [-30, 0, 30])
def test_only_verified_fees_reduce_execution_cash(session: Path, slippage: int) -> None:
    rows = [fill("sell", 105, "15:00"), fill("buy", 101, "16:00")]
    for row in rows:
        row.update(
            fee_amount=0.03,
            fee_source="broker_payload",
            fee_basis="per_fill_total",
            fee_currency="USD",
            slippage_bps=slippage,
        )
    write(session, rows)
    write(session.parent / "fill_events.jsonl", rows)
    cash = report.summarize_trade_history(session)["session_accounting"][DAY]
    assert cash["gross_pnl"] == 4 and cash["fee_cost"] == 0.06 and cash["net_pnl"] == 3.94


@pytest.mark.parametrize(
    "case",
    [
        "missing_marker",
        "duplicate_both",
        "different_id",
        "different_timestamp",
        "mixed_history",
        "fee_unknown",
    ],
)
def test_conflicting_sources_stay_unverified(session: Path, case: str) -> None:
    fills = session.parent / "fill_events.jsonl"
    rows = [json.loads(l) for l in fills.read_text().splitlines()]
    if case == "missing_marker":
        opening = boundary("14:29")
        del opening["positions_read_verified"]
        write(session.parent / "broker_position_boundaries.jsonl", [opening, boundary("21:01")])
    elif case == "duplicate_both":
        rows *= 2
        write(fills, rows)
    elif case == "different_id":
        rows[0]["fill_id"] = "other"
    elif case == "different_timestamp":
        rows[0]["ts"] = DAY + "T15:01:00Z"
    elif case == "mixed_history":
        rows[0]["account_id"] = "other"
    else:
        for r in rows:
            r.update(fee_amount=0.1, fee_source="configured_estimate")
        write(fills, rows)
    write(session, rows)
    cash = report.summarize_trade_history(session)["session_accounting"]
    if case == "fee_unknown":
        assert cash[DAY]["net_pnl"] is None
    else:
        assert not cash


def test_scoped_risk_metrics_do_not_filter_exact_cash_fills(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        dict(fill("buy", 100, "15:00"), fill_qty=0.25),
        dict(fill("sell", 102, "16:00"), fill_qty=0.25),
    ]
    write(session, rows)
    write(session.parent / "fill_events.jsonl", rows)
    path = session.parent / "custom.jsonl"
    (session.parent / "broker_position_boundaries.jsonl").rename(path)
    monkeypatch.setenv("AI_TRADING_BROKER_POSITION_BOUNDARIES_PATH", str(path))
    monkeypatch.setattr(report, "_runtime_gonogo_symbol_scope", lambda: {"OTHER"})
    summary = report.summarize_trade_history(session)
    assert summary["session_accounting"][DAY]["gross_pnl"] == 0.5
    assert summary["promotion_eligible_records"] == 0
    assert "before fees 0.5000" in report.format_text_report({"trade_history": summary})


def test_failed_positions_read_cannot_assert_flat(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from ai_trading.execution.live_trading import LiveTradingExecutionEngine

    engine = LiveTradingExecutionEngine.__new__(LiveTradingExecutionEngine)
    engine.trading_client = SimpleNamespace(get_all_positions=lambda: [])
    engine.execution_mode = "paper"
    engine._cycle_account = SimpleNamespace(id="paper-one")
    snapshots: list[dict[str, Any]] = []
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(
        engine, "_append_runtime_jsonl", lambda **kw: snapshots.append(kw["payload"])
    )
    for ok, response, expected in [(True, [], True), (False, None, False), (True, None, False)]:
        monkeypatch.setattr(
            engine,
            "_execute_broker_read_with_retry",
            lambda component, func: (True, [], None)
            if component == "open_orders"
            else (ok, response, None),
        )
        orders, positions = engine._fetch_broker_state()
        engine._update_broker_snapshot(orders, positions)
        assert snapshots[-1]["positions_read_verified"] is expected


def test_custom_fill_path_uses_canonical_boundary_root(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = session.parent
    (root / "runtime").mkdir()
    (root / "broker_position_boundaries.jsonl").rename(root / "runtime/broker_position_boundaries.jsonl")
    custom = (root / "fill_events.jsonl").rename(root / "custom.jsonl")
    monkeypatch.delenv("AI_TRADING_BROKER_POSITION_BOUNDARIES_PATH")
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(root))
    result = report.summarize_trade_history(session, fill_events_path=custom)
    assert result["session_accounting"][DAY]["gross_pnl"] == -4


def test_cached_comparison_rejects_account_switch_without_parquet(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = report.summarize_trade_history(session)
    cached = {"generated_at": DAY + "T21:02:00Z", "trade_history": summary}
    monkeypatch.setattr(recap, "_runtime_report_payload", lambda: cached)
    monkeypatch.setattr(recap, "_broker_portfolio_section", lambda *a, **k: {})
    monkeypatch.setattr(recap, "_collect_learning_snapshot", lambda *a, **k: {})
    monkeypatch.setattr(recap, "_after_hours_training_gate", lambda *a: {"ready": True})
    monkeypatch.setattr(
        recap, "_health_payload", lambda *a, **k: {"broker": {"account_id": "other"}}
    )
    preview = recap.tool_runtime_eod_summary_snapshot({})["snapshot"]
    assert preview["pnl_discrepancy"] == {"status": "not_comparable", "reason": "ambiguous_account"}
    # Production health can omit identity. Pin the report's account in that case.
    monkeypatch.setattr(recap, "_health_payload", lambda *a, **k: {"broker": {}})
    summary["broker_account_id"] = "different-cached-account"
    for local_history in (False, True):
        if local_history:
            import pandas as pd

            rows = [json.loads(line) for line in session.read_text().splitlines()]
            pd.DataFrame(rows).to_parquet(session.parent / "trade_history.parquet")
        preview = recap.tool_runtime_eod_summary_snapshot({})["snapshot"]
        assert preview["pnl_discrepancy"]["reason"] == "ambiguous_account"


@pytest.mark.parametrize("cache_date", ["2026-12-14", DAY])
def test_sender_reads_post_close_files_before_deduplication_is_recorded(
    session: Path, monkeypatch: pytest.MonkeyPatch, cache_date: str
) -> None:
    from datetime import datetime, tzinfo
    import pandas as pd

    minute = 2

    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "Clock":
            return cls(2026, 12, 15, 21, minute, tzinfo=recap.UTC).astimezone(tz)

    monkeypatch.setattr(recap, "datetime", Clock)
    monkeypatch.setattr(recap, "utc_now_iso", lambda: DAY + "T21:02:00Z")
    rows = [json.loads(l) for l in session.read_text().splitlines()]
    pd.DataFrame(rows).to_parquet(session.parent / "trade_history.parquet")
    monkeypatch.setattr(
        recap,
        "_runtime_report_payload",
        lambda: {
            "generated_at": cache_date + "T18:00:00Z",
            "trade_history": {"daily_trade_stats": [{"date": cache_date, "net_pnl": 100}]},
        },
    )
    monkeypatch.setattr(
        recap, "_health_payload", lambda *a, **k: {"status": "healthy", "reason": "market_closed"}
    )
    monkeypatch.setattr(recap, "_collect_learning_snapshot", lambda *a, **k: {})
    monkeypatch.setattr(recap, "_broker_portfolio_section", lambda *a, **k: {})
    monkeypatch.setattr(recap, "_after_hours_training_gate", lambda *a: {"ready": True})
    monkeypatch.setattr(recap, "_eod_state_path", lambda args: session.parent / "sent.json")
    monkeypatch.setattr(recap, "_slack_webhook_url", lambda args: "mock")
    monkeypatch.setattr(recap, "_post_slack_message", lambda *a, **k: 200)
    monkeypatch.setattr(
        recap, "_health_payload",
        lambda *a, **k: {"reason": "market_closed", "broker": {"account_id": "other"}},
    )
    wrong_account = recap.tool_runtime_eod_summary_snapshot({})["snapshot"]
    assert wrong_account["pnl_discrepancy"]["reason"] == "ambiguous_account"
    monkeypatch.setattr(
        recap, "_health_payload",
        lambda *a, **k: {"reason": "market_closed", "broker": {"account_id": "paper-one"}},
    )
    evidence = session.parent / "broker_position_boundaries.jsonl"
    write(evidence, [boundary("14:29")])
    pending = recap.tool_notify_eod_summary({"runtime_root": str(session.parent)})
    assert not pending["sent"] and pending["reason"] == "awaiting_close_observation"
    assert not (session.parent / "sent.json").exists()
    if cache_date == DAY:
        minute = 15
    else:
        write(evidence, [boundary("14:29"), boundary("21:01")])
    result = recap.tool_notify_eod_summary({"runtime_root": str(session.parent)})
    assert result["sent"] and result["report_date"] == DAY
    expected = "not_comparable" if minute == 15 else "matched"
    assert result["snapshot"]["pnl_discrepancy"]["status"] == expected
    assert result["snapshot"]["net_pnl"] == -4
    assert recap.tool_notify_eod_summary({})["reason"] == "already_sent_for_report_date"
