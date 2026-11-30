from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from ai_trading.tools import runtime_performance_report as rpt


def test_default_trade_history_path_uses_runtime_trade_history() -> None:
    assert rpt._DEFAULT_TRADE_HISTORY_PATH == "runtime/trade_history.parquet"


def test_pickle_trade_history_requires_explicit_trust(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    path = tmp_path / "trade_history.pkl"
    pd.DataFrame([{"symbol": "AAPL", "pnl": 1.0}]).to_pickle(path)

    with pytest.raises(RuntimeError, match="explicit trust"):
        rpt._load_trade_rows(path)


def test_pickle_trade_history_loads_when_explicitly_trusted(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    path = tmp_path / "trade_history.pkl"
    pd.DataFrame([{"symbol": "AAPL", "pnl": 1.0}]).to_pickle(path)

    rows = rpt._load_trade_rows(path, allow_trusted_pickle=True)

    assert rows == [{"symbol": "AAPL", "pnl": 1.0}]


def test_summarize_oms_lifecycle_parity_degrades_on_sqlalchemy_error(monkeypatch) -> None:
    from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

    import ai_trading.oms.invariants as invariants

    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_OMS_LIFECYCLE_PARITY_ENABLED", "1")
    monkeypatch.setattr(
        invariants,
        "evaluate_oms_lifecycle_parity_invariants",
        lambda **_kwargs: (_ for _ in ()).throw(
            SQLAlchemyTimeoutError("QueuePool limit reached", None, None)
        ),
    )

    summary = rpt.summarize_oms_lifecycle_parity()

    assert summary["enabled"] is True
    assert summary["available"] is False
    assert summary["ok"] is False
    assert summary["reason"] == "oms_lifecycle_parity_unavailable"
    assert "QueuePool limit reached" in summary["error"]


def test_summarize_broker_open_positions_times_out(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def _blocked_snapshot() -> dict[str, object]:
        started.set()
        release.wait(timeout=5.0)
        return {"broker_open_positions_available": True}

    monkeypatch.setattr(rpt, "is_test_runtime", lambda include_pytest_module=True: False)
    monkeypatch.setattr(rpt, "_fetch_broker_open_positions_snapshot", _blocked_snapshot)
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_BROKER_OPEN_POSITIONS_TIMEOUT_SECONDS",
        "0.01",
    )

    try:
        summary = rpt._summarize_broker_open_positions()
    finally:
        release.set()

    assert started.is_set()
    assert summary["broker_open_positions_available"] is False
    assert summary["broker_open_position_count"] == 0
    assert "broker_open_positions_timeout_after_" in summary["broker_open_positions_error"]


@pytest.mark.no_test_credentials
def test_fetch_broker_open_positions_hydrates_managed_secrets(monkeypatch) -> None:
    """A fresh process without credentials (offline report CLI) still hydrates."""
    import ai_trading.alpaca_api as alpaca_api
    from ai_trading.config import managed_secrets

    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    hydrated: list[tuple[str, ...]] = []

    class _Client:
        def get_all_positions(self):
            return [SimpleNamespace(symbol="AAPL", qty="3.5", side="long")]

    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_HYDRATE_MANAGED_SECRETS", "1")
    monkeypatch.setattr(
        managed_secrets,
        "hydrate_managed_secrets",
        lambda *, required_keys=(): hydrated.append(tuple(required_keys))
        or {"hydrated_count": len(tuple(required_keys))},
    )
    monkeypatch.setattr(alpaca_api, "_get_rest", lambda *, bars=False: _Client())

    summary = rpt._fetch_broker_open_positions_snapshot()

    assert hydrated == [("ALPACA_API_KEY", "ALPACA_SECRET_KEY")]
    assert summary["broker_open_positions_available"] is True
    assert summary["broker_open_positions"] == {"AAPL": 3.5}
    assert summary["broker_open_position_count"] == 1


@pytest.mark.no_test_credentials
@pytest.mark.parametrize(
    ("key", "secret", "expect_hydrate"),
    [
        ("loaded-key", "loaded-secret", False),
        ("loaded-key", None, True),
        (None, "loaded-secret", True),
        ("  ", "loaded-secret", True),
    ],
)
def test_report_hydration_skips_only_when_both_credentials_are_loaded(
    monkeypatch, key, secret, expect_hydrate,
) -> None:
    from ai_trading.config import managed_secrets

    for name, value in (("ALPACA_API_KEY", key), ("ALPACA_SECRET_KEY", secret)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_HYDRATE_MANAGED_SECRETS", "1")
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        managed_secrets,
        "hydrate_managed_secrets",
        lambda *, required_keys=(): calls.append(tuple(required_keys)) or {},
    )

    rpt._hydrate_runtime_report_broker_credentials()

    assert calls == ([("ALPACA_API_KEY", "ALPACA_SECRET_KEY")] if expect_hydrate else [])


@pytest.mark.no_test_credentials
def test_report_hydration_skips_when_credentials_are_runtime_overrides(monkeypatch) -> None:
    """In the bot, startup hydration leaves the keys as process overrides, not env vars."""
    from ai_trading.config import managed_secrets
    from ai_trading.config.management import (
        clear_runtime_env_override,
        set_runtime_env_override,
    )

    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_HYDRATE_MANAGED_SECRETS", "1")
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        managed_secrets,
        "hydrate_managed_secrets",
        lambda *, required_keys=(): calls.append(tuple(required_keys)) or {},
    )
    set_runtime_env_override("ALPACA_API_KEY", "override-key")
    set_runtime_env_override("ALPACA_SECRET_KEY", "override-secret")
    try:
        rpt._hydrate_runtime_report_broker_credentials()
    finally:
        clear_runtime_env_override("ALPACA_API_KEY")
        clear_runtime_env_override("ALPACA_SECRET_KEY")

    assert calls == []
    rpt._hydrate_runtime_report_broker_credentials()
    assert calls == [("ALPACA_API_KEY", "ALPACA_SECRET_KEY")]


@pytest.mark.parametrize("positions", [
    [SimpleNamespace(symbol="AAPL", qty="bad")],
    [SimpleNamespace(symbol="AAPL", qty="1"), SimpleNamespace(symbol="AAPL", qty="2")],
])
def test_fetch_broker_open_positions_rejects_invalid_or_duplicate_rows(
    monkeypatch, positions,
) -> None:
    import ai_trading.alpaca_api as alpaca_api

    class Client:
        def get_account(self):
            return SimpleNamespace(id="paper")

        def get_all_positions(self):
            return positions

    monkeypatch.setattr(alpaca_api, "_get_rest", lambda *, bars=False: Client())
    with pytest.raises(ValueError, match="invalid or duplicate broker position"):
        rpt._fetch_broker_open_positions_snapshot()


def test_summarize_oms_invariants_times_out(monkeypatch) -> None:
    import ai_trading.oms.invariants as invariants

    started = threading.Event()
    release = threading.Event()

    def _blocked_invariants(**_kwargs: object) -> dict[str, object]:
        started.set()
        release.wait(timeout=5.0)
        return {"ok": True}

    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_OMS_INVARIANTS_ENABLED", "1")
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_OMS_INVARIANTS_TIMEOUT_SECONDS",
        "0.01",
    )
    monkeypatch.setattr(
        invariants,
        "evaluate_oms_reconciliation_invariants",
        _blocked_invariants,
    )

    try:
        summary = rpt.summarize_oms_invariants()
    finally:
        release.set()

    assert started.is_set()
    assert summary["enabled"] is True
    assert summary["available"] is False
    assert summary["ok"] is False
    assert summary["reason"] == "oms_invariants_timeout"
    assert "oms_invariants_timeout_after_" in summary["error"]


def test_build_report_summarizes_trade_and_gate_data(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"

    trade_history_path.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "side": "buy", "pnl": 10},
                {"symbol": "MSFT", "side": "sell", "pnl": -4},
                {"symbol": "NVDA", "side": "buy", "pnl": 6},
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 20,
                "total_accepted_records": 5,
                "total_rejected_records": 15,
                "total_expected_net_edge_bps": -12.5,
                "gate_totals": {"COST_GATE": 11, "STOP_LOCK": 3, "OK_TRADE": 5},
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    trade = report["trade_history"]
    gate = report["gate_effectiveness"]
    assert trade["pnl_available"] is True
    assert trade["pnl_sum"] == 12
    assert trade["win_rate"] == 2 / 3
    assert gate["acceptance_rate"] == 0.25
    assert gate["top_gates"][0]["gate"] == "COST_GATE"
    assert gate["top_rejection_reasons_by_count"] == [
        {"gate": "COST_GATE", "count": 11},
        {"gate": "STOP_LOCK", "count": 3},
    ]
    assert gate["top_rejection_concentration_gate"] == "COST_GATE"
    assert gate["top_rejection_concentration_ratio"] == pytest.approx(11 / 15)


def test_build_report_treats_reward_as_realized_pnl(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "side": "buy", "reward": 2.5},
                {"symbol": "MSFT", "side": "sell", "reward": -1.0},
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 0, "total_accepted_records": 0, "total_rejected_records": 0}),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    trade = report["trade_history"]
    assert trade["pnl_available"] is True
    assert trade["pnl_sum"] == pytest.approx(1.5)
    assert trade["closed_trades"] == 2
    assert trade["pnl_basis"] == "reported_trade_pnl_fee_unassessed"
    assert "Reported pnl sum (fees unassessed)" in rpt.format_text_report(report)


def test_promotion_counts_exclude_ten_thousand_historical_and_shadow_rows(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    historical_rows = [
        {
            "symbol": "AAPL",
            "side": "buy",
            "qty": 1,
            "fill_price": 100.0,
            "timestamp": f"2026-07-20T14:{index % 60:02d}:00+00:00",
            "evidence_type": "historical_research",
        }
        for index in range(5_000)
    ]
    shadow_rows = [
        {
            "symbol": "MSFT",
            "side": "buy",
            "reward": 100.0,
            "evidence_type": "shadow_counterfactual",
        }
        for _index in range(5_000)
    ]
    paper_rows = [
        {
            "symbol": "AAPL",
            "side": "buy",
            "pnl": 2.0,
            "evidence_type": "paper_fill",
        },
        {
            "symbol": "MSFT",
            "side": "buy",
            "pnl": -1.0,
            "evidence_type": "paper_fill",
        },
    ]
    trade_history_path.write_text(
        json.dumps([*historical_rows, *shadow_rows, *paper_rows]),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )

    trade = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )["trade_history"]

    assert trade["closed_trades"] == 2
    assert trade["pnl_sum"] == pytest.approx(1.0)
    assert trade["records_loaded"] == 10_002
    assert trade["records"] == 10_002
    assert trade["promotion_eligible_records"] == 2
    evidence = trade["promotion_evidence"]
    assert evidence["eligible_records"] == 2
    assert evidence["excluded_records"] == 10_000
    assert evidence["excluded_by_evidence_type"] == {
        "historical_research": 5_000,
        "shadow_counterfactual": 5_000,
    }


def test_fill_execution_counts_but_order_execution_without_fill_does_not(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "reward": 1.25,
                    "evidence_type": "fill_execution",
                },
                {
                    "symbol": "MSFT",
                    "side": "buy",
                    "qty": 1,
                    "price": 100.0,
                    "timestamp": "2026-07-20T15:00:00+00:00",
                    "status": "submitted",
                    "evidence_type": "order_execution",
                },
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text("{}", encoding="utf-8")

    trade = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )["trade_history"]

    assert trade["closed_trades"] == 1
    assert trade["pnl_sum"] == pytest.approx(1.25)
    evidence = trade["promotion_evidence"]
    assert evidence["eligible_records"] == 1
    assert evidence["excluded_records"] == 1
    assert evidence["excluded_by_evidence_type"] == {"order_execution": 1}


def test_fill_event_pairs_exclude_historical_and_shadow_evidence(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    fill_events_path = tmp_path / "fill_events.jsonl"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "pnl": 1.0,
                    "evidence_type": "paper_fill",
                }
            ]
        ),
        encoding="utf-8",
    )
    fill_rows = []
    for evidence_type, symbol in (
        ("historical_research", "AAPL"),
        ("shadow_counterfactual", "MSFT"),
        ("fill_execution", "AMZN"),
    ):
        fill_rows.extend(
            [
                {
                    "symbol": symbol,
                    "side": "buy",
                    "qty": 1,
                    "fill_price": 100.0,
                    "timestamp": "2026-07-20T14:30:00+00:00",
                    "status": "filled",
                    "evidence_type": evidence_type,
                },
                {
                    "symbol": symbol,
                    "side": "sell",
                    "qty": 1,
                    "fill_price": 101.0,
                    "timestamp": "2026-07-20T14:31:00+00:00",
                    "status": "filled",
                    "evidence_type": evidence_type,
                },
            ]
        )
    fill_events_path.write_text(
        "\n".join(json.dumps(row) for row in fill_rows) + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text("{}", encoding="utf-8")

    trade = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        fill_events_path=fill_events_path,
    )["trade_history"]

    assert trade["fill_events_records_loaded"] == 6
    assert trade["fill_events_records"] == 2
    assert trade["promotion_evidence"]["fill_events"]["excluded_records"] == 4
    same_day = trade["same_day_fill_pair_stats"]["daily_trade_stats"]
    assert sum(int(row["trades"]) for row in same_day) == 1


def test_build_report_uses_blocked_gate_counts_for_rejection_concentration(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 100,
                "total_accepted_records": 30,
                "total_rejected_records": 70,
                "gate_totals": {
                    "SAFETY_TIER_ATTACK_SCALE": 60,
                    "RISK_PORTFOLIO_HARD_BLOCK": 8,
                    "OK_TRADE": 30,
                },
                "gate_attribution": {
                    "SAFETY_TIER_ATTACK_SCALE": {
                        "count": 60,
                        "accepted_records": 30,
                        "blocked_records": 2,
                    },
                    "RISK_PORTFOLIO_HARD_BLOCK": {
                        "count": 8,
                        "accepted_records": 0,
                        "blocked_records": 8,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    gate = report["gate_effectiveness"]
    assert gate["top_gates"][0]["gate"] == "SAFETY_TIER_ATTACK_SCALE"
    assert gate["top_rejection_reasons_by_count"][0]["gate"] == "RISK_PORTFOLIO_HARD_BLOCK"
    assert gate["top_rejection_concentration_gate"] == "RISK_PORTFOLIO_HARD_BLOCK"
    assert gate["top_rejection_concentration_ratio"] == pytest.approx(8 / 70)


def test_build_report_excludes_soft_scale_fallback_from_rejection_concentration(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 100,
                "total_accepted_records": 90,
                "total_rejected_records": 10,
                "gate_totals": {
                    "SAFETY_TIER_ATTACK_SCALE_RELAXED": 70,
                    "DERISK_PRIMARY_FEED_SCALE": 40,
                    "CAPACITY_THROTTLE_SCALE": 30,
                    "RISK_SYMBOL_SOFT_THROTTLE": 20,
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": 4,
                    "OK_TRADE": 90,
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    gate = report["gate_effectiveness"]
    assert gate["top_rejection_reasons_by_count"] == [
        {"gate": "PRE_EXECUTION_ORDER_CHECKS_FAILED", "count": 4}
    ]
    assert gate["top_rejection_concentration_gate"] == "PRE_EXECUTION_ORDER_CHECKS_FAILED"
    assert gate["top_rejection_concentration_ratio"] == pytest.approx(4 / 10)


def test_build_report_clamps_rejection_concentration_to_rejected_records(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 25,
                "total_accepted_records": 5,
                "total_rejected_records": 20,
                "gate_totals": {"PRE_EXECUTION_ORDER_CHECKS_FAILED": 25},
                "gate_attribution": {
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": {
                        "count": 25,
                        "blocked_records": 25,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    concentration = report["gate_effectiveness"]["rejection_concentration"][0]
    assert concentration == {
        "gate": "PRE_EXECUTION_ORDER_CHECKS_FAILED",
        "count": 20,
        "ratio": pytest.approx(1.0),
    }


def test_build_report_excludes_non_blocking_model_tags_from_rejection_concentration(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 40,
                "total_accepted_records": 20,
                "total_rejected_records": 20,
                "gate_totals": {
                    "EXPECTED_CAPTURE_MODEL_LEARNED": 15,
                    "RANK_DOWNSIDE_OVERLAP_CAP": 12,
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": 5,
                    "OK_TRADE": 20,
                },
                "gate_attribution": {
                    "EXPECTED_CAPTURE_MODEL_LEARNED": {
                        "count": 15,
                        "accepted_records": 0,
                        "blocked_records": 15,
                    },
                    "RANK_DOWNSIDE_OVERLAP_CAP": {
                        "count": 12,
                        "accepted_records": 0,
                        "blocked_records": 12,
                    },
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": {
                        "count": 5,
                        "accepted_records": 0,
                        "blocked_records": 5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    gate = report["gate_effectiveness"]
    assert gate["top_rejection_concentration_gate"] == "PRE_EXECUTION_ORDER_CHECKS_FAILED"
    assert gate["top_rejection_concentration_ratio"] == pytest.approx(5 / 20)


def test_build_report_excludes_ok_trade_from_fallback_rejection_concentration(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 100,
                "total_accepted_records": 80,
                "total_rejected_records": 20,
                "gate_totals": {
                    "OK_TRADE": 80,
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": 5,
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    gate = report["gate_effectiveness"]
    assert gate["top_gates"][0]["gate"] == "OK_TRADE"
    assert gate["top_rejection_concentration_gate"] == "PRE_EXECUTION_ORDER_CHECKS_FAILED"
    assert gate["top_rejection_concentration_ratio"] == pytest.approx(5 / 20)


def test_build_report_includes_execution_vs_alpha_attribution(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 5,
                    "entry_price": 100.0,
                    "entry_time": "2026-03-20T14:30:00+00:00",
                    "fee_bps": 0.0,
                    "slippage_bps": 4.0,
                },
                {
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": 5,
                    "entry_price": 103.0,
                    "entry_time": "2026-03-20T15:30:00+00:00",
                    "fee_bps": 0.0,
                    "slippage_bps": 2.0,
                },
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 100,
                "total_accepted_records": 20,
                "total_rejected_records": 80,
                "total_expected_net_edge_bps": 200.0,
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    attribution = report["execution_vs_alpha"]
    assert attribution["available"] is True
    assert attribution["realized_net_edge_bps"] is not None
    assert attribution["slippage_drag_bps"] is not None
    assert attribution["expected_edge_per_accept_bps"] == pytest.approx(10.0)
    assert attribution["expected_edge_per_accept_bps_raw"] == pytest.approx(10.0)
    assert attribution["edge_realism_gap_ratio"] is not None
    assert isinstance(attribution["daily"], list)


def test_summarize_execution_vs_alpha_clips_outlier_expected_edge_and_uses_notional_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_ABS_CAP_BPS", "20.0")
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_EXPECTED_EDGE_CLIP_MIN_SAMPLES", "99")

    attribution = rpt.summarize_execution_vs_alpha(
        trade_summary={
            "total_entry_notional": 200_000.0,
            "pnl_sum": 200.0,
            "slippage_drag_bps": 4.0,
            "daily_expectancy": [
                {
                    "date": "2026-04-01",
                    "trades": 12,
                    "entry_notional": 150_000.0,
                    "net_edge_bps": 8.0,
                },
                {
                    "date": "2026-04-02",
                    "trades": 3,
                    "entry_notional": 50_000.0,
                    "net_edge_bps": 16.0,
                },
            ],
        },
        gate_summary={
            "total_expected_net_edge_bps": 1_000.0,
            "accepted_records": 20,
            "daily_gate_stats": [
                {
                    "date": "2026-04-01",
                    "accepted_records": 10,
                    "total_expected_net_edge_bps": 30.0,
                },
                {
                    "date": "2026-04-02",
                    "accepted_records": 10,
                    "total_expected_net_edge_bps": 970.0,
                },
            ],
        },
    )

    assert attribution["realized_net_edge_bps"] == pytest.approx(10.0)
    assert attribution["expected_edge_per_accept_bps_raw"] == pytest.approx(50.0)
    assert attribution["expected_edge_per_accept_bps"] == pytest.approx(11.5)
    assert attribution["expected_edge_per_traded_notional_bps"] == pytest.approx(7.25)
    assert attribution["expected_edge_for_realism_bps"] == pytest.approx(7.25)
    assert attribution["edge_realism_gap_ratio"] == pytest.approx(10.0 / 7.25)
    clip = attribution["expected_edge_clip"]
    assert clip["applied"] is True
    assert clip["changed_samples"] == 1
    assert clip["abs_cap_bps"] == pytest.approx(20.0)
    assert attribution["daily"][1]["expected_edge_per_accept_bps_raw"] == pytest.approx(97.0)
    assert attribution["daily"][1]["expected_edge_per_accept_bps"] == pytest.approx(20.0)


def test_summarize_post_trade_attribution_ledger_decomposes_error_components() -> None:
    ledger = rpt.summarize_post_trade_attribution_ledger(
        trade_summary={},
        gate_summary={
            "total_records": 60,
            "accepted_records": 20,
            "rejected_records": 40,
            "daily_gate_stats": [
                {
                    "date": "2026-04-08",
                    "accepted_records": 2,
                    "rejected_records": 4,
                }
            ],
        },
        execution_vs_alpha={
            "available": True,
            "realized_net_edge_bps": 3.0,
            "pre_execution_edge_bps_est": 5.0,
            "expected_edge_for_realism_bps": 8.0,
            "expected_edge_per_accept_bps": 8.0,
            "slippage_drag_bps": 2.0,
            "daily": [
                {
                    "date": "2026-04-08",
                    "realized_net_edge_bps": 3.0,
                    "expected_edge_per_accept_bps": 8.0,
                }
            ],
        },
    )

    assert ledger["available"] is True
    assert ledger["alpha_error_bps"] == pytest.approx(-3.0)
    assert ledger["execution_error_bps"] == pytest.approx(-2.0)
    assert ledger["gate_overblocking_opportunity_bps"] == pytest.approx(16.0)
    assert ledger["decomposition_residual_bps"] == pytest.approx(0.0)
    assert isinstance(ledger["daily_scorecard"], list)
    assert ledger["daily_scorecard"][0]["gate_overblocking_opportunity_bps"] == pytest.approx(
        16.0
    )


def test_build_report_includes_edge_realism_snapshot(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    edge_realism_state_path = tmp_path / "edge_realism_state.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "side": "buy", "pnl": 5.0},
                {"symbol": "AAPL", "side": "sell", "pnl": -2.0},
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 1, "total_accepted_records": 1, "total_rejected_records": 0}),
        encoding="utf-8",
    )
    edge_realism_state_path.write_text(
        json.dumps(
            {
                "version": 1,
                "updated_at": "2026-04-01T00:00:00+00:00",
                "global": {
                    "samples": 12,
                    "mean_realized_to_expected_ratio": 0.71,
                    "mean_realized_net_edge_bps": 1.4,
                    "mean_expected_net_edge_bps": 2.0,
                },
                "buckets": {
                    "aapl:buy:midday:11:trend:normal": {
                        "samples": 6,
                        "mean_realized_to_expected_ratio": 0.66,
                        "mean_realized_net_edge_bps": 1.2,
                        "mean_expected_net_edge_bps": 1.8,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        edge_realism_state_path=edge_realism_state_path,
    )

    edge_realism = report["edge_realism"]
    assert edge_realism["valid"] is True
    assert edge_realism["global_samples"] == 12
    assert edge_realism["global_mean_realized_to_expected_ratio"] == pytest.approx(0.71)
    assert edge_realism["bucket_count"] == 1


def test_build_report_includes_policy_and_uncertainty_diagnostics(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    policy_ablation_state_path = tmp_path / "policy_ablation_state.json"
    policy_runtime_toggles_path = tmp_path / "policy_runtime_toggles.json"
    uncertainty_capital_state_path = tmp_path / "uncertainty_capital_state.json"

    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 10,
                "total_accepted_records": 2,
                "total_rejected_records": 8,
                "gate_root_totals": {"LIQUIDITY_PARTICIPATION": 5},
                "gate_root_attribution": {
                    "LIQUIDITY_PARTICIPATION": {"count": 5, "blocked_records": 5}
                },
            }
        ),
        encoding="utf-8",
    )
    policy_ablation_state_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-04-08T20:00:00+00:00",
                "slices": {
                    "GATE:LIQUIDITY_PARTICIPATION": {
                        "events": 40,
                        "accepted": 2,
                        "rejected": 38,
                        "mean_edge_proxy_bps": -4.2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    policy_runtime_toggles_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-04-08T20:01:00+00:00",
                "disabled_slices": ["GATE:LIQUIDITY_PARTICIPATION"],
                "toggles": {
                    "rankers": {"bandit_enabled": False},
                    "disabled_gate_roots": ["LIQUIDITY_PARTICIPATION"],
                    "disabled_sleeves": [],
                },
            }
        ),
        encoding="utf-8",
    )
    uncertainty_capital_state_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-04-08T20:02:00+00:00",
                "total_events": 100,
                "scaled_events": 60,
                "blocked_events": 8,
                "score_mean": 0.44,
                "scale_mean": 0.73,
                "bayesian_high_score_posterior": 0.22,
                "quantiles": {"score_p50": 0.4, "score_p80": 0.7, "score_p95": 0.9},
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        policy_ablation_state_path=policy_ablation_state_path,
        policy_runtime_toggles_path=policy_runtime_toggles_path,
        uncertainty_capital_state_path=uncertainty_capital_state_path,
    )

    assert report["policy_ablation"]["valid"] is True
    assert report["policy_ablation"]["slice_count"] == 1
    assert report["policy_runtime_toggles"]["valid"] is True
    assert report["policy_runtime_toggles"]["disabled_slice_count"] == 1
    assert report["uncertainty_capital"]["valid"] is True
    assert report["uncertainty_capital"]["total_events"] == 100
    assert report["gate_effectiveness"]["top_gates_source"] == "gate_root_totals"


def test_build_report_includes_slippage_root_cause_attribution(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "exit_price": 101.0,
                    "entry_time": "2026-04-08T13:40:00+00:00",
                    "exit_time": "2026-04-08T13:55:00+00:00",
                    "pnl": 8.0,
                    "slippage_bps": 8.0,
                    "session_regime": "opening",
                    "market_regime": "trend",
                    "volatility_regime": "high",
                },
                {
                    "symbol": "MSFT",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "exit_price": 100.5,
                    "entry_time": "2026-04-08T19:10:00+00:00",
                    "exit_time": "2026-04-08T19:25:00+00:00",
                    "pnl": 3.0,
                    "slippage_bps": 2.0,
                    "session_regime": "closing",
                    "market_regime": "sideways",
                    "volatility_regime": "low",
                },
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 2, "total_accepted_records": 2, "total_rejected_records": 0}),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    root_cause = report["trade_history"]["slippage_root_cause_attribution"]
    assert root_cause["available"] is True
    assert root_cause["overall_slippage_drag_bps"] is not None
    assert root_cause["by_symbol_top"][0]["symbol"] == "AAPL"
    assert any(row["session"] == "opening" for row in root_cause["by_session"])
    assert any(row["regime"] == "trend:high" for row in root_cause["by_regime_top"])


def test_build_report_includes_counterfactual_learning_summary(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    counterfactual_state_path = tmp_path / "counterfactual_learning_state.json"

    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps({"total_records": 1, "total_accepted_records": 1, "total_rejected_records": 0}),
        encoding="utf-8",
    )
    counterfactual_state_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-04-08T20:00:00+00:00",
                "global": {
                    "events": 12,
                    "accepted": 5,
                    "rejected": 7,
                    "accept_rate": 5.0 / 12.0,
                    "dr_mean_bps": 1.8,
                    "ips_mean_bps": 1.3,
                    "missed_dr_sum_bps": 14.2,
                },
                "buckets": {
                    "AAPL:opening": {"events": 8},
                    "MSFT:closing": {"events": 4},
                },
            }
        ),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        counterfactual_state_path=counterfactual_state_path,
    )

    counterfactual = report["counterfactual_learning"]
    assert counterfactual["valid"] is True
    assert counterfactual["total_events"] == 12
    assert counterfactual["accepted"] == 5
    assert counterfactual["rejected"] == 7
    assert counterfactual["bucket_count"] == 2
    assert counterfactual["active_learning"] is True


def test_format_text_report_handles_missing_inputs(tmp_path: Path) -> None:
    report = rpt.build_report(
        trade_history_path=tmp_path / "missing_trade_history.json",
        gate_summary_path=tmp_path / "missing_gate_summary.json",
    )

    output = rpt.format_text_report(report)

    assert "exists=False" in output
    assert "Realized pnl: unavailable" in output


def test_build_report_reconstructs_fifo_realized_pnl(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"

    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "entry_time": "2026-01-02T14:30:00+00:00",
                    "fee_bps": 10,
                    "slippage_bps": 2,
                    "strategy": "alpha",
                },
                {
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": 10,
                    "entry_price": 103.0,
                    "entry_time": "2026-01-02T20:30:00+00:00",
                    "fee_bps": 10,
                    "slippage_bps": 1,
                    "strategy": "alpha",
                },
                {
                    "symbol": "MSFT",
                    "side": "sell",
                    "qty": 5,
                    "entry_price": 200.0,
                    "entry_time": "2026-01-02T15:00:00+00:00",
                    "fee_bps": 10,
                    "slippage_bps": 3,
                    "strategy": "beta",
                },
                {
                    "symbol": "MSFT",
                    "side": "buy",
                    "qty": 5,
                    "entry_price": 210.0,
                    "entry_time": "2026-01-03T16:00:00+00:00",
                    "fee_bps": 10,
                    "slippage_bps": 2,
                    "strategy": "beta",
                },
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 0, "total_accepted_records": 0, "total_rejected_records": 0}),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )
    trade = report["trade_history"]

    assert trade["pnl_available"] is True
    assert trade["pnl_source"] == "fifo_reconstructed_from_fills"
    assert trade["pnl_records"] == 2
    assert trade["open_lot_count"] == 0
    assert trade["pnl_sum"] == pytest.approx(-24.893, rel=1e-6)
    assert trade["top_loss_drivers"]["symbols"][0]["name"] == "MSFT"
    assert trade["daily_expectancy"][-1]["date"] == "2026-01-03"


def test_build_report_separates_live_and_reconcile_fill_expectancy(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    order_events_path = tmp_path / "order_events.jsonl"

    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 1,
                    "entry_price": 100.0,
                    "entry_time": "2026-02-02T14:30:00+00:00",
                    "order_id": "live-1",
                },
                {
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": 1,
                    "entry_price": 101.0,
                    "entry_time": "2026-02-02T15:30:00+00:00",
                    "order_id": "live-2",
                },
                {
                    "symbol": "MSFT",
                    "side": "buy",
                    "qty": 1,
                    "entry_price": 200.0,
                    "entry_time": "2026-02-02T16:00:00+00:00",
                    "order_id": "reconcile-1",
                },
                {
                    "symbol": "MSFT",
                    "side": "sell",
                    "qty": 1,
                    "entry_price": 190.0,
                    "entry_time": "2026-02-02T17:00:00+00:00",
                    "order_id": "reconcile-2",
                },
            ]
        ),
        encoding="utf-8",
    )
    order_events_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "ts": "2026-02-02T14:30:10+00:00",
                        "order_id": "live-1",
                        "source": "initial",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T15:30:10+00:00",
                        "order_id": "live-2",
                        "source": "final",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T16:00:10+00:00",
                        "order_id": "reconcile-1",
                        "source": "broker_reconcile",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T17:00:10+00:00",
                        "order_id": "reconcile-2",
                        "source": "broker_reconcile",
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 0, "total_accepted_records": 0, "total_rejected_records": 0}),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )
    trade = report["trade_history"]

    assert trade["pnl_available"] is True
    assert trade["closed_trades"] == 2
    assert trade["closed_trades_by_fill_source"]["live"] == 1
    assert trade["closed_trades_by_fill_source"]["reconcile_backfill"] == 1
    assert trade["daily_expectancy_live"][0]["net_pnl"] == pytest.approx(1.0)
    assert trade["daily_expectancy_reconcile_backfill"][0]["net_pnl"] == pytest.approx(-10.0)


def test_build_order_source_lookup_prefers_live_source_over_reconcile(tmp_path: Path) -> None:
    order_events_path = tmp_path / "order_events.jsonl"
    order_events_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "ts": "2026-02-02T14:30:00+00:00",
                        "order_id": "mixed-order",
                        "source": "initial",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T14:31:00+00:00",
                        "order_id": "mixed-order",
                        "source": "broker_reconcile",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T14:32:00+00:00",
                        "order_id": "mixed-order",
                        "source": None,
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-02T14:30:00+00:00",
                        "order_id": "reconcile-only-order",
                        "source": "broker_reconcile",
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    lookup = rpt._build_order_source_lookup(order_events_path)

    assert lookup["mixed-order"] == "live"
    assert lookup["reconcile-only-order"] == "reconcile_backfill"


def test_build_report_prefers_live_lookup_when_row_source_is_reconcile(
    tmp_path: Path,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    order_events_path = tmp_path / "order_events.jsonl"

    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 1,
                    "entry_price": 100.0,
                    "entry_time": "2026-02-03T14:30:00+00:00",
                    "order_id": "mix-live-1",
                    "source": "broker_reconcile",
                },
                {
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": 1,
                    "entry_price": 101.0,
                    "entry_time": "2026-02-03T15:30:00+00:00",
                    "order_id": "mix-live-2",
                    "source": "broker_reconcile",
                },
            ]
        ),
        encoding="utf-8",
    )
    order_events_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "ts": "2026-02-03T14:30:10+00:00",
                        "order_id": "mix-live-1",
                        "source": "initial",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-03T14:31:10+00:00",
                        "order_id": "mix-live-1",
                        "source": "broker_reconcile",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-03T15:30:10+00:00",
                        "order_id": "mix-live-2",
                        "source": "initial",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-02-03T15:31:10+00:00",
                        "order_id": "mix-live-2",
                        "source": "broker_reconcile",
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 0, "total_accepted_records": 0, "total_rejected_records": 0}),
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )
    trade = report["trade_history"]

    assert trade["closed_trades"] == 1
    assert trade["closed_trades_by_fill_source"].get("live", 0) == 1
    assert trade["closed_trades_by_fill_source"].get("reconcile_backfill", 0) == 0


def test_build_report_enriches_direct_rows_with_tca_costs(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    tca_path = tmp_path / "tca_records.jsonl"

    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "exit_price": 101.0,
                    "entry_time": "2026-02-01T14:30:00+00:00",
                    "exit_time": "2026-02-01T15:00:00+00:00",
                    "reward": 10.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 1, "total_accepted_records": 1, "total_rejected_records": 0}),
        encoding="utf-8",
    )
    tca_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "buy",
                        "qty": 10,
                        "fill_price": 100.0,
                        "ts": "2026-02-01T14:30:00+00:00",
                        "fees": 1.0,
                        "is_bps": 5.0,
                    }
                ),
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "sell",
                        "qty": 10,
                        "fill_price": 101.0,
                        "ts": "2026-02-01T15:00:00+00:00",
                        "fees": 1.0,
                        "is_bps": 6.0,
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        tca_path=tca_path,
    )
    trade = report["trade_history"]

    assert trade["pnl_available"] is True
    assert trade["closed_trades"] == 1
    assert trade["total_fee_cost"] == pytest.approx(2.0)
    assert trade["total_slippage_cost"] == pytest.approx(1.106, rel=1e-6)
    assert trade["pnl_sum"] == pytest.approx(6.894, rel=1e-6)
    assert trade["cost_enrichment"]["matched_legs"] == 2
    assert trade["cost_enrichment"]["enriched_trades"] == 1
    assert trade["cost_attribution"]["fee_sources"]["tca_matched"] == 1
    assert trade["cost_attribution"]["fee_evidence"]["estimated"] == 1
    assert trade["cost_attribution"]["slippage_sources"]["tca_matched"] == 1
    assert trade["daily_expectancy"][0]["fee_cost"] == pytest.approx(2.0)
    assert trade["daily_expectancy"][0]["slippage_cost"] == pytest.approx(1.106, rel=1e-6)


@pytest.mark.parametrize("fee_fields", [{}, {"fees": 0.0}])
def test_tca_match_without_fee_evidence_does_not_claim_net_pnl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fee_fields: dict[str, float]
) -> None:
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_FEE_BPS_FALLBACK", "0")
    monkeypatch.setenv("AI_TRADING_ESTIMATED_FEE_BPS", "0")
    monkeypatch.setenv("AI_TRADING_POLICY_FEE_BPS", "0")
    rpt._runtime_fee_bps_fallback.cache_clear()
    trade_path = tmp_path / "trade_history.json"
    gate_path = tmp_path / "gate_effectiveness_summary.json"
    tca_path = tmp_path / "tca.jsonl"
    trade_path.write_text(json.dumps([{
        "symbol": "AAPL", "side": "buy", "qty": 10,
        "entry_price": 100.0, "exit_price": 101.0,
        "entry_time": "2026-02-01T14:30:00+00:00",
        "exit_time": "2026-02-01T15:00:00+00:00", "reward": 10.0,
    }]), encoding="utf-8")
    gate_path.write_text("{}", encoding="utf-8")
    tca_path.write_text("\n".join(json.dumps({
        "symbol": "AAPL", "side": side, "qty": 10,
        "fill_price": price, "ts": timestamp, **fee_fields,
    }) for side, price, timestamp in (
        ("buy", 100.0, "2026-02-01T14:30:00+00:00"),
        ("sell", 101.0, "2026-02-01T15:00:00+00:00"),
    )) + "\n", encoding="utf-8")

    report = rpt.build_report(
        trade_history_path=trade_path,
        gate_summary_path=gate_path,
        tca_path=tca_path,
    )
    trade = report["trade_history"]

    assert trade["closed_trades"] == 1
    assert trade["pnl_available"] is False
    assert trade["pnl_unavailable_reason"] == "fee_evidence_unknown"
    assert trade["pnl_sum"] is None
    assert trade["total_fee_cost"] is None
    assert trade["cost_attribution"]["fee_sources"].get("tca_matched", 0) == 0
    assert trade["cost_attribution"]["fee_evidence"]["unknown"] == 1
    assert trade["cost_enrichment"]["trades_with_unknown_fee"] == 1
    assert "incomplete fee evidence" in rpt.format_text_report(report)
    rpt._runtime_fee_bps_fallback.cache_clear()


def test_tca_verified_zero_fee_requires_explicit_per_fill_basis(tmp_path: Path) -> None:
    trade_path = tmp_path / "trade_history.json"
    gate_path = tmp_path / "gate_effectiveness_summary.json"
    tca_path = tmp_path / "tca.jsonl"
    trade_path.write_text(json.dumps([{
        "symbol": "AAPL", "side": "buy", "qty": 10,
        "entry_price": 100.0, "exit_price": 101.0,
        "entry_time": "2026-02-01T14:30:00+00:00",
        "exit_time": "2026-02-01T15:00:00+00:00", "reward": 10.0,
    }]), encoding="utf-8")
    gate_path.write_text("{}", encoding="utf-8")
    tca_path.write_text("\n".join(json.dumps({
        "symbol": "AAPL", "side": side, "qty": 10,
        "fill_price": price, "ts": timestamp, "fees": 0.0,
        "fee_source": "broker_activity", "fee_basis": "per_fill_total",
        "fee_currency": "USD",
    }) for side, price, timestamp in (
        ("buy", 100.0, "2026-02-01T14:30:00+00:00"),
        ("sell", 101.0, "2026-02-01T15:00:00+00:00"),
    )) + "\n", encoding="utf-8")

    trade = rpt.build_report(
        trade_history_path=trade_path,
        gate_summary_path=gate_path,
        tca_path=tca_path,
    )["trade_history"]

    assert trade["pnl_available"] is True
    assert trade["total_fee_cost"] == 0.0
    assert trade["cost_attribution"]["fee_evidence"]["verified"] == 1
    assert trade["cost_attribution"]["fee_sources"]["tca_matched"] == 1


def test_partial_tca_fee_evidence_does_not_complete_round_trip() -> None:
    direct_trades = rpt._direct_closed_trades([{
        "symbol": "AAPL", "side": "buy", "qty": 10,
        "entry_price": 100.0, "exit_price": 101.0,
        "entry_time": "2026-02-01T14:30:00+00:00",
        "exit_time": "2026-02-01T15:00:00+00:00",
        "reward": 10.0, "fee": 0.0,
    }])
    enriched, coverage = rpt._enrich_direct_trades_with_tca_costs(
        direct_trades,
        tca_records=[{
            "symbol": "AAPL", "side": "buy", "qty": 10,
            "fill_price": 100.0, "ts": "2026-02-01T14:30:00+00:00",
            "fees": 1.0,
        }],
    )

    assert coverage["matched_legs"] == 1
    assert coverage["trades_with_unknown_fee"] == 1
    assert enriched[0]["_fee_evidence"] == "unknown"
    assert enriched[0]["_fee_source"] != "tca_matched"


def test_resolve_fee_amount_uses_env_fallback_bps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_FEE_BPS_FALLBACK", "12")
    rpt._runtime_fee_bps_fallback.cache_clear()
    amount, source = rpt._resolve_fee_amount_with_source({}, qty=10.0, price=100.0)
    assert amount == pytest.approx(1.2)
    assert source == "env_fee_bps_fallback"
    rpt._runtime_fee_bps_fallback.cache_clear()


def test_build_report_includes_broker_open_position_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps([{"symbol": "AAPL", "side": "buy", "pnl": 10.0}]),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 10,
                "total_accepted_records": 4,
                "total_rejected_records": 6,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 2,
            "broker_open_positions": {"AAPL": 5.0, "MSFT": -3.0},
            "broker_open_position_snapshots": {
                "AAPL": {"symbol": "AAPL", "qty": 5.0, "provider": "alpaca"},
                "MSFT": {"symbol": "MSFT", "qty": -3.0, "provider": "alpaca"},
            },
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    trade = report["trade_history"]
    assert trade["broker_open_positions_available"] is True
    assert trade["broker_open_position_count"] == 2
    assert trade["broker_open_positions"] == {"AAPL": 5.0, "MSFT": -3.0}
    assert trade["broker_open_position_snapshots"]["AAPL"]["provider"] == "alpaca"


def test_build_report_reports_reconstructed_open_position_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "entry_time": "2026-03-01T15:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 1,
            "broker_open_positions": {"AAPL": 10.0},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    trade = report["trade_history"]
    assert trade["pnl_available"] is False
    assert trade["reconstructed_open_lot_count"] == 1
    assert trade["reconstructed_open_position_count"] == 1
    assert trade["reconstructed_open_positions"] == {"AAPL": 10.0}
    assert trade["open_lot_count"] == 1
    assert trade["open_positions"] == {"AAPL": 10.0}
    assert trade["open_position_reconciliation"]["available"] is False
    reconciliation = trade["diagnostic_open_position_reconciliation"]
    assert reconciliation["available"] is True
    assert reconciliation["symbol_mismatch_count"] == 0


def test_build_report_flags_broker_vs_reconstructed_position_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "entry_time": "2026-03-01T15:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 1,
            "broker_open_positions": {"AAPL": 7.0},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    assert report["trade_history"]["open_position_reconciliation"]["available"] is False
    reconciliation = report["trade_history"]["diagnostic_open_position_reconciliation"]
    assert reconciliation["available"] is True
    assert reconciliation["symbol_mismatch_count"] == 1
    assert reconciliation["top_mismatches"][0]["symbol"] == "AAPL"
    assert reconciliation["top_mismatches"][0]["delta_qty"] == pytest.approx(3.0)


def test_build_report_prefers_fill_events_for_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    fill_events_path = tmp_path / "fill_events.jsonl"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "entry_time": "2026-03-01T15:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    fill_events_path.write_text(
        json.dumps(
            {
                "symbol": "AAPL",
                "side": "buy",
                "qty": 7,
                "entry_price": 100.0,
                "entry_time": "2026-03-01T15:00:00+00:00",
                "order_id": "ord-1",
                "fill_id": "fill-1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 1,
            "broker_open_positions": {"AAPL": 7.0},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        fill_events_path=fill_events_path,
    )

    trade = report["trade_history"]
    assert trade["reconstructed_open_positions"] == {"AAPL": 10.0}
    assert trade["open_positions"] == {"AAPL": 7.0}
    assert trade["reconciliation_open_positions_source"] == "fill_events"
    assert trade["open_position_reconciliation"]["available"] is False
    reconciliation = trade["diagnostic_open_position_reconciliation"]
    assert reconciliation["available"] is True
    assert reconciliation["source"] == "fill_events"
    assert reconciliation["symbol_mismatch_count"] == 0


def test_build_report_preserves_extreme_mismatch_even_with_legacy_fallback_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    fill_events_path = tmp_path / "fill_events.jsonl"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "entry_time": "2026-03-01T15:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    fill_events_path.write_text(
        json.dumps(
            {
                "symbol": "AAPL",
                "side": "buy",
                "qty": 9,
                "entry_price": 100.0,
                "entry_time": "2026-03-01T15:00:00+00:00",
                "order_id": "ord-1",
                "fill_id": "fill-1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_RECONCILIATION_FALLBACK_TO_BROKER_ENABLED",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_RECONCILIATION_FALLBACK_TO_BROKER_ABS_DELTA_RATIO",
        "0.5",
    )
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_RECONCILIATION_FALLBACK_TO_BROKER_MISMATCH_COUNT",
        "1",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 1,
            "broker_open_positions": {"MSFT": 2.0},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        fill_events_path=fill_events_path,
    )

    trade = report["trade_history"]
    assert trade["reconstructed_open_positions"] == {"AAPL": 10.0}
    assert trade["open_positions"] == {"AAPL": 9.0}
    assert trade["reconciliation_open_positions_source"] == "fill_events"
    assert trade["open_position_reconciliation"]["available"] is False
    reconciliation = trade["diagnostic_open_position_reconciliation"]
    assert reconciliation["available"] is True
    assert reconciliation["source"] == "fill_events"
    assert reconciliation["symbol_mismatch_count"] == 2


def test_build_report_preserves_ledger_discrepancy_when_broker_is_flat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    fill_events_path = tmp_path / "fill_events.jsonl"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 1,
                    "pnl": 1.0,
                    "entry_price": 100.0,
                    "exit_price": 101.0,
                    "timestamp": "2026-03-01T15:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    fill_events_path.write_text(
        json.dumps(
            {
                "symbol": "AAPL",
                "side": "buy",
                "qty": 10,
                "entry_price": 100.0,
                "entry_time": "2026-03-01T15:00:00+00:00",
                "order_id": "ord-stale",
                "fill_id": "fill-stale",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 0,
            "broker_open_positions": {},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        fill_events_path=fill_events_path,
    )

    trade = report["trade_history"]
    assert trade["reconciliation_open_positions_source"] == "trade_history"
    assert trade["reconstructed_open_positions_authority"] == "diagnostic_only"
    assert trade["reconciliation_evidence_scope"] == "unbounded_local_events"
    assert trade["verified_broker_ledger_applied"] is False
    assert trade["open_position_reconciliation"]["available"] is False
    reconciliation = trade["diagnostic_open_position_reconciliation"]
    assert reconciliation["available"] is True
    assert reconciliation["source"] == "trade_history"
    assert reconciliation["symbol_mismatch_count"] == 1


def _position_evidence(now: datetime) -> tuple[dict[str, object], dict[str, object]]:
    opening_time = now - timedelta(seconds=50)
    closing_time = now - timedelta(seconds=20)
    fetched_time = now - timedelta(seconds=10)
    observed_time = now - timedelta(seconds=5)
    account_id = "paper-account"
    opening = {
        "account_id": account_id,
        "trading_mode": "paper",
        "positions_complete": True,
        "timestamp": opening_time.isoformat(),
        "positions": {},
    }
    closing = {**opening, "timestamp": closing_time.isoformat(), "positions": {"AAPL": "1"}}
    snapshot = {
        "account_id": account_id,
        "trading_mode": "paper",
        "pagination_complete": True,
        "after": (now - timedelta(minutes=2)).isoformat(),
        "fetched_at": fetched_time.isoformat(),
        "activities": [{
            "id": "broker-fill-1", "activity_type": "FILL", "order_id": "broker-order-1",
            "symbol": "AAPL", "side": "buy", "qty": "1",
            "transaction_time": (now - timedelta(seconds=30)).isoformat(),
        }],
    }
    broker = {
        "broker_open_positions_available": True,
        "broker_account_id": account_id,
        "broker_positions_observed_at": observed_time.isoformat(),
        "broker_open_positions": {"AAPL": 1.0},
    }
    return {"snapshot": snapshot, "opening": opening, "closing": closing}, broker


def test_verified_broker_interval_replaces_only_position_gate_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    bundle, broker = _position_evidence(now)
    evidence_path = tmp_path / "position_evidence.json"
    evidence_path.write_text(json.dumps(bundle), encoding="utf-8")
    history_path = tmp_path / "trade_history.json"
    history_path.write_text(json.dumps([{
        "symbol": "AAPL", "side": "buy", "qty": 3, "entry_price": 100.0,
        "entry_time": "2026-09-01T15:00:00Z",
    }]), encoding="utf-8")
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps({"total_records": 0}), encoding="utf-8")
    monkeypatch.setattr(rpt, "_summarize_broker_open_positions", lambda: broker)

    trade = rpt.build_report(
        trade_history_path=history_path,
        gate_summary_path=gate_path,
        verified_position_evidence_path=evidence_path,
    )["trade_history"]

    assert trade["verified_broker_ledger_applied"] is True
    assert trade["reconciliation_evidence_scope"] == "bounded_broker_activity_interval"
    assert trade["reconstructed_open_positions"] == {"AAPL": 3.0}
    assert trade["diagnostic_open_position_reconciliation"]["symbol_mismatch_count"] == 1
    assert trade["open_position_reconciliation"]["available"] is True
    assert trade["open_position_reconciliation"]["symbol_mismatch_count"] == 0
    assert trade["open_position_reconciliation"]["source"] == "verified_broker_quantity_ledger"
    assert trade["verified_broker_ledger"]["promotion_authority"] is False


@pytest.mark.parametrize("defect,expected", [
    ("pagination", "verified_broker_position_ledger_invalid"),
    ("account", "current_broker_position_identity_or_time_unverified"),
    ("current_position", "current_broker_positions_differ_from_ledger_closing"),
    ("conflicting_fill", "verified_broker_position_ledger_invalid"),
    ("position_action", "verified_broker_position_ledger_invalid"),
    ("stale", "verified_broker_position_evidence_stale"),
])
def test_verified_position_scope_fails_closed_on_incomplete_or_stale_evidence(
    tmp_path: Path, defect: str, expected: str,
) -> None:
    now = datetime(2026, 9, 25, 2, 30, tzinfo=UTC)
    bundle, broker = _position_evidence(now)
    snapshot = bundle["snapshot"]
    assert isinstance(snapshot, dict)
    if defect == "pagination":
        snapshot["pagination_complete"] = False
    elif defect == "account":
        broker["broker_account_id"] = "different-account"
    elif defect == "current_position":
        broker["broker_open_positions"] = {}
    elif defect == "conflicting_fill":
        fill = snapshot["activities"][0]
        snapshot["activities"].append({**fill, "qty": "2"})
    elif defect == "position_action":
        snapshot["activities"].append({
            "id": "split-1", "activity_type": "SPLIT",
            "transaction_time": (now - timedelta(seconds=25)).isoformat(),
        })
    else:
        now += timedelta(minutes=3)
    path = tmp_path / "position_evidence.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")

    scope = rpt._verified_broker_position_scope(path, broker_snapshot=broker, now=now)

    assert scope["available"] is False
    assert scope["reason"] == expected


def test_build_report_scopes_trade_history_to_canary_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    fill_events_path = tmp_path / "fill_events.jsonl"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 1,
                    "pnl": 4.0,
                    "entry_price": 100.0,
                    "exit_price": 104.0,
                    "timestamp": "2026-03-01T15:00:00+00:00",
                    "source": "live",
                },
                {
                    "symbol": "MMM",
                    "side": "buy",
                    "qty": 1,
                    "pnl": -50.0,
                    "entry_price": 100.0,
                    "exit_price": 50.0,
                    "timestamp": "2026-03-01T15:00:00+00:00",
                    "source": "live",
                },
            ]
        ),
        encoding="utf-8",
    )
    fill_events_path.write_text(
        json.dumps(
            {
                "symbol": "MMM",
                "side": "buy",
                "qty": 10,
                "entry_price": 100.0,
                "entry_time": "2026-03-01T15:00:00+00:00",
                "order_id": "ord-filtered",
                "fill_id": "fill-filtered",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 0,
                "total_accepted_records": 0,
                "total_rejected_records": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_TRADING_CANARY_SYMBOLS", "AAPL,MSFT")
    monkeypatch.delenv("AI_TRADING_RUNTIME_GONOGO_SYMBOLS", raising=False)
    monkeypatch.setattr(
        rpt,
        "_summarize_broker_open_positions",
        lambda: {
            "broker_open_positions_available": True,
            "broker_open_position_count": 0,
            "broker_open_positions": {},
            "broker_open_positions_error": None,
        },
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        fill_events_path=fill_events_path,
    )

    trade = report["trade_history"]
    assert trade["symbol_scope"] == ["AAPL", "MSFT"]
    assert trade["records"] == 1
    assert trade["records_unfiltered"] == 2
    assert trade["fill_events_records"] == 0
    assert trade["closed_trades"] == 1
    assert trade["pnl_sum"] == pytest.approx(4.0)


def test_build_report_ignores_non_fill_tca_status_rows(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    tca_path = tmp_path / "tca_records.jsonl"

    trade_history_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "AAPL",
                    "side": "buy",
                    "qty": 10,
                    "entry_price": 100.0,
                    "exit_price": 101.0,
                    "entry_time": "2026-02-01T14:30:00+00:00",
                    "exit_time": "2026-02-01T15:00:00+00:00",
                    "reward": 10.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps({"total_records": 1, "total_accepted_records": 1, "total_rejected_records": 0}),
        encoding="utf-8",
    )
    tca_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "buy",
                        "qty": 10,
                        "fill_price": 100.0,
                        "ts": "2026-02-01T14:30:00+00:00",
                        "status": "OrderStatus.PENDING_NEW",
                        "fees": 0.0,
                        "is_bps": 0.0,
                    }
                ),
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "buy",
                        "qty": 10,
                        "fill_price": 100.0,
                        "ts": "2026-02-01T14:30:00+00:00",
                        "status": "filled",
                        "fees": 1.0,
                        "is_bps": 5.0,
                    }
                ),
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "sell",
                        "qty": 10,
                        "fill_price": 101.0,
                        "ts": "2026-02-01T15:00:00+00:00",
                        "status": "submitted",
                        "fees": 0.0,
                        "is_bps": 0.0,
                    }
                ),
                json.dumps(
                    {
                        "symbol": "AAPL",
                        "side": "sell",
                        "qty": 10,
                        "fill_price": 101.0,
                        "ts": "2026-02-01T15:00:00+00:00",
                        "status": "partially_filled",
                        "fees": 1.0,
                        "is_bps": 6.0,
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
        tca_path=tca_path,
    )
    trade = report["trade_history"]

    assert trade["closed_trades"] == 1
    assert trade["total_fee_cost"] == pytest.approx(2.0)
    assert trade["cost_enrichment"]["matched_legs"] == 2
    assert trade["cost_attribution"]["fee_sources"]["tca_matched"] == 1


def test_evaluate_go_no_go_uses_thresholds() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "profit_factor": 1.35,
            "win_rate": 0.58,
            "pnl_sum": 245.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.18,
            "total_expected_net_edge_bps": 22.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 0.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is True
    assert decision["failed_checks"] == []


def test_evaluate_go_no_go_expected_edge_uses_per_fill_metric_when_available() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "profit_factor": 1.35,
            "win_rate": 0.58,
            "pnl_sum": 245.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.18,
            "accepted_records": 1_000,
            "total_expected_net_edge_bps": 200_000.0,
        },
        "expected_edge_per_filled_trade_bps": 4.5,
        "execution_vs_alpha": {
            "expected_edge_per_traded_notional_bps": 5.0,
            "expected_edge_for_realism_bps": 5.2,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 10.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "expected_net_edge_bps" in decision["failed_checks"]
    assert decision["observed"]["expected_net_edge_bps"] == pytest.approx(4.5)
    assert decision["observed"]["expected_net_edge_bps_source"] == "execution_vs_alpha_per_fill"
    assert decision["observed"]["expected_net_edge_bps_raw_sum"] == pytest.approx(200_000.0)


def test_evaluate_go_no_go_expected_edge_falls_back_to_gate_per_accept() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "profit_factor": 1.35,
            "win_rate": 0.58,
            "pnl_sum": 245.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.18,
            "accepted_records": 50,
            "total_expected_net_edge_bps": 250.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 10.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "expected_net_edge_bps" in decision["failed_checks"]
    assert decision["observed"]["expected_net_edge_bps"] == pytest.approx(5.0)
    assert decision["observed"]["expected_net_edge_bps_source"] == "gate_per_accept"
    assert decision["observed"]["expected_net_edge_per_accept_bps"] == pytest.approx(5.0)
    assert decision["observed"]["expected_net_edge_bps_raw_sum"] == pytest.approx(250.0)


def test_evaluate_go_no_go_profit_factor_ignored_when_denominator_unstable() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "wins": 39,
            "losses": 1,
            "gross_loss_pnl": 10.0,
            "profit_factor": 0.40,
            "win_rate": 0.70,
            "pnl_sum": 245.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.18,
            "total_expected_net_edge_bps": 22.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "profit_factor_min_losses": 3,
            "profit_factor_min_gross_loss_pnl": 50.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 0.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is True
    assert "profit_factor" not in decision["failed_checks"]
    assert decision["observed"]["profit_factor_reliable"] is False
    assert decision["observed"]["profit_factor_reason"] == "unstable_denominator"


def test_evaluate_go_no_go_profit_factor_is_secondary_by_default() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "wins": 20,
            "losses": 20,
            "gross_loss_pnl": 300.0,
            "profit_factor": 0.60,
            "win_rate": 0.55,
            "pnl_sum": 45.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.18,
            "total_expected_net_edge_bps": 22.0,
        },
    }

    relaxed = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 0.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
            "require_profit_factor_gate": False,
        },
    )
    assert relaxed["gate_passed"] is True
    assert "profit_factor" not in relaxed["failed_checks"]
    assert relaxed["observed"]["profit_factor_reason"] == "below_threshold"
    assert relaxed["observed"]["profit_factor_gate_required"] is False

    strict = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.1,
            "min_expected_net_edge_bps": 0.0,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
            "require_profit_factor_gate": True,
        },
    )
    assert strict["gate_passed"] is False
    assert "profit_factor" in strict["failed_checks"]
    assert strict["observed"]["profit_factor_gate_required"] is True


def test_evaluate_go_no_go_fails_when_metrics_are_weak() -> None:
    report = {
        "trade_history": {
            "pnl_available": False,
            "closed_trades": 3,
            "profit_factor": 0.7,
            "win_rate": 0.2,
            "pnl_sum": -50.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.01,
            "total_expected_net_edge_bps": -120.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 20,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -10.0,
            "require_pnl_available": True,
            "require_gate_valid": True,
            "require_profit_factor_gate": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "pnl_available" in decision["failed_checks"]
    assert "profit_factor" in decision["failed_checks"]


def test_evaluate_go_no_go_applies_win_rate_confidence_gate() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 20,
            "wins": 12,
            "profit_factor": 1.2,
            "win_rate": 0.6,
            "pnl_sum": 40.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": 0.0,
            "min_win_rate_confidence_floor": 0.5,
            "win_rate_confidence_z": 1.96,
            "win_rate_confidence_min_trades": 10,
            "require_pnl_available": True,
            "require_gate_valid": True,
            "require_open_position_reconciliation": False,
        },
    )

    assert decision["gate_passed"] is False
    assert "win_rate_confidence" in decision["failed_checks"]
    assert decision["observed"]["win_rate_confidence_enabled"] is True
    assert decision["observed"]["win_rate_confidence_reason"] == "win_rate_confidence_gate"
    assert (
        decision["observed"]["win_rate_confidence_lower_bound"]
        < decision["thresholds"]["min_win_rate_confidence_floor"]
    )


def test_build_report_includes_daily_gate_stats_from_log(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    gate_log_path = tmp_path / "gate_effectiveness.jsonl"
    trade_history_path.write_text("[]", encoding="utf-8")
    gate_summary_path.write_text(
        json.dumps({"total_records": 2, "total_accepted_records": 1, "total_rejected_records": 1}),
        encoding="utf-8",
    )
    gate_log_path.write_text(
        "\n".join(
            (
                json.dumps(
                    {
                        "ts": "2026-03-10T18:00:00+00:00",
                        "records_total": 10,
                        "accepted_records": 2,
                        "rejected_records": 8,
                        "total_expected_net_edge_bps": -5.0,
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-03-11T18:00:00+00:00",
                        "records_total": 20,
                        "accepted_records": 4,
                        "rejected_records": 16,
                        "total_expected_net_edge_bps": 7.5,
                    }
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    report = rpt.build_report(
        trade_history_path=trade_history_path,
        gate_summary_path=gate_summary_path,
    )

    gate = report["gate_effectiveness"]
    daily = gate["daily_gate_stats"]
    assert gate["gate_log_exists"] is True
    assert len(daily) == 2
    assert daily[0]["date"] == "2026-03-10"
    assert daily[0]["acceptance_rate"] == pytest.approx(0.2)
    assert daily[1]["date"] == "2026-03-11"
    assert daily[1]["total_expected_net_edge_bps"] == pytest.approx(7.5)


def test_evaluate_go_no_go_lookback_days_uses_recent_window_metrics() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 1.8,
            "win_rate": 0.7,
            "pnl_sum": 400.0,
            "daily_trade_stats": [
                {
                    "date": "2026-03-10",
                    "trades": 50,
                    "wins": 35,
                    "losses": 15,
                    "gross_win_pnl": 350.0,
                    "gross_loss_pnl": 100.0,
                    "net_pnl": 250.0,
                },
                {
                    "date": "2026-03-11",
                    "trades": 50,
                    "wins": 20,
                    "losses": 30,
                    "gross_win_pnl": 150.0,
                    "gross_loss_pnl": 300.0,
                    "net_pnl": -150.0,
                },
            ],
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 20.0,
            "daily_gate_stats": [
                {
                    "date": "2026-03-10",
                    "total_records": 100,
                    "accepted_records": 20,
                    "rejected_records": 80,
                    "total_expected_net_edge_bps": 15.0,
                },
                {
                    "date": "2026-03-11",
                    "total_records": 100,
                    "accepted_records": 2,
                    "rejected_records": 98,
                    "total_expected_net_edge_bps": -3.0,
                },
            ],
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.55,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "lookback_days": 1,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "profit_factor" in decision["failed_checks"]
    assert "win_rate" in decision["failed_checks"]
    assert "net_pnl" in decision["failed_checks"]
    assert "acceptance_rate" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["trade_metric_scope"]["mode"] == "rolling_days"
    assert observed["gate_metric_scope"]["mode"] == "rolling_days"
    assert observed["closed_trades"] == 50
    assert observed["acceptance_rate"] == pytest.approx(0.02)


def test_evaluate_go_no_go_lookback_expected_edge_ignores_full_history_edge() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 20,
            "profit_factor": 2.0,
            "win_rate": 0.7,
            "pnl_sum": 100.0,
            "daily_trade_stats": [
                {
                    "date": "2026-03-10",
                    "trades": 10,
                    "wins": 7,
                    "losses": 3,
                    "gross_win_pnl": 140.0,
                    "gross_loss_pnl": 40.0,
                    "net_pnl": 100.0,
                },
                {
                    "date": "2026-03-11",
                    "trades": 10,
                    "wins": 7,
                    "losses": 3,
                    "gross_win_pnl": 140.0,
                    "gross_loss_pnl": 40.0,
                    "net_pnl": 100.0,
                },
            ],
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.5,
            "accepted_records": 20,
            "total_expected_net_edge_bps": 160.0,
            "daily_gate_stats": [
                {
                    "date": "2026-03-10",
                    "total_records": 20,
                    "accepted_records": 10,
                    "rejected_records": 10,
                    "total_expected_net_edge_bps": 100.0,
                },
                {
                    "date": "2026-03-11",
                    "total_records": 20,
                    "accepted_records": 10,
                    "rejected_records": 10,
                    "total_expected_net_edge_bps": -20.0,
                },
            ],
        },
        "expected_edge_per_filled_trade_bps": 8.0,
        "execution_vs_alpha": {
            "expected_edge_per_traded_notional_bps": 8.0,
            "expected_edge_for_realism_bps": 8.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 5,
            "min_win_rate": 0.55,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.2,
            "min_expected_net_edge_bps": 1.0,
            "lookback_days": 1,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "expected_net_edge_bps" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["gate_metric_scope"]["mode"] == "rolling_days"
    assert observed["expected_net_edge_bps"] == pytest.approx(-2.0)
    assert observed["expected_net_edge_bps_source"] == "gate_per_accept_rolling"
    assert observed["expected_net_edge_bps_raw_sum"] == pytest.approx(-20.0)


def test_evaluate_go_no_go_lookback_days_enforces_min_used_days() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 6,
            "profit_factor": 1.5,
            "win_rate": 0.66,
            "pnl_sum": 12.0,
            "daily_trade_stats": [
                {
                    "date": "2026-03-11",
                    "trades": 3,
                    "wins": 2,
                    "losses": 1,
                    "gross_win_pnl": 6.0,
                    "gross_loss_pnl": 2.0,
                    "net_pnl": 4.0,
                },
                {
                    "date": "2026-03-12",
                    "trades": 3,
                    "wins": 2,
                    "losses": 1,
                    "gross_win_pnl": 6.0,
                    "gross_loss_pnl": 2.0,
                    "net_pnl": 4.0,
                },
            ],
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.3,
            "total_expected_net_edge_bps": 10.0,
            "daily_gate_stats": [
                {
                    "date": "2026-03-10",
                    "total_records": 10,
                    "accepted_records": 3,
                    "rejected_records": 7,
                    "total_expected_net_edge_bps": 2.0,
                },
                {
                    "date": "2026-03-11",
                    "total_records": 10,
                    "accepted_records": 3,
                    "rejected_records": 7,
                    "total_expected_net_edge_bps": 3.0,
                },
                {
                    "date": "2026-03-12",
                    "total_records": 10,
                    "accepted_records": 3,
                    "rejected_records": 7,
                    "total_expected_net_edge_bps": 4.0,
                },
            ],
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 2,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "lookback_days": 5,
            "min_used_days": 3,
            "trade_fill_source": "all",
            "auto_live_fail_closed": False,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "trade_used_days" in decision["failed_checks"]
    assert "gate_used_days" not in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["trade_used_days"] == 2
    assert observed["gate_used_days"] == 3


def test_evaluate_go_no_go_trade_fill_source_uses_source_specific_rows() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 2.0,
            "win_rate": 0.75,
            "pnl_sum": 500.0,
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-11",
                        "trades": 4,
                        "wins": 1,
                        "losses": 3,
                        "gross_win_pnl": 10.0,
                        "gross_loss_pnl": 20.0,
                        "net_pnl": -10.0,
                    }
                ],
                "reconcile_backfill": [
                    {
                        "date": "2026-03-11",
                        "trades": 20,
                        "wins": 15,
                        "losses": 5,
                        "gross_win_pnl": 120.0,
                        "gross_loss_pnl": 30.0,
                        "net_pnl": 90.0,
                    }
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "live",
            "min_closed_trades": 1,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "profit_factor" in decision["failed_checks"]
    assert "win_rate" in decision["failed_checks"]
    assert "net_pnl" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["trade_fill_source"] == "live"
    assert observed["closed_trades"] == 4
    assert observed["trade_metric_scope"]["fill_source"] == "live"


def test_evaluate_go_no_go_all_excludes_reconcile_backfill_by_default() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 24,
            "profit_factor": 2.6,
            "win_rate": 16 / 24,
            "pnl_sum": 80.0,
            "daily_trade_stats": [
                {
                    "date": "2026-03-11",
                    "trades": 24,
                    "wins": 16,
                    "losses": 8,
                    "gross_win_pnl": 130.0,
                    "gross_loss_pnl": 50.0,
                    "net_pnl": 80.0,
                }
            ],
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-11",
                        "trades": 4,
                        "wins": 1,
                        "losses": 3,
                        "gross_win_pnl": 10.0,
                        "gross_loss_pnl": 20.0,
                        "net_pnl": -10.0,
                    }
                ],
                "reconcile_backfill": [
                    {
                        "date": "2026-03-11",
                        "trades": 20,
                        "wins": 15,
                        "losses": 5,
                        "gross_win_pnl": 120.0,
                        "gross_loss_pnl": 30.0,
                        "net_pnl": 90.0,
                    }
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "all",
            "min_closed_trades": 1,
            "min_profit_factor": 1.5,
            "min_win_rate": 0.6,
            "min_net_pnl": 10.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_profit_factor_gate": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "profit_factor" in decision["failed_checks"]
    assert "win_rate" in decision["failed_checks"]
    assert "net_pnl" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["trade_fill_source"] == "all"
    assert observed["closed_trades"] == 4
    assert observed["trade_metric_scope"]["excluded_fill_sources"] == [
        "reconcile_backfill"
    ]


def test_evaluate_go_no_go_all_can_include_reconcile_backfill_when_enabled() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 24,
            "profit_factor": 2.6,
            "win_rate": 16 / 24,
            "pnl_sum": 80.0,
            "daily_trade_stats": [
                {
                    "date": "2026-03-11",
                    "trades": 24,
                    "wins": 16,
                    "losses": 8,
                    "gross_win_pnl": 130.0,
                    "gross_loss_pnl": 50.0,
                    "net_pnl": 80.0,
                }
            ],
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-11",
                        "trades": 4,
                        "wins": 1,
                        "losses": 3,
                        "gross_win_pnl": 10.0,
                        "gross_loss_pnl": 20.0,
                        "net_pnl": -10.0,
                    }
                ],
                "reconcile_backfill": [
                    {
                        "date": "2026-03-11",
                        "trades": 20,
                        "wins": 15,
                        "losses": 5,
                        "gross_win_pnl": 120.0,
                        "gross_loss_pnl": 30.0,
                        "net_pnl": 90.0,
                    }
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "all",
            "exclude_reconcile_backfill_from_metrics": False,
            "min_closed_trades": 1,
            "min_profit_factor": 1.5,
            "min_win_rate": 0.6,
            "min_net_pnl": 10.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is True
    observed = decision["observed"]
    assert observed["trade_fill_source"] == "all"
    assert observed["closed_trades"] == 24


def test_evaluate_go_no_go_trade_fill_source_normalises_backfill_alias() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "daily_trade_stats_by_fill_source": {
                "reconcile_backfill": [
                    {
                        "date": "2026-03-11",
                        "trades": 8,
                        "wins": 5,
                        "losses": 3,
                        "gross_win_pnl": 30.0,
                        "gross_loss_pnl": 10.0,
                        "net_pnl": 20.0,
                    }
                ]
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "backfill",
            "min_closed_trades": 1,
            "min_profit_factor": 1.1,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is True
    assert decision["thresholds"]["trade_fill_source"] == "reconcile_backfill"
    assert decision["observed"]["trade_fill_source"] == "reconcile_backfill"
    assert (
        decision["observed"]["trade_metric_scope"]["fill_source"]
        == "reconcile_backfill"
    )


def test_evaluate_go_no_go_auto_live_prefers_live_when_sufficient() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-10",
                        "trades": 40,
                        "wins": 24,
                        "losses": 16,
                        "gross_win_pnl": 150.0,
                        "gross_loss_pnl": 100.0,
                        "net_pnl": 50.0,
                    },
                    {
                        "date": "2026-03-11",
                        "trades": 35,
                        "wins": 20,
                        "losses": 15,
                        "gross_win_pnl": 120.0,
                        "gross_loss_pnl": 80.0,
                        "net_pnl": 40.0,
                    },
                ],
                "all": [
                    {
                        "date": "2026-03-10",
                        "trades": 100,
                        "wins": 55,
                        "losses": 45,
                        "gross_win_pnl": 260.0,
                        "gross_loss_pnl": 200.0,
                        "net_pnl": 60.0,
                    }
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "auto_live",
            "auto_live_min_closed_trades": 20,
            "auto_live_min_used_days": 2,
            "auto_live_min_available_days": 2,
            "auto_live_fail_closed": False,
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["thresholds"]["requested_trade_fill_source"] == "auto_live"
    assert decision["thresholds"]["trade_fill_source"] == "live"
    assert decision["observed"]["trade_fill_source"] == "live"
    assert decision["observed"]["auto_live_selection"]["selected"] == "live"
    assert decision["observed"]["auto_live_selection"]["used_live"] is True


def test_evaluate_go_no_go_auto_live_falls_back_to_all_when_live_insufficient() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-11",
                        "trades": 4,
                        "wins": 2,
                        "losses": 2,
                        "gross_win_pnl": 10.0,
                        "gross_loss_pnl": 8.0,
                        "net_pnl": 2.0,
                    }
                ],
                "all": [
                    {
                        "date": "2026-03-10",
                        "trades": 50,
                        "wins": 30,
                        "losses": 20,
                        "gross_win_pnl": 100.0,
                        "gross_loss_pnl": 70.0,
                        "net_pnl": 30.0,
                    },
                    {
                        "date": "2026-03-11",
                        "trades": 55,
                        "wins": 31,
                        "losses": 24,
                        "gross_win_pnl": 120.0,
                        "gross_loss_pnl": 80.0,
                        "net_pnl": 40.0,
                    },
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "auto_live",
            "auto_live_min_closed_trades": 20,
            "auto_live_min_used_days": 2,
            "auto_live_min_available_days": 2,
            "auto_live_fail_closed": False,
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.05,
            "min_expected_net_edge_bps": -50.0,
            "require_open_position_reconciliation": False,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["thresholds"]["requested_trade_fill_source"] == "auto_live"
    assert decision["thresholds"]["trade_fill_source"] == "all"
    assert decision["observed"]["trade_fill_source"] == "all"
    assert decision["observed"]["auto_live_selection"]["selected"] == "all"
    assert decision["observed"]["auto_live_selection"]["used_live"] is False


def test_evaluate_go_no_go_auto_live_fail_closed_blocks_when_live_insufficient() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "daily_trade_stats_by_fill_source": {
                "live": [
                    {
                        "date": "2026-03-11",
                        "trades": 4,
                        "wins": 2,
                        "losses": 2,
                        "gross_win_pnl": 10.0,
                        "gross_loss_pnl": 8.0,
                        "net_pnl": 2.0,
                    }
                ],
                "all": [
                    {
                        "date": "2026-03-10",
                        "trades": 50,
                        "wins": 30,
                        "losses": 20,
                        "gross_win_pnl": 100.0,
                        "gross_loss_pnl": 70.0,
                        "net_pnl": 30.0,
                    }
                ],
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 10.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "trade_fill_source": "auto_live",
            "auto_live_min_closed_trades": 20,
            "auto_live_min_used_days": 2,
            "auto_live_min_available_days": 2,
            "auto_live_fail_closed": True,
            "min_closed_trades": 1,
            "min_profit_factor": 0.1,
            "min_win_rate": 0.0,
            "min_net_pnl": -1_000.0,
            "min_acceptance_rate": 0.0,
            "min_expected_net_edge_bps": -1_000.0,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "live_samples_sufficient" in decision["failed_checks"]
    assert decision["thresholds"]["requested_trade_fill_source"] == "auto_live"
    assert decision["thresholds"]["trade_fill_source"] == "live"
    assert decision["thresholds"]["auto_live_fail_closed"] is True
    assert decision["observed"]["auto_live_selection"]["selected"] == "live"
    assert decision["observed"]["auto_live_selection"]["used_live"] is False
    assert (
        decision["observed"]["auto_live_selection"]["reason"]
        == "live_insufficient_fail_closed"
    )


def test_evaluate_go_no_go_fails_when_slippage_drag_bps_exceeds_threshold() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 120.0,
            "slippage_drag_bps": 26.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 15.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "max_slippage_drag_bps": 10.0,
            "require_pnl_available": True,
            "require_gate_valid": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "slippage_drag_bps" in decision["failed_checks"]


def test_evaluate_go_no_go_allows_ratio_soft_breach_when_abs_and_mismatch_are_small() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 120.0,
            "open_position_reconciliation": {
                "available": True,
                "abs_delta_ratio": 0.45,
                "max_abs_delta_qty": 10.0,
                "symbol_mismatch_count": 1,
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 15.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "trade_fill_source": "all",
            "require_open_position_reconciliation": True,
            "max_open_position_delta_ratio": 0.2,
            "max_open_position_delta_ratio_hard": 0.5,
            "max_open_position_mismatch_count": 25,
            "max_open_position_abs_delta_qty": 50.0,
        },
    )

    assert decision["gate_passed"] is True
    assert "open_position_reconciliation_consistent" not in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["open_position_reconciliation_consistent"] is True
    assert observed["open_position_reconciliation_ratio_soft_ok"] is False
    assert observed["open_position_reconciliation_ratio_hard_ok"] is True


def test_evaluate_go_no_go_fails_when_open_position_ratio_breaches_hard_limit() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 120.0,
            "open_position_reconciliation": {
                "available": True,
                "abs_delta_ratio": 0.55,
                "max_abs_delta_qty": 10.0,
                "symbol_mismatch_count": 1,
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 15.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "trade_fill_source": "all",
            "require_open_position_reconciliation": True,
            "max_open_position_delta_ratio": 0.2,
            "max_open_position_delta_ratio_hard": 0.5,
            "max_open_position_mismatch_count": 25,
            "max_open_position_abs_delta_qty": 50.0,
        },
    )

    assert decision["gate_passed"] is False
    assert "open_position_reconciliation_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["open_position_reconciliation_consistent"] is False
    assert observed["open_position_reconciliation_ratio_hard_ok"] is False


def test_evaluate_go_no_go_fails_on_open_position_reconciliation_when_required() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 100,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 120.0,
            "open_position_reconciliation": {
                "available": True,
                "abs_delta_ratio": 0.45,
                "max_abs_delta_qty": 120.0,
                "symbol_mismatch_count": 30,
            },
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 15.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": True,
            "max_open_position_delta_ratio": 0.2,
            "max_open_position_mismatch_count": 25,
            "max_open_position_abs_delta_qty": 50.0,
        },
    )

    assert decision["gate_passed"] is False
    assert "open_position_reconciliation_consistent" in decision["failed_checks"]


def test_evaluate_go_no_go_fails_on_oms_invariants_when_required() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 30,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 80.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 12.0,
        },
        "oms_invariants": {
            "enabled": True,
            "available": True,
            "ok": False,
            "total_violations": 3,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": False,
            "require_oms_invariants": True,
            "max_oms_invariant_violations": 0,
        },
    )

    assert decision["gate_passed"] is False
    assert "oms_invariants_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["oms_invariants_available"] is True
    assert observed["oms_invariants_total_violations"] == 3


def test_evaluate_go_no_go_fails_on_oms_lifecycle_parity_when_required() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 30,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 80.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 12.0,
        },
        "oms_lifecycle_parity": {
            "enabled": True,
            "available": True,
            "ok": False,
            "total_violations": 2,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": False,
            "require_oms_lifecycle_parity": True,
            "max_oms_lifecycle_parity_violations": 0,
        },
    )

    assert decision["gate_passed"] is False
    assert "oms_lifecycle_parity_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["oms_lifecycle_parity_available"] is True
    assert observed["oms_lifecycle_parity_total_violations"] == 2


def test_evaluate_go_no_go_fails_on_replay_live_parity_gate_when_required() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 30,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 80.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 12.0,
        },
        "replay_live_parity_gate": {
            "enabled": True,
            "available": True,
            "ok": False,
            "reason": "replay_violations",
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": False,
            "require_replay_live_parity_gate": True,
        },
    )

    assert decision["gate_passed"] is False
    assert "replay_live_parity_gate_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["replay_live_parity_gate_available"] is True
    assert observed["replay_live_parity_gate_ok"] is False
    assert observed["replay_live_parity_gate_reason"] == "replay_violations"


def test_resolve_runtime_gonogo_thresholds_requires_replay_live_parity_by_default_outside_pytest(
    monkeypatch,
) -> None:
    def _fake_get_env(key, default=None, cast=None, **_kwargs):
        if key == "PYTEST_CURRENT_TEST":
            return ""
        if key == "PYTEST_RUNNING":
            return False
        return default

    monkeypatch.setattr(rpt, "get_env", _fake_get_env)

    thresholds = rpt.resolve_runtime_gonogo_thresholds()

    assert thresholds["require_replay_live_parity_gate"] is True


def test_resolve_runtime_gonogo_thresholds_requires_oms_invariants_by_default_outside_pytest(
    monkeypatch,
) -> None:
    def _fake_get_env(key, default=None, cast=None, **_kwargs):
        if key == "PYTEST_CURRENT_TEST":
            return ""
        if key == "PYTEST_RUNNING":
            return False
        return default

    monkeypatch.setattr(rpt, "get_env", _fake_get_env)

    thresholds = rpt.resolve_runtime_gonogo_thresholds()

    assert thresholds["require_oms_invariants"] is True


def test_resolve_runtime_gonogo_thresholds_requires_oms_lifecycle_parity_by_default_outside_pytest(
    monkeypatch,
) -> None:
    def _fake_get_env(key, default=None, cast=None, **_kwargs):
        if key == "PYTEST_CURRENT_TEST":
            return ""
        if key == "PYTEST_RUNNING":
            return False
        return default

    monkeypatch.setattr(rpt, "get_env", _fake_get_env)

    thresholds = rpt.resolve_runtime_gonogo_thresholds()

    assert thresholds["require_oms_lifecycle_parity"] is True


def test_evaluate_go_no_go_fails_on_event_tca_when_required() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 30,
            "profit_factor": 1.4,
            "win_rate": 0.6,
            "pnl_sum": 80.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.2,
            "total_expected_net_edge_bps": 12.0,
        },
        "oms_event_tca": {
            "enabled": True,
            "available": True,
            "filled_events": 12,
            "submit_reject_rate_pct": 9.5,
            "p90_slippage_bps": 11.0,
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": False,
            "require_oms_event_tca": True,
            "min_event_tca_filled_events": 10,
            "max_event_tca_submit_reject_rate_pct": 5.0,
            "max_event_tca_p90_slippage_bps": 25.0,
        },
    )

    assert decision["gate_passed"] is False
    assert "oms_event_tca_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["oms_event_tca_available"] is True
    assert observed["event_tca_submit_reject_rate_ok"] is False


def test_evaluate_go_no_go_flags_parent_execution_quality_when_thresholds_breach() -> None:
    report = {
        "trade_history": {
            "pnl_available": True,
            "closed_trades": 40,
            "profit_factor": 1.6,
            "win_rate": 0.62,
            "pnl_sum": 120.0,
        },
        "gate_effectiveness": {
            "valid": True,
            "acceptance_rate": 0.24,
            "total_expected_net_edge_bps": 22.0,
        },
        "oms_event_tca": {
            "enabled": True,
            "available": True,
            "filled_events": 40,
            "submit_reject_rate_pct": 1.5,
            "p90_slippage_bps": 8.0,
            "parent_execution_summary_events": 6,
            "parent_execution_kpis_by_scope": [
                {
                    "symbol": "AAPL",
                    "strategy_id": "mean_reversion_v2",
                    "session_id": "regular",
                    "parent_orders": 6,
                    "retry_count": 18,
                    "failed_slices": 9,
                    "avg_success_ratio": 0.55,
                    "avg_arrival_slippage_bps": 18.0,
                    "arrival_slippage_sample_count": 10,
                }
            ],
        },
    }

    decision = rpt.evaluate_go_no_go(
        report,
        thresholds={
            "min_closed_trades": 10,
            "min_profit_factor": 1.0,
            "min_win_rate": 0.5,
            "min_net_pnl": 0.0,
            "min_acceptance_rate": 0.01,
            "min_expected_net_edge_bps": -50.0,
            "require_gate_valid": True,
            "require_pnl_available": True,
            "require_open_position_reconciliation": False,
            "require_oms_event_tca": True,
            "min_event_tca_filled_events": 20,
            "max_event_tca_submit_reject_rate_pct": 5.0,
            "max_event_tca_p90_slippage_bps": 25.0,
            "min_event_tca_parent_summary_events": 1,
            "max_event_tca_parent_retry_per_order": 1.0,
            "max_event_tca_parent_failed_slices_per_order": 0.5,
            "min_event_tca_parent_avg_success_ratio": 0.8,
            "max_event_tca_parent_avg_arrival_slippage_bps": 12.0,
        },
    )

    assert decision["gate_passed"] is False
    assert "oms_event_tca_parent_execution_consistent" in decision["failed_checks"]
    observed = decision["observed"]
    assert observed["oms_event_tca_available"] is True
    assert observed["event_tca_parent_summary_events"] == 6
    assert observed["event_tca_parent_retry_ok"] is False
    assert observed["event_tca_parent_failed_slices_ok"] is False
    assert observed["event_tca_parent_success_ratio_ok"] is False
    assert observed["event_tca_parent_arrival_slippage_ok"] is False
    assert observed["event_tca_parent_execution_consistent"] is False


def test_main_resolves_runtime_paths_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    runtime_dir = data_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    trade_history_path = runtime_dir / "trade_history.json"
    gate_summary_path = runtime_dir / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps([{"symbol": "AAPL", "side": "buy", "pnl": 1.0}]),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 10,
                "total_accepted_records": 2,
                "total_rejected_records": 8,
                "total_expected_net_edge_bps": 1.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(data_dir))
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH",
        "runtime/trade_history.json",
    )
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_RUNTIME_PERF_GATE_LOG_PATH", "")

    exit_code = rpt.main(["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["trade_history"]["path"] == str(trade_history_path.resolve())
    assert payload["gate_effectiveness"]["path"] == str(gate_summary_path.resolve())
    assert payload["trade_history"]["exists"] is True
    assert payload["gate_effectiveness"]["exists"] is True


def test_main_go_no_go_uses_env_threshold_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    runtime_dir = data_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    trade_history_path = runtime_dir / "trade_history.json"
    gate_summary_path = runtime_dir / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "side": "buy", "pnl": 1.0},
                {"symbol": "MSFT", "side": "buy", "pnl": -1.0},
                {"symbol": "NVDA", "side": "buy", "pnl": 1.0},
                {"symbol": "GOOGL", "side": "buy", "pnl": -1.0},
                {"symbol": "AMZN", "side": "buy", "pnl": 1.0},
                {"symbol": "META", "side": "buy", "pnl": -1.0},
            ]
        ),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 100,
                "total_accepted_records": 2,
                "total_rejected_records": 98,
                "total_expected_net_edge_bps": 0.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(data_dir))
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_TRADE_HISTORY_PATH",
        "runtime/trade_history.json",
    )
    monkeypatch.setenv(
        "AI_TRADING_RUNTIME_PERF_GATE_SUMMARY_PATH",
        "runtime/gate_effectiveness_summary.json",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_CLOSED_TRADES", "5")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_PROFIT_FACTOR", "0.8")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_WIN_RATE", "0.4")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_NET_PNL", "-10")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_ACCEPTANCE_RATE",
        "0.01",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_EXPECTED_NET_EDGE_BPS",
        "-5",
    )
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_LOOKBACK_DAYS", "7")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_MIN_USED_DAYS", "0")
    monkeypatch.setenv("AI_TRADING_EXECUTION_RUNTIME_GONOGO_TRADE_FILL_SOURCE", "all")
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_AUTO_LIVE_FAIL_CLOSED",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_OPEN_POSITION_RECONCILIATION",
        "0",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_PNL_AVAILABLE",
        "1",
    )
    monkeypatch.setenv(
        "AI_TRADING_EXECUTION_RUNTIME_GONOGO_REQUIRE_GATE_VALID",
        "1",
    )

    exit_code = rpt.main(["--json", "--go-no-go"])
    payload = json.loads(capsys.readouterr().out)
    decision = payload["go_no_go"]

    assert exit_code == 0
    assert decision["gate_passed"] is True
    assert decision["thresholds"]["min_closed_trades"] == 5
    assert decision["thresholds"]["min_profit_factor"] == pytest.approx(0.8)
    assert decision["thresholds"]["min_acceptance_rate"] == pytest.approx(0.01)
    assert decision["thresholds"]["lookback_days"] == 7


def test_main_fail_on_no_go_returns_nonzero(tmp_path: Path) -> None:
    trade_history_path = tmp_path / "trade_history.json"
    gate_summary_path = tmp_path / "gate_effectiveness_summary.json"
    trade_history_path.write_text(
        json.dumps([{"symbol": "AAPL", "side": "buy", "pnl": -5}]),
        encoding="utf-8",
    )
    gate_summary_path.write_text(
        json.dumps(
            {
                "total_records": 10,
                "total_accepted_records": 0,
                "total_rejected_records": 10,
                "total_expected_net_edge_bps": -100,
            }
        ),
        encoding="utf-8",
    )

    exit_code = rpt.main(
        [
            "--trade-history",
            str(trade_history_path),
            "--gate-summary",
            str(gate_summary_path),
            "--go-no-go",
            "--fail-on-no-go",
            "--min-closed-trades",
            "10",
            "--min-profit-factor",
            "1.2",
        ]
    )

    assert exit_code == 2
