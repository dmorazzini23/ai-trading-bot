from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from tools import mcp_slack_alerts_server as slack_srv


def _block_text(payload: dict[str, Any]) -> str:
    """All rendered mrkdwn/plain text in a Block Kit payload, newline-joined."""
    parts: list[str] = []
    for block in payload["blocks"]:
        if isinstance(block.get("text"), dict):
            parts.append(block["text"]["text"])
        parts.extend(field["text"] for field in block.get("fields", []))
        parts.extend(element["text"] for element in block.get("elements", []))
    return "\n".join(parts)


def test_operational_states_distinguish_abstention_from_qualification_and_incidents() -> None:
    healthy = {
        "ok": True, "status": "healthy", "attention_flags": [],
        "broker": {"status": "connected", "fresh": True},
        "data_provider": {"status": "warming_up", "reason": "market_closed"},
        "service_state": {"reason": "market_closed"},
    }
    assert slack_srv._operational_state(healthy) == "healthy_abstention"
    qualified = {**healthy, "ok": False, "status": "degraded",
                 "attention_flags": ["replay_live_parity_gate_failed"]}
    assert slack_srv._operational_state(qualified) == "blocked_qualification"
    assert qualified["ok"] is False
    assert slack_srv._operational_state({**qualified, "data_provider": {"safe_mode": True}}) == "degraded_data"
    assert slack_srv._operational_state({**healthy, "data_provider": {"status": "warming_up", "reason": "startup"}}) == "degraded_data"
    assert slack_srv._operational_state({**qualified, "broker": {"status": "connected", "fresh": False}}) == "uncertain_broker_state"
    assert slack_srv._operational_state({**qualified, "attention_flags": ["oms_invariants_failed"]}) == "execution_incident"
    assert slack_srv._operational_state({**qualified, "reason": "health_payload_unavailable"}) == "monitoring_unavailable"
    assert slack_srv._operational_state({**healthy, "ok": False, "status": "degraded"}) == "degraded_unclassified"


def test_operational_state_keeps_qualification_label_when_paper_withholds_replay_flag() -> None:
    healthy = {
        "ok": True, "status": "healthy", "attention_flags": [],
        "broker": {"status": "connected", "fresh": True},
        "data_provider": {"status": "warming_up", "reason": "market_closed"},
        "service_state": {"reason": "market_closed"},
    }
    withheld = {
        **healthy,
        "replay_live_parity_gate": {
            "ok": False,
            "replay_economics": {
                "qualified": False,
                "withheld_attention_flag": "replay_live_parity_gate_failed",
            },
        },
    }
    assert slack_srv._operational_state(withheld) == "blocked_qualification"
    # Same label as the flag itself produced before the paper display change.
    assert slack_srv._operational_state(
        {**healthy, "attention_flags": ["replay_live_parity_gate_failed"]}
    ) == "blocked_qualification"
    not_withheld = {
        **healthy,
        "replay_live_parity_gate": {
            "ok": True,
            "replay_economics": {"qualified": False, "withheld_attention_flag": None},
        },
    }
    assert slack_srv._operational_state(not_withheld) == "healthy_abstention"


def test_evaluate_incident_triggers_catches_regressions() -> None:
    snapshot = {
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["profit_factor"],
        "execution_capture_ratio": 0.03,
        "slippage_drag_bps": 8.1,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "runtime_gate_failed",
        "provider_status": "degraded",
        "provider_active": "alpaca",
        "provider_reason": "runtime_gate_failed",
        "using_backup": True,
        "broker_status": "disconnected",
    }
    triggers = slack_srv._evaluate_incident_triggers(snapshot, {"min_capture_ratio": 0.08})
    assert "go_no_go_failed" in triggers
    assert "go_no_go_failed_checks" in triggers
    assert "execution_capture_ratio_low" in triggers
    assert "health_degraded" in triggers
    assert "data_provider_backup_active" in triggers
    assert "broker_disconnected" in triggers


def test_runtime_incident_snapshot_exposes_stable_signature(monkeypatch) -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "runtime_gate_failed",
        "provider_status": "degraded",
        "provider_active": "alpaca",
        "provider_reason": "runtime_gate_failed",
        "using_backup": False,
        "broker_status": "connected",
    }

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", lambda _args: snapshot)

    result = slack_srv.tool_runtime_incident_snapshot({})

    assert result["should_alert"] is True
    assert result["triggers"] == ["health_degraded"]
    assert result["incident_signature"] == slack_srv._incident_signature(
        snapshot,
        ["health_degraded"],
    )
    assert result["incident_signature"] != result["fingerprint"]


def test_evaluate_incident_triggers_flags_fill_and_precheck_spikes() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "execution_fill_ratio": 0.18,
        "execution_fill_ratio_samples": 30,
        "execution_fill_ratio_filled": 5,
        "execution_window_minutes": 30,
        "execution_skipped_count": 20,
        "precheck_failure_count": 15,
        "precheck_failure_ratio": 0.75,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "min_fill_ratio": 0.25,
            "min_fill_ratio_samples": 20,
            "precheck_spike_min_count": 10,
            "precheck_spike_min_ratio": 0.6,
            "precheck_spike_min_skipped": 12,
        },
    )
    assert "execution_fill_ratio_low" in triggers
    assert "pre_execution_checks_spike" in triggers


def test_evaluate_incident_triggers_suppresses_gonogo_when_openings_not_blocked() -> None:
    snapshot = {
        "runtime_gonogo_block_openings_enabled": False,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["profit_factor", "win_rate"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(snapshot, {"min_capture_ratio": 0.08})
    assert "go_no_go_failed" not in triggers
    assert "go_no_go_failed_checks" not in triggers


def test_evaluate_incident_triggers_suppresses_gonogo_when_market_closed() -> None:
    snapshot = {
        "runtime_gonogo_block_openings_enabled": True,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate", "acceptance_rate", "live_samples_sufficient"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(snapshot, {"min_capture_ratio": 0.08})
    assert "go_no_go_failed" not in triggers
    assert "go_no_go_failed_checks" not in triggers


def test_evaluate_incident_triggers_can_disable_market_closed_gonogo_suppression() -> None:
    snapshot = {
        "runtime_gonogo_block_openings_enabled": True,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate", "acceptance_rate", "live_samples_sufficient"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "suppress_market_closed_gonogo_alerts": False,
        },
    )
    assert "go_no_go_failed" in triggers
    assert "go_no_go_failed_checks" in triggers


def test_evaluate_incident_triggers_suppresses_gonogo_during_startup_grace() -> None:
    now = datetime.now(UTC)
    snapshot = {
        "runtime_gonogo_block_openings_enabled": True,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate", "acceptance_rate"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
        "service_phase_since": (now - timedelta(seconds=60)).isoformat(),
        "timestamp": now.isoformat(),
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {"min_capture_ratio": 0.08, "startup_grace_seconds": 300},
    )
    assert "go_no_go_failed" not in triggers
    assert "go_no_go_failed_checks" not in triggers


def test_evaluate_incident_triggers_suppresses_precheck_spike_when_fill_ratio_healthy() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "execution_fill_ratio": 0.62,
        "execution_fill_ratio_samples": 40,
        "execution_fill_ratio_filled": 25,
        "execution_window_minutes": 30,
        "execution_skipped_count": 20,
        "precheck_failure_count": 18,
        "precheck_failure_ratio": 0.9,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "min_fill_ratio": 0.25,
            "min_fill_ratio_samples": 20,
            "precheck_spike_min_count": 10,
            "precheck_spike_min_ratio": 0.6,
            "precheck_spike_min_skipped": 12,
        },
    )
    assert "execution_fill_ratio_low" not in triggers
    assert "pre_execution_checks_spike" not in triggers


def test_evaluate_incident_triggers_flags_rejection_concentration_and_realism_gap() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "expected_edge_per_accept_bps": 8.0,
        "realization_gap_bps": -6.0,
        "edge_realism_gap_ratio": 0.25,
        "gate_rejected_records": 40,
        "top_rejection_concentration_gate": "symbol_live_expectancy_gate",
        "top_rejection_concentration_ratio": 0.8,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "max_rejection_concentration_ratio": 0.65,
            "min_rejected_records_for_concentration": 20,
            "min_expected_edge_bps_for_realism": 0.5,
            "min_edge_realism_ratio": 0.35,
        },
    )
    assert "rejection_concentration_high" in triggers
    assert "edge_realism_gap_high" in triggers


def test_evaluate_incident_triggers_suppresses_edge_realism_when_market_closed() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "expected_edge_per_accept_bps": 8.0,
        "realization_gap_bps": -6.0,
        "edge_realism_gap_ratio": 0.2,
        "gate_rejected_records": 0,
        "top_rejection_concentration_ratio": None,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "min_expected_edge_bps_for_realism": 0.5,
            "min_edge_realism_ratio": 0.35,
        },
    )
    assert "edge_realism_gap_high" not in triggers


def test_evaluate_incident_triggers_suppresses_performance_spikes_when_market_closed() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.01,
        "slippage_drag_bps": 7.0,
        "execution_fill_ratio": 0.05,
        "execution_fill_ratio_samples": 40,
        "execution_skipped_count": 30,
        "precheck_failure_count": 25,
        "precheck_failure_ratio": 0.83,
        "gate_rejected_records": 60,
        "top_rejection_concentration_ratio": 0.9,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "min_fill_ratio": 0.25,
            "min_fill_ratio_samples": 20,
            "precheck_spike_min_count": 10,
            "precheck_spike_min_ratio": 0.6,
            "precheck_spike_min_skipped": 12,
            "max_rejection_concentration_ratio": 0.65,
            "min_rejected_records_for_concentration": 20,
        },
    )
    assert "execution_capture_ratio_low" not in triggers
    assert "execution_fill_ratio_low" not in triggers
    assert "pre_execution_checks_spike" not in triggers
    assert "rejection_concentration_high" not in triggers


def test_evaluate_incident_triggers_suppresses_fill_and_precheck_during_startup() -> None:
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "execution_fill_ratio": 0.05,
        "execution_fill_ratio_samples": 50,
        "execution_skipped_count": 30,
        "precheck_failure_count": 25,
        "precheck_failure_ratio": 0.83,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "startup_pending_reconcile_complete",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "execution_quote_ready",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "min_fill_ratio": 0.25,
            "min_fill_ratio_samples": 20,
            "precheck_spike_min_count": 10,
            "precheck_spike_min_ratio": 0.6,
            "precheck_spike_min_skipped": 12,
        },
    )
    assert "execution_fill_ratio_low" not in triggers
    assert "pre_execution_checks_spike" not in triggers


def test_evaluate_incident_triggers_treats_reachable_broker_as_healthy() -> None:
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "reachable",
    }
    triggers = slack_srv._evaluate_incident_triggers(snapshot, {"min_capture_ratio": 0.08})
    assert "broker_disconnected" not in triggers


def test_evaluate_incident_triggers_suppresses_startup_warmup_health() -> None:
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "warmup_cycle",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(snapshot, {"min_capture_ratio": 0.08})
    assert "health_degraded" not in triggers


def test_evaluate_incident_triggers_can_disable_startup_warmup_suppression() -> None:
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "warmup_cycle",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "suppress_startup_warmup_health_alerts": False,
        },
    )
    assert "health_degraded" in triggers


def test_evaluate_incident_triggers_suppresses_transient_startup_health_with_grace() -> None:
    now = datetime.now(UTC)
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "broker_status_unknown",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "startup_config_resolved",
        "using_backup": False,
        "broker_status": "unknown",
        "service_phase_since": (now - timedelta(seconds=60)).isoformat(),
        "timestamp": now.isoformat(),
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {"min_capture_ratio": 0.08, "startup_grace_seconds": 300},
    )
    assert "health_degraded" not in triggers


def test_evaluate_incident_triggers_suppresses_restart_bootstrap_provider_unknown() -> None:
    now = datetime.now(UTC)
    snapshot = {
        "runtime_gonogo_block_openings_enabled": True,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate", "live_samples_sufficient"],
        "expected_edge_per_accept_bps": 30.55,
        "edge_realism_gap_ratio": 0.25,
        "execution_capture_ratio": 0.49,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "provider_status_unknown",
        "provider_status": "unknown",
        "provider_active": "unknown",
        "provider_reason": "unknown",
        "using_backup": False,
        "broker_status": "unknown",
        "service_status": "warming_up",
        "service_phase": "bootstrap",
        "service_reason": "startup",
        "service_phase_since": (now - timedelta(seconds=13)).isoformat(),
        "timestamp": now.isoformat(),
    }

    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "startup_grace_seconds": 300,
            "min_capture_ratio": 0.08,
            "min_edge_realism_ratio": 0.35,
            "min_expected_edge_bps_for_realism": 0.5,
        },
    )

    assert triggers == []


def test_evaluate_incident_triggers_allows_degraded_health_after_startup_grace() -> None:
    now = datetime.now(UTC)
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "broker_status_unknown",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "startup_config_resolved",
        "using_backup": False,
        "broker_status": "unknown",
        "service_phase_since": (now - timedelta(seconds=600)).isoformat(),
        "timestamp": now.isoformat(),
    }
    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {"min_capture_ratio": 0.08, "startup_grace_seconds": 300},
    )
    assert "health_degraded" in triggers


def test_evaluate_incident_triggers_suppresses_market_closed_readiness_only_health() -> None:
    snapshot = {
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["replay_live_parity_gate_failed"],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
        "timestamp": datetime.now(UTC).isoformat(),
    }

    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {
            "min_capture_ratio": 0.08,
            "suppress_market_closed_gonogo_alerts": True,
            "suppress_market_closed_health_alerts": True,
        },
    )

    assert "health_degraded" not in triggers
    assert "go_no_go_failed" not in triggers


def test_evaluate_incident_triggers_allows_market_closed_broker_health_incident() -> None:
    snapshot = {
        "go_no_go_gate_passed": None,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": None,
        "slippage_drag_bps": None,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "market_closed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "disconnected",
        "timestamp": datetime.now(UTC).isoformat(),
    }

    triggers = slack_srv._evaluate_incident_triggers(
        snapshot,
        {"min_capture_ratio": 0.08, "suppress_market_closed_health_alerts": True},
    )

    assert "health_degraded" in triggers
    assert "broker_disconnected" in triggers


def test_collect_execution_window_snapshot_tracks_precheck_detail_breakdown(
    monkeypatch, tmp_path: Path
) -> None:
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    quality_path = tmp_path / "execution_quality_events.jsonl"
    quality_path.write_text(
        "\n".join(
            [
                json_line
                for json_line in [
                    (
                        '{"ts":"%s","status":"skipped","reason":"pre_execution_order_checks_failed",'
                        '"detail":"symbol_reentry_cooldown"}'
                    )
                    % now_iso,
                    (
                        '{"ts":"%s","status":"skipped","reason":"pre_execution_order_checks_failed",'
                        '"detail":"opening_min_notional"}'
                    )
                    % now_iso,
                    (
                        '{"ts":"%s","status":"skipped","reason":"pre_execution_order_checks_failed",'
                        '"detail":"symbol_reentry_cooldown"}'
                    )
                    % now_iso,
                    (
                        '{"ts":"%s","status":"skipped","reason":"execution_phase_gate"}'
                    )
                    % now_iso,
                ]
            ]
        )
        + "\n"
    )
    order_path = tmp_path / "order_events.jsonl"
    order_path.write_text("")
    monkeypatch.setenv("AI_TRADING_EXEC_QUALITY_EVENTS_PATH", str(quality_path))
    monkeypatch.setenv("AI_TRADING_ORDER_EVENTS_PATH", str(order_path))

    snapshot = slack_srv._collect_execution_window_snapshot({})

    assert snapshot["execution_skipped_count"] == 4
    assert snapshot["precheck_failure_count"] == 3
    assert snapshot["precheck_failure_top_details"] == [
        {"detail": "symbol_reentry_cooldown", "count": 2},
        {"detail": "opening_min_notional", "count": 1},
    ]
    assert snapshot["precheck_failure_top_actionable_details"] == [
        {"detail": "symbol_reentry_cooldown", "count": 2},
        {"detail": "opening_min_notional", "count": 1},
    ]


def test_collect_gate_window_snapshot_uses_blocking_only_concentration_gate(
    monkeypatch, tmp_path: Path
) -> None:
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    gate_path = tmp_path / "gate_effectiveness.jsonl"
    gate_path.write_text(
        json.dumps(
            {
                "ts": now_iso,
                "rejected_records": 10,
                "gate_attribution": {
                    "EXPECTED_CAPTURE_MODEL_LEARNED": {
                        "blocked_records": 9,
                        "accepted_records": 5,
                    },
                    "PASSIVE_FILL_PROBABILITY_LOW": {
                        "blocked_records": 3,
                        "accepted_records": 0,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_TRADING_GATE_EFFECTIVENESS_LOG_PATH", str(gate_path))

    snapshot = slack_srv._collect_gate_window_snapshot(
        {"gate_window_minutes": 60, "gate_window_max_rows": 200}
    )

    assert snapshot["top_rejection_concentration_gate"] == "PASSIVE_FILL_PROBABILITY_LOW"
    assert snapshot["top_rejection_concentration_blocking_gate_found"] is True
    assert abs(float(snapshot["top_rejection_concentration_ratio"] or 0.0) - 0.3) < 1e-9


def test_collect_gate_window_snapshot_excludes_non_blocking_model_tags(
    monkeypatch, tmp_path: Path
) -> None:
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    gate_path = tmp_path / "gate_effectiveness.jsonl"
    gate_path.write_text(
        json.dumps(
            {
                "ts": now_iso,
                "rejected_records": 10,
                "gate_attribution": {
                    "EXPECTED_CAPTURE_MODEL_LEARNED": {
                        "blocked_records": 9,
                        "accepted_records": 0,
                    },
                    "PRE_EXECUTION_ORDER_CHECKS_FAILED": {
                        "blocked_records": 3,
                        "accepted_records": 0,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_TRADING_GATE_EFFECTIVENESS_LOG_PATH", str(gate_path))

    snapshot = slack_srv._collect_gate_window_snapshot(
        {"gate_window_minutes": 60, "gate_window_max_rows": 200}
    )

    assert snapshot["top_rejection_concentration_gate"] == "PRE_EXECUTION_ORDER_CHECKS_FAILED"
    assert snapshot["top_rejection_concentration_blocking_gate_found"] is True
    assert abs(float(snapshot["top_rejection_concentration_ratio"] or 0.0) - 0.3) < 1e-9


def test_collect_runtime_snapshot_does_not_fallback_to_report_concentration_for_annotation_only_window(
    monkeypatch, tmp_path: Path
) -> None:
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    gate_path = tmp_path / "gate_effectiveness.jsonl"
    gate_path.write_text(
        json.dumps(
            {
                "ts": now_iso,
                "rejected_records": 12,
                "gate_attribution": {
                    "EXPECTED_CAPTURE_MODEL_LEARNED": {
                        "blocked_records": 11,
                        "accepted_records": 4,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_TRADING_GATE_EFFECTIVENESS_LOG_PATH", str(gate_path))
    monkeypatch.setattr(
        slack_srv,
        "_runtime_report_payload",
        lambda: {
            "go_no_go": {"gate_passed": True, "failed_checks": []},
            "execution_vs_alpha": {},
            "gate_effectiveness": {
                "rejected_records": 999,
                "top_rejection_concentration_gate": "EXPECTED_CAPTURE_MODEL_LEARNED",
                "top_rejection_concentration_ratio": 0.99,
            },
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_health_payload",
        lambda **_: {
            "status": "healthy",
            "reason": "runtime_health_ok",
            "timestamp": now_iso,
            "data_provider": {
                "status": "healthy",
                "active": "alpaca",
                "using_backup": False,
                "reason": "data_available_netting",
            },
            "broker": {"status": "connected"},
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_execution_window_snapshot",
        lambda _args: {
            "execution_fill_ratio": None,
            "execution_fill_ratio_samples": 0,
            "execution_fill_ratio_filled": 0,
            "execution_window_minutes": 30,
            "execution_skipped_count": 0,
            "precheck_failure_count": 0,
            "precheck_failure_ratio": None,
            "precheck_failure_top_details": [],
            "precheck_failure_top_actionable_details": [],
            "order_events_path": str(tmp_path / "order_events.jsonl"),
            "exec_quality_events_path": str(tmp_path / "execution_quality_events.jsonl"),
        },
    )

    snapshot = slack_srv._collect_runtime_snapshot({})

    assert snapshot["gate_rejected_records"] == 12
    assert snapshot["top_rejection_concentration_gate"] == ""
    assert snapshot["top_rejection_concentration_ratio"] is None


def test_collect_runtime_snapshot_ignores_ok_trade_report_concentration(
    monkeypatch, tmp_path: Path
) -> None:
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    monkeypatch.setattr(
        slack_srv,
        "_runtime_report_payload",
        lambda: {
            "go_no_go": {"gate_passed": True, "failed_checks": []},
            "execution_vs_alpha": {},
            "gate_effectiveness": {
                "rejected_records": 20,
                "top_rejection_concentration_gate": "OK_TRADE",
                "top_rejection_concentration_ratio": 0.9,
            },
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_health_payload",
        lambda **_: {
            "status": "healthy",
            "reason": "runtime_health_ok",
            "timestamp": now_iso,
            "data_provider": {
                "status": "healthy",
                "active": "alpaca",
                "using_backup": False,
                "reason": "data_available_netting",
            },
            "broker": {"status": "connected"},
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_execution_window_snapshot",
        lambda _args: {
            "execution_fill_ratio": None,
            "execution_fill_ratio_samples": 0,
            "execution_fill_ratio_filled": 0,
            "execution_window_minutes": 30,
            "execution_skipped_count": 0,
            "precheck_failure_count": 0,
            "precheck_failure_ratio": None,
            "precheck_failure_top_details": [],
            "precheck_failure_top_actionable_details": [],
            "order_events_path": str(tmp_path / "order_events.jsonl"),
            "exec_quality_events_path": str(tmp_path / "execution_quality_events.jsonl"),
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_gate_window_snapshot",
        lambda _args: {
            "gate_rejected_records": 0,
            "gate_window_rows": 0,
            "gate_window_minutes": 60,
            "gate_window_events_path": str(tmp_path / "gate_effectiveness.jsonl"),
            "top_rejection_concentration_blocking_gate_found": False,
        },
    )

    snapshot = slack_srv._collect_runtime_snapshot({})

    assert snapshot["gate_rejected_records"] == 20
    assert snapshot["top_rejection_concentration_gate"] == ""
    assert snapshot["top_rejection_concentration_ratio"] is None


def test_collect_runtime_snapshot_degrades_when_health_payload_fails(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        slack_srv,
        "_runtime_report_payload",
        lambda: {
            "go_no_go": {"gate_passed": True, "failed_checks": []},
            "execution_vs_alpha": {"execution_capture_ratio": 0.25},
            "gate_effectiveness": {},
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_health_payload",
        lambda **_: (_ for _ in ()).throw(RuntimeError("connection refused")),
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_execution_window_snapshot",
        lambda _args: {
            "execution_fill_ratio": None,
            "execution_fill_ratio_samples": 0,
            "execution_fill_ratio_filled": 0,
            "execution_window_minutes": 30,
            "execution_skipped_count": 0,
            "precheck_failure_count": 0,
            "precheck_failure_ratio": None,
            "precheck_failure_top_details": [],
            "precheck_failure_top_actionable_details": [],
            "order_events_path": str(tmp_path / "order_events.jsonl"),
            "exec_quality_events_path": str(tmp_path / "execution_quality_events.jsonl"),
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_gate_window_snapshot",
        lambda _args: {
            "gate_rejected_records": 0,
            "gate_window_rows": 0,
            "gate_window_minutes": 60,
            "gate_window_events_path": str(tmp_path / "gate_effectiveness.jsonl"),
            "top_rejection_concentration_blocking_gate_found": False,
        },
    )

    snapshot = slack_srv._collect_runtime_snapshot({})

    assert snapshot["health_ok"] is False
    assert snapshot["health_status"] == "degraded"
    assert snapshot["health_reason"] == "health_payload_unavailable"
    assert snapshot["operational_state"] == "monitoring_unavailable"
    assert snapshot["provider_status"] == "unknown"
    assert snapshot["broker_status"] == "unknown"


def test_incident_message_includes_top_precheck_blockers() -> None:
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "execution_fill_ratio": 0.6,
        "execution_fill_ratio_samples": 50,
        "execution_fill_ratio_filled": 30,
        "execution_window_minutes": 30,
        "execution_skipped_count": 20,
        "precheck_failure_count": 15,
        "precheck_failure_ratio": 0.75,
        "precheck_failure_top_details": [
            {"detail": "symbol_reentry_cooldown", "count": 9},
            {"detail": "opening_min_notional", "count": 6},
        ],
        "health_ok": True,
        "health_status": "healthy",
        "health_reason": "runtime_health_ok",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
        "timestamp": "2026-04-02T19:00:00Z",
    }

    payload = slack_srv._incident_message_payload(snapshot, ["pre_execution_checks_spike"])

    assert (
        "*Pre-check failures (30m)*\n15 failed, 20 skipped — top: symbol reentry cooldown (9), "
        "opening min notional (6)"
    ) in _block_text(payload)


def test_notify_incident_channel_dedupes(monkeypatch, tmp_path: Path) -> None:
    snapshot = {
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate"],
        "execution_capture_ratio": 0.05,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "runtime_gate_failed",
        "provider_status": "degraded",
        "provider_active": "alpaca",
        "provider_reason": "runtime_gate_failed",
        "using_backup": False,
        "broker_status": "connected",
        "timestamp": "2026-03-28T20:00:00Z",
    }

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    state_path = tmp_path / "slack_state.json"
    args = {
        "state_path": str(state_path),
        "webhook_url": "https://hooks.slack.test/example",
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "repeat_cooldown_active"
    assert len(posts) == 1
    payload = posts[0]["payload"]
    assert isinstance(payload, dict)
    assert str(payload.get("text")).startswith("[WARNING] ")
    blocks = payload.get("blocks")
    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "header"
    assert blocks[0]["text"]["text"].startswith("🟠 ")
    assert blocks[1]["text"]["text"].startswith("*What happened*\n• ")


def test_incident_acknowledgement_and_recovery_allow_new_occurrence(monkeypatch, tmp_path: Path) -> None:
    phase = {"active": True}
    posts: list[dict[str, Any]] = []
    snapshot = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "runtime_gate_failed",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "provider_reason": "data_available_netting",
        "using_backup": False,
        "broker_status": "connected",
    }

    def _collect(_args: dict[str, Any]) -> dict[str, Any]:
        return {**snapshot, "health_ok": not phase["active"],
                "health_status": "degraded" if phase["active"] else "healthy"}

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", lambda _url, payload, **_kwargs: posts.append(payload) or 200)
    state_path = tmp_path / "incident.json"
    args = {"state_path": str(state_path), "webhook_url": "https://hooks.slack.test/example"}

    first = slack_srv.tool_notify_incident_channel(args)
    assert first["sent"] is True
    signature = first["incident_signature"]
    assert slack_srv.tool_acknowledge_incident({**args, "incident_signature": "wrong", "operator": "operator"})["acknowledged"] is False
    acknowledged = slack_srv.tool_acknowledge_incident({**args, "incident_signature": signature, "operator": "operator"})
    assert acknowledged["acknowledged"] is True
    assert acknowledged["reason"] == "recorded"
    assert slack_srv.tool_notify_incident_channel(args)["sent"] is False
    assert len(posts) == 1

    phase["active"] = False
    clear = slack_srv.tool_notify_incident_channel(args)
    assert clear["reason"] == "no_incident_triggered"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["resolved_at"]
    assert state["last_incident"]["acknowledged_by"] == "operator"
    assert slack_srv.tool_acknowledge_incident({**args, "incident_signature": signature, "operator": "operator"})["acknowledged"] is False
    assert len(posts) == 1

    phase["active"] = True
    recurrence = slack_srv.tool_notify_incident_channel(args)
    assert recurrence["sent"] is True
    assert recurrence["incident_signature"] == signature
    assert len(posts) == 2


def test_incident_acknowledgement_cannot_race_a_new_alert(monkeypatch, tmp_path: Path) -> None:
    phase = {"broker": "connected", "hold": False}
    entered = Event()
    release = Event()
    ack_started = Event()
    posts: list[dict[str, Any]] = []

    def _collect(_args: dict[str, Any]) -> dict[str, Any]:
        if phase["hold"]:
            entered.set()
            assert release.wait(3)
        return {
            "go_no_go_gate_passed": True, "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.2, "slippage_drag_bps": 7.0,
            "health_ok": False, "health_status": "degraded",
            "health_reason": "runtime_gate_failed", "provider_status": "healthy",
            "provider_active": "alpaca", "provider_reason": "data_available_netting",
            "using_backup": False, "broker_status": phase["broker"],
        }

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", lambda _url, payload, **_kwargs: posts.append(payload) or 200)
    state_path = tmp_path / "incident.json"
    args = {"state_path": str(state_path), "webhook_url": "https://hooks.slack.test/example"}
    first = slack_srv.tool_notify_incident_channel(args)
    assert first["sent"] is True
    phase.update(broker="disconnected", hold=True)

    def _acknowledge() -> dict[str, Any]:
        ack_started.set()
        return slack_srv.tool_acknowledge_incident({
            **args, "incident_signature": first["incident_signature"], "operator": "operator",
        })

    with ThreadPoolExecutor(max_workers=2) as pool:
        notifying = pool.submit(slack_srv.tool_notify_incident_channel, args)
        try:
            assert entered.wait(2)
            acknowledging = pool.submit(_acknowledge)
            assert ack_started.wait(2)
            with pytest.raises(FutureTimeoutError):
                acknowledging.result(timeout=0.1)
        finally:
            release.set()
        second = notifying.result(timeout=3)
        ack_result = acknowledging.result(timeout=3)

    assert second["sent"] is True
    assert ack_result["acknowledged"] is False
    assert len(posts) == 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["incident_signature"] == second["incident_signature"]
    assert "acknowledged_at" not in state


def test_notify_incident_channel_confirms_health_unavailable_before_alert(
    monkeypatch, tmp_path: Path
) -> None:
    snapshot = {
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "health_payload_unavailable",
        "provider_status": "unknown",
        "provider_active": "unknown",
        "provider_reason": "health_payload_unavailable",
        "using_backup": False,
        "broker_status": "unknown",
        "timestamp": "2026-03-28T20:00:00Z",
    }

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    args = {
        "state_path": str(tmp_path / "slack_state.json"),
        "webhook_url": "https://hooks.slack.test/example",
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is False
    assert first["reason"] == "health_unavailable_confirmation_pending"
    assert second["sent"] is True
    assert len(posts) == 1


def test_recovered_probe_does_not_confirm_a_later_separate_outage(monkeypatch, tmp_path: Path) -> None:
    outage = {"active": True}
    posts: list[dict[str, Any]] = []
    unavailable = {
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "health_payload_unavailable",
        "provider_status": "unknown",
        "provider_active": "unknown",
        "provider_reason": "health_payload_unavailable",
        "using_backup": False,
        "broker_status": "unknown",
    }

    def _collect(_args: dict[str, Any]) -> dict[str, Any]:
        if outage["active"]:
            return unavailable
        return {
            **unavailable,
            "health_ok": True,
            "health_status": "healthy",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca",
            "provider_reason": "data_available_netting",
            "broker_status": "connected",
        }

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", lambda _url, payload, **_kwargs: posts.append(payload) or 200)
    state_path = tmp_path / "incident.json"
    args = {"state_path": str(state_path), "webhook_url": "https://hooks.slack.test/example"}

    first = slack_srv.tool_notify_incident_channel(args)
    assert first["reason"] == "health_unavailable_confirmation_pending"
    outage["active"] = False
    assert slack_srv.tool_notify_incident_channel(args)["reason"] == "no_incident_triggered"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert "pending_health_unavailable_signature" not in state
    assert state["last_unconfirmed_signature"] == first["incident_signature"]
    outage["active"] = True
    later_first = slack_srv.tool_notify_incident_channel(args)
    assert later_first["reason"] == "health_unavailable_confirmation_pending"
    assert posts == []
    later_second = slack_srv.tool_notify_incident_channel(args)
    assert later_second["sent"] is True
    assert len(posts) == 1


def test_deduped_other_incident_clears_pending_outage_confirmation(monkeypatch, tmp_path: Path) -> None:
    phase = {"reason": "runtime_gate_failed"}
    posts: list[dict[str, Any]] = []

    def _collect(_args: dict[str, Any]) -> dict[str, Any]:
        reason = phase["reason"]
        return {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.2,
            "slippage_drag_bps": 7.0,
            "health_ok": False,
            "health_status": "degraded",
            "health_reason": reason,
            "provider_status": "unknown" if reason == "health_payload_unavailable" else "healthy",
            "provider_active": "unknown" if reason == "health_payload_unavailable" else "alpaca",
            "provider_reason": reason,
            "using_backup": False,
            "broker_status": "unknown" if reason == "health_payload_unavailable" else "connected",
        }

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", lambda _url, payload, **_kwargs: posts.append(payload) or 200)
    state_path = tmp_path / "incident.json"
    args = {"state_path": str(state_path), "webhook_url": "https://hooks.slack.test/example"}

    assert slack_srv.tool_notify_incident_channel(args)["sent"] is True
    phase["reason"] = "health_payload_unavailable"
    assert slack_srv.tool_notify_incident_channel(args)["reason"] == "health_unavailable_confirmation_pending"
    phase["reason"] = "runtime_gate_failed"
    assert slack_srv.tool_notify_incident_channel(args)["sent"] is False
    assert "pending_health_unavailable_signature" not in json.loads(state_path.read_text(encoding="utf-8"))
    phase["reason"] = "health_payload_unavailable"
    assert slack_srv.tool_notify_incident_channel(args)["reason"] == "health_unavailable_confirmation_pending"
    assert len(posts) == 1


def _market_closed_degraded_snapshot() -> dict[str, Any]:
    """Shape of the Oct 18 market-closed incident (fingerprint 6af3931c...)."""

    return {
        "runtime_gonogo_block_openings_enabled": True,
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["closed_trades", "win_rate", "acceptance_rate"],
        "execution_capture_ratio": 0.315,
        "slippage_drag_bps": 8.38,
        "expected_edge_per_accept_bps": 41.63,
        "edge_realism_gap_ratio": 0.07,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "replay_live_parity_gate_failed",
        "provider_status": "warming_up",
        "provider_active": "alpaca",
        "provider_reason": "market_closed",
        "using_backup": False,
        "broker_status": "connected",
        "service_phase": "active",
        "service_phase_since": "2026-10-17T05:49:55+00:00",
        "timestamp": "2026-10-18T03:08:37Z",
    }


def _health_timeout_snapshot() -> dict[str, Any]:
    """The same runtime read through a timed-out ``/healthz`` (fingerprint 143e628a...)."""

    snapshot = _market_closed_degraded_snapshot()
    snapshot.update(
        {
            "health_reason": "health_payload_unavailable",
            "provider_status": "unknown",
            "provider_active": "unknown",
            "provider_reason": "health_payload_unavailable",
            "broker_status": "unknown",
            "service_phase": "unknown",
            "service_phase_since": "",
            "timestamp": "2026-10-18T03:07:36Z",
        }
    )
    return snapshot


def _notify_sequence(
    monkeypatch, tmp_path: Path, snapshots: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    posts: list[dict[str, Any]] = []
    queue = list(snapshots)
    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", lambda _args: dict(queue.pop(0)))
    monkeypatch.setattr(
        slack_srv, "_post_slack_message", lambda _url, payload, **_kwargs: posts.append(payload) or 200
    )
    args = {
        "state_path": str(tmp_path / "slack_state.json"),
        "webhook_url": "https://hooks.slack.test/example",
    }
    results = [slack_srv.tool_notify_incident_channel(args) for _ in snapshots]
    return results, posts


def test_health_timeout_snapshot_changes_triggers_not_just_broker_status() -> None:
    closed = _market_closed_degraded_snapshot()
    timed_out = _health_timeout_snapshot()

    assert slack_srv._evaluate_incident_triggers(closed, {}) == ["health_degraded"]
    # The fallback payload loses ``market_closed``, so market-hours triggers return:
    # fingerprint-only tweaks to ``broker_status`` cannot stop this flip.
    assert slack_srv._evaluate_incident_triggers(timed_out, {}) == [
        "edge_realism_gap_high",
        "go_no_go_failed",
        "go_no_go_failed_checks",
        "health_degraded",
    ]


def test_safe_health_payload_retries_timed_out_read_with_longer_timeout(monkeypatch) -> None:
    timeouts: list[float] = []

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        timeouts.append(timeout_s)
        if len(timeouts) == 1:
            return slack_srv._health_unavailable_payload(
                port=port, url="http://127.0.0.1:9001/healthz", error="timed out"
            )
        return {"ok": False, "status": "degraded", "reason": "replay_live_parity_gate_failed",
                "broker": {"status": "connected"}}

    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)

    health = slack_srv._safe_health_payload(port=9001, timeout_s=5.0, retry_timeout_s=25.0)

    assert timeouts == [5.0, 25.0]
    assert health["reason"] == "replay_live_parity_gate_failed"
    assert health["broker"]["status"] == "connected"


def test_safe_health_payload_reports_both_failures_when_retry_fails(monkeypatch) -> None:
    timeouts: list[float] = []

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        timeouts.append(timeout_s)
        raise TimeoutError("timed out")

    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)

    health = slack_srv._safe_health_payload(port=9001, timeout_s=5.0, retry_timeout_s=25.0)

    assert timeouts == [5.0, 25.0]
    assert health["reason"] == "health_payload_unavailable"
    assert health["broker"] == {"status": "unknown"}
    assert health["health_error"] == "timed out; retry: timed out"


def test_safe_health_payload_does_not_retry_a_readable_payload_or_when_disabled(
    monkeypatch,
) -> None:
    timeouts: list[float] = []

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        timeouts.append(timeout_s)
        if port == 9002:
            raise TimeoutError("timed out")
        return {"ok": False, "status": "degraded", "reason": "replay_live_parity_gate_failed"}

    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)

    assert slack_srv._safe_health_payload(port=9001, timeout_s=5.0, retry_timeout_s=25.0)[
        "reason"
    ] == "replay_live_parity_gate_failed"
    assert slack_srv._safe_health_payload(port=9002, timeout_s=5.0)["reason"] == (
        "health_payload_unavailable"
    )
    assert timeouts == [5.0, 5.0]
    assert slack_srv._health_retry_timeout_s({}) == 25.0
    assert slack_srv._health_retry_timeout_s({"health_retry_timeout_s": 0}) == 0.0


def test_collect_runtime_snapshot_recovers_market_closed_state_after_slow_health_read(
    monkeypatch, tmp_path: Path
) -> None:
    timeouts: list[float] = []

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        timeouts.append(timeout_s)
        if len(timeouts) == 1:
            raise TimeoutError("timed out")
        return {
            "ok": False,
            "status": "degraded",
            "reason": "replay_live_parity_gate_failed",
            "data_provider": {"status": "warming_up", "active": "alpaca", "reason": "market_closed"},
            "broker": {"status": "connected"},
            "service_state": {"status": "ready", "phase": "active", "reason": "market_closed"},
        }

    monkeypatch.setattr(
        slack_srv,
        "_runtime_report_payload",
        lambda: {"go_no_go": {"gate_passed": False, "failed_checks": ["win_rate"]}},
    )
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)
    monkeypatch.setattr(
        slack_srv,
        "_collect_execution_window_snapshot",
        lambda _args: {"execution_window_minutes": 30},
    )
    monkeypatch.setattr(
        slack_srv,
        "_collect_gate_window_snapshot",
        lambda _args: {"gate_window_rows": 0, "gate_window_minutes": 60},
    )

    snapshot = slack_srv._collect_runtime_snapshot({"health_timeout_s": 5.0})

    assert timeouts == [5.0, 25.0]
    assert snapshot["broker_status"] == "connected"
    assert snapshot["provider_reason"] == "market_closed"
    assert slack_srv._evaluate_incident_triggers(snapshot, {}) == ["health_degraded"]


def test_health_timeout_flap_does_not_resend_recent_incidents(monkeypatch, tmp_path: Path) -> None:
    closed = _market_closed_degraded_snapshot()
    timed_out = _health_timeout_snapshot()
    # Oct 18 17:03-17:56: a clustered run of timed-out reads confirms the
    # unavailable-shaped incident, then the readable snapshot returns.
    results, posts = _notify_sequence(
        monkeypatch,
        tmp_path,
        [closed, timed_out, timed_out, timed_out, closed, closed, timed_out, timed_out, timed_out, closed, closed],
    )

    assert [result["sent"] for result in results] == [
        True, False, False, True, False, False, False, False, False, False, False,
    ]
    assert results[0]["fingerprint"] != results[3]["fingerprint"]
    assert results[5]["reason"] == "recent_signature_cooldown_active"
    assert results[8]["reason"] == "repeat_cooldown_active"
    assert results[10]["reason"] == "recent_signature_cooldown_active"
    assert len(posts) == 2
    state = json.loads((tmp_path / "slack_state.json").read_text(encoding="utf-8"))
    assert set(state["recent_signatures"]) == {
        results[0]["incident_signature"],
        results[3]["incident_signature"],
    }


def test_recent_signature_resends_after_repeat_cooldown_expires(monkeypatch, tmp_path: Path) -> None:
    closed = _market_closed_degraded_snapshot()
    timed_out = _health_timeout_snapshot()
    results, posts = _notify_sequence(
        monkeypatch, tmp_path, [closed, timed_out, timed_out, timed_out]
    )
    assert [result["sent"] for result in results] == [True, False, False, True]

    state_path = tmp_path / "slack_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    stale = (datetime.now(UTC) - timedelta(minutes=46)).isoformat().replace("+00:00", "Z")
    state["recent_signatures"][results[0]["incident_signature"]] = stale
    state_path.write_text(json.dumps(state), encoding="utf-8")

    later, later_posts = _notify_sequence(monkeypatch, tmp_path, [closed, closed])

    assert [result["sent"] for result in later] == [False, True]
    assert later[0]["reason"] == "trigger_change_confirmation_pending"
    assert len(posts) + len(later_posts) == 3


def test_new_incident_shape_still_alerts_after_flapping(monkeypatch, tmp_path: Path) -> None:
    closed = _market_closed_degraded_snapshot()
    timed_out = _health_timeout_snapshot()
    outage = dict(closed, broker_status="disconnected")
    results, posts = _notify_sequence(
        monkeypatch, tmp_path, [closed, timed_out, timed_out, timed_out, closed, closed, outage]
    )

    assert [result["sent"] for result in results] == [True, False, False, True, False, False, True]
    assert "broker_disconnected" in results[6]["triggers"]
    assert len(posts) == 3


def test_unavailable_read_breaks_a_pending_trigger_change_streak(
    monkeypatch, tmp_path: Path
) -> None:
    closed = _market_closed_degraded_snapshot()
    timed_out = _health_timeout_snapshot()
    # Oct 18 17:48-17:50: readable, unavailable, readable used to count as two
    # consecutive readable evaluations and re-send the market-closed incident.
    results, posts = _notify_sequence(
        monkeypatch, tmp_path, [timed_out, timed_out, closed, timed_out, closed]
    )

    assert [result["sent"] for result in results] == [False, True, False, False, False]
    assert results[2]["reason"] == "trigger_change_confirmation_pending"
    assert results[3]["reason"] == "health_unavailable_confirmation_pending"
    assert results[4]["reason"] == "trigger_change_confirmation_pending"
    assert results[4]["pending_trigger_set_count"] == 1
    assert len(posts) == 1


def test_notify_incident_channel_can_disable_health_unavailable_confirmation(
    monkeypatch, tmp_path: Path
) -> None:
    snapshot = {
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate"],
        "execution_capture_ratio": 0.2,
        "slippage_drag_bps": 7.0,
        "health_ok": False,
        "health_status": "degraded",
        "health_reason": "health_payload_unavailable",
        "provider_status": "unknown",
        "provider_active": "unknown",
        "provider_reason": "health_payload_unavailable",
        "using_backup": False,
        "broker_status": "unknown",
        "timestamp": "2026-03-28T20:00:00Z",
    }
    posts: list[dict[str, object]] = []

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", lambda _args: snapshot)
    monkeypatch.setattr(
        slack_srv,
        "_post_slack_message",
        lambda webhook_url, payload, timeout_s=5.0: posts.append(
            {"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s}
        )
        or 200,
    )

    result = slack_srv.tool_notify_incident_channel(
        {
            "state_path": str(tmp_path / "slack_state.json"),
            "webhook_url": "https://hooks.slack.test/example",
            "confirm_health_unavailable_before_alert": False,
        }
    )

    assert result["sent"] is True
    assert len(posts) == 1


def test_notify_incident_channel_dedupes_on_signature_drift(monkeypatch, tmp_path: Path) -> None:
    snapshots = [
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.12,
            "slippage_drag_bps": 7.0,
            "execution_fill_ratio": 0.22,
            "execution_fill_ratio_samples": 30,
            "execution_fill_ratio_filled": 7,
            "execution_window_minutes": 30,
            "execution_skipped_count": 15,
            "precheck_failure_count": 14,
            "precheck_failure_ratio": 0.8,
            "health_ok": True,
            "health_status": "healthy",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca",
            "provider_reason": "data_available_netting",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-03-28T20:00:00Z",
        },
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.121,
            "slippage_drag_bps": 7.01,
            "execution_fill_ratio": 0.219,
            "execution_fill_ratio_samples": 31,
            "execution_fill_ratio_filled": 7,
            "execution_window_minutes": 30,
            "execution_skipped_count": 16,
            "precheck_failure_count": 15,
            "precheck_failure_ratio": 0.82,
            "health_ok": True,
            "health_status": "healthy",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca",
            "provider_reason": "data_available_netting",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-03-28T20:05:00Z",
        },
    ]

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        idx = min(len(posts), len(snapshots) - 1)
        return snapshots[idx]

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    state_path = tmp_path / "slack_state.json"
    args = {
        "state_path": str(state_path),
        "webhook_url": "https://hooks.slack.test/example",
        "repeat_cooldown_minutes": 120,
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "repeat_cooldown_active"
    assert len(posts) == 1


def test_notify_incident_channel_dedupes_provider_reason_churn(
    monkeypatch, tmp_path: Path
) -> None:
    snapshots = [
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.12,
            "slippage_drag_bps": 7.0,
            "execution_fill_ratio": 0.22,
            "execution_fill_ratio_samples": 30,
            "execution_fill_ratio_filled": 7,
            "execution_window_minutes": 30,
            "execution_skipped_count": 15,
            "precheck_failure_count": 14,
            "precheck_failure_ratio": 0.8,
            "health_ok": True,
            "health_status": "healthy",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca",
            "provider_reason": "execution_quote_ready",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-03-28T20:00:00Z",
        },
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.12,
            "slippage_drag_bps": 7.0,
            "execution_fill_ratio": 0.22,
            "execution_fill_ratio_samples": 30,
            "execution_fill_ratio_filled": 7,
            "execution_window_minutes": 30,
            "execution_skipped_count": 15,
            "precheck_failure_count": 14,
            "precheck_failure_ratio": 0.8,
            "health_ok": True,
            "health_status": "healthy",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca",
            "provider_reason": "data_available_netting",
            "using_backup": False,
            "broker_status": "reachable",
            "timestamp": "2026-03-28T20:05:00Z",
        },
    ]

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        idx = min(len(posts), len(snapshots) - 1)
        return snapshots[idx]

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    state_path = tmp_path / "slack_state.json"
    args = {
        "state_path": str(state_path),
        "webhook_url": "https://hooks.slack.test/example",
        "repeat_cooldown_minutes": 120,
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "repeat_cooldown_active"
    assert len(posts) == 1


def test_notify_incident_channel_dedupes_health_status_churn_with_default_cooldown(
    monkeypatch, tmp_path: Path
) -> None:
    snapshots = [
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.2,
            "slippage_drag_bps": 7.0,
            "health_ok": False,
            "health_status": "degraded",
            "health_reason": "runtime_gate_failed",
            "provider_status": "degraded",
            "provider_active": "alpaca",
            "provider_reason": "runtime_gate_failed",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-05-06T15:00:00Z",
        },
        {
            "go_no_go_gate_passed": True,
            "go_no_go_failed_checks": [],
            "execution_capture_ratio": 0.2,
            "slippage_drag_bps": 7.0,
            "health_ok": False,
            "health_status": "unhealthy",
            "health_reason": "runtime_gate_failed",
            "provider_status": "unavailable",
            "provider_active": "alpaca",
            "provider_reason": "runtime_gate_failed",
            "using_backup": False,
            "broker_status": "reachable",
            "timestamp": "2026-05-06T15:01:00Z",
        },
    ]
    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        idx = min(len(posts), len(snapshots) - 1)
        return snapshots[idx]

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    args = {
        "state_path": str(tmp_path / "slack_state.json"),
        "webhook_url": "https://hooks.slack.test/example",
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "repeat_cooldown_active"
    assert len(posts) == 1


def test_notify_incident_channel_dedupes_precheck_spike_under_same_gonogo(
    monkeypatch, tmp_path: Path
) -> None:
    snapshots = [
        {
            "runtime_gonogo_block_openings_enabled": True,
            "go_no_go_gate_passed": False,
            "go_no_go_failed_checks": ["win_rate"],
            "execution_capture_ratio": 0.54,
            "slippage_drag_bps": 8.4,
            "execution_fill_ratio": None,
            "execution_fill_ratio_samples": 0,
            "execution_fill_ratio_filled": 0,
            "execution_window_minutes": 30,
            "execution_skipped_count": 29,
            "precheck_failure_count": 29,
            "precheck_failure_ratio": 1.0,
            "health_ok": True,
            "health_status": "ready",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca-iex",
            "provider_reason": "data_available_netting",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-05-05T15:30:14Z",
        },
        {
            "runtime_gonogo_block_openings_enabled": True,
            "go_no_go_gate_passed": False,
            "go_no_go_failed_checks": ["win_rate"],
            "execution_capture_ratio": 0.54,
            "slippage_drag_bps": 8.4,
            "execution_fill_ratio": None,
            "execution_fill_ratio_samples": 0,
            "execution_fill_ratio_filled": 0,
            "execution_window_minutes": 30,
            "execution_skipped_count": 31,
            "precheck_failure_count": 31,
            "precheck_failure_ratio": 1.0,
            "health_ok": True,
            "health_status": "ready",
            "health_reason": "runtime_health_ok",
            "provider_status": "healthy",
            "provider_active": "alpaca-iex",
            "provider_reason": "data_available_netting",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-05-05T15:31:17Z",
        },
    ]

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        idx = min(len(posts), len(snapshots) - 1)
        return snapshots[idx]

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    args = {
        "state_path": str(tmp_path / "slack_state.json"),
        "webhook_url": "https://hooks.slack.test/example",
        "repeat_cooldown_minutes": 120,
        "precheck_spike_min_count": 30,
        "precheck_spike_min_ratio": 0.75,
        "precheck_spike_min_skipped": 30,
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert first["triggers"] == ["go_no_go_failed", "go_no_go_failed_checks"]
    assert second["sent"] is False
    assert second["reason"] == "repeat_cooldown_active"
    assert "pre_execution_checks_spike" in second["triggers"]
    assert len(posts) == 1


def test_notify_incident_channel_honors_min_interval(
    monkeypatch, tmp_path: Path
) -> None:
    snapshots = [
        {
            "go_no_go_gate_passed": False,
            "go_no_go_failed_checks": ["win_rate"],
            "execution_capture_ratio": 0.07,
            "slippage_drag_bps": 7.0,
            "health_ok": False,
            "health_status": "degraded",
            "health_reason": "runtime_gate_failed",
            "provider_status": "degraded",
            "provider_active": "alpaca",
            "provider_reason": "runtime_gate_failed",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-03-28T20:00:00Z",
        },
        {
            "go_no_go_gate_passed": False,
            "go_no_go_failed_checks": ["win_rate", "slippage_drag_bps"],
            "execution_capture_ratio": 0.06,
            "slippage_drag_bps": 8.0,
            "health_ok": False,
            "health_status": "degraded",
            "health_reason": "runtime_gate_failed",
            "provider_status": "degraded",
            "provider_active": "alpaca",
            "provider_reason": "runtime_gate_failed",
            "using_backup": False,
            "broker_status": "connected",
            "timestamp": "2026-03-28T20:05:00Z",
        },
    ]

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        idx = min(len(posts), len(snapshots) - 1)
        return snapshots[idx]

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    state_path = tmp_path / "slack_state.json"
    args = {
        "state_path": str(state_path),
        "webhook_url": "https://hooks.slack.test/example",
        "repeat_cooldown_minutes": 0,
        "min_interval_minutes": 60,
    }
    first = slack_srv.tool_notify_incident_channel(args)
    second = slack_srv.tool_notify_incident_channel(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "min_interval_active"
    assert len(posts) == 1


def test_notify_eod_summary_sends_once_per_report_date(monkeypatch, tmp_path: Path) -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-03-28",
        "go_no_go_gate_passed": True,
        "go_no_go_failed_checks": [],
        "net_pnl": 123.45,
        "profit_factor": 1.2,
        "win_rate": 0.57,
        "closed_trades": 42,
        "execution_capture_ratio": 0.18,
        "slippage_drag_bps": 7.5,
        "order_reject_rate_pct": 0.0,
        "open_position_reconciliation_mismatch_count": 0,
        "open_position_reconciliation_max_abs_delta_qty": 0.0,
        "health_status": "healthy",
        "health_reason": "market_closed",
        "provider_status": "healthy",
        "provider_active": "alpaca",
        "using_backup": False,
        "broker_status": "connected",
        "top_loss_symbols": [],
        "timestamp": "2026-03-29T01:00:00Z",
        "learning": {
            "after_hours": {"model_name": "xgb", "model_id": "m123"},
            "execution_learning": {"samples": 20},
            "execution_autotune": {"enabled": True},
            "model_liveness": {},
        },
    }

    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_eod_summary_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    state_path = tmp_path / "slack_eod_state.json"
    args = {
        "state_path": str(state_path),
        "webhook_url": "https://hooks.slack.test/example",
        "require_after_hours_training": False,
    }
    first = slack_srv.tool_notify_eod_summary(args)
    second = slack_srv.tool_notify_eod_summary(args)

    assert first["sent"] is True
    assert second["sent"] is False
    assert second["reason"] == "already_sent_for_report_date"
    assert len(posts) == 1
    payload = posts[0]["payload"]
    assert isinstance(payload, dict)
    text = payload.get("text")
    assert isinstance(text, str)
    assert "Daily recap" in text
    blocks = payload.get("blocks")
    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "header"
    assert "Daily recap" in blocks[0]["text"]["text"]
    assert any(block.get("text", {}).get("text") == "*Trading*" for block in blocks)


def test_notify_eod_summary_respects_market_closed_gate(monkeypatch) -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-03-28",
        "health_reason": "runtime_health_ok",
        "learning": {},
    }

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    monkeypatch.setattr(slack_srv, "_collect_eod_summary_snapshot", _fake_collect)
    result = slack_srv.tool_notify_eod_summary(
        {
            "webhook_url": "https://hooks.slack.test/example",
            "require_market_closed": True,
            "require_after_hours_training": False,
        }
    )
    assert result["sent"] is False
    assert result["reason"] == "market_not_closed"


def test_notify_eod_summary_sends_when_training_not_complete_by_default(
    monkeypatch, tmp_path: Path
) -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-03-28",
        "health_reason": "market_closed",
        "learning": {},
    }
    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_eod_summary_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)
    result = slack_srv.tool_notify_eod_summary(
        {
            "webhook_url": "https://hooks.slack.test/example",
            "state_path": str(tmp_path / "slack_eod_state.json"),
            "after_hours_training_marker_path": str(tmp_path / "missing_marker.json"),
        }
    )
    assert result["sent"] is True
    assert len(posts) == 1
    gate = result.get("training_gate")
    assert isinstance(gate, dict)
    assert gate.get("required") is True
    assert gate.get("ready") is False


def test_notify_eod_summary_blocks_until_training_complete_when_configured(
    monkeypatch, tmp_path: Path
) -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-03-28",
        "health_reason": "market_closed",
        "learning": {},
    }

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    monkeypatch.setattr(slack_srv, "_collect_eod_summary_snapshot", _fake_collect)
    result = slack_srv.tool_notify_eod_summary(
        {
            "webhook_url": "https://hooks.slack.test/example",
            "block_on_training_gate": True,
            "after_hours_training_marker_path": str(tmp_path / "missing_marker.json"),
        }
    )
    assert result["sent"] is False
    assert result["reason"] == "after_hours_training_not_complete"
    gate = result.get("training_gate")
    assert isinstance(gate, dict)
    assert gate.get("required") is True
    assert gate.get("ready") is False


def test_notify_eod_summary_allows_send_when_training_marker_matches(
    monkeypatch, tmp_path: Path
) -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-03-28",
        "health_reason": "market_closed",
        "learning": {},
    }
    marker_path = tmp_path / "after_hours_training.marker.json"
    marker_path.write_text(
        '{"date":"2026-03-28","status":"trained","model_id":"m1"}\n',
        encoding="utf-8",
    )
    posts: list[dict[str, object]] = []

    def _fake_collect(_args: dict[str, object]) -> dict[str, object]:
        return snapshot

    def _fake_post(webhook_url: str, payload: dict[str, object], timeout_s: float = 5.0) -> int:
        posts.append({"webhook_url": webhook_url, "payload": payload, "timeout_s": timeout_s})
        return 200

    monkeypatch.setattr(slack_srv, "_collect_eod_summary_snapshot", _fake_collect)
    monkeypatch.setattr(slack_srv, "_post_slack_message", _fake_post)

    result = slack_srv.tool_notify_eod_summary(
        {
            "webhook_url": "https://hooks.slack.test/example",
            "state_path": str(tmp_path / "slack_eod_state.json"),
            "after_hours_training_marker_path": str(marker_path),
        }
    )
    assert result["sent"] is True
    gate = result.get("training_gate")
    assert isinstance(gate, dict)
    assert gate.get("ready") is True
    assert len(posts) == 1


def test_extract_report_date_uses_freshest_available_scope() -> None:
    report = {
        "go_no_go": {
            "observed": {
                "trade_metric_scope": {"end_date": "2026-04-24"},
                "gate_metric_scope": {"end_date": "2026-05-01"},
            }
        },
        "execution_vs_alpha": {"daily": [{"date": "2026-04-30"}]},
        "trade_history": {"daily_trade_stats": [{"date": "2026-04-24"}]},
    }

    assert slack_srv._extract_report_date(report) == "2026-05-01"


def test_collect_eod_summary_uses_runtime_file_fallback(monkeypatch) -> None:
    def _fake_runtime_report() -> dict[str, Any]:
        return {
            "go_no_go": {"gate_passed": None, "failed_checks": []},
            "execution_vs_alpha": {"daily": []},
            "trade_history": {"daily_trade_stats": []},
        }

    def _fake_read_json_object(_path: Path) -> dict[str, Any]:
        return {
            "go_no_go": {
                "gate_passed": True,
                "failed_checks": [],
                "observed": {"net_pnl": 10.0},
            },
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.2,
                "slippage_drag_bps": 5.0,
                "daily": [{"date": "2026-03-27"}],
            },
            "trade_history": {"daily_trade_stats": [{"date": "2026-03-27"}]},
        }

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        assert port == 9001
        assert timeout_s == 5.0
        return {
            "status": "healthy",
            "reason": "market_closed",
            "data_provider": {"status": "healthy", "active": "alpaca", "using_backup": False},
            "broker": {"status": "connected"},
            "model_liveness": {},
            "timestamp": "2026-03-29T01:00:00Z",
        }

    monkeypatch.setattr(slack_srv, "_runtime_report_payload", _fake_runtime_report)
    monkeypatch.setattr(slack_srv, "_read_json_object", _fake_read_json_object)
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)

    snapshot = slack_srv._collect_eod_summary_snapshot({})
    assert snapshot["report_date"] == "2026-03-27"
    assert snapshot["go_no_go_gate_passed"] is True
    assert snapshot["execution_capture_ratio"] == 0.2


def test_collect_eod_summary_does_not_reuse_stale_trade_row_for_fresh_report_date(
    monkeypatch,
) -> None:
    def _fake_runtime_report() -> dict[str, Any]:
        return {
            "go_no_go": {
                "gate_passed": False,
                "failed_checks": ["win_rate"],
                "observed": {
                    "trade_metric_scope": {"end_date": "2026-04-24"},
                    "gate_metric_scope": {"end_date": "2026-05-01"},
                    "net_pnl": -999.0,
                    "profit_factor": 0.1,
                    "win_rate": 0.2,
                    "closed_trades": 99,
                },
            },
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.2,
                "slippage_drag_bps": 5.0,
                "daily": [{"date": "2026-05-01"}],
            },
            "trade_history": {
                "daily_trade_stats": [
                    {
                        "date": "2026-04-24",
                        "net_pnl": -12.5,
                        "profit_factor": 0.8,
                        "win_rate": 0.4,
                        "trades": 11,
                    }
                ]
            },
        }

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        assert port == 9001
        assert timeout_s == 5.0
        return {
            "status": "healthy",
            "reason": "market_closed",
            "data_provider": {"status": "healthy", "active": "alpaca", "using_backup": False},
            "broker": {"status": "connected"},
            "model_liveness": {},
            "timestamp": "2026-05-02T01:00:00Z",
        }

    monkeypatch.setattr(slack_srv, "_runtime_report_payload", _fake_runtime_report)
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)

    snapshot = slack_srv._collect_eod_summary_snapshot({})
    assert snapshot["report_date"] == "2026-05-01"
    assert snapshot["net_pnl"] is None
    assert snapshot["profit_factor"] is None
    assert snapshot["win_rate"] is None
    assert snapshot["closed_trades"] is None
    assert "*Closed trades*\nn/a" in _block_text(slack_srv._eod_message_payload(snapshot))


@pytest.mark.parametrize("daily_stats_available", [True, False])
def test_collect_eod_summary_keeps_report_kpis_as_diagnostics_without_fills(
    monkeypatch, tmp_path: Path, daily_stats_available: bool
) -> None:
    def _fake_runtime_report() -> dict[str, Any]:
        return {
            "go_no_go": {
                "gate_passed": True,
                "failed_checks": [],
                "observed": {
                    "net_pnl": 999.0,
                    "profit_factor": 9.9,
                    "win_rate": 0.99,
                    "closed_trades": 999,
                },
            },
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.2,
                "slippage_drag_bps": 5.0,
                "daily": [{"date": "2026-03-27"}],
            },
            "trade_history": {
                "daily_trade_stats": [
                    {
                        "date": "2026-03-27",
                        "net_pnl": -12.5,
                        "profit_factor": 0.8,
                        "win_rate": 0.4,
                        "trades": 11,
                    }
                ] if daily_stats_available else []
            },
        }

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        assert port == 9001
        assert timeout_s == 5.0
        return {
            "status": "healthy",
            "reason": "market_closed",
            "data_provider": {"status": "healthy", "active": "alpaca", "using_backup": False},
            "broker": {"status": "connected"},
            "model_liveness": {},
            "timestamp": "2026-03-29T01:00:00Z",
        }

    monkeypatch.setattr(slack_srv, "_runtime_report_payload", _fake_runtime_report)
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)
    monkeypatch.setattr(slack_srv, "_broker_portfolio_section", lambda *args: {})
    monkeypatch.setattr(slack_srv, "_collect_learning_snapshot", lambda *args: {})
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", str(tmp_path / "missing_fill_events.jsonl"))

    snapshot = slack_srv._collect_eod_summary_snapshot({})
    assert snapshot["report_date"] == "2026-03-27"
    assert snapshot["pnl_basis"] == "unavailable"
    for key in ("net_pnl", "profit_factor", "win_rate", "closed_trades"):
        assert snapshot[key] is None
    assert snapshot["trade_history"]["net_pnl"] == (-12.5 if daily_stats_available else 999.0)
    assert snapshot["trade_history"]["closed_trades"] == (11 if daily_stats_available else 999)
    preview = slack_srv._eod_message_payload(snapshot)
    assert "Fill P&L unavailable" in preview["text"]
    assert "*Closed trades*\nn/a" in _block_text(preview)
    assert "$" not in preview["text"]


def test_collect_eod_summary_keeps_nested_report_trade_stats_as_diagnostics(
    monkeypatch, tmp_path: Path
) -> None:
    def _fake_runtime_report() -> dict[str, Any]:
        return {
            "go_no_go": {
                "gate_passed": False,
                "failed_checks": ["win_rate"],
                "observed": {
                    "net_pnl": 19.88,
                    "profit_factor": 1.18,
                    "win_rate": 0.453,
                    "closed_trades": 97,
                    "trade_metric_scope": {"end_date": "2026-05-04"},
                },
            },
            "report": {
                "execution_vs_alpha": {
                    "execution_capture_ratio": 0.565,
                    "slippage_drag_bps": 8.613,
                    "daily": [{"date": "2026-05-04"}],
                },
                "trade_history": {
                    "daily_trade_stats": [
                        {
                            "date": "2026-05-04",
                            "net_pnl": -0.45,
                            "profit_factor": 0.934,
                            "win_rate": 0.542,
                            "trades": 24,
                        }
                    ],
                    "top_loss_drivers": {
                        "symbols": [{"name": "AMZN", "net_pnl": -3.54}]
                    },
                },
            },
        }

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        assert port == 9001
        assert timeout_s == 5.0
        return {
            "status": "healthy",
            "reason": "market_closed",
            "data_provider": {"status": "healthy", "active": "alpaca", "using_backup": False},
            "broker": {"status": "connected"},
            "model_liveness": {},
            "timestamp": "2026-05-04T20:01:00Z",
        }

    monkeypatch.setattr(slack_srv, "_runtime_report_payload", _fake_runtime_report)
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)
    monkeypatch.setattr(slack_srv, "_broker_portfolio_section", lambda *args: {})
    monkeypatch.setattr(slack_srv, "_collect_learning_snapshot", lambda *args: {})
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", str(tmp_path / "missing_fill_events.jsonl"))

    snapshot = slack_srv._collect_eod_summary_snapshot({})
    assert snapshot["report_date"] == "2026-05-04"
    assert snapshot["go_no_go_failed_checks"] == ["win_rate"]
    for key in ("net_pnl", "profit_factor", "win_rate", "closed_trades"):
        assert snapshot[key] is None
    assert snapshot["trade_history"]["net_pnl"] == -0.45
    assert snapshot["trade_history"]["profit_factor"] == 0.934
    assert snapshot["trade_history"]["win_rate"] == 0.542
    assert snapshot["trade_history"]["closed_trades"] == 24
    assert snapshot["top_loss_symbols"] == []
    assert snapshot["top_loss_basis"] == "unavailable"
    assert snapshot["trade_history"]["top_loss_symbols"] == [{"symbol": "AMZN", "net_pnl": -3.54}]
    message = _block_text(slack_srv._eod_message_payload(snapshot))
    assert "*Fill P&L unavailable*" in message
    assert "*Closed trades*\nn/a" in message
    assert "-$0.45" not in message


@pytest.mark.parametrize(
    ("generated_at", "evidence_overrides", "expected_status", "expected_reason"),
    [
        ("2026-05-04T13:46:00Z", None, "not_comparable", "accounting_snapshot_before_last_fill"),
        (None, {}, "not_comparable", "accounting_session_unverified"),
        ("2026-05-04T20:01:00Z", None, "not_comparable", "accounting_session_unverified"),
        (
            "2026-05-04T20:01:00Z",
            {"last_fill_at": "2026-05-04T13:46:00Z"},
            "not_comparable",
            "accounting_snapshot_before_last_fill",
        ),
        ("2026-05-04T20:01:00Z", {"fill_count": 1}, "not_comparable", "fill_coverage_differs"),
        ("2026-05-04T20:01:00Z", {"fill_digest": "different"}, "not_comparable", "fill_coverage_differs"),
        ("2026-05-04T20:01:00Z", {"positions_flat": False}, "not_comparable", "unmatched_fill_positions"),
        ("2026-05-04T20:01:00Z", {"gross_pnl": None}, "not_comparable", "gross_pnl_unavailable"),
        ("2026-05-04T20:01:00Z", {"gross_pnl": float("nan")}, "not_comparable", "gross_pnl_unavailable"),
        ("2026-05-04T13:47:00Z", {}, "matched", None),
        ("2026-05-04T20:01:00Z", {"gross_pnl": -4.0}, "mismatch", None),
    ],
)
def test_collect_eod_summary_compares_only_verified_same_session_gross_pnl(
    monkeypatch, tmp_path: Path, generated_at, evidence_overrides, expected_status, expected_reason
) -> None:
    fill_events_path = tmp_path / "fill_events.jsonl"
    fill_events_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": "2026-05-04T13:45:00+00:00",
                        "symbol": "AMZN",
                        "side": "buy",
                        "fill_qty": 1,
                        "fill_price": 265.41,
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-05-04T13:47:00+00:00",
                        "symbol": "AMZN",
                        "side": "sell",
                        "fill_qty": 1,
                        "fill_price": 265.22,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    fill_digest = hashlib.sha256(
        b'[["2026-05-04T13:45:00+00:00","AMZN","buy",1.0,265.41],'
        b'["2026-05-04T13:47:00+00:00","AMZN","sell",1.0,265.22]]'
    ).hexdigest()
    accounting = {
        "basis": "verified_flat_open",
        "fill_count": 2,
        "fill_digest": fill_digest,
        "last_fill_at": "2026-05-04T09:47:00-04:00",
        "positions_flat": True,
        "gross_pnl": -0.19,
    }

    def _fake_runtime_report() -> dict[str, Any]:
        return {
            "generated_at": generated_at,
            "report": {
                "go_no_go": {"gate_passed": False, "failed_checks": ["win_rate"]},
                "execution_vs_alpha": {
                    "execution_capture_ratio": 0.565,
                    "slippage_drag_bps": 8.613,
                    "daily": [{"date": "2026-05-04"}],
                },
                "trade_history": {
                    "session_accounting": (
                        {"2026-05-04": {**accounting, **evidence_overrides}}
                        if evidence_overrides is not None
                        else {}
                    ),
                    "operational_daily_trade_stats": [
                        {
                            "date": "2026-05-04",
                            "net_pnl": -0.19,
                            "profit_factor": 0.0,
                            "win_rate": 0.0,
                            "trades": 1,
                            "operational_pnl_source": "same_day_fill_pairs",
                        }
                    ],
                    "daily_trade_stats": [
                        {
                            "date": "2026-05-04",
                            "net_pnl": -7.41,
                            "gross_pnl": -0.19,
                            "fee_cost": 7.22,
                            "profit_factor": 0.0,
                            "win_rate": 0.0,
                            "trades": 1,
                        }
                    ],
                },
            },
        }

    def _fake_health_payload(*, port: int, timeout_s: float) -> dict[str, Any]:
        assert port == 9001
        assert timeout_s == 5.0
        return {
            "status": "healthy",
            "reason": "market_closed",
            "data_provider": {"status": "warming_up", "active": "alpaca-iex", "using_backup": False},
            "broker": {"status": "connected"},
            "model_liveness": {},
            "timestamp": "2026-05-04T20:01:00Z",
        }

    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", str(fill_events_path))
    monkeypatch.setattr(slack_srv, "_runtime_report_payload", _fake_runtime_report)
    monkeypatch.setattr(slack_srv, "_health_payload", _fake_health_payload)
    monkeypatch.setattr(slack_srv, "_broker_portfolio_section", lambda *args: {})
    monkeypatch.setattr(slack_srv, "_collect_learning_snapshot", lambda *args: {})

    preview = slack_srv.tool_runtime_eod_summary_snapshot({"runtime_root": str(tmp_path)})
    snapshot = preview["snapshot"]

    assert snapshot["net_pnl"] == -0.18999999999999773
    assert snapshot["pnl_basis"] == "same_day_fills"
    assert snapshot["trade_history"]["pnl_basis"] == "same_day_fill_pairs"
    assert snapshot["trade_history"]["net_pnl"] == -0.19
    assert snapshot["same_day_fill_summary"]["net_pnl"] == -0.18999999999999773
    assert snapshot["same_day_fill_summary"]["closed_trades"] == 1
    assert snapshot["same_day_fill_summary"]["open_qty_by_symbol"] == {}
    assert snapshot["same_day_fill_summary"]["last_fill_at"] == "2026-05-04T13:47:00+00:00"
    assert snapshot["same_day_fill_summary"]["fill_digest"] == fill_digest
    comparison = snapshot["pnl_discrepancy"]
    assert comparison["status"] == expected_status
    assert comparison.get("reason") == expected_reason
    message = _block_text(preview["message_preview"])
    if expected_status == "not_comparable":
        assert "*Unverified fill P&L estimate before fees -$0.19*" in message
    else:
        assert "*Fill P&L before fees -$0.19*" in message
    assert "-$7.41" not in message
    if expected_status == "mismatch":
        assert "accounting -$4.00  ·  :warning: mismatch" in message
        assert "Pre-fee P&L mismatch between accounting and fills" in message
        assert comparison["delta"] == pytest.approx(-3.81)
    else:
        assert ":warning: mismatch" not in message
        assert "Pre-fee P&L mismatch between accounting and fills" not in message
    if expected_reason is not None:
        assert "delta" not in comparison
        assert "Accounting comparison unavailable" in message
    if expected_reason == "accounting_snapshot_before_last_fill":
        assert "snapshot predates the last observed fill" in message


def test_collect_eod_summary_labels_an_open_fill_ledger_as_an_estimate(monkeypatch, tmp_path) -> None:
    rows = [
        {"ts": "2026-05-04T13:45:00Z", "symbol": "XYZ", "side": "buy", "fill_qty": 2, "fill_price": 10},
        {"ts": "2026-05-04T15:45:00Z", "symbol": "XYZ", "side": "sell", "fill_qty": 1, "fill_price": 11},
    ]
    path = tmp_path / "fill_events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setenv("AI_TRADING_FILL_EVENTS_PATH", str(path))
    monkeypatch.setattr(slack_srv, "_runtime_report_payload", lambda: {
        "generated_at": "2026-05-04T20:00:00Z",
        "trade_history": {
            "daily_trade_stats": [{"date": "2026-05-04"}],
            "session_accounting": {"2026-05-04": {"basis": "verified_flat_open", "positions_flat": True}},
        },
    })
    monkeypatch.setattr(slack_srv, "_safe_health_payload", lambda **kwargs: {"status": "healthy"})
    monkeypatch.setattr(slack_srv, "_broker_portfolio_section", lambda *args: {})
    monkeypatch.setattr(slack_srv, "_collect_learning_snapshot", lambda *args: {})

    preview = slack_srv.tool_runtime_eod_summary_snapshot({"runtime_root": str(tmp_path)})

    snapshot = preview["snapshot"]
    assert snapshot["same_day_fill_summary"]["open_qty_by_symbol"] == {"XYZ": 1.0}
    assert snapshot["pnl_discrepancy"] == {"status": "not_comparable", "reason": "unmatched_fill_positions"}
    assert "Unverified fill P&L estimate before fees +$1.00" in preview["message_preview"]["text"]
    assert "some fills remain unmatched" in _block_text(preview["message_preview"])


def test_collect_eod_summary_degrades_when_health_payload_fails(monkeypatch) -> None:
    monkeypatch.setattr(
        slack_srv,
        "_runtime_report_payload",
        lambda: {
            "go_no_go": {"gate_passed": True, "failed_checks": []},
            "execution_vs_alpha": {
                "execution_capture_ratio": 0.2,
                "daily": [{"date": "2026-03-27"}],
            },
            "trade_history": {"daily_trade_stats": [{"date": "2026-03-27"}]},
        },
    )
    monkeypatch.setattr(
        slack_srv,
        "_health_payload",
        lambda **_: (_ for _ in ()).throw(RuntimeError("connection refused")),
    )

    snapshot = slack_srv._collect_eod_summary_snapshot({})

    assert snapshot["report_date"] == "2026-03-27"
    assert snapshot["health_status"] == "degraded"
    assert snapshot["health_reason"] == "health_payload_unavailable"
    assert snapshot["provider_status"] == "unknown"
    assert snapshot["broker_status"] == "unknown"
    assert isinstance(snapshot["learning"], dict)


def _assert_block_kit_limits(payload: dict[str, Any]) -> None:
    blocks = payload["blocks"]
    assert 0 < len(blocks) <= 50
    assert blocks[0]["type"] == "header"
    assert len(blocks[0]["text"]["text"]) <= 150
    for block in blocks:
        assert block["type"] in {"header", "section", "context", "divider"}
        assert len(block.get("fields", [])) <= 10
        assert len(block.get("elements", [])) <= 10
        if block["type"] == "context":
            assert block["elements"]
        if block["type"] == "section":
            assert "text" in block or block.get("fields")
    text = _block_text(payload)
    assert "{" not in text and "}" not in text  # no dict/JSON dumps


_INCIDENT_SNAPSHOT: dict[str, Any] = {
    "go_no_go_gate_passed": False,
    "go_no_go_failed_checks": ["closed_trades", "win_rate", "acceptance_rate", "live_samples_sufficient"],
    "execution_capture_ratio": 0.3150917379726395,
    "slippage_drag_bps": 8.384140428738098,
    "edge_realism_gap_ratio": 0.06992671570268809,
    "realization_gap_bps": -51.30234220420759,
    "execution_fill_ratio": None,
    "execution_fill_ratio_samples": 0,
    "execution_window_minutes": 30,
    "gate_rejected_records": 266704,
    "top_rejection_concentration_gate": "LONG_ONLY_SHORT_SUPPRESSED",
    "top_rejection_concentration_ratio": 0.0889,
    "health_status": "degraded",
    "health_reason": "replay_live_parity_gate_failed",
    "operational_state": "blocked_qualification",
    "provider_active": "alpaca",
    "provider_status": "warming_up",
    "using_backup": False,
    "broker_status": "connected",
    "timestamp": "2026-10-16T19:55:35Z",
}


def test_incident_payload_structure_for_single_trigger() -> None:
    payload = slack_srv._incident_message_payload(dict(_INCIDENT_SNAPSHOT), ["health_degraded"])

    _assert_block_kit_limits(payload)
    blocks = payload["blocks"]
    assert blocks[0]["text"]["text"] == "🟠 Runtime health is degraded"
    assert payload["text"] == (
        "[WARNING] Runtime health is degraded — health: replay live parity gate failed · go/no-go: fail — 4 checks"
    )
    assert blocks[1]["text"]["text"] == "*What happened*\n• Runtime health is degraded"
    impact = blocks[2]
    assert impact["text"]["text"] == "*Impact*"
    assert [field["text"] for field in impact["fields"]] == [
        "*Health*\nDegraded — replay live parity gate failed",
        "*Go/No-Go*\nFail — 4 checks",
        "*Data provider*\nAlpaca — warming up",
        "*Broker*\nconnected",
    ]
    assert [field["text"] for field in blocks[3]["fields"]] == [
        "*Slippage drag*\n8.4 bps",
        "*Edge capture (realized ÷ expected)*\n0.32",
    ]
    assert blocks[4]["text"]["text"].startswith("*Action*\n• Check the reason on `/healthz`")
    context = [element["text"] for element in blocks[5]["elements"]]
    assert context == [
        "Failing checks: closed trades, win rate, acceptance rate (+1 more)",
        "State: blocked qualification",
        "Fri Oct 16, 3:55 PM ET",
    ]
    others = blocks[6]["elements"][0]["text"]
    assert "Fill ratio (30m): no orders in window" in others
    assert "Top rejection reason: long only short suppressed — 8.9% of 266,704 rejections" in others


def test_incident_payload_critical_orders_and_truncates_triggers() -> None:
    snapshot = dict(_INCIDENT_SNAPSHOT)
    snapshot.update(
        broker_status="disconnected",
        using_backup=True,
        provider_active="yahoo",
        provider_status="degraded",
        precheck_failure_count=41,
        execution_skipped_count=37,
        precheck_failure_top_actionable_details=[
            {"detail": "insufficient_buying_power", "count": 19},
            {"detail": "stale_quote", "count": 12},
            {"detail": "price_collar_breach", "count": 6},
            {"detail": "max_order_size", "count": 4},
        ],
    )
    triggers = [
        "go_no_go_failed",
        "go_no_go_failed_checks",
        "pre_execution_checks_spike",
        "health_degraded",
        "data_provider_backup_active",
        "broker_disconnected",
        "edge_realism_gap_high",
    ]

    payload = slack_srv._incident_message_payload(snapshot, triggers)

    _assert_block_kit_limits(payload)
    blocks = payload["blocks"]
    assert blocks[0]["text"]["text"] == "🔴 Broker connection is not healthy (+6 more)"
    assert payload["text"].startswith("[CRITICAL] Broker connection is not healthy (+6 more)")
    what = blocks[1]["text"]["text"].splitlines()
    assert what[1:3] == ["• Broker connection is not healthy", "• Runtime health is degraded"]
    assert what[-1] == "• …and 2 more"
    assert len(what) == 7
    assert "*Data provider*\nYahoo — degraded (backup feed)" in [f["text"] for f in blocks[2]["fields"]]
    metric_labels = [field["text"].split("\n", 1)[0] for field in blocks[3]["fields"]]
    assert metric_labels == [
        "*Pre-check failures (30m)*",
        "*Edge realism*",
        "*Slippage drag*",
        "*Edge capture (realized ÷ expected)*",
    ]
    assert "price collar breach (6) (+1 more)" in blocks[3]["fields"][0]["text"]
    assert blocks[4]["text"]["text"].splitlines()[-1] == "• …and 3 more"


def test_eod_payload_reads_top_down_and_lists_open_flags() -> None:
    snapshot: dict[str, Any] = {
        "report_date": "2026-10-16",
        "go_no_go_gate_passed": False,
        "go_no_go_failed_checks": ["win_rate"],
        "net_pnl": 0.76,
        "pnl_basis": "same_day_fills",
        "same_day_fill_summary": {"net_pnl": 0.76, "same_day_fill_events": 7, "closed_trades": 4},
        "pnl_discrepancy": {
            "status": "mismatch",
            "accounting_gross_pnl": -3.9400142214482634,
            "delta": -4.700014221448226,
        },
        "profit_factor": 0.0,
        "win_rate": 0.0,
        "closed_trades": 1,
        "execution_capture_ratio": 0.315,
        "slippage_drag_bps": 8.384,
        "order_reject_rate_pct": 1.25,
        "open_position_reconciliation_mismatch_count": 2,
        "open_position_reconciliation_max_abs_delta_qty": 3.0,
        "health_status": "degraded",
        "health_reason": "replay_live_parity_gate_failed",
        "provider_active": "alpaca",
        "provider_status": "healthy",
        "using_backup": False,
        "broker_status": "connected",
        "top_loss_symbols": [
            {"symbol": "META", "net_pnl": -122.94},
            {"symbol": "QQQ", "net_pnl": -75.18},
            {"symbol": "AMD", "net_pnl": -35.53},
            {"symbol": "TSLA", "net_pnl": -1.0},
        ],
        "training_gate": {"ready": False, "reason": "training_not_complete_for_report_date"},
        "learning": {
            "after_hours": {
                "model_name": "histgb",
                "governance_status": "shadow",
                "rows": 300868,
                "model_id": "ml_edge-histgb-236ba0fe-20260717200350-4045d5c5",
            },
            "model_liveness": {"rl_age_s": 5400.0},
        },
        "timestamp": "2026-10-16T20:45:00Z",
    }

    payload = slack_srv._eod_message_payload(snapshot)

    _assert_block_kit_limits(payload)
    blocks = payload["blocks"]
    assert blocks[0]["text"]["text"] == "🟠 Daily recap · Fri Oct 16"
    assert payload["text"] == "[WARNING] Daily recap · Fri Oct 16 — Fill P&L before fees +$0.76 · 5 open flags"
    assert blocks[1]["text"]["text"] == "*Fill P&L before fees +$0.76*  ·  accounting -$3.94  ·  :warning: mismatch"
    trading = [field["text"] for field in blocks[2]["fields"]]
    assert trading == [
        "*Closed trades*\n1",
        "*Win rate · profit factor*\n0.0% · 0.00",
        "*Fills today*\n7 fills, 4 round trips",
        "*Reject rate*\n1.25%",
        "*Slippage · edge capture*\n8.4 bps · 0.32",
        "*Biggest losers*\nMETA -$122.94, QQQ -$75.18, AMD -$35.53 (+1 more)",
    ]
    assert blocks[3]["text"]["text"] == (
        "*Broker cross-check* (reported only): broker history unavailable (not collected)"
    )
    assert blocks[4]["text"]["text"] == "*Data & broker*"
    flags = blocks[5]["text"]["text"].splitlines()
    assert flags == [
        "*Open flags*",
        "• Go/no-go failed: win rate",
        "• Health degraded: replay live parity gate failed",
        "• Pre-fee P&L mismatch between accounting and fills: -$4.70",
        "• Training gate not ready: training not complete for report date",
        "• Position reconciliation: 2 mismatches, max qty delta 3.000",
    ]
    rendered = _block_text(payload)
    signal_line = next(line for line in rendered.splitlines() if "Signal age:" in line)
    assert signal_line.endswith("Signal age: RL 90m")
    assert "236ba0fe" not in rendered


def test_eod_payload_is_ok_when_nothing_is_flagged() -> None:
    payload = slack_srv._eod_message_payload(
        {
            "report_date": "2026-10-16",
            "go_no_go_gate_passed": True,
            "health_status": "healthy",
            "net_pnl": 12.5,
            "timestamp": "2026-10-16T20:45:00Z",
        }
    )

    assert payload["blocks"][0]["text"]["text"] == "🟢 Daily recap · Fri Oct 16"
    assert "*Open flags*\n• none" in _block_text(payload)


def test_incident_snapshot_tool_returns_message_preview_without_posting(monkeypatch) -> None:
    monkeypatch.setattr(slack_srv, "_collect_runtime_snapshot", lambda _args: dict(_INCIDENT_SNAPSHOT))
    monkeypatch.setattr(
        slack_srv,
        "_post_slack_message",
        lambda *_args, **_kwargs: pytest.fail("snapshot tool must not post"),
    )

    result = slack_srv.tool_runtime_incident_snapshot({})

    preview = result["message_preview"]
    assert preview == slack_srv._incident_message_payload(result["snapshot"], result["triggers"])
    _assert_block_kit_limits(preview)


def test_runtime_report_payload_reads_cached_report_under_runtime_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    (runtime_root / "runtime_performance_report_latest.json").write_text(
        json.dumps({"source": "runtime_root_fixture"}), encoding="utf-8"
    )
    monkeypatch.setenv("AI_TRADING_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.delenv("AI_TRADING_RUNTIME_PERF_REPORT_LATEST_PATH", raising=False)

    def _unexpected_module_run(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("cached runtime report under AI_TRADING_RUNTIME_ROOT was ignored")

    monkeypatch.setattr(slack_srv, "_run_module_json", _unexpected_module_run)

    assert slack_srv._runtime_report_payload() == {"source": "runtime_root_fixture"}
