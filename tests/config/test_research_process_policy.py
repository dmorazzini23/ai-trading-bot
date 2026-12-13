"""Pin the research-process amendment of 2026-12-12 in the checked-in policy file.

No runtime code reads these keys; the test stops quiet drift, such as reviving the
exploration track (D6) or a scheduled shadow job (D8) without a new owner decision.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = REPO_ROOT / "config" / "research_reset.json"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"


def _policy() -> dict:
    return json.loads(POLICY_PATH.read_text(encoding="utf-8"))


def test_training_block_and_work_lists_are_exact() -> None:
    raw = _policy()
    assert raw["enabled"] is True
    assert raw["allowed_work"] == [
        "evidence_reconciliation",
        "correctness_fixes",
        "weekly_scorecard",
        "registered_development_trial",
        "portfolio_manager_mode_build",
        "registered_strategy_research",
        "out_of_time_check",
        "broker_api_mechanics_check",
    ]
    assert raw["paused_work"] == [
        "unregistered_search",
        "scheduled_training",
        "day_sleeve_retraining",
        "holdout_evaluation",
    ]


def test_research_process_decisions_are_pinned() -> None:
    process = _policy()["research_process"]
    assert process["decisions"] == {
        "approved": ["D1", "D2", "D3", "D4", "D5", "D7", "D9", "D10", "D11"],
        "approved_in_principle_not_active": ["D6"],
        "rejected": ["D8"],
        "optional_items_approved": ["O1", "O3", "O4"],
        "optional_items_decided_not_applied": ["O2"],
        "optional_items_not_approved_do_not_apply": ["O5", "O6", "O7"],
    }
    assert process["out_of_time"]["scheduled_job"] is False
    assert process["shadow_record"] == "rejected_by_owner_2026-12-12"
    exploration = process["exploration"]
    assert exploration["status"] == "approved_in_principle_not_active"
    assert exploration["unregistered_search_stays_forbidden_until_activation"] is True
    assert (REPO_ROOT / process["record"]).is_file()


def test_agents_md_keeps_the_unregistered_search_prohibition() -> None:
    text = " ".join(AGENTS_PATH.read_text(encoding="utf-8").split())
    assert "Still forbidden: unregistered searches" in text
