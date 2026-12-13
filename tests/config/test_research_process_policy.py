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


def test_usability_rule_default_book_and_thresholds_are_unchanged() -> None:
    rule = _policy()["research_process"]["benchmark"]["usability_rule"]
    assert rule["book"] == "long book minus beta x IWM"
    assert rule["default_book"] == "long_minus_iwm"
    assert rule["beta"] == 1
    assert rule["min_mean_net_return_per_year"] == 0.02
    assert rule["one_sided_lower_bound_quantile"] == 0.1
    assert rule["lower_bound_must_exceed"] == 0.0
    assert rule["owner_may_decline_a_pass"] is True
    assert rule["owner_may_not_trade_a_fail"] is True


def test_long_short_book_is_a_declared_alternative_only() -> None:
    process = _policy()["research_process"]
    alternative = process["benchmark"]["usability_rule"]["long_short_alternative"]
    assert alternative["requires_declaration_on"] == [
        "idea_card",
        "contract_before_registration",
    ]
    assert alternative["thresholds"] == "same as the default book"
    assert "dollar-neutral" in alternative["book"]
    assert "per unit of long-leg notional" in alternative["book"]
    assert "top 1,000" in alternative["short_leg_eligibility"]
    assert "at least $5" in alternative["short_leg_eligibility"]
    assert "both raw and minus beta-hat x IWM" in alternative["residual_iwm_hedge"]
    assert "the lower of each governs" in alternative["residual_iwm_hedge"]
    assert "net of both legs' per-side costs and the borrow fee" in alternative["deciding_test"]
    assert "both legs outside the top 500" in alternative["d9_pre_holdout_block"]
    assert "after 2026-12-08 only" in alternative["d9_pre_holdout_block"]
    assert "never credited as a gain to the short leg" in alternative["delisting_return_rule"]
    assert "both legs" in alternative["maintenance_margin_check"]
    assert alternative["reported_not_deciding"] == [
        "each leg's result separately",
        "the borrow fee at which the book's mean net falls to 2% a year",
    ]
    assert "declared_long_short_book" in process["confirmation"]["optional_designs_if_declared"]
    costs = alternative["pessimistic_costs"]
    assert costs["borrow_fee_floor_per_year_of_short_notional"] == 0.01
    assert costs["short_proceeds_rebate"] == "none credited"
    assert alternative["card_must_state"] == [
        "historical borrow availability is unobservable in the data on hand",
        "shortability must be confirmed on the paper account before any use",
    ]
    assert (REPO_ROOT / alternative["record"]).is_file()
    assert [item["record"] for item in process["amendments"]] == [
        "docs/RESEARCH_PROCESS_AMENDMENT_20261213.md"
    ]


def test_gates_limits_and_exploration_survive_the_long_short_amendment() -> None:
    process = _policy()["research_process"]
    gate = process["idea_gate"]
    assert gate["gate1_min_governing_probability"] == 0.1
    assert gate["gate2_min_governing_probability"] == 0.25
    assert gate["decay_keep_before_publication"] == 0.74
    assert gate["decay_keep_after_publication"] == 0.42
    assert gate["governing"] == "lower_of_author_and_reviewer"
    assert process["confirmation"]["deciding_lower_quantile"] == 0.0125
    assert process["confirmation"]["max_confirmation_tests_per_calendar_year"] == 4
    assert process["exploration"]["status"] == "approved_in_principle_not_active"
    assert "unregistered_search" in _policy()["paused_work"]


def test_exploration_tools_built_do_not_activate_the_lane() -> None:
    exploration = _policy()["research_process"]["exploration"]
    assert exploration["status"] == "approved_in_principle_not_active"
    assert exploration["activation"] == "separate owner decision after every condition is met"
    assert exploration["activation_conditions_open"] == [
        "raw licensed files owned by a dedicated account the agent account cannot read; "
        "extracts written only by owner-run commands",
        "exploration jobs run in a no-network sandbox that sees only the extract",
        "1998-2004 route limits in force and a private qualification of that portion done",
        "ledger tool refuses unpushed specification hashes; owner's standing permission to push those commits",
        "command-log audit before each confirmation covers raw-data reads and data-API or web price fetches",
    ]
    assert [item["condition"] for item in exploration["activation_conditions_met"]] == [
        "the owner removed the agent account's pager-capable passwordless sudo entries"
    ]
    built = exploration["tools_built"]
    assert [item["tool"] for item in built] == ["sandbox wrapper", "audit reader"]
    for item in built:
        assert item["owner_word"] == "2026-12-13"
        assert item["for_condition"] in exploration["activation_conditions_open"]
        assert (REPO_ROOT / item["module"]).is_file()
    wording = exploration["tools_need_owner_word"]
    for missing in ("extract writer", "ledger tool", "fixed-schema runner", "qualification script"):
        assert missing in wording
    assert exploration["looks_per_quarter"] == 20
