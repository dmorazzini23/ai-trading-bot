# Research process amendment: December 12, 2026

**Approved by the owner on 2026-12-12; in force once merged to `main`.** The owner approved
this text subject to an independent review, whose fixes are applied here. Until the merge,
`main` still has the old rule files.

**Source:** [the research-process proposal, revision 3](RESEARCH_PROCESS_PROPOSAL_20261212.md),
after an independent review, a re-check and a review of this amendment.

## Owner's decisions, 2026-12-12

| Item | Decision |
| --- | --- |
| D1 stop date, D2 idea card and gates, D3 data qualification, D4 one full-strength test for published ideas, D5 matched benchmark and usability rule, D7 out-of-time check, D9 January 2–September 8, 2026 block (restricted), D10 broker mechanics check, D11 drafting limits | Approved, with the reviewer's edits |
| D6 exploration track | Approved in principle, **not active** |
| D8 scheduled shadow job | Rejected |
| O1 review date, O3 "new models" line, O4 2026 guard sentence | Approved; folded into Edits 1 and 3 |
| O2 portfolio manager mode line | **Not decided. Do not apply.** |
| O5, O6, O7 real-money gate text | **Not approved. Do not apply.** |
| Original ideas while D6 is not active (Edit 2b, Edit 3, `confirmation`) | **Added on review; owner to confirm at merge** |
| D9 ranking universe ("domestic common stocks of the price file, before any price floor") | **Added on review; owner to confirm at merge** |

The 2027-06-30 checkpoint (D1) and the 2% usability hurdle (D5) are in revision 3 as
approved. If the owner meant to approve only the principle of the hurdle, confirm the 2%
figure at merge.

## What this amendment does not change

- `enabled` stays `true`. Scheduled and automatic training stay blocked.
- The holdout, September 9 to December 8, 2026, stays unscored and reserved.
- Consumed budgets stay consumed. No re-runs, no variants of retired hypotheses on the
  same data, nothing re-scored under the new criteria.
- The day-sleeve model is not retrained.
- The real-money gate in the December 9 plan is unchanged.
- **Unregistered searches stay forbidden.** `paused_work` is unchanged and keeps
  `unregistered_search`. D6 is recorded but does nothing until a separate owner decision.
- No scheduled research step is added. Automation keeps running only the three reset
  steps; `tests/tools/test_research_reset.py:31` already pins them exactly.
- `promotion_authority`, `registered_trials`, `withdrawn_trials`, `amendments`, the
  holdout dates, `start_date`, `last_review_*`, `review_record` and `resume_policy` are
  unchanged.
- The November 14 review, the December 9 plan and every campaign contract are not edited.

## Order of application

Apply Edits 1 to 5 in one commit. Edit 3 is given as one before/after block that already
includes O3 and O4, so there is no anchor-order problem.

## Edit 1: `config/research_reset.json`

**1a. `review_date`** (O1). Before: `"review_date": "2026-12-09",`. After:
`"review_date": "2027-12-31",`. This changes the phase that automation metadata and
scorecards report (from `review_due` to `evidence_reset`); it does not change behaviour or
the training block.

**1b. `allowed_work`** (D7, D10). Before:

```json
"allowed_work": ["evidence_reconciliation", "correctness_fixes", "weekly_scorecard", "registered_development_trial", "portfolio_manager_mode_build", "registered_strategy_research"],
```

After:

```json
"allowed_work": ["evidence_reconciliation", "correctness_fixes", "weekly_scorecard", "registered_development_trial", "portfolio_manager_mode_build", "registered_strategy_research", "out_of_time_check", "broker_api_mechanics_check"],
```

Neither entry is standing permission. The out-of-time check scores once per hypothesis and
its downloader change needs the owner's word; each mechanics check needs the owner's
runtime approval.

**1c. `paused_work`:** unchanged.

**1d. New key** `research_process`, after `amendments` and before `promotion_authority`:

```json
"research_process": {
  "record": "docs/RESEARCH_PROCESS_AMENDMENT_20261212.md",
  "proposal": "docs/RESEARCH_PROCESS_PROPOSAL_20261212.md",
  "owner_decision_date": "2026-12-12",
  "decisions": {
    "approved": [
      "D1",
      "D2",
      "D3",
      "D4",
      "D5",
      "D7",
      "D9",
      "D10",
      "D11"
    ],
    "approved_in_principle_not_active": [
      "D6"
    ],
    "rejected": [
      "D8"
    ],
    "optional_items_approved": [
      "O1",
      "O3",
      "O4"
    ],
    "optional_items_not_decided_do_not_apply": [
      "O2"
    ],
    "optional_items_not_approved_do_not_apply": [
      "O5",
      "O6",
      "O7"
    ]
  },
  "programme_stop": {
    "review_by": "2027-12-31",
    "or_after_confirmation_tests": 6,
    "checkpoint_if_no_card_cleared_gate2": {
      "date": "2027-06-30",
      "action": "owner review; nothing automatic"
    },
    "stop_if": "no hypothesis has passed confirmation and its holdout check",
    "calibration_stop": "zero passes when the governing probabilities sum to 2.3 or more",
    "on_stop": "stop stock-level research; cancel the price subscription and delete raw data within 30 days per the licence; the bot stays on paper unchanged"
  },
  "idea_gate": {
    "card_template": "docs/research/IDEA_CARD_TEMPLATE.md",
    "calibration_ledger": "docs/research/CALIBRATION_LEDGER.md",
    "gate1_min_governing_probability": 0.1,
    "gate1_unlocks": "data tools only; exploration only after D6 is switched on",
    "gate2_min_governing_probability": 0.25,
    "reviewer_computes_before_seeing_author": true,
    "governing": "lower_of_author_and_reviewer",
    "decay_keep_before_publication": 0.74,
    "decay_keep_after_publication": 0.42,
    "decay_blend": "weighted_by_scoring_years_on_each_side_of_publication",
    "base_rate_anchor": 0.04,
    "base_rate_basis": "Jeffreys mean for 0 passes in 11 scored campaigns under the pre-amendment criteria",
    "looks_counted": "every look on any card with an overlapping signal",
    "exploration_t_bar": "smallest bar at which the gate formula reaches 0.25, never below 0.75"
  },
  "data_qualification": {
    "register": "docs/research/DATA_QUALIFICATION.md",
    "returns_free": true,
    "thresholds_after_counts_only_look": true,
    "licensed_data_public_record": "existence, dataset version hash, date and the owner's word only",
    "private": [
      "verdict",
      "defect_list",
      "bias_direction_of_each_exclusion"
    ],
    "requalify_on": [
      "new_snapshot",
      "new_date_range",
      "new_schema"
    ],
    "public": [
      "delisting_return_rule: a method, stated in each contract that uses the dataset"
    ]
  },
  "confirmation": {
    "track": "A: published ideas, no exploration on returns, one full-sample test",
    "deciding_lower_quantile": 0.0125,
    "max_predeclared_variants": 3,
    "variant_correction": "holm",
    "max_confirmation_tests_per_calendar_year": 4,
    "optional_designs_if_declared": [
      "pooled_event_study_with_matched_controls",
      "one_combined_score",
      "iwm_hedged_long_book",
      "shrinkage_reported_beside_lower_bound"
    ],
    "after_pass": [
      "existing_holdout_check_on_owner_word",
      "out_of_time_check"
    ],
    "original_ideas_while_d6_not_active": "same path as published ideas: idea card and gates, one pre-registered contract, one full-sample matched test, counted in the yearly limit; no exploration"
  },
  "benchmark": {
    "deciding": "characteristic_matched: size decile x prior 12-month return tercile x sector, re-formed at each rebalance inside the eligible universe",
    "cash_and_spy": "reported_only",
    "segment_cost_source": "public sources on the idea card; large-cap cost tiers may not be carried down",
    "usability_rule": {
      "book": "long book minus beta x IWM",
      "beta": 1,
      "beta_alternative": "estimated on 1998-2004 data only, if declared before registration",
      "cost_tier": "pessimistic, with stated hedge financing and borrow costs",
      "min_mean_net_return_per_year": 0.02,
      "one_sided_lower_bound_quantile": 0.1,
      "lower_bound_must_exceed": 0.0,
      "owner_may_decline_a_pass": true,
      "owner_may_not_trade_a_fail": true
    }
  },
  "exploration": {
    "status": "approved_in_principle_not_active",
    "activation": "separate owner decision after every condition is met",
    "unregistered_search_stays_forbidden_until_activation": true,
    "activation_conditions_met": [
      {
        "condition": "the owner removed the agent account's pager-capable passwordless sudo entries",
        "met_on": "2026-12-12"
      }
    ],
    "activation_conditions_open": [
      "raw licensed files owned by a dedicated account the agent account cannot read; extracts written only by owner-run commands",
      "exploration jobs run in a no-network sandbox that sees only the extract",
      "1998-2004 route limits in force and a private qualification of that portion done",
      "ledger tool refuses unpushed specification hashes; owner's standing permission to push those commits",
      "command-log audit before each confirmation covers raw-data reads and data-API or web price fetches"
    ],
    "tools_need_owner_word": "the extract writer, ledger tool, fixed-schema runner and sandbox are not built; building any of them needs the owner's word",
    "routes": {
      "era_1998_2004": {
        "exploration_outcomes_end": "2004-12-31",
        "confirmation_outcomes_start": "2005-01-01 plus one holding period",
        "min_holding_sessions": 5,
        "no_auction_spread_or_intraday_reliance": true,
        "confirmation_z": 2.24
      },
      "frozen_slice": {
        "share_of_companies": "0.20-0.25",
        "key": "price vendor permanent security id, frozen once",
        "confirmation_threshold": "t_C > rho*t_E + 2.24*sqrt(1-rho^2), rho at least 0.2; else z = 2.5"
      }
    },
    "looks_per_quarter": 20,
    "each_output_cell_is_a_look": true
  },
  "out_of_time": {
    "start": "2026-12-09",
    "min_months": 12,
    "scored_once_on_contract_date": true,
    "no_performance_before_scoring_date": true,
    "holdout_rows": "signal inputs only, in the claimed out-of-time run, after that hypothesis's holdout check; no outcome dated 2026-09-09 to 2026-12-08",
    "log_download_date_and_file_hash": true,
    "scheduled_job": false,
    "pre_holdout_block": {
      "from": "2026-01-02",
      "to": "2026-09-08",
      "only_if": [
        "card declares no 2026-derived inspiration",
        "trades only companies outside the top 500 by 63-session dollar volume at each rebalance, ranked among the domestic common stocks of the price file before any price floor; the earnings trial's $10 floor does not carry over; any further filter is declared in the contract before registration",
        "no SPY or QQQ timing",
        "no AAPL, AMZN or MSFT intraday behaviour"
      ],
      "relaxes_once_code_change_approved": [
        "HOLDOUT_YEAR_START guard in ai_trading/tools/research_feasibility.py, for the out-of-time runner only",
        "the 2026 reservation in the consumed momentum contract's holdout_policy, which itself stays unchanged"
      ],
      "current_state": "the HOLDOUT_YEAR_START guard refuses every 2026 row until that code change is approved"
    },
    "downloader_change_needs_owner_word": true
  },
  "shadow_record": "rejected_by_owner_2026-12-12",
  "broker_api_mechanics_check": {
    "when": "only when a hypothesis needs auction orders",
    "orders": "20-40 paper orders after reading the broker documentation",
    "account": "isolated paper account",
    "label": "broker_api_mechanics_only",
    "may_set_cost_tier": false,
    "requires": "owner's runtime approval for each run"
  },
  "drafting": {
    "working_days_gate2_to_registration_request": 5,
    "max_lines": {
      "rules_sheet": 300,
      "contract": 350,
      "decision_sheet": 150
    },
    "revision_means": "review round",
    "owner_stop_or_continue_after_rounds": [
      5,
      10
    ],
    "close_after_round": 15,
    "withdrawals_per_hypothesis_for_reading_fault": 1,
    "report_only_after_block_counts_as_withdrawal": true
  }
}
```

## Edit 2: `AGENTS.md`

**2a. Header.** Before: `**Last updated:** 2026-11-23`. After: `**Last updated:** 2026-12-12`.

**2b. Section 8, first bullet.**

Before:

```text
- The research reset that began September 8, 2026 no longer pauses new work
  (early review of November 14, 2026:
  `docs/RESEARCH_RESET_REVIEW_20261114.md`). Follow `config/research_reset.json`
  and `docs/RESEARCH_RESET.md`. Allowed: building portfolio manager mode per
  `docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md` (offline, then paper), and
  new strategy research under one pre-registered contract per hypothesis, with
  the sampling-support audit passing before a trial is claimed and the owner's
  word for each claim. Still forbidden: unregistered searches; scheduled or
  automatic training (keep `enabled: true` in the policy file, which is what
  blocks it); retraining the day-sleeve model (its runtime serving was
  removed on November 24, 2026, and the legacy startup model load on
  November 25, 2026); scoring the September 9–December 8 holdout;
  reusing consumed campaign budgets; any change to the real-money gate.
```

After:

```text
- The research reset that began September 8, 2026 no longer pauses new work
  (early review of November 14, 2026:
  `docs/RESEARCH_RESET_REVIEW_20261114.md`). Follow `config/research_reset.json`,
  `docs/RESEARCH_RESET.md` and the research-process amendment
  `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`. Allowed: building portfolio
  manager mode per `docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md` (offline,
  then paper), and new strategy research under one pre-registered contract per
  hypothesis, with an idea card passing Gate 2 before a contract is drafted,
  the sampling-support audit passing before a trial is claimed and the owner's
  word for each claim. Published ideas get one full-sample test against
  characteristic-matched stocks. While the exploration track is not active, an
  original (unpublished) idea follows the same path, with no exploration. At
  most four confirmation tests a calendar year. A passing idea gets its one
  holdout check only on the owner's word, then one out-of-time check at a date
  fixed in its contract; nothing is computed from out-of-time data before that
  date. Stock-level research is reviewed on 2027-12-31 or after six
  confirmation tests, whichever is first.
  Still forbidden: unregistered searches (the exploration track is approved in
  principle but not active); scheduled or automatic training (keep
  `enabled: true` in the policy file, which is what blocks it); scheduled
  research jobs beyond the three reset steps; retraining the day-sleeve model
  (its runtime serving was removed on November 24, 2026, and the legacy
  startup model load on November 25, 2026); scoring the September 9–December 8
  holdout; reusing consumed campaign budgets; any change to the real-money gate.
```

The holdout check and "scoring the holdout" already sat side by side before this
amendment (the December 9 plan allows one consistency check per passing hypothesis). The
prohibition is kept word for word; "only on the owner's word" makes clear the check is
never automatic.

## Edit 3: `docs/RESEARCH_RESET.md` (includes O3 and O4)

Before:

```text
`enabled: true`; this note does not amend any registered contract or review,
and the legacy startup model load is removed in a later step.

Discretionary features, new models, and unregistered parameter searches are paused.
```

After:

```text
`enabled: true`; this note does not amend any registered contract or review,
and the legacy startup model load is removed in a later step.

**Research process (amendment of December 12, 2026).** The
[research-process amendment](RESEARCH_PROCESS_AMENDMENT_20261212.md) sets how
ideas are created and tested; its terms are the `research_process` object in
`config/research_reset.json`. Each idea starts as a one-page card and needs
Gate 2 before a contract is drafted. Published ideas get one full-sample test
against characteristic-matched stocks; while the exploration track is not
active, an original idea follows the same path. Cash and SPY are reported
only; a hedged-book rule fixed in the contract decides whether a pass is worth
trading. A passing idea gets its holdout check only on the owner's word, then
one more check on data after December 8, 2026, at a date fixed in its
contract. The exploration track is approved in principle but not active, so
unregistered searches stay forbidden. No scheduled research step is added.
Stock-level research is reviewed on December 31, 2027 or after six
confirmation tests. The holdout, consumed budgets, the training block and the
real-money gate are unchanged. The research tools refuse every 2026 row for
development (`HOLDOUT_YEAR_START`, since October 18, 2026), which is stricter
than the policy's holdout. The out-of-time runner under D9 may be excepted
only once that code change is approved; until then the guard refuses every
2026 row.

Unregistered parameter searches are paused. New models and discretionary
features need a pre-registered contract (November 14 review).
```

## Edit 4: new files under `docs/research/`

**4a. `docs/research/IDEA_CARD_TEMPLATE.md`** (D2): the card template from section 2 of the
proposal, word for word, under the heading `# Idea card template`, followed by: "Commit
the card before any data look. Never edit it after a data look; a new card is a new idea.
The reviewer computes the pass probability before seeing the author's figure. While the
exploration track is not active, Gate 1 unlocks building data tools only."

**4b. `docs/research/CALIBRATION_LEDGER.md`** (D2, D1):

```text
# Calibration ledger

One row per idea card that reached a gate. Public: no licensed values.

| Card id | Date | Track | Author probability | Reviewer probability | Governing | Gate result | Confirmation result | Holdout check | Out-of-time result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
```

**4c. `docs/research/DATA_QUALIFICATION.md`** (D3):

```text
# Data qualification register

For licensed data this register records only that a qualification record exists.
Verdicts, defect lists and bias notes stay private, outside the repo. The
delisting-return rule is a method and is stated in each contract that uses the data.

| Dataset | Version hash | Date | Owner's word | Public detail |
| --- | --- | --- | --- | --- |
```

## Edit 5: pin test

A new test, `tests/config/test_research_process_policy.py`, reads the checked-in JSON file
directly and pins:
- `enabled is True`;
- `allowed_work` and `paused_work` as exact lists;
- `research_process.decisions` exactly;
- `research_process.out_of_time.scheduled_job is False`;
- `research_process.exploration.unregistered_search_stays_forbidden_until_activation is True`
  and its status `approved_in_principle_not_active`;
- `research_process.shadow_record == "rejected_by_owner_2026-12-12"`;
- that the file named by `research_process.record` exists;
- that `AGENTS.md` still contains "Still forbidden: unregistered searches".

Limit, plainly: no code reads these keys, so the test stops quiet drift in the file. The
real barrier to D6 is that its tools do not exist. Existing tests do not change.

**Later work is not part of this amendment.** Each piece needs the owner's word, its own
tests and validation: the matched-benchmark builder (D5); the out-of-time runner and a
downloader change that allows dates after 2026-12-08 while refusing holdout outcomes
(D7); a `HOLDOUT_YEAR_START` exception for that runner only (D9); the mechanics tool
(D10); and **every D6 tool**: the extract writer, the ledger tool, the fixed-schema runner
and the sandbox.

## Optional items

**Applied (approved by the owner):** O1 (Edit 1a), O3 and O4 (Edit 3).

**O2. Portfolio manager mode still listed as allowed. Not decided. Do not apply.** It was
shelved by the owner on November 24, 2026. Text kept for a later decision:
- In `AGENTS.md` section 8, before: "Allowed: building portfolio manager mode per
  `docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md` (offline, then paper), and new
  strategy research"; after: "Portfolio manager mode is shelved (owner, November 24,
  2026); do not resume it without the owner's word. Allowed: new strategy research".
- In `config/research_reset.json`, remove `"portfolio_manager_mode_build"` from
  `allowed_work`.

**O5–O7. Real-money gate text. Not approved. Do not apply.** Recorded so the gaps stay
visible. `AGENTS.md` section 8 forbids any change to the real-money gate.
- **O5.** Item 1 requires passing "A1", which named the momentum trial's holdout check.
- **O6.** Item 2 falls back to "the contract's 10 bps tier", too low for small caps.
- **O7.** Item 3, "at least even with the exposure-matched SPY benchmark", is ill-defined
  for a hedged book.

## Rollback

Revert the commit that applies these edits. `enabled` stays `true` either way, so the
training block is never at risk. No runtime behaviour depends on the new keys; the only
visible effect is the reported phase, which changes because of O1's `review_date`.

## Approval

- Owner approved this text on 2026-12-12, subject to the independent review, whose fixes
  are applied above.
- Optional items: O1, O3, O4 approved and applied; O2 not decided; O5, O6, O7 not approved.
