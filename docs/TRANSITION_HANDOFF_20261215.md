# Transition handoff to Codex · December 13, 2026

**Current state after takeover.** The outgoing session is closed. Codex
verified the private archive and completed the bounded Stage 1 review and
corrections. Only `codex/stage1-final` and `codex/transition-final` are
current publication candidates. The owner has not authorized publication,
merging, installation or activation. Earlier status entries are historical.

Written for an agent with **no access to the earlier Claude conversations**. It points to
authoritative files instead of repeating them.

**Two different things live on this machine; do not confuse them.**
- *The running release:* `/home/aiuser/ai-trading-bot`, detached at `53758590f` (December
  5). Its files are older: it has no `docs/HANDOFF.md` (only an older
  `docs/CODEX_HANDOFF.md`), and its `config/research_reset.json` has no exploration
  section. Its local `AGENTS.md` and Codex files carry the owner's uncommitted
  orchestration setup (section 4.1). Use it for operating the service, not as research
  authority.
- *Research authority:* `origin/main`, verified at `995c5153c` on 2026-12-13. Read it
  without moving any checkout:
  `git show origin/main:AGENTS.md`, `git show origin/main:docs/HANDOFF.md`,
  `git show origin/main:config/research_reset.json`. If `origin/main` has moved, reconcile
  the newer commits first.
- Read this file from `codex/transition-final` until integrated.

**This repository is public.** Anything sensitive is in a private companion file outside
Git, readable by the agent account only. Its path is in a local, untracked pointer note
in the running checkout: `.claude/TRANSITION_POINTER.md`. Neither handoff file contains
credentials or secret values.

**Labels used below.**
- **[V]** verified by command or by reading the file on 2026-12-13.
- **[H]** historical observation: recorded in the repository or seen earlier, not
  re-verified for this handoff.
- **[A]** assumption: believed, not demonstrated.
- **[R]** recommendation from the outgoing agent. The owner decides.

**What an agent may not do without the owner's explicit word** (unchanged; `AGENTS.md`
section 8 and `config/research_reset.json` govern): merge, deploy, restart the service to
test something, register or claim a trial, withdraw a trial, write an idea-card slate,
change a gate input, build an exploration tool, download vendor data, call the broker,
change a system setting, touch the holdout, change the real-money gate.

---

## 1. State in one page

| Area | State | Label |
| --- | --- | --- |
| Running bot | `ai-trading.service` active since 2026-12-13 04:23 UTC, paper account, checkout `/home/aiuser/ai-trading-bot` detached at `53758590f`, mode `paper_rule_sampling`; health endpoint answers on port 9001 | [V] |
| `main` | `995c5153c` (pull request 3176). No open pull requests. Nothing merged since December 5 changes the running bot; no redeploy is pending | [V] |
| Research | Eight campaigns registered under the reset's contracts (`registered_trials`), each scored once, budgets consumed, none passed. The base-rate figure "0 passes in 11 scored campaigns" in the December 12 proposal counts eleven historical scored campaigns, a different and larger set (its Appendix B says which). Eleven idea cards, all rejected at Gate 1 (forecasts, not test results). Nothing registered, drafted or in progress | [V] |
| Exploration lane (Track B) | Approved in principle, **inactive**. Stage 1 is committed locally at `75f700b99`. Stage 2 has not started. | [V] |
| Open proposals | Gate 1 clarification (revision 3) and discovery-timeline assessment (revision 2): local branches, **not adopted** | [V] |
| Holdout (2026-09-09 to 2026-12-08) | Never read, never scored | [H] |
| Real money | None. Paper only. The real-money gate is unchanged | [H] |

The honest summary of the research position: after the eight registered campaigns (and
the eleven historical scored campaigns the base rate is built on) there is **no
strategy with a demonstrated edge after costs under the conditions tested**. The eleven
idea cards add no test evidence: a Gate 1 rejection is a forecast that a test would
probably fail, not a failed test. Track A (card, gates, contract, one test) remains open
to published and original ideas alike; nothing has cleared its gates. The exploration lane
(Track B), if ever activated, has an expected time to a first statistical discovery of
roughly three to eight years on its own assumptions.

---

## 2. Decision history: why things are the way they are

Authoritative records are named; this section preserves the reasoning and the rejected
alternatives that are not obvious from them.

### 2.1 Architecture and operations

| Decision | Reasoning | Rejected alternative | Record |
| --- | --- | --- | --- |
| Remove legacy and unreachable code in small deployed batches (November 16-30) | Each batch could be validated against the running paper service and rolled back alone | One large rewrite | `docs/HANDOFF.md` November sections [H] |
| No shims, no blanket `except Exception`, config only through `ai_trading.config.management` | Past failures hid behind compatibility layers and swallowed errors; the owner prefers listed exception types and a loud failure, even in supervisor loops | Defensive catch-alls | `AGENTS.md` sections 1, 8 [V] |
| Deploys are gated by a release specification holding the tested commit and a configuration hash | A deploy on 2026-11-11 failed five starts in market hours because a configuration entry was removed and the hash no longer matched; the service was down about seven minutes | Restart and see | `docs/DEPLOYING.md`; private file section 3 [H] |
| Day-sleeve model retired from serving (November 24-25) | No demonstrated edge; the model load and serving path were removed rather than left dormant | Keep serving a model with no evidence | `docs/RESEARCH_RESET.md` [H] |
| The bot keeps running in `paper_rule_sampling` | It produces paper execution evidence (fills, costs) without claiming a strategy | Stop the service | `docs/HANDOFF.md` December 1-5 [H] |
| Branch protection requires `ci`, `Analyze (python)`, `actionlint`, branch up to date | Earlier required names matched no real check, so every merge needed an override | Administrator overrides | `docs/HANDOFF.md` December 13 [H] |
| Agent account lost general administrator rights (2026-12-12/13) | A condition of the exploration lane: the agent must not be able to read raw licensed data or the audit log | Trust by convention | section 5 [V] |

### 2.2 Research method

| Decision | Reasoning | Rejected alternative | Record |
| --- | --- | --- | --- |
| Research reset from 2026-09-08; holdout reserved | Earlier results could not be trusted after repeated tuning on the same data | Keep iterating | `docs/RESEARCH_RESET.md` [H] |
| One pre-registered contract per hypothesis, one claim, budgets never reused | Stops re-running a hypothesis until it passes | Re-tune from results | `config/research_reset.json`, amendments [V] |
| Idea card and two gates before any contract (amendment of 2026-12-12) | Eight campaigns in a row failed; the gate asks for the chance of passing before spending a test | Keep registering directly | `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`, proposal of the same date [V] |
| Characteristic-matched benchmark, usability rule (2% a year net, lower bound above zero) | Loosens the earlier criteria in one respect and adds a tradability test | Raw return against cash or SPY | same [V] |
| Long-short book allowed if declared (2026-12-13) | Much of the published anomaly return sits on the short side; shorting permitted since 2026-12-07 | Long book only | `docs/RESEARCH_PROCESS_AMENDMENT_20261213.md` [V] |
| At most four confirmation tests a year. Formal review on 2027-12-31 or after six confirmation tests, whichever is first. Owner review on 2027-06-30 if no card has cleared Gate 2 (nothing automatic). Stop conditions in `research_process.programme_stop`: no hypothesis has passed confirmation and its holdout check; or zero passes when the governing probabilities sum to 2.3 or more | Bounds false passes and forces a stop decision | Open-ended programme | `config/research_reset.json` [V] |
| Exploration lane approved in principle only | It is where data-mining lives; it needs operating-system separation first | Allow exploration by convention | proposal of 2026-12-12, D6 [V] |
| No passive index products as "the strategy" | The owner's purpose is predictive, stock-selecting, data-driven trading at any holding period | Buy-and-hold proposals | owner instruction [H] |

### 2.3 Unresolved assumptions that later work rests on

- **[A]** Yearly noise of a hedged book is 7-11%. An assumption in the December 12
  proposal, never measured.
- **[A]** The base rate that an idea hides a real effect is about 4% (0 passes in 11
  historical scored campaigns under older criteria; not the same count as the eight in
  `registered_trials`). Every probability on every card scales with it.
- **[A]** Publication decay keeps 0.74 of an effect before publication and 0.42 after.
- **[A]** An effect has the same size in 1998-2004 as later (exploration era route).
- **[A]** Paper fills represent real execution costs. Borrow cost and availability are not
  observable in any data on hand.
- **[A]** The audit reader's log parsing matches this host's real audit output. It has only
  ever been run on hand-written fixtures.

---

## 3. Research inventory

Authority: `config/research_reset.json` (`registered_trials`, `withdrawn_trials`,
`amendments`, `research_process`), `docs/RESEARCH_RESET.md`, and one
`docs/RESEARCH_RESET_AMENDMENT_*.md` per campaign. Contracts are `config/*_campaign.json`.

### 3.1 Registered campaigns: budgets consumed [V list; outcomes H, confirm each in its amendment record]

| Campaign id | Outcome |
| --- | --- |
| `day_sleeve_horizon_trial_20261018` | Ledger status `inconclusive_budget_consumed` (`docs/RESEARCH_RESET_REVIEW_20261114.md`); the hypothesis was retired |
| `cross_sectional_momentum_trial_20261018` | Retired |
| `volatility_target_core_trial_20261025` | Retired |
| `swing_reversal_trial_20261115` | Retired |
| `intraday_momentum_trial_20261115` | Retired |
| `opening_range_trial_20261118` | Retired |
| `weak_close_trial_20261120` | Retired |
| `earnings_announcement_trial_20261207` | Retired 2026-12-07; disposition in `docs/HANDOFF.md` on `main`, December 7 section |

Withdrawn before any claim (no budget consumed, superseded): `opening_range_trial_20261117`,
`earnings_announcement_trial_20261206`.

**Never** re-run, re-tune or re-register any of these from its result.

### 3.2 Ledgers (git-ignored; deleting them destroys the record of consumed budgets) [H]

- The git worktree that has branch `claude/research-candidates` checked out (find it with
  `git worktree list`; its exact location is in the private file): its git-ignored
  `artifacts/` folder holds the campaigns through November. **Never remove, read or write
  that worktree.** It is an ordinary git worktree whatever its folder is called.
- `/home/aiuser/ai-trading-maintenance-main/artifacts/`: both earnings campaigns. Never
  delete that folder.
- Read-only copies with checksums exist outside the repository (path in the private file).
- Idea-card gate results: `docs/research/CALIBRATION_LEDGER.md` (public, eleven rows).

### 3.3 Shelved, dropped or closed before registration (no budget consumed) [H]

| Idea | State | Where | Legitimate reconsideration |
| --- | --- | --- | --- |
| Overnight-return persistence | Closed as not testable at auction prices with this source | local branch `claude/overnight-persistence-draft` | Only as a different hypothesis on consolidated open and close prices, with its own card |
| Dividend-month premium | Dropped by the owner before registration | local branch `claude/dividend-month-draft` | New card through the gates |
| Insider first reaction | Shelved by the owner 2026-12-09 | local branch `claude/insider-first-reaction-draft` | New card; its feasibility counts are in the draft |
| Post-earnings drift in smaller stocks | Drafted, not registered | local branch `claude/post-earnings-drift-draft` | New card |
| Eleven idea cards (`IC-20261213-01` to `-11`) | Failed Gate 1 | `docs/research/cards/` | Not re-scored; a changed idea is a new card |
| Seven externally proposed ideas (insider conviction after forced selling, supply-chain propagation, panic relative strength, liquidation recovery, earnings attention overload, failed breakdown, volatility compression) | Discussed, **not carded** | this file only | Each would need a card; the published ones face the same gate |

### 3.4 Proposed and outstanding

- **Gate 1 clarification, revision 3** (not adopted): section 4, item B.
- **Discovery-timeline assessment, revision 2** (not adopted): section 4, item C.
- **Synthetic-only study** (specified inside both proposals; not built, not run).
- **Possible future research question only:** ranking ideas that cleared the exploration
  bar by a rule declared in advance. Recorded by the owner on 2026-12-13; not proposed.
- **Tools named as later work in the December 12 amendment, none built, each needing the
  owner's word:** the matched-benchmark builder; the out-of-time runner with a downloader
  change that allows dates after 2026-12-08 while refusing holdout outcomes; a narrowly
  scoped date-guard exception for that runner only; the broker mechanics tool; and the
  remaining exploration tools (extract writer, ledger tool, fixed-schema runner,
  qualification script).
- **Portfolio manager mode:** allowed work; local branch `claude/portfolio-manager-mode`
  (November 24), proposal `docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md`. Not active.

### 3.5 Data restrictions (details and paths in the private file) [H]

- Licensed price vendor: personal-use licence. Never commit or share raw data or anything
  that could rebuild it; no statements about its quality in the repository; no downloads
  without the owner's word; nothing dated after 2025-12-31.
- Short-interest and Reg SHO data from the regulator: no downloads until the owner reports
  written permission (request sent 2026-12-10).
- SEC data: a contact string is required for downloads; it is stored outside the repository
  and must never be printed or copied.
- Broker market data: calls only outside market hours and only with the owner's word.
- Development data ends 2025-12-31. Holdout 2026-09-09 to 2026-12-08 stays unread and
  unscored. Separately, the rules allow **one** consistency check on the holdout per
  hypothesis that has passed confirmation, only on the owner's explicit word. No
  hypothesis has passed, so no access is due. If any wording about the holdout seems
  ambiguous, resolve it with the owner before any access.
- No returns or outcome statistics may be computed from prices before a trial is claimed.
- Public documents must not contain issuer identifiers, tickers from licensed files,
  account sizes or data-spend figures.

---

## 4. Repository reconciliation

### 4.1 Checkouts and worktrees [V]

| Path | Branch / commit | Purpose | Uncommitted |
| --- | --- | --- | --- |
| `/home/aiuser/ai-trading-bot` | detached `53758590f` | **The running service's code.** Do not check out another commit here except as a deploy | **yes, the owner's local Codex orchestration setup: 4 tracked files modified (`.codex/config.toml`, `AGENTS.md`, `docs/CODEX_EFFICIENCY.md`, `scripts/codex_task.sh`) and untracked `.codex/agents/`, `scripts/codex_rate_limits.py`, `tests/scripts/test_codex_rate_limits.py`. Preserve them. Never stage, commit, reset, clean or stash them, and keep them out of the stage 1 and handoff commits** [V] |
| `/home/aiuser/ai-trading-maintenance-main` | `main` at `05cf13d67`, 38 commits behind `origin/main` | Holds the earnings ledgers under `artifacts/` | fast-forward only when needed |
| (the worktree of branch `claude/research-candidates`; locate with `git worktree list`) | `claude/research-candidates` `4ac97379e` | Holds campaign ledgers. Never touch | not inspected, by rule |
| `.claude/worktrees/exploration-stage1` | `claude/exploration-stage1` at `1435622a1` (three local commits) | Item A, recovery copy. **Never push: its history contains local paths** | none |
| `.claude/worktrees/publish-stage1` | `publish/exploration-stage1` at `d14b9f7e7` | Superseded review snapshot. Keep local. | none |
| `.claude/worktrees/gate1-proposal` | `claude/gate1-clarification-proposal` | Item B | none; commits local only |
| `.claude/worktrees/timeline-assessment` | `claude/discovery-timeline-assessment` | Item C | none; commits local only |
| `.claude/worktrees/transition-handoff` | `claude/transition-handoff` | This file, recovery copy. **Never push: early commits contain private paths** | see the status note at the end |
| `.claude/worktrees/publish-handoff` | `publish/transition-handoff` | Superseded handoff snapshot. Keep local. | none |
| Locate with `git worktree list` | `codex/stage1-final` at `75f700b99` | Current Stage 1 candidate | none |
| Locate with `git worktree list` | `codex/transition-final` | Current transition handoff | none |

Local-only record branches (not pushed, keep): `claude/dividend-month-draft`,
`claude/overnight-persistence-draft`, `claude/insider-first-reaction-draft`,
`claude/post-earnings-drift-draft`, `claude/portfolio-manager-mode`,
`claude/passive-limit-fix-urgent-exit`, `codex/fix-actions-20260917`. Remote branches
seen on 2026-12-13: `main`, `claude/research-candidates`, `gh-pages`.

Worktrees share one virtual environment (`/home/aiuser/ai-trading-bot/venv`), which is an
editable install of the running checkout. **Trap [H]:** in a worktree, a module that was
deleted there still imports from the running checkout, so tests for deletions pass
falsely. The private file, section 3, has the workaround.

### 4.2 Unpublished work

**A. Exploration stage 1: sandbox wrapper and audit reader** (built on the owner's word of
2026-12-13; lane still inactive).
- New work goes on the publication branch `codex/stage1-final` (or a fresh
  branch cut from it), never on the local recovery branch.
- Files: `ai_trading/tools/exploration_sandbox.py`, `ai_trading/tools/exploration_audit.py`,
  the shared settings loader `ai_trading/tools/exploration_settings.py`, their three test
  files under `tests/tools/` (sandbox, audit, settings),
  `docs/research/exploration_settings.example.json` (synthetic values),
  `docs/research/EXPLORATION_SANDBOX_AND_AUDIT.md`, and
  small edits to `config/research_reset.json` (two descriptive fields only),
  `tests/config/test_research_process_policy.py`, `docs/HANDOFF.md`, `docs/RESEARCH_RESET.md`.
- Evidence: test counts quoted during the review rounds (for example 277 passing on
  2026-12-13) describe the code **as it stood then** and certify nothing about later
  edits. The work is closed only when all of these exist for one named commit: the four
  test files passing, the validation script passing, the finding map complete, and an
  independent verification of the last corrections. See the status note at the end.
  Constant across every round [V]: the policy file differs from `main` only by
  `tools_built` added and `tools_need_owner_word` reworded; `enabled` true; exploration
  status `approved_in_principle_not_active`.
- Review history: four independent review rounds, each "fix first"; a second external
  review added six findings. A review round does not by itself clear the work.
- The document inside the worktree carries the finding-to-fix-to-test map, the
  fail-closed table, and the residual risks. Read it before trusting either tool.
- **Trusted-execution requirement:** the audit reader's result counts only when the
  owner runs it with the administrator account on the owner's own export, with no
  allowlist or a root-owned one. **Binding rule: anything the agent account produces is
  advisory, whatever the tool printed.** The tool tries to refuse to report "may proceed"
  for an agent-run, but that is a convenience, not a guarantee (the fourth review found
  a way around it). The sandbox contains the job, not the agent account: anything the
  agent account can edit can defeat both tools.
- Outstanding: the owner’s word
  to push and open a pull request, then the merge word. Owner questions are in section 8.

**B. Gate 1 clarification proposal, revision 3.**
`docs/RESEARCH_PROCESS_GATE1_CLARIFICATION_PROPOSAL_20261213.md` on its branch. Proposal
only. Reviewed three times by an independent blind reviewer; the last check found one
contradiction in the overlap rule, which was corrected and **not re-reviewed**. Its
section 8 lists seventeen substantive elements needing the owner's approval; it says
adoption should wait for the synthetic study.
- **Unfinished: known open defects, listed at the top of the document and not yet fixed
  in its text.** Found by an external review on 2026-12-13 and confirmed by the outgoing
  agent's arithmetic [V]:
  1. *Gate 2 can be unattainable.* With six effective degrees of freedom, raising the
     exploration bar cannot raise the conditional chance without limit. At a prior of
     0.05 and a moderate effect the limit is 22.75% with four charged looks and 19.58%
     with five, both below 0.25; at a prior of 0.04 three looks already fail. The proposal
     needs a stated outcome for "no finite qualifying bar", fixed on the card before any
     exploration look is spent.
  2. *Calibration* must distinguish exact agreement under a fully matched model from
     deliberately conservative figures under correlated specifications.
  3. *Wording:* which of the central and pessimistic figures governs; confirmation power
     depends on the contract's estimator; a statistical pass is not a genuine discovery.
- **Do not adopt this proposal as it stands.** The next step is a revision 4 that fixes
  these three, then the synthetic study. No further review cycle was started.

**C. Discovery-timeline assessment, revision 2.**
`docs/RESEARCH_DISCOVERY_TIMELINE_ASSESSMENT_20261213.md` on its branch. Assessment only.
Its arithmetic and four-test-limit model were independently reproduced; rounding slips
were fixed afterwards. After an external review it now judges every threshold on
unrounded figures, states the exact false-pass baselines (0.01178 and 0.00816), and
records one hypothetical sensitivity result (testing the strongest clearing ideas first:
about 1.18 genuine and 0.031 false passes a year in one scenario, above both false-pass
baselines). That sensitivity is **not** a proposal. The last edits were not re-reviewed.

### 4.3 Recommended integration order [R]

1. This handoff (documents only).
2. Item A as one pull request following the `AGENTS.md`
   section 5 format. It changes no runtime path of the bot.
3. Items B and C as documents-only pull requests marked "proposal, not adopted", or left
   on their branches until the owner decides. They must not be merged in a way that reads
   as adoption.

Reconcile the next branch with updated main and rerun checks after any
merge. The targeted validation passed. Full repository validation remains
outstanding.

---

## 5. Infrastructure

Authority for operations: `docs/OPERATIONS.md`, `docs/DEPLOYING.md`, `DEPLOYING.md`,
`AGENTS.md` section 7. Secrets are **not** documented here or in the private file; the
private file says where they are kept.

### 5.1 Services and scheduled jobs [V list; purposes from unit descriptions]

System units, run as the agent account, all independent of any AI subscription:

| Unit | Purpose |
| --- | --- |
| `ai-trading.service` | The bot. API and health on port 9001 |
| `ai-trading-connectors.timer` | Incident dispatch to the team chat (about every minute) |
| `ai-trading-host-heartbeat.timer` | Host liveness to cloud monitoring |
| `ai-trading-runtime-prune.timer` | Prunes runtime record files |
| `ai-trading-runtime-backup-sync.timer` | Recovery snapshot and archive sync to cloud storage (daily) |
| `ai-trading-replay-governance.timer` | Refreshes the replay governance artifact (daily) |
| `ai-trading-research-daily/weekly/monthly/weekend-*.timer` | Research automation, limited by `config/research_reset.json` to the three reset steps while `enabled` is true. **Keep `enabled: true`:** it is what blocks scheduled training |
| `ai-trading-systemd-failure-alert@…` | Alert on unit failure |

User units: `ai-trading-slack-report-preflight.timer`, `ai-trading-slack-report-close-recap.timer`
(weekday reports), and `ai-trading-evidence-verification.timer` (last ran 2026-09-08; no
next run scheduled [V]).

No crontab for the agent account [V]. No Claude-side scheduled task exists [V].

### 5.2 External dependencies [H]

Broker (paper account) for trading and market data; a cloud secrets store for the broker
keys, read into memory at start; cloud monitoring and storage; team-chat webhooks;
GitHub (repository, checks, branch protection); the licensed price vendor; SEC public
data. Names of settings that hold secrets contain KEY, SECRET, TOKEN, PASSWORD, WEBHOOK
or URL: never print their values.

### 5.3 System-level changes made by the owner on 2026-12-12/13 [H; partly V]

- The agent account can use administrator rights only for service control of the bot
  (restart, start, stop, status, show). It reads the service journal without them. [V]
- A dedicated data account and two folders exist for the exploration lane: one for raw
  licensed data (not readable by the agent account [V]) and one for extracts (readable).
  Both are empty; **the licensed files have not been moved** (that waits for the extract
  writer, which is not built).
- A system audit service runs with three rules covering raw-data reads, program starts and
  network connections by the agent account. The agent account cannot read its log.
- The host was rebooted on 2026-12-13 onto a newer kernel; the bot restarted by itself.
- Exact names and steps are in the private file, section 2.

### 5.4 Operating procedures and rollback [H]

- Validate after changes: `bash scripts/agent_validate_changed.sh` (it sees only
  uncommitted changes); `--docs-only` for documents; `--market-hours` while the exchange
  is open, when the broad test suite must not run. Use the exchange calendar: regular
  hours are 14:30-21:00 UTC in winter and 13:30-20:00 UTC in summer, with holidays and
  early closes.
- Deploy: follow `docs/DEPLOYING.md`; market closed and positions flat; the release
  specification must carry the tested commit and the configuration hash; then a health
  check on port 9001 and the journal. Rollback is a deploy of the previous commit recorded
  in `docs/HANDOFF.md`.
- Never run repository commands with administrator rights (root-owned files break later
  work).
- Every command that imports runtime code outside the service sets `AI_TRADING_DATA_DIR`
  to a temporary directory.
- Rollback of the system changes in 5.3 is the owner's, with the administrator account.

---

## 6. What depends on Claude, and what to use instead

Nothing that runs the bot, its timers, alerts, backups or reports depends on Claude [V].
What does:

| Dependency | What stops or is lost | Continuity plan |
| --- | --- | --- |
| Session transcripts and memory notes | Detailed decision history | Final private archive verified after the session ended. Keep the originals and the archive local. |
| Independent blind review by a second agent (used for every idea card, both proposals and the stage 1 code) | The practice that caught most defects this month | A second, separate Codex session or sub-agent that receives the material without the author's conclusions; keep "author and reviewer both compute, the stricter governs" |
| The "orchestrator" working style (builder agent, then verification by the lead, then an independent reviewer, then the owner's word) | Process only | Same sequence in Codex; `AGENTS.md` section 2 says one agent by default and delegation only when justified |
| Web research reports under `.claude/research/` in the running checkout (git-ignored) | Two reports on what makes small-scale systematic trading profitable and on short-horizon candidates | Included in the private archive of 2026-12-13 |
| Worktrees under `.claude/worktrees/` | Nothing: they are ordinary git worktrees and keep working. The folder name is cosmetic | Leave in place; do not "clean up" the folder |
| Claude connectors to mail and team chat on the owner's account | Any drafting or sending done through them | The bot's own chat reports are system timers and are unaffected |
| Commit and pull-request attribution lines naming Claude | Cosmetic | Codex's own attribution |
| Private working files outside the repository | Nothing: plain files | Keep; see the private file |

`AGENTS.md` already tells Codex-style agents to use `apply_patch`; the outgoing agent did
not have that tool and used ordinary file edits.

---

## 7. Independent strategic assessment (outgoing agent's candid view) [R throughout]

This is opinion about research method and engineering priorities. It is not investment
advice, and nothing here promises a return.

### 7.1 The five biggest remaining weaknesses

1. **There is no edge, and the method cannot manufacture one.** The eight registered
   campaigns found none under the conditions tested, and eleven card forecasts point the same way:
   in liquid stocks, with the data on hand and honest costs, the published effects look
   too small. Process quality is no longer the
   constraint; the supply of real effects is.
2. **Everything rests on unmeasured inputs.** The 4% base rate, the 7-11% noise, the decay
   factors and "same effect in 1998-2004" are assumptions. A 20% error in any of them
   moves the timeline by years.
3. **The gate ceiling was not understood when it was adopted.** With a prior near the base
   rate, Gate 1 cannot be passed on the ordinary path whatever the effect size. That was
   found after two slates had been written against it.
4. **Isolation depends on the owner's own hands.** The sandbox and audit reader contain a
   job, not the agent account. Evidence counts only if the owner exports the log and runs
   the reader. That is a recurring manual duty the owner has not yet performed once, and
   the reader has never seen a real log from this host.
5. **Governance has grown faster than results.** This month produced amendments,
   proposals, reviews of proposals and tools for a lane that is not active, and no new
   evidence about markets.

### 7.2 Overlooked opportunities

- **The paper execution record.** The bot has been collecting real paper fills and costs
  since December 1. That is the one data set here that nobody else has, and it bears
  directly on the cost assumptions that sink most cards. It has not been analysed as a
  research asset.
- **Measuring noise before arguing about it.** A second-moment-only look at the
  exploration era (no means, no outcomes) would replace the largest assumption with a
  measurement. It needs the owner's permission and is cheap.
- **Text and filings as inputs, beyond what was carded.** Two of the eleven cards already
  used filings (card 03, similarity of periodic-filing text; card 05, filing timing) and
  were rejected at Gate 1 like the rest, so this is not untouched ground. SEC data is free
  and partly parsed (`ai_trading/tools/sec_fundamentals.py`, `earnings_calendar.py`).
- **The synthetic study.** A day or two of work with no data that would settle whether
  the look-counting and estimator rules work at all.

### 7.3 Development effort I think was or would be unnecessary

- Further rounds of proposal-polishing before the synthetic study exists.
- Building the remaining four exploration tools and moving the licensed data (Stage 2)
  before the owner has decided that a multi-year horizon is acceptable.
- Any work on raising throughput beyond 20 ideas a year. Writing even 20 genuinely
  distinct, mechanism-backed original ideas a year is doubtful.
- More slates of published anomalies under the current gates. They will fail the same way.

### 7.4 Strongest disagreements with the second model consulted (Astra)

- **"Stronger hypotheses" cannot be banked in advance.** Assuming a higher share of real
  ideas without evidence does not shorten the timeline; it weakens the protections (ideas
  that clear the bar pass 18% of the time instead of 25%, and up to 29% of passes are
  false, in the worked cases).
- **Statistical efficiency is a one-off correction, not a multiplier.** A better estimator
  removes a small-sample penalty (about 4.2 to 3.0 years) and then stops.
- **Noise reduction and "larger standardized effect" are the same lever**, and were being
  counted twice.
- **Improving the discovery process is not obviously more valuable than stopping.** Each
  rule change made after a failure is itself a search.
- Where Astra was right and I was wrong: the exact treatment of the four-test limit (my
  first figures were too high), and the Gate 1 ceiling, which Astra spotted first.

### 7.5 Recommended priorities

1. Owner decision on the horizon: is three to eight years to a first statistical
   discovery, with a real chance of none, acceptable? Everything else follows from that.
2. If yes: synthetic study first; then decide the Gate 1 proposal; then Stage 2.
3. Merge stage 1 after its last review so the work is not stranded in a worktree.
4. Have the owner run the audit reader once on a real export, to learn whether it works on
   this host at all.
5. Look at the paper execution record as evidence about costs.

### 7.6 When I would reconsider or stop

- **Reconsider the direction** if a measured noise figure is well above 11% a year, if
  paper execution costs come out materially above the pessimistic tier, or if the
  synthetic study shows the look-counting cannot be made calibrated.
- **My advice, not a rule:** stop stock-level strategy research at the 2027-06-30 owner
  review if no idea has cleared Gate 2 and no measurement has improved the inputs; or
  earlier if the owner is not willing to do the recurring manual steps the exploration
  lane requires. The rules themselves stop nothing on that date. The formal review
  (2027-12-31 or six confirmation tests) and both stop conditions in
  `research_process.programme_stop` stand as written.
- **Do not stop the bot** for these reasons: it is a paper service and an evidence source.
- **Never** treat stopping research as a reason to loosen the real-money gate.

---

## 8. Transition readiness

### 8.1 Startup checklist for Codex

1. Read, without moving any checkout: `git show origin/main:AGENTS.md`,
   `git show origin/main:docs/HANDOFF.md | head -100`, this file on its branch, then the
   private file. The running checkout's own copies are older (see the top of this file).
2. Confirm the service: `systemctl show ai-trading.service -p ActiveState`,
   `curl -sS http://127.0.0.1:9001/healthz`, and the journal without administrator rights.
3. `git fetch`; confirm `origin/main` (expected `995c5153c` unless something was merged)
   and that the running checkout is still detached at `53758590f`. Do not move it, and
   do not touch its uncommitted Codex files (section 4.1).
4. Confirm the eleven checkouts in section 4.1 with `git worktree list`. Preserve them.
5. `git show origin/main:config/research_reset.json`: confirm `enabled` is `true` and
   `research_process.exploration.status` is `approved_in_principle_not_active`. (The
   running checkout's copy predates that field.)
6. In the worktree of branch `codex/stage1-final` (the branch to publish; the
   `claude/exploration-stage1` branch is a local recovery copy only), run its four test
   files with `AI_TRADING_DATA_DIR` set to a temporary directory:
   `tests/tools/test_exploration_sandbox.py`, `tests/tools/test_exploration_audit.py`,
   `tests/tools/test_exploration_settings.py`, `tests/config/test_research_process_policy.py`.
   Read `docs/research/EXPLORATION_SANDBOX_AND_AUDIT.md` there. Both tools refuse on this
   host until a settings file is installed, which needs the owner's approval.
7. Read both proposal documents on their branches. Treat them as not adopted. New work
   on this handoff goes on `codex/transition-final`.
8. Verify the claims marked [V] in this file independently; treat [H] as leads.
9. Ask the owner which item in 8.2 to take first. Start nothing on your own initiative.

### 8.2 Outstanding owner decisions

| # | Decision | Notes |
| --- | --- | --- |
| 1 | Publish Stage 1 and the handoff | Owner approval for publication and separate approval for each merge are outstanding. |
| 1a | Install the exploration settings file | The fixed location is approved. Installation requires separate authorization. |
| 2 | Stage 1 settings | Confirm job locations, trusted administrator IDs, network policy and coverage gap before installation. |
| 3 | Gate 1 proposal: adopt, amend or reject | Not adoptable as it stands (open defects, section 4.2 B). Then: seventeen listed elements, including one relaxation of Gate 2, a choice between two overlap rules, and what happens when no finite bar qualifies |
| 4 | Build and run the synthetic study | Specified in both proposals; no data |
| 5 | Stage 2 (extract writer, data move, runner, ledger tool, qualification) and later activation | Each build, the data move, a standing push permission and activation are separate approvals |
| 6 | The planning horizon | Section 7.5 |
| 7 | A second-moment-only measurement of noise | New permission; not requested yet |
| 8 | Vendor corporate-actions table download | One-row access test passed 2026-12-13; nothing saved |
| 9 | Regulator data | Waiting for the regulator's reply to the owner |
| 10 | What to do with the proposal branches | Merge as "not adopted" documents, or keep local |
| 11 | Archiving the Claude transcripts and research reports | Section 6 |

### 8.3 Known blockers

- Track A remains open (card, Gate 1, Gate 2 before a contract is drafted, support
  audit and the owner's word before a claim), for published ideas and for original ideas
  without exploration. Nothing has cleared Gate 1. Adopting the Gate 1 proposal would not
  qualify any existing card.
- The exploration lane cannot activate: four tools unbuilt, data not moved, qualification
  of the 1998-2004 portion not done, standing push permission not given.
- The audit reader is unverified on real logs.
- A known conflict in wording between `AGENTS.md` and the December 9 review plan about the
  holdout was left in place on purpose; the stricter reading (holdout unread) governs.
- The real-money gate's "exposure-matched SPY" item fits a long-short book poorly. Left
  unchanged; changing it is forbidden without the owner.

### 8.4 Where the evidence is

| Evidence | Location |
| --- | --- |
| Policy in force | `config/research_reset.json`; `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`, `…_20261213.md`; `tests/config/test_research_process_policy.py` |
| Campaign results | `docs/RESEARCH_RESET_AMENDMENT_*.md`; ledgers per section 3.2 |
| Idea cards and gate figures | `docs/research/cards/`, `docs/research/CALIBRATION_LEDGER.md` |
| Stage 1 code, tests, finding map, residual risks | `codex/stage1-final` |
| Stage 1 independent review notes and probes | private file, section 4 |
| Gate 1 proposal and its reviews | branch `claude/gate1-clarification-proposal`; review notes: private file, section 4 |
| Timeline assessment and its arithmetic | branch `claude/discovery-timeline-assessment`; scripts: private file, section 4 |
| Card authors' and reviewers' private figures | private file, section 4 |
| Deploy history | `docs/HANDOFF.md`, newest first; older in `docs/archive/` |
| Earlier Claude conversations | private file, section 4 |

---

## Current status after the transfer

- Stage 1 commit `75f700b99` supersedes `d14b9f7e7`. Independent review of
  the older commit identified three evidence issues. Codex corrected the
  handling of empty audit fields, incomplete failed-start evidence and
  terminal JSON types. Review also led to checks of the original directory
  and log identities. The reviewer confirmed that correction.
- Targeted validation passed 499 tests, lint, type checks, compilation,
  health and the non-sending incident snapshot. No live administrator audit
  or full repository suite was run. The lane remains inactive.
- The private archive was synchronized after the session ended. All 798
  files matched by content and checksum. Originals were preserved.
- No Stage 2 work, research runs or changes to gates were authorized.

## Earlier status notes (superseded by the transfer above)

- 2026-12-13: stage 1 passed three review rounds with fixes; fourth bounded round
  requested. Result: **see the line below.**
- Stage 1 fourth review (2026-12-13): every round-3 item confirmed fixed; **one material
  defect found**: run inside an unprivileged user namespace, the audit reader believed
  the owner had run it and reported that progression was allowed. A fix was requested the
  same day (the reader must refuse unless it is in the initial user namespace). **If the
  line below is still empty, that fix is unverified: verify it before trusting the
  reader.** The reviewer's reproduction is in the private review folder, `round4/`.
- **Stage 1 final status (2026-12-13, evening): committed locally as `4fafda19d`
  on `claude/exploration-stage1`. Not pushed, no pull request, not merged.**
  - Corrected in that commit: the user-namespace route (the reader now refuses unless it
    runs in the initial user namespace, and records what it observed) and six findings
    from a second external review: E1 a short window with no record inside is now
    indeterminate; E2 a run that may have executed has its own error and exit code and
    counts as a consumed look; E3 the self-test record is provisional until the launch is
    confirmed; E4 the report can no longer overwrite its input or any existing file; E5
    input and output must be owner-controlled for "may proceed", and the document says
    the tool cannot certify evidence; E6 a malformed self-test record is a typed refusal.
  - Evidence for that commit: the three test files pass (331, none skipped on this host);
    lint and type checks clean; `bash scripts/agent_validate_changed.sh` exit 0, including
    the health and incident-snapshot checks; policy file still differs from `main` only
    by the two descriptive fields; lane not active.
  - Verification of the last corrections: the lead agent re-ran the namespace and
    overwrite reproductions (both now refuse) and the test suite. **No independent
    review of this final round was run**, by the owner's instruction to avoid further
    review cycles. Treat E1, E2, E3, E5 and E6 as verified by the builder's tests and the
    lead's test run, not by an independent reviewer.
  - Not rerun after the fix rounds: the full `tests/tools` suite and the full repository
    suite. Required checks will run when a pull request exists.
  - **Open owner decision before publication:** the two modules hard-code local paths
    (the extracts folder, the raw-data folder, the licensed-data folder, the agent's
    configuration folder and a proposed jobs folder). None is on `main` today. Pushing
    publishes them in this public repository. Either accept that, or move them to a
    root-owned local settings file first (a design change that needs its own tests).
  - Residual risks that no code change closes (full list in the tool document): the
    sandbox contains the job, not the agent account; a caller who controls their own
    namespace and filesystem view can fake identity checks; nothing binds a summary to
    the owner's export except the recorded hash; no system-call filter and no resource
    limits; the reader has never been run on a real audit export from this host.
- **Stage 1, superseding the "final status" above (2026-12-13, evening): commit
  `4fafda19d` is NOT acceptable as it stands and must not be published.** Work in
  progress as uncommitted edits on top of it, in this priority order:
  1. *Blocker:* the audit reader accepted incomplete events. A successful program-start
     event with its argument record missing, or with fewer arguments than declared, still
     came out clean (reproduced by the lead agent on `4fafda19d` with synthetic events).
     Required: complete evidence per event type, otherwise indeterminate.
  2. *Blocker:* errors after the job was released could still be reported as "refused,
     never started". Required: one point of no return; after it every unresolved error is
     "execution uncertain", a consumed look, never retried automatically.
  3. *Blocker:* the stored record could say "final, passed" while the outcome was
     uncertain or the program never started. Required: no terminal state until the
     terminal outcome is known; a run is accepted only when the command's outcome and the
     stored record agree.
  4. *Owner-approved change:* move every local path into one root-owned settings file
     outside Git, read by both tools; fail closed when it is missing, malformed or
     untrusted; synthetic paths in tests and examples. Nothing is to be installed on the
     host without the owner's approval, so both tools refuse on this host until then.
  5. Smaller corrections from the same review: the output-directory check wrongly required
     root ownership; path matching treated sibling names and paths resolving outside a
     folder as inside it; one oversized-number case raised an untyped error; startup
     timing and descriptor clean-up.
  **If this list is still here with no completion line below it, the work is unfinished:
  continue from the uncommitted state of the `exploration-stage1` worktree, blockers
  first.** Publication rule: build a new branch from `main` with one squashed commit;
  never push `claude/exploration-stage1` or `claude/transition-handoff` themselves,
  because their histories contain local paths that were later removed. Check the whole
  outgoing history before any push. A second model reviews the final commit before
  publication.
- **Stage 1 completion (2026-12-13, evening). All five items in the list above are
  done. Publication commit: `5bec8281d` on branch `publish/exploration-stage1`, one commit
  on `main` at `995c5153c`. NOT pushed. Awaiting a second model's focused review, then the
  owner's word to publish and, separately, to merge.**
  - What it contains: the two tools, a shared settings loader
    (`ai_trading/tools/exploration_settings.py`), their three test files, the tool
    document, a synthetic example settings file, and the small policy and handoff edits.
  - Settings: one root-owned file at a fixed system path holds every local path and the
    agent identity for both tools. **It is not installed on this host, so both tools
    refuse (exit 2) here until the owner installs one.** Installing it is a system change
    that needs the owner's approval.
  - Blocker fixes: incomplete audit events are indeterminate; one point of no return in
    the sandbox, after which every unresolved error is execution-uncertain (exit 4); the
    terminal record is written once, to its own file, only after the outcome is known; a
    program that failed to start is reported as such (exit 5).
  - Evidence for `5bec8281d` [V by the lead agent]: the four test files pass (419, none
    skipped on this host); lint and type checks clean; the changed-file validation passed
    on the identical tree before the squash, including the health and incident-snapshot
    checks; both command-line tools exit 2 on this host with no settings file and write
    nothing; the policy file differs from `main` only by the two descriptive fields;
    `enabled` true; lane not active. The publication tree is byte-identical to the local
    branch `claude/exploration-stage1` at `2f7e523a7`.
  - Outgoing history check [V]: one commit; no added line and no commit message contains
    a local account name, a local data path or a private folder name. One added test
    line contains a deliberately fake token used to prove the reader never echoes
    arguments; it is not a credential.
  - Verified only by the builder's tests and the lead's test run, **not independently
    reviewed**: blockers 2 and 3 and the smaller corrections. Blocker 1 was reproduced by
    the lead on the old commit; its regression tests pass on the new one.
  - Not rerun: the full `tests/tools` suite and the full repository suite.
  - The three owner questions this round raised (settings path, look accounting for a
    failed start, ownership of the audit input) were answered by the owner the same day;
    see the second completion note.
  - Recovery: the local branch `claude/exploration-stage1` (two commits, with local paths
    in its history) is kept and must never be pushed.
- **Stage 1, superseding the completion note above (2026-12-13, evening):
  `5bec8281d` is NOT to be published.** A focused review by the second model confirmed
  the three earlier fixes and reproduced two more blocking cases:
  (1) some incomplete audit events still pass (only one of two declared file records
  present; a working-directory record with no usable value; a missing success status
  falling into the lenient failed-start rule);
  (2) a timeout could be recorded as "killed, started" when the stop was never confirmed,
  and a known failure to start could be overwritten as started.
  Also to do: sync the directory after writing the terminal record; make acceptance
  re-read the stored record; do not treat a closed pipe alone as proof of start.
  Owner decisions of 2026-12-13 to implement: the fixed settings path is approved (not
  installed); a confirmed failure to start consumes no look only when the evidence
  agrees, no research output exists and the attempt is recorded, while uncertainty always
  consumes a look and nothing is retried automatically; the audit input must be owned by
  root or an explicitly trusted administrator and protected from the agent account, with
  settings and allowlists staying root-owned.
  **In progress as uncommitted edits on top of `2f7e523a7` in the worktree of
  `claude/exploration-stage1`. If no completion line follows, continue there, blockers
  first, then rebuild `publish/exploration-stage1` as one fresh commit on `main`.**
- **Stage 1 second completion (2026-12-13, 20:45 UTC by the host clock; the clock times in
  the earlier notes were estimates). Everything in the list above is done. Publication
  commit: `d14b9f7e7` on `publish/exploration-stage1`, one commit on `main` at
  `995c5153c`. It replaces `5bec8281d`. NOT pushed. Awaiting the second model's review of
  this commit, then the owner's word to publish and, separately, to merge.**
  - Blocker fixes: an event passes only with a recognised success or failure status, the
    declared number of file records, and usable names and working directory; a timeout is
    reported as a kill only when the stop is positively confirmed, otherwise the run is
    execution-uncertain; a known failure to start is never overwritten as started.
  - Owner decisions implemented: settings at the approved fixed path (schema version 2,
    with a list of trusted administrator ids; not installed); look accounting written
    into every terminal record (a confirmed failure to start consumes no look only when
    the evidence agrees and no research output exists; uncertainty always consumes one;
    never an automatic retry); audit input and output directory must be owned by root or
    a listed administrator and closed to the agent account; settings and allowlists
    root-owned only.
  - Also done: the terminal record's directory is synced; acceptance re-reads and
    validates the stored record; start evidence is three-valued (started, not started,
    unknown).
  - Evidence for `d14b9f7e7` [V by the lead agent]: the four test files pass (470, none
    skipped on this host); lint and type checks clean; the changed-file validation passed
    on the identical tree before the squash, including the health and incident-snapshot
    checks; the sandbox tool exits 2 on this host with no settings file; the policy file
    differs from `main` only by the two descriptive fields; `enabled` true; lane not
    active. Tree byte-identical to `claude/exploration-stage1` at `1435622a1`.
  - Outgoing history [V]: one commit; no added line or commit message contains a local
    account name, a local data path or a private folder name.
  - **Not independently reviewed:** this round's fixes rest on the builder's regression
    tests (each checked to fail when its fix is reverted, per the builder) and the lead's
    test run. The lead did not write separate reproductions for this round.
  - Not rerun: the full `tests/tools` suite and the full repository suite.
  - Residual risks added this round (in the tool document): a signal landing between the
    start marker and the program start looks like a started job that was killed; stop
    confirmation relies on the sandbox's first process staying in its process group; a
    hard crash of the parent leaves only a "launched" record, which any later ledger must
    treat as a consumed look with no automatic retry.
- This handoff: written 2026-12-13. **Independently reviewed the same day** by a second
  model (Astra) against the live environment; its corrections were applied (running
  release against research authority, the local Codex files, Stage 1 status wording,
  Track A eligibility, the evidence wording, checkpoints, holdout, market hours). It then
  re-verified both corrected handoff files and all 798 archive checksums and judged the
  transition sound. Committed on `claude/transition-handoff`, not pushed.
