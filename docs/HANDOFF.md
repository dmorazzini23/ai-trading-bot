# Current handoff

## December 28, 2026 · Paper submission maintenance candidate

Branch `codex/pretrade-maintenance` from `b51cc21cc`. Routine TCA work
runs at managed paper cycle end. Session evidence parsing is incremental.
See `docs/OPERATIONS.md` for cache limits, broker read scope and timing
events. Independent re-review found no open blockers after restoring
decision-dependent position reads, limiting single-day retention, pairing
cycle cleanup and measuring rejected checks and retries.

`bash scripts/agent_validate_changed.sh --skip-runtime-smoke` passed
lint, typing, compilation and 117 tests. A separate overlapping run
passed 599 tests covering execution controls, quote freshness, protective
exits, cycle lifecycle, accounting and reporting. Five synthetic pairs
with 7,000 fills and 8,000 boundaries produced identical reports with
cold and warm indexes. Median accounting times were 638 and 441 ms
under concurrent test load. End-to-end latency remains unverified.
No full suite, runtime smoke, broker calls, deployment or policy changes.
Draft publication requires approval.

## December 23, 2026 · Initial pretrade latency candidate

Branch `codex/pretrade-speed` from `086dedd74`. Passive paper entry
preparation parses local order and boundary history before pricing. The
gate verifies historical bytes on reuse and retains its broker reads,
decision point and expiry rules. Capture skips an unused position lookup.
See `docs/OPERATIONS.md` for the initial check timings.

Independent review found no remaining blockers after limiting preparation
to local history and handling path failures. Added the requested cooldown
regression. Changed-file validation with `--skip-runtime-smoke` passed
lint, typing, compilation and 370 tests. A separate overlapping run passed
103 tests covering quotes, exits, reconciliation and reporting. No full
suite, broker, service, policy or deployment changes. Publication is next
if approved. End-to-end latency and the 500 ms target remain unverified.

## December 22, 2026 · Passive paper entry latency candidate

Isolated branch `codex/entry-latency` from `d7f2b91d0`. See
`docs/OPERATIONS.md` for the timing fields and the same-order broker
baseline. The exchange schedule cache holds daily bounds only. Execution
and OMS now close a proven local first-attempt rejection without passing
through a retryable state. Prior sends, broker acknowledgements, fills
and ambiguous outcomes stay available for reconciliation. No policy or
service changes. Publication and deployment remain separate decisions.

Independent review found a failover ambiguity, potential baseline drift
and missing final-expiry telemetry. All three were addressed and rechecked.
`bash scripts/agent_validate_changed.sh --skip-runtime-smoke` passed lint,
typing, compilation and 93 tests. A separate overlapping run passed 1,105
tests across execution, health, market hours and Slack tooling. The full
repository suite and live checks were not run. The new suites exercise synthetic
broker and SQLite order state. The 500 ms goal remains unverified until
paper observations are available. Watch precheck time, changed books,
refresh expiry, reconciliation mismatches and unresolved submissions.

## December 19, 2026 · Paper quote freshness candidate

Isolated branch `codex/quote-freshness` from `6dbfb0401`. Check passive
paper entries at broker handoff, allow one bounded unchanged-book refresh
and log receipt and processing times separately. Independent review covered
SDK retries, fallback routes, direct orders and account checks. See
`docs/OPERATIONS.md` for timing semantics. No deployment, policy change
or live validation. Keep protective exits and shared feed controls intact.

Offline `bash scripts/agent_validate_changed.sh --skip-runtime-smoke`
passed 458 tests. A separate 486-test run covered exits, failover, halts,
pretrade, health and non-sending incident checks. The final two focused
test files passed lint, typing and 36 tests. Counts overlap. The full
suite remains unrun. Next step is owner approval for publication.

## December 18, 2026 · Paper close service isolation candidate

Local branch `codex/paper-close-isolation` from `455989e81`. Home access
limited to two read-only mounts. Socket calls denied. Independent review
flagged same-account process access, addressed by masking `/proc`.
Follow-up review found no remaining blocker within scope.

Isolated `bash scripts/agent_validate_changed.sh --skip-runtime-smoke`
passed 52 selected tests including the new service checks, health and
non-sending incident checks. Offline systemd verification passed for both
units. A separate synthetic namespace and syscall filter probe denied
socket operations and matched two fills with private output. No full
suite, real systemd launch or live smoke. See `docs/OPERATIONS.md` for
the pending launch check. Timer, runtime and policy unchanged.

## December 17, 2026 · Paper close report and quote diagnostics candidate

Local branch `codex/close-report` from `9789499e0`. Dedicated dated cash
report and optional offline systemd units, shared history-only discrepancy
reason, quote observation attribution and episode-end logging. See
`docs/OPERATIONS.md`. No risk settings, policy, live jobs or scheduling
changed. Independent static review found no remaining blockers.

Isolated `bash scripts/agent_validate_changed.sh --skip-runtime-smoke`
passed 290 selected tests including health and non-sending incident checks.
After additional partial-write tests, the focused accounting run passed 45
tests (overlapping). Synthetic CLI and systemd verification passed.
No full suite or live smoke. Pending owner decision on publication.
Before any activation, verify installed ledger paths and unit restrictions.
Keep the legacy full-refresh timer unchanged.

## December 15, 2026 · Paper accounting candidate

Isolated worktree only. No deployment, historical rewrite or policy change.
The paper session report, broker read evidence, refresh breakdown and Slack
recap now distinguish before-fee execution cash from rolling cost estimates.
See `docs/OPERATIONS.md` under Paper session accounting. Earlier snapshots
cannot prove a successful position read. The control metrics remain unchanged.

Independent static review and follow-up checks completed. Targeted
`bash scripts/agent_validate_changed.sh --skip-runtime-smoke` in isolation
passed 292 selected tests including synthetic accounting, mocked Slack
and broker synchronization. No live smoke, production replay or full suite.
Next step is owner review before publication or deployment.

## December 13, 2026 · Codex takeover

Read `docs/TRANSITION_HANDOFF_20261215.md` and the local startup guide.
The private archive is synchronized. Stage 1 is a separate local candidate
at `75f700b99`. Targeted validation passed 499 tests. The exploration lane
remains inactive, settings have not been installed, and the Gate 1 and
timeline proposals remain unadopted. Reconcile branch and deployment status
before acting. This entry changes no policy or approval.

## December 13: research process amendment in force; eleven idea cards failed Gate 1

- **Research process amendment: in force.** Approved by the owner on
  2026-12-12 and merged on 2026-12-13. Authority:
  `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md` (reasoning in
  `docs/RESEARCH_PROCESS_PROPOSAL_20261212.md`), with the machine-readable
  record in `config/research_reset.json` under `research_process` and the
  summary in `AGENTS.md` section 8. Pinned by
  `tests/config/test_research_process_policy.py`.
  - Every idea starts as an idea card (`docs/research/IDEA_CARD_TEMPLATE.md`)
    and must clear the chance-of-passing gate before a contract is drafted.
  - One full-sample test per idea, at most four confirmation tests a year;
    published and original ideas follow the same path.
  - The exploration lane is approved in principle but **not active**; its
    conditions are listed in the amendment and activation needs a separate
    owner decision.
  - Portfolio manager mode stays allowed (owner decision of 2026-12-12).
  - The real-money gate wording is unchanged.
  - Owner checkpoint 2027-06-30 (nothing automatic); review 2027-12-31 or
    after six tests, whichever comes first.
- **Long-short rule: in force** (owner's approval and merge, 2026-12-13).
  `docs/RESEARCH_PROCESS_AMENDMENT_20261213.md`: the usability rule may
  score a dollar-neutral long-short book when it is declared on the card and
  in the contract before registration; the long book minus IWM stays the
  default. Short leg: liquid, plausibly borrowable names only, with a borrow
  fee floor and margin financing in the pessimistic costs. Card item 10 now
  says how the figures are computed; the lower of central and pessimistic
  governs. Gates, thresholds and prohibitions are unchanged.
- **Idea cards: eleven written, all failed Gate 1.** Cards
  `docs/research/cards/IC-20261213-01` to `-11`, each scored by its author
  and by an independent blind reviewer; rows in
  `docs/research/CALIBRATION_LEDGER.md`. Governing figures run from 0.006
  to 0.015 against a Gate 1 threshold of 0.10. No data was opened for any
  card or review. Nothing is registered, drafted or in progress, and no
  trial budget is used.
  - First slate (01-06): long-book ideas, four published and two original.
  - Second slate (07-11): declared long-short books in liquid names.
  - Common cause given by both reviewers: after decay, pessimistic trading
    costs and (for long-short) the borrow floor, the net effect at the
    pessimistic inputs is at or below zero.
  - The second reviewer's analysis of which inputs bind, and which are
    arguably mis-set, is in the owner's private notes, not in the repo. Any
    change to a gate input is the owner's decision.
- **Next action:** the owner decides what follows the two failed slates.
  Do not write a third slate, change a gate input or start a build without
  the owner's word.
- **Exploration track: still not active.** System-side preparation was done
  by the owner on 2026-12-13: a dedicated data account and extract folders
  exist, the agent account has service control only, and a root-owned audit
  log is running. On the owner's word of 2026-12-13 two tools now exist,
  unused while the lane is not active: the `bwrap` sandbox wrapper
  (`ai_trading/tools/exploration_sandbox.py`) and the audit reader
  (`ai_trading/tools/exploration_audit.py`), described in
  `docs/research/EXPLORATION_SANDBOX_AND_AUDIT.md`. Both read every local
  path from one root-owned settings file outside Git
  (`ai_trading/tools/exploration_settings.py`); it is not installed yet, so
  both tools refuse until the owner installs it. No activation condition
  moved to met. Still open: moving the raw licensed files to the dedicated
  account (waits for the extract writer), running jobs in the sandbox,
  the audit before each confirmation, the qualification of the 1998-2004
  portion, the ledger tool and the standing push permission. The extract
  writer, ledger tool, fixed-schema runner and qualification script are not
  built; each needs the owner's word. `systemd-run --user` with
  `PrivateNetwork` silently keeps the network here and must never be used.
- **Vendor corporate-actions table:** a one-row access test passed on
  2026-12-13; nothing was saved. A download needs the owner's word.
- **This file** was `docs/CODEX_HANDOFF.md` until 2026-12-13; archived
  documents keep the old name.
- **Research data tools: on `main`.** The earnings calendar
  (`ai_trading/tools/earnings_calendar.py`), the SEC fundamentals store
  (`ai_trading/tools/sec_fundamentals.py`) and the mapping from SEC company
  numbers to price-file securities (`ai_trading/tools/cik_security_map.py`).
  Their data lives outside the repo under `/home/aiuser/research-inputs/`.
  This supersedes the "pull requests open" and "in progress" lines in the
  December 12 section below.
- **Branch protection on `main`:** the required checks are now named `ci`,
  `Analyze (python)` and `actionlint`. The earlier names never matched a
  real check, so every merge had needed an administrator override. A pull
  request must now pass all three and be up to date with `main`; expect one
  fresh test run per merge when several are queued.
- **Test fix:** `tests/test_empty_dataframe_logging.py` reset the wrong
  module flags and failed depending on test order; it now resets the two
  flags `_parse_local_positions` actually uses.
- **Service access:** read the service journal and `systemctl show` without
  `sudo`; `sudo` is for service control only (see `AGENTS.md` section 7).
- **Housekeeping:** merged branches and their worktrees are removed. Kept
  as local-only records: `claude/dividend-month-draft`,
  `claude/overnight-persistence-draft`, `claude/insider-first-reaction-draft`,
  `claude/post-earnings-drift-draft`, `claude/portfolio-manager-mode`. The
  `research-candidates` worktree must stay.
- **On hold:** FINRA data, unchanged (see below).
- **Running bot:** unchanged on `53758590f`, paper account,
  `paper_rule_sampling`. Nothing merged on December 12-13 changes it and no
  redeploy is needed.
- **Still forbidden** (unchanged): scoring the September 9-December 8
  holdout, reusing consumed budgets, unregistered searches, scheduled
  training, any change to the real-money gate.

## December 12: overnight persistence closed untested; dividend-month draft dropped before registration

- **Overnight-return persistence: closed, not registered.** Recorded as "not
  testable at auction prices with this source" on the owner's word of
  2026-12-11 ("stop now"), taken in anticipation of the stop rule; the stop
  rule itself did not fire. Nothing was registered or claimed, no trial
  budget is consumed, the reserved holdout was never read and no return was
  computed. Record: `docs/drafts/OVERNIGHT_PERSISTENCE_*` (revision 28,
  contract status "closed … not registerable").
  - Why: two pre-registration samples of the broker's historical auction
    prints and one diagnostic (outcome tables fixed in advance) left one
    mark the pre-fixed rules do not allow to be repaired: unexplained plain
    opening and closing prints in rows dated Saturday 2024-07-20.
  - Broker calls used: 2,060 of 6,000 sample calls and 63 of 100 test
    calls. None further for this hypothesis.
  - The acquisition tool (`ai_trading/tools/overnight_persistence_*.py`)
    is not on `main`. It stays on the local branch
    `claude/overnight-persistence-draft`, pinned to revision 26; two of its
    contract tests fail there against the closed contract, as intended.
  - A version using consolidated open and close prices would be a
    different hypothesis needing its own pre-registration.
- **Dividend-month premium: drafted, reviewed, dropped before
  registration.** Draft on the local branch `claude/dividend-month-draft`
  (documents only, not pushed). The independent design review advised against
  registering it as written (five blocking findings). A second revision
  fixed them (`7b6aee7a8`), and the honest estimate of its chance of
  passing fell further. The owner dropped it on 2026-12-12 ("we can drop
  it"), before registration: no budget is consumed, no price file was
  opened and no return was computed for it. The draft stays on its local
  branch as a record.
- **Research data tools (pull requests open, awaiting the owner's merge):**
  the earnings calendar from SEC 8-K Item 2.02 filings
  (`ai_trading/tools/earnings_calendar.py`) and the SEC fundamentals store
  from the Financial Statement Data Sets
  (`ai_trading/tools/sec_fundamentals.py`). Their data lives outside the
  repo under `/home/aiuser/research-inputs/`. The calendar pull request
  also fixes the dead-code scan finding in
  `ai_trading/tools/earnings_trial_edgar_fetch.py` that fails `CI / ci` on
  any branch cut from `main` before it merges.
- **In progress:** a mapping from SEC company numbers to price-file
  securities (branch `claude/cik-security-map`, on top of the fundamentals
  branch).
- **On hold:** FINRA short-interest and Reg SHO data, until FINRA answers
  the owner's permission request of 2026-12-10. No FINRA download before
  that.
- **Running bot:** unchanged on `53758590f`, paper account,
  `paper_rule_sampling`; none of the above touched it.
- **Still forbidden** (unchanged): scoring the September 9-December 8
  holdout, reusing consumed budgets, unregistered searches, scheduled
  training, any change to the real-money gate.

## December 7: earnings trial withdrawn unspent and registered again with deadline-bounded dating

- **Withdrawn** on the owner's word of 2026-12-07 ("Yes, do it"):
  `earnings_announcement_trial_20261206`, before any claim (trials 0, no
  budget used, none carried over). Its contract file and record are
  unchanged; its ledger in `/home/aiuser/ai-trading-maintenance-main` is kept
  as evidence (`config/research_reset.json` `withdrawn_trials`).
- **Registered:** `earnings_announcement_trial_20261207`
  (`config/earnings_announcement_trial_20261207_campaign.json`, record
  `docs/RESEARCH_RESET_AMENDMENT_20261207_EARNINGS_REDATING.md`), merged to
  `main` at `60cbec1e6`. Contract hash `b4c34705…`.
  Changes from December 6: release dating bounded by the Form 8-K deadline;
  acceptance-lag share and ranking-window count reported only; at most 0.01
  of eligible entries strictly after their recorded release session (chosen
  blind; a block on it closes the trial, no further loosening).
- **Ledger:** `artifacts/earnings_announcement_trial_20261207/campaign_state.json`
  in the main checkout (git-ignored; never delete that folder), registered
  17:28 UTC December 7, no trial claimed. Inputs re-parsed under the new hash
  into `/home/aiuser/earnings-inputs/earnings_announcement_trial_20261207/`.
- **Official dates-only support audit (17:41-17:46 UTC December 7):** status
  `support_possible_not_strategy_eligible`, no blocking reasons. Entries
  strictly after the recorded release: 54 of 36,134 eligible (0.00149 against
  the 0.01 ceiling). Supported years 20; capture-band share 0.906. Reported
  only: acceptance-lag share 0.1138, ranking-window count 3. Result in
  `artifacts/earnings_announcement_trial_20261207/support_audit/support_audit.json`.
  No return has been computed.
- **Tests:** full suite on `main` after the December 7 close: first run 1
  failed (an opening-range test pinned `withdrawn_trials` to one entry;
  fixed in the test only), second run 7,708 passed, 2 skipped; release check
  passes both phases, config hash unchanged.
- **Claimed and scored once, on the owner's word of December 7** ("Wait for
  the full suite to pass before claiming the trial's single budget and run
  scoring"): claimed 22:49 UTC, finished 22:51 UTC. **Decision: retired.**
  The budget is consumed and must not be reused. Net of 2 bps per side the
  strategy made 3.00 bps per session, but only 0.47 bps per session more
  than the exposure-matched equal-weight universe, and the lower bound of
  that difference is negative (-0.23 bps), which is the failed criterion
  (`positive_lower_bound_vs_equal_weight_at_primary`); the out-of-basket
  overlap criterion also failed. Report:
  `artifacts/earnings_announcement_trial_20261207/fit/report.json`.
  Read-only copy of both earnings trials' records:
  `/home/aiuser/ai-trading-research-archive/earnings-trial-artifacts-20261207/`.
- **Do not** re-run, re-tune or re-register this hypothesis from its result;
  any new hypothesis needs its own pre-registered contract and the owner's
  word.

## December 6: earnings trial registered; support audit blocked, budget unspent

- **Registered** on the owner's word: `earnings_announcement_trial_20261206`
  (`config/earnings_announcement_trial_campaign.json`, record
  `docs/RESEARCH_RESET_AMENDMENT_20261206_EARNINGS.md`), merged at
  `819ab450c`. Full suite on the merged code: 7,687 passed, 2 skipped;
  release check passes both phases, config hash unchanged. The running bot
  stays on `53758590f` (no runtime change, no redeploy).
- **Ledger:** `artifacts/earnings_announcement_trial_20261206/campaign_state.json`
  in the main checkout `/home/aiuser/ai-trading-maintenance-main`
  (git-ignored; never delete that folder). Registered 16:08 UTC, contract
  hash `f8d9362c…`, no trial claimed.
- **Inputs** (outside every checkout):
  `/home/aiuser/earnings-inputs/earnings_announcement_trial_20261206/`
  with `manifest.json`; raw files stay outside the repo under the vendor
  licence rules.
- **Support audit (dates only, no returns): `blocked_sampling_support`.**
  Report: `artifacts/earnings_announcement_trial_20261206/support_audit/support_audit.json`.
  Two blocks: `acceptance_lag_share_above_maximum` (0.133 against 0.10;
  above 0.10 in every year to 2015, below from 2016) and
  `own_release_inside_ranking_window` (131 events against 0). Everything
  else passes (20 supported years, 36,019 eligible events, capture band
  0.89, resolved CIK share 0.996).
- **State:** the contract is immutable and the budget is unspent. Nothing
  may be claimed or fitted. Any change (withdrawal and re-registration, or
  closing the trial as blocked) is the owner's decision; none is taken.
- **Diagnosed December 6–7 (dates only):** the 131 events had their own
  release inside the ranking window because the registered rule dated a
  release by its period of report however old it was, and for many filings
  that date is the fiscal period end. Fixed by the deadline-bounded rule in
  `earnings_announcement_trial_20261207` (see the December 7 section).

## December 5 (afternoon): quote age recorded, not gated (`53758590f`)

- **Running bot:** `53758590f` since 15:58 UTC December 5 (Saturday, market
  closed, flat at deploy), owner-approved. `main` = `origin/main` = the same
  commit plus this handoff note. Config hash unchanged (`043df350…`). Full
  suite: 7,326 passed, 2 skipped; release check passes both phases.
  Independent review: merge as is. First four minutes: no restarts, health
  `healthy`, no errors, mode `paper_rule_sampling`. Rollback: stop,
  `git checkout --detach 3b7fb5649`, restore
  `runtime/release_spec.3b7fb5649.bak.json`, start.
- **Decision (owner delegated):** record the order quote's age; do not gate
  on it. Gating at the current limits would block nearly every entry.
- **What changed:** `execute_order` computes a record-only age from the
  quote's ISO-string `ts` (`_recorded_quote_age_ms` in
  `ai_trading/execution/live_trading.py`). It goes only to `LIMIT_BASIS`
  `age_ms` (when no age was already computed), to the engine's success
  outcome as `recorded_quote_age_ms`, and, for a passive sample, to the TCA
  pending row as `paper_sampling_quote_age_ms_at_submit`. The age runs from
  the pricing quote's own timestamp to the moment `execute_order` reads the
  quote, in milliseconds, unclamped (a negative value means clock skew).
- **No gate sees it:** the variables the gates read (`quote_age_ms`,
  `quote_ts`, `age_ms_log`) are untouched.
  `test_fifteen_second_old_iso_quote_is_sent_as_before_with_gate_inputs_unchanged`
  in `tests/execution/test_live_trading_degraded_feed.py` pins this.
- **Left as is:** in the backup-quote branch `LIMIT_BASIS` can show the
  primary quote's age beside the backup provider's name (log only).
- **Check on December 7, in addition to the list below:** read the
  distribution of `paper_sampling_quote_age_ms_at_submit`; a freshness limit
  for sampling entries is a later owner decision made from those numbers.

## December 5: re-post recording and sampling-bid pricing fixes deployed (`3b7fb5649`)

- **Running bot:** `3b7fb5649` since 04:12 UTC December 5 (Saturday, market
  closed, flat at deploy), owner-approved. `main` = `origin/main` = the same
  commit plus this handoff note. Config hash unchanged (`043df350…`). Full
  suite on the same code: 7,295 passed, 2 skipped; release check passes both
  phases. First four minutes: no restarts, health `healthy`, no errors, mode `paper_rule_sampling`. Rollback: stop,
  `git checkout --detach 917c01414`, restore
  `runtime/release_spec.917c01414.bak.json`, start.
- **Recording fixes (closes the two gaps listed below):** a TCA row filled
  through a re-post now also carries the filling order's own send:
  `passive_reprice_count`, `filled_by_submit_ts`, `filled_by_limit_price`,
  `filled_by_bid_at_submit`, `filled_by_ask_at_submit`,
  `filled_by_submit_to_fill_ms`, `filled_by_spread_paid_bps`. The
  chain-level `benchmark.submit_ts`, `is_bps`, `spread_paid_bps` and
  `fill_latency_ms` keep their meaning. A pending TCA row's `qty` is the
  quantity sent; the pre-clamp size is in `pre_clamp_requested_qty`. After a
  restart a rebuilt child entry has only `passive_reprice_count`.
- **Side effect of the `qty` change:** a full fill of a clamped order no
  longer reads as a partial fill (`partial_fill` False, fill ratio 1.0). The
  only reader, `netting_learning_state.py`, is behind
  `AI_TRADING_EXEC_EXPECTED_CAPTURE_RANK_ENABLED=0` in the running env.
- **Pricing defect fixed:** a sampling buy fetched a quote twice (netting
  prelude, then `submit_order_runtime`), priced the bid from the second and
  recorded the first. On December 4 at 15:25:58 UTC AAPL was bid 344.99
  against a recorded 347.28 / 347.36. Now, in
  `ai_trading/core/submit_runtime.py`:
  - when both quotes are valid and the pricing bid is more than 10 bps from
    the arrival bid (either way; exactly 10 is allowed), the entry is
    skipped before a slot is reserved: `PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK`
    with `quote_check=quote_disagrees_with_arrival` and both quotes in the
    fields. The tolerance is the module constant
    `_PASSIVE_SAMPLING_ARRIVAL_BID_TOLERANCE_BPS`, not a setting;
  - for a sent sample, `annotations["quote"]` (so `LIMIT_BASIS` and the
    engine's `decision_bid` / `decision_ask`) is the quote priced from, and
    the TCA row gains `paper_sampling_bid_at_submit` /
    `paper_sampling_ask_at_submit`. TCA `benchmark.bid_at_arrival` /
    `ask_at_arrival` and the netting metadata `decision_bid` stay the
    arrival quote, so the same field name can hold two quotes across
    stores; read the `paper_sampling_*_at_submit` fields for the pricing
    quote.
- **Known consequences, left as they are:** the engine's quote-driven steps
  for a sample (spread hint, passive fill-probability skip) now run on the
  pricing quote, and the far-touch clamp cannot fire for a sample. Only the
  pricing bid is checked against arrival, not the pricing spread. When the
  arrival quote is missing, locked or crossed no comparison is made.
- **Check on December 7 (first session on this and on entry timing):**
  cycles start about 3 s after bar closes; the end-of-day exit still runs;
  count `PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK` with
  `quote_disagrees_with_arrival`; sent bids equal the logged bid; a re-post
  fill carries the `filled_by_*` fields; then the bar-revision measurement.
- **Still open, not approved (the age is recorded since `53758590f`,
  see above; the gate decision stays open):** `age_ms` was always null in
  `LIMIT_BASIS`
  (quote `ts` is an ISO string, rejected by the age check in
  `live_trading.py`); making it work would block nearly every entry at the
  current 2,500 ms freshness, so it needs its own decision. The December 4
  trade-update stream disconnects are not investigated. The nightly
  `apt-daily-upgrade` restarts continue; no system setting has been changed.

## December 4 (evening): entry timing deployed (`917c01414`)

- **Running bot:** `917c01414` since 23:31 UTC December 4 (Friday, after the
  close, flat at deploy), owner-approved. `main` = `origin/main` = the same
  commit plus this handoff note. Config hash unchanged (`043df350…`). Full
  suite on `917c01414`: 7,269 passed, 2 skipped; release check passes both
  phases. First four minutes: no restarts, health `healthy`, no errors, mode
  `paper_rule_sampling`. Rollback: stop, `git checkout --detach cd85bc329`,
  restore `runtime/release_spec.cd85bc329.bak.json`, start.
- **What is new on the running bot:** the entry-timing section below (loop
  wakes about 3 s after each five-minute bar close; go/no-go secrets fetch
  skipped when Alpaca credentials are loaded; end-of-day final window kept
  reachable). First session on it: Monday December 7.
- **December 3 and 4 session reviews (on `cd85bc329`):** both clean, flat at
  the close. The slot fix held on real re-posts on December 4: two entries
  filled through `-pr1` and were counted (state file 4, filled entries 4);
  an AMZN chain re-posted twice returned its slot once at the retry limit;
  an AAPL bid cancelled for a wide spread released once. TCA `submit_ts`
  matches the broker send to the second. 18
  `TRADE_UPDATES_STREAM_DISCONNECTED` warnings 17:45–19:00 UTC December 4,
  cause not investigated; orders and fills were recorded.
- **Check on December 7:** cycles start about 3 s after bar closes; the
  end-of-day exit still runs; then the bar-revision measurement.
- **Recording gaps (fixed December 5 in `3b7fb5649`):** a fill through a re-post is recorded with the parent bid's
  send time; a pending TCA row records the requested quantity, not the sent
  one.
- **Nightly restarts:** `apt-daily-upgrade` (unattended upgrades) restarted
  the service around 06:00–06:30 UTC on December 1, 2 and 3. No system
  setting has been changed.

## December 2 (evening): sampling-slot fix, limit-position label and broker-send time deployed (`cd85bc329`)

- **Running bot:** `cd85bc329` since 23:58 UTC December 2 (after the close,
  flat at deploy), owner-approved. `main` = `origin/main` = the same commit
  plus this handoff note. Config hash unchanged (`043df350…`). Full suite on
  `cd85bc329`: 7,194 passed, 2 skipped; release check passes both phases.
  First four minutes: no restarts, health `healthy`, no errors, mode
  `paper_rule_sampling`.
  Rollback: stop, `git checkout --detach 3f15d2191`, restore
  `runtime/release_spec.3f15d2191.bak.json`, start.
- **December 2 session review (first passive session, on `3f15d2191`):** no
  errors or stalls, 246 cycles, 17 orders, flat at the close. Entries went
  out at the bid; eight re-post actions (six re-posts, two retry-limit
  cancels), no failed or blocked re-posts, no far-touch clamps.
- **Defect found in that session and fixed here:** the sampling slot was
  released when a parent bid was cancelled for its re-post, because the
  re-post's own order check syncs the broker and that reconcile settled the
  cancelled parent as the chain's unfilled end. A child's fill then marked a
  token that no longer existed, so the day counted 4 filled entries when 6
  filled (the two missing were chains filled through `-pr1`). Now the parent
  is marked replaced as soon as its cancel is final; every exit before the
  re-post is sent (gate, quote, notional, order check, plan not durable, or
  an exception) settles the slot in one `finally`; a chain ended that way
  also loses its `cancel_requested` phase so the next timeout pass cannot
  re-post it on a released token. December 2's state file was not
  corrected; counts restart each day.
- **Also new:** `LIMIT_BASIS` `basis` now says where the limit sits against
  the quote (`at_bid`, `inside_spread`, `at_ask`, …) for the limit at that
  log record, with the old value kept as `basis_reference`. TCA `submit_ts`
  is the time taken immediately before the broker call
  (`submit_ts_source` = `engine_broker_send`), with the old earlier time kept
  as `submit_attempt_ts`; rows without a broker-send time say
  `submit_path_entry`. `fill_latency_ms` still runs from `cycle_ts`.
- **Check on December 3:** state-file filled count equals filled entries,
  including any chain filled through `-pr1`; `PAPER_SAMPLING_SLOT_KEPT` for
  re-posted parents and one `PAPER_SAMPLING_SLOT_RELEASED` per chain that
  ends unfilled; a new TCA row's `benchmark.submit_ts` within about a second
  of its `ALPACA_ORDER_SUBMIT_ATTEMPT`.
- **Left alone:** an exception after the re-post's submit has started keeps
  the slot (a child may exist); the broker-failover route looks unreachable
  for real `alpaca-py` errors (not verified; failover is off).
- **Next:** `claude/entry-timing` (`b97e41912`, based on `3f15d2191`) stays
  held until the slot fix has had one clean session; it then needs a rebase
  onto this commit and a fresh suite. Not merged.

## November 30 (evening): entry timing (`claude/entry-timing`, deployed December 4 in `917c01414`)

- **Loop wakes after bar closes (`ai_trading/main.py`):** during an open
  session the cycle after each 5-minute close starts at close + 3 s, and the
  aligned sleeps start no cycle under 70 s (the 60 s
  `RUN_ALL_TRADES_SKIPPED_RECENT` guard + 10 s) after the previous one (error
  backoff, intervals under 70 s and the final stretch excepted); a regular
  wake that would land within 70 s before that point is skipped (sleep can
  exceed the interval by under 70 s; the passive-order timeout check after it
  comes up to interval + 70 s later). No alignment toward a wake point at or
  after the session close: after 15:55:03 a fixed schedule (starts at close -
  210 s, - 124 s, - 32 s, delayed to keep 70 s between starts and 55 s after
  each cycle end, none after close - 10 s, then wait for close + 3 s). Tested
  at intervals 85-180 s, normal and early close, cycle times 5.85-26.6 s plus
  one 55 s cycle: the window-open cycle attempts, another attempt follows and
  one end-of-day call lands in the final 120 s before the close. A calendar
  error outside the listed types at the sleep stops the loop (systemd
  restarts the service).
  The first version's 30 s pre-close lead made the guard skip the bar-close
  run every bar; replaced. Simulated with the guard modelled: first trading run
  a median 4 s after each close (was 50 s at 85 s), 0 skips, about 36 cycles
  an hour at 85 s (was 38). Closed-market sleep unchanged. `CYCLE_TIMING`
  gains `prior_sleep_s` and `prior_sleep_reason`.
- **Go/no-go report skips the secrets fetch when both Alpaca credentials are
  loaded (`runtime_performance_report.py`):** about 1.5 s off each first
  entry of a cycle. A rotated key, extra managed keys, the per-evaluation
  `MANAGED_SECRETS_HYDRATED` line and `AI_TRADING_REQUIRE_MANAGED_SECRETS` on
  this path now wait for a service restart.
- **Checks:** targeted tests, ruff and mypy only; no full suite, no release
  check, no replay. Owner decides deploy (changes paper sampling timing).

## December 1 (evening): recording fixes and passive sampling deployed (`3f15d2191`)

- **Running bot:** `3f15d2191` since 23:33 UTC December 1 (after the close,
  flat at deploy), owner-approved. `main` = `origin/main` = the same commit.
  Config hash unchanged (`043df350…`). Full suite on `3f15d2191`: 7,154
  passed, 2 skipped; release check passes both phases. First four minutes:
  no restarts, health `healthy`, no errors, mode `paper_rule_sampling`.
  Rollback: stop, `git checkout --detach 5ab134e86`, restore
  `runtime/release_spec.5ab134e86.bak.json`, start.
- **What is new on the running bot:** the order-recording fixes (section
  below) and the passive-sampling branch. Passive sampling as the broker sees
  it: buys rest at the bid; an unfilled bid is cancelled after 45 s and
  re-posted up to twice; a chain that never fills returns its daily slot;
  protective, backstop and full-close exits price 10 bps through the touch;
  opening limits never go beyond the far touch.
- **First stale sweep after the deploy** finalized four pending TCA rows as
  non-fills: the three expected old ones and the December 1 AMZN buy that
  did not fill.
- **December 1 session review (on `5ab134e86`):** clean. No errors, no
  watchdog stalls, six orders (AMZN buy unfilled; AAPL round trip; two MSFT
  buys closed by one sell), flat at the close. The service was restarted at
  06:06 UTC by Ubuntu's unattended package upgrade (clean stop and start,
  market closed).
- **Watch on December 2 (first passive session):**
  `PAPER_SAMPLING_PASSIVE_REPRICE_ACTION` reasons,
  `PAPER_SAMPLING_PASSIVE_REPRICE_SUBMIT_FAILED`,
  `PAPER_SAMPLING_PASSIVE_REPRICE_BLOCKED`, `PAPER_SAMPLING_SLOT_RELEASED`
  against entries, `OPENING_LIMIT_CLAMPED_TO_FAR_TOUCH`; new TCA rows carry
  `benchmark.bar_ts` / `cycle_ts`, new ledger rows `requested_qty` /
  `limit_price_source`.
- **Known gaps (owner: fix before real money, not now):** a resting bid can
  outlive a halt by one or two cycles; an accepted but unconfirmed
  replacement is untracked after a restart; a slow cancel gets no re-post.
- **Next:** `claude/entry-timing` (rebased onto this commit) is approved to
  deploy after one clean passive session, so after the December 2 close at
  the earliest. Not merged.

## November 30 (evening): cleanup batches 5 and 6 and slippage placeholder removal deployed (`5ab134e86`)

- **Running bot:** `5ab134e86` since 22:23 UTC November 30 (after the close,
  flat at deploy). Config hash unchanged (`043df350…`). Full suite on
  `5ab134e86`: 6,997 passed, 2 skipped. Release check passes both phases.
  First four minutes: no restarts, health `healthy`, no errors, mode
  `paper_rule_sampling`. Rollback: stop, `git checkout --detach fdf9d523b`,
  restore `runtime/release_spec.fdf9d523b.bak.json`, start.
- **What changed:** about 1,100 callerless lines removed from
  `bot_engine.py` (batches 5 and 6), and the hash-based slippage placeholder
  removed from `execute_order` in `live_trading.py`. No runtime caller sent
  a market order with a price, so the placeholder's raise never fired.
- **November 30 session review (on `fdf9d523b`):** clean. No errors, no
  restarts, four entries, two rule exits, one end-of-day exit
  (`eod-2026-11-30-AAPL-sell`, filled, no retry, no alert), flat at the
  close. No `PRETRADE_RISK_METRIC_UNAVAILABLE`. Rule exits carry
  `evidence_partition` on decision records but not on their TCA or ledger
  rows.
- **Owner decisions, November 30:** `claude/passive-limit-fix` may deploy
  after the December 1 close if that session is clean and its suite passes
  after the rebase onto this commit. Halt gaps wait until before real money.
- **In progress, not merged:** `claude/recording-fixes` (four recording
  defects; must not change orders sent) and `claude/entry-timing` (wake after
  each five-minute bar close, skip the repeated secrets fetch; built on the
  passive branch). Each needs review, a suite run and its own deploy decision.

## November 30: order-recording fixes (`claude/recording-fixes`, deployed December 1 in `3f15d2191`)

- **Scope:** bookkeeping only; the order sent, its client order id and every
  gate input are unchanged (a test pins the engine call for a passive limit
  entry, with and without a fallback price source). Twelve commits on top
  of `main` `0a2ea4548` (six from the first round, six from the review
  rounds).
- **TCA times:** `benchmark.submit_ts` is each order's own submit time and
  `benchmark.decision_ts` its decision time; the bar open and cycle clock
  are kept as `benchmark.bar_ts` / `benchmark.cycle_ts` (new rows only).
  `fill_latency_ms` deliberately stays on the cycle clock (the
  expected-capture cost model reads it), and the TCA replay refresh reads
  `cycle_ts` first. `arrival_benchmark` is always `decision` (the arrival
  price is the quote observed at the decision);
  `AI_TRADING_TCA_ARRIVAL_BENCHMARK` only ever moved `decision_ts` and is no
  longer read.
- **TCA matching:** pending rows resolve or stay open by order identity
  only. A passive reprice child (`<root>-prN`) resolves its root order's row
  through the chain root (`paper_sampling_reservation_root`, else the child
  id parsed by `passive_reprice_root_client_order_id`); the resolved row
  keeps the root's ids and records `filled_by_client_order_id`,
  `filled_by_order_id` and `fill_identity_basis=passive_reprice_root`. No
  longer read: `AI_TRADING_TCA_BACKFILL_SYMBOL_FALLBACK_{WINDOW_SEC,QTY_TOLERANCE}`,
  `AI_TRADING_TCA_FINALIZE_FILL_{MATCH_WINDOW_SEC,QTY_TOLERANCE}` and
  `AI_TRADING_TCA_ARRIVAL_BENCHMARK` (all still in the deployed `.env`,
  unread). `AI_TRADING_TCA_FINALIZE_FILL_EVENTS_MAX_ROWS` is still read.
- **First run after deploy:** the stale sweep finalizes exactly three
  long-stuck pending rows once as non-fills (MSFT sell 2026-10-16, MSFT buy
  2026-10-23, AAPL buy 2026-11-25; each was kept open by an unrelated
  same-size fill). Expect one `TCA_PENDING_NONFILL_FINALIZED` and one
  `TCA_PENDING_NONFILL_FINALIZE_RUNTIME` info log and a report-only
  stale-pending count up by 3 that day; no gate input changes.
- **OMS ledger:** `qty`/`limit_price` are the sent order's; when the broker
  reply carries no limit (dict replies lose it) the urgent-exit limit the
  netting path asked for is used with `limit_price_source=intent`,
  otherwise null. New keys `requested_qty` and `limit_price_source` mark
  new rows.
- **Decision-record spread:** `metrics.spread_bps` is the quoted spread when
  the order has a decision quote; without one `decision_log.py` may fill it
  from the shared runtime quote snapshot. The bar high-low range is
  `metrics.bar_range_bps`. Still falling back to the bar range without a
  quote: `decision_journal` `metadata.spread_bps`
  (`contracts/decisioning.py`), decision-event lineage
  (`oms/decision_events.py`) and the TCA row's own
  `spread_bps`/`decision_spread_bps`; the TCA field feeds the live cost
  model and so the pretrade spread threshold, so it is left alone (that
  path is idle today: `runtime/live_cost_model_latest.json` was last written
  2026-10-09 with status `warming_up`, older than the 1,440-minute max age,
  so the model supplies no thresholds). Offline
  reports reading `metrics.spread_bps` will see a step change at deploy.
  The liquidity regime, capacity throttle and no-quote pretrade spread
  check still use the bar range as a spread; not changed here.
- **Known limits (reprice chains):** once the root row is resolved, a later
  fill in the same chain returns `already_resolved`, so the chain's filled
  quantity is understated after a root partial fill followed by a child
  fill, or when two children fill. A child fill that arrives after the
  stale sweep has compacted or finalized the root row is not recorded on it.
- **Checks:** targeted tests, ruff and mypy on changed files; see the
  branch's last commit messages. Full suite,
  `agent_validate_changed.sh` and the release/config-hash check not run.

## November 30: paper evidence review accepts allocated broker fees (`main` = `5c4368394`)

- **Merged, offline only, not deployed:** the running bot stays on
  `fdf9d523b`; nothing in this change is on a runtime path. Full suite on
  `5c4368394`: 7,005 passed, 2 skipped. Release check passes both phases,
  config hash unchanged (`043df350…`).
- **Why:** the paper broker posts fees only as daily activities (about 01:10
  UTC the next day), so no paper fill ever carried a fee and no session
  reconciled. `paper_evidence_review.py` now attaches the broker's allocated
  daily fee per order, in memory only, under the label
  `broker_activity_allocation`, and only when accounting is compared, the
  allocation is complete and broker and local quantities match. Rule dated
  2026-11-30 in `docs/OPERATIONS.md`.
- **Result on a copy of real data:** `evidence_pending` to `review_complete`;
  33 of 33 paired orders net-validated; 18 of 18 sessions reconciled. The
  net-cost check covers paired orders only (224 account fills unpaired).
- **Scorecard, by owner decision (November 30):** a fresh completed paper
  review may clear `paper_session_evidence_pending`. The scorecard status
  stays `evidence_pending`; `untouched_evaluation_not_performed`,
  `verified_total_execution_costs_unavailable` and
  `complete_causal_execution_chains_unverified` still hold. The real-money
  gate is unchanged.
- **Limits:** a review run before about 01:20 UTC the next day shows that
  session pending; `scheduled_evidence_verification.py` reconciles raw fills
  and still reports the fee gap.
- **Waiting, not merged:** `claude/cleanup-batch5` + `claude/cleanup-batch6`
  (deploy approved for after the November 30 close if the session is clean),
  `claude/slippage-placeholder-removal` and `claude/passive-limit-fix`
  (deploy decisions pending). All need a rebase onto this `main`.

## November 29 (afternoon): watchdog and end-of-day exit fixes deployed (`fdf9d523b`)

- **Running bot:** `fdf9d523b` since 15:54 UTC November 29 (Sunday, market
  closed, flat at deploy). Config hash unchanged (`043df350…`). Full suite on
  `fdf9d523b`: 6,972 passed, 2 skipped. Release check passes both phases.
  First four minutes: no restarts, health `healthy`, no errors, no
  end-of-day or watchdog alert while the market is closed.
- **Watchdog (`decision_loop_watchdog.py`):** a stall alert counts as sent
  only after the send returns, so a failed send is retried on the next check;
  the check loop catches the listed runtime failures plus `CalendarError`;
  any other failure ends the thread with `ALERT_DECISION_LOOP_WATCHDOG_DIED`
  and health reports `monitored: false`. No blanket catch, by owner decision.
- **End-of-day exit (`execution_flow.py`):** a closing order that ends
  unfilled is retried under a numbered id (`eod-{date}-{sym}-{side}-2`, …),
  counted from durable state and capped at ceil(lead/60) attempts; a retry
  subtracts open closing orders; a position that flipped side raises an
  alert. `check_eod_positions_after_close` runs from the closed-market branch
  of `run_cycle` and emits `ALERT_EOD_FLATTEN_INCOMPLETE | stage=window|after_close`
  once, with `open_positions` and `reasons` as the first fields. End-of-day
  exits carry the paper-sampling evidence label.
- **Tests added:** `tests/execution/test_eod_exit_replay.py`,
  `tests/monitoring/test_decision_loop_watchdog_cadence.py`,
  `tests/core/test_netting_exit_account_limits.py`.
- **Reviews:** watchdog, merge as is. End-of-day, merge after fixes (twice);
  all confirmed defects fixed. The last two small edits (alert field order,
  single clock read) are covered by tests but were not re-reviewed.
- **Known gaps, not fixed:** a restart after midnight or over a weekend is
  not picked up by the post-close check; broker reads failing all evening
  give warnings only; a narrow over-cover when the engine's own cover order
  is not yet listed; a halted bot alerts every evening. Unproven against the
  real broker: Alpaca "order not found" payloads, and order/position
  consistency straight after a fill.
- **Check on Monday November 30:** no `PRETRADE_RISK_METRIC_UNAVAILABLE`
  after the first order attempt; no `ALERT_DECISION_LOOP_WATCHDOG_DIED`; any
  `ALERT_EOD_FLATTEN_INCOMPLETE` or numbered `eod-…-2` order id means the
  new path ran and should be read in full.
- **Rollback:** stop, `git checkout --detach b845686f2`, restore
  `runtime/release_spec.b845686f2.bak.json`, start.
- **Not yet exercised:** none of `768800ff5`, `541e4b1bf`, `9cf38e878`,
  `b845686f2` or `fdf9d523b` has traded a session.
- **Findings from the November 29 read-only reports (no code changed):**
  paper evidence review has 0 pairs because records are rejected as
  `paper_account_identity_unverified`; sampling orders are submitted
  300–390 s after bar close; some fills sit outside the recorded limits; one
  TCA row never finalised; sampling symbols are hard-coded AAPL/AMZN/MSFT at
  about 2.5 round trips a session.
- **Parked, not merged:** `claude/earnings-trial-runner` (`9404afaff`, local
  only, nothing registered) until Sharadar data is available.

## November 29: account loss and drawdown limits applied at the netting prelude, deployed (`b845686f2`)

- **Running bot:** `b845686f2` since 04:45:18 UTC November 29 (Sunday, market
  closed, flat at deploy), no restarts, health `healthy`, no errors in the
  first four minutes. Config hash unchanged (`043df350…`). `b845686f2` is a
  merge commit; it differs from the tested commit `089201a37` only by this
  file. Full suite on `089201a37`: 6,876 passed, 2 skipped. Independent
  review: merge as is.
- **What a test now proves:** on the previous code the submit check
  (`submit_order_runtime`) already blocked a netting entry at each of the
  three limits (6% intraday drawdown, 5% daily loss, $150 daily loss) and let
  exits through. The limits were never off; only the first check lacked the
  figures (`tests/core/test_netting_pretrade_account_risk.py`).
- **Deployed:** `account_risk_metrics` moved to `execution_guards.py`; the
  netting prelude reads the account once per order and applies the limits;
  the submit check reuses that reading (`account_risk` kwarg, popped before
  anything else) and reads the account itself when none is supplied. The
  warning is now `PRETRADE_RISK_METRIC_UNAVAILABLE | metric=<m>` so the
  message throttle cannot fold metrics together.
- **Behaviour differences, both only when a limit is breached:** an
  over-limit entry is blocked before it takes an order-pacing slot (so it no
  longer eats the per-symbol rate limit), and the intraday equity peak is
  updated for every order reaching the prelude (drawdown equal or higher).
  The block is recorded at stage `precheck` and no longer counts as an
  attempted order.
- **Check on Monday November 30:** after the first order attempt there should
  be no `PRETRADE_RISK_METRIC_UNAVAILABLE` line. If one appears the prelude
  did not get the account figures in production and the fix is inert.
- **Rollback:** stop, `git checkout --detach 9cf38e878`, restore
  `runtime/release_spec.9cf38e878.bak.json`, start.
- **Not yet exercised:** none of `768800ff5`, `541e4b1bf`, `9cf38e878` or
  `b845686f2` has traded a session.

## November 28 (evening): legacy `bot_engine.main()` path and callerless code removed and deployed (`9cf38e878`)

- **Running bot:** `9cf38e878` since 17:55:02 UTC November 28 (Saturday,
  market closed, flat at deploy), no restarts, health `healthy`, no errors in
  the first four minutes. Config hash unchanged (`043df350…`). Full suite on
  this commit: 6,861 passed, 2 skipped.
- **Deployed (`93ae9fb70`, 2,417 lines with tests):** the legacy
  `bot_engine.main()` entry point and `__main__` block (nothing documented,
  packaged or tested ran it; the service starts through `ai_trading.main`),
  with `run_main_startup_runtime`, `configure_main_runtime_jobs`,
  `initial_rebalance_runtime`, `schedule_run_all_trades_runtime` and helpers
  in `startup_runtime.py`; `adaptive_risk_scaling`; `bot_engine.fetch_sentiment`
  and its private caches and constants (the canonical
  `ai_trading/analysis/sentiment.py` stays); `is_high_vol_regime`,
  `is_high_vol_thr_spy`, `_VOL_STATS`; `execute_entry` and its wrapper,
  `get_take_profit_factor`, `scaled_atr_stop`, `SLICE_THRESHOLD`;
  `regime_model`, `REGIME_MODEL_PATH`. The shadow trade-updates stream helpers
  used by `ai_trading/main.py` stay.
- **Review:** independent review confirmed the production removal and found
  three tests in `tests/test_integration_robust.py` that only patched the
  removed `main`; deleted in `9cf38e878`.
- **Rollback:** stop, `git checkout --detach 541e4b1bf`, restore
  `runtime/release_spec.541e4b1bf.bak.json`, start.
- **Not yet exercised:** none of `768800ff5`, `541e4b1bf` or `9cf38e878` has
  traded a session. The first is Monday November 30 (14:30 UTC).
- **Callerless code, state after cleanup batches 5 and 6:** the bot_engine
  functions listed here before (`update_bot_mode`, `check_disaster_halt`,
  the two meta-learning optimizers and the rest) were removed in batch 5,
  which also corrected `docs/OPERATIONS.md` and `.env.example`. Batch 6
  removed the bot_engine order-slicing wrappers, `audit_positions`,
  `set_halt_flag`, the market-calendar helpers and 26 unused constants and
  helpers. Still without a caller outside tests, verify each before
  removing: in bot_engine `maybe_rebalance`, `_parse_local_positions`,
  `simple_calculate_macd`, the write-only `_RUNTIME_READY` and the unread
  module global `RUN_HEALTHCHECK`; in execution_flow `pov_submit` and
  `vwap_pegged_submit`; `run_reference_reconciliation_once`. The hash-based
  slippage block in `live_trading.py` `execute_order` was removed on the
  owner's decision (branch `claude/slippage-placeholder-removal`): it invented
  slippage from `hash(symbol)` and could raise on a priced market order. The
  simulation engine's `SLIPPAGE_THRESHOLD_EXCEEDED` in `engine.py` is separate
  and unchanged.
- **`PRETRADE_RISK_METRIC_UNAVAILABLE` explained:** every netting order is
  pre-trade checked twice. The first check (`netting_submit_prelude.py`) has
  no account drawdown or daily-loss values, skips those three limits and logs
  the warning once per process. The second (`submit_runtime.py`,
  `_account_risk_metrics`) computes them and applies the limits. Read from
  code; not yet proven by a test. A fix with an end-to-end test is in progress
  on `claude/pretrade-risk-prelude` (not merged).
- **Exit order labels:** the November 27 exits carry
  `evidence_partition: rule_paper_sampling` on their decision records. TCA and
  fill rows carry no label for any order. Exits with no labelled proposal
  (end-of-day flatten, stop, backstop) were not checked.

## November 28: never-written regime field and second ring of dead signal code removed and deployed (`541e4b1bf`)

- **Running bot:** `541e4b1bf` since 03:23:16 UTC November 28 (Saturday,
  market closed, flat at deploy), no restarts, health `healthy`, no errors in
  the first four minutes. Config hash unchanged (`043df350…`). Full suite on
  this commit: 6,896 passed, 2 skipped. Independent review: merge as is.
- **Deployed, commit 1 (`d9a82fbcf`):** `BotState.current_regime` and its
  never-called writer `check_market_regime` are gone, with `detect_regime_state`,
  `_market_breadth` and `_regime_allows_trading`. The field had not been
  written on the netting path since `755709bcd` (February 13, 2026). By the
  owner's decision the recorded value is kept: non-submitted decision records
  and the exit-pressure context still carry `"sideways"`, now from
  `RECORDED_MARKET_REGIME_LABEL` in `ai_trading/core/constants.py`. It is a
  fixed historical label, not a detected regime. Submitted records still carry
  the regime signal profile (`"conservative"`). Dropping the field from
  non-submitted records would be a separate change that needs the owner's word.
- **Deployed, commit 2 (`541e4b1bf`):** the `SignalManager` class and its
  context attributes, `_fetch_sentiment_ctx` and helpers, the six-hourly
  `update_signal_weights` job, the `bot_signals_evaluated_total` metric (it is
  no longer on `/metrics`), `get_regime_signal_routing_enabled` (the Settings
  field stays), `meta_learning.core.load_global_signal_performance`,
  `composite_signal_confidence`.
- **Correction to the November 27 notes:** the six-hourly weights job and
  `update_bot_mode` were only ever scheduled from `bot_engine.main()`, which
  the service (`python -m ai_trading`) never runs. Neither was a running job,
  and no reader of the frozen field affected trading.
- **`.env`:** `AI_TRADING_REGIME_SIGNAL_ROUTING_ENABLED` removed after the
  release check passed without it (1,607 lines). The running process started
  with the line still present; the hash is the same either way.
- **Rollback:** stop, `git checkout --detach 768800ff5`, restore
  `runtime/release_spec.768800ff5.bak.json`, start.
- **Not yet exercised:** neither this commit nor `768800ff5` has traded a
  session. The first is Monday November 30 (14:30 UTC).
- **Open at the time (see the evening section):** `PRETRADE_RISK_METRIC_UNAVAILABLE` (drawdown,
  `gate_not_enforced_for_order`) logged once on November 25 and once on
  November 27. Exit orders were not matched to a `rule_paper_sampling` label
  in the November 27 review.
- **In progress (not merged):** `claude/earnings-trial-runner` (runner, draft
  contract, and the decision sheet with the owner's November 26 approvals;
  nothing registered; waits on Sharadar data).

## November 27: unreachable `SignalManager.evaluate` path removed and deployed (`768800ff5`)

- **Deployed 22:54:39 UTC November 27** (market closed, flat). Config hash
  unchanged. Full suite: 6,888 passed, 2 skipped. Independent review: merge
  as is.
- **Removed:** `SignalManager.evaluate`, `evaluate_signal_and_confirm`, the
  per-indicator `signal_*` methods, the signal weight loader, the meta seed
  helpers and the bot_engine `load_global_signal_performance` (1,655 lines,
  with the tests that covered only them).
- **`.env`:** nine unread `AI_TRADING_META_*` weighting names removed.
- **Rollback from this commit:** stop, `git checkout --detach 892b254f4`,
  restore `runtime/release_spec.892b254f4.bak.json`, start.
- **November 27 session on `892b254f4` (half day):** clean. Backstop armed on
  the first cycle for every new position, the paper parity flag cleared, the
  stall alert stayed quiet, the bot ended flat. The end-of-day exit was not
  exercised (positions closed on reversals).

## November 26: backstop first-cycle fix and paper-only parity flag scoping deployed (`892b254f4`)

- **Running bot:** `892b254f4` since 04:46:07 UTC November 26 (market closed,
  flat at deploy), no restarts, health `healthy`. Config hash unchanged
  (`043df350…`); only the commit changed in the release spec. Full suite on
  this commit: 6,912 passed, 2 skipped.
- **Deployed:** the position backstop takes a new position's entry basis from
  the broker rows the current cycle already read (at most 600 s old), so it
  arms on the first cycle that sees the position; the fill-to-next-cycle gap
  (up to about 96 s) remains. In paper only, the attention flag
  `replay_live_parity_gate_failed` is withheld when the economics check
  (`replay_counterfactual`) is the sole, fully evidenced failure; the gate,
  readiness and the real-money entry block are unchanged (see
  `docs/OPERATIONS.md`).
- **Expected:** the parity flag shows after any restart until the first
  open-market cycle publishes its record, then clears. `/control-plane` and
  the standalone health process still show it.
- **Rollback:** stop, `git checkout --detach 11fe01837`, restore
  `runtime/release_spec.11fe01837.bak.json`, start.
- **Not yet traded:** none of the code deployed since the November 25 close
  has traded a session; first is Friday November 27 (half day, closes
  18:00 UTC). Check then: `POSITION_BACKSTOP_ARMED` on a new position's first
  cycle, the parity flag clearing, no `ALERT_DECISION_LOOP_STALLED`.
- **Owner still to do:** install the packaged unit (commands in the next
  section).
- **In progress (not merged):** `claude/earnings-trial-runner` (offline runner
  and draft contract; nothing registered; owner decision sheet being
  prepared).

## November 25 (late): leftover model code removal and liveness alert fix deployed (`11fe01837`)

- **Running bot:** `11fe01837` since 23:27:28 UTC November 25, no restarts,
  health `healthy`. Config hash
  `043df3509073df05038c8731f2eb48363e004687934c0c85a941ba921260a738`
  (owner approved). Full suite on this commit: 6,838 passed, 2 skipped.
- **Deployed:** `signal_ml`, `ai_trading/model_loader.py`, their helpers and
  the `strict_model_loading` ConfigSpec removed; `AI_TRADING_MODEL_MODULE`
  removed from the packaged unit and `start.sh`; RL liveness alert at error
  level; Slack "Signal age" line without ML.
- **Rollback:** stop, `git checkout --detach 92dddb269`, restore
  `runtime/release_spec.92dddb269.bak.json`, start.
- **`.env`:** six unread names removed (1,617 lines). Release check passes.
- **Owner still to do:** install the packaged unit once
  (`sudo install -m 0644 /home/aiuser/ai-trading-bot/packaging/systemd/ai-trading.service /etc/systemd/system/ai-trading.service`,
  `sudo systemctl daemon-reload`, `sudo systemctl restart ai-trading.service`).
  After that, a rollback to code older than step 2 needs the old unit back.
- **Not yet traded:** first session on this code is Friday November 27
  (half day, closes 18:00 UTC).
- **In progress (owner approved, not merged):** `claude/parity-flag-scope`
  (paper-only display scoping of `replay_live_parity_gate_failed`),
  `claude/backstop-basis` (arm the backstop on a new position's first cycle),
  `claude/earnings-trial-runner` (offline runner; nothing registered).

## November 25 (evening): day-sleeve step 2, slippage-spec removal and loop-stall alert deployed (`92dddb269`)

- **Running bot:** `92dddb269` since 22:33:59 UTC November 25, no restarts.
  Config hash `c635a50662cdfbb4a7a0ad6b2af414a11eaca6697edc3267ae63975aaf232fc7`
  (was `3084db64…`; owner approved). Health `healthy`; only flag
  `replay_live_parity_gate_failed`. `decision_loop.monitored: true`,
  threshold 900 s. Paper burn-in counters reset on a config hash change.
- **Deployed:** legacy startup model load and ML liveness leg removed; release
  check no longer pins a model (`--models-root` ignored, logged as
  `RELEASE_IDENTITY_MODELS_ROOT_IGNORED`); `marketable_limit_slippage_bps` and
  `warn_if_model_missing` ConfigSpecs removed; alert-only decision-loop
  watchdog (`DECISION_LOOP_STALLED`, `docs/OPERATIONS.md`).
- **Validation:** full suite on `92dddb269`: 6,874 passed, 2 skipped. Release
  check passed both phases. Bot was flat at the stop.
- **Rollback:** stop, `git checkout --detach 7ade302ee`, restore
  `runtime/release_spec.7ade302ee.bak.json`, start.
- **Installed systemd unit is still the old one** (passes `--models-root`).
  New code runs under it. Owner installs the packaged unit once, after the
  model-leftovers deploy (that branch edits the unit again). The new unit does
  not start code older than step 2.
- **`.env`:** `MARKETABLE_LIMIT_SLIPPAGE_BPS` and
  `AI_TRADING_ML_SIGNAL_MAX_AGE_SECONDS` removed (1,623 lines).
  `AI_TRADING_ML_SHADOW_ENABLED` must stay on: it gates the pre-rank quote
  refresh (feeds the de-risk gate) and the per-cycle pre-rank snapshot row.
  A rename was considered and dropped.
- **Session November 25 on `7ade302ee`:** clean. `rule_paper_sampling` labels on
  all orders; `POSITION_BACKSTOP_ARMED` seen for the first time (AMZN, MSFT).
  A new position is unarmed (`no_basis`) for one cycle until the broker-sync
  snapshot includes it.
- **Merged to main, test only:** SLO monitor isolation fix
  (`tests/monitoring/test_slo_institutional.py`).
- **Built, not merged, not deployed:**
  - `claude/liveness-alerts` (`e1531bf32`): RL liveness alert at error level;
    Slack "Signal age" line without ML. No config change.
  - `claude/model-leftovers` (`fc28964c5`): removes `signal_ml`,
    `model_loader`, helpers, `strict_model_loading` ConfigSpec and
    `AI_TRADING_MODEL_MODULE` from the unit and `start.sh`. Reviewed; changes
    the config hash; full suite not yet run. After its deploy these `.env`
    names can go: `AI_TRADING_REQUIRE_ML_MODEL`,
    `AI_TRADING_ML_USE_REGIME_THRESHOLDS`, `AI_TRADING_MODEL_MANIFEST_PATH`,
    `AI_TRADING_ML_SHADOW_MODEL_MODULE`, `AI_TRADING_ML_SHADOW_MODEL_PATH`,
    `AI_TRADING_MODEL_MODULE`.
- **Open owner decision:** `replay_live_parity_gate_failed` is permanently on
  because its economics check (250 samples, positive net edge) cannot pass
  with only the rule sampler; all parity checks pass. Proposal: in paper, raise
  the flag only for parity/freshness/contract failures and report economics
  separately; gate semantics for real money unchanged.
- **Research:** earnings draft `d60cc5a60` on `claude/earnings-trial-runner`
  (unregistered). Owner delegated the "distinct" ruling: stands on condition
  that out-of-basket entries pass on their own. Desk comparison ranked
  earnings first (about 8–12% pass chance on full-history data), dividend
  ex-date run-up second. Nothing registered; waits on Sharadar data
  (reminder December 3).

## November 25: exit-order fixes, day-sleeve step 1 and readiness block deployed (`7ade302ee`)

- **Running service:** `7ade302ee` since Wed Nov 25 00:30 UTC (closed, flat,
  no open orders), owner-approved. Config hash unchanged (`3084db64...`);
  `release_identity` pre-check passed both phases on this commit.
- **Carries:** `claude/exit-order-gaps`, `claude/day-sleeve-retire` (step 1)
  and `claude/readiness-no-strategy`, described in the next section, which
  were merged after it was written.
- **Readiness block:** `paper_sampling.qualified_strategy_available()`
  returns False in code (not an env var or ConfigSpec).
  `live_capital_readiness` always adds the blocking reason
  `no_qualified_strategy`; the `paper_only` status no longer appears.
  `daily_research_pipeline._trade_allowed` does not read it (owner decision:
  left alone).
- **Pre-deploy:** full suite on this commit: 6,852 passed, 2 skipped, 8
  failed. The 8 (`tests/scripts/test_research_automation_script.py`,
  `tests/tools/test_runtime_backup_sync.py`) run `./venv/bin/python` and
  failed only because the worktree had no `venv` link; with the link, all
  17 tests in those files pass. Independent pre-deploy review: no blocking
  finding. A new worktree needs `ln -s /home/aiuser/ai-trading-bot/venv venv`.
- **Startup:** all four markers, no tracebacks, `NRestarts=0`. `/healthz`
  is now `healthy`; `operating_mode.mode` is `paper_rule_sampling`,
  `strategy_state` `no_qualified_strategy`. `required_model_stale` and the
  `day_sleeve_model` key are gone; `replay_live_parity_gate_failed` stays.
- **Rollback:** stop, `git checkout --detach 1553f2b60`, restore
  `runtime/release_spec.1553f2b60.bak.json`, start.
- **First session (Nov 25) to check:** orders carry the
  `rule_paper_sampling` label; `POSITION_BACKSTOP_ARMED` per position;
  any `PENDING_CANCEL_HOLD_LONG`; closing-order fills.
- **`.env` names now unread (not yet removed, needs the owner's say):**
  `AI_TRADING_DAY_SLEEVE_ML_ENABLED`, `AI_TRADING_DAY_SLEEVE_ML_BLEND_WEIGHT`,
  `AI_TRADING_HEALTH_REQUIRE_DAY_SLEEVE_MODEL`,
  `AI_TRADING_PAPER_ALLOW_SHADOW_MODEL`,
  `AI_TRADING_PAPER_SAMPLING_STALE_MODEL_DIAGNOSTICS_ENABLED`, and the
  pending-new replace/ladder/hard-timeout names listed in
  `docs/OPERATIONS.md`.
- **Next:** day-sleeve step 2 (legacy `trained_model.pkl` load, release-check
  model pin, unit `--models-root`) needs a unit install by the owner.

## November 24: main deployed (`1553f2b60`)

- **Running service:** `1553f2b60` since Tue Nov 24 21:07 UTC (closed, flat,
  no open orders), owner-approved. Adds the unread-settings cleanup
  (`745096a46`), the docs accuracy pass and the `POSITION_BACKSTOP_ARMED`
  log line. Config hash is now `3084db64...` (owner-approved Nov 23;
  `release_identity` pre-check passed both phases on this commit).
- **Deploy order is stop-first:** back up the spec, stop the service, check
  out the commit, edit SHA and hash in the spec, start.
- **Pre-deploy:** full suite on this tree: 6,833 passed, 2 skipped. Session
  on `03344e00b` was clean: 0 restarts, no tracebacks, one ERROR line
  (`MODEL_REGISTRY_STALE`, expected). Six orders: MSFT buy unfilled; AAPL
  buy and sell filled; AMZN two buys part-filled (1 share each), one sell
  of 2 filled. Both closing orders filled in 11-14 s. No
  `POSITION_BACKSTOP` line all session.
- **Startup:** `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`,
  `BROKER_SYNC`, `DrawdownCircuitBreaker initialized`; no errors or
  tracebacks in the first four minutes; `NRestarts=0`; `/healthz` degraded
  only for `required_model_stale` (unchanged).
- **Rollback:** stop, `git checkout --detach 03344e00b`, restore
  `runtime/release_spec.03344e00b.bak.json` (old SHA and hash
  `49f5e469...`), start. `API_HOST` is gone from `.env`; `03344e00b` still
  has that spec, so re-run the `release_identity` pre-check before relying
  on the old hash.
- **Wednesday Nov 25:** first session that can show
  `POSITION_BACKSTOP_ARMED`; check that the stop arms for each position.
- **Operator `.env`:** 77 more unread names deleted on Nov 24 and
  `API_HOST` after this restart (1,635 lines). The two `.env.bak-*`
  backups were deleted at the owner's request, so the pre-Nov 23 hashes
  can no longer be reproduced from disk.
- **GitHub:** 103 stale remote branches deleted on Nov 23-24 (owner's
  request, no backups kept). Remaining: `main`, `gh-pages`,
  `claude/research-candidates`.
- **Built, NOT merged, NOT deployed:**
  - `claude/exit-order-gaps` (from `1553f2b60`): holds a symbol until the
    broker stops listing a cancelled order; part-filled closing orders
    reach the stale sweep; the real-money cancel suppression and the
    marketable-replace helper (incl. the 8 s order-TTL replacement) are
    removed; every pending-new policy cancels at the normal timeout.
  - `claude/day-sleeve-retire` (from `1553f2b60`): step 1 of retiring the
    day-sleeve model. Model serving removed; the rule scorer trades only
    under paper sampling, labelled `rule_paper_sampling`; otherwise
    positions are held (`NO_QUALIFIED_STRATEGY`) and only the backstop
    exits. Health reports the strategy state and drops
    `required_model_stale`. Step 2 (legacy `trained_model.pkl` load, the
    release-check model pin, the unit's `--models-root`) is a later deploy
    that needs a unit install.
  - Both edit `docs/OPERATIONS.md`; expect a merge conflict. Neither
    changes a ConfigSpec. Each needs the owner's yes to merge and deploy.
- **Shelved:** `claude/portfolio-manager-mode` is merged up with main but
  shelved by the owner (Nov 24). Do not resume it unless told. It has an
  unfixed snapshot-freshness skip under `live_portfolio`.
- **Real-money preconditions still open:** no qualified strategy; the
  readiness tool has no explicit "no qualified strategy" reason (owner
  decision pending); broker behaviour for `position_intent` and long
  `pending_cancel` unverified; the durable intent store's handling of a
  re-sent close with a reused client id unverified.
- **Research:** a pre-earnings hypothesis is drafted, not registered. It
  waits on survivorship-free daily data and the owner's word.

## November 23: five-change deploy done (`03344e00b`)

- **Running service:** `03344e00b` since Mon Nov 23 21:47 UTC (closed,
  flat), owner-approved. Carries the full-close fix, exit pricing, breaker
  persistence, Phase 4 cleanup and the breaker health section. Config hash
  is now `49f5e469...` (owner-approved; derived by the `release_identity`
  pre-check, both phases, before the spec was edited). Paper burn-in
  counter reset.
- **Pre-deploy:** full suite on `03344e00b`, finder stripped: 6,836 passed,
  2 skipped, 0 failed. Session on `d22babac4` was clean: 0 restarts, no
  tracebacks, three acknowledged orders (AMZN buy cancelled unfilled; MSFT
  buy and sell).
- **Startup:** `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`,
  `BROKER_SYNC`, `DrawdownCircuitBreaker initialized`; no errors or
  warnings in the first four minutes; `NRestarts=0`. `/healthz` shows
  `drawdown_breaker` with `state: unknown`, `state_load: pending` (the saved
  file loads on the first equity reading of a market cycle; expect one
  `DRAWDOWN_BREAKER_STATE_LOAD_FAILED` `missing` warning then).
- **Rollback:** `git checkout --detach d22babac4`, restore
  `runtime/release_spec.d22babac4.bak.json` (old SHA and old hash
  `b46e8e82...`), restart.
- **Backstop not yet exercised:** on Nov 23 it saw the one position (MSFT)
  and logged `POSITION_BACKSTOP_UNARMED` (`no_basis`) once, ~90 s after the
  buy, before the broker snapshot carried an entry price. There is no
  marker when a basis later arrives, so the journal cannot show the stop
  was armed. The position closed by a normal exit 27 minutes later.
  Consider logging the first arming per position.
- **Tuesday Nov 24:** first session for exit pricing (compare closing-order
  fills with November's) and for the breaker state in `/healthz`.
- **Operator `.env`:** the 30 retired keys that were still set were deleted
  on Nov 23 at the owner's request (backup
  `.env.bak-20261123-pre-retired-key-removal`); `release_identity` still
  passes on `03344e00b` with the edited file. Takes effect at the next
  restart.
- **Merged, NOT deployed (`745096a46`, `claude/env-cleanup`):** 13 unread
  ConfigSpecs (incl. `api_host`), 19 Settings fields and 12 unused config
  exports removed. `main` is therefore ahead of the running service and its
  config hash is `3084db64...` (owner-approved Nov 23; derived by the
  pre-check on the merged tree). Deploy it with the next change that needs
  a restart: set `tested_commit_sha` and that hash together. Full suite on
  the merged tree: 6,832 passed, 2 skipped; decision baseline unchanged on
  the branch; independent review, no must-fix. After that deploy `API_HOST`
  can also be deleted from `.env`. Out-of-range values for the removed
  specs no longer stop startup.

## November 23: breaker health section merged; five-change deploy approved (`90df63509`)

- **Running service (at the time):** still `d22babac4`. Nothing was restarted.
- **Approved deploy (owner, Nov 23):** the restart after the close on Mon
  Nov 23 now carries five changes: the four in the next section plus the
  breaker health section. Same condition (clean session first), same
  approved config hash (`49f5e469...`; this change adds no settings).
- **Change (`claude/breaker-health`, 2 commits):** `/healthz` and `/health`
  gain an informational `drawdown_breaker` section (state, peak, drawdown,
  thresholds, `last_reading_at`, `state_load`, `last_write_failed`). It
  never changes `ok`, `status` or the HTTP code and omits the account id.
  `state` is `unknown` until the first equity reading of a market cycle
  loads the saved file; the section is `not_initialized` until the bot
  context is built, and always in the standalone health app. See
  `API_DOCUMENTATION.md`.
- **Validation:** full suite 6836 passed, 2 skipped; decision baseline
  unchanged (`02fa7cd4...`); independent review (no must-fix; follow-ups
  done); trip-and-restart probe on the final code. The follow-up commit had
  no second independent review.
- **Correction:** the exit-pricing section below says an unfilled closing
  order is never cancelled or repriced. That is wrong. A trace on Nov 22
  (no code written; branch `claude/exit-reprice` is empty) found: the
  pending-new timeout policy replaces a stale order 6 bps wider at 20 s and
  cancels by 90 s on paper (`live_trading.py`, `replace_widen` in `.env`);
  the stale sweep cancels any open order after 75 s in both modes
  (`pending_order_runtime.py`), and the next cycle resubmits at the current
  quote; a symbol with a resting order is dropped from the netting cycle.
  Neither mechanism fired between Nov 2 and Nov 22 (journal).
- **Real-money checklist (owner deferred these on Nov 23; resolve or accept
  before any real-money switch):** (1) the 75 s sweep does not confirm the
  cancel before the symbol is released, so after a failed sync a
  resubmitted sell is clipped only by a stale open-order index, and a short
  cover is not clipped against open buys at all; (2) the timeout policy
  refuses to cancel verified closing orders in real-money mode
  (`LIVE_CLOSING_ORDER_CANCEL_SUPPRESSED`) but the sweep cancels them;
  (3) a partly filled exit rests up to 15 minutes before the sweep takes
  it; (4) the paper replace helper prices off the old limit, skips pretrade
  and never reads the position. See also `docs/SUPPORTED_TRADING_PATH.md`
  on held replacements.

## November 22: breaker persistence and Phase 4 merged; four-change deploy approved (`7dffb1379`)

- **Running service:** still `d22babac4` (position backstop). Nothing was
  restarted.
- **Approved deploy (owner, Nov 22):** one restart after the close on Mon
  Nov 23, provided the backstop's first market session looks clean, carrying
  all four changes on main: full-close fix (`db356eb49`), exit pricing
  (`da2570eb4`), drawdown-breaker persistence and Phase 4 cleanup.
- **Config hash:** Phase 4 removes 12 ConfigSpecs, so `resolved_config_hash`
  goes from `b46e8e828ec2...` to
  `49f5e4697a4f298a1b12c21eac0be155211ba7d60e85ddb474310f402c3939a3`. The
  owner approved this change for this deploy. Re-derive the hash with the
  `release_identity` pre-check before editing `release_spec.json`; do not
  type it from this note. The paper burn-in counter resets on the first
  paper cycle after the restart (it gates real-money mode only).
- **Breaker persistence (`claude/breaker-peak`):** peak equity and tripped
  state are saved to `runtime/drawdown_breaker_state.json` and restored on
  start. First start logs one `DRAWDOWN_BREAKER_STATE_LOAD_FAILED`
  (`missing`) warning and creates the file. A breaker restored open logs
  critical `DRAWDOWN_BREAKER_RESTORED_OPEN` (a trading-stop marker for
  journal alerts). Once tripped (8%) and flat, entries stay blocked across
  restarts until the operator stops the service, deletes the file and
  restarts; the owner accepted this. See `docs/OPERATIONS.md`.
- **Phase 4 (`claude/phase4-cleanup`):** dead settings, state fields,
  globals and unreachable branches removed (44 files); the retired keys are
  listed in `docs/OPERATIONS.md` ("Retired Settings Keys"). The operator
  `.env` still sets 29 of them; they are ignored and can be deleted after
  the deploy without changing the hash.
- **Validation:** full suite on the combined tree 6815 passed, 2 skipped;
  decision baseline unchanged
  (`COMBINED_DECISIONS 02fa7cd460ac3c191209e944b762b63b480773dd1b48112f46378a5a72dee83a`);
  each branch independently reviewed (no must-fix), should-fixes done and
  the reviewers' probes re-run on the final code.
- **Not covered:** the breaker follow-up commits had no second independent
  review; breaker fields are not in the health payload yet; ~60 unread env
  keys and ~13 Settings fields were not proven dead and remain.
- **Monday checks before deploying:** order count back to 2-8, one
  `POSITION_BACKSTOP_STATE_LOAD_FAILED` (`missing`) warning, backstop
  markers, no errors.
- **Rollback after deploy:** `git checkout --detach d22babac4`, restore the
  spec backup (it holds the old SHA and the old config hash),
  `sudo systemctl restart ai-trading.service`. The breaker state file can
  stay; `d22babac4` does not read it.

## November 22: exit pricing merged, not deployed (`da2570eb4`)

- **Running service:** still `d22babac4` (position backstop). Nothing was
  restarted. The owner approved deploying this together with the full-close
  fix (`db356eb49`) as one restart after the close on Mon Nov 23, provided
  the backstop's first market session looks clean.
- **Change (`claude/exit-pricing`, 5 commits):** a protective exit or a full
  close ("urgent exit", decided once in `netting_symbol_cycle.py`) goes out
  as a DAY limit priced to fill: sell at bid - 10 bps, cover at ask + 10 bps;
  with no usable quote a protective exit uses the bar close moved 50 bps
  (`ai_trading/core/netting_exit_pricing.py`, marker
  `URGENT_EXIT_LIMIT_PRICE`). A full close is blocked (`PRICE_COLLAR_BLOCK`)
  when the touch is beyond the collar from the bar close; a protective exit
  follows the quote up to 10%, then falls back. Protective exits only: stale
  quote, missing quote and `SLIPPAGE_CEILING_BLOCK` waived. Urgent exits:
  execution-quality gate waived. Every waiver requires a reducing order
  (`exit_waivers` in `oms/pretrade.py`). `compute_current_positions` parses
  fractional quantities (`POSITION_FRACTIONAL_QTY_TRUNCATED`). No settings
  or ConfigSpec changes.
- **Evidence:** two read-only traces (limit price; order/position read
  timing) found no defect in the full-close fix. November TCA records: 28
  sells submitted, 28 filled (paper).
- **Validation:** full suite on merged main 6777 passed, 2 skipped;
  `agent_validate_changed.sh` on the branch; independent review (no
  must-fix; three should-fix, all done); reviewer's 144-case prelude and
  submission comparison re-run on the final code: trims, adds and entries
  identical to the pre-change main. Decision baseline reference is now
  `COMBINED_DECISIONS 02fa7cd460ac3c191209e944b762b63b480773dd1b48112f46378a5a72dee83a`
  (`exit_pricing2`); `dccac997...` no longer applies.
- **Not covered:** the last two commits had no second independent review;
  no run against the broker, so better fills are unproven until paper runs.
- **Left as is:** a crossed quote blocks every exit (`QUOTE_SANITY_BLOCK`);
  a remainder under one share is never exited; `portfolio/core.py` still uses
  `int(qty)`; sub-dollar names use a 0.01
  tick; quote age is measured from cycle start; real money: an unfilled
  closing order is never cancelled or repriced, and a failed post-submit
  sync leaves a stale open-order index for closing sells.
- **Crash alert:** installed Nov 22 (`OnFailure=` set, units match
  packaging); delivery not test-fired.
- **In progress (branches, not merged):** `claude/breaker-peak` (persist the
  drawdown breaker's peak and tripped state) and `claude/phase4-cleanup`
  (dead settings and code; one config-hash commit needing explicit owner
  approval at deploy).
- **Rollback after deploy:** `git checkout --detach d22babac4`, restore the
  spec backup, `sudo systemctl restart ai-trading.service`.

## November 21: full-close exit fix merged, not deployed (`db356eb49`)

- **Running service:** still `d22babac4` (position backstop). Nothing was
  restarted. Deploy of `db356eb49` is planned for after the close on Mon
  Nov 23, once the backstop's first market session looks clean (order count
  back to 2-8, backstop state loads); it needs the owner's go-ahead on the
  day.
- **Change (`claude/exit-gate-fix`, 8 commits):** an order that takes a
  position exactly to flat passes the entry-quality gates the way protective
  exits do (marker `CLOSING_EXIT_OVERRIDE`); partial trims, adds and entries
  are gated as before. A flip is cut to its exit leg before the gates run and
  the new side is judged from flat on a later bar. For protective exits and
  full closes, a soft throttle that rounds the order to zero no longer blocks
  it and the paper sampling floor no longer shrinks it. No settings changed;
  config hash untouched. Behaviour is in `docs/OPERATIONS.md`.
- **Evidence:** Nov 9-20 records had 8 blocked and 1 shrunk reductions, all
  full closes or flip exit legs. A 4,320-case differential against
  `00c2fa65c` (script in the session scratchpad, not kept) gave trims 864/864,
  adds, entries, holds and flats identical; protective exits differ only by
  the two fixes above.
- **Validation:** full suite on `db356eb49` 6,687 passed, 2 skipped. Decision
  baseline reference is now
  `dccac9978868dd3a7de64503e0e7a8c400eb2e97b5dddac833fe5ee80120975b`
  (`runs/exit_gate_fix_f6891059a`); the old `5bd1a138...` no longer applies.
- **Left as is:** `SPREAD_TOO_WIDE` (a bar-range measure) is bypassed for full
  closes; the thin cost multiplier still slices larger exits; hard risk blocks
  can still hold a full close; engine limit-price construction for exits and
  the timing of open-order versus position reads were not traced.
- **Research:** weak-close trial scored once and retired (Nov 21); its record
  and the opening-range trial are on main (`230906cb2`). Next direction is
  many individual stocks, waiting on a delisting-inclusive data source
  (Sharadar SEP preferred; Norgate needs Windows); the owner decides the
  subscription.
- **Still open:** the systemd `OnFailure` crash alert is not installed (two
  `sudo` commands in `docs/OPERATIONS.md`, owner to run).

## November 20: position backstop deployed (`d22babac4`)

- **Running service:** `d22babac4` since Fri Nov 20 21:24 UTC (market closed),
  owner-approved. It is `b0b2f8b59` (phase 3) plus the
  `claude/position-backstop` merge. Design and behaviour are in the position
  backstop section below and in `docs/OPERATIONS.md`.
- **As deployed:** 5% stop from the broker's average entry price, 5-session
  max hold, position cap from `max_portfolio_positions` (10 in the env), all
  as constants. Protective exits bypass the entry-quality gates, go out
  capped under the thin-order cap and on zero rolling volume, keep full size
  under soft throttles, and still respect halts, the kill switch, hard risk
  blocks, missing price and pretrade checks.
- **Phase 3's first session (Nov 20, on `b0b2f8b59`):** no errors beyond the
  standing `MODEL_REGISTRY_STALE`, no restarts, 89 decision records, 0 orders
  (every earlier session Nov 9-19 had 2-8). Only 8 long proposals that day
  against 13-28 on Nov 17-19, with the same gate set, so it reads as
  market-driven; not proven. Watch the order count on Nov 23.
- **Validation:** full suite on `d22babac4` after the close with the editable
  finder stripped: 6,489 passed, 2 skipped, 0 failed. `release_identity`
  passed both phases (config hash unchanged). Spec backup
  `runtime/release_spec.b0b2f8b59.bak.json` (SHA only).
- **Startup:** `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`,
  `DrawdownCircuitBreaker initialized`, `BROKER_SYNC` x3, 0 errors,
  NRestarts=0 after four minutes. `/healthz` 503 with only the preserved
  `required_model_stale` and `replay_live_parity_gate_failed`.
- **Not yet observed:** any backstop activity. The backstop loads on the
  first market-hours cycle (Mon Nov 23 14:30 UTC); expect one
  `POSITION_BACKSTOP_STATE_LOAD_FAILED` warning with reason `missing` then,
  and `runtime/position_backstop_state.json` once a position is held.
- **Not tested:** live-engine pricing and cancel/replace of an exit order;
  how often the stop would have fired historically.
- **Rollback:** `git checkout --detach b0b2f8b59`, restore the spec backup,
  `sudo systemctl restart ai-trading.service`.
- **Next:** stop entry-quality gates from blocking normal exits (owner
  approved as a separate change); phase 4 settings cleanup (config-hash
  change, needs explicit approval).

## November 19: legacy-path removal phase 3 deployed (`b0b2f8b59`)

- **Running service:** `b0b2f8b59` since Thu Nov 19 21:23 UTC (market closed),
  owner-approved. It is `d4803827b` (drawdown breaker) plus the
  `claude/legacy-path-phase3` merge. What phase 3 removed is in the phase 3
  section below.
- **Breaker's first session (Nov 19, on `d4803827b`):** normal. One error
  (the standing `MODEL_REGISTRY_STALE`), orders submitted, no restarts, no
  breaker trip.
- **Validation:** full suite on `b0b2f8b59` after the close with the editable
  finder stripped: 6,393 passed, 2 skipped, 0 failed. `release_identity`
  passed both phases against a scratch spec (config hash unchanged). Spec
  backup `runtime/release_spec.d4803827b.bak.json` (SHA only).
- **Startup:** `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`,
  `DrawdownCircuitBreaker initialized`, `BROKER_SYNC` x3, 0 errors, no import
  errors, NRestarts=0 after four minutes. `/healthz` 503 with only the
  preserved `required_model_stale` and `replay_live_parity_gate_failed`.
- **Not yet observed:** a market-hours cycle on this commit (first one is
  Fri Nov 20 14:30 UTC).
- **Rollback:** `git checkout --detach d4803827b`, restore the spec backup,
  `sudo systemctl restart ai-trading.service`.
- **Next:** position backstop (`claude/position-backstop`, built on phase 3,
  reviewed, full suite clean apart from a test this merge already deleted);
  deploy needs the owner's go-ahead.

## November 18: drawdown breaker deployed (`d4803827b`)

- **Running service:** `d4803827b` since Wed Nov 18 21:26 UTC (market closed),
  owner-approved. It is `8fca5a4b6` (phase 2 + Slack journal alerts) plus the
  `claude/netting-drawdown-breaker` merge and the Slack alert field fix
  (`current_drawdown` / `peak_equity`).
- **Breaker as deployed:** trips at drawdown >= 8% from the highest equity this
  process has seen, resets at <= 6.4% (`DRAWDOWN_RESET_FRACTION = 0.8`). While
  open, orders that add exposure are blocked (`DRAWDOWN_BREAKER_BLOCK`) and
  exits still go out. The sections below predate the reset margin; where they
  say "no recovery margin", this section wins.
- **Peak is in memory only.** It restarted from current equity at this
  restart. Persisting it across restarts is deferred by the owner ("later").
- **Validation:** full suite on `d4803827b` after the close: 6,660 passed,
  2 skipped, 0 failed. `release_identity` passed both phases against a scratch
  spec (config hash unchanged). Spec backup
  `runtime/release_spec.8fca5a4b6.bak.json` (SHA only).
- **Startup:** `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`,
  `DrawdownCircuitBreaker initialized`, `BROKER_SYNC` x4, 0 errors,
  NRestarts=0 after four minutes. `/healthz` 503 with only the preserved
  `required_model_stale` and `replay_live_parity_gate_failed`.
- **Not yet observed:** a market-hours cycle on this commit (first one is
  Thu Nov 19 14:30 UTC), and a real trip or reset.
- **Rollback:** `git checkout --detach 8fca5a4b6`, restore the spec backup,
  `sudo systemctl restart ai-trading.service`.
- **Next, each needing the owner's go-ahead to deploy:** phase 3
  (`claude/legacy-path-phase3`, full suite not yet run), then the position
  backstop (`claude/position-backstop`, in build).

## November 18: position backstop built, not deployed (`8bb0ec7ba`)

Branch `claude/position-backstop` from `f76f3c397` (phase 3 tip). Not pushed,
not merged, not deployed; no service restart.
- **What:** owner-approved safety backstops in the netting cycle
  (`ai_trading/core/netting_position_backstop.py`, constants only, no
  ConfigSpec/Settings/env change): 5% stop loss against broker
  `avg_entry_price`, maximum hold of 5 NYSE sessions, position cap on new
  openings at `cfg.max_portfolio_positions`. A fired backstop forces a flat
  target through the normal netting submission and locks the symbol until the
  next session open (`runtime/position_backstop_state.json`). Operator notes in
  `docs/OPERATIONS.md` ("Position Backstop").
- **Protective exit passes:** policy ablation, quarantine block mode, event
  blackout (also not re-raised to pretrade), adaptive sizing, approval soft
  blocks (net edge, spread, calibration, pacing, stale order), capacity
  throttle, portfolio optimizer; recorded as the original gate plus
  `PROTECTIVE_EXIT_OVERRIDE`. **Still respects:** halts (daily/weekly loss
  included), missing price, kill switch, bar dedup, participation cap,
  `LIQ_THIN_MAX_ORDER_BLOCK`, sell-to-available, duplicate intent, broker
  breakers, pretrade. Normal exits unchanged.
- **Not wired on purpose:** `state.position_entry_times` / `_position_opened_at`
  (would switch on the alpha time stop), `STOP_LOCK`, re-entry cooldown, the
  dead `AI_TRADING_LIVE_STOP_LOSS_BPS` / `AI_TRADING_MAX_POSITION_HOLD_SECONDS`.
- **Log markers:** per-symbol markers log as `MARKER | symbol=SYM`; the
  runtime log throttle drops identical messages within 5 s, so a bare marker
  lost every symbol after the first in a cycle. Journal alerts match the
  part before ` | `.
- **Decision parity:** phase-2 harness `backstop_412ffd8d0` and
  `backstop_8bb0ec7ba` give
  `COMBINED_DECISIONS 5bd1a138...dbdf0b192`; all six files identical to
  `post_phase2_4e9d951a1` (nothing arms in the harness).
- **Scenarios** (`/home/aiuser/ai-trading-baselines/backstop_scenarios`, a copy
  of the harness; runs 1, 2 and a third on `8bb0ec7ba` identical): stop fires on the AAPL dip, the
  exit sells 42 to 0 reduce-only one bar later (the arming bar was held by
  `LIQ_THIN_MAX_ORDER_BLOCK`), re-entry blocked the rest of the day, AAPL
  bought again next session; stop + kill switch: no orders, lock kept, one
  `EXIT_STALLED`; hold (constant 1): every held symbol exits on day 2's first
  bar, with `PROTECTIVE_EXIT_OVERRIDE` over `SPREAD_TOO_WIDE_BLOCK`,
  `NET_EDGE_FLOOR_BLOCK` and the capacity throttle; cap 2: never more than 2
  open, `POSITION_CAP_BLOCK` only on openings.
- **Validation:** 78 tests in `tests/test_netting_position_backstop.py`, 3 new
  in `tests/tools/test_journal_alerts.py`; `agent_validate_changed.sh
  --market-hours` (463 tests, live `/healthz`, incident snapshot); ruff, mypy,
  `typecheck_strict.sh`, vulture clean. Full suite after the close: 6465
  passed, 10 failed; 9 also fail on `f76f3c397` (research automation script,
  runtime backup sync, `test_issue_1_meta_learning_trigger_exists`), the tenth
  (an order-dependent short test of this branch) is fixed in `a82adfb07`.
- **Review follow-up (`1ea5dd677`, `80d1c98bf`, `bde6f5ec8`):** a protective
  exit is clipped to the thin-order cap instead of blocked (at least one
  share) and keeps its full size under approval soft throttles; a malformed
  store row drops only itself; a failed calendar lookup is not cached; a
  restart with a flipped side starts a `first_seen` episode; Slack sends one
  message per marker type listing symbols. Phase-2 baseline still
  `5bd1a138...`; scenario (a) now exits 34 of 42 on the arming bar and the
  last 8 one bar later (the thin-block delay is gone).
- **Zero-volume participation block (owner-approved, November 19):** a
  protective exit blocked only because rolling volume is zero or missing now
  goes out clipped to the thin-order dollar cap (at least one share), with
  `LIQ_PARTICIPATION_BLOCK` plus `PROTECTIVE_EXIT_OVERRIDE`; the thin rules do
  not clip it again. Positive-volume participation and normal orders are
  unchanged.
- **Still holds a protective exit:** positive-volume participation cap, hard
  risk blocks, a missing price and a missing quote (pretrade
  `DERISK_DATA_QUALITY_BLOCK`).
- **Next:** owner review, then a deploy decision. Check the release config
  hash before restarting (no ConfigSpec change was made).

## November 18: legacy-path removal phase 3 built, not deployed (`28292960e`)

Branch `claude/legacy-path-phase3` from `d4803827b` (main with the drawdown
breaker). Not pushed, not merged, not deployed.
- **Commits:** `e4910cda9` removes `ai_trading/position/` (no importer
  outside its tests); `877253b78` removes `core/trade_cycle.py` (reached only
  via `bot_engine.trade_logic`, which had no non-test caller), the
  `services.execution` trade-cycle and signal-order entry points, the
  `bot_engine` helpers only that cycle reached, their settings getters,
  `utils.base.validate_ohlcv`, `meta_learning.trigger_meta_learning_conversion`,
  `data/sanitize.py`, `data/corp_actions.py` and `portfolio/sizing.py`;
  `28292960e` removes the guards stale-symbol counter, `begin_cycle`,
  `end_cycle` and the worker's `guard_end_cycle` hook (`CYCLE_GATES` now logs
  only `shadow`).
- **Kept (live):** `submit_runtime.submit_order_runtime` and
  `services.execution.submit_order` (the netting submit path goes
  `bot_engine.submit_order` -> service -> runtime), `decision_journal`
  (used by `run_all_trades_execution`), `control_plane` (only its services
  label changed), `guards.shadow_active` (read by `live_trading`).
- **Size:** source 11 files deleted, 11 edited, 11,767 lines removed; tests
  31 files deleted, 34 edited, 8,553 lines removed (about 250 test functions).
- **Decision parity:** `phase3_28292960e` gives `COMBINED_DECISIONS
  5bd1a138...dbdf0b192` and `COMBINED_FULL 2ecc5ccd...32e877bb`; all six files
  identical to `post_phase2_4e9d951a1`. Coverage of the harness on
  `d4803827b` executed none of the removed functions or modules.
- **Validation (market open, so no full suite):** 462 targeted tests with the
  editable finder stripped; `agent_validate_changed.sh --market-hours`
  (295 tests, ruff, mypy, py_compile, live `/healthz`, incident snapshot);
  `typecheck_strict.sh`; `vulture --min-confidence 80`; import of all 446
  `ai_trading` modules from the worktree. No `CONFIG_SPECS`, Settings field or
  BotState field changed.
- **Phase 4 candidates (not touched):** BotState/BotContext fields and
  Settings fields that lost their only reader; live-env keys with no reader
  (`AI_TRADING_PROFITABILITY_GOVERNOR_*`, `AI_TRADING_FEED_RELIABILITY_*`,
  `AI_TRADING_PAPER_SAMPLING_*` trade limits); `circuit_breakers.manual_halt_trading`
  (no caller; breaker file is off limits); `guards.shadow_active` (no writer,
  always False); about 135 top-level functions already unreferenced before
  this phase; the `netting_enabled` ConfigSpec.
- **Note:** `ExecutionService.submit_order` raises
  `NonNettingLiveExecutionBlockedError` when the execution mode is `live`,
  and the netting pipeline submits through it. Paper is unaffected; review
  before any real-money switch.
- **Next:** owner review, full `pytest` after the close, then a deploy
  decision.

## November 17: drawdown breaker wired into the netting cycle, not deployed (`0e0abae3b`)

Branch `claude/netting-drawdown-breaker` from the phase 2 tip `8a3a07b18`.
Not pushed, not merged, not deployed; the running service is still `98f7b9d3b`.
- **Gap closed:** only the deleted legacy tail scored the drawdown breaker, so
  on the netting path it never saw equity and could not trip.
- **Change:** `_run_netting_cycle` calls `_score_drawdown_breaker` after the
  halt, market-closed, reconciliation and daily/weekly-loss returns. It feeds
  `DrawdownCircuitBreaker.score_account_snapshot` the execution engine's
  per-cycle account snapshot (`_get_account_snapshot`, already fetched by
  `start_cycle`; no extra broker call). `process_netting_symbol` applies the
  result after the stop lock, quarantine and kill switch: an order that
  increases exposure is recorded with gate `DRAWDOWN_BREAKER_BLOCK` and not
  submitted; a reducing order goes out; a reversal is cut to an exit and
  tagged `DRAWDOWN_BREAKER_REDUCE_ONLY`. It does not set `state.halt_trading`
  (that latches and stops exits). The gate is in `_NON_DISABLEABLE_GATE_NAMES`.
- **Logs:** `DRAWDOWN_BREAKER_TRIPPED` (critical), `DRAWDOWN_BREAKER_RESET`
  (warning), `DRAWDOWN_BREAKER_FEED_SKIPPED` (warning; equity missing,
  non-numeric, non-finite, zero or negative: state unchanged),
  `DRAWDOWN_BREAKER_ACCOUNT_SNAPSHOT_FAILED`, and once per day
  `DRAWDOWN_BREAKER_UNAVAILABLE` when the runtime has no breaker.
- **Thresholds with today's config:** `MAX_DRAWDOWN_THRESHOLD=0.08`. Trips at
  drawdown >= 8% from the highest equity this process has seen; resets as soon
  as drawdown is < 8% (the hard-coded `recovery_threshold=0.8` resolves to the
  same 8%, so there is no recovery margin). With the Nov 16 close equity of
  $81,655.06 as the peak, that is equity <= $75,122.65.
- **Restart:** the peak is in memory only and starts at the first valid
  reading, so a restart cannot trip it; it also closes an open breaker.
  `peak_equity.txt` (10000.0, Oct 18) is not read by the breaker.
- **Decision parity:** `breaker_0e0abae3b` gives `COMBINED_DECISIONS
  5bd1a138...dbdf0b192` and `COMBINED_FULL 2ecc5ccd...32e877bb`; all six files
  identical to `baseline_98f7b9d3b_run1`. The harness runtime has no breaker
  and no account snapshot, so this shows the cycle is unchanged when the
  breaker is absent; fed-and-closed and tripped cycles are covered by
  `tests/test_netting_drawdown_breaker.py` (44 tests).
- **Validation (market open, so no full suite):** 964 targeted tests passed
  with the editable finder stripped; `ruff check`, `mypy` on changed files,
  `scripts/typecheck_strict.sh`, `vulture --min-confidence 80` and
  `scripts/agent_validate_changed.sh --market-hours` passed. No `CONFIG_SPECS`
  change (`ai_trading/config/runtime.py` untouched).
- **Not covered:** full `pytest`; no service restart; no run against a real
  broker account object.
- **Open:** no recovery margin (flaps at the 8% line); state lost on restart;
  a cash withdrawal reads as drawdown. Sibling gaps not fixed: the
  acceptance-rate governor's symbol cap has no netting consumer, and
  `guards.begin_cycle` has no caller.
- **Next:** owner review with phase 2, full suite after the close, then a
  deploy decision.

## November 17: legacy-path removal phase 2 built, not deployed (`4e9d951a1`)
## November 17: legacy-path removal phase 2 deployed (`8a3a07b18`)

- **Deployed** Tue 21:29 UTC (closed, flat), owner-approved. Full `pytest` on
  `8a3a07b18`: 6,579 passed, 2 skipped, 0 failed. `release_identity` passed
  both phases with the unchanged config hash. Spec backup
  `runtime/release_spec.98f7b9d3b.bak.json`. First start:
  `IMPORT_PREFLIGHT_OK`, `ExecutionEngine initialized`, `BROKER_SYNC`, 0
  errors, NRestarts=0. Rollback: checkout `98f7b9d3b`, restore that backup,
  restart. Not yet observed: a market-hours session on this commit.
- The build notes below were written before the deploy.

Branch `claude/legacy-path-phase2` from main `783ec7d6f`. Not pushed, not
merged, not deployed; the running service is still `98f7b9d3b`.
- **Change:** `execute_run_all_trades_cycle` always runs the netting pipeline
  and no longer reads `netting_enabled`; the 509-line legacy tail is gone.
  Deleted with it: `core/strategy_cycle.py`, `core/prepare_run_runtime.py`,
  `core/position_risk_runtime.py`, `data/dynamic_universe.py`,
  `data/alpaca_screener.py`, and the legacy-only helpers in `bot_engine`
  (screening, legacy pricing, intent de-duplication, `_prepare_run`,
  `_process_symbols`, `run_multi_strategy`, `get_strategies`), `data/fetch`,
  `signals`, `utils/base`, `rl_trading/features`, `market/calendars`.
  Source: 17 files, 6,482 lines removed; tests: 56 files, 4,679 lines removed
  (25 test files deleted, 136 fewer collected tests in the changed files).
- **`run_trade()`** (`ai_trading/__main__.py`) now applies
  `_require_netting_pipeline` before its first cycle. It has a non-test
  caller, `scripts/runtime_artifacts_reset.sh`, so it was kept.
- **`STRATEGIES`** is no longer read and no strategy classes are loaded;
  `.env.example` and `docs/OPERATIONS.md` say so. Fifteen `.env.example` keys
  whose only reader was deleted were removed (screener, prepare/warm-up
  symbol limits, data-retry flatten, RL feature window, governor symbol cap).
- **Decision parity:** harness in `/home/aiuser/ai-trading-baselines/phase2_baseline`.
  `pre_phase2_783ec7d6f` and `post_phase2_4e9d951a1` both give
  `COMBINED_DECISIONS 5bd1a138...dbdf0b192` and `COMBINED_FULL 2ecc5ccd...32e877bb`,
  identical to `baseline_98f7b9d3b_run1` (372 cycles, 1,884 decision records,
  413 stub orders). The harness drives `_run_netting_cycle`; the cycle wrapper
  is covered by `tests/test_run_all_trades_execution.py`, including a new test
  that the cycle runs netting when the config says `netting_enabled=False`.
- **Validation (market open, so no full suite):** 1,161 targeted tests in 180
  files passed with the editable finder stripped; `ruff`, `mypy` on changed
  files, `scripts/typecheck_strict.sh`, `vulture --min-confidence 80`,
  `py_compile`, import of all 454 `ai_trading` modules from the worktree, and
  `scripts/agent_validate_changed.sh --market-hours` passed. No `CONFIG_SPECS`
  change; the resolved config hash is the same on both commits.
- **Kept, now without a runtime caller:** `ai_trading/position/` (2,589 lines,
  its only importer was a deleted legacy helper), `bot_engine.trade_logic`
  (bridge to the phase 3 chain), the allocator wiring, `guards.begin_cycle`,
  and the methods only the legacy cycle called (`DrawdownCircuitBreaker.update_equity`
  among them: the netting path never scored the drawdown breaker).
- **Not covered:** full `pytest` (run after the close); no service restart.
- **Next:** owner review and the full suite, then a deploy decision; decide
  on `ai_trading/position/`; phase 3 (`trade_cycle`, `services/execution`);
  phase 4 (the `netting_enabled` ConfigSpec, which changes the config hash).

## November 16: legacy-path removal phase 1 deployed (`98f7b9d3b`)

Branch `claude/legacy-path-phase1` (on top of `claude/unreachable-module-cleanup`).
- **Change:** `_fail_fast_env()` in `ai_trading/main.py` exits with
  `NETTING_DISABLED_UNSUPPORTED` when `netting_enabled` is false outside test
  mode; `_netting_pipeline_enabled()` and the root `conftest.py` no longer
  route tests to the legacy path by default. Seven legacy-path tests opt in
  with `AI_TRADING_NETTING_ENABLED=0`. No `CONFIG_SPECS` change; no legacy
  code deleted.
- **Monday session check of `fb2df3aee` (14:25-15:17 UTC):** normal; no new
  errors against Nov 12.
- **Validation:** full `pytest` 6,626 passed, 2 skipped, 1 failed
  (`tests/test_idempotency_cache_fallback.py::test_order_idempotency_cache_fallback`,
  the known frozen-clock failure, identical on `fb2df3aee`).
  `scripts/agent_validate_changed.sh --market-hours` passed.
- **Deployed** Mon 21:27 UTC (closed, flat), owner-approved. `release_identity`
  passed both phases with the unchanged config hash. Spec backup
  `runtime/release_spec.fb2df3aee.bak.json`. First start: `IMPORT_PREFLIGHT_OK`,
  `ExecutionEngine initialized`, `BROKER_SYNC`, 0 errors, NRestarts=0.
- **Rollback:** checkout `fb2df3aee`, restore that backup, restart.
- **Not covered:** `ai_trading/__main__.py::run_trade()` does not call the
  startup check (no non-test caller); handle in phase 2.
- **Next:** phase 2 (delete the legacy cycle) needs the owner's go-ahead and
  an offline replay before and after.

## November 15: two registered strategy trials run once each; both retired

Branch `claude/research-candidates`. Each trial was registered with the
owner's approval of plain-language rules, reviewed independently before its
single fit, and claimed once. Holdout unread; no orders; service untouched.
- `swing_reversal_trial_20261115`: retired. Long-only +12.0 bps per period
  over matched SPY at 5 bps, bootstrap lower bound -6.8, ahead in 5 of 10
  years. Record: `docs/RESEARCH_RESET_AMENDMENT_20261115_SWING_REVERSAL.md`.
- `intraday_momentum_trial_20261115` (SPY last half hour): retired. Long-only
  -1.55 bps per eligible day at 1 bp per side, negative before costs,
  positive in 1 of 10 years. Record:
  `docs/RESEARCH_RESET_AMENDMENT_20261115_INTRADAY_MOMENTUM.md`.
- Six strategies tested since the reset; none has a confident after-cost edge.

Older sections (through November 14, 2026): docs/archive/CODEX_HANDOFF_ARCHIVE_THROUGH_20261114.md
