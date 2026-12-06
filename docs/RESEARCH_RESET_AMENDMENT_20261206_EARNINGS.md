# Research reset amendment: December 6, 2026 (earnings announcement trial)

**Decision:** on December 6, 2026 the owner gave the explicit word "Merge the
earnings branch to main and register the trial with these values", after being
shown the eight points below. This authorizes one registered development trial,
`earnings_announcement_trial_20261206`, under the `registered_strategy_research`
allowance of the [November 14 review](RESEARCH_RESET_REVIEW_20261114.md). The claim
and the single scoring (`--fit`) each need the owner's separate word. Scheduled
training stays blocked, the holdout stays unscored, consumed budgets stay consumed
and the real-money gate is unchanged.

- Contract: `config/earnings_announcement_trial_campaign.json`, `status: registered`.
- Runner: `ai_trading/tools/earnings_preannouncement_trial.py`.
- Input tools: `earnings_trial_sharadar.py` (stock prices and the securities
  master), `earnings_trial_sharadar_funds.py` (the SPY benchmark),
  `earnings_trial_edgar_fetch.py` (EDGAR acquisition, run only on the owner's word),
  `earnings_trial_edgar.py` (filings), `earnings_trial_edgar_probe.py` (the IR1
  check) and `earnings_trial_manifest.py` (the data manifest), all under
  `ai_trading/tools/`.
- Ledger: `artifacts/earnings_announcement_trial_20261206/campaign_state.json`
  (git-ignored), in the main checkout `/home/aiuser/ai-trading-maintenance-main`,
  not in any removable worktree. The ledger is created with
  `experiment_ledger.register_campaign` after this commit reaches main.

## Hypothesis and scope

Liquid US common stocks earn a positive return, relative to the same universe held
equally at the same exposure, over the sessions leading into a scheduled quarterly
earnings release, up to and including the first session whose close reflects the
release.

The rule, in one sentence: for each stock in a monthly 500-name dollar-volume
universe, predict the next release's reaction session P from the company's own
past Form 8-K Item 2.02 filings; buy in the closing auction six sessions before P;
sell in the closing auction of the first session whose 15:45 decision sees the
actual release accepted on EDGAR; if no release has been accepted by five sessions
after P, sell then. Long-only, one version, 2 bps per side deciding.

Scoring runs from 2005-04-01 to 2025-12-31 (window B, full price history). The full
specification, its sources and the reasoning for every value are in
[the draft](drafts/EARNINGS_ANNOUNCEMENT_TRIAL_DRAFT.md) and
[the decision sheet](drafts/EARNINGS_TRIAL_DECISION_SHEET.md); the contract is the
draft contract with only the campaign id, the status, the authorization and the
owner's acceptance changed.

## How the values were decided

- **November 26, 2026:** the owner approved every recommendation in sections 1 and
  2 of the decision sheet.
- **December 5, 2026:** the owner delegated the section 3 decisions; they were
  settled by recommendation on December 5 and 6 and recorded in the decision
  sheet, each with its date.
- **December 5–6, 2026:** on the owner's word, a pre-registration download was run
  under a placeholder contract that is never used for this trial. Only availability
  counts were seen (files, filings, headers, companies, dates and times). Prices were
  used only as the universe rule ranks them (as-traded close and volume, to list the
  companies to fetch); no return or other outcome was computed. IR6, IR7 and IR8 were
  set after those counts.
- **December 6, 2026:** the owner accepted the eight points below and gave the word
  to register.

## The eight points the owner accepted

1. The securities master is dated existence with last-recorded attributes: each
   security's last recorded category, exchange, ticker, CIK and sector apply over
   its whole priced life. This can favour the strategy; the limitation is written
   into every audit, preflight, report and the claim's evidence signature.
2. A filing accepted after 17:30 New York time is treated as visible at 06:00 on the
   next federal business day. The dissemination fact is unverified; the reading can
   only delay visibility.
3. Two qualifying filings are left out because their header has no acceptance time.
   Limits: at most 0.0001 of distinct qualifying accessions and at most 1 per
   company, set after availability counts only. A missing header is not tolerated.
4. Co-registrant filings are kept under every CIK they are filed under; one release
   can yield two events in related securities.
5. A security is never held by two events at once (a scheduler guard, inert on this
   data).
6. Timing checks: at least 0.15 of acceptances in 16:00–18:00, at most 0.30 in
   11:00–14:00, at most 0.01 unexplained offsets between the submissions file and
   the filing header, and at most 0.10 of filings accepted after their period of
   report.
7. At least 19 supported years are required; about 20 are expected.
8. The adjusted prices were computed in December 2026, so their adjustment factors
   reflect corporate actions through the holdout period, although no price row after
   2025-12-31 is on disk.

## What registration does not do

It claims no trial, runs no fit, reads no holdout row and computes no return. It
grants no promotion, runtime or real-money authority. It does not change
`enabled`, the holdout dates, the paused work or the real-money gate.

## After registration

1. The ledger is created at the location above.
2. The Sharadar stock and fund parsers and the EDGAR parser are run under this
   registered contract (their provenance records carry its hash), and
   `earnings_trial_manifest.py` writes the data manifest.
3. The dates-only support audit (`--support-audit`) runs; it reads no adjusted
   close and computes no return. A failed audit blocks without consuming the trial.
4. The claim and the single scoring (`--fit`) need the owner's separate word.

## Rollback

Revert the edits to `config/research_reset.json`, the file
`config/earnings_announcement_trial_campaign.json` and this record. Keep the
ledger, once created, as evidence; it is never deleted.
