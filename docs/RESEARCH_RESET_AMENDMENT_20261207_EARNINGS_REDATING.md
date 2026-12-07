# Research reset amendment: December 7, 2026 (earnings trial re-dated)

**Decision:** on December 7, 2026 (about 17:05 UTC) the owner was asked "Decision
for you: do I register the new trial with these values and withdraw the December 6
one?" and answered "Yes, do it". The values put to the owner were exactly the draft's:
the deadline-bounded dating rule; the acceptance-lag share reported only; the
month-boundary (ranking-window) count reported only; at most 1% of eligible trades
entered strictly after the recorded release (chosen blind on 2026-12-07); the eleven
points below; and "if the official audit blocks on the 1% guard, the trial closes
with no further loosening".

Order of events: the owner gave this word after being shown the final scratch dry
run, in which the 1% guard's number (0.00149) was already seen to pass. The 1%
value itself was chosen on December 7 before that number was read; the scratch run
is not the official audit (section 5 below).

This withdraws `earnings_announcement_trial_20261206` before any claim and
authorizes one registered development trial, `earnings_announcement_trial_20261207`,
under the `registered_strategy_research` allowance of the
[November 14 review](RESEARCH_RESET_REVIEW_20261114.md). The word covers
registration and withdrawal only: the claim and the single scoring (`--fit`) each
need the owner's separate word, and no return may be computed before them.
Scheduled training stays blocked, the holdout stays unscored, consumed budgets stay
consumed and the real-money gate is unchanged.

- Contract: `config/earnings_announcement_trial_20261207_campaign.json`,
  `status: registered`. The December 6 contract
  (`config/earnings_announcement_trial_campaign.json`) and its record
  ([RESEARCH_RESET_AMENDMENT_20261206_EARNINGS.md](RESEARCH_RESET_AMENDMENT_20261206_EARNINGS.md))
  are immutable and unchanged.
- Runner and input tools: as on December 6
  (`ai_trading/tools/earnings_preannouncement_trial.py`, `earnings_trial_sharadar.py`,
  `earnings_trial_sharadar_funds.py`, `earnings_trial_edgar.py`,
  `earnings_trial_manifest.py`), with the dating rule and the support gate below
  added to the runner.
- Ledger: `artifacts/earnings_announcement_trial_20261207/campaign_state.json`
  (git-ignored), in the main checkout `/home/aiuser/ai-trading-maintenance-main`,
  not in any removable worktree. It is created with
  `experiment_ledger.register_campaign` after this commit reaches main. The
  withdrawn ledger, `artifacts/earnings_announcement_trial_20261206/campaign_state.json`,
  is kept as evidence (trials 0).
- What changed from the December 6 contract: the dating rule
  (`release_session_rule.acceptance_lag_rule`), the support gates
  (`maximum_acceptance_lag_share` and `maximum_events_with_own_release_in_ranking_window`
  null, reported only;
  `maximum_share_events_release_session_before_entry_session_filing_not_visible`
  0.01 added), and the campaign id, status, authorization, registration acceptance
  and `supersedes`. Every other parameter, threshold, input reading, cost,
  acceptance rule, bootstrap setting and the seed are unchanged.
- History: [the draft record](drafts/EARNINGS_REDATING_RECORD_DRAFT.md),
  [the decision sheet](drafts/EARNINGS_REDATING_DECISION_SHEET.md) and
  [the draft contract](drafts/EARNINGS_REDATING_CONTRACT_DRAFT.json), kept as
  history. This record carries their content as registered.

## The eleven points the owner accepted

Points 1 to 8 are those accepted on December 6; point 6 loses its lag ceiling.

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
   11:00–14:00 and at most 0.01 unexplained offsets between the submissions file and
   the filing header. The share of filings accepted after their period of report is
   reported only (point 10).
7. At least 19 supported years are required; about 20 are expected.
8. The adjusted prices were computed in December 2026, so their adjustment factors
   reflect corporate actions through the holdout period, although no price row after
   2025-12-31 is on disk.
9. Release dating: the period of report dates a release only for filings accepted
   within the Form 8-K deadline; later filings are dated from their acceptance time
   and reported apart (not in the lag share). The trial sees a release only when
   EDGAR accepts it, so an entry can fall after a release that was already public.
10. The acceptance-lag share is reported only (decision A), decided after seeing
    0.1138.
11. Entries whose release session is strictly before the entry session while the
    filing was not yet visible may be at most 0.01 of eligible events (exactly 0.01
    passes) and stay in the score (decision B). The ceiling was chosen on 2026-12-07
    before the number was seen, as a judgment; the earlier 0.0001 proposal was
    withdrawn because it admitted exactly the 3 events already seen. The
    ranking-window count and the other decision C numbers are reported only.

**If the official support audit blocks on the 1% ceiling
(`entries_after_release_share_above_maximum`), the trial closes as blocked; no
further loosening will be proposed.**

## 1. What went wrong

The dates-only support audit of `earnings_announcement_trial_20261206` blocked on
two checks: `acceptance_lag_share_above_maximum` (0.1325 against 0.10) and
`own_release_inside_ranking_window` (131 against 0). No claim was made; the block
consumed nothing.

The cause was found from filing dates alone (no price, no return). The registered
rule, `period_of_report_before_acceptance_date_uses_first_session_on_or_after_it`,
dates a release by the filing's period of report whenever that date is earlier
than the New York acceptance date, however much earlier. For many Item 2.02
filings the period of report holds the fiscal period end, not the day of the
announcement. Such a filing was dated weeks before its release, so for 131 events
the recorded release fell inside the universe-ranking window, 1 to 61 sessions
before the entry, although the real filing came after the entry.

The gap between the period of report and the acceptance date shows the break.
13,366 of the 100,850 qualifying filings have a period of report earlier than the
New York acceptance date (the gap histogram is in section 5). Report dates on a
calendar month end are a few percent of the filings accepted within four business
days, about two thirds of those accepted 8 to 10 business days later and about four
fifths of those accepted 11 or more later. The break sits at the Form 8-K filing
deadline.

## 2. The filing deadline

Form 8-K, General Instruction B.1: "Unless otherwise specified, a report is to be
filed or furnished within four business days after occurrence of the event. If
the event occurs on a Saturday, Sunday or holiday on which the Commission is not
open for business then the four business day period shall begin to run on, and
include, the first business day thereafter." Item 2.02 reports (results of
operations and financial condition) fall under this deadline; the event is the
public announcement or release.

## 3. The corrected rule (exact wording)

`release_session_rule.acceptance_lag_rule:
period_of_report_within_four_federal_business_days_else_acceptance_time`

> A qualifying filing whose period of report is earlier than its New York
> acceptance date is dated from its period of report (the release session R is
> the first session on or after that date, as before) only if it was accepted no
> later than the filing deadline: the fourth federal business day after the
> period of report, counting from the first federal business day after it (an
> event on a weekend or federal holiday starts the count on the next federal
> business day; Form 8-K General Instruction B.1). A filing accepted after that
> deadline is dated from its acceptance time exactly like a filing with no lag:
> R is the first session whose close is after the time the filing became public.

Details:

- Federal business days are the runner's existing ones (weekends and the holidays
  of 5 U.S.C. 6103 with observed days skipped; one-off closures by executive order
  are not modelled). No new calendar source.
- The deadline is compared with the New York acceptance date, the same date the
  registered rule compares. A filing accepted after 17:30 on the deadline day gets
  the next business day's EDGAR filing date, so it is late by the form's terms but
  within the deadline here. This is a reading of the deadline, not the form's own
  terms (decision sheet, item (c)3).
- Counting the deadline by B.1 differs slightly from counting business days of
  lag: a report date on a weekend or holiday starts the count on the next business
  day, so its deadline is the fourth business day from that one. On the 2026-12-06
  inputs this leaves 11,479 filings dated by their period of report, 10 fewer than a
  plain "at most 4 business days" count (11,489).
- **Filings beyond the deadline do not count toward the acceptance-lag share.**
  Their time of day is known (they are dated from the acceptance time), and the
  lag share measures filings whose release time of day is unknown. The support
  audit reports them separately instead: their count, their share of qualifying
  filings and how many have a calendar month-end period of report. On the
  2026-12-06 inputs: 1,887 filings (0.0187), 1,446 with a month-end period of
  report. The treatment is weighed in the decision sheet, item (b).
- The zero rule for events whose own release falls inside their ranking window was
  reopened as its own owner decision (decision sheet, item (d)); under decision B
  (section 6) the count is reported only.
- The registered rule keeps its value and behaves exactly as before; the runner
  accepts both values and the registered contract still loads and validates.

### Limits of the dating that the corrected rule keeps

- **EDGAR-only dating.** For the 11,479 filings dated by their period of report, the
  release was public (often by newswire) one to four business days before EDGAR
  shows it. The trial sees a release only when EDGAR accepts it, so an entry can fall
  after the real release, and that trade then holds through a release that has
  already happened. This is not look-ahead (using the report date for decisions
  would be), but it is a real limit of the hypothesis's dating, written down here
  for the first time.
- **After-close releases.** "The first session on or after the report date" is one
  session early when the release came after that day's close. That is acceptable
  for the release history and cautious for the own-release check (it can only add
  flagged events).

### What the corrected rule does not fix

- **The acceptance-lag share** on the same inputs is 11,479 / 100,850 = 0.1138,
  still above the registered ceiling of 0.10 (by acceptance year in section 5).
  The owner's decision on it is in section 6 (decision A).
- **The own-release check.** Not all 131 flagged events go away. The mechanism: a
  company releases on day D in the last sessions of a month, its 8-K is accepted one
  to four business days later in the next month, and an entry falls in that gap;
  R = D lies inside that month's ranking window while the filing is not yet visible
  at entry. Before the dry run, 2 of the 131 were found to be of this kind with
  filings that met the deadline (each accepted on its deadline day). The scratch dry
  run (section 5) counted **3** such events under the corrected rule (131 under the
  registered rule). With the registered ceiling of 0 the audit would block on this
  check; the owner's decision on it is in section 6 (decision B).

## 4. Withdrawal of `earnings_announcement_trial_20261206`

Recorded in `config/research_reset.json` `withdrawn_trials` on 2026-12-07, on the
owner's word, in the shape of the opening-range entry:

```json
{
  "campaign_id": "earnings_announcement_trial_20261206",
  "status": "withdrawn_before_any_claim",
  "date": "2026-12-07",
  "ledger": "artifacts/earnings_announcement_trial_20261206/campaign_state.json",
  "trials_claimed": 0,
  "budget_consumed": false,
  "superseded_by": "earnings_announcement_trial_20261207",
  "reason": "Its official dates-only support audit blocked on acceptance_lag_share_above_maximum (0.1325 against 0.10) and own_release_inside_ranking_window (131 against 0). Diagnosed from filing dates alone: the acceptance-lag rule dated a release by its period of report however old it was, and for many filings that date is the fiscal period end, which put recorded releases before the entry. The rule is corrected to the Form 8-K filing deadline; the change alters the contract hash and a registered contract is immutable in the ledger, so the trial is registered again under earnings_announcement_trial_20261207. No claim was made, so no budget was used and none is carried over or reused."
}
```

The withdrawn ledger is kept as evidence. The new contract carries a matching
`supersedes` entry with the withdrawn contract's hash (`f8d9362c…`).

## 5. What has been seen

Before the re-dating draft, for `earnings_announcement_trial_20261206`: the parsers' outputs,
the blocked dates-only support audit and a dates-only reading of `filings.csv`.
No adjusted close was read for the audit and no return or other outcome was
computed. From the filing dates alone:

- **Gap histogram.** 13,366 qualifying filings have a period of report earlier than
  the New York acceptance date. Counted as in the corrected rule (federal business
  days after the report date, starting on the first business day after it, up to the
  acceptance date): 1 day 6,956; 2 days 2,018; 3 days 1,379; 4 days 1,126; 5 days 51;
  6 days 21; 7 days 17; 8 to 10 days 72; 11 or more 1,726. The first four buckets
  (11,479) are dated by their period of report; the rest (1,887; 1,446 of them with a
  month-end period of report) by their acceptance time.
- **Report date after the acceptance date:** 635 filings. Both rules date them from
  their acceptance time.
- **After 17:30 on the deadline day:** 23 filings were accepted after 17:30 New York
  time on their deadline day; late by their EDGAR filing date, within by their
  acceptance date (decision sheet, item (c)3).
- **Acceptance-lag share by acceptance year under the corrected rule:** 0.207 (2004,
  from August 23), 0.200 (2005), 0.180, 0.175, 0.166, 0.141 (2009), 0.118, 0.123,
  0.122, 0.113, 0.107 (2014), 0.108 (2015), 0.085, 0.065, 0.071, 0.078, 0.093 (2020),
  0.079, 0.075, 0.082, 0.073, 0.070 (2025).

**Scratch dates-only dry run of the support audit under the draft contract**
(2026-12-06, about 21:07–21:32 UTC, run by the orchestrating session with the runner
of this branch; the runner code is identical in both draft commits):

- *How:* the draft contract was copied outside every checkout with campaign_id
  `earnings_announcement_trial_scratch_never_used`; the four parsers were re-run
  under that contract's hash into a scratch folder; the audit's own functions
  (`load_dates_panel`, `build_universe`, `schedule_events`, `support_summary`) were
  called directly. No ledger was created, no campaign was registered, and nothing
  was written to any `artifacts/` folder.
- *Read:* filing dates and times, the securities master, and as-traded close and
  volume (for the universe ranking and for existence only). *Not read:* adjusted
  prices for any return; no return or outcome statistic was computed.
- *Result:* status `blocked_sampling_support`, on two checks:
  - `acceptance_lag_share_above_maximum`: 0.1138 against 0.10 (11,479 of 100,850);
  - `own_release_inside_ranking_window`: 3 against 0 (131 under the registered rule).
- *Passing:* supported years 20; scoring sessions 5,221; eligible events 36,134
  (entered 36,161); capture-band share 0.906 (0.891 under the registered rule);
  within-one-session share 0.590 (0.579); median universe 500; resolved-CIK share
  0.9963; expected-window hour share 0.4295; implausible-window hour share 0.0394;
  universe member-months never parsed or not found at fetch 0; filings beyond the
  deadline 0.0187 (1,887; 1,446 with a month-end period of report; reported only).

**The owner decided (a) on 2026-12-06 knowing these two numbers (0.1138 and 3),
that is, after seeing them (section 6, decision A).** The first choice for (d), a
0.0001 share ceiling on the ranking-window count, was also made after seeing them;
it was withdrawn and replaced on 2026-12-07 by a ceiling chosen before its number
was seen (section 6, decision B). No other threshold is changed.

## 6. Owner decisions of 2026-12-06 (after seeing 0.1138 and 3) and 2026-12-07 (blind)

The owner accepted the orchestrating session's recommendation ("let's do it") on
2026-12-06, after seeing the scratch dry run's lag share (0.1138) and its count of
events with their own release in the ranking window (3). Decision A and the
withdrawn first form of decision B were therefore made after seeing the numbers they
concern. Decision B in its final form was made on 2026-12-07 before its number was
seen. No other threshold, rule, cost or seed changes.

**A. Acceptance-lag ceiling: report only.**
`support_thresholds.maximum_acceptance_lag_share: null` (instead of 0.10), in the
manner of OD10 (`minimum_share_within_one_session: null`). The share is still
computed and reported; it never blocks. Reasons: the dating error of a filing dated
by its period of report is bounded at one session early; every trading decision
(entries, exits and weights) uses only filings already visible at the decision and
a release history whose filings are all visible, exactly what a running bot would
see and compute, so the effect on decisions is not a hindsight one; and the
capture-band threshold (at least 0.60 of releases within ±5 sessions of the
prediction, unchanged) directly guards the prediction quality that this error could
degrade. Report only rather than a new number, because any new number chosen now
would be the one that passes.

The audit gates and some reported numbers are different: the own-release check, the
number in decision C, `exits_at_R_plus_1_or_later` and the A35/A36 non-announcer
sets use the release session R of a filing that was not yet visible at entry. That
is fine for gates and reports, which look back on the whole record; none of them
feeds a trading decision.

**B. Entries after the release: a ceiling of 1% on the lower bound, set
blind (2026-12-07; replaces the 0.0001 proposal of 2026-12-06).**
`support_thresholds.maximum_share_events_release_session_before_entry_session_filing_not_visible: 0.01`.
The audit blocks with the reason `entries_after_release_share_above_maximum` when
`events_release_session_before_entry_session_filing_not_visible` (decision C: R
strictly before the entry session, filing not yet visible) divided by the eligible
events (entered with positive weight, A22) is **greater than** 0.01; at exactly 0.01
it passes. The count ceiling
`support_thresholds.maximum_events_with_own_release_in_ranking_window` (0) becomes
`null`: the ranking-window count is still computed and reported, and it never
blocks under this contract (it is a subset of the lower bound, so the 1% ceiling
covers it). Flagged events stay in the score; nothing in scoring changes. A contract
states at least one of the two gates; the new ceiling is accepted only with the
deadline-bounded dating rule, under which the events it limits are counted. The
registered contract (count 0, no new key) behaves exactly as before.

- *Withdrawn first proposal.* On 2026-12-06 the owner had accepted a share ceiling
  of 0.0001 on the ranking-window count. Review showed that 0.0001 of 36,134
  eligible events admits exactly the 3 events seen in the first dry run (3 / 36,134
  = 0.000083): it was the value that passes. It was withdrawn, and its key and code
  were removed from the draft and the runner.
- *Chosen blind.* The owner chose the 0.01 ceiling on 2026-12-07 ("Continue with
  your recommendations") **before anyone had seen the number it applies to.** The
  lower bound had never been computed on the real files by the builder or the
  reviewer. A second scratch dry run (2026-12-06/07, under the draft commit
  55e86eef7) had written an unsplit version of the decision C numbers to a scratch
  file, which the orchestrating session deliberately did not open before the
  decision.
- *What was known when choosing:* the ranking-window subset is 3, so the lower
  bound is at least 3 of 36,134; and the lag share is 0.1138.
- *Why 1%:* a judgment, not a derived value. A test remains a test of
  pre-announcement trades if at most 1 trade in 100 was bought after the news.
- *If the audit blocks on this ceiling, the trial closes as blocked; no further
  loosening will be proposed.*

The reasons for keeping the flagged trades in the score stand: on an EDGAR-only
basis an announcement filed one to four business days later cannot be seen at
entry; these trades are what the strategy would really have made; dropping them
would be a hindsight filter.

**C. New reported numbers.** Under the corrected dating rule only, the support
audit reports, over eligible events (entered with positive weight), the numbers
below. Only the lower-bound share has a threshold (decision B); the rest are
reported only:

- `events_entered_after_release_before_filing_visible` (count) and `..._share`:
  events whose recorded release session R is **on or before** the entry session
  while the filing was not yet visible at the entry decision
  (`R <= entry session < first session whose decision sees the filing`).
- Split by how R was dated:
  - `..._release_dated_from_acceptance`: R comes from the acceptance time. On the
    entry session this happens only when the filing became public between the 15:45
    decision and the close (or, under the late-acceptance rule, before the close but
    after the decision), so the trade was genuinely bought after the news.
  - `..._release_dated_from_report_date`: R comes from the period of report, whose
    time of day is unknown. On the entry session this is a mixture: a release after
    that day's close was in fact bought before the news.
  - The same two parts for the entry session alone:
    `..._on_entry_session_release_dated_from_acceptance` and
    `..._on_entry_session_release_dated_from_report_date` (their sum is
    `..._on_entry_session`).
- `events_release_session_before_entry_session_filing_not_visible` (count) and
  `..._share`: R **strictly before** the entry session with the filing not yet
  visible. This is the lower bound of entries bought after the release without
  being able to know it, within the limits stated below; it equals the total minus
  `..._on_entry_session`.
- `..._in_ranking_window`: the events the ranking-window check counts; always a
  subset of the lower bound, so the numbers reconcile.

These numbers are a wider count than the ranking-window check; see the stated
limits. Nobody has seen them on the real files: the builder and the reviewer never
computed them there, and the unsplit version written by the second scratch dry run
was not opened before decision B.

**Limits of the lower bound (the number decision B limits), written down on
2026-12-07 before the number was seen.** The lower bound counts only releases dated
from their period of report. It assumes that date is the public release date, and
it examines each event's next deduplicated release only, so it can miss after-news
entries dated from acceptance (on the entry session) or tied to a deduplicated-away
filing. In detail:

1. *Only releases dated from their period of report can count.* For a release
   dated from its acceptance time, the filing is visible at the latest on the
   session after R (visible <= R + 1), so an entry before the filing is visible
   falls on or before R (entry < visible forces entry <= R), and R strictly before
   the entry is impossible. After-news entries dated from acceptance, whose filing
   became public between the 15:45 decision and the close on the entry session,
   are counted in `..._on_entry_session_release_dated_from_acceptance` and are
   outside the gate.
2. *It assumes the period of report is the public release date.* If a filer's
   period of report is an earlier, different event (within the four-business-day
   deadline), R is too early, and the count can include trades that were not bought
   after the news.
3. *Only each event's next kept (deduplicated) release is examined.* A second
   Item 2.02 filing removed by the dedupe rule in the same gap is never counted. This
   can undercount, rarely.

**Acceptance points for re-registration.** The eight points accepted on 2026-12-06
stand, except that point 6's lag ceiling of 0.10 is replaced by point 10. Added:

9. Release dating: the period of report dates a release only for filings accepted
   within the Form 8-K deadline; later filings are dated from their acceptance time
   and reported apart (not in the lag share). The trial sees a release only when
   EDGAR accepts it, so an entry can fall after a release that was already public.
10. The acceptance-lag share is reported only (decision A), decided after seeing
    0.1138.
11. Entries whose release session is strictly before the entry session while the
    filing was not yet visible may be at most 0.01 of eligible events (exactly 0.01
    passes) and stay in the score (decision B). The ceiling was chosen on 2026-12-07
    before the number was seen, as a judgment; the earlier 0.0001 proposal was
    withdrawn because it admitted exactly the 3 events already seen. If the audit
    blocks on it, the trial closes as blocked, with no further loosening. The
    ranking-window count and the other decision C numbers are reported only.

**Final scratch dry run under the final draft** (2026-12-07, about 06:25–06:38
UTC, run by the orchestrating session with the runner at f43fc35e6):

- *How:* the same method as the first scratch dry run (section 5). The draft
  contract was copied outside every checkout with campaign_id
  `earnings_announcement_trial_scratch_never_used`; the four parsers were re-run
  under that contract's hash; `load_dates_panel`, `build_universe`,
  `schedule_events` and `support_summary` were called directly. No ledger was
  created, no campaign was registered, and nothing was written to any `artifacts/`
  folder.
- *Read:* filing dates and times, the securities master, and as-traded close and
  volume. *Not read:* any adjusted price; no return or outcome statistic was
  computed.
- *Order:* this was the first time anyone read the after-release numbers. The 0.01
  ceiling (309d79e95) and the stated limits of the lower bound (f43fc35e6) were
  committed before it. The unsplit scratch file from the second scratch dry run
  remains unread.
- *Result:* status `support_possible_not_strategy_eligible`, no blocking reasons.
  - `events_release_session_before_entry_session_filing_not_visible`: 54 of 36,134
    eligible events = 0.00149, against the ceiling of 0.01: passes.
  - `events_entered_after_release_before_filing_visible`: 97 (0.00268). Of these,
    43 were on the entry session (1 dated from acceptance, 42 from the report
    date). By dating source: 1 from acceptance, 96 from the report date. 3 were in
    the ranking window.
  - Reported only: `acceptance_lag_share` 0.1138;
    `events_with_own_release_in_ranking_window` 3;
    `acceptance_beyond_filing_deadline_share` 0.0187.
  - Unchanged from the first scratch dry run: supported years 20; eligible events
    36,134 (entered 36,161); capture-band share 0.906; within-one-session share
    0.590; median universe 500; resolved-CIK share 0.9963; expected-window hour
    share 0.4295; implausible-window hour share 0.0394.

This scratch result is not the official support audit. After registration, the
official dates-only support audit must still be run under the registered contract
("After registration", step 3).

## What registration does not do

It claims no trial, runs no fit, reads no holdout row and computes no return. It
grants no promotion, runtime or real-money authority. It does not change
`enabled`, the holdout dates, the paused work or the real-money gate. The scratch
dry runs recorded above are not the official support audit.

## After registration

1. The ledger is created at the location above.
2. The Sharadar stock and fund parsers and the EDGAR parser are re-run under this
   registered contract (their provenance records carry its hash), and
   `earnings_trial_manifest.py` writes the data manifest. The downloaded files
   themselves do not change.
3. The official dates-only support audit (`--support-audit`) runs under this
   contract; it reads no adjusted close and computes no return. A failed audit
   blocks without consuming the trial; a block on the 1% ceiling closes the trial.
4. The claim and the single scoring (`--fit`) need the owner's separate word.

## Rollback

Revert the edits to `config/research_reset.json`, the file
`config/earnings_announcement_trial_20261207_campaign.json` and this record. Keep
both ledgers, once created, as evidence; they are never deleted.
