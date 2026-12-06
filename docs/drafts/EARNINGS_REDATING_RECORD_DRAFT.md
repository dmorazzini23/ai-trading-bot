# DRAFT — NOT ADOPTED — withdrawal and re-registration record for review; it authorizes nothing.

# Earnings trial: corrected release dating (draft record)

Prepared December 2026 for review, then for the owner. Nothing here withdraws,
registers, claims or scores anything. `earnings_announcement_trial_20261206` stays
registered, its contract, amendment record, `config/research_reset.json` entries
and ledger are unchanged, and its budget is unspent (trials 0). Withdrawal and
re-registration happen only on the owner's word, in the shape of the opening-range
precedent (`opening_range_trial_20261117` withdrawn before any claim and registered
again as `opening_range_trial_20261118`).

- Draft contract: [`EARNINGS_REDATING_CONTRACT_DRAFT.json`](EARNINGS_REDATING_CONTRACT_DRAFT.json).
- Owner decisions: [`EARNINGS_REDATING_DECISION_SHEET.md`](EARNINGS_REDATING_DECISION_SHEET.md).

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
Of the 13,366 qualifying filings (of 100,850) whose period of report precedes the
acceptance date, counted in business days with federal holidays excluded: 425 had
a report date on a weekend or holiday and 0 business days of lag; 6,596 had 1;
2,013 had 2; 1,375 had 3; 1,080 had 4; then 47 had 5, 16 had 6, 23 had 7, and about
1,790 had more. Report dates on a calendar month end are 3–8% of the filings with
1 to 4 business days of lag, 66% of those with 8 to 10, and 80% of those with 11 or
more. The break sits at the Form 8-K filing deadline.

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
  within the deadline here. This is a reading the reviewer and the owner may
  disagree with.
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
  report. The reviewer and the owner may disagree with this treatment; see the
  decision sheet.
- The zero rule for events whose own release falls inside their ranking window
  stays as it is.
- The registered rule keeps its value and behaves exactly as before; the runner
  accepts both values and the registered contract still loads and validates.

What the corrected rule does not fix: the acceptance-lag share on the same inputs
is 11,479 / 100,850 = 0.1138, still above the registered ceiling of 0.10 (by
acceptance year about 0.20 in 2005, falling to about 0.107 in 2014 and between
0.065 and 0.093 from 2016 on). The draft contract keeps 0.10; the decision sheet
sets out the options. Whether the 131 own-release events disappear under the
corrected rule is expected from the diagnosis but can only be confirmed by a new
dates-only support audit.

## 4. Draft withdrawal note for `earnings_announcement_trial_20261206`

To be added to `config/research_reset.json` `withdrawn_trials` only on the owner's
word, in the shape of the opening-range entry:

```json
{
  "campaign_id": "earnings_announcement_trial_20261206",
  "status": "withdrawn_before_any_claim",
  "date": "<the date of the owner's word>",
  "ledger": "artifacts/earnings_announcement_trial_20261206/campaign_state.json",
  "trials_claimed": 0,
  "budget_consumed": false,
  "superseded_by": "<the new campaign id>",
  "reason": "Its dates-only support audit blocked on acceptance_lag_share_above_maximum (0.1325 against 0.10) and own_release_inside_ranking_window (131 against 0). Diagnosed from filing dates alone: the acceptance-lag rule dated a release by its period of report however old it was, and for many filings that date is the fiscal period end, which put recorded releases before the entry. The rule is corrected to the Form 8-K filing deadline; the change alters the contract hash and a registered contract is immutable in the ledger, so the trial is registered again under a new id with no other rule changed. No claim was made, so no budget was used and none is carried over or reused."
}
```

The withdrawn ledger is kept as evidence. The new contract carries the same
`supersedes` entry (see the draft contract).

## 5. What has been seen

Before this draft, for `earnings_announcement_trial_20261206`: the parsers' outputs,
the blocked dates-only support audit and a dates-only reading of `filings.csv`.
No adjusted close was read for the audit and no return or other outcome was
computed. The re-registration record should say so.

## 6. After the owner's word (not before)

1. Withdraw `earnings_announcement_trial_20261206` (section 4) and register the
   new contract with its own amendment record, acceptance and ledger.
2. Re-run the three parsers and the manifest writer under the new contract (their
   provenance carries the contract hash); the downloaded files themselves do not
   change.
3. Run the dates-only support audit. The claim and `--fit` need the owner's
   separate word.
