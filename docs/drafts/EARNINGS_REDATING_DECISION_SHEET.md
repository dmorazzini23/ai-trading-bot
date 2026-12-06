# DRAFT — NOT ADOPTED — owner decision sheet for the corrected release dating; it authorizes nothing.

# Earnings trial re-dating: owner decisions

For [the draft record](EARNINGS_REDATING_RECORD_DRAFT.md) and
[the draft contract](EARNINGS_REDATING_CONTRACT_DRAFT.json). None of these is
decided here. The draft contract keeps every registered value except the dating
rule.

## (a) The acceptance-lag ceiling

**Question:** what happens to `support_thresholds.maximum_acceptance_lag_share`
(0.10, approved on November 26 before any data was seen)?

**Fact:** under the corrected rule the share from the filings alone is
11,479 / 100,850 = 0.1138. By acceptance year: 0.207 (2004, from August 23),
0.200 (2005), 0.180, 0.175, 0.166, 0.141 (2009), 0.118, 0.123, 0.122, 0.113, 0.107
(2014), 0.108 (2015), then 0.085, 0.065, 0.071, 0.078, 0.093 (2020), 0.079, 0.075,
0.082, 0.073 and 0.070 (2025). The draft keeps 0.10. The scratch dry run of the
support audit under the draft contract (2026-12-06, dates only; record, section 5)
blocked on this check at 0.1138; every other check passed except (d). You decide
this item after seeing that number; no other threshold is proposed for change.

**What the ceiling protects:** a filing dated from its period of report has no
known time of day, so its release session R is taken as the first session on or
after the report date. If the release came after that day's close, R is one
session early. R is used in three places:

- the release history that predicts later releases (an error of at most one
  session there);
- the support audit's own-release-inside-ranking-window check, which **blocks** at
  any count above zero (see (d)); an R one session early can only add events to it,
  so for this check the error is on the cautious side;
- the reported-only splits against non-announcers (A35, A36), which decide
  nothing.

The exit and the no-entry rule use the acceptance time, never R. The capture-band
share (at least 0.60 of releases within ±5 sessions of the prediction) measures the
prediction quality that the history error could degrade.

**Options:**

1. **Keep 0.10.** The audit is expected to block again on this check, and the
   trial cannot run without a further change. Cost: the budget stays unspent but
   the hypothesis is not tested; any later change is another re-registration made
   after seeing this share.
2. **Change the ceiling with a stated reason that is not "the value that passes".**
   For example, make it report only (`null`, as OD10 is). The case for it: these
   dates move R by at most one session; in the prediction history the capture-band
   threshold already guards the result; in the own-release check the error is
   cautious and the check itself stays (see (d)); the A35 and A36 splits decide
   nothing. The case against: a guard set before any data would be removed after
   its value was seen, and the owner must accept that, with the record saying so
   plainly.
3. **Measure the share where it matters.** Compute it over the filings of companies
   that are universe members when their history is used, rather than over every
   qualifying filing. This is a change of definition, not of value, and its result
   on the data is not known yet. Cost: it is still chosen after seeing the overall
   share; it needs code.
4. **Date every filing from its acceptance time** (no period-of-report dating at
   all). The share becomes 0 by construction. Cost: about 11,500 filings accepted 1
   to 4 business days after the release would put R up to four sessions late in the
   release history, which biases predictions late; a larger change to the rule the
   owner approved.
5. **Shorten the window** to years where the share is below 0.10. Cost: fewer
   scoring years than the 19 supported years required (window B), so other
   thresholds would also have to change; a large change.

## (b) A ceiling for filings beyond the deadline?

**Question:** should the share of filings filed after the Form 8-K deadline (now
dated from their acceptance time) have its own ceiling, or be reported only?

**Fact:** 1,887 of 100,850 (0.0187); 1,446 of them have a calendar month-end
period of report (most likely a fiscal period end, so the acceptance time is the
better date). The other 441 may include genuinely late filings, for which the
acceptance time puts R after the real release.

**Options:** report only (the draft); or a ceiling set now with a stated reason
(for example a share above which the dating itself is in doubt). Cost of a ceiling:
another value chosen after seeing the data; cost of none: a large late share would
pass unchecked.

## (c) What else the change forces

1. A new campaign id and date at re-registration, a new contract hash, and a
   withdrawal entry for `earnings_announcement_trial_20261206` (draft in the record).
2. The owner's acceptance again: the eight points accepted on 2026-12-06, plus a
   ninth on the dating rule and its treatment of filings beyond the deadline
   (counted apart, not in the lag share), and the limitation on EDGAR-only dating
   (record, section 3).
3. Whether the deadline is compared with the New York acceptance date (the draft)
   or with the EDGAR filing date. A filing accepted after 17:30 gets the next
   business day's filing date: 23 filings were accepted after 17:30 New York time on
   their deadline day, so they are late by their EDGAR filing date and within by
   their acceptance date; the draft counts them as within. Federal business days
   skip weekends and federal holidays; one-off closures by executive order are not
   modelled.
4. A record of what was seen before re-registration (the blocked audit, a
   dates-only reading of the filings and a scratch dates-only dry run; no returns),
   so the re-registration is not presented as untouched.
5. The parsers and the manifest are re-run under the new contract hash; no new
   download.
6. The zero rule for events whose own release is inside their ranking window is
   reopened as its own decision, (d). Every other registered value is unchanged
   and not reopened.

## (d) The own-release-inside-ranking-window rule

**Question:** what happens to
`support_thresholds.maximum_events_with_own_release_in_ranking_window` (0)?

**What the check protects:** an entry whose company's release already happened
before the entry, inside the window that ranked the universe that month, is not a
pre-announcement trade: it buys after the news.

**Why events remain under the corrected rule:** the trial sees a release only when
EDGAR accepts it. A company can publish its results (often by newswire) on day D
late in a month while the Form 8-K is accepted one to four business days later,
early in the next month. If an entry falls in that gap, the bot cannot see the
release at entry; the filing is dated R = D, which lies inside the new month's
ranking window. The scratch dry run of the support audit under the draft contract
(2026-12-06, dates only; record, section 5) counted **3** such events, against 131
under the registered rule, and blocked on this check. With a ceiling of 0 the audit
blocks unless you decide otherwise; you decide this item after seeing that number.

**Options:**

1. **Keep 0.** The audit is expected to block. Cost: the trial cannot run without
   a further change; the hypothesis is not tested.
2. **A small counted tolerance with a stated reason** (in the manner of IR6): allow
   such events up to a share or count fixed now, report them, and keep them in the
   score. Their trades stay as the strategy would really have traded them (it could
   not see the release at entry). Cost: a value chosen after seeing that such events
   exist; the score then includes some trades that hold through a release that had
   already happened.
3. **Drop such events from scoring.** Cost: whether an event is affected depends on
   the release date, which is not known at entry; dropping them is a hindsight
   filter that uses information the strategy did not have.
4. **Change what the bot can see at entry** (for example a newswire or calendar
   source of release dates). Cost: a different data source and a different
   hypothesis; out of scope for this re-dating.

None is recommended here.
