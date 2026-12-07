> **Registered:** the registered contract is `config/earnings_announcement_trial_20261207_campaign.json` (`earnings_announcement_trial_20261207`, December 7, 2026), with the record `docs/RESEARCH_RESET_AMENDMENT_20261207_EARNINGS_REDATING.md`; `earnings_announcement_trial_20261206` is withdrawn before any claim. This draft is kept as history.

# DRAFT — NOT ADOPTED — record of the owner's choices for the corrected release dating; it authorizes nothing.

# Earnings trial re-dating: what was chosen and what was rejected

For [the draft record](EARNINGS_REDATING_RECORD_DRAFT.md) and
[the draft contract](EARNINGS_REDATING_CONTRACT_DRAFT.json). On 2026-12-06, after
seeing the scratch dry run (lag share 0.1138; 3 events with their own release in the
ranking window), the owner accepted the recommendation for items (a) and (d)
("let's do it"). Those choices were made **after seeing the numbers they concern**.
On 2026-12-07 the choice for (d) was withdrawn and replaced by a ceiling chosen
**before** its number was seen (item (d)). The draft contract now differs from the
registered one in the dating rule and in those support gates only. Nothing is registered until the owner's word at
re-registration. The options and their costs are kept below as the record of what
was weighed.

## (a) The acceptance-lag ceiling

**Question:** what happens to `support_thresholds.maximum_acceptance_lag_share`
(0.10, approved on November 26 before any data was seen)?

**Fact:** under the corrected rule the share from the filings alone is
11,479 / 100,850 = 0.1138. By acceptance year: 0.207 (2004, from August 23),
0.200 (2005), 0.180, 0.175, 0.166, 0.141 (2009), 0.118, 0.123, 0.122, 0.113, 0.107
(2014), 0.108 (2015), then 0.085, 0.065, 0.071, 0.078, 0.093 (2020), 0.079, 0.075,
0.082, 0.073 and 0.070 (2025). The scratch dry run of the support audit under the
first draft contract (2026-12-06, dates only; record, section 5) blocked on this
check at 0.1138 with the registered ceiling of 0.10; every other check passed except
(d). This item was decided after seeing that number; no other threshold changes.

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

**Chosen: option 2, report only** (`maximum_acceptance_lag_share: null`). The
reason as recorded: the dating error is bounded at one session early; the backtest
uses for every trading decision (entries, exits, weights) exactly what a running
bot would see and compute, so it is not a hindsight effect on decisions (the audit
gates and some reported numbers do use R of filings not yet visible at entry; they
feed no decision); the capture-band threshold (at least 0.60, unchanged) directly guards the
prediction quality this could degrade; report only rather than a new number,
because any new number would be the one that passes. **Rejected:** 1 (the trial
could not run), 3 (still chosen after seeing the overall share, and needs code), 4
(biases the history late and departs further from the approved rule), 5 (breaks the
supported-years requirement).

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

**Not decided separately:** the draft's report-only treatment stands (no
threshold); it is part of acceptance point 9 at re-registration (record, section 6).

## (c) What else the change forces

1. A new campaign id and date at re-registration, a new contract hash, and a
   withdrawal entry for `earnings_announcement_trial_20261206` (draft in the record).
2. The owner's acceptance again at re-registration: the eight points accepted on
   2026-12-06 (point 6's lag ceiling replaced) and points 9 to 11 (record,
   section 6): the dating rule with its treatment of filings beyond the deadline and
   the EDGAR-only limitation, the report-only lag share, and the own-release share
   ceiling.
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

**Chosen (2026-12-07): option 2 in a different form, a 1% ceiling on the
lower bound, set blind.** The count ceiling (0) becomes `null`: the ranking-window
count is reported and never blocks. In its place,
`maximum_share_events_release_session_before_entry_session_filing_not_visible: 0.01`
limits every entry whose release session is strictly before the entry session while
the filing was not yet visible (of which the ranking-window events are a subset).
The audit blocks with `entries_after_release_share_above_maximum` when that count
divided by eligible events is greater than 0.01; exactly 0.01 passes. Flagged events
stay in the score and are reported; nothing in scoring changes.

- **Withdrawn:** the first choice of 2026-12-06, a tolerance of 1 in 10,000
  (`0.0001`) on the ranking-window count. Review showed it admits exactly the 3
  events seen in the first dry run (3 of 36,134): it was the value that passes.
- **Chosen blind:** the owner chose 0.01 on 2026-12-07 before anyone had seen the
  number it applies to. The builder and the reviewer never computed it on the real
  files; a second scratch dry run (2026-12-06/07, under the draft commit 55e86eef7)
  had written an unsplit version to a scratch file that the orchestrating session
  deliberately did not open before the decision. Known when choosing: the
  ranking-window subset is 3 (so the number is at least 3 of 36,134) and the lag
  share is 0.1138.
- **Why 1%:** a judgment, not a derived value: a test remains a test of
  pre-announcement trades if at most 1 trade in 100 was bought after the news.
- **If the audit blocks on this ceiling, the trial closes as blocked;** no further
  loosening will be proposed.

The reason for keeping the trades in the score stands: on an EDGAR-only basis an
announcement filed one to four business days later cannot be seen at entry; these
trades are what the strategy would really have made; dropping them would be a
hindsight filter. **Rejected:** 1 (the trial could not run), 3 (a hindsight filter),
4 (a different data source and hypothesis). The other wider numbers stay reported
only (no threshold): every entry on or after the release session that the filing
did not yet show, split by how the release was dated (acceptance time or report
date, and the parts on the entry session), next to the lower bound that the
ceiling limits (decision C in the record). Together they are a wider count than the
ranking-window check; see the stated limits.

**Limits of the lower bound, written down on 2026-12-07 before the number was
seen** (in full in the record, decision C): the lower bound counts only releases
dated from their period of report. It assumes that date is the public release date,
and it examines each event's next deduplicated release only, so it can miss
after-news entries dated from acceptance (on the entry session) or tied to a
deduplicated-away filing.

- A release dated from its acceptance time is visible at the latest on the session
  after R, so an entry before it is visible falls on or before R; it can never be
  strictly after R. After-news entries of that kind (public between the 15:45
  decision and the close on the entry session) sit in
  `..._on_entry_session_release_dated_from_acceptance`, outside the gate.
- If a filer's period of report is an earlier, different event, R is too early and
  the count can include trades that were not bought after the news.
- A second Item 2.02 filing removed by the dedupe rule in the same gap is never
  counted (a rare undercount).

**Final scratch dry run** (2026-12-07, about 06:25–06:38 UTC, runner at f43fc35e6,
dates only; details in the record, section 6). This was the first time anyone read
the after-release numbers; the ceiling and the limits above were committed before
it, and the second dry run's unsplit scratch file remains unread.
- Status `support_possible_not_strategy_eligible`, no blocking reasons.
- Lower bound: 54 of 36,134 eligible events = 0.00149, against the ceiling of 0.01:
  passes.
- Wider count: 97 (0.00268). Of these, 43 were on the entry session (1 dated from
  acceptance, 42 from the report date); by dating source, 1 from acceptance and 96
  from the report date; 3 were in the ranking window.
- Reported only: lag share 0.1138; ranking-window count 3.

It is not the official support audit, which must still be run under the registered
contract after registration.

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
under the registered rule, and blocked on this check against the registered count
ceiling of 0. The first choice on this item was made after seeing that number and
was withdrawn; the final one limits a different number, which had not been seen.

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

The options as weighed before the choice are above; none was recommended on this
sheet before the owner chose.
