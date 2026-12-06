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
11,479 / 100,850 = 0.1138 (by acceptance year about 0.20 in 2005, about 0.107 in
2014, between 0.065 and 0.093 from 2016 on). The draft keeps 0.10.

**What the ceiling protects:** a filing dated from its period of report has no
known time of day, so its release session R is taken as the session on or after
the report date. If the release came after that day's close, R is one session
early. This affects only the release history used to predict later releases (by at
most one session); the exit always uses the acceptance time. The capture-band
share (at least 0.60 of releases within ±5 sessions of the prediction) already
measures the prediction quality that this could degrade.

**Options:**

1. **Keep 0.10.** The audit is expected to block again on this check, and the
   trial cannot run without a further change. Cost: the budget stays unspent but
   the hypothesis is not tested; any later change is another re-registration made
   after seeing this share.
2. **Change the ceiling with a stated reason that is not "the value that passes".**
   For example, make it report only (`null`, as OD10 is), on the grounds above:
   the exit never uses these dates, the history error is at most one session, and
   the capture-band threshold already guards prediction quality. Cost: a guard set
   before data is removed after its value was seen; the owner must accept that, and
   the record must say so plainly.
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
   (counted apart, not in the lag share).
3. Whether the deadline is compared with the New York acceptance date (the draft)
   or with the EDGAR filing date (a filing accepted after 17:30 is filed the next
   business day). The draft follows the registered rule's date.
4. A record of what was seen before re-registration (the blocked audit and a
   dates-only reading of the filings; no returns), so the re-registration is not
   presented as untouched.
5. The parsers and the manifest are re-run under the new contract hash; no new
   download.
6. Unchanged and not reopened: the zero rule for events whose own release is
   inside their ranking window, and every other registered value.
