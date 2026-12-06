> **Registered:** the registered contract is `config/earnings_announcement_trial_campaign.json` (`earnings_announcement_trial_20261206`, December 6, 2026); this draft is kept as history.

# DRAFT — NOT REGISTERED — decision sheet only; it authorizes nothing.

# Earnings trial: owner decision sheet

Prepared November 26, 2026, for
`docs/drafts/EARNINGS_ANNOUNCEMENT_TRIAL_DRAFT.md` (the "draft") and the
runner `ai_trading/tools/earnings_preannouncement_trial.py` (the "runner").
Nothing here registers, changes or scores anything. The holdout
(September 9 – December 8, 2026) stays unscored, consumed budgets stay
consumed, scheduled training stays blocked and the real-money gate is
unchanged.

**Owner approval, November 26, 2026.** The owner approved all seven
recommendations in section 1 (OD1 with window B, OD2 = B, OD4 = `close_of_R`,
OD6 = 6, OD5 = 5, the overlap pass condition kept, OD12 adopted) and every
row of section 2 as recommended. Section 3 stays open until the vendor facts
are checked. This approval fixes the values to write into the contract. It
does not register the contract or claim the trial: registration and the claim
each still need the owner's word, after the data is in and the support audit
passes.

**Section 3 settled by recommendation, December 5, 2026.** The owner bought the
Sharadar Prices plan (full history) and delegated the section 3 rows. Each row
now carries a recommended value, its reason and where the evidence comes from.
The universe categories and the point-in-time master ruling were settled the
same day, also by recommendation. The code the rows need was built the same day
on the owner's approval: the master's declared basis, the benchmark parser,
the EDGAR fetch, header reader and IR1 probe, and the data-manifest writer
(tested on synthetic data only; the fetch has not contacted the SEC). IR1 and
the after-17:30 reading were then settled by recommendation as well. See
"Still blocks registration" at the end of section 3.

**How the ids work.** The draft numbers its owner decisions 1–15 under "Open
owner decisions before registration". The runner calls them OD1–OD15, and
calls the campaign id's date suffix OD0. The A-items (A1–A38) are the runner's
"Contract fields the runner adds" table in the draft.

**A few terms, used throughout.**

- **Release:** a company's quarterly results, as filed with the SEC on Form
  8-K under Item 2.02 ("results of operations").
- **R (release session):** the first trading session whose close can reflect
  the release.
- **P (predicted session):** the runner's guess of R, made only from the
  firm's past releases.
- **MOC (market-on-close):** an order filled in the exchange's closing
  auction at the closing price.
- **Control:** what the strategy is compared against. The deciding one holds
  every universe stock equally, at the same total exposure as the strategy.
- **Lower bound:** the pessimistic end of the bootstrap range (a resampling
  estimate of uncertainty). A pass needs it above zero.
- **Support audit:** a dates-only check, run before the trial is claimed,
  that there will be enough events to judge. It reads no returns.
- **Budget:** each hypothesis gets one scored attempt. A fail retires it.

---

## 1. Decisions that matter

These seven change whether the trial is worth running, how likely it is to
pass, or what is lost if it fails. All pass chances below are the draft's
**assumptions**, not measurements.

### 1.1 OD1 — Run this trial at all?

- **Question:** Spend one research budget on the earnings-window idea, in its
  "hold through the release" form?
- **Options:** approve (`owner_decisions.hypothesis_approved: true`), or
  decline. The runner refuses any contract where this is not `true`.
- **Recommended:** **approve, but only together with window B (1.2).** If only
  window A is bought, waiting is a reasonable choice.
- **Why:** The draft assumes a pass chance of about 10–15% under window B and
  5–10% under window A. It can only detect a large effect (about 14–19 bps per
  event net under B), against a central estimate of about 6 bps.
- **If you choose otherwise:** Declining consumes nothing. Approving and
  failing retires the earnings-calendar idea for good: no later tweak of the
  entry, exit or universe may be tried.

### 1.2 OD2 — Which history window (Sharadar tier)?

- **Question:** Buy the 10-year price tier (window A, scoring 2017–2025) or
  full history (window B, scoring 2005–2025)?
- **Options:** `A` or `B`. This one choice also sets ten other contract
  fields: the start dates, the support thresholds, the years needed for
  criterion 6, and the decay check (criterion 8, B only).
- **Recommended:** **B.**
- **Why:** The draft computes about 1.5 times the statistical power under B.
  B also adds 2005–2015 single-stock data that no trial has read, and a
  check that the effect survives in 2016–2025 on its own.
- **If you choose A:** The pass chance drops (assumed 5–10%). The 2016–2025
  years have already been used by the swing-reversal trial. There is also
  **no slack on "supported years"** (a check made from the thresholds, not
  stated in the draft). 2017 scoring starts in April, so it has only about 190
  sessions, below the 230 a year needs. That leaves exactly the 8 years
  2018–2025 against a threshold of 8. One thin year blocks the trial at the
  support audit. A block does not consume the budget, but it stops the trial.
  Under B, 2005 is partial the same way, which leaves 20 full years against
  19 needed.
- **Unverified:** the tier's price and its exact first date. Neither is in
  the repository.

### 1.3 OD4 — Sell at the close of R, or one session later?

- **Question:** After the release becomes public, sell in that session's
  closing auction (R), or hold one more session (R+1)?
- **Options:** `close_of_R` or `close_of_R_plus_1`.
- **Recommended:** **`close_of_R`.**
- **Why:** The draft reports that Johnson & So find the two sessions after
  the release negative against non-announcers. Selling at R also keeps the
  trade away from the post-release reversal that overlaps the retired
  reversal trial.
- **If you choose R+1:** One more session of exposure, which the draft's
  sources expect to lose money. The R+1 result is reported anyway (A31), so
  nothing is learned by making it the deciding version.
- **Runner detail:** in R+1 mode the runner sells one session after it
  detects the filing. A filing accepted between 15:45 and 16:00 is detected
  the next session, so it exits at R+2. The time stop stays at P+5.

### 1.4 OD6 — Buy six sessions or three sessions before P?

- **Question:** How far ahead of the predicted release to buy?
- **Options:** the runner accepts any whole number; the draft offers 6 (P−6)
  or 3 (P−3).
- **Recommended:** **6.**
- **Why:** P is only a guess. Buying at P−6 still catches a release that
  comes up to five sessions early. At P−3, a release three to five sessions
  early happens before the buy, and the event is skipped.
- **If you choose 3:** Less noise per event, but fewer captured releases. The
  support audit's capture band (±5 sessions around P) would then overstate
  what is captured. The hypothesis id in the draft contains `p6` and would
  need renaming.

### 1.5 OD5 — Time stop at P+5 or P+10?

- **Question:** If no release appears, how long to wait before selling?
- **Options:** the runner accepts any whole number; the draft offers 5 or 10.
- **Recommended:** **5.**
- **Why:** It matches the ±5-session band the support audit checks. Holds
  beyond P+5 add exposure that is not around a release.
- **If you choose 10:** More very late releases are caught, but positions
  last longer, so the 100% exposure cap binds more often. The capture-band
  threshold (fixed at 5 in the draft) would no longer describe the rule.

### 1.6 The overlap pass condition (owner ruling of November 25; no OD number)

- **Question:** Keep the condition that trades **outside** the retired
  reversal trial's "loser basket" must pass the main test on their own?
- **Options:** keep it (as the draft and runner do now), or overrule it
  before registration. The runner always applies it. There is no contract
  switch to turn it off, so overruling it means a code change.
- **Recommended:** **keep it.**
- **Why:** The draft's reading of So & Wang (2014) and Johnson & So (2018) is
  that returns around earnings carry the same short-term reversal effect the
  consumed `swing_reversal_trial_20261115` tried to harvest. Without the
  condition, a pass could be that consumed bet under another name.
- **If you overrule it:** Somewhat better pass odds (not estimated in the
  draft). But a pass could not be called distinct from a consumed budget,
  and the November 25 distinctness ruling would rest on nothing.

### 1.7 OD12 — Adopt the holdout consistency check as written?

- **Question:** If the trial passes, score the frozen rules once on the
  holdout season (about 400–500 events), reading some 2026 data before
  September 9 only to build the universe and the release history?
- **Options:** adopt (`holdout_policy.consistency_check_adopted: true`) or
  not.
- **Recommended:** **adopt.**
- **Why:** A pass would otherwise rest only on development data. That data
  has now served thirteen hypotheses, and the draft puts the chance of at
  least one false pass among them at about 15%.
- **If you do not adopt it:** A pass would go to paper trading with no
  untouched check.
- **Draft vs runner:** the runner only **records** this flag. It never runs
  the holdout check, and it refuses a holdout run. The check needs its own
  reviewed code before it can happen. Reading 2026 warm-up data is a first
  for this programme, as the draft notes.

---

## 2. Defaults to approve in one pass

One `Approve all` covers every row. "Only value" means the runner implements
nothing else (see section 4).

| Id | Question, in one line | Recommended value | Reason |
| --- | --- | --- | --- |
| OD0 | What date goes in the campaign id? | the registration date, as `earnings_announcement_trial_YYYYMMDD` | the draft says so, and the runner accepts only lowercase letters, digits and `_` |
| OD3 | Where do release times come from? | `sec_edgar` (you supply the SEC User-Agent string) | the exit needs time of day, which Sharadar EVENTS may lack; no acquisition code exists yet for either source |
| OD7 | How are orders filled? | `market_on_close` both legs; `primary_per_side_cost_bps: 2` | the only execution the runner implements; the draft's next-open option is not built |
| OD8 | How big is each new position? | `0.01` (1% of equity) | the cap binds only above 100 open positions; at 2% it binds above 50 (the draft says 2% means "fewer cap events", but the arithmetic gives more) |
| OD9 | What is the strategy compared against? | `exposure_matched_equal_weight_universe`, then `exposure_matched_spy` | the only values the runner accepts |
| OD10 | Require a minimum share of releases within ±1 session of P? | `null` (report only) | the hold-through rule needs the ±5 band, not ±1 accuracy |
| OD11 | Highest allowed share of late-filed releases? | `0.10` | set before the audit sees data; the measured share comes from the audit |
| OD14 | Count the older Item 12 filings (2003–2004)? | `["2.02"]` only | keeps the 2005 start; Item 12 use rests on an unverified memory |
| OD15 | Add the So–Wang split (by each stock's own 3-session return)? | `true` | reported only; helps read the overlap result |
| A1 | Decision time on a half-day session? | `lead_minutes_before_actual_close` | only value; 15 minutes before the real close |
| A2 | Does a filing stamped exactly at the decision time count as seen? | `accepted_strictly_before_decision_time` | the cautious reading; the draft's prediction wording says this, though its exit wording says "no later than" |
| A3 | How to handle a missing day in the 63-day volume median? | `median_over_available_bars_in_window` | a one-day halt should not remove a large stock for a month |
| A4 | How to order stocks with equal volume? | `security_id_ascending` | only value |
| A5 | Which forms count as a release? | `["8-K"]` | amendments (8-K/A) are re-filings and would trigger false early exits |
| A6 | What does the 60-day duplicate window start from? | `last_kept_release` | matches "the first filing in any 60-day span"; the other choice can chain and hide a real release |
| A7 | Is a filing exactly 60 days later a duplicate? | `ignore_if_fewer_days_than_dedupe_days` | day 60 starts a new span; quarterly gaps are about 90 days, so this rarely matters |
| A9 | On a half-day, does "the 16:00 close" mean the real close? | `actual_session_close` | a 14:00 filing on a 13:00-close day can only move the next session |
| A10 | How to round a half-day median gap? | `ceil` | consistent with "first session on or after" |
| A11 | When is a company "mapped to more than one ticker"? | `securities_in_universe_categories_and_exchanges` | stops preferred shares or warrants, if the vendor lists them, from dropping a firm (assumption) |
| A12 | Does the 45-day "already reported" rule count every filing? | `any_qualifying_filing` | the draft relies on this to rule out duplicate exits |
| A13 | What does the −30% delisting stress replace? | `replace_final_interval_return` | only value |
| A14 | How is a halt during a hold handled? | `carry_at_last_close` | only value |
| A15 | Do sales in the same closing auction free room for new buys? | `true` | sale proceeds settle at the same auction; delistings never free room either way |
| A16 | Does a buy that the cap cut to zero block the stock? | `false` | a zero position is not a holding |
| A17 | Where is the buying cost booked? | `first_held_interval` | only value |
| A18 | Which month's members does the control use when an interval spans two months? | `month_of_interval_start_session` | the portfolio held over the interval is the one formed at its starting close |
| A19 | How does the control treat a member with no closing price? | `carry_at_last_close` | treats it the same way as the strategy's own halted positions (A14) |
| A20 | How is the bootstrap percentile interpolated? | `linear` | numpy's default, used by the earlier trial runners |
| A21 | Is the ±5 capture band measured to R or to the session the exit sees the filing? | `detection_session` | measures what the trade actually captures |
| A22 | Which entries count toward the support event thresholds? | `entered_with_positive_weight` | the same definition as the post-claim "executed events" count |
| A24 | May the dates-only audit read unadjusted close and volume? | `unadjusted_close_and_volume_no_returns` | only value; the universe rule ranks on them |
| A25 | Where does the overlap test's 5-session return end? | `entry_session_close` | the reversal trial ranked at a close and held from there; our position also starts at that close |
| A26 | How are entries with no 5-session return classed? | `out_of_basket` | only value |
| A27 | What does "out-of-basket trades pass on their own" mean? | `out_of_basket_lower_bound_vs_equal_weight_at_primary` | only value; criterion 2 on the subset |
| A28 | What weights do out-of-basket positions keep? | `full_run_weights` | only value |
| A29 | When is the `overlaps_consumed_reversal` label applied? | `only_when_other_criteria_pass` | the trial fails either way; the label then means "the overlap alone sank it" (the draft's wording leans the other way) |
| A30 | How is the 300-stock second variant chosen? | `this_contract_dollar_volume_rank` | only value |
| A31 | Which exit versions are reported but not chosen? | `["close_of_R_plus_1", "close_of_P_minus_1_or_earlier_detection"]` | both are reported in the draft; the chosen exit may not be listed |
| A32 | Where do the trailing measures for the reported splits end? | `prior_session_close` | the draft says the splits are "computable causally" (known at 15:45) |
| A33 | What sets the split breakpoints? | `universe_cross_section_on_entry_session` | pooled breakpoints would use later entries; causal, as the draft requires |
| A34 | How many sessions make the "prior 12-month" return? | `252` | one trading year (convention; papers not re-checked) |
| A35 | Who are the "non-announcers" in the event benchmark? | `universe_members_without_release_within_window` | matches the draft's non-announcer wording |
| A36 | How close to a release makes a stock an "announcer"? | `5` sessions either side | the same width as the capture band (a choice, not from a paper) |
| A37 | Which session's quarter groups events for the event t-statistic? | `exit_session` | the exit sits at the release, which places the event in its earnings season |
| A38 | Sessions per year for Sharpe and turnover? | `252` | what every earlier trial contract uses |

---

## 3. Settled by recommendation, December 5, 2026 (owner delegated)

The owner bought the Sharadar Prices plan (full history) and asked for these
rows to be settled by recommendation. "Documented" names the public page the
fact comes from. "Checked on the export" means a structural check of the files
on disk (column names, labels, dates, and how the price columns move on a
known split or ex-dividend date); no return or outcome was computed, and the
results stay with the owner, not in this repository. "Unverified" means
neither. The vendor's files are licensed for personal use and are never
copied into the repository.

| Id or fact | Recommended value | Reason | Evidence |
| --- | --- | --- | --- |
| OD13 (dividends) | `prices.return_basis: total_return_adjusted_close` (SEP `closeadj`) | The rule fixed in advance says: total-return close if the tier has one. `closeadj` is adjusted for splits, stock dividends, cash dividends and spinoffs. | Documented: [sharadar.com/docs/stocks](https://sharadar.com/docs/stocks). Checked on the export (one ex-dividend date). |
| IR3 (SEP column names) | `{close_unadjusted: closeunadj, split_adjusted_close: close, split_adjusted_volume: volume, close_adjusted: closeadj}` | These are the export's column names, and the only reading the runner implements. | Documented (same page). Checked on the export's header: `ticker, date, open, high, low, close, volume, closeadj, closeunadj, lastupdated`. |
| IR4 (as-traded volume) | `split_adjusted_rescaled_by_close_ratio` (volume × `close` ÷ `closeunadj`) | `volume` and `close` are adjusted for splits and stock dividends only, and `closeunadj` for nothing, so `close ÷ closeunadj` is exactly the later split factor. Rounding of the two closes carries a small error into the rebuilt volume, which only ranks dollar volume. | Documented (same page; [Sharadar blog](https://sharadar.com/blog/posts/sharadar-stock-prices-fund-prices-and-adjustments): cash dividends and spinoffs do not change volume). Checked on the export (two well-known split dates). |
| Tier's first price date | `1997-12-31`. Set `price_history_start` and `development_start` to `2004-01-02`. Keep `release_history_start: 2004-08-23` and `scoring_start: 2005-04-01`. | The tier starts long before anything the trial needs. Starting prices on the first session of 2004 gives every trailing window (the 252-session prior return, the 63-session ranking and volatility windows) full data at the first scoring session, and reads no older prices. Item 2.02 took effect on August 23, 2004, so the release history cannot start earlier. | First date documented ("December 1997", sharadar.com/docs/stocks) and checked on the export. Item 2.02 date documented: SEC Release 33-8400; [Perkins Coie summary](https://perkinscoie.com/en/news-insights/sec-amends-form-8-k-to-expand-required-disclosure-and-accelerate.html). |
| Point-in-time master | **Ruling adopted by recommendation (owner delegated, December 5, 2026):** the universe uses each security's last recorded category and exchange over its whole priced life, with its existence dated by its first and last price dates; this is a stated limitation of the trial. The contract names it: `securities_master.basis: dated_existence_last_recorded_attributes`. **Implemented (December 5, 2026):** the Sharadar parser declares that basis, the runner accepts it from that parser only and only when the contract names it, and every audit, preflight, report and the claim's evidence signature carry the limitation. | The limitation, in the runner's words: (a) a security whose last recorded exchange or category is outside the contract's lists is left out over its whole life, including years in which it would have qualified, which can remove later failures from the event sample and so can favour the strategy; (b) the values are as recorded on the vendor's export date, after development end, so later listing changes reach the development universe; (c) filings are fetched under each company's last recorded CIK only, so releases filed under an earlier CIK are missing. The audit counts, in its own output only: securities in a listed category whose last exchange is not listed (and how many of them are delisted), universe member-months with no qualifying filing in the prior 400 days, and CIKs ambiguous only because of a kept-open security with no later bars. | Documented: [sharadar.com/docs/tickers](https://sharadar.com/docs/tickers), [sharadar.com/docs/actions](https://sharadar.com/docs/actions). Checked on the export: one row per security. |
| CIK in TICKERS | From the `secfilings` link (`...&CIK=<10 digits>`), as `cik_from_secfilings` reads it. Keep `minimum_resolved_cik_share: 0.95`. | The vendor documents that the link carries the CIK. A security with no link has no CIK and is not traded (counted). | Documented (sharadar.com/docs/tickers). Link shape checked on the export. |
| Shared CIK (A11) | Keep `securities_in_universe_categories_and_exchanges` (approved). | A CIK can name several securities (share classes, or an old and a new security after a reorganization). Only those in the universe's categories and exchanges, valid on the day, count. | Checked on the export (structure only). See the category row below. |
| Universe categories | `["Domestic Common Stock", "Domestic Common Stock Primary Class"]`. Settled by recommendation, December 5, 2026 (owner delegated). This amends the value approved on November 26 (`["Domestic Common Stock"]`). | The vendor labels the main share class of a company with more than one listed class separately, so the approved list alone would leave such companies out; the secondary class stays out, so A11 still sees one security per company. | Vendor labels checked on the export (structure only). The runner accepts the list (contract validation). |
| Exchange label | `["NYSE", "NASDAQ", "NYSEMKT"]`. Settled, December 5, 2026: a label transcription of the approved NYSE American, not a new decision. | The vendor labels NYSE American `NYSEMKT`, and the runner refuses a listed label that matches no security. | Vendor label checked on the export. |
| A8 (plausible filing hours) | `{start: "06:00", end: "22:00"}` New York time | EDGAR accepts filings from 6:00 a.m. to 10:00 p.m. ET on business days. | Documented: SEC page "Determine the Status of My Filing"; Regulation S-T Rule 13 ([17 CFR 232.13](https://www.law.cornell.edu/cfr/text/17/232.13)). Not yet probed. |
| A23 (filing-hour check) | expected window 16:00–18:00 with at least 0.15 of qualifying filings; implausible window 11:00–14:00 with at most 0.30 | Results 8-Ks cluster just after the close and before the open. Eastern times read as UTC move the after-close peak to 11:00–14:00 and empty 16:00–18:00; true UTC read as Eastern moves the before-open peak to 11:00–13:00. The shares are wide on purpose, so only a whole-file error fails. They are set here, before any filing is read. | Reasoned; unverified. |
| IR1 (acceptance-time basis) | `new_york_wall_time`: each qualifying filing's own header (`ACCEPTANCE-DATETIME`), read as New York time. Settled by recommendation, December 5, 2026 (owner delegated), whatever the probe shows; the probe only checks the header reading. IR5: the EDGAR parse stops when more than `0.01` of filings have a JSON-minus-header gap that is neither 0 nor New York's UTC offset on that date (4 hours in daylight time, 5 in standard time). | Public reports from other EDGAR users say the JSON `acceptanceDateTime` is true UTC in some company files and Eastern time in others, and that this changed in October 2026, so the JSON time cannot be trusted file by file. They report that the filing header matches the time EDGAR shows on the filing's index page. Built: `earnings_trial_edgar_fetch.py` fetches the headers, the EDGAR parser reads them, and `earnings_trial_edgar_probe.py` checks the reading on a sample. | Third-party reports, not SEC documentation: [edgartools issue 1501](https://github.com/dgunning/edgartools/issues/1501). Unverified until the sample fetch. |
| IR6 and IR8 (filings whose header has no acceptance time) | `input_readings.edgar_maximum_invalid_header_share: 0.0001`, counted over distinct qualifying accessions (a co-registrant copy counts once), and `input_readings.edgar_maximum_invalid_headers_per_cik: 1`. Set on December 6, 2026 (owner delegated), after a pre-registration download showed 2 qualifying filings, in 2 different companies, whose SEC header holds no acceptance time; the values were set after availability counts only (no prices, no returns). | Such a filing has no acceptance time to act on, so the EDGAR parser leaves it out, counts it and lists it with its CIK, and stops if their share is above the first value or any one company loses more than the second (a co-registrant accession counts against each of its CIKs), so a systematic failure cannot hide. The support audit reports the count, share and list. Effect: a left-out filing produces no event, and it is also missing from its company's release history used to predict later releases. A header that is missing (not found at fetch) is not tolerated: 0 were missing in that download, and a missing qualifying header stops the parse; only a present header without an acceptance stamp is tolerated. Overflow pages and main files that fail their check still stop the parse, because a missing page means unknown history. | Download counts (availability only). |
| IR7 (co-registrant filings) | `input_readings.edgar_co_registrant_filings: keep_under_every_cik`. Set on December 6, 2026 under the owner's delegation, to be shown to the owner for explicit acceptance at registration, after a pre-registration download showed 225 qualifying accessions filed under two CIKs each, across 5 CIK pairs; only availability counts were seen (no prices, no returns). | A co-registrant filing (for example a parent and its subsidiary) is a real earnings release for each registrant, so it is kept under every CIK it is filed under, with the same acceptance time; dropping it would remove real events and leave gaps in those companies' release histories, and choosing one CIK by universe membership would put universe logic in the parser. Consequence: where both registrants have a universe security, one release yields two events in related securities; a CIK with no universe security yields no event; a security is never held twice at once, whichever CIK an event comes through. | Download counts (availability only). |
| Companies not found at fetch | `support_thresholds.maximum_share_member_months_cik_not_found_at_fetch: 0.0`, kept on December 6, 2026. | The pre-registration download found a submissions file for every company fetched (0 not found); only availability counts were seen (no prices, no returns). | Download counts (availability only). |
| 8-Ks accepted after 17:30 ET | `release_session_rule.late_acceptance_visibility: after_17_30_next_federal_business_day_06_00`. Settled by recommendation, December 5, 2026 (owner delegated). A filing accepted after 17:30 New York time, or on a day that is not a federal business day, counts as public at 06:00 New York time on the next federal business day; both the exit's visible session and R use that time. | Regulation S-T Rule 13 gives a submission that starts after 5:30 p.m. ET the next business day's filing date; that EDGAR also waits until then to disseminate it is not verified. The later reading was chosen because it cannot create look-ahead: it can only delay when a filing is seen. Federal business days skip weekends and the holidays of 5 U.S.C. 6103 (New Year's Day, Martin Luther King Jr. Day, Washington's Birthday, Memorial Day, Juneteenth from 2021, Independence Day, Labor Day, Columbus Day, Veterans Day, Thanksgiving Day, Christmas Day) with their observed days; one-off closures by executive order are not modelled and are listed as a limitation. The audit counts the filings delayed and those whose session moved. | Filing-date rule documented: 17 CFR 232.13(a)(2) and (a)(4). Dissemination unverified. |
| IR2 (EDGAR rows after development end) | `drop_after_loading_whole_file` | A submissions file cannot be bounded by date when fetched, so any file fetched now holds 2026 rows, holdout dates included. Under `refuse` someone would have to trim it by hand, which reads the same rows. These rows are filing records (form, items, dates), not prices or returns. The parser drops them by date before using any other field, and counts them. Nothing in the holdout is scored. | Owner decision, delegated. |
| Benchmark source | Sharadar Fund Prices (the `funds` table), SPY `closeadj`, rows from `2004-01-02` to `2025-12-31` | SPY is an ETF, so it is not in the stocks table. Fund Prices is in the Prices plan, and its `closeadj` has the same definition as the stocks table (OD13). Alpaca bars are understood to start in 2016, too late for window B. Downloaded; parser built (December 5, 2026): `earnings_trial_sharadar_funds.py`, which checks one row per exchange session and refuses any row after development end. | Documented: [sharadar.com/docs/funds](https://sharadar.com/docs/funds). SPY absent from the stocks export (checked). Alpaca start date not re-checked. |
| Market-cap input | Declared unavailable. | The vendor's market-cap table (DAILY) is in the Fundamentals and Bundle plans, not Prices. The overlap with a market-cap top 500 and the market-cap tercile split are reported as unavailable. They decide nothing. | Documented: [sharadar.com/docs/daily](https://sharadar.com/docs/daily). |
| Sharadar EVENTS time of day | Unchanged: `sharadar_events` stays refused. | Per vendor documentation EVENTS carries a date only. | Vendor documentation. |
| SEC User-Agent string | Outstanding: the owner supplies it. | The SEC asks automated clients to declare who they are. | Owner. |

**Point-in-time master: the ruling and how it is built.** The runner refuses
`static_snapshot` and any undeclared basis.

1. Ruling, adopted by recommendation (owner delegated, December 5, 2026): the
   universe uses each security's **last recorded** category and exchange over
   its whole priced life, with the security's existence dated by its first and
   last price dates. This is listed as a stated limitation of the trial. The
   draft's "as of the ranking date" wording is read in this sense.
2. Built (December 5, 2026): the runner accepts the declared basis
   `dated_existence_last_recorded_attributes` only from the Sharadar parser's
   provenance. It keeps every structural check except "some attribute
   changes" (delisted names present, coverage of the scoring window, no price
   bar outside a security's dates), requires one row per security instead, and
   writes the limitation into every audit, preflight and report.
3. Built: the Sharadar parser writes that declaration. A security first priced
   after development end is left out; one delisted after development end
   stays open, because it was still trading then; both are counted.

ACTIONS is not needed for this: the runner never decides on a ticker, and
ACTIONS does not date exchange or category changes. A true point-in-time
history would need another vendor.

### Still blocks registration

Done on December 5, 2026: the User-Agent file, the 50-company sample fetch
(URL shapes and header layout confirmed) and the probe (the header reading
behind IR1 confirmed).

1. OD0 and registration: the campaign id set on the registration date, the
   contract registered and listed in the research policy (owner's word).

After registration, before the support audit: parse the Sharadar stocks and
fund files under the registered contract, list the CIKs (all in scope, or only
those ever in the universe), run the full EDGAR fetch (owner's word), parse the
filings with the fetch's records, and write the data manifest
(`earnings_trial_manifest.py`). The audit blocks if any universe company was
never parsed, and if more than
`support_thresholds.maximum_share_member_months_cik_not_found_at_fetch` (0) of
member-months belong to companies the fetch found no submissions file for. The audit's filing counts (qualifying filings, the acceptance-lag share and the acceptance-hour histogram) count a co-registrant filing once per CIK.

---

## 4. Fields where the runner accepts only one value

For these, the "decision" is to accept the runner's single reading or to have
the runner changed and re-reviewed before registration. Checked against the
runner's `CHOICES` table and `contract_spec`, not just the draft.

- **A-items with one value:** A1, A4, A13, A14, A17, A24, A26, A27, A28, A30.
- **Owner decisions narrower in the runner than in the draft:**
  - **OD7:** only `market_on_close` for entry and exit. The draft's
    "next-open at 5 bps" alternative is **not implemented**.
  - **OD9:** only the equal-weight control (deciding) and SPY (second).
  - **OD1:** must be `true`, or the contract is refused.
  - **OD12:** recorded only. The runner never runs the holdout check (1.7).
  - **OD4:** only `close_of_R` or `close_of_R_plus_1`. The first draft's
    exit at P−1 exists only as a reported alternative (A31).
  - **OD14:** `items` must include `2.02`. The only allowed extra is `12`.
- **Draft-fixed fields with one value:** time zone `America/New_York`;
  `exchange_calendar` (the runner refuses its rule-based fallback calendar);
  the acceptance-lag rule; `ticker_mapping.ambiguous: not_traded`;
  `public_information_basis: edgar_acceptance_only`; delisting exit at the
  last close; `folds: calendar_year_of_session`;
  `circular_blocks_of_observations`; `event_and_session_date_only`;
  `versions: ["long_only"]`; `max_trials: 1`; `run_kind: development_trial`
  (a holdout run is refused); `acceptance_time_of_day_required: true`;
  `support_audit.required_before_claim: true`. All five acceptance criteria
  must be `true`; none can be switched off.
- **Input provenance declarations with one value** (written by the parsers,
  never by the manifest): `accepted_at_basis: utc_instant` and `event_provider`
  equal to OD3; as-traded close, volume rebuilt by IR4, adjusted close by
  OD13; `securities_master_basis` equal to the contract's `securities_master.basis`
  (the Sharadar TICKERS parser always writes `dated_existence_last_recorded_attributes`);
  benchmark adjusted close on the OD13 basis.
- **Wider in the runner than in the draft (no conflict):** OD5 and OD6 take
  any whole number, and OD8 takes any weight from 0 to 1. Pick only the
  draft's values; anything else would be outside the drafted design.

---

## Draft and runner differences found

1. **OD7:** the draft offers next-open at 5 bps; the runner implements only
   MOC.
2. **OD12:** the draft treats the holdout check as part of the plan; the
   runner records the flag and refuses to run it.
3. **A2:** the draft uses two wordings ("accepted at or after the decision
   time" is excluded for prediction; "no later than 15:45" counts for the
   exit). The runner forces one rule for both.
4. **A29:** the draft says out-of-basket failure makes the trial fail "with
   the label". In the runner the trial fails either way; only the label
   depends on A29.
5. **A31:** the runner's P−1 alternative also sells early if a release is
   detected before P−1. The draft describes the first draft's exit simply as
   "the close of P−1".
6. **OD4 in R+1 mode:** the runner adds one session to the detected exit, so a
   15:45–16:00 filing exits at R+2. The time stop stays at P+5.
7. **OD8 wording:** the draft says 2% slots mean "fewer cap events, coarser
   whole-share rounding". By arithmetic it is the reverse: more cap events,
   finer rounding.
8. **Market-cap overlap:** the draft says "dates and shares outstanding"; the
   runner reads an optional daily `market_caps` file.

## Coverage check

The ids in the draft were listed with
`grep -oE 'OD[0-9]+|A[0-9]+' docs/drafts/EARNINGS_ANNOUNCEMENT_TRIAL_DRAFT.md`.
The draft contains no literal `OD` labels: its owner decisions are numbered
1–15, plus the campaign-id suffix. They were mapped to OD0–OD15 using the
runner's `FIELDS` table.

| Group | In the draft | Section 1 | Section 2 | Section 3 | Total covered |
| --- | --- | --- | --- | --- | --- |
| OD | 16 (OD0–OD15) | 6 (OD1, OD2, OD4, OD5, OD6, OD12) | 9 | 1 (OD13) | 16 |
| A | 38 (A1–A38, none absent) | 0 | 36 | 2 (A8, A23) | 38 |

Each id appears exactly once as a decision row. Section 4 and the differences
list refer back to ids already decided above. Section 1 also holds one
decision with no id: the overlap pass condition (1.6).
