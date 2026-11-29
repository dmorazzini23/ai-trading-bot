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

## 3. Cannot be decided yet

These depend on vendor or SEC facts that nobody has checked yet. The repository
holds no data for them, and this sheet does not guess. Each must be settled
**before registration**, from documentation or a dates-only probe, because the
contract is frozen once registered.

| Id or fact | What must be known | How it will be checked |
| --- | --- | --- |
| OD13 (dividends) | Does the Sharadar tier give a total-return adjusted close? Rule fixed in advance: if yes, `total_return_adjusted_close`; if not, `price_return_dividends_omitted`. The runner refuses a data manifest whose declared adjusted-close basis differs from the contract. | Vendor documentation for the chosen tier, before registration. |
| A8 (plausible filing hours) | The earliest and latest New York time at which EDGAR accepts filings. The runner refuses any filing outside the window, or stamped at midnight. A recollection (not verified) is 06:00–22:00 ET. | SEC.gov EDGAR filer documentation, then the dates-only probe's hour histogram. |
| A23 (filing-hour check) | Where the after-close peak of results filings normally sits, and what share falls there. This lets the audit catch Eastern clock times wrongly labelled as UTC (that error moves the peak to midday). | Set the window from documentation, then fix the shares before the audit. Using the probe's own histogram to set them would be tuning. |
| Timestamp basis (contract `input_readings.edgar_acceptance_time_basis`, IR1; parser provenance `accepted_at_basis: utc_instant`) | Is the EDGAR acceptance time a true instant, and in which time zone is it published? The EDGAR parser converts by IR1 (`utc_instant` or `new_york_wall_time`, no default); the runner accepts only true UTC instants with an explicit offset. It cannot prove the basis; A23 catches only the commonest error. | SEC.gov documentation; then compare a few known filings' acceptance times with their press-release times during the probe. |
| 8-Ks accepted after 17:30 ET | Does EDGAR date them to the next business day, and when are they made public? The draft says the rule is unaffected, but the filing date in a vendor or EDGAR index may not equal the acceptance date. | SEC.gov documentation; the probe checks acceptance time against filing date. |
| Volume basis (contract `input_readings.as_traded_volume_rebuild`, IR4) | Per vendor documentation (unverified on real files) SEP `volume` is split-adjusted and SEP has no as-traded volume, while `closeunadj` is as traded. The Sharadar parser therefore never reads volume as traded: it rebuilds it by the method IR4 names (no default; implemented: `split_adjusted_rescaled_by_close_ratio`) and declares it rebuilt. How to rebuild it is the open question. | Vendor documentation; then check a known split: as-traded volume and price jump on the split date, adjusted series do not. |
| Point-in-time master (parser provenance `securities_master_basis`) | Per vendor documentation (unverified on real files) TICKERS is a snapshot, one row per security with current values, delisted names included, and no dated history. The Sharadar parser always declares `static_snapshot` and the runner refuses it; the runner also checks the master's structure (dated rows, changes, delisted names, coverage). Which source gives a point-in-time master is open. | Vendor documentation, then the dates-only probe on delisted names. |
| CIK in TICKERS | Per vendor documentation (unverified on real files) TICKERS has no CIK column; its `secfilings` link's content is undocumented. Without a CIK, filings cannot be joined to prices, and the 95% resolved-CIK threshold fails. | Vendor documentation, then the probe. |
| Sharadar EVENTS time of day | Per vendor documentation EVENTS carries a date only, so the runner now refuses `sharadar_events` as OD3. | Vendor documentation. |
| EDGAR rows after development end (contract `input_readings.edgar_rows_after_development_end`, IR2) | A submissions file runs to the day it was fetched. `refuse` stops on any row dated after development end (also the setting for files bounded by date at acquisition); `drop_after_loading_whole_file` parses every field of every row with `json.loads`, then drops the late rows by date before any other field of theirs is used, and counts them. | Owner decision. |
| SEP column names (contract `input_readings.sharadar_sep_columns`, IR3) | `closeunadj`, `close`, `volume`, and `closeadj` or `close` for the adjusted close by OD13. | Vendor documentation, then real files. |
| Benchmark source | Which file gives the SPY adjusted closes. Its provenance must declare the same adjustment basis as the stock returns (OD13); no benchmark parser exists yet. | Owner decision. |
| Tier's first price date | Sets `price_history_start` and confirms the scoring start (OD2). | Vendor documentation for the chosen tier. |
| Market-cap input | The reported overlap with a market-cap top 500 needs an optional `market_caps` file. The draft says "shares outstanding"; the runner wants a daily market cap. | Vendor documentation; if none exists, the report says it is unavailable, and nothing is decided by it. |
| SEC User-Agent string | The SEC asks automated clients to declare who they are. | You supply it; it is not taken from project files. |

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
  OD13; `securities_master_basis: point_in_time_history`; benchmark adjusted
  close on the OD13 basis.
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
