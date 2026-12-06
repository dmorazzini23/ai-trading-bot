> **Registered:** the registered contract is `config/earnings_announcement_trial_campaign.json` (`earnings_announcement_trial_20261206`, December 6, 2026); this draft is kept as history.

# DRAFT — NOT REGISTERED — no trial may be run from this file.

# Earnings announcement window trial (draft for the owner)

> **Status, November 25, 2026.** This is the second draft. Nothing is
> registered. No ledger, contract or data exists for it, and nothing has been
> scored. A runner exists and has been tested on synthetic data only.
> `config/research_reset.json` is unchanged.
>
> **Owner approvals written in, November 29, 2026.** The owner approved the
> recommendations on November 26, 2026
> ([decision sheet](EARNINGS_TRIAL_DECISION_SHEET.md), sections 1 and 2). Each
> approved choice is marked `APPROVED (Nov 26):` below, and the values are
> also in the unregistered JSON draft
> [`EARNINGS_ANNOUNCEMENT_TRIAL_CONTRACT_DRAFT.json`](EARNINGS_ANNOUNCEMENT_TRIAL_CONTRACT_DRAFT.json),
> whose null fields are the items still open. The approval fixes values; it
> does not register this draft or claim the trial. This file is still a draft.
>
> **Vendor and SEC facts settled by recommendation, December 5, 2026** (owner
> delegated; [decision sheet](EARNINGS_TRIAL_DECISION_SHEET.md), section 3).
> Each is marked `SETTLED (Dec 5):` below. The code they need was built the
> same day, including the data-manifest writer; the 50-company sample fetch
> and the probe confirmed the URL shapes, the header layout and the header
> reading. Still open: the campaign id and registration (owner's word).
>
> Fields marked `OWNER DECISION:` or `PENDING DATA:` must be settled before
> registration. Once the contract is registered, every rule below is frozen,
> and any change needs a new campaign id (precedent: the opening-range
> re-registration in `config/research_reset.json`).
>
> This file is not a registered contract or amendment, and it authorizes
> nothing. Scheduled training stays blocked (`enabled: true`). The holdout
> (September 9 – December 8, 2026) is never read or scored during
> development. Consumed budgets stay consumed. The real-money gate is
> unchanged.

> **For the owner — read before deciding**
>
> 1. **The mechanism overlaps more with the retired reversal trial than the
>    November 25 ruling assumed.** The ruling now stands with a condition; see
>    "Owner ruling" below.
>    - Johnson & So (2018), now read in full, explain the pre-announcement
>      return as **short-term reversal under asymmetric liquidity
>      provision**. Before an announcement, recent losers bounce back more and
>      recent winners do not. In their account, that whole pre-announcement
>      return is a friction that reverses after the news.
>    - So & Wang (2014), also read in full, find that the reaction to the
>      release itself reverses the stock's own return over the three sessions
>      before it. In the **largest size quintile**, losers beat winners by
>      1.59% over the three days around the release (t = 6.5).
>    - This trial still has no return signal; that part of the ruling holds.
>      But its returns, especially when held **through** the release, carry
>      the same liquidity-provision reversal that
>      `swing_reversal_trial_20261115` was trying to harvest. That trial used
>      a 5-session, sector-relative horizon; this effect works over 1–3
>      sessions.
>    - Expect the overlap diagnostic to show in-basket entries earning more
>      than out-of-basket ones even if timing alone explains the result. The
>      informative parts are the in-basket **share** against chance, and
>      whether out-of-basket entries pass on their own.
> 2. **The first draft's reason for exiting before the release does not hold
>    for this period or this universe.** In Johnson & So, the
>    pre-announcement return was **zero in 2007–2012** (3-day window
>    t−4…t−2: +0.2 bps, t = 0.04). In the lowest-volatility stocks it was
>    near zero (1.9 bps) even pooled over 1993–2012, and their premium sat on
>    the reaction day. The owner's switch to holding through the release is
>    consistent with that evidence.
> 3. **The pass chance is low.** Assumed, not measured: about **5–10%** under
>    window A and **10–15%** under window B. The main driver is the extra
>    variance from the earnings surprise. The trial can only detect a net
>    effect of roughly 15–28 bps per event. The evidence-based central
>    estimate is about 6 bps net.

**Decision (to be completed on approval):** the owner approves the
specification and authorizes one registered development trial,
`earnings_announcement_trial_<YYYYMMDD>`, under the
`registered_strategy_research` allowance of the
[November 14 review](../RESEARCH_RESET_REVIEW_20261114.md). The claim and the
single scoring (`--fit`) each need the owner's separate word. Scheduled
training stays blocked, the holdout stays unscored, consumed budgets stay
consumed and the real-money gate is unchanged.

- Contract: `config/earnings_announcement_trial_campaign.json`, `status:
  draft_not_registered` (to become `registered`). Does not exist yet.
- Runner: `ai_trading/tools/earnings_preannouncement_trial.py`. Written and
  tested on synthetic data only (`tests/tools/test_earnings_preannouncement_trial.py`);
  it has read no market, vendor or EDGAR data. Its contract must also set the
  fields listed under "Contract fields the runner adds" below. It reads the
  holdout window from `config/research_reset.json`, requires the contract to
  repeat it, and refuses any input file with a row dated inside it after
  reading only the file's date columns.
- Input parsers (offline, no download code):
  `ai_trading/tools/earnings_trial_edgar.py` (EDGAR submissions JSON to the
  `filings` input) and `ai_trading/tools/earnings_trial_sharadar.py` (TICKERS
  and SEP exports to `securities` and `prices`). They read local files from a
  git-ignored directory and were tested on synthetic fixtures only; each
  assumption about the real file layout must be checked against real files.
- Ledger: `artifacts/earnings_announcement_trial_<YYYYMMDD>/campaign_state.json`
  (gitignored), created with `experiment_ledger.register_campaign` before any
  data is acquired.
- `APPROVED (Nov 26):` the campaign id's date suffix is the registration date
  (OD0); the date itself is set at registration.

## Hypothesis

Liquid US common stocks earn a positive abnormal return over the sessions
leading into a scheduled quarterly earnings release, **up to and including
the first session whose close reflects the release**. The deciding
comparison is the same universe held equally at the same exposure, so only
the timing counts. The return must also beat cash after 2 bps per side.

The rule, in one sentence: for each stock in a 500-name liquid universe,
predict the next release's reaction session from the firm's own past
releases; buy in the closing auction six sessions before the predicted
session; sell in the closing auction of the first session that can react to
the actual release, once that release has publicly occurred; if no release
has occurred five sessions after the predicted session, sell then.

The economic motivation has two parts, and the literature does not settle
their relative size after 2010:

- **An announcement risk premium** that is earned when the uncertainty
  resolves (Savor and Wilson 2016; Liu, Mao, Tang and Zhou, working paper
  2023). After 2004 it survives in the 500 largest US stocks (Ogneva, Xia and
  Ye, working paper 2024) and disappears in the all-stock universe (Heitz,
  Narayanamoorthy and Zekhnini, working paper 2020).
- **A pre-announcement upward price bias** from intermediaries providing
  liquidity asymmetrically (Johnson and So 2018). This bias was large in the
  1990s, gone in their 2007–2012 sub-period, and reverses after the release.

The design exits at the close of the reaction session so that it collects
the first part. It does not hold into the post-release reversal of the second
part.

This is the same hypothesis as the first draft (the earnings-calendar
premium in liquid stocks, long-only, one version), with the exit changed by
the owner from "the session before the predicted date" to "through the
release".

## Sources and read status

| Source | Read status | Used for |
| --- | --- | --- |
| Johnson & So (2018), JAR 56(1) 217–263 | **Full text**, MIT author manuscript (Sept 2017); online appendix not read | Day-by-day returns on reaction-corrected actual dates, 1993–2012 (Table 4); sub-periods; volatility splits (Table 6); the exit at R, not R+1 |
| So & Wang (2014), JFE 114(1) 20–35 | **Full text**, MIT author manuscript | The reversal mechanism through the release (Tables 2, 5); causal date-prediction accuracy (Table 7) |
| Frazzini & Lamont (2007), NBER WP 13090 | Full text | Month-level date accuracy; day-level pre-window on **actual** dates (Table VII) |
| Savor & Wilson (2016), JF 71 | Full text of the December 2011 working draft; JF version not read | Announcement-**week** premium on actual dates; the year-ago + 52-weeks date rule and its accuracy |
| Cohen, Dey, Lys & Sunder (2007), JAE 43 | Full text of the 2004 WP | Expected-date versus actual-date premia; the early-reporter effect |
| Barber, De George, Lehavy & Trueman (2013), JFE 108 | Full text | International, annual reports only; not US quarterly evidence |
| Aboody, Lehavy & Trueman (2010), RAST 15 | Full text | [−4, 0] actual-date return; past-winner concentration |
| Heitz, Narayanamoorthy & Zekhnini (2020 WP) | Full text | All-stock premium gone after 2004 |
| Ogneva, Xia & Ye (2024 WP) | Section 2 and Table 1 | Top-500 announcement-week premium survives after 2004 |
| Liu, Mao, Tang & Zhou (2023 WP) | Sections 3–4 (Jan. and Oct. 2023 versions) | S&P 500 reaction-session mean (11–12 bps) and standard deviation (3.86%), 2010–2021 |
| Levi & Zhang (2015), JFE 118 | **Abstract only** (no open copy) | Not relied on |
| Chari et al. (1988); Ball & Kothari (1991); Beaver (1968); McLean & Pontiff (2016); Hou, Xue & Zhang (2020) | Not read | Not relied on |

The working file with the extraction is the session's
`literature-settlement.md`, Sections 1–7; it is not checked in. The source
precondition of the first draft (read Johnson & So and the Savor–Wilson
event-window table before registration) is **met**. Record it in
`source.read_status` as author manuscripts, not published versions.

## The fixed specification

One specification. No grid, no tuning. Times are America/New_York (zoneinfo);
sessions follow the exchange calendar, with early closes treated as sessions.

| Item | Fixed value | Why |
| --- | --- | --- |
| Universe | Rebuilt on the first session of each month from data through the prior session. Members: category *Domestic Common Stock* or *Domestic Common Stock Primary Class* (`SETTLED (Dec 5):` the vendor labels the main share class of a company with more than one listed class separately; this amends the November 26 value, and the secondary class stays out) with primary listing NYSE, NASDAQ or NYSE American (the vendor labels NYSE American `NYSEMKT`), delisted names included. `SETTLED (Dec 5):` per vendor documentation Sharadar TICKERS is a snapshot with one row per security and its last recorded category and exchange, with no dated history, so the universe uses each security's last recorded category and exchange over its whole priced life, with its existence dated by its first and last price dates; this is a stated limitation of the trial. `IMPLEMENTED (Dec 5):` the Sharadar parser declares `dated_existence_last_recorded_attributes`, the contract names it (`securities_master.basis`), the runner accepts it from that parser only and writes the limitation into every result and the claim's signature, and a snapshot is still refused; unadjusted close ≥ $10 on the prior session; at least 63 sessions of history; the **500** with the highest median daily dollar volume (unadjusted close × volume) over the prior 63 sessions. Never re-ranked mid-month. | After 2004 the announcement premium survives in the 500 largest names and not in the full universe (OXY Table 1). No paper ranks by dollar volume; how closely this list matches a market-cap top 500 is reported. |
| Release events | SEC Form 8-K filings that list **Item 2.02**, per issuer CIK, with the EDGAR acceptance date-time. The first Item 2.02 filing per CIK in any 60-calendar-day span is the release; later ones in that span are ignored for **history**, but see the exit rule. | Public, time-stamped, and includes issuers that later delisted. |
| Release session R (history) | The first session whose close is after the acceptance time; on an early-close session that is the actual close (13:00), not 16:00 (`APPROVED (Nov 26):` A9 = `actual_session_close`). **Acceptance-lag rule:** if the filing's period-of-report (event) date is earlier than its acceptance date, R = the first session on or after the period-of-report date. The time of day is then unknown, and such events are counted. | The first close that can reflect the news. The lag rule stops a late filing from moving the prediction one session late (settlement §5). |
| Predicted session P | From the firm's own past release sessions known before the 15:45 decision on P−6: **(1)** P₀ = the first session on or after R(k−4) + 364 calendar days. **(2)** If 56 ≤ P₀ − R(k−1) ≤ 119 calendar days, P = P₀. **(3)** Otherwise, or if R(k−4) is missing, P = the first session on or after R(k−1) + G, where G = the median of the firm's last up to four inter-release gaps (calendar days). Fewer than two gaps: not traded, counted. Steps 1–3 never use a release accepted at or after the decision time. | Savor–Wilson steps 1 and 3 with fixed bounds instead of fitted size-peer percentiles (settlement §3). P is a predicted **reaction** session, because the history uses R. |
| Ticker mapping | CIK → ticker from a point-in-time securities master as of the entry date. A CIK that is missing, or that maps to more than one ticker that day, is not traded (counted). `SETTLED (Dec 5):` the CIK comes from the TICKERS `secfilings` link, which per vendor documentation carries it. TICKERS has no dated history (one row per security, last recorded values), so the mapping uses each security's last recorded CIK over its priced life, under the master ruling above. | Reused tickers broke earlier probes. |
| **Entry** | Market-on-close at the close of session **P−6**, decided at 15:45 ET from information available then. | Six sessions of lead time put a release up to five sessions earlier than predicted inside the hold; it is not lost. Returns were positive from t−6 in 1993–2012 (J&S Table 4). `APPROVED (Nov 26):` P−6 (OD6 = 6). The alternative was P−3. |
| **Exit (hold through the release)** | At 15:45 ET on each session D after the entry session, check whether an Item 2.02 8-K by the CIK has been **accepted at or after the 15:45 entry decision and before 15:45 ET on D** (a filing stamped exactly 15:45:00 is seen at the next session's decision; `APPROVED (Nov 26):` A2 = `accepted_strictly_before_decision_time`, one rule for prediction, no-entry and exit; this replaces the earlier wording "no later than 15:45"). If yes, sell market-on-close at the close of D. If none has been accepted by 15:45 ET on **P+5**, sell market-on-close at the close of P+5 (**time stop**). At most one entry per CIK per predicted event; no re-entry. | Uses only releases that have **publicly occurred** on EDGAR by the decision time. See "How the exit works" below. |
| Exit session relative to R | Release accepted before 09:30 on D (before the open): exit at the close of D = **R**. Accepted 09:30–15:45 on D: exit at the close of D = R. Accepted after 16:00 on D, or on a non-session day (after the close): R is the next session D′; known at 15:45 on D′; exit at the close of D′ = **R**. Accepted 15:45–16:00 on D: R = D, but it is not known at 15:45, so exit at the close of D+1 = R+1 (counted). Acceptance later than the press release: exit at R+1 or later (counted). | Johnson & So: the reaction-corrected day t is insignificant pooled and positive in low-volatility stocks. Days t+1 and t+2 are negative against non-announcers (−6.7 bps, t = −4.8; −5.3 bps, t = −4.4). So the exit is at the close of R, not R+1. `APPROVED (Nov 26):` close of R (OD4 = `close_of_R`); R+1 is reported only. |
| Prediction misses | **Early** (release accepted after the P−6 decision but before P): the exit rule fires at that release's R. The hold is shorter, and the release is captured. **Late** within P+5: hold until R, at most 11 close-to-close intervals; captured. **Late beyond P+5**: time stop at P+5, release missed (counted as `time_stopped`). **Released before the P−6 decision:** no entry (no-entry rule below). | Mechanical in every case. Early releases carry good news on average and late ones bad news (Cohen et al.; Savor–Wilson). Both are kept, and the timing classes are reported. `APPROVED (Nov 26):` time stop P+5 (OD5 = 5; matches the ±5-session support band). |
| Scheduled dates | **Not used.** Neither entry nor exit uses a company-announced or vendor "expected/confirmed" date. | No point-in-time record of announced dates is in the planned data, and vendor calendars can be back-filled. Using only EDGAR acceptance times keeps the exit causal. |
| No entry | Not in that month's universe; an Item 2.02 release by the same CIK accepted in the 45 calendar days before the 15:45 decision on P−6 (it already reported); no valid daily bar on P−6; the CIK is already held; P+5 after the last development session; P−6 before the first scoring session. | All causal at the decision time. |
| Delisting while held | Exit at the last available close. In a required stress case, −30% replaces that exit return. | As in the swing contract. |
| Sizing | Each new position gets 1% of equity, held at that weight (no drift), never resized. Gross exposure is capped at 100%: if a session's new entries would exceed the cap, all of that session's new entries are scaled down equally to fit. No leverage. | No sizing parameter to fit. `APPROVED (Nov 26):` 1% (OD8, `sizing.slot_weight: 0.01`). |
| Costs | **2 bps per side decides.** At 5 bps per side the strategy must still beat the control (stress). 1 bp and 10 bps are reported. Costs apply to every entry and exit. | Auction fills pay no spread against the auction price; the SEC fee on sales is about 0.28 bps. |
| Deciding control | **Exposure-matched equal-weight universe:** each session, the strategy's gross weight spread equally over all current universe members, at no cost. | Closest analogue to the literature's non-announcer benchmark; removes market, size and earnings-season drift. |
| Second control | **Exposure-matched SPY**, at no cost. | The owner's practical question and the real-money gate's benchmark. `SETTLED (Dec 5):` SPY `closeadj` from Sharadar Fund Prices (in the Prices plan; same adjustment as OD13). Needs its download and a benchmark parser. |
| Statistic | Mean net strategy return per close-to-close session over all scoring sessions (zero when flat), and the mean paired difference against each control. | Keeps calendar order for the block bootstrap and absorbs same-day cross-correlation. |
| Uncertainty | Circular block bootstrap of the session series: 21-session blocks, 10,000 replicates, seed **20261124**, lower bound = 1.25th percentile. Blocks are not lengthened after seeing data. | As in the last four contracts. |

### How the exit works, step by step

1. Entry is made at 15:45 on P−6, from P computed from past releases only.
2. Each later session at 15:45, the runner asks one question: has EDGAR
   accepted a new Item 2.02 filing for this CIK since the entry decision?
   - That is public information at 15:45: the filing has already been
     accepted.
   - The real release time is never read from a future record.
3. If yes, sell in today's closing auction. For a before-open or intraday
   release this close is R; for an after-close release the previous evening,
   it is also R.
4. If no release by 15:45 on P+5, sell at that close.
5. Any Item 2.02 accepted inside the hold triggers the exit, including a
   mid-quarter preliminary result. Such filings are counted. Duplicates
   cannot occur, because the no-entry rule requires no Item 2.02 in the prior
   45 days.

EDGAR acceptance can come later than the press release. The rule is then
**late, never early**: it never uses information before it is public. The
share of exits at R+1 or later is reported.

`SETTLED (Dec 5):` per Regulation S-T Rule 13 (17 CFR 232.13), a filing
that starts after 17:30 ET gets the next business day's filing date; Form 8-K
is not among the forms allowed until 22:00. Whether EDGAR also waits until the
next business day to disseminate it is unverified, so the contract takes the
later reading, which can only delay: a filing accepted after 17:30 New York
time, or on a day that is not a federal business day, counts as public at
06:00 New York time on the next federal business day
(`release_session_rule.late_acceptance_visibility`), for both the exit and R.
Federal holidays follow 5 U.S.C. 6103 with observed days; closures by
executive order are not modelled (a stated limitation).

### Pass (all required; one version, long-only)

1. Adequate support (below).
2. Bootstrap lower bound of the mean paired difference against the
   **equal-weight universe control** above zero at 2 bps per side.
3. Bootstrap lower bound of the mean net return against cash above zero at
   2 bps per side.
4. Mean paired difference against **exposure-matched SPY** above zero at
   2 bps.
5. Mean paired difference against the equal-weight control above zero at
   5 bps per side.
6. Mean paired difference against the equal-weight control above zero in at
   least two thirds of scoring calendar years (6 of 9 under window A; 14 of
   21 under window B).
7. Mean paired difference against the equal-weight control above zero under
   the −30% delisting stress.
8. Window B only: mean paired difference against the equal-weight control
   above zero in the 2016–2025 sub-period on its own (decay check).

**Retire:** support adequate and any criterion failed. No change to the
universe, prediction rule, entry, exit, time stop, execution, sizing, costs,
controls or acceptance follows.

**Inconclusive (budget still consumed):** support inadequate after the claim,
for example fewer executed events than the threshold below.

**Reported only (they decide nothing and cannot rescue a fail):**

- **Decomposition of each event's return** into the pre-release part (entry
  close to the close of the session before the exit session) and the exit
  session's return. This shows whether a result is a pre-announcement drift
  (Johnson & So) or an announcement premium (Savor–Wilson, Liu).
- **Timing classes:**
  - early: exit before P−1;
  - on time: exit within P−1 … P+1;
  - late: exit within P+2 … P+5 with a release;
  - time-stopped: no release by P+5;
  - not entered because the firm had already reported.

  Each class is reported with counts and mean net return.
- Exits at R+1 or later (acceptance lag, or a 15:45–16:00 acceptance).
- The first draft's version (exit at the close of P−1), and an R+1 exit. Both
  are labelled as alternative versions that were not chosen.
- A per-event abnormal return against the same-day equal-weighted mean of
  universe non-announcers (the Frazzini–Lamont benchmark), with a t-statistic
  clustered by calendar quarter. If it disagrees in sign or significance with
  the bootstrap, that is flagged.
- Results by:
  - year;
  - market-cap tercile;
  - trailing 63-session volatility tercile (Johnson & So's split);
  - prior-12-month return tercile (Aboody–Lehavy–Trueman);
  - before-open versus after-close release (by acceptance time);
  - the stock's own return over the three sessions before entry, in
    quintiles (So & Wang's split).

  All of these are computable causally.
- The regression of the session paired difference on SPY's return, to show
  whether earnings-season beta explains the result.
- The share of entries scaled down by the 100% cap.
- 1 bp and 10 bps cost tiers; Sharpe ratio, maximum drawdown, average
  exposure, annual turnover.

### Support thresholds

Checked from dates only before the claim (`--support-audit`; no price or
return is read). `APPROVED (Nov 26):` window B (OD2), so the window B column
applies.

| Threshold | Window A (10-year tier) | Window B (full history) |
| --- | --- | --- |
| Scoring sessions | ≥ 2,000 | ≥ 4,800 |
| Supported years (≥ 230 sessions and ≥ 1,200 eligible events, counted by entry-session year) | ≥ 8 | ≥ 19 |
| Eligible events: entered in the dates-only schedule with positive weight after the gross cap (`APPROVED (Nov 26):` A22 = `entered_with_positive_weight`) | ≥ 12,000 | ≥ 30,000 |
| Median universe size | ≥ 480 | ≥ 480 |
| Releases accepted within [P−5, P+5] (the capture band) | ≥ 60% | ≥ 60% |
| Releases accepted within [P−1, P+1] | Reported only, no threshold (`APPROVED (Nov 26):` OD10 = null) | same |
| Item 2.02 filings whose period-of-report date is earlier than the acceptance date | At most 10% (`APPROVED (Nov 26):` OD11 = 0.10); the measured share comes from the audit | same |
| Events whose universe-ranking window contains that event's own release session | **0** | **0** |
| Universe members with a resolved CIK | ≥ 95% | ≥ 95% |

For comparison: So & Wang's causal median-lag rule put 34% of all-stock
releases within ±1 trading day (1996–2011). Savor–Wilson's year-ago rule put
under 50% in the same week. Large caps should do better, but no published
day-level figure exists for them.

After the claim, the trial needs ≥ 10,000 executed events (window A) or
≥ 25,000 (window B); otherwise the outcome is
`inconclusive_budget_consumed`.

**A pass permits** one untouched consistency check on the reserved holdout
(below), then at least eight weeks on the paper account. It grants no
promotion, runtime or real-money authority (`promotion_authority: false`,
`runtime_authority: false`).

## How this differs from the consumed hypotheses

| | Consumed relatives | This trial |
| --- | --- | --- |
| `swing_reversal_trial_20261115` | 300 liquid stocks ranked by 5-session sector-relative **return**; buy the bottom 30 at the next open; 5-session grid | No return signal; entry set by a **calendar of predicted releases**; exit set by the actual release; closing auction both legs; per-name timing, no ranking. **Shared mechanism risk:** see the box at the top and the diagnostic below. |
| `opening_range_trial_20261118` | Intraday breakout in stocks ranked by opening relative volume | Multi-day; no price or volume trigger |
| `weak_close_trial_20261120` | IBS in SPY/QQQ; MOC to next close | Single stocks; event calendar; 1–11 intervals |
| `cross_sectional_momentum_trial_20261018`, `research_reset_trend_20260908` | 60/63-session price trend on 6 ETFs | No lookback price filter |
| Day-sleeve / AAPL / intraday-momentum / liquidity-reversal | Intraday models and rules | No intraday data |

No registered contract has used an earnings calendar or any other
corporate-event calendar. This trial shares two things with the swing
reversal trial: the liquid-stock universe, and the 2016–2025 years under
window A. Budgets are per hypothesis, not per date range; the reuse is
counted under multiple testing.

### Owner ruling (November 25, 2026)

The owner ruled this hypothesis **distinct** from
`swing_reversal_trial_20261115` and required the diagnostic below. It will
be recorded at registration as `distinct_from_consumed.owner_ruling`.

After the literature finding in the box at the top was put to the owner, the
owner delegated the decision on whether the ruling stands (November 25, 2026).
Decision: the ruling **stands, with one condition**. The hypothesis is treated
as distinct only if its result does not depend on the consumed reversal bet.
The second part of the overlap diagnostic therefore becomes a pass condition:
entries outside the reversal loser basket must meet the primary criterion on
their own. If they do not, the trial fails with the label
`overlaps_consumed_reversal`, and the budget is consumed. The owner can
overrule this before registration. **Approved (Nov 26): kept.**

### Overlap diagnostic (pre-registered; the out-of-basket test is a pass condition)

Purpose: show whether the trial was, in practice, the retired reversal bet.

- For every entry in the trial, on its entry session, compute the swing
  trial's loser basket from the same frozen data. Within this contract's
  universe, the basket is the 30 stocks with the lowest trailing 5-session
  return relative to their sector (the swing trial's signal definition). The
  swing trial's 300-stock cut is applied as a second variant.
- Report:
  - the share of entries that are in that basket;
  - the share expected by chance (30 divided by the universe size on that
    session, averaged over entries);
  - the ratio of the two;
  - the mean net return per entry, separately for entries in and out of the
    basket, with counts.
- It uses only data already inside the trial's window. It is computed in the
  same run as the trial, after the support audit, and never read before the
  claim.
- It cannot rescue a failing result. It can sink a passing one:
  - **Pass condition.** The out-of-basket entries must meet the primary
    criterion on their own (30-stock basket variant; the 300-stock variant is
    reported only). If they do not, the trial fails and is labelled
    `overlaps_consumed_reversal`.
  - **Reported only.** If the in-basket share exceeds twice the chance share,
    the report says so in its first paragraph for the owner to weigh.
- Sector labels come from the same source as the universe file. Entries
  without a sector label are counted and reported, not dropped silently.

Reading note, added in this draft and not a change to the diagnostic: So &
Wang (2014) predict that recent losers out-earn recent winners through an
earnings release. A higher in-basket mean is therefore expected and is not
on its own evidence of overlap.

## Usable date range

`APPROVED (Nov 26):` window B (OD2 = B, full history). The tier itself is
bought on the owner's word. `SETTLED (Dec 5):` its first price date is
1997-12-31; `price_history_start` and `development_start` are 2004-01-02, so
every trailing window has full data at the first scoring session.

- **Window A (Prices, 10 years):** prices from about December 2016
  (`PENDING DATA:` the tier's exact first date). Scoring sessions
  **2017-04-03 to 2025-12-31**, after the 63-session universe warm-up.
  Releases come from EDGAR from 2016-01-01, so that 2017 predictions exist.
  About 8.75 years.
- **Window B (Prices, full history):** scoring **2005-04-01 to 2025-12-31**;
  releases from 2004-08-23, the first date Item 2.02 existed. About 20.75
  years.
  - Both windows are wholly after the 2004 break in the all-stock premium
    (Heitz et al.; August 2004 Form 8-K rules).
  - No registered trial has read 2005–2015 single-stock data.
  - Criterion 8 guards against an effect that existed only in the earlier
    decade.
  - Unverified, from memory: earnings releases were furnished under 8-K Item
    12 from March 2003. Using them would let scoring start in 2004. This
    draft does not use them.

Either way the window ends 2025-12-31.

- The shared development-date check refuses any 2026 row.
- The holdout is never read during development.
- Acquisition requests end on 2025-12-31, so no holdout row ever reaches
  disk.
- The last entry is the last P−6 whose P+5 falls on or before 2025-12-31.

## Data needed (and what is still pending)

All fields that depend on the unpurchased survivorship-free price
subscription, or on facts not yet checked, are listed here once.

Settled on December 5, 2026 (decision sheet, section 3): the tier is full
history from 1997-12-31; TICKERS carries the CIK in its `secfilings` link and
includes delisted stocks with first and last price dates, but no dated
history; `closeadj` is a total-return close (OD13); EVENTS has no time of day;
EDGAR hours and after-17:30 dating are documented; SPY comes from Sharadar
Fund Prices; market caps are unavailable in the Prices plan; IR1 is the
filing headers' New York time, confirmed on a sample. Still open: the campaign
id and registration. The universe categories add `Domestic Common Stock Primary Class`.

| `PENDING DATA:` item (as drafted) | What settles it |
| --- | --- |
| Sharadar tier: window A (10 years) or B (full history), and the tier's exact first price date | The owner's subscription choice (December 3 reminder); the vendor's documentation for that tier |
| Whether TICKERS carries a CIK or SEC-filings link, and delisted common stocks with listing/delisting dates | Vendor documentation, then a dates-only probe after purchase |
| Whether ACTIONS (splits, dividends) or a total-return adjusted close is included, which fixes dividend handling | Vendor documentation. Rule fixed in advance: total-return adjusted close if available; otherwise price return, with dividends reported as omitted |
| Whether Sharadar EVENTS includes 8-K Item 2.02 **with time of day** | Vendor documentation. Without time of day, EVENTS cannot support the exit rule, so EDGAR is required |
| EDGAR access: the declared User-Agent string the SEC requires | The owner supplies it; it is not invented or taken from project files |
| EDGAR dating and dissemination of 8-Ks accepted after 17:30 ET; whether Item 12 (2003–2004) filings exist in the submissions data | SEC.gov documentation; a dates-only probe |
| Share of Item 2.02 filings accepted after their period-of-report date (acceptance lag) | Support audit (dates only) |
| Share of releases within P±1 and P±5 for this universe | Support audit (dates only) |
| Overlap of the dollar-volume top 500 with a market-cap top 500 | Support audit (dates and shares outstanding; no returns) |
| Final support-threshold numbers | Window choice, then the owner |
| SPY daily bars for the second control | `SETTLED (Dec 5):` Sharadar Fund Prices, SPY `closeadj`, 2004-01-02 to 2025-12-31 (Alpaca history is understood to start in 2016, too late for window B) |
| Data volume and licence terms on retention after cancelling | Vendor documentation, recorded before acquisition. Rough size: 10,000–15,000 tickers of daily rows, 0.5–2 GB uncompressed for full history; kept out of git |

Acquisition is done once, after registration, outside market hours, with a
hash manifest carrying this contract's hash. It refuses, writing nothing, on
any of these:

- any row after 2025-12-31 or before the window;
- a missing or duplicated SPY daily bar;
- more than 1% of universe-month members without bars on more than 1% of
  their sessions;
- more than 5% of universe members without a resolvable CIK;
- an EDGAR or EVENTS fetch failure rate above 1%.

## Expected counts (from the definition, not from data)

- About 500 names × 4 releases ≈ 2,000 predicted events a year. After the
  already-reported skip and non-members, perhaps 1,500–1,800 are executed.
- Holds run from 1 to 11 close-to-close intervals: 6 when on time, fewer when
  early, more when late. Assume an average of about 6 to 6.5.
- That gives about 36–45 open positions on average, concentrated in the four
  earnings seasons, with peaks above 100. The 100% cap will bind in the
  busiest weeks more often than in the first draft. The cap-scaled share is
  reported.
- Average exposure is about 35–45% of equity.
- One-way turnover is about 15–18× equity a year. At 2 bps per side that
  costs about 0.6–0.7% of equity a year; at 5 bps, about 1.5–1.8%.

## Prior and power (assumptions, not measurements)

**The first draft's anchor is withdrawn.** It took a 9.9%-a-year
announcement-week premium, spread over five pre-announcement days, as about
20 bps. That number was for the whole announcement week, on actual dates,
before 2010. It was not a predicted-date, post-2004 figure.

**Evidence for the hold-through window (P−5 … R, top 500, after 2004/2010):**

| Component | Evidence | Per event |
| --- | --- | --- |
| Pre-release sessions | Johnson & So: 0.2 bps over t−4…t−2 in 2007–2012 (t = 0.04); 1.9 bps in low-volatility stocks pooled. Liu et al.: a few bps a day rising into the event. | about 0–5 bps |
| Reaction session R | Liu et al. (S&P 500, 2010–2021): 11 bps mean against a 4-bps non-event baseline (about 7 abnormal). Johnson & So, low and mid-low volatility, day t: +14 and +25 bps (1993–2012). So & Wang, largest size quintile, (−1, +1) average about 21 bps (1996–2011). | about 7–20 bps |
| Whole announcement week, actual dates | Ogneva, Xia & Ye, top 500 after 2004: 27–30 bps/week (t ≈ 3.8–4.0). Heitz et al., all stocks after 2004: about 0. | upper reference |
| Prediction error | Releases inside [P−5, P+5] are captured, assumed 75–90% for large caps. Releases outside are lost: either no entry, or a time stop. | × about 0.8–0.9 on the reaction part |

**Central prior:** about **10 bps gross, about 6 bps net** per event at
2 bps per side. Plausible range: −5 to +20 bps net. The low end is the Heitz
reading (all of it gone); the high end is OXY's full week surviving intact.

The prior for the first draft's exit-before version falls to about 0–3 bps
gross, about −3 bps net, after Johnson & So's sub-period and volatility
results.

**Variance (what holding through costs):**

- The five pre-release sessions of a top-500 stock: idiosyncratic standard
  deviation about 3–3.5% (first draft's assumption).
- The reaction session: about **3.9%** (Liu et al., S&P 500, 2010–2021, raw).
- Combined, with some late holds of up to 11 intervals: about **5–6% per
  event** (5.5% used below). The first draft used 3–4%.
- So per-event variance is roughly **2.5 times** the first draft's.
- The extra variance is mostly earnings-surprise noise. It is largely
  idiosyncratic, so it is assumed to inflate under season clustering by a
  factor of 1.5–2.0. The first draft assumed 2–2.7 for the pre-window.

**What that implies (z = 2.24 for the 1.25th-percentile lower bound; 80%
power adds 0.84):**

| | Window A (~14,000 events) | Window B (~32,000 events) |
| --- | --- | --- |
| Independent-event standard error | 4.6 bps | 3.1 bps |
| With clustering (×1.5–2.0) | 7–9 bps | 4.6–6.1 bps |
| Observed net mean needed for criterion 2 | **16–20 bps** | **10–14 bps** |
| Minimum detectable net effect at 80% power | **22–28 bps** | **14–19 bps** |
| First draft (exit before), same row | 13–18 bps needed | about 10 bps |

- **Sample needed:** to detect the central prior (6 bps net) at 80% power
  with this variance, the trial would need roughly 200,000–250,000 events.
  That is far beyond either window.
- **What the trial can actually do:** detect a large-cap announcement premium
  that has survived at close to the OXY full-week size. It cannot detect a
  premium of the size the central prior expects.

**Pass probability (assumed):**

- Method: true net effect ~ N(6, 8²) bps. Criterion 2 is passed with the
  probability that the observed mean clears the needed value. That is
  discounted for criteria 3–8, which are correlated with it but not implied
  by it.
- Window A: about **5–10%**.
- Window B: about **10–15%**.
- The first draft's exit-before version on the same basis: about 2–5%.

**Main driver:** the earnings-surprise variance added by holding through the
release. It raises the needed mean by about 1.2× in window A. It is offset,
more than fully, by moving the hold onto the reaction session, where the
remaining post-2010 large-cap premium is. The binding unknown is still
whether the top-500 premium survived (OXY: yes to 2022; Heitz: not in all
stocks). Costs (4 bps per round trip) matter, but they do not decide this.

## Multiple testing

- One hypothesis and one deciding version.
- By the weak-close contract's count, this is the **thirteenth** hypothesis
  tested in this programme, and none has passed
  (`docs/RESEARCH_RESET_AMENDMENT_20261120_WEAK_CLOSE.md`).
- The lower bound stays at the 1.25th percentile. The chance of at least one
  false pass in thirteen independent attempts at that level is roughly 15%.
- That is why a pass leads to the holdout check and paper trading, not to
  real money.

## Holdout policy

- 2026-09-09 to 2026-12-08 is not read during development.
- If, and only if, the trial passes, the holdout is the single untouched
  consistency check:
  - the frozen rules are scored once, on predicted events whose entry and
    exit (including the P+5 time stop) both fall inside the window (roughly
    the Q3-2026 season, about 400–500 events);
  - the data is acquired after December 8 and after the pass;
  - the 2026 warm-up months are read only to build the universe and the
    prediction history.
- **Pass:** mean paired difference against the equal-weight control > 0 at
  2 bps **and** mean net return > 0 at 2 bps.
- **Fail:** anything else, including missing data. The hypothesis is then
  retired.
- The holdout is never re-scored, and a fail is never followed by a variant
  on the same window.
- `APPROVED (Nov 26):` adopted as written (OD12). It reads 2026 data outside
  the holdout for the warm-up; earlier contracts did not need that. The
  runner only records the flag: it refuses any holdout run, and its readers
  refuse any input row dated inside the holdout that `config/research_reset.json`
  states. The check needs its own reviewed code.

## Safeguards (how this test could fool us)

| Trap | Safeguard |
| --- | --- |
| **Look-ahead through actual dates** | P uses only releases accepted before the P−6 decision. The exit uses only Item 2.02 acceptances at or before 15:45 on the exit session. No vendor "next earnings date" or scheduled-date field is used. Runner tests: (1) moving or deleting any release accepted after the P−6 decision changes no entry; (2) moving a release's acceptance from 15:44 to 15:46 on session D moves its exit from D to D+1 and changes nothing earlier; (3) changing anything after 15:45 on D changes no decision on or before D. |
| **EDGAR acceptance lag** | For history: the period-of-report rule for R. For the exit: acceptance time only, so the exit can be late, never early. Both lag shares are reported, and the history share has a ceiling in support. |
| **Survivorship** | Sharadar includes delisted names, and EDGAR covers delisted CIKs (probe precondition). The −30% delisting stress applies. Time-stopped events (no release, or very late) stay in the sample and are counted. |
| **Clustering and overlapping events** | The decision uses the calendar-time session series with 21-session block bootstrap. A quarter-clustered event-level t-statistic is reported, and any disagreement is flagged. Blocks are fixed in advance. |
| **Earnings-season beta and seasonality** | The deciding control is exposure-matched session by session. The regression on SPY is reported. Announcer betas rise around releases (Patton–Verardo, via Savor–Wilson), so the beta estimate is reported, not assumed zero. |
| **Liquidity selection on future information** | The universe is ranked on the prior 63 sessions, ending before the month starts, and never re-ranked mid-month. The support audit must show zero events whose ranking window contains their own release. |
| **Timing news passing as a premium** | Early releases tend to carry good news and late ones bad news. Both are tradeable and kept. Timing-class results are reported, and a pass driven by one class must be stated as such. |
| **Past-winner and volatility concentration** | Prior-12-month-return and trailing-volatility tercile results are reported (Aboody et al.; Johnson & So). |
| **Liquidity-provision reversal (overlap with the retired swing trial)** | The pre-registered overlap diagnostic, and the reported So–Wang quintile split of each entry's prior 3-session return. |
| **Regime and window choice** | The owner picks window A or B before any data, from the subscription tier only. |

## Known weaknesses

- **The evidence is old or thin where it matters.** No paper tests predicted
  dates in large caps after 2010.
  - The day-level large-cap evidence after 2010 is one working paper (Liu et
    al.): 11 bps on the reaction day, about 1.1 standard errors above the
    non-event baseline.
  - The top-500 survival evidence is one working paper (OXY).
- **Holding through the release** adds overnight gaps of several percent per
  name and roughly 2.5× the per-event variance. The power section is honest
  about it: only a large effect can pass.
- **Mechanism overlap** with short-term reversal (box at the top).
- **Prediction error.** Predictions that are too late cost the pre-release
  sessions. Releases beyond P+5 are lost. Releases before the decision on
  P−6 are not traded.
- **Closing-auction execution through a retail API is unverified.** Open
  points: the cut-off (assumed 15:50), fractional MOC, and the paper simulator
  not modelling the auction. Whole-share rounding of a $900 slot is coarse
  for high-priced names. These are recorded under `open_items_before_paper`;
  they do not block the historical test.
- **The daily close is taken to be the auction price.**
- **CIK–ticker mapping** errors and reused tickers.
- **Seasonal concentration:** one bad season dominates a year.
- **Not untouched data** under window A: the swing trial read the same years
  and an overlapping universe from a different vendor.
- Dividends, taxes and borrow are ignored (long-only, no borrow).

## Preconditions before the trial is claimed

1. The source precondition is met (above). Record the read status in the
   contract.
2. The open owner decisions are settled, and the `PENDING DATA:` fields are
   replaced with facts.
3. A probe, on dates and counts only with no returns: Sharadar TICKERS
   contains delisted common stocks for the window, with CIKs; EDGAR or EVENTS
   returns Item 2.02 filings, with acceptance times, for a sample of delisted
   issuers.
4. The runner is written, with tests on synthetic data only:
   - the look-ahead tests in the safeguards table;
   - every exit case (before-open, intraday, after-close, 15:45–16:00,
     acceptance lag, early, late, time stop, a release inside the hold
     outside the 60-day dedupe);
   - a no-edge random walk scores ≈ 0 before costs, and a planted edge is
     recovered;
   - costs on both legs; cap scaling; delisting stress;
   - holdout and 2026 refusal at every stage;
   - a single claim: `budget_already_claimed` on a second fit, and a crash
     after the claim consumes the budget;
   - an independent pre-run review.
5. The amendment is adopted. The campaign id is appended to
   `registered_trials` in `config/research_reset.json`, the contract gets
   `status: registered`, and the ledger is registered before any data is
   acquired.
6. One acquisition, on the owner's word, outside market hours, with a hashed
   manifest.
7. The dates-only support audit passes.
8. The non-claiming preflight passes: source hashes, window bounds, no 2026
   row, price validity, CIK coverage.
9. `--fit` runs once, on the owner's separate word, from a closed-market
   window.

## Stop rule and decisions

- The trial is claimed once, immediately before scoring. There is no retry
  after a claim, even after a crash.
- A failed support audit or preflight blocks without consuming the trial.
- A failed or inconclusive result retires the hypothesis. It authorizes no
  tuning of any rule above, and the reported-only items cannot rescue it.

| Outcome | Status |
| --- | --- |
| All criteria met | `eligible_for_untouched_test_planning` |
| Support adequate, any criterion failed | `retired` |
| Support inadequate after the claim | `inconclusive_budget_consumed` |

## Contract keys (to mirror `config/weak_close_trial_campaign.json`)

`campaign_id`, `status: draft_not_registered`, `draft_notice`,
`authorization`, `owner_decisions`, `max_trials: 1`, `hypotheses:
["earnings_announcement_p6_through_release_top500_moc_long_only_v1"]`,
`versions` (long_only only), `ledger_note`, `source` (with `read_status`),
`economic_motivation`, `distinct_from_consumed` (with `owner_ruling` and
`mechanism_overlap_note`), `overlap_diagnostic`, `development_start`,
`development_end`, `holdout_start: 2026-09-09`, `holdout_end: 2026-12-08`,
`data_window_note`, `universe`, `event_source`, `release_session_rule`
(with the acceptance-lag rule), `prediction_rule`, `session_rules`
(America/New_York via zoneinfo; exchange calendar required), `entry`,
`exit_rule` (with `public_information_basis: edgar_acceptance_only`, the
exit-session cases and `time_stop: P+5`), `no_entry`, `sizing`,
`primary_per_side_cost_bps: 2`, `cost_tiers`, `cost_basis`, `cost_status`,
`controls`, `paired_difference`, `observation_unit`, `test_statistic`,
`expected_counts`, `power_note`, `folds: calendar_year_of_session`,
`support_thresholds`, `support_audit` (`required_before_claim: true`, kind
`event_and_session_date_only`), `acceptance`, `reported_only`,
`multiple_testing`, `bootstrap` (`circular_blocks_of_observations`, 21,
10000, 20261124, 0.0125), `decisions`, `survivorship`, `data_required`,
`acquisition`, `acquisition_manifest`, `availability_check`,
`preconditions`, `open_items_before_paper`, `stop_rule`, `holdout_policy`,
`promotion_authority: false`, `runtime_authority: false`,
`execution_assumption`, `limitations`, `runner`.

## Open owner decisions before registration

1. **Approve the hypothesis in its hold-through form.** Distinctness from
   `swing_reversal_trial_20261115` was ruled on November 25, 2026.
   *Recommendation:* approve only if a pass chance of roughly 5–15% is
   acceptable for one budget. Weigh the mechanism-overlap finding first.
   **Approved (Nov 26), with window B.**
2. **Sharadar tier: window A or B.** *Recommendation:* B. Its power is about
   1.5× better (needed mean 10–14 bps against 16–20), it is wholly
   post-2004, and it has the 2016–2025 decay check. **Approved (Nov 26): B.**
3. **Release-date source.** *Recommendation:* EDGAR, with the owner
   supplying the User-Agent string. The exit rule needs acceptance
   time-of-day, which EVENTS may lack. **Approved (Nov 26): `sec_edgar`.**
   The User-Agent string itself is still the owner's to supply.
4. **Exit session.** *Recommendation:* the close of R. The alternative is
   R+1; Johnson & So find t+1 and t+2 negative against non-announcers.
   **Approved (Nov 26): `close_of_R`.**
5. **Time stop.** *Recommendation:* P+5, which matches the ±5 support band.
   The alternative is P+10: more late releases captured, more non-event
   exposure. **Approved (Nov 26): 5.**
6. **Entry session.** *Recommendation:* P−6, which captures releases up to
   five sessions early. The alternative is P−3: less pre-release variance,
   but releases 3–5 sessions early are lost. **Approved (Nov 26): 6.**
7. **Execution.** *Recommendation:* MOC on both legs at 2 bps per side. The
   alternative is next-open at 5 bps. **Approved (Nov 26): MOC on both legs,
   `primary_per_side_cost_bps: 2`.** No approved decision uses a next-open
   fill, so the runner does not build one and refuses `next_open`.
8. **Slot size.** *Recommendation:* 1%. The alternative is 2%: more cap
   events (the 100% cap binds above 50 open positions instead of 100) and
   finer whole-share rounding. **Approved (Nov 26): 1%
   (`sizing.slot_weight: 0.01`).** (Corrected: the earlier wording had the
   2% trade-off reversed.)
9. **Deciding control.** *Recommendation:* the exposure-matched equal-weight
   universe, with SPY as the second control. **Approved (Nov 26).**
10. **P±1 accuracy.** *Recommendation:* report only, with no threshold. The
    ±5 capture band is what the hold-through rule needs. **Approved (Nov 26):
    report only (null).**
11. **Acceptance-lag ceiling.** *Recommendation:* refuse in the support audit
    if more than 10% of Item 2.02 filings are accepted after their
    period-of-report date. **Approved (Nov 26): 0.10**, fixed before the audit
    sees data; the measured share comes from the audit.
12. **Holdout consistency check.** *Recommendation:* adopt as written.
    **Approved (Nov 26): adopted** (recorded only by the runner).
13. **Dividend handling.** *Recommendation:* a total-return adjusted close if
    the tier has one; otherwise price return, with omission reported.
    **Settled (Dec 5): `total_return_adjusted_close`** (SEP `closeadj`, adjusted
    for splits, stock dividends, cash dividends and spinoffs).
14. **Item 12 filings (2003–2004) for window B.** *Recommendation:* no. Keep
    the 2005 start; it is post-break and needs no unverified source.
    **Approved (Nov 26): `["2.02"]` only.**
15. **Reported-only So–Wang split** (each entry's own prior 3-session return,
    by quintile). *Recommendation:* add it. It does not change the overlap
    diagnostic and helps read it. **Approved (Nov 26): `true`.**

### Contract fields the runner adds (readings the draft leaves open)

The runner has no defaults. Besides the decisions above, the contract must
set each field below, where the draft is silent or can be read two ways. A
field with one supported value asks the owner to confirm the runner's only
implemented reading; any other value is refused. **Approved (Nov 26):** every
row below except A8 and A23, at the decision sheet's section 2 values (they
are in the JSON draft). **Settled (Dec 5):** A8 = 06:00–22:00 (EDGAR's
hours); A23 = expected window 16:00–18:00 with at least 0.15, implausible
window 11:00–14:00 with at most 0.30.

| No. | Contract field | What it decides | Supported values |
| --- | --- | --- | --- |
| A1 | `session_rules.decision_time_on_early_close` | Decision time on an early-close session | `lead_minutes_before_actual_close` (only) |
| A2 | `session_rules.filing_visibility` | Whether a filing accepted exactly at a decision time is seen by it (one rule for prediction, no-entry and exit) | `accepted_at_or_before_decision_time`, `accepted_strictly_before_decision_time` |
| A3 | `universe.missing_bar_rule` | How the 63-session median dollar volume treats a missing bar | `median_over_available_bars_in_window`, `require_bar_on_every_window_session` |
| A4 | `universe.tie_break` | Order of names with equal median dollar volume | `security_id_ascending` (only) |
| A5 | `event_source.forms` | Which forms count (whether 8-K/A counts) | a list, e.g. `["8-K"]` |
| A6 | `event_source.dedupe_anchor` | What the 60-day span is measured from | `last_kept_release`, `last_any_filing` |
| A7 | `event_source.dedupe_boundary` | Whether a filing exactly 60 days later is ignored | `ignore_if_fewer_days_than_dedupe_days`, `ignore_if_at_most_dedupe_days` |
| A8 | `event_source.plausible_acceptance_window_new_york` | `PENDING DATA:` earliest and latest New York acceptance time accepted; any filing outside it, or at midnight, is refused | `{start, end}` as HH:MM |
| A9 | `release_session_rule.close_time_basis` | On an early close, whether "the 16:00 close" means the actual close | `actual_session_close`, `fixed_16_00` |
| A10 | `prediction_rule.fractional_median_gap` | Rounding of a fractional median gap | `ceil`, `floor`, `round_half_up` |
| A11 | `ticker_mapping.ambiguity_scope` | Which of a CIK's securities count when deciding it maps to more than one | `all_securities_of_the_cik`, `securities_in_universe_categories_and_exchanges` |
| A12 | `no_entry.recent_release_basis` | Whether the 45-day no-entry rule counts any Item 2.02 filing or kept releases only | `any_qualifying_filing`, `deduplicated_release` |
| A13 | `delisting.stress_mode` | What the -30% stress replaces | `replace_final_interval_return` (only) |
| A14 | `delisting.missing_bar_while_held` | A halt inside the hold | `carry_at_last_close` (only) |
| A15 | `sizing.same_close_exits_free_capacity` | Whether positions sold in the same closing auction free room under the cap (a delisting never does) | `true`, `false` |
| A16 | `sizing.zero_weight_entries_block_reentry` | Whether an entry the cap scaled to zero still counts as holding the CIK | `true`, `false` |
| A17 | `costs.entry_cost_interval` | Where the entry side is booked | `first_held_interval` (only) |
| A18 | `controls.equal_weight_universe_month` | Which month's members spread the control on a month-boundary interval | `month_of_interval_start_session`, `month_of_interval_end_session` |
| A19 | `controls.missing_member_return` | A universe member without a close: dropped from that interval, or carried at its last close like a held position | `drop_member_that_interval`, `carry_at_last_close` |
| A20 | `bootstrap.quantile_method` | Interpolation of the bootstrap percentile | `linear`, `lower`, `higher`, `nearest`, `midpoint` |
| A21 | `support_thresholds.capture_band_basis` | Whether "accepted within [P−5, P+5]" is measured by R or by the detection session | `release_session_R`, `detection_session` |
| A22 | `support_thresholds.eligible_event_definition` | What counts as an eligible event and toward a supported year (by entry-session year) | `entered_in_dates_only_schedule`, `entered_with_positive_weight` |
| A23 | `support_thresholds.acceptance_hours` | `PENDING DATA:` acceptance-hour check in the audit: an expected window (the after-close peak) with a minimum share, and an implausible window with a maximum share | `{expected_window, minimum_share_in_expected_window, implausible_window, maximum_share_in_implausible_window}` |
| A24 | `support_audit.universe_basis` | The "dates only" audit reads unadjusted close and volume to build the universe | `unadjusted_close_and_volume_no_returns` (only) |
| A25 | `overlap_diagnostic.return_window_end` | Where the trailing 5-session return ends | `entry_session_close`, `prior_session_close` |
| A26 | `overlap_diagnostic.unranked_entries` | Entries without a 5-session return | `out_of_basket` (only) |
| A27 | `overlap_diagnostic.pass_condition` | What "meet the primary criterion on their own" means | `out_of_basket_lower_bound_vs_equal_weight_at_primary` (only) |
| A28 | `overlap_diagnostic.subset_weights` | Weights of the out-of-basket positions | `full_run_weights` (only) |
| A29 | `overlap_diagnostic.label_rule` | When `overlaps_consumed_reversal` is applied | `only_when_other_criteria_pass`, `whenever_out_of_basket_fails` |
| A30 | `overlap_diagnostic.second_variant_ranking` | How the second variant's 300 names are chosen (`second_variant_universe_size: 300`) | `this_contract_dollar_volume_rank` (only) |
| A31 | `reported_only.alternative_versions` | The versions not chosen; the first draft's exit ends earlier if a release is detected first | from `close_of_R`, `close_of_R_plus_1`, `close_of_P_minus_1_or_earlier_detection` |
| A32 | `reported_only.trailing_window_end` | Where the trailing measures for the splits end | `entry_session_close`, `prior_session_close` |
| A33 | `reported_only.split_breakpoints` | Split breakpoints | `pooled_over_entries`, `universe_cross_section_on_entry_session` |
| A34 | `reported_only.prior_return_sessions` | Length of the "prior 12-month" return, in sessions | an integer |
| A35 | `reported_only.event_abnormal_benchmark` | Who the "non-announcers" are | `universe_members_not_held_that_session`, `universe_members_without_release_within_window` |
| A36 | `reported_only.non_announcer_window_sessions` | Sessions either side of a release that make a member an announcer | an integer |
| A37 | `reported_only.cluster_quarter_of` | Which session's quarter clusters the event t-statistic | `entry_session`, `exit_session` |
| A38 | `annualization` | Sessions per year for Sharpe and turnover (reported only) | an integer |

What each input file is comes from the provenance record its parser writes,
not from the data manifest: `accepted_at_basis: utc_instant` and the event
provider for filings; `as_traded` unadjusted close, volume rebuilt from SEP's
split-adjusted volume by the method in `input_readings.as_traded_volume_rebuild`,
and the contract's return basis for prices;
`securities_master_basis` equal to the contract's `securities_master.basis`
(`dated_existence_last_recorded_attributes`, which only the Sharadar TICKERS
parser writes; `static_snapshot` is refused); the benchmark symbol and the stock return
basis for the benchmark, from the Sharadar fund-prices parser. The runner
checks each record against the running parser's code hash, the contract hash,
the contract's `input_readings` and the file's hash, and checks the securities
master's structure itself. A record is still a file the owner must keep
honest; the owner verifies the vendor's time basis and adjustment basis at
acquisition. No parser exists for market caps (optional; unavailable in the
Prices plan).

Readings that change how the inputs are built are contract fields
(`input_readings`). Settled on December 5, 2026: IR2
`drop_after_loading_whole_file`, IR3 the vendor's column names with
`closeadj`, IR4 `split_adjusted_rescaled_by_close_ratio`, IR1
`new_york_wall_time` (each filing header's time; the submissions JSON time is
reported to mix bases between files; `utc_instant` would mean the JSON times),
IR5 at most 0.01 of filings whose JSON-minus-header gap is neither 0 nor New
York's UTC offset that day (4 hours in daylight time, 5 in standard time). As drafted: IR1 the EDGAR acceptance-time basis
(`utc_instant` or `new_york_wall_time`); IR2 EDGAR rows dated after
development end (`refuse`, which also serves files bounded by date at
acquisition, or `drop_after_loading_whole_file`, which parses every field of
every row with `json.loads` and then drops the late rows by date before any
other field of theirs is used); IR3 the SEP column names (per vendor
documentation, unverified on real files; the adjusted close follows OD13); IR4
how as-traded volume is rebuilt (implemented:
`split_adjusted_rescaled_by_close_ratio`). The runner refuses
`event_source.provider: sharadar_events`: per vendor documentation that table
carries a date only.

## What changed from the first draft

- **Exit:** from the close of P−1 to holding through the release. The trial
  now exits at the close of the first session after the release is public
  on EDGAR (normally R), with a P+5 time stop. This was the owner's decision.
  Hypothesis id and file names changed to match.
- **Johnson & So and So & Wang read in full.** The first draft's
  justification for exiting before the release is withdrawn. The
  mechanism-overlap finding is put to the owner; the ruling is unchanged.
- **The ~20 bps anchor is removed.** It is replaced by an evidence-based
  prior (about 6 bps net) and a recomputed power section: per-event standard
  deviation 5–6%, needed mean 16–20 bps (A) or 10–14 bps (B), pass chance
  about 5–10% (A) or 10–15% (B).
- **Date prediction:** Savor–Wilson steps 1 and 3, made mechanical (bounds
  56–119 days, median-gap fallback). The release session now has an
  acceptance-lag rule.
- **Support audit:** prediction accuracy is now reported within P±1 as well
  as ±5. Rows added for acceptance lag and own-release-in-ranking-window
  (must be 0).
- **Citations corrected:**
  - Frazzini–Lamont's day-level table uses actual, not expected, dates.
  - Savor–Wilson measure the announcement week, including the release.
  - Barber et al. is international and annual-only.
  - The post-2004 evidence (Heitz; OXY; Liu) is now cited.
- **Safeguards table added:** look-ahead, survivorship, clustering,
  earnings-season beta, liquidity selection, timing news, concentration.
- **Reported-only items revised for the hold-through design:** the
  pre-release/reaction decomposition, timing classes, the first draft's
  exit-before version as a non-deciding report, and volatility and
  So–Wang splits.
- **Universe fixed at 500.** The literature supports the top 500; the 300
  option is dropped.
- **PENDING DATA fields** gathered into one table.
