# Proposal: a better process for creating and testing trading ideas

**Date:** 2026-12-12, at the owner's request ("We have got to have a better plan for
creating and testing usable ideas"). **Status:** a proposal to approve or reject item by
item. **It changes no rule by itself**; policy files, `AGENTS.md` and code are unchanged.
Appendix A lists the edits an approval would need.

This is research methodology, not investment advice. **No process can guarantee that a
profitable strategy exists for a small US-equity account after costs.** A better process
only makes tests cheaper, fairer and harder to fool; it can still end in "nothing found".
No price file, return, broker or data API was touched to write this.

## Summary

**What went wrong.** Eleven campaigns have been scored since September 8 (the eight in
`registered_trials` and three earlier ones); none passed. Three (swing reversal, weak
close, earnings run-up) had the right sign but a lower bound below zero: they lacked
**power**, not the right sign. Two more ideas used up days without a test. Overnight-return
persistence closed untested at revision 28 (about 5,500 draft lines) because the broker's
auction prints could not be validated and a gate fixed in advance could not be repaired.
Dividend-month was dropped before registration when review put its pass chance near
5–10%, against a first guess of 25–35%. In both, honest power arithmetic came *after*
days of drafting. (Both records are on branch `claude/overnight-persistence-closure`, not
yet on `main`.)

**What this proposes** (do the arithmetic first; explore on one part, confirm on another,
then on new time; judge against the segment; cap drafting):

| # | Decision | Recommendation | Depends on |
| --- | --- | --- | --- |
| P1 | Idea gate: one-page idea card, independently checked; Gate 1 needs a blended pass chance ≥ 10%, Gate 2 ≥ 25% | Approve | none (uses P4/P8 criteria if approved, today's otherwise) |
| P2 | Data qualification: one returns-free qualification per dataset on the owner's word; private result, neutral public status | Approve | none |
| P3 | Logged exploration on a fixed one-third of issuers (hash split), 30 looks a quarter; never the confirmation two-thirds, 2026 data or the holdout | Approve | none |
| P4 | Confirmation threshold: ≤ 4 confirmations a calendar year at the 1.25th percentile, stricter with more logged looks | Approve | P3 |
| P5 | Out-of-time check on data after 2026-12-08 for every confirmed hypothesis, recorded daily as it accrues | Approve | none (stronger with P3) |
| P6 | Add the never-scored 2026-01-02 to 2026-09-08 block to the out-of-time sample | Approve | P5 |
| P7 | Paper cost probe of opening/closing-auction order mechanics in small and mid caps | Approve, mechanics only | runtime approval |
| P8 | Deciding benchmark matched to the traded segment; cash and SPY report-only in the test, required in a separate usability decision | Approve | none |
| P9 | Drafting discipline: time box, size limits, revision cap, calibrated gates, one withdrawal for a reading fault | Approve | none |

Each stands alone except P4 (needs P3) and P6 (needs P5). Section 8: what stays as is.

## 1. Facts from the records

### 1.1 What scored campaigns read

From `config/research_reset.json`, the amendment records and campaign configs.

| Campaign | Ledger status | Data | Window scored | Universe / instruments | Family |
| --- | --- | --- | --- | --- | --- |
| `research_reset_trend_20260908` | inconclusive, consumed | SIP | 2024–2025 | 6 ETFs: DIA IWM QQQ SPY XLE XLF | ETF time-series trend |
| `liquidity_reversal_foundation_20260908` | inconclusive, consumed | SIP minute | 2024–2025 | 6 ETFs incl. SPY, QQQ | ETF opening-shock reversal |
| `day_model_replacement_20260921` | retired | SIP minute | 2024–2025 | AAPL AMZN MSFT | intraday model |
| `day_sleeve_horizon_trial_20261018` | inconclusive, consumed | SIP minute | 2024–2025 | AAPL AMZN MSFT | intraday model, 60-min label |
| `cross_sectional_momentum_trial_20261018` | retired | SIP | 2024–2025 | the same 6 ETFs | 63-session relative strength |
| `volatility_target_core_trial_20261025` | retired | SIP daily | 2016–2025 | SPY, BIL | volatility targeting |
| `swing_reversal_trial_20261115` | retired | SIP daily, monthly | 2016–2025 | top 300 US common stocks by dollar volume, monthly; SPY | 5-session sector-relative reversal |
| `intraday_momentum_trial_20261115` | retired | SIP 30-min | 2016–2025 | SPY | intraday momentum |
| `opening_range_trial_20261118` | retired | SIP daily, 5-min, 1-min | 2016–2025 | stocks > $5 passing volume and range filters (daily bars of the whole set); top 20 by opening relative volume each day; SPY | opening-range breakout |
| `weak_close_trial_20261120` | retired | SIP daily, 15-min | 2016–2025 | SPY, QQQ | weak close (IBS) reversal |
| `earnings_announcement_trial_20261207` | retired | licensed daily prices; EDGAR 8-K Item 2.02 | 2005-04-01 to 2025-12-31 (prices from 2004-01-02) | top 500 by 63-session dollar volume, ≥ $10, domestic common; SPY | pre-earnings run-up |

Not scored: `opening_range_trial_20261117` and `earnings_announcement_trial_20261206`
(withdrawn unspent). Overnight persistence: closed, not registered; broker auction-print
samples were read for validation only, no return computed. Dividend-month: dropped before
registration, no price file opened. Insider first-reaction: shelved. Post-earnings drift,
turn-of-month and fixed-mix: drafts, never registered.

### 1.2 The pass criteria they were held to

| Trial | Deciding comparisons (lower bound > 0 unless "mean") | Lower bound | Cost primary / stress | Years rule and stresses |
| --- | --- | --- | --- | --- |
| day sleeve | cash; always-long on the same opportunities | 2.5th pct | 10 bps round trip | 4 of 5 folds |
| momentum | cash; equal-weight always-long | 2.5th pct | 10 bps RT / 20 bps mean | 5 profitable quarters |
| volatility target | Sharpe vs buy-and-hold SPY; drawdown vs static mix | 2.5th pct | 10 / 20 bps | support only |
| swing reversal | cash; exposure-matched SPY | 1.25th pct | 5 / 10 bps a side | 6 of 10 years; −30% survivorship |
| intraday momentum | cash; mean vs always-in | 1.25th pct | 1 / 2 bps a side | 6 of 10 years |
| opening range | cash; exposure-matched SPY | 1.25th pct | 5 / 7.5 bps a side | 6 of 10 years |
| weak close | cash; exposure-matched same-fund control | 1.25th pct | 1 / 2 bps a side | 6 of 10 years; each fund |
| earnings run-up | **equal-weight universe (deciding)**; cash; mean vs SPY | 1.25th pct | 2 / 5 bps a side | 14 of 21 years; 2016–2025 decay; delisting stress; overlap check |

The **holdout is 2026-09-09 to 2026-12-08**: unscored, reserved, used at most once per
hypothesis as a consistency check after a development pass (December 9 plan, A1).

### 1.3 What can still count as untouched

- **By time.** No scored campaign read a 2026 row: the shared check
  `daily_development_dates` refuses windows ending on or after `HOLDOUT_YEAR_START`
  (2026-01-01). So **2026-01-02 to 2026-09-08** was never scored, the holdout is
  reserved, and **everything after 2026-12-08** is new. Caveat: the retired day-sleeve
  model and the running bot's paper decisions used 2026 bars of a few large stocks, and
  everyone lived through 2026's market. "Untouched" means never scored, not unseen.
- **By security, 2005–2025.** Returns were scored in aggregate for the top 500 liquid
  names (2005–2025) and the top 300 (2016–2025); the opening-range trial read daily bars
  of a broad filtered set and intraday returns of its daily top 20 (2016–2025). Daily
  returns of names **below roughly the top 500** were never scored as a strategy outcome.
  They are not independent of what was seen: they share the market, sector and style
  shocks of the same years.
- **By family.** Every family in 1.1 stays barred wherever its data overlaps ("no
  variants of retired hypotheses on the same data").
- **1998–2004** (licensed prices) was never scored but predates decimalization and
  today's auctions; it says little about today's costs.

Bottom line: the only sample nobody has seen is **forward time**. Splitting 2005–2025 by
issuer gives a quicker but weaker confirmation sample.

## 2. P1. Idea gate before any drafting

**Problem.** Days of drafting came before honest power arithmetic, and author estimates
ran high: dividend-month fell from 25–35% to about 5–10% when a reviewer redid them.

**Rule.**
1. Every idea starts as a one-page **idea card** (template below), from literature and
   arithmetic only: no data look, no build.
2. An independent reviewer recomputes the pass probability with their own inputs. **The
   lower number governs.**
3. **Gate 1** (to spend exploration looks or build data tools): blended pass probability
   **≥ 10%**. **Gate 2** (to draft a confirmation contract): **≥ 25%**, recomputed after
   exploration with the exploration effect **halved** for selection and decay (published
   anomalies lose roughly a third to a half out of sample and after publication: McLean
   and Pontiff 2016, from memory, to verify).
4. Probabilities use the criteria that would actually decide (P4 and P8 if approved,
   today's otherwise) on the sample that would actually be scored.
5. Time box: card one working day, review half a day. The owner sees both numbers before
   anything is built. A card is never edited after a data look; a new card is a new idea.

**Why these numbers.** With the 1:2 split (P3), 25% at Gate 2 needs an exploration
t-statistic of about 2.2 before halving (Appendix B). That is a screen, not a test: the
best of ten noise-only looks exceeds 2.2 about 13% of the time, so confirmation decides.
Four confirmations a year at an honest 25% give about a 68% chance of at least one pass;
at the 5–10% of the last two drafts, 19–34%, mostly buying near-misses that teach nothing.
Gate 1 is lower because exploration is cheap and can kill an idea in a day.
*Alternatives:* one 20% central bar (the round-2 scoping bar), or 15% blended.

**Current rule changed:** none; a step is added before registration. **Honesty risk:**
cards tuned to clear the bar (optimistic effect, cheap costs). **Control:** the
reviewer's lower number governs; every input carries a source label; costs come from
public sources for that segment; the card is committed before any data look.
**Owner decides:** the two thresholds; the reviewer (an independent agent by default).

```text
IDEA CARD <id>  v1  <date>  author: <agent/person>  reviewer: <independent>
1  Rule in one sentence (signal, entry, exit, holding period, long/short/hedged)
2  Mechanism; who is on the other side; why it survives at this account size
3  Evidence, each labelled [P] read / [S] summary / [M] memory; publication year
4  Traded segment: filters, price floor, dollar-volume floor, capacity per position
5  Effect in that segment after decay: central g __, pessimistic g __ (sources)
6  Costs for that segment, per side: central __, pessimistic __ (public sources)
7  Independent bets: events/yr N __, holding H __, concurrent K __, years T __
   (exploration third T_E __; confirmation two-thirds T_C __; out-of-time __)
8  Dispersion: idiosyncratic daily sd __, style/segment daily sd __ (sources)
9  Standard error at confirmation (formula, value); deciding threshold
10 P(pass): central __, pessimistic __, prior on pessimistic p0 __, blended __;
   each other criterion's probability shown separately
11 Overlap with consumed, closed, shelved or drafted hypotheses; owner ruling needed?
12 Data: datasets and their qualification status (P2); downloads needing owner's word
13 Build effort (days); worth vs cash and SPY if real at central size
14 Reviewer's recomputation; GOVERNING number = min(author, reviewer)
```

## 3. P2. Data qualification, separate from hypotheses

**Problem.** Hypotheses died on data gates set blind: the opening-range download refused
on one provider-outage session (0.90 floor); the earnings audit blocked on an
acceptance-lag share (0.10) and a dating fault; overnight persistence closed on one
unexplained mark in the broker's auction prints under rules fixed in advance.

**Rule.** Each dataset gets **one qualification**, on the owner's word, before any
hypothesis may cite it: licensed daily stock and fund prices and ticker master (in use,
never separately qualified); corporate actions if acquired (the vendor's public pages
suggest they may be in the current plan, unverified); the earnings calendar from 8-K Item
2.02 and the SEC Financial Statement Data Sets (tools awaiting merge); the CIK-to-security
map (in progress); Alpaca SIP bars; broker paper fills and TCA records.

1. A plan lists the checks. **Allowed:** counts, timestamps, identifiers, duplicates,
   value ranges, price geometry, point-in-time availability, one field compared across
   two sources on the same date. **Not allowed:** any return averaged across names or
   dates, or any statistic conditioned on a candidate signal.
2. Thresholds are set **after a counts-only calibration look**, margin stated (precedent:
   the earnings IR6–IR8 marks, set after availability counts only).
3. Outcome per dataset version (hash): `qualified`, `qualified_with_limits` (with a
   defect list, e.g. excluded sessions) or `not_qualified`.
4. **Private result, neutral public status.** The licence forbids publishing quality
   evaluations of the licensed prices, so the full result stays outside the repo (e.g.
   `/home/aiuser/research-inputs/qualification/`); the repo records only dataset,
   version hash, status, date and the owner's word. Public SEC data may be published in
   full; broker account data stays private.
5. Contracts cite a qualified version and inherit its defect list; hypothesis-specific
   support checks are set the same way. Re-qualify on a new snapshot, date range or
   schema. FINRA data stays on hold until FINRA's written consent.

**Current rule changed:** none; the sampling-support audit stays required before a
claim. **Honesty risk:** exclusions chosen with a hypothesis in mind. **Control:** checks
never condition on a signal; the defect list is fixed before any contract cites the
version; a later defect makes a new version and never re-scores a trial.
**Owner decides:** the scheme, then each dataset's plan and result.

## 4. Exploration and confirmation (P3–P6)

**Problem.** Every look at returns is a one-shot registered trial or forbidden, so each
idea reaches its only test as a blind guess in a full contract, and there is no honest
place to learn which version of an idea deserves a test.

### P3. Logged exploration on a fixed third of issuers

**Rule.**
1. **Split by issuer, fixed before any look.** Key: the CIK where the qualified CIK map
   has one, else the price vendor's permanent security id (`permaticker`), so share
   classes stay together. A salt committed with the approval;
   `SHA-256(salt + key) mod 3 == 0` puts an issuer in the **exploration third (E)**, the
   rest form the **confirmation two-thirds (C)**. Benchmark ETFs are not split. The
   assignment file is private (derived from licensed data); its hash is committed.
2. **Physical separation.** A tool writes an E-only extract outside the repo;
   exploration code reads only that. The C extract is built only by a claimed
   confirmation run. Ranks, thresholds and benchmarks are computed within a third.
3. **Window.** Development data up to 2025-12-31 only; never 2026 data (the existing
   refusal stays), the holdout, or the C third.
4. **Ledger** `docs/research/EXPLORATION_LEDGER.md` (public): date, idea card id, spec
   hash (written *before* the run), window, neutral label (`dropped` / `kept` /
   `to_gate_2`). Numbers go to a private file whose hash is logged. A **look** is any run
   computing an outcome statistic for one specification; a 5×4 grid is 20 looks.
5. **Budget: at most 30 looks per calendar quarter** across all ideas, enforced by the
   ledger tool; unused looks lapse; no scheduled or automatic exploration.
6. **Also never explored:** retired or consumed families where their data overlaps, and
   retests of consumed hypotheses. A variant on non-overlapping data needs the owner's
   ruling on the card first.

**Current rules changed:** "**Unregistered searches** stay forbidden" (November 14
review); `"paused_work": ["unregistered_search", …]`; "Still forbidden: unregistered
searches" (AGENTS.md section 8). Logged, budgeted exploration of E becomes allowed;
unlogged or over-budget search stays forbidden.

**Why one-third/two-thirds.** Confirmation decides, so it gets the power. When noise is
mostly individual stocks, an effect a full-sample test passes half the time passes about
34% of the time on two-thirds of issuers and 26% on half (Appendix B).

**Weaknesses, plainly.** (a) **Same-period dependence:** E and C share the market,
sector and style shocks of the same years, so a specification that won in E through a
period-specific tilt will tend to win in C. Segment-matched benchmarks (P8) remove the
market and segment part, not every style tilt; P4's surcharge is a heuristic, not a
derived correction; forward time (P5) is the real remedy. (b) **Lost power:**
confirmation sees two-thirds of issuers, and single-instrument ideas (SPY, QQQ timing)
cannot be split; they need P5. (c) **Prior looks:** trials already scored aggregate
returns of the top 500 and top 300; C is fresh only for questions they did not ask.

*Alternative:* split by time (explore 2005–2015, confirm 2016–2025). Not the default:
seven trials read 2016–2025, and the periods differ in costs and market structure.
Forward-only confirmation is cleanest and slowest; P5 provides it either way.

**Honesty risk:** exploration is where p-hacking lives. **Controls:** spec hash before
each run, hard cap, physical separation, Gate 2's halving, P4's surcharge, P5, and no
rule change after any look. **Owner decides:** allowing exploration; split fraction; cap.

### P4. Paying for multiple testing at confirmation

**Rule.** Each confirmation is one registered contract and one claim on the owner's word,
scored once on C over the development window. Its deciding lower bound uses
`q = 0.0125 / ceil(L / 10)`, L being that hypothesis's logged looks: L ≤ 10, 1.25th
percentile (z ≈ 2.24); 11–20, 0.625th (z ≈ 2.50); 21–30, 0.417th (z ≈ 2.64). **At most
four confirmations per calendar year**, so the yearly chance of a false pass stays near
5% if tests were independent (4 × 1.25%). Never looser than today.

**Changed:** nothing in strictness (contracts already use the 1.25th percentile); a cap
and surcharge are added. **Risk:** the surcharge is a judgement. **Control:** it only
tightens and is fixed before any exploration. *Alternative:* Bonferroni over all looks
(q = 0.0125 / L), honest but needing z ≈ 3.0 after ten looks. **Owner decides:** both.

### P5. Out-of-time confirmation from forward data

**Rule.** Every confirmation contract also fixes, before its claim, an **out-of-time
check** that runs if it passes on C: data after 2026-12-08, same rules, all issuers (E and
C are both new in new time), scored once on a date set in the contract, once at least
**12 months** of out-of-time data exist. Exploration never reads that data (P3), so data accrued before
registration still counts. Pass: mean paired difference against the deciding benchmark
above zero at primary cost, interval reported. It is a consistency check, not a
significance test. A **shadow forward record** writes, each day, the positions the frozen
rules would hold, hash-committed before the next session opens, so nothing can be
backfilled. Forward data access must keep refusing 2026-09-09 to 2026-12-08.

Order after a pass on C: holdout check (existing rule, unchanged), then the out-of-time
check at its date, then a paper sleeve under the existing real-money path.

**Current rule changed:** none; a stage is added. Post-2025 prices need a change to the
licensed-data downloader (it refuses dates after 2025-12-31) that keeps refusing the
holdout. **Honesty risk:** the check is slow and weak; a real 5%-a-year edge with 7%
yearly tracking noise shows a positive 12-month mean only about 76% of the time, a null
50% (Appendix B). **Control:** date and rule frozen at registration; a failure retires
the hypothesis; no "extend until it passes". **Owner decides:** approval; minimum length.

### P6. The 2026-01-02 to 2026-09-08 block

**Rule.** These 8 months open the out-of-time sample (read only by a claimed out-of-time
check), so 12 months exist about 4 months after December 8. **Changed:** no written rule;
the code refusal of all 2026 rows is relaxed for this use only, holdout refusal kept.
**Risk:** not unseen (the paper bot traded in it; the day-sleeve model used 2026 bars of
AAPL, AMZN, MSFT). **Control:** listed in the policy; no contract built on those stocks'
intraday behaviour may use it. **Owner decides:** approve, or keep it closed.

## 5. P7. Paper forward testing and cost measurement

**Problem.** Every small-cap idea hinges on cost, and none has been measured. Round 2
assumed 12.5–15 bps a side for whole-share market-on-close orders and 25–30 pessimistic;
the weak-close trial left the broker's auction cut-off and fractional market-on-close
handling unverified.

**Rule (cost probe).** A small pre-registered paper sampler places opening-auction
(`opg`) and closing-auction (`cls`) orders in a fixed sample of small and mid-cap names,
stratified by dollar volume, and records acceptance, rejection, cut-off behaviour,
partial fills, whole versus fractional handling, the fill against the official open or
close from a second source, and timestamps. Recommended: 200 orders in 4 weeks, then review.

**What paper can and cannot teach.** It shows accepted order types, cut-offs, rejections,
fractional limits, how the simulator prices auction orders, and whether our recording
chain reconciles. It cannot show real impact, auction participation, queue position, real
partial fills or fees: Alpaca says paper trading excludes market impact and queue position
(cited in `docs/RESEARCH_RESET.md`). Paper fills show **mechanics, never cost level**.
Trusting a cost level needs real-money fills, which this proposal does not seek, or
published trade-level studies; cost tiers stay sourced from public studies.

**Forward paper confirmation.** P5's shadow record needs no orders and no runtime change:
it is a daily offline job. Paper *orders* for a hypothesis come only after it passes on C
and its holdout check, as a separate sleeve under the existing path (at least 8 weekly
scorecards and 30 closed positions before any real-money proposal).

**Constraints.** The running bot is a systemd service in `paper_rule_sampling`, built
around same-day positions (end-of-day flatten). Any order-placing change needs the
owner's approval, tests, a health check and a release-spec config-hash check. The probe
should be a separate scheduled tool, in its own paper account if the broker allows, else
a labelled sleeve with isolated positions (owner's choice). Portfolio manager mode
(`docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md`), shelved by the owner on November
24, holds an owner-chosen mix and claims no edge, so it tests no hypothesis; its
rebalance and report designs could serve a multi-day sleeve only on the owner's word.
**Build, roughly:** probe 1–2 weeks; shadow runner about 1 week plus 2 days for forward
data access; a multi-day paper sleeve 2–3 weeks, when a hypothesis earns it.

**Changed:** none; the real-money gate and runtime rules stay. **Risk:** optimistic paper
fills quoted as costs. **Control:** results are labelled `paper_mechanics_only` and may
not set a cost tier. **Owner decides:** the probe, account arrangement, size, duration.

## 6. P8. Benchmark and criteria

**Problem.** The December 12 scoping notes (round 2, not in the repo) found that for
long-only small-cap books, two house
criteria (lower bound against **cash**, mean against **exposure-matched SPY**) mostly
measure whether small caps beat cash and large caps in the scored window: fixed history
the hypothesis cannot change. Its index figures (e.g. a Russell 2000 shortfall of about
2.7% a year against the S&P 500 over 2005–2025) are **from memory and unverified**.

**Rule.**
1. **The deciding benchmark matches the traded segment and is fixed before
   registration**: by default the exposure-matched equal-weight eligible universe (same
   filters, rebalance dates and third); characteristic-matched controls (size, past
   return, industry) when the card shows they cut noise.
2. **Lower-bound discipline stays:** the paired difference against that benchmark has a
   lower bound above zero at P4's quantile at primary cost; mean above zero at stress
   cost; the years rule (two-thirds of years positive) and stresses unchanged.
3. Costs come from the card's public sources for the segment; the 2 bps used for the 500
   most liquid names may not be carried down to small caps.
4. **Cash and SPY become report-only in the hypothesis test.**
5. **Usability decision, separate and recorded.** For a confirmed hypothesis, a report on
   the same data at the pessimistic cost shows net against cash, exposure-matched SPY and
   the segment, plus a **hedged** version (book minus beta × a segment ETF such as IWM,
   with an assumed borrow cost) that turns a segment-relative edge into a return against
   cash. The owner decides "trade / do not trade"; beating the segment while losing to
   SPY or cash may well mean "do not trade". The real-money gate still requires paper
   results at least even with exposure-matched SPY.

**Current rule changed:** no written policy rule; it ends the contract-level habit of
requiring cash and SPY comparisons.

**The objection: this loosens criteria earlier trials were held to.** It does, for
long-only books in segments that lagged the market. It is legitimate because a test should
fail when the hypothesis is false, not when the segment had a bad decade: under the old
habit two identical stock-picking edges could get opposite verdicts depending on whether
small caps beat SPY over the window. It is not shaped around past near-misses: weak close
and earnings already decided on segment-matched controls and failed on them; swing
reversal used SPY for a large-cap universe, and whether an equal-weight control would
differ is unknown and **must not be computed**. It **never applies retroactively**:
consumed trials stay consumed and are not re-scored. The economic question the old
criteria asked is kept, in the usability decision.

**Verifying round 2's figures** before anyone relies on them: yearly total returns from
public index-provider pages (FTSE Russell, S&P Dow Jones Indices) or ETF issuers' total-
return histories, with URLs and retrieval dates; never the licensed fund prices.

**Honesty risk:** picking the benchmark easiest to beat. **Control:** fixed at
registration, the default unless the card argues otherwise before any look, checked by
the reviewer. **Owner decides:** approval; whether hedged books (short an index ETF) are
acceptable.

## 7. P9. Drafting discipline

**Problem.** The overnight draft reached revision 28 and about 5,500 lines in three files;
its gate could not be repaired once fixed. Earnings needed one withdrawal (dating fault).

**Rule.**
1. **Time box:** 5 working days from Gate 2 to a registration request.
2. **Size:** rules sheet ≤ 300 lines, contract JSON ≤ 350, decision sheet ≤ 150. Longer
   means the idea is too complicated to test once.
3. **Revision cap:** a revision is any committed change to a rule, threshold, data
   reading or acceptance after the first review. At revision 5 the owner decides stop or
   continue; again at 10; at 15 the idea closes unless a new card passes Gate 1.
4. **Gates fixed in advance only after a counts-only calibration look**, margin written
   down; never blind.
5. **One withdrawal per hypothesis for a data-reading fault** (outage, parse or dating
   bug), before any claim. Never for a threshold: a blocking threshold may be kept or made
   report-only, never re-set to a value chosen after seeing the blocking number.

**Current rule changed:** none; it formalises withdrawal practice. **Honesty risk:** a
cap can push a rushed contract through. **Control:** review still happens; the cap ends
work, it never waives review. **Owner decides:** the numbers.

## 8. What stays exactly as it is

- The holdout (2026-09-09 to 2026-12-08) stays unscored and reserved.
- Consumed budgets stay consumed: no re-runs, no variants of retired hypotheses on the
  same data, nothing re-scored under new criteria.
- No scheduled or automatic training (`enabled: true`); no retraining the day-sleeve model.
- No change to the real-money gate; `promotion_authority: false`; a pass permits planning.
- One contract per hypothesis at confirmation, one claim, support audit before the claim.
- The owner's word for each registration, each claim and each claimed result.

## 9. What this plan will not fix

- **Edges may not exist** at this size after costs. A small account can trade names big
  funds cannot, but those names cost more to trade. "Nothing found" stays likely.
- **Too few years.** At plausible effect sizes the out-of-time stage needs about 10 years
  for significance (Appendix B); it screens out decay and luck, nothing more.
- **Paper fills** cannot measure real cost; **E and C** stay dependent within a period;
  **long-only** books miss the short legs where small-cap anomaly spreads concentrate (no
  borrow data is held); **licensed data** keeps parts of every review private.

## 10. Order of adoption and effort

| Step | Items | Effort | Notes |
| --- | --- | --- | --- |
| 1 | P9, P1 (rules, card template) | ~1 day, docs | applies to the next idea |
| 2 | P8 (rule; matched controls when first needed) | 0.5 day docs; 3–5 days code | the earnings runner has an equal-weight control |
| 3 | P2 for datasets in hand | 1–2 days each | owner's word each |
| 4 | P3, P4 (split tool, extract, ledger tool, policy edits, tests) | 3–5 days | no runtime change |
| 5 | P5, P6 (forward data access, shadow runner) | 1–1.5 weeks | holdout refusal re-tested |
| 6 | P7 (cost probe) | 1–2 weeks | runtime-adjacent: approval, tests, health check |

## Appendix A. Edits approval would require (none made here)

**A1. New record** `docs/RESEARCH_PROCESS_AMENDMENT_<date>.md`: the items approved, the
salt, the numbers chosen, rollback. The November 14 review and December 9 plan are not
edited; the new record governs where they differ.

**A2. `config/research_reset.json`** (`enabled` stays `true`; other keys unchanged):
- P3: in `paused_work`, replace `"unregistered_search"` with `"unlogged_search"`.
- P3/P5/P7: append to `allowed_work` `"logged_exploration"`,
  `"out_of_time_confirmation"`, `"paper_cost_probe"`.
- Optionally move `review_date` (still 2026-12-09, passed; it releases nothing).
- New key (values as approved):

```json
"research_process": {"record": "docs/RESEARCH_PROCESS_AMENDMENT_<date>.md",
 "idea_gate": {"gate1_min_blended": 0.10, "gate2_min_blended": 0.25, "exploration_effect_shrink": 0.5},
 "split": {"key": "cik_else_vendor_permanent_id", "salt": "<fixed at approval>",
           "exploration_rule": "sha256(salt+key) mod 3 == 0", "assignment_file_sha256": "<hash>"},
 "exploration": {"ledger": "docs/research/EXPLORATION_LEDGER.md", "max_looks_per_quarter": 30,
                 "development_end": "2025-12-31", "never_read": ["confirmation_issuers", "2026_and_later", "holdout"]},
 "confirmation": {"max_per_calendar_year": 4, "base_lower_quantile": 0.0125, "look_surcharge": "ceil_looks_over_10"},
 "out_of_time": {"start": "2026-01-02", "excluded": "2026-09-09..2026-12-08", "minimum_months": 12},
 "drafting": {"working_days": 5, "max_lines": [300, 350, 150], "owner_stop_at_revisions": [5, 10],
              "close_at_revision": 15, "max_withdrawals_for_reading_fault": 1}}
```

(`out_of_time.start` becomes `"2026-12-09"` if P6 is rejected.)

**A3. `docs/RESEARCH_RESET.md`:** add a "Current state" paragraph pointing to A1; in
"Discretionary features, new models, and unregistered parameter searches are paused."
replace "unregistered parameter searches" with "parameter searches outside the logged
exploration budget".

**A4. `AGENTS.md` section 8:** replace "Still forbidden: unregistered searches;" with
"Allowed under `docs/RESEARCH_PROCESS_AMENDMENT_<date>.md`: logged exploration of the
exploration issuers within the quarterly look budget. Still forbidden: unlogged or
over-budget searches; any exploration read of confirmation issuers, 2026 data or the
holdout;" and after "the owner's word for each claim" add "and an idea card passing
Gate 2 before a contract is drafted".

**A5. Tools** (each on the owner's word, with tests): split tool and private assignment
file; E-only extract writer; ledger tool (spec hash before run, quarterly cap);
confirmation runner reading C only; out-of-time access that still refuses the holdout
(`HOLDOUT_YEAR_START` in `ai_trading/tools/research_feasibility.py`, and the licensed-data
downloader outside the repo); shadow forward runner; cost probe. A test pins the new
policy keys and the holdout refusal.

## Appendix B. Arithmetic (assumptions only, no data)

Normal approximations; z = 2.24 for the 1.25th percentile.
- **Split power.** Effect = 2.24 full-sample SE (passes half the time); stock-level noise
  scales as 1/√fraction. Two-thirds: Φ(2.24·√(2/3) − 2.24) = Φ(−0.41) ≈ 0.34. Half:
  Φ(2.24/√2 − 2.24) = Φ(−0.66) ≈ 0.26.
- **Gate 2.** C has twice E's issuers, so SE_C = SE_E/√2; pass chance after halving =
  Φ(0.707·t_E − 2.24); 25% needs t_E ≈ 2.2. Best of ten null looks above 2.2:
  1 − Φ(2.2)¹⁰ ≈ 0.13. At least one pass in four confirmations: 1 − 0.75⁴ ≈ 0.68;
  1 − 0.9⁴ ≈ 0.34; 1 − 0.95⁴ ≈ 0.19.
- **Out-of-time.** Edge 5% a year, tracking sd 7% a year: P(12-month mean > 0) =
  Φ(5/7) ≈ 0.76; 24 months Φ(1.01) ≈ 0.84; years to z = 2.24: (2.24·7/5)² ≈ 9.8.
- Round 2's script (outside the repo) uses the same method; its index figures are unverified.
