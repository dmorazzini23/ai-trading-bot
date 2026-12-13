# Proposal: a better process for creating and testing trading ideas (revision 3)

**Date:** 2026-12-12, at the owner's request ("We have got to have a better plan for
creating and testing usable ideas"). **Revision 3** applies the independent reviewer's
re-check and records the owner's decisions. **This document changes no rule**; the rule
edits are in `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`, approved by the owner on
2026-12-12 and in force once merged to `main`. No price file, return, broker or data API was used.
This is research method, not investment advice. **Owner's decisions, 2026-12-12:**

| Decision | Owner | Note |
| --- | --- | --- |
| D1, D2, D3, D4, D5, D7, D9, D10, D11 | **Approved** | with the reviewer's edits, applied below |
| D6 | **Approved in principle, not active** | switching it on needs a separate owner decision after the conditions in section 4 are met |
| D8 | **Rejected** | no scheduled shadow job |

## Page one: what this will and will not do

**The real limit is the data, the costs and the noise, not the process.** With about 20
years of daily data and long-only small-cap books, the yearly noise of a book against its
own segment is roughly 7–11% (an assumption, not a measurement). A real edge then has to
be about this large, **after costs**, to pass the house test even half the time:

| Years of data | Uncertainty of the yearly edge | Net edge needed to pass half the time |
| --- | --- | --- |
| 21 | 1.5–2.4% a year | **3.4–5.4% a year** |
| 10 | 2.2–3.5% a year | **5.0–7.8% a year** |

Small-cap round trips cost tens of basis points, and few published small-cap effects
keep that much after publication. **The likeliest honest outcome is still "no edge after
costs".** No process can guarantee that a profitable strategy exists for a small account.

**What this will do:** do the arithmetic before drafting; stop ideas dying on data checks
set blind; test each idea once at full strength against a fair benchmark; add a slow
check on new data; set a date to stop. **What it will not do:** make weak effects pass,
measure real trading costs, or change the real-money gate.

## The decisions, in plain words

Each line: what changes, what it costs, what could go wrong, and the owner's decision.

**D1. Stop date for the programme.** Review on 2027-12-31 or after 6 confirmation tests,
whichever is first; checkpoint on 2027-06-30 if no card has cleared Gate 2; stop if
nothing has passed. Costs nothing now; a late edge could be missed. **Approved.**

**D2. Idea card and two gates.** Each idea gets a one-page card with honest pass-chance
arithmetic; a reviewer works it out before seeing the author's number; a public ledger
compares cards with outcomes. About 1.5 days per idea; cards can still be optimistic, and
the ledger shows that over time. **Approved.**

**D3. Check each dataset once.** One returns-free check per dataset on the owner's word;
results private (licence). 1–2 days per dataset; exclusions may tilt results, so each
states its likely direction. **Approved.**

**D4. Published ideas: one full-strength test.** Almost today's rules, plus up to 3
pre-declared variants with a stricter bar, more powerful designs as options, and at most
4 tests a year. A code error in the matched benchmark would affect every test; covered by
tests and review. **Approved.** Uses D5.

**D5. Fair benchmark and a fixed "worth trading" rule.** Matched stocks (similar size,
recent return, sector) decide the test; cash and SPY are reported; a hedged book must earn
at least 2% a year with a lower bound above zero. 3–5 days of code. **This loosens the
criteria compared with earlier trials** (section 4). **Approved.**

**D6. Exploration for genuinely new ideas.** Would allow limited looks (20 a quarter,
1998–2004 data or a frozen slice of companies) under operating-system separation. It is
where data-mining lives. **Approved in principle, NOT active**: switching on needs a
separate owner decision after the section 4 conditions are met. Depends on D2 and D4.

**D7. Slow consistency and bug check.** A passing idea is scored once more on data after
2026-12-08, at a fixed date, after at least 12 months. Weak evidence (passes 76% of the
time if real, 50% if not). **Approved.**

**D8. Scheduled daily shadow job.** Would have added a fourth automated research step.
**Rejected by the owner**; the frozen code and contract already fix the answer.

**D9. January 2–September 8, 2026 as new data.** Joins D7's sample for restricted ideas,
so a 12-month check is possible about 4 months after December 8. Relaxes a deliberate code
guard and a written contract reservation; 2026 has been seen in other ways (section 1.4).
**Approved, restricted.** Depends on D7.

**D10. Broker auction-order mechanics check.** 20–40 paper orders in an isolated account,
only when an idea needs auction orders, labelled `broker_api_mechanics_only`. About a week
and a runtime approval; paper fills say nothing about cost. **Approved.**

**D11. Drafting limits.** 5 working days, size limits, the owner's stop-or-continue call
after review rounds 5 and 10, one withdrawal for a data-reading fault. **Approved.**

## 1. Facts from the records

### 1.1 Scored campaigns (from `config/research_reset.json`, amendment records, configs)

| Campaign | Status | Window scored | Universe / instruments | Family |
| --- | --- | --- | --- | --- |
| `research_reset_trend_20260908` | inconclusive, consumed | 2024–2025 | 6 ETFs: DIA IWM QQQ SPY XLE XLF | ETF trend |
| `liquidity_reversal_foundation_20260908` | inconclusive, consumed | 2024–2025 | the same 6 ETFs | ETF opening-shock reversal |
| `day_model_replacement_20260921` | retired | 2024–2025 minute | AAPL AMZN MSFT | intraday model |
| `day_sleeve_horizon_trial_20261018` | inconclusive, consumed | 2024–2025 minute | AAPL AMZN MSFT | intraday model, 60-min label |
| `cross_sectional_momentum_trial_20261018` | retired | 2024–2025 | the same 6 ETFs | 63-session relative strength |
| `volatility_target_core_trial_20261025` | retired | 2016–2025 | SPY, BIL | volatility targeting |
| `swing_reversal_trial_20261115` | retired | 2016–2025 | top 300 stocks by dollar volume; SPY | 5-session reversal |
| `intraday_momentum_trial_20261115` | retired | 2016–2025 | SPY | intraday momentum |
| `opening_range_trial_20261118` | retired | 2016–2025 | stocks > $5 with volume and range filters (daily bars of the whole set); daily top 20 by opening volume | opening-range breakout |
| `weak_close_trial_20261120` | retired | 2016–2025 | SPY, QQQ | weak close (IBS) |
| `earnings_announcement_trial_20261207` | retired | 2005-04 to 2025-12 (prices from 2004) | top 500 by dollar volume, ≥ $10 | pre-earnings run-up |

Withdrawn unspent: `opening_range_trial_20261117`, `earnings_announcement_trial_20261206`.

### 1.2 Criteria they were held to

| Trial | Deciding comparisons (lower bound > 0 unless "mean") | Lower bound | Cost primary / stress | Years rule |
| --- | --- | --- | --- | --- |
| day sleeve | cash; always-long, same opportunities | 2.5th pct | 10 bps round trip | 4 of 5 folds |
| momentum | cash; equal-weight always-long | 2.5th pct | 10 / 20 bps RT | 5 profitable quarters |
| volatility target | Sharpe vs SPY; drawdown vs static mix | 2.5th pct | 10 / 20 bps | support only |
| swing reversal | cash; exposure-matched SPY | 1.25th pct | 5 / 10 bps a side | 6 of 10 years |
| intraday momentum | cash; mean vs always-in | 1.25th pct | 1 / 2 bps a side | 6 of 10 years |
| opening range | cash; exposure-matched SPY | 1.25th pct | 5 / 7.5 bps a side | 6 of 10 years |
| weak close | cash; same-fund exposure-matched control | 1.25th pct | 1 / 2 bps a side | 6 of 10 years |
| earnings | equal-weight universe (deciding); cash; mean vs SPY | 1.25th pct | 2 / 5 bps a side | 14 of 21 years, decay and delisting checks |

The **holdout** (2026-09-09 to 2026-12-08) is unscored and reserved for one consistency
check per hypothesis after a development pass (December 9 plan).

### 1.3 What the record does and does not show

- **None of 11 passed.** Three had the right sign but a lower bound below zero (swing
  reversal, weak close, earnings; implied t about 1.4, 2.1 and 1.5). That fits weak real
  effects, real effects smaller than costs, or noise. It is interpretation, not fact;
  either way it argues for *more* statistical power, not less.
- **Overnight persistence** closed untested on the owner's word ("stop now") at revision
  28 (5,544 draft lines): one mark in the broker's historical auction prints could not be
  explained, and the rules fixed in advance allowed no repair. **Dividend-month** was
  dropped before registration; its final decision sheet put the pass chance at about 5%
  (3–8%). Both are recorded on unpushed or unmerged branches
  (`claude/overnight-persistence-closure`, `claude/dividend-month-draft`), not on `main`.

### 1.4 What can still count as untouched

- **2026.** No scored campaign read a 2026 row. For campaigns run through the shared check
  (added 2026-10-18, commit `743eb25fb`, with the comment "Holdout-year data is never read
  by a development study, whatever the contract says") the code refused it; the three
  September campaigns and the day-sleeve trial simply had windows ending 2025-12-31. The
  momentum contract also reserves in writing "any 2026 data". **But 2026 is not unseen:**
  the running bot trades 2026 bars daily; the day-sleeve model was trained on 2026 bars;
  the parity gate and October paper diagnostics are 2026 outcomes; weekly scorecards have
  reported SPY for holdout weeks since October 25; market-level 2026 results are public.
- **Companies below roughly the top 500**, 2005–2025: never scored as a strategy outcome,
  but they share the market and style shocks of years already studied.
- **1998–2004** (licensed prices): never scored; predates decimalization. **After
  2026-12-08:** the only data nobody has seen.

## 2. D2: idea card and gates

**Rule.** Card first (template below), literature and arithmetic only. The reviewer
computes the pass probability **before** seeing the author's figure; the lower governs.
**Gate 1** (to build data tools; to explore only after D6 is switched on): governing
probability ≥ 10%. **Gate 2** (to
draft a contract): ≥ 25%, by the formula in Appendix B, which discounts for:
- **decay:** keep 0.74 of the published size for scoring years before publication and
  0.42 for years after it, weighted by the number of years on each side. An effect
  published before 2005 keeps 0.42 throughout (McLean and Pontiff 2016: 26% lower out of
  sample, 58% lower after publication; verified from the CFA Institute digest);
- **looks:** every exploration look on any card with an overlapping signal;
- **dependence** between exploration and confirmation samples (D6);
- **base rate:** 0 passes in 11 scored campaigns, about 4% per trial (Appendix B). Those
  11 were judged under the **old** criteria, which D5 loosens, so 4% is an anchor for the
  prior, not a measured rate under the new rules. A card claiming 25% claims about six
  times that and must say why.

**What this means in practice.** For Track A, reaching 25% needs a prior of about 0.27
to 0.5 that the effect is real (7–12 times the anchor). Gate 2 will block almost every
idea, and D1's review date is likely to decide the programme. For Track B (D6, not
active) the formula sets the exploration bar. The exploration t-statistic required
(Appendix B; never below 0.75):

| Route, effect strength | Prior 0.1, 1 look | Prior 0.1, 10 looks | Prior 0.2, 10 looks |
| --- | --- | --- | --- |
| 1998–2004, moderate | about 1.0 | about 2.8 | about 2.2 |
| 1998–2004, borderline | about 1.8 | about 3.8 | about 3.1 |
| 20% slice, moderate | about 2.0 | cannot reach 25% | cannot reach 25% |
| 20% slice, borderline | cannot reach 25% | cannot reach 25% | cannot reach 25% |

A public **calibration ledger** (`docs/research/CALIBRATION_LEDGER.md`) records each card's
governing probability and its outcome; D1 uses it. The December scoping notes (not a
record) suggest no current candidate would clear Gate 2; if so, the gate is working and
D1 decides what follows.

```text
IDEA CARD <id> v1 <date> author: <...> reviewer: <...>
1  Rule in one sentence (signal, entry, exit, holding period, long/hedged)
2  Mechanism; who is on the other side; why it survives at this account size
3  Evidence labelled [P] read / [S] summary / [M] memory; publication year;
   post-publication or out-of-sample estimate if one exists
4  Segment: filters, price and dollar-volume floors, capacity per position
5  Effect after decay: central __, pessimistic __ (sources)
6  Costs per side for that segment: central __, pessimistic __ (public sources)
7  Events a year, holding period, concurrent positions, years available
8  Noise: stock-level and style daily sd; expected dependence (D6)
9  Track (A literature / B novel); deciding test and threshold
10 Pass probability: central, pessimistic, prior on pessimistic, governing
11 Overlap with consumed, closed, shelved or drafted ideas; 2026 inspiration? (D9)
12 Datasets and qualification records (D3); downloads needing the owner's word
13 Build days; usability rule (D5) and what a pass is worth in dollars
14 Reviewer's blind figure; GOVERNING = min(author, reviewer)
```

## 3. D3: data qualification

Datasets: licensed daily prices and ticker master; corporate actions if acquired; the
8-K Item 2.02 earnings calendar and SEC financial statement data (tools awaiting merge);
the CIK-to-security map (in progress); Alpaca SIP bars; broker paper fills.

1. Allowed checks: counts, timestamps, identifiers, duplicates, value ranges, price
   geometry, point-in-time availability, one field across two sources. Not allowed: any
   return averaged over names or dates, any statistic tied to a candidate signal.
2. Thresholds only after a counts-only calibration look, margin stated.
3. **Licence.** For licensed data the public repo records only that a qualification
   record exists: dataset, version hash, date, owner's word. Verdicts and defect lists stay
   private. Public SEC data may be published in full; broker data stays private.
4. Each exclusion whose missingness may relate to returns (halts, delistings, gaps) states
   its likely direction of bias, privately. The delisting-return rule is a method, not a
   data value: each contract that uses the dataset states it publicly.
5. A use-specific supplement is allowed (closing-print accuracy matters for
   market-on-close strategies, not for monthly ones). Re-qualify on a new snapshot, date
   range or schema. FINRA data stays on hold until FINRA's written consent.

## 4. D4, D5, D6: how ideas are tested

Revision 1's split of the same years by company was dropped: it cut a borderline effect's
end-to-end pass chance to about 6%, and shared market years let lucky picks "confirm".

### D4. Track A (default): published ideas get one full-strength test

- No exploration on returns. One pre-registered contract on **all** eligible companies,
  2005–2025 (or the longest qualified window), deciding lower bound at the 1.25th
  percentile against D5's benchmark (today's contract habit if D5 is rejected).
- At most **3 pre-declared variants**, Holm-corrected inside the contract (a borderline
  effect's pass chance drops from 50% to about 35%: the honest price of choice).
- **At most 4 confirmation tests a calendar year.** This limits volume; it is not a
  guarantee on the yearly error rate.
- **More powerful honest designs**, allowed if declared in the contract: a pooled event
  study with characteristic-matched controls; **one** pre-registered combined score of
  several published predictors, each with its decay haircut; an IWM-hedged long book;
  a shrinkage estimate with a stated sceptical prior, reported beside the lower bound
  (never replacing it, never pooling retired trials).
- **Original ideas while D6 is not active** follow the same path: idea card and gates,
  one pre-registered contract, one full-sample matched test, counted in the yearly limit;
  no exploration (added on review; owner to confirm at merge).
- Then the existing holdout check, only on your word, then D7.

### D5. The deciding benchmark and the usability rule

1. **Default deciding benchmark: characteristic-matched stocks**, by size decile ×
   prior-12-month-return tercile × sector, re-formed at each rebalance inside the eligible
   universe, from prices and the ticker master. Fixed before registration.
2. The lower bound against it stays, with the stress-cost mean, years rule and stresses.
3. Costs from the card's public sources; the 2 bps used for the 500 most liquid names may
   not be carried down to small caps.
4. **Cash and SPY are reported, not deciding.**
5. **Usability is a rule fixed in the contract**, not a judgement after the result. The
   hedged book (long book minus β × IWM) at the pessimistic cost, with stated hedge
   financing and borrow costs, must have **both** a mean net return of at least **2% a
   year** **and** a one-sided 10% lower bound above zero. **β = 1** unless the contract
   declares, before registration, that β is estimated on 1998–2004 data only. A plain
   "mean above zero" rule would pass about half the time with no usable edge. You may still
   say "do not trade" on a pass, never "trade" on a fail. The real-money gate stays as it
   is (its "at least even with exposure-matched SPY" item fits a hedged book poorly; see
   section 9).

**Plainly: this package loosens the criteria compared with earlier trials**, which had to
beat cash and, mostly, SPY as well. Justified because a long-only small-cap book's result
against cash or SPY mostly reflects whether small caps did well in those years: the
Russell 2000 returned 8.02% a year against 10.70% for the S&P 500 over 2005–2025, and
9.62% against 14.82% over 2016–2025. An identical stock-picking edge would pass or fail
on that history. Not justified if used to rescue anything: it never applies to consumed
trials, and weak close and earnings already failed segment-matched tests. The economic
question survives in the usability rule. (Figures verified by the reviewer from public
yearly totals; sources at the end. Round 2's "Russell 2000 volatility about 23%" is
unverified.)

### D6. Track B (novel ideas only): approved in principle, NOT active

**Status.** Until the owner separately switches it on, unregistered searches stay
forbidden exactly as today. The rules below are what would apply.

Only for ideas with no published evidence (the owner asked for original ideas):
- **Data:** either (i) **1998–2004, all companies**, for price and volume ideas; or (ii)
  where that cannot serve (SEC data from 2009), a **20–25% slice of companies frozen once**
  by the price vendor's permanent security id (share classes grouped once; new listings
  assigned by the rule, never re-keyed). Specifications use quantiles, not "top N".
- **Limits on the 1998–2004 route:** exploration outcomes end on 2004-12-31; confirmation
  outcomes start no earlier than 2005-01-01 plus one holding period; holding period at
  least 5 sessions; no reliance on auction, spread or intraday mechanics (fractional ticks
  until 2001, no closing cross until 2004); a private D3 qualification of the 1998–2004
  portion first.
- **Looks:** fixed output (mean, standard error, count, positive years); **each output
  cell is a look**; looks on overlapping cards count together; **20 looks a quarter**.
- **Gate 2:** right sign, no bug, then the formula's t-statistic bar (section 2).
- **Confirmation** on the rest: era route, the usual 1.25th-percentile bar (z = 2.5 if D5
  were ever withdrawn); slice route, t_C > ρ·t_E + 2.24·√(1 − ρ²) with ρ at least 0.2,
  or a flat z = 2.5 if no ρ can be justified. Same yearly cap of 4.

**Conditions before the owner may switch D6 on** (all required). None of D6's tools (the
extract writer, ledger tool, fixed-schema runner, sandbox) may be built without the
owner's word:
1. **Operating-system data separation.** The raw licensed files move to a dedicated
   account (files mode 0600) that the agent account cannot read. An owner-run command
   (system-level, outside the repo) writes a read-only extract of only the exploration
   data; a confirmation extract is written only by an owner-run command at a claimed
   confirmation. Research use of broker data keys moves to that account.
2. **A no-network sandbox.** Exploration jobs run with no network access (for example
   `systemd-run -p PrivateNetwork=yes` or `unshare -n`) and see only the extract.
3. **Met on 2026-12-12:** the owner removed the agent account's pager-capable
   passwordless `sudo` entries. The other conditions remain open.
4. **The 1998–2004 limits above**, and the D3 qualification of that portion.
5. **Ledger:** the tool refuses a run unless its specification hash is in a pushed commit,
   which needs the owner's standing permission to push those commits.
6. **Audit:** before each confirmation, the reviewer checks the command log for raw-data
   reads and for data-API or web price fetches; any such read voids the idea.

**Residual hole:** the bot's own broker keys reach 2016–2025 bars of confirmation
companies, so the slice route stays weaker; the broker's history starts in 2016, so the
1998–2004 route is not affected.

**End-to-end chance that a real effect passes** (Appendix B). The Track B columns assume
an exploration bar of 0.75; the formula will usually demand more (section 2), so they are
upper bounds. Before decimalisation, short-horizon effects inflated by bid-ask bounce
would look *larger* in 1998–2004.

| Effect strength (single full test passes) | Track A, one spec | Track A, 3 variants | B, 1998–2004 route* | B, 20% slice | Revision 1 |
| --- | --- | --- | --- | --- | --- |
| borderline (50%) | 50% | 35% | 35% | 21% | 6% |
| moderate (71%) | 71% | 56% | 57% | 36% | 15% |
| strong (90%) | 90% | 81% | 80% | 58% | 31% |

*If the effect was the same size in 1998–2004, a strong assumption. **Exploration then
confirmation is weaker than one full test for modest effects**, which is why Track B is
for ideas with nothing else to go on.

**Rules D6 would change once switched on:** "**Unregistered searches** stay forbidden"
(November 14 review); `"paused_work": ["unregistered_search", …]`; "Still forbidden:
unregistered searches" (`AGENTS.md` section 8). The amendment draft does **not** change
them now. D4 and D5 change no written rule.

## 5. D7, D8, D9: data after the holdout

**D7. Consistency and bug check.** Each confirmation contract fixes, before its claim, a
check that runs if it passes: same frozen rules and runner (code hash committed), all
eligible companies, outcomes dated after 2026-12-08, scored **once** at a date set in the
contract when at least 12 months exist. Pass: mean difference against the deciding
benchmark above zero; interval reported. It passes about 76% of the time for a real
5%-a-year edge and 50% for none (likelihood ratio about 1.5): it catches bugs, decay and
regime breaks, not luck. Rules:
- **No performance** is computed from out-of-time data before the scoring date.
- **Holdout rows as inputs:** holdout prices may feed lookbacks, universe filters and
  positions open across its boundaries only in the claimed out-of-time run, only after
  that hypothesis's holdout check is spent; no outcome dated inside the holdout counts.
- **No daily auto-commit and no scheduled job** (D8 rejected). Forward data access needs a
  downloader change (it refuses dates after 2025-12-31) that keeps those rules.
- The runner logs each download's date and file hash, so later vendor revisions show.
- Alternative: anytime-valid monitoring (a test that may be looked at continuously)
  if you want earlier answers; not recommended now.

**D8. Scheduled shadow record: rejected by the owner on 2026-12-12.** It would have
needed a fourth automated research step and daily commits, which the policy and the repo
guardrails do not allow. A frozen runner scored once on unseen data gives the same
protection.

**D9. The January 2–September 8, 2026 block.** Outcomes dated in it join D7's sample
(lookbacks into 2025 are development data). Restricted to hypotheses whose card declares
no 2026-derived inspiration, that trade only companies **outside the top 500 by
63-session dollar volume at each rebalance, ranked among the domestic common stocks of
the price file before any price floor** (the earnings trial's $10 floor does not carry
over; any further filter is declared in the contract before registration; this wording
was added on review), and that do not involve SPY/QQQ timing or AAPL/AMZN/MSFT intraday
behaviour. Read only by the claimed out-of-time runner. **It relaxes a deliberate code
guard and the momentum contract's written reservation** (the consumed contract stays
unchanged), but only once that code change is approved; until then the guard refuses
every 2026 row.

## 6. D10: broker API mechanics check

Run only when a hypothesis needs auction orders: read the broker's documentation, then
20–40 `opg`/`cls` paper orders in an isolated paper account, labelled
`broker_api_mechanics_only`. Alpaca says paper trading does not account for market impact,
information leakage, latency slippage, queue position, price improvement, regulatory fees
or dividends; paper orders match against the NBBO and partial fills are simulated at
random about 10% of the time.
- **Can show:** whether the API accepts or rejects auction orders for given symbols and
  sizes; the cut-offs it enforces; whether fractional quantities work with auction
  time-in-force; whether our recording chain reconciles.
- **Cannot show:** any cost level, real fill prices against the official auction print,
  impact, real partial fills, or fees. Paper fill prices describe the simulator.

The running bot (`paper_rule_sampling`, same-day positions) is untouched; any
order-placing change needs your approval, tests, a health check and a config-hash check.

## 7. D11: drafting discipline

1. 5 working days from Gate 2 to a registration request.
2. Rules sheet ≤ 300 lines, contract ≤ 350, decision sheet ≤ 150.
3. A **revision is a review round**, not a commit. After rounds 5 and 10 you decide stop
   or continue; at 15 the idea closes unless a new card passes Gate 1.
4. Gates fixed in advance only after a counts-only calibration look; never blind.
5. **One withdrawal per hypothesis** before any claim, for a data-reading fault. Making a
   blocking check report-only after it blocked **counts as that withdrawal** and needs
   your written reason that the check measured the wrong thing. Never re-set a threshold
   to a value chosen after seeing the blocking number.

## 8. D1: stop condition and what it is worth

Review on **2027-12-31 or after 6 confirmation tests**, whichever is first, with a
checkpoint on **2027-06-30** if no card has cleared Gate 2 by then. **Stop** stock-level
research if no hypothesis has passed confirmation and its holdout check, or if passes fall
well short of the cards' predictions (for example 0 passes when the governing
probabilities sum to 2.3 or more: under 10% likely if the cards were honest). On stop:
cancel the price subscription (the licence then requires deleting raw data within 30
days) and keep the bot on paper as it is.
**Cost and benefit, plainly:** the real cost is your attention and 1–2 weeks of build per
test, plus the running data subscription. A 3%-a-year net edge earns 3% a year of the
money traded, before tax; weigh that against the time.

## 9. Items for the owner to settle (existing rules that disagree)

The amendment draft lists each with a proposed correction, as separate optional items.
1. `AGENTS.md` section 8 still allows building portfolio manager mode, shelved on Nov 24
   (owner, 2026-12-12: it stays allowed; O2 not applied).
2. `docs/RESEARCH_RESET.md` still says "new models" are paused; the Nov 14 review lifted it.
3. `review_date` 2026-12-09 has passed with no review record.
4. The code reserves all of 2026; the policy reserves only September 9–December 8.
5. The real-money gate's item 1 requires passing "A1", which was specific to the momentum
   trial.
6. The gate's 10 bps cost fallback is too low for small caps (tens of bps per side).
7. The gate's "at least even with exposure-matched SPY" is ill-defined for a hedged book.

Items 5–7 are real-money gate text, which `AGENTS.md` forbids changing without your word.

## 10. What stays exactly as it is, and what this will not fix

**Stays:** the holdout unscored and reserved; consumed budgets consumed, no re-runs, no
variants of retired hypotheses on the same data, nothing re-scored under new criteria; no
scheduled or automatic training (`enabled: true`); no retraining the day-sleeve model; no
change to the real-money gate; `promotion_authority: false`; one contract per hypothesis,
one claim, support audit first; your word for each registration, claim and result.

**Will not fix:** edges that do not exist at this size and cost; too few years (D7 would
need about 10 years to be a real test); paper fills as cost evidence; shared market years
across historical samples; long-only limits (no stock borrow data); private review of
licensed data.

## 11. Order of adoption and effort

| Step | Decisions | Effort | Notes |
| --- | --- | --- | --- |
| 1 | D1, D2, D11 | ~1 day, docs | applies to the next idea |
| 2 | D4, D5 | 0.5 day docs; 3–5 days matched-benchmark code | no runtime change |
| 3 | D3 for datasets in hand | 1–2 days each | your word each |
| 4 | D7, D9 | ~1 week (forward access, runner) | holdout refusal re-tested |
| 5 | D10 | ~1 week, when needed | runtime approval |
| later | D6 | your system setup + 3–4 days tools | only after the section 4 conditions and a separate owner decision |

## Appendix A. Where the rule edits are

The exact before/after text is in `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`, approved
on 2026-12-12 and in force once merged. It also applies O1, O3 and O4. In outline:

| Decision | Rule files touched by the amendment |
| --- | --- |
| D1–D5, D7, D9–D11 | one new `research_process` object in `config/research_reset.json`; `allowed_work` gains `out_of_time_check` and `broker_api_mechanics_check`; one `AGENTS.md` section 8 paragraph; one `docs/RESEARCH_RESET.md` paragraph; new `docs/research/` card template, calibration ledger and qualification register |
| D6 | recorded as `approved_in_principle_not_active`; `unregistered_search` stays in `paused_work`; no other change until a separate decision |
| D8 | none (rejected) |

Later code work, each with its own approval and tests: matched-benchmark builder (D5),
out-of-time runner and downloader change (D7), a narrow `HOLDOUT_YEAR_START` exception
for that runner only (D9), the mechanics tool (D10), every D6 tool. `enabled` stays `true`.

## Appendix B. Arithmetic (assumptions only, no data)

Φ is the standard normal probability; z(1.25%) = 2.24, z(0.417%) = 2.64.
- **Constraint table:** uncertainty = noise / √years (7–11% / √21 = 1.5–2.4%); needed
  edge = 2.24 × uncertainty.
- **Base rate:** Jeffreys prior, 0 of 11 (old criteria): mean 0.5 / 12 ≈ 4%.
- **Decay keep factor:** (0.74·years before publication + 0.42·years after) / all years.
- **Gate formula:** P = π_post · power_C + (1 − π_post) · α_eff, where π is the card's
  prior that the effect is real at the decayed central size; π_post = π·Pr(gate | real) /
  (π·Pr(gate | real) + (1 − π)·Pr(gate | null)); Pr(gate | null) = 1 − (1 − q)^L with q the
  chance one null look clears the gate and L all overlapping looks; α_eff = 1 −
  Φ((threshold − ρ·t_E)/√(1 − ρ²)). For Track A there is no exploration (π_post = π), so
  P ≥ 0.25 needs π ≥ (0.25 − 0.0125)/(power − 0.0125): 0.27 at power 0.9, 0.49 at 0.5.
- **Exploration bar:** the smallest gate bar g (t_E ≥ g, never below 0.75) at which the
  formula gives P ≥ 0.25, with q = 1 − Φ(g); moderate effect m = 2.8, borderline m = 2.24.
- **Usability lower bound:** one-sided 10% means mean − 1.28 × standard error > 0.
- **Track A:** one spec Φ(m − 2.24); 3 variants (Bonferroni bound on Holm) Φ(m − 2.64).
  m = 2.24, 2.8, 3.5 gives 50/71/90% and 35/56/81%.
- **Track B era route:** Φ(m/√3 − 0.75) · Φ(m − 2.24) (1998–2004 holds a third of the
  information of 2005–2025): 35/57/80%.
- **Track B slice:** Φ(m·√0.2 − 0.75) · Φ(m·√0.8 − T), T = 0.2·max(t_E, 0.75) +
  2.24·√0.96 ≈ 2.40–2.51: 21/36/58%. Revision 1: Φ(m/√3 − 2.2) · Φ(m·√(2/3) − 2.24).
- **D7:** Φ(5/7) ≈ 0.76 if real, 0.5 if not; years to a 2.24 test: (2.24·7/5)² ≈ 9.8.
- **Near-misses:** implied t = mean / ((mean − lower bound)/2.24): 12.0/8.39 ≈ 1.4,
  1.64/0.79 ≈ 2.1, 0.47/0.31 ≈ 1.5.
- **Calibration stop:** with expected passes 2.3, chance of none ≈ e^−2.3 ≈ 0.10.

## Sources (public, retrieved 2026-12-12 by the reviewer)

- Index yearly total returns: https://en.wikipedia.org/wiki/Russell_2000_Index and
  https://en.wikipedia.org/wiki/S%26P_500, cross-checked against a fund's SEC N-CSR
  (https://www.sec.gov/Archives/edgar/data/895429/000119312526088879/d944873dncsr.htm).
- McLean and Pontiff (2016), CFA Institute digest:
  https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary
- Alpaca paper trading: https://docs.alpaca.markets/us/docs/paper-trading
