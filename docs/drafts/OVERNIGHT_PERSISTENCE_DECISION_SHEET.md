# CLOSED — NOT REGISTERED — decision sheet only; it authorizes nothing.

> **CLOSED (revision 28, 2026-12-11).** The owner decided OP39 with the words "stop
> now" (option A). The hypothesis is recorded as **"not testable at auction prices with
> this source"**.
> - This is the **owner's decision**, taken in anticipation of the stop rule's third
>   condition (a third sample run as written is expected to fail `late_print_gates` on
>   the Saturday 2024-07-20 rows: G2 came out S3 and the gate is kept). It is **not** the
>   stop rule firing: none of its three conditions occurred (G1 came out C; no third
>   sample ran).
> - Nothing was registered or claimed; no trial budget is consumed; no third sample will
>   run; the reserved holdout was never read; no return was computed. Sample calls used:
>   2,060 of 6,000; test calls 63 of 100; none further will be sent for this hypothesis.
> - A version using the licensed file's consolidated open and close would be a different
>   hypothesis needing its own pre-registration.
> - Moot, not decided or built: the older open owner items OP0, OP10, OP11, OP19, OP20,
>   OP21, OP23, OP27 and OP28; the revision-27 tool changes; the revision-27 review's
>   non-blocking findings NB-2 to NB-4 and the G2 reason string.
> - No further owner decision is needed.

# Overnight-return persistence: open owner decisions

For [the draft](OVERNIGHT_PERSISTENCE_TRIAL_DRAFT.md) and
[the draft contract](OVERNIGHT_PERSISTENCE_CONTRACT_DRAFT.json). Drafted 2026-12-09;
revision 2 applied the coverage probe; revision 3 answers independent review 1 and the
larger count; revision 4 settled the tool builder's 20 ambiguities; revision 5 answered the code review; revision 6 adds the builder's 11 clarifications (see the draft). Nothing here is approved except the price rule in OP1, which the owner
approved after the probe.

How to read this sheet:
- Each item gives the question, the options, one recommendation and the reason. The
  draft contract holds the recommended values so it is complete. None binds until the
  owner accepts it.
- **OWNER** marks the items for the owner: OP0, OP10, OP11, OP19, OP20, OP21, OP23,
  OP27, OP28, OP39, and OP29 to OP38 (decided on 2026-12-10 and 2026-12-11); the fresh
  word for a third sample is pending.
- **Judgment** marks values that come from argument, not from a source.
- **Post-count** marks values set after the coverage counts (counts and codes only).

## OP0. Spend a single-use budget on this? — OWNER

**Options:** register; or stop at this draft.

**Recommendation:** register only after the coverage probe and input readings pass,
and only with the low prior (5–20% chance of a pass) accepted in writing.

**Reason:**
- No source tests fills at the actual auction prices, and no clean large-stock test
  for 2016–2025 exists. A result either way is new.
- A pre-claim block costs no budget.
- The cost per night is of the same size as the published effect. A fail is the
  likely outcome.

## OP1. Which price is the "auction price"? — rule approved by the owner; timeline post-count

**Owner-approved rule (2026-12-09):** the listing exchange's plain opening print
(condition O) and closing print (condition 6) from the broker's historical-auctions
endpoint, for 2016–2025. Q and M messages are a cross-check only.

**Coordinator ruling after the larger count (adopted):** the listing exchange is a
**dated timeline per security, read from the prints**, not the master's latest
exchange.
- Each session's candidate is the first of NYSE (N), NYSE American (A), NASDAQ (Q/T)
  with a plain O or 6 print.
- The listing exchange changes only after a new candidate holds for **5 consecutive**
  candidate sessions. Shorter runs are strays: counted (at most 0.1%), and priced from
  the timeline exchange.
- Only the timeline exchange's codes are ever used, for both the open and the close.
  No print from it means missing; never another venue.
- Earliest O and latest 6 on the first code in that exchange's list that has one.

**Options that were considered:**
- **A.** The master's exchange (revision 2). Failed the 97% gate in every year before
  2024; 47 misses were exchange switchers, and switchers could silently take another
  venue's print.
- **B.** Per-session "first code present in N, A, Q, T" (the coordinator's first
  proposal). It falls through to another venue on a listing-exchange outage, and can
  take the open and close from different venues.
- **C.** The dated timeline (adopted).

**Reason:** other venues' prints differed from the chosen print on 88 of 190 opens and
74 of 177 closes in the count. Only the listing exchange's auction is what an auction
order receives. The 5-session rule is a **judgment**. Revision 5 bounds it: an
exchange is confirmed at session k when the first 5 candidate sessions among k to k+9
all show it; otherwise the previous exchange carries forward. The venue was public at
the time.

## OP2. Development window and registration dates (post-count)

**Recommendation:**
- Print history from **2016-01-04**; first entry 2016-02-02; last entry 2025-12-30.
- `development_start` 2014-10-01 (earliest file row any input needs).
- `holdout_start` 2026-09-09, `holdout_end` 2026-12-08, never read.
- Subject to IR4 on the counts-only re-count (at least 200 name-sessions a year, at most
  2 names per session, every miss traced). A failing year changes the contract before
  registration, cut from the start only.

**Reason:**
- The longest clean window gives the most nights. Power is already marginal.
- The larger count's 130 a year (5 names per session) cannot resolve 97%, and the rules
  changed after it, so it must be re-run.
- The start is set from coverage counts only, never from returns.

## OP3. Universe size and price floor

**Options:** top 300, **500** or 1,000 by dollar volume; floor $5 or $10.

**Recommendation:** top 500, $5.

**Reason:**
- 500 matches the earnings trial and gives about 50 names a night, enough to dampen
  single-stock noise.
- The $5 floor is the published one. In the top 500 it rarely binds.
- 1,000 doubles the acquisition and adds stocks with thinner auctions. The effect is
  larger in smaller stocks, which is the honest case for 1,000 (see OP20).
- **Judgment.**

## OP4. How often the universe is rebuilt

**Options:** every session from data through the prior close; first session of each
month.

**Recommendation:** every session.

**Reason:** the coordinator's brief asks for it, and it costs nothing extra. A
63-session median changes slowly, so churn is small. Monthly is the earlier
contracts' habit and would also be acceptable.

## OP5. Signal lookback and minimum valid nights

**Options:** 5 nights (one week, as Aboody et al.); **20 nights** (about one month, as
Lou, Polk and Skouras); 60 nights.

**Recommendation:** 20 nights, at least 15 valid, never extended.

**Reason:**
- The one-month sort has the strongest published evidence and the slowest turnover
  of names (the cost is the same each night either way, since the whole book turns
  over).
- A weekly signal leans more on short-lived news and earnings jumps.
- 15 of 20 allows a short gap without letting one or two nights decide.

## OP6. Signal timing

**Options:** include this morning's open (signal at 15:30); stop at yesterday's open.

**Recommendation:** include this morning's open; compute at 15:30. An open that
printed after 15:30 counts as missing.

**Reason:** it is public by mid-morning, hours before the 15:50 cut-off, and it is
the most recent information. Leaving it out is safe but throws information away.

## OP7. Size of the top group

**Options:** top 5%; **top 10%**; top 20%.

**Recommendation:** top tenth: floor(pool size / 10), about 48–50 names.

**Reason:**
- The published sorts use tenths.
- Fewer names raise noise; more dilute the signal.
- **Judgment**, following the literature.

## OP8. Weighting, sizing and share rounding (post-review)

**Recommendation:**
- Equal dollar weight, whole shares, about $80,000 a night.
- Target per name = $80,000 / floor(N₀ / 10), N₀ = names with a valid signal.
- **Sizing price:** the official open of t (known by 15:30). If missing: the official
  close of t−1 divided by the split ratio announced for t. This fixes review finding 9:
  sizing from a pre-split close would make a 10-for-1 split position 10% of target.
- Names whose sizing price is at least 2 × target would round to zero shares. They are
  removed from the pool, so the book and the control cover the same names.
- Frictionless equal weights are reported.

**Alternatives:** value weights (concentrated in giant stocks); frictionless weights
deciding (not what the account can hold).

## OP9. The comparison that decides

**Options:**
- **A.** Top group minus the equal-weighted eligible pool, same night.
- **B.** Top group minus a beta-matched position in a market fund.
- **C.** Long-short: top tenth minus bottom tenth.
- **D.** Cash.

**Recommendation:** A decides. The book and the pool follow identical rules: a name with
no official close counts as 0 in both; the same fallback exits; the same excluded
corporate-event nights. Tilts are checked by retiring condition 5 (a lower bound) and
condition 8 (top beats bottom, gross). C is reported.

**Reason:**
- D alone is not enough: a long-only book earns the market's overnight drift.
- A needs no estimated parameter. Only the selection counts.
- B adds an estimated beta and a choice of fund.
- C cannot be traded as written (OP10). Its gross form is used as a check (condition 8),
  which needs no short sale.

## OP10. Short leg — OWNER

**Options:** reported only; decide on long-short.

**Recommendation:** reported only.

**Reason:**
- The owner allows shorting "if it makes sense". Here it is not yet verified:
  - short sales in the opening and closing auctions through the broker;
  - overnight borrow cost and availability for the bottom tenth;
  - the short-sale price test on stocks down 10% or more.
- Reporting it shows whether the short side holds most of the spread, at no cost to
  the decision.

## OP11. Costs — OWNER

**Options:**
- **A.** 1 bp per side decides; mean above zero at 2 bps required; 0.5 and 5 bps
  reported.
- **B.** 0.5 bp decides (closer to the real fee); 2 bps reported only.
- **C.** 2 bps decides.

**Recommendation:** A.

**Reason:**
- Auction fills pay no spread against the price the test uses. Fees on sales are about
  0.3–0.4 bp after rounding to whole cents; about 0.2 bp per side on average.
- 1 bp per side adds a margin for what is not modelled, and matches the weak-close
  contract.
- **This is the crux.** The book turns over completely each night: 2 bps a night at
  A, 4 bps at the stress. The published long-side effect is a few bps.
- B would raise the chance of a pass, but a result that needs costs below 1 bp is not
  robust. C would make a pass very unlikely.

## OP12. Statistic and uncertainty

**Recommendation:**
- Mean nightly difference d_t (book net of 1 bp per side minus the pool), in bps.
- Circular block bootstrap, blocks of 21 scored nights; each replicate has n values from
  ceil(n / 21) blocks with uniform starts, the last block cut; 10,000 replicates; seed
  20261209; lower bound at the 1.25th percentile, linear quantile.
- Implementation: `ai_trading.tools.intraday_momentum_trial.bootstrap_means`, as the
  weak-close runner uses, so the seed reproduces.

**Reason:** the same form as the last contracts. 21-night blocks because the signal is a
20-night average and the book's tilts change slowly.

## OP13. Retiring conditions (post-review)

**Recommendation (each can only stop a pass):**
1. Mean d_t above zero at 2 bps per side.
2. Mean book return above zero at 1 bp (rarely binds given 1).
3. Positive mean in at least ceil(0.6 × K) of the K years in the scoring window that
   have at least 200 scored nights.
4. Positive mean over 2021–2025.
5. **Matched control, bootstrap lower bound above zero.** Cells: terciles of trailing
   20-session intraday return × trailing beta × trailing overnight volatility.
6. Earnings, split and ex-dividend outcome nights neutralized to the pool's return.
7. Mean above zero after dropping the 1% of nights with the largest d_t.
8. **Top tenth beats bottom tenth, gross mean.**
9. **Causal identity acceptance (revision 5): mean d_t above zero.**

**Reported only:** long-short at cost, the bottom tenth, all ten tenths, next-day
intraday return, the no-earnings-window book, swing overlap, frictionless weights,
0.5 and 5 bps, beta regression, Σw, splits.

**Reason:**
- Review finding 7: a top tenth built from 20-night means loads on volatile, high-beta,
  high-attention names, which have their own overnight premium. A mean-only matched
  check could sit at +0.1 bp while the primary passes on tilts. As a lower bound it
  bites. The bottom tenth carries the same loadings, so condition 8 isolates
  persistence.
- Condition 5 now uses terciles of three variables instead of fifths of two, so cells
  stay populated. **Judgment.**

## OP14. Source of earnings nights

**Options:**
- **A.** An 8-K with Item 2.02 accepted on EDGAR from 10 minutes before the scheduled
  close of k−1 (15:50, or 12:50 on an early close) through 16:00 on k, both ends
  included (through 15:30 on t for the signal's latest night), with the earnings
  trial's acceptance-time basis (header time, New York wall time). A filing marks every
  security sharing its CIK.
- **Coverage (revision 4):** the Item 2.02 data held from the earnings trial covers its
  $10-floor universe only. The sec.gov acquisition is extended to the CIK of every
  security that is ever a universe member before registration (IR9); until then the
  audit refuses. A security with no CIK in the master has no earnings nights, counted,
  at most 0.5% of universe name-sessions.
- **B.** A paid earnings calendar.

**Recommendation:** A.

**Reason:** free, already registered for the earnings trial. Weakness: an 8-K can be
filed up to four business days late, so some nights are missed.

## OP15. Corporate events (post-review)

**Recommendation:** the exact rule in the draft and contract (`corporate_events`):
- split ratio x and dividend ratio y from each row's adjustment factors;
- a split only if |x − 1| exceeds max(1%, 4 × rounding bound) and x is within
  max(0.1%, 4 × bound) of a **listed** ratio (p/q with p, q ≤ 10; 12–50 to 1 and their
  reverses; 11/10, 21/20, 51/50), which is then used exactly. Revision 3 allowed any
  p/q up to 50 within 0.5%, which snapped almost any ratio (1.37 to 37/27);
- the rounding bound uses the file's price step, `corporate_events.price_step`, an
  IR7 reading fixed before registration;
- a dividend only if y exceeds max(1 bp, 4 × bound) and is below 10%;
- night return r = (s × O + y⁺ × prior file close) / prior official close − 1;
- **unclassifiable** (no ratio fits; y at least 10%, such as a spin-off or large
  special dividend; a negative y beyond the bound; a missing row): the name-night is
  excluded from both signal and outcome, by a rule that never looks at the return.
  Counted, at most 0.5%;
- the signal's latest night uses no value from the file row of t: a split's announced
  ratio only, and a dividend night is left out of the signal.

**Reason (review finding 2):** inferred events without thresholds turn rounding noise
into a steady per-stock drift. That would look exactly like persistence, because it
raises the same names' signal and outcome. Thresholds tied to the file's price step
stop that; IR7 must find 0 false events on sampled no-event nights.

**Alternative:** a licensed corporate-actions table, if held; it is not assumed.

## OP16. Missing prints, halts, delistings and symbol identity (post-count)

**Recommendation:**
- **No official close on the entry session:** slot in cash, and 0 for that name in the
  pool too; counted.
- **No official open next session:** sell in the first later closing auction, the same
  in the pool; at most 1% after the claim.
- **No later print on or before 2025-12-31:** exit at the entry price; −30% reported.
  A stock-for-stock merger is valued at zero (approximation).
- **Late prints:** used as they are.
- **Symbol identity (coordinator ruling, adopted; request shape changed in revision 10,
  see OP28):** lookup chain (1) master ticker, (2) each related ticker when needed;
  trailing digit suffix removed; one range request per security and step. Accepted
  per **span** (a maximal run of sessions, within one calendar year, on which the step
  returns prints) when at least 98% of its closes agree with the file within
  max(1 cent, 2 bps). Every print of an accepted span is used. Collisions (identical
  print tuples under two securities; revision 12 drops the same-symbol form, which
  removed correct prints) remove only the colliding step's prints, resolved in
  simultaneous rounds (revision 13); they catch duplicated answers, not a pure ticker
  swap, which rests on identity acceptance. Rejected symbols give no prices. Both
  counted. An empty answer (HTTP 200, no prints) is
  recorded as empty and counted. Only unaccepted-span counts are published.
- **Screens (revision 4):** the range screen (file high and low) applies only to prints
  whose day is over when used; the open of t at 15:30 must instead lie within one
  third to three times the prior official close adjusted by the announced split ratio.

**Reason:** per-session matching would drop exactly the abnormal closing auctions, which
are outcome-relevant (review finding 4). A span check catches wrong-company stretches
without choosing sessions. A wrong stretch shorter than 2% of a span could pass.
- **Revision 5:** span acceptance uses data up to the end of the span's year. It is
  kept and stated openly (a reconstruction of which company a ticker was), gated at 1%
  overall and 2% a year of universe name-sessions in unaccepted spans, and checked by
  retiring condition 9: the mean d_t must stay above zero with causal acceptance (the
  run so far, at least 20 compared sessions). Chosen as a retiring condition rather than
  a report because it is cheap and removes the doubt.

## OP17. Early closes and long nights

**Recommendation:**
- No entry on early-close sessions (about 25 in the window). Their closes and the next
  opens still feed the signal.
- Weekend and holiday nights count as one night each; reported separately.

**Reason:** the weak-close contract did the same. The broker's cut-off on early closes
is unverified.

## OP18. Support minimums (post-review)

**Recommendation:** as in the draft's table, all computable before the claim without
any return:
- at least 2,200 entry sessions with N₀ of at least 300; at least ceil(0.9 × W) of the W calendar years
  with 200 such sessions; median N₀ at least 450;
- at least 97% of universe name-sessions with both prints, every year;
- at most 1% without a close, 1% without the next open, 0.2% with no later print;
- delisted-versus-listed missing-print gap at most **2 points** (was 5);
- strays at most 0.1%; conflicting prices at most 1%; Q/M and Q/T equality at least 99%
  by year; bad-print violations at most 0.1%; unclassifiable events at most 0.5%;
- **excluded by later attributes** (revision 4, narrow): securities with an allowed
  category whose last recorded exchange is outside the three, which would have ranked
  in the top 500 at $5 or more; published by year; the audit blocks above 2% in any
  year (such names 25 bps off the pool would move its mean by at most 0.5 bp);
- securities without a CIK at most 0.5%; no failed CIK fetch.

**Reason:** about 2,470 entry sessions are possible; 2,200 allows about 10% loss. The
later-attributes count bounds the survivorship that review finding 16 raised.
**Judgment.**

## OP19. What a pass permits — OWNER

**Options:**
- **A.** Planning only. At most, on the owner's separate word, a forward shadow record
  of official prints for the selected names, no orders, for a fixed period.
- **B.** Paper trading.
- **C.** A small real-money pilot.

**Recommendation:** A.

**Reason:**
- The paper account fills auction orders at the quote, not the auction price. Paper
  trading cannot test this rule.
- The 2026 holdout is reserved for other purposes and is not used here.
- A forward record of public prints is the only out-of-sample check available
  without money.
- C is outside this contract. The real-money gate is unchanged.

## OP20. What closes on a retire — OWNER

**Recommended scope:** ranking US listed common stocks of any size on their own past
overnight returns:
- any lookback from 5 to 60 nights;
- any top group from the top 5% to the top 30%;
- with or without earnings nights in the signal;
- held overnight, long-only or long-short;
- through auctions or at quotes.

It is recorded in `config/research_reset.json` at registration.

**Plain statement:** closing the smaller-stock versions on a failure in the 500 most
liquid stocks is a budget choice, not evidence. The published effect is about three
times larger in the smallest size quarter.

**Alternative:** close only the top-1,000 versions and leave smaller stocks for a
separate decision.

**Reason for the recommendation:** one budget that closes the idea keeps the search
bounded. Otherwise a fail invites the next size bucket, then the next lookback.

## OP21. Does an inconclusive result close the idea? — OWNER

**As drafted:** a pre-claim shortfall blocks and costs nothing. After the claim, the tool
computes the signal and selection and writes the inconclusive verdict **from counts
alone, before any return is formed**: fewer than 2,200 scored nights, or more than 1%
of filled positions needing a fallback exit. Inconclusive consumes the budget.

**Options:**
- **A.** Inconclusive closes the OP20 scope, with no new budget.
- **B.** The owner may authorize one new budget, with the reason recorded.

**Recommendation:** A.

**Reason:** both triggers depend on the selected names, which are news-prone. Under B a
bad result near a trigger could become a retry. Writing the verdict before any return
removes the chance to see the result first, and A removes the retry route.

## OP22. Paying for data

**Options:** none (broker historical-auctions endpoint, licensed daily file already
held, free EDGAR); a faster broker data plan; a vendor auction-price history.

**Recommendation:** none.

**Reason:** the auctions endpoint returns both prints per name-session; the expected
load is about 2,100–3,300 calls for the full acquisition (ceiling 8,000) and about
1,300–1,900 for the pre-registration sample (ceiling 3,000) (IR10). Paying
buys speed, not different history. Revisit only if IR4 on the larger count shows
coverage gaps that a vendor would fill.
## OP23. Code T for NASDAQ-listed names in 2021 and later — OWNER

**Finding (larger count):** NASDAQ-listed names print their auctions under T in
2016–2020 and mostly under Q later, but T is still the only code on some sessions
(2022–2025: 5 of 197 opens, 13 of 197 closes). Revision 2's gate (T used in at most 1%
from 2022 on) fails, so it needs a ruling.

**Options:**
- **A.** Accept T as a NASDAQ code in all years (Q first, then T), with a pre-claim
  check that Q and T agree wherever both exist: at least 99% equal by year, opens and
  closes separately, or the audit blocks.
- **B.** Accept T only in 2016–2020; from 2021, Q only (T-only sessions missing).
- **C.** Q only from 2022; 2021 decided by count.

**Recommendation:** A. The draft is written on it.

**Reason:** where both printed, Q and T agreed in 103 of 103 opens and 96 of 96 closes,
so T carries the same auction price. B and C would drop real auction prints and make
coverage depend on a code label.

## OP24. Earnings nights in the signal (post-review)

**Options:**
- **A.** Leave earnings nights out of the signal; report the book restricted to names
  with no earnings night in the window.
- **B.** Keep them; add a retiring condition on the no-earnings-window book.
- **C.** Keep them; the owner states that earnings-driven persistence counts.

**Recommendation:** A.

**Reason (review finding 8):** one earnings jump dominates a 20-night mean, so in
earnings season the top tenth would be mostly recent earnings winners. A pass could then
be post-earnings drift, a different known effect. A tests the clientele story directly
and needs no extra condition. Cost: a departure from the published sorts, and perhaps a
smaller effect.

## OP25. What may be computed before the claim (post-review)

**Recommendation:** as in the contract (`pre_claim_price_handling`):
- **allowed:** same-session level checks (identity, IR3, range screen, Q/M and Q/T,
  sizing price against target), the universe ranking, and event classification
  (classes and snapped split ratios only); outputs are booleans, classes and counts;
- **forbidden:** anything combining prices from two timestamps (returns, signal,
  selection, betas, dividend amounts, d_t);
- **enforced:** pre-claim stages see prints only through named checks; a perturbation
  test; output flags `returns_computed: false` and
  `cross_timestamp_price_functions: false`.

**Reason (review finding 13):** the acquisition holds prices before the claim. Saying
"no price is read" would be false; saying exactly what is computed is enforceable.

## OP26. File-comparison readings (IR3, IR7) and the licence (post-review)

**Recommendation:**
- IR3's threshold is stated in the contract (at least 99% within max(1 cent, 2 bps),
  every difference above 0.25% traced). It is a rule, not a finding about the file.
- IR3 and IR7 results are recorded only as "checked; result kept outside the
  repository", written as `{"passed": true, ...}` with that note. The range screen
  publishes only whether it blocked; identity spans
  publish only unaccepted-span counts.

**Alternative (review finding 12):** a private threshold with its hash in the contract.
Not needed, because the threshold itself reveals nothing about the file.

## OP27. Bad values in the daily file — OWNER (revision 7)

**Question:** the contract was silent on bad values in the daily file. The tool reads
each value as text and checks it. Should the stated rule stand?

**The rule (exact wording in `daily_file.bad_values`):**
- **Refuse the run** on structural faults: a missing or empty day-file, malformed CSV,
  any non-blank line without exactly 10 fields, a blank required value, a wrong date,
  non-numeric text (only spaces and tabs are stripped), one ticker on lines differing
  in any stripped value, a ticker not among the master's stock-price rows.
- **Treat the row as missing** for that session (the run goes on, counted privately):
  a non-finite price or volume; a close of zero or below, or a negative volume; a price
  at or above 10,000,000 or a volume at or above 10¹². The row is then absent in every
  rule that reads the file; nothing else changes.
- **Bound before the claim:** such rows for universe members are at most 0.1% of
  universe name-sessions in every year, or the support audit refuses. Count private;
  pass/fail public.

**Options:**
- **A.** Accept the rule and the 0.1% bound.
- **B.** Refuse the run on any such row.
- **C.** Accept the rule and only report the count.

**Recommendation:** A.

**Reason:**
- A value no real stock can have is a recording fault, not information. Treating the
  row as absent uses rules that already exist for absent rows, and never looks at a
  return.
- B would let one stray row stop the trial.
- C could let a systematic fault eat data unseen. A bound of 0.1% costs a name about
  two nights per row, about 0.2% of name-nights at most, small beside the other 1%
  caps, and anything above it points to a fault that should stop the run before the
  claim. **Judgment.**

## OP28. One range request per security instead of the per-session chain — OWNER (revision 10)

**Why it is needed:** the first full download under the per-session plan was stopped
after 12,000 calls with 66 of 10,126 requests done. Each 400-symbol session request met
about 89 symbols the broker rejects, two calls each, every session: about 900,000 calls
in all.

**The rule (exact wording in `symbol_identity.requests`):**
- phase 1: one request per security, one symbol (the master ticker), over its own file
  life in 2016–2025, with explicit `asof` = its last file session; never without
  `asof`;
- phase 2 (revision 11): for a year triggered by a rejected span, a causal shortfall or
  at least 3 uncovered sessions, each related ticker over that year's uncovered stretch,
  with `asof` = its first uncovered session;
- a rejected symbol is recorded once and never retried; an empty answer is recorded
  separately;
- a ceiling of 8,000 calls, with a projection after 100 securities and before phase 2.

**Options:**
- **A.** Accept it.
- **B.** Keep the per-session chain and pay for a faster data plan (about 900,000 calls).
- **C.** Request related tickers for every security that has them, not only where
  needed (simpler to bind, cost unknown).

**Recommendation:** A.

**Reason:**
- About 2,100–3,300 calls (revision 11 estimate) instead of about 900,000.
- The broker's own test supports it: a later ticker resolves back through renames with
  a late `asof`; requests without `asof` behave unclearly, so none are sent.
- A reused ticker is not separated by `asof`, so the range is bound to the security's
  own life and span-level identity acceptance stays, with retiring condition 9.
- **Cost of A:** each request uses later information (the security's last file
  session), the same kind as the master's latest ticker; stated in the contract.

## OP29. Check on a sample before registration; full download after — OWNER (revision 11) — DECIDED

**Decided by the owner on 2026-12-10: A, sample first.** The text below is kept as the
record of the choice.

**Question:** the coverage re-count gates registration. Should it run on a seeded sample
acquired before registration, with the full acquisition after it, or on the full
acquisition made before registration?

**Options:**
- **A. Sample first (recommended).** Before registration: 200 seeded securities (100
  later delisted, 100 others), acquired under the final rules in an isolated directory,
  re-counted (at least 200 name-sessions a year) and cross-checked against per-session
  requests (100 a year, a test of request mechanics). Every print-bearing file is
  deleted afterwards, hashes kept; the full acquisition refuses any pre-registration
  file. The final attempt's all-passed manifest is bound into the contract by hash at
  registration and is required by the full acquisition (revision 14). After
  registration: the full acquisition, gated by the pre-claim support audit.
- **B. Full download before registration.** Acquire everything, re-count a subsample,
  then register.

**Fair case for B:** one download instead of two (about 1,300–1,900 fewer calls); the coverage
of every year is known exactly before the contract is frozen, so a failing year is cut
before registration rather than after a withdrawal; and no prices are fetched twice.

**Case for A:**
- Under B every opening and closing price of 2016–2025 is on disk before the contract is
  frozen, the opposite of the earlier contracts' order ("registered before any price is
  read"). Any revision after the download would be made with all prices in hand.
- Under B the re-count is a subsample of the audit's own logic and cannot fail where the
  audit passes. A's cross-check uses an independent path (per-session requests) and can
  catch an acquisition fault.
- A's cost: about 1,300–1,900 calls for the sample (ceiling 3,000), and a withdrawal and re-registration if
  the full acquisition then fails coverage (no budget is spent).

**Recommendation:** A.

## OP30. A cap on sample calls across revisions — OWNER (revision 16) — DECIDED

**Decided by the owner on 2026-12-10: A, 6,000 calls across all bindings, the 321
already spent included.** The owner also approved a second sample attempt, to run only
once OP32 is approved and the bounds tests pass.

**Why it is needed:** the sample's 3,000-call ceiling and its "first complete attempt is
final" rule both apply per acquisition binding, which any change to a request rule
renews. Without a cap across bindings, a failed final attempt could be followed by a
small rule change and a new attempt, without limit.

**Options:**
- **A. 6,000 calls across all bindings of this hypothesis, the 321 already spent
  included (recommended).**
- **B. 9,000** (the reviewer's figure: three attempts at the full 3,000 ceiling).
- **C. No cap;** rely on the retry rule alone.

**Recommendation:** A, together with the retry rule (after a failed final attempt, a new
sample only under a revision whose binding changes a rule bearing on that mark, recorded
in the revision log).

**Reason:**
- A complete attempt costs about 1,700–2,100 calls: phase 1 measured 318 calls in attempt
  1, phase 2 was projected at 343 requests at most (661 calls in all with phase 1), and
  the cross-check's upper-bound projection is about 1,000–1,400.
- 6,000 covers the 321 already spent, the coming attempt and one rule-tied retry at the
  upper projection (2 × 2,100 = 4,200), with about 1,500 left for an incomplete attempt or
  retries of transient errors.
- A third complete attempt would mean repeated rule changes before registration. That
  should need the owner's word, which a raised cap in a new revision provides.
- B leaves room for that third attempt without the owner's word; C leaves no bound at
  all. Broker calls cost no money here; the cap is about bounding attempts, not spending.

## OP31. The confirmation calls: outcomes fixed in advance (revision 16) — APPROVED AND MADE

**Approved by the owner and made on 2026-12-10.**

The three calls the coordinator has asked the owner for (date-only 2021-11-18; date-only
2021-11-17; a New York-midnight start for 2021-11-18) **can change rules**. Their outcomes
are fixed now, in the draft ("Confirmation calls: outcomes fixed in advance") and in the
contract (`coverage_probe.confirmation_calls_decision_table`):
- everything as the explanation predicts: the rule stands; New York-midnight bounds become
  a tested option for a later revision;
- a print in the edge row stamped before 00:00 UTC of the start, a non-subset edge row, or
  an edge row that persists with a New York-midnight start: the edge allowance is removed
  (refuse);
- a plain O or 6 in the edge row: every sent end is extended by one calendar day, never
  past 2025-12-31.

A combination applies every listed change. This is not a choice for later.

**Applied (revision 17).** The calls were made on 2026-12-10. Outcomes a and c came out as
predicted. Outcome b's trigger fired as written: call a's edge row was not a subset of
call b's answer, because call b's own end bound cut that day's late print, which the
table did not anticipate. Its consequence is applied as written: the edge allowance is
removed. That makes date-only bounds unusable, hence OP32.

## OP32. New York-midnight bounds for every request — OWNER (revision 17) — APPROVED, ADOPTION SUSPENDED

**Approved by the owner on 2026-12-10, together with revision 18's calls. The calls then
did not pass: T2's prediction failed (8 prints, not 9). By the table, the bounds are not
adopted on that evidence; the contract's own gate suspends adoption. See OP33.**

**Why it is needed:** the confirmation calls showed that the broker reads date-only
bounds as UTC midnight and groups prints by New York date. A date-only request therefore
returns the previous evening's late prints as an extra row and cuts the last day's own.
With the edge allowance removed (OP31's table), date-only bounds would refuse on every
range starting after an evening with a late print.

**The rule (exact wording in `requests.wire_format`):** `start` = 00:00:00 New York on the
first day and `end` = 23:59:59 New York on the last day, as RFC 3339 timestamps with that
date's America/New_York offset; `asof` stays a date; every request kind; no New York date
after 2025-12-31.

**What is tested:** one call (winter, one symbol, one day) returned the whole day and no
extra row. **Not yet tested (the revision-18 calls):** a late print under its own day
(T2), the stopped phase-2 request itself (T6), paging and non-session rows over a long
range on a second exchange (T3), daylight-saving changes (T4), the year-end bound (T5).

**Options:**
- **A. Adopt the bounds, after about 7–8 further test calls whose outcomes are fixed
  in advance (recommended; table corrected in revision 18).**
- **B. Adopt them now** on the one call.
- **C. Keep date-only bounds** and let every edge row refuse.

**Recommendation:** A, and approve the about 7–8 test calls with it.

**Reason:**
- C would stop almost every phase-2 request and cross-check in winter.
- B would rest a pinned wire format on one winter single-day call; the earlier edge
  allowance was adopted on a similar single observation and had to be withdrawn.
- A's tests cost about 7–8 calls, outside the sample's budget, and each has a stated
  consequence (draft: "Further test calls before New York-midnight bounds are relied
  on").

## OP33. Format-equality calls and a cap on test calls — OWNER (revision 19) — DECIDED AND MADE

**Approved by the owner on 2026-12-10 (option A); the calls were made the same day (8
calls, 63 of 100 test calls). Outcome (ii) with plain O and 6 equality on every interior
session: New York-midnight bounds adopted in revision 20. One unexpected row (a Saturday,
one Q print, identical in both formats) led revision 20 to drop and count rows dated on
a non-session instead of refusing them; any plain O or 6 in such a row is gated at 0.**

**Why it is needed:** T2 failed, so New York-midnight bounds are not adopted as they stand
and the design is reopened. A late closing-side M print that a date-only request returned
did not come back under whole-day bounds, and the reason is not known. The trial never
reads that print (it is never the earliest M), but the same mechanism could, in
principle, omit a late plain 6 that changes an official close.

**The proposal:**
- **Six to eight calls, outcomes fixed now** (draft: "Reopened design: format-equality
  calls"): D1 and D2 (the confirmation symbol over 2021-11-15 to 2021-11-19, date-only and
  New York-midnight), P1 and P2 (a NASDAQ public example over the whole 2016–2025 window,
  New York-midnight and date-only).
- **Adoption** only if the late M behaves as in (i) or (ii) **and** plain O and 6 tuples
  are identical under both formats on every interior session.
- **A cap of 100 test calls across all rounds** (55 used), pinned like the sample cap,
  with exact timestamps recorded from now on and every decision about request mechanics
  only.

**Options:**
- **A. Approve the calls and the cap (recommended).**
- **B. Stop here:** keep the design reopened with no format adopted; no sample can run.
- **C. Fall back to per-session date-only requests** that accept the end cut: a
  different cost profile (one request per name-session) and a new design.

**Recommendation:** A.

**Reason:**
- It tests the one property the trial depends on (plain O and 6 the same in both
  formats), with outcomes fixed before the calls, so T2's outcome is not argued.
- Six to eight calls, well inside the cap; P1 also settles whether a one-symbol request
  ever pages.
- Without a cap, test calls would be an uncapped channel beside the 6,000-call sample cap.
- B leaves the trial unable to run; C is the fallback if A's tests fail.

## OP34. An edge probe inside the sample — OWNER (revision 21) — DECIDED

**Decided by the owner on 2026-12-11: A, include the probe.** Contract status string:
"included: the owner chose option A of OP34 on 2026-12-11".

**Question:** the adopted bounds cannot miss a plain O or 6 that date-only bounds return
on an interior day (P1/P2 showed equality on 2,513 sessions). But a plain print reachable
**only** through a date-only start edge, the path that carried the late M, would be
invisible to every check that compares answers within one format, including the
sample's cross-check. Nothing compares the official open with an independent source.
Should the sample test that path?

**Options:**
- **A. Include the probe (recommended).** About 100 diagnostic date-only requests, 10 a
  year (5 winter, 5 summer), each for the session after a sampled cross-check
  name-session D, seeded. Each checks whether D's edge row holds any plain O or 6 that
  D's own range answer lacks. Any such print fails a new mark, `edge_probe`, and reopens
  the design before registration. An empty edge counts as nothing hidden. The calls are
  diagnostic only, count in the sample ledger and its 3,000 ceiling, and never enter
  data.
- **B. No probe.** Publish the limitation with the open side named as unchecked.

**Recommendation:** A.

**Reason:**
- It is the one cheap test of the only path known to carry prints the adopted bounds do
  not return; about 100 calls inside a ceiling the sample does not approach.
- It must be decided before the run: adding it later would change the binding and cost
  another final attempt.
- B is defensible but leaves a stated blind spot on the open side.

## The second sample: the owner's fresh word (revision 21) — GIVEN

**Given by the owner on 2026-12-11 for revision 22:** 200 securities, a hard ceiling of
3,000 broker calls, outside market hours, one process. The sample starts only after the
tool is pinned to revision 22 and that pin is reviewed.

The owner's word of 2026-12-10 for a second attempt was conditional on the bounds tests
passing, which they did. It was given before revisions 20 and 21 changed rules (rows on
non-sessions dropped instead of refused; exchange session from a pinned calendar; gates
on non-session plain prints and on sessions without any data; the edge probe if OP34
includes it). The second sample therefore needs the owner's fresh word on the revision it
runs under.

## OP35. A diagnostic before any rule change — OWNER (revision 23) — DECIDED

**Approved by the owner on 2026-12-11 (option A):** 31 calls (G1 28, G2 2, G3 1, G4 none),
counted in the 6,000-call sample cap, outside market hours, one process. Contract status
string: "approved: the owner approved OP35 on 2026-12-11 (31 calls in the 6,000-call
sample cap, outside market hours, one process)". The outcome tables are as fixed in
revision 23, before this word and before any call.

**Why:** the second sample (revision 22) is final with four failed marks: IR4 (2021 at
0.655), IR6 (because of 2021), last_session (22 of 200 ranges) and late_print_gates (the
Saturday 2024-07-20 row with plain prints, and 150 same-step overlap differences). The
tool kept totals only and its pages are deleted, so the records cannot say why. Rule
changes chosen without knowing why would be chosen by which one passes.

**The proposal:** 31 calls, run as a sample-stage diagnostic (own directory, pre-claim
price rules, counts and codes only, files deleted, never final, never deciding a mark),
counted in the 6,000-call sample cap (2,029 used; 2,060 after it):
- **G1** (28 calls): why 2021 identity spans were rejected, on 24 NYSE names and 4
  NASDAQ controls;
- **G2** (2 calls): what the Saturday 2024-07-20 prints are;
- **G3** (1 call): whether ranges ending 2025-12-31 have their last auction;
- **G4** (no calls): the overlap gate limited to its purpose.

Every outcome and its permitted consequence is fixed in the draft, with each catch-all
row scoped explicitly; fitted changes (a lower 0.98, shorter spans, a named-date
exception, raised caps) are ruled out in advance.

**Options:** A. Approve the diagnostic (recommended). B. Skip it and apply rule changes
directly. C. Stop now.

**Recommendation:** A. It says why each mark failed, so any fix is chosen for a reason
independent of passing. B would risk fitting; C gives up while most of the machinery
works (IR1 0.998, cross-check 999 of 1,000, edge probe clean).

## OP36. A stop rule — OWNER (revision 23) — DECIDED

**Adopted by the owner on 2026-12-11 (option A), as written.** Contract status string:
"adopted: the owner approved OP36 on 2026-12-11".

**The rule:** the hypothesis is recorded as "not testable at auction prices with this
source", with no trial budget consumed, if G1 comes out B, D or E (or the controls row)
and the owner approves no amendment for 2021; or G1 comes out A with fewer than 97% of
2021 sessions holding a plain 6 on the listing code and the owner does not change OP1;
or the third sample fails any mark.

**Options:** A. Adopt it now (recommended). B. Decide after the diagnostic.

**Recommendation:** A. Fixing the stop rule before the diagnostic keeps the number of
adaptations bounded, which is what keeps them credible. Switching to the licensed file's
consolidated open and close is not a rescue: it would be a different hypothesis needing
its own pre-registration.

## The third sample: the owner's fresh word (revision 23)

After the diagnostic and a revision applying only permitted changes, a third (final)
sample needs the owner's fresh word on that revision. Its log entry names
`failed_marks_addressed`: IR4, IR6, last_session, late_print_gates. About 1,700 calls.

## OP37. G3: one rejected symbol must not decide the outcome — OWNER (revision 25) — DECIDED

**Approved by the owner on 2026-12-11: option A.** Contract status: "approved: the owner
approved OP37 on 2026-12-11".

**Why:** G3 is one request for about a hundred symbols. If the broker rejects one symbol,
it answers for none, and the table approved in revision 23 would then read L2, "a real
window-end problem", which the evidence would not show. Code review 8 found this before
any call was sent.

**The correction (mechanics only):**
- Before the call, leave out every security whose phase-1 request in the second sample
  was rejected or returned no page (it has no first-page key in that attempt's
  manifest); the same symbol would be rejected again. Publish how many are left out.
- A rejected G3 request is "not determined", not L2. It may be re-sent once without the
  named symbol (within OP38's allowance). L1 and L2 are read only from an answered request.
- L1's and L2's thresholds and consequences do not change.

**Options:** A. Approve (recommended). B. Keep G3 as approved, accepting that one bad
symbol would read as L2. C. Drop G3.

**Recommendation:** A. It removes a misleading reading without touching any threshold.
Contract status once approved: "approved: the owner approved OP37 on 2026-12-11".

## OP38. Retries and per-group readings — OWNER (revision 25) — DECIDED

**Approved by the owner on 2026-12-11: option A (9 extra calls, ceiling 40, at most one
retry per request, readings written per group).** Contract status: "approved: the owner
approved OP38 on 2026-12-11".

**Why:** the diagnostic has 31 requests under a 31-call ceiling and reads its results
only at the end. One transient 502 or 504, seen this week from the broker and the SEC,
would end the run with no result, and the 31 calls cannot be spent again.

**The correction:**
- 9 extra calls (ceiling 40 in total) for at most one retry per request and the one G3
  re-send; the 31 planned requests do not change; still inside the 6,000-call sample cap.
- Each group's reading is written as soon as its calls finish, so a later failure cannot
  lose an earlier group's result.
- If the extra calls run out, the unfinished groups are "not determined", never a letter.

**Options:** A. Approve 9 extra calls (recommended). B. A different number. C. No
allowance, accepting that one transient error ends the diagnostic for good.

**Recommendation:** A. Nine covers the expected one or two retries with margin for 0.7%
of the sample cap. Contract status once approved: "approved: the owner approved OP38 on
2026-12-11".

## OP39. The Saturday 2024-07-20 rows after the diagnostic — OWNER (revision 27) — DECIDED

**Decided by the owner on 2026-12-11: option A, "stop now".** An owner's decision in
anticipation of the stop rule's third condition, not the rule firing. The hypothesis is
closed (revision 28).

**Where things stand:** the diagnostic ran on 2026-12-11. G1 came out C and G3 came out
L1, and revision 27 applies the changes those outcomes permit. G2 came out S3: none of
the Saturday prints matched a Friday print, and the NYSE answer's Saturday row held a
plain open. The fixed table says S3 keeps the gate on plain prints in non-session rows
and leaves the question to the owner. The second sample failed that gate with 80 plain
prints in the Saturday 2024-07-20 rows, and the same seeded securities would show them
again, so a third sample run as written is expected to fail `late_print_gates` and
trigger the stop rule.

**Options:**
- **A. Stop now, by the owner's decision (recommended; chosen):** in anticipation of
  the stop rule's third condition, not the rule firing; the hypothesis is recorded as
  "not testable at auction prices with this source", no trial budget consumed, no third
  sample, about 1,700 sample calls not spent.
- **B. Run the third sample as written:** about 1,700 calls; expected to fail and end in
  the stop rule; it would measure the C, L1 and G4 changes along the way.
- **C. Amend the gate by purpose:** drop and count rows dated a Saturday or Sunday,
  keeping the gate for weekday non-session rows. For: the gate exists to catch a calendar
  that marks a real session closed, and there was no weekend session in 2014–2025.
  Against: it is the rule the table allowed only under S1 or S2, adopted after S3; all
  known weekend rows are on one date, so in effect it is a named-date exception; and the
  Saturday prints are unexplained, which is what the gate is meant to surface.
- **D. A further diagnostic** of what the Saturday prints are: more calls and one more
  adaptation after the fact. It could not lead to a passing sample: under S3 the gate is
  kept whatever it shows.

**Recommendation:** A. The fixed table kept the gate for this outcome, and the stop rule
was adopted before the diagnostic to bound exactly this kind of adaptation. C is
defensible in the abstract, but adopted now it would reverse a pre-fixed consequence on
the strength of the result that triggered it. Ruled out in any case: a named-date
exception for 2024-07-20, and choosing a variant by which one passes.
