# CLOSED — NOT REGISTERED — NOT REGISTERABLE — no trial may be run from this file.

# Overnight-return persistence through the auctions (draft for the owner)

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
> - The contract's status is a closed string the runner refuses.

Drafted 2026-12-09 at the owner's request. Nothing here is registered, claimed or
scored. No runner exists for it. The drafter read no market price, quote, trade or
return, from any source, to write it.

- **Revision 2** applied the coordinator's first counts-only coverage probe and the
  price rule the owner approved after it.
- **Revision 3 (2026-12-09)** answered independent review 1 and the coordinator's
  larger coverage count, under the coordinator's rulings.
- **Revision 4 (2026-12-09)** settled the 20 points the tool builder found ambiguous.
- **Revision 27 (2026-12-11)** records the diagnostic (G1 C, G2 S3, G3 L1) and applies
  only the changes its fixed tables permit: guarded sessions not compared in acceptance,
  the last-session check limited to its purpose, the overlap gate on identity-accepted
  answers. The Saturday rows are left to the owner (OP39).
- **Revision 26 (2026-12-11)** recorded the owner's approval of both corrections (OP37 and
  OP38, option A each), with no other change. The diagnostic runs only after the tool is
  pinned to this revision and that pin is reviewed.
- **Revision 25 (2026-12-11)** proposed, before any diagnostic call and pending the
  owner's word, two corrections of the diagnostic's mechanics found by code review 8
  (OWNER, OP37 and OP38). Nothing else changes.
- **Revision 24 (2026-12-11)** recorded, with no rule change, the owner's approval of the
  diagnostic (OP35) and the stop rule (OP36). The outcome tables stay exactly as fixed in
  revision 23. The diagnostic runs once the tool is built and pinned to this revision and
  that build is reviewed.
- **Revision 23 (2026-12-11)** recorded that the second sample is **final with four
  failed marks**, and proposes, with no rule change, a 31-call diagnostic with outcomes
  fixed in advance (OWNER, OP35) and a stop rule (OWNER, OP36).
- **Revision 22 (2026-12-11)** recorded, with no rule change, the session-list hash, the
  owner's choice to include the edge probe (OP34, option A) and the owner's fresh word for
  the second sample. The sample starts once the tool is pinned to this revision and that
  pin is reviewed.
- **Revision 21 (2026-12-11)** pinned the exchange calendar and its session list, words
  every universe count in exchange-session rows, proposes an edge probe in the sample
  (OWNER, OP34), and asks the owner's fresh word for the second sample.
- **Revision 20 (2026-12-10)** applied the format-equality calls: outcome (ii) with
  plain O and 6 equality, so **New York-midnight bounds are adopted**; a row dated a
  non-session inside the range is now dropped and counted instead of refused; a sample
  may start once this revision's reviews are done and the tool is synced.
- **Revision 19 (2026-12-10)** recorded the bounds tests: **T2 failed**, so by the table
  New York-midnight bounds are **not adopted** and the design is reopened; no acquisition
  may start. Adoption now depends on a new, pre-fixed format-equality test (OWNER, OP33),
  with a pinned cap of 100 test calls.
- **Revision 18 (2026-12-10)** corrected the bounds-test table before the owner approved
  it (about 7–8 calls), refuses rows dated on non-sessions, merges a date split across
  pages, gates a re-sent official message at a different price, and records the owner's
  approvals of OP30, OP31 and a second sample attempt.
- **Revision 17 (2026-12-10)** applied the three confirmation calls: the edge allowance
  is removed as the pre-committed table required, date-only bounds are withdrawn, and
  New York-midnight bounds are proposed (OWNER, OP32) with further test calls whose
  outcomes are fixed in advance. **No acquisition may start until OP32 is approved and
  those tests pass.**
- **Revision 16 (2026-12-10)** settled the review of revision 15 (E1–E4): a narrower
  edge allowance, gates on late official prints, overlapping requests of one step, one
  notion of "same contract" with a cap across revisions (OP30), and a decision table for
  the confirmation calls fixed in advance.
- **Revision 15 (2026-12-10)** added the rule for response rows dated outside a request's
  range, after the first sample attempt stopped on one, and records the owner's choice
  of sample first (OP29).
- **Revision 14 (2026-12-10)** settled the contract side of code review 4: a fixed,
  locked call ledger, a page cap, pinned ceilings, sample attempts and their binding to
  registration, the IR1 mark, phase-2 targets and the guard's codes.
- **Revision 13 (2026-12-10)** settled the reviewer's re-check of revision 12: the
  resumed-acquisition check, the collision rounds, the phase-2 year order, a gate on
  `related_tickers_not_tried`, and what the collision rule does not catch.
- **Revision 12 (2026-12-10)** settled the seven should-fix items of the review of
  revision 11 (no blocking items): collisions, sample isolation, pre-claim enforcement,
  the cross-check's pass mark, miss-cause order, causal lookback and the sample budget.
- **Revision 11 (2026-12-10)** answered the review of revision 10 with a second round of
  broker tests: phase-2 requests per triggered year inside the file life, a seeded
  pre-registration sample (owner decision OP29), a pinned wire format and tighter
  identity guards.
- **Revision 10 (2026-12-09)** replaced the per-session symbol lookup, which would have
  cost about 900,000 broker calls, with one range request per security and step (owner
  decision OP28). `daily_file` and `universe` are unchanged.
- **Revision 9 (2026-12-09)** stated the last parsing rules of the daily file (quotes,
  encoding, line endings, number syntax). `daily_file` is frozen from the broker download.
- **Revision 8 (2026-12-09)** closed four gaps in the daily-file rule (whitespace,
  field count, duplicates, the master-ticker refusal).
- **Revision 7 (2026-12-09)** stated the rule for bad values in the daily file, which
  the contract had left silent, and bounds it before the claim (owner decision OP27).
- **Revision 6 (2026-12-09)** settled 11 further readings the tool builder met; they
  are listed under "Clarifications (revision 6)" and at the top of "Record".
- **Revision 5 (2026-12-09)** answered the independent code review: it states openly
  where later data may affect a session, bounds the listing timeline, closes the list
  of miss causes, and defines a filled position once. The changes since revision 4
  are at the top of "Record" at the end.

- Draft contract: [`OVERNIGHT_PERSISTENCE_CONTRACT_DRAFT.json`](OVERNIGHT_PERSISTENCE_CONTRACT_DRAFT.json).
  **The JSON is the exact rule.** This page explains it in plain language.
- Open decisions, each with options and one recommendation:
  [`OVERNIGHT_PERSISTENCE_DECISION_SHEET.md`](OVERNIGHT_PERSISTENCE_DECISION_SHEET.md)
  (OP0–OP26). Items marked **OWNER** are the owner's to decide.

> **Read first.** The prior is low.
> - An independent literature check put the chance of a pass at **5–10%**,
>   assuming 2 bps per side. The coordinator's own judgment at real fee levels is
>   **10–20%**.
> - The published effect is from 1992–2013, measured mostly against a 9:30–10:00
>   average price, not the opening auction. With the opening quote midpoint it
>   roughly halves.
> - No paper was found that tests fills at the actual auction prices. The one
>   recent large-stock study found the effect weaker and the turnover not viable.
> - The trade turns the whole book over every night. At 1 bp per side that is
>   2 bps a night, about 5% a year.
> - Revision 3 adds two tilt checks that must clear a bound or a mean (retiring
>   conditions 5 and 8). They make a false pass less likely and a pass harder.
>
> **The broker's paper account cannot confirm this rule.** It fills auction orders
> as ordinary market orders at the quote, not at the auction price. A historical
> pass therefore cannot be checked on paper, and **a pass cannot by itself justify
> real money**. The real-money gate is unchanged and out of scope.
>
> **If this fails, the idea closes.** The scope of what closes is an owner decision
> (OP20).

## Hypothesis

**Universe.** The 500 most liquid US common stocks priced at $5 or more.

**Signal.** Each stock's average overnight return over its last 20 nights, ending
with this morning's open. A night runs from the listing exchange's closing-auction
print to its next opening-auction print. Earnings nights are left out of the signal.

**Trade.** Each session, buy the top tenth by that signal in the closing auction
(market-on-close). Sell them in the next session's opening auction (market-on-open).
Repeat every session.

**Claim.** The top tenth's overnight return, from the listing exchange's
closing-auction print to its next opening-auction print, after costs, beats the same
night's overnight return of an equal-weighted basket of the whole eligible pool.

## Why the effect could exist

- **Overnight winners keep winning overnight.** Lou, Polk and Skouras (*Journal of
  Financial Economics*, 2019; extracted text read by the drafter):
  - 1993–2013; stocks under $5 and in the bottom NYSE size fifth excluded;
    value-weighted tenths sorted on the prior month's overnight return.
  - Top tenth minus bottom tenth, next month, overnight only: **3.47% a month**
    (t ≈ 16.6–16.8), about **16 bps a night**.
  - Top tenth alone: +1.96% a month overnight, against +0.55% for the market
    overnight. That is about **6.7 bps a night** above the market for the long side.
- **Weekly sorts agree.** Aboody, Even-Tov, Lehavy and Trueman (*Journal of Financial
  and Quantitative Analysis*, 2018; extracted text read by the drafter):
  - 1992–2013, equal-weighted weekly sorts on the week's average overnight return.
  - Next week's overnight spread: **1.76 percentage points a week**.
  - Largest size quarter only: **0.72 points a week** (about 14 bps a night,
    long minus short).
- **A plausible reason.** Different investors trade at different times of day.
  Overnight order flow (often individuals at the open) is persistent, so the stocks
  it pushes up tend to be pushed up again (the papers' "clientele" story).
- **Auction fills pay no spread.** The trade buys and sells at the auction price
  itself. The remaining cost is fees on sales, about 0.2–0.4 bps. This is the one
  feature that could make a small effect tradable.

## Why it may not exist (or not be tradable)

- **The published "open" is not the auction.** Lou, Polk and Skouras use the
  9:30–10:00 volume-weighted price. With the opening quote midpoint the long-short
  alpha falls to **1.88% a month** (about 9 bps a night). If the two sides shrink
  equally, the long side is about **4–5 bps a night**. That split is the drafter's
  **assumption**, not a published figure.
- **Costs.** The authors warn that costs make the strategy "much less attractive".
  The whole book trades twice a night.
- **Decay and size.** No clean test of US large stocks for 2016–2025 was found. One
  S&P 500 study for 2011–2022 found the effect weaker and called the turnover
  unviable. Market-level overnight drift was about zero in 2021–2025 (a Federal
  Reserve Bank of New York analysis). These two sources come from the coordinator's
  literature check; the drafter did not read them.
- **It may be another known effect.**
  - Berkman et al. (2012): overnight gains concentrate in high-attention stocks.
  - Hendershott, Livdan and Rösch (2020): high-beta stocks earn their premium
    overnight. A top group that tilts to high beta will beat an equal-weighted
    basket on nights the market rises, with no skill.
  - Short-term reversal earns its premium overnight, and past **intraday** losers
    earn high overnight returns (Lou, Polk and Skouras). Overnight winners are often
    intraday losers. Short-term reversal and a weak-close rule are already retired
    in this project.
- **What the signal excludes.** The signal therefore uses past **overnight**
  returns only. Past intraday return never enters it. It appears only in a control
  (retiring condition 5) and in reported figures.

## The fixed specification (recommended values)

Times are America/New_York (stdlib zoneinfo). Sessions follow the exchange calendar
from `ai_trading.utils.market_calendar`, early closes included. As in the weak-close
runner, the tool refuses to run on the rule-based fallback calendar.

### Dates and registration fields (OP2)

| Item | Value |
| --- | --- |
| `development_start` | 2014-10-01. The earliest row any input may carry (ranking and beta history for the first scored session). |
| Print history start | 2016-01-04. Fixed now; if the pre-registration sample re-count (IR4) fails a year, the contract is changed before registration. A full-acquisition coverage failure after registration blocks before the claim and leads to withdrawal and re-registration. |
| `scoring_start` (first entry session) | 2016-02-02: the first session with 20 nights of print history ending at its open. |
| Last entry session | 2025-12-30. Its exit open is 2025-12-31. |
| `development_end` | 2025-12-31. |
| `holdout_start`, `holdout_end` | 2026-09-09, 2026-12-08. Never read. |
| Claim interval | `evaluation_start` 2014-10-01, `evaluation_end` 2025-12-31 (inside the development interval, as the ledger checks). |
| `campaign_id` | `overnight_persistence_trial_` plus the registration date (proposed: `overnight_persistence_trial_20261210`). |
| `feed` | `sip` |

**What "nothing after 2025" means.** No price, quote, trade, volume or return dated
after 2025-12-31 is requested or used. Two kinds of later **metadata** are used and
stated as a limitation: the securities master's last recorded attributes (exchange,
category, tickers, delisting status, as of its download), and the broker's current
symbol map (lookup step 2 below).

### Universe (OP3, OP4)

Rebuilt every exchange session t from file rows on exchange sessions through t−1
(revision 21: every count and window below uses rows on exchange sessions only; a
day-file on a non-session date is never read):
- category "Domestic Common Stock" or "Domestic Common Stock Primary Class", and
  exchange NYSE, NASDAQ or NYSEMKT, both by the master's last recorded values;
- the file's unadjusted close (`closeunadj`) on t−1 at least $5;
- at least 63 file rows on exchange sessions dated before t;
- ranked by the **median daily dollar volume over the file rows on the 63 exchange
  sessions ending t−1**, over the rows present in that window. Top **500**. Ties:
  security identifier, ascending.
- **Clarification or change? (revision 21).** The wording is meant as a clarification.
  The builder must confirm the tool never counted rows from non-session day-files; if it
  did, the universe changed, and that is recorded as a change of the acquisition
  binding, not as a clarification.

**Dollar volume (review finding 1; copied from the registered earnings trial).** The
file has no as-traded volume: its `volume` column is split-adjusted. As-traded volume
is rebuilt as `volume × close / closeunadj` (`split_adjusted_rescaled_by_close_ratio`),
so daily dollar volume = `closeunadj × volume × close / closeunadj` = `close ×
volume`. The columns are named in the contract (`closeunadj`, `close`, `closeadj`,
`volume`, `open`, `high`, `low`); the tool refuses a file whose columns or adjustment
basis differ. Multiplying the unadjusted close by the split-adjusted volume would
inflate every pre-split row by future splits, a look-ahead toward later winners.

**Bad values in the daily file (revision 7; OWNER, OP27, recommended: accept).** The
contract was silent on this, so the rule the tool implements is stated here. Each
session's day-file is read as text and every value is checked before conversion.
- **Whitespace (revision 8):** spaces and tabs around each value are stripped before
  any check. Nothing else is stripped: a non-breaking space, form feed or other
  whitespace-like character stays in the value, so a number holding one refuses as
  "not a number".
- **The run refuses** (naming file, column and line numbers, never a value) on: a
  missing or empty day-file; malformed CSV, or **any non-blank line with fewer or more
  than 10 fields**; a blank value in a required column (all except `open` and
  `lastupdated`); a date other than the file's session; text that is not a number in a
  numeric column (`open` may be blank); one ticker on several lines that differ in any
  stripped value; **a ticker, on a line not treated as missing, that is not the ticker
  of one of the master's stock-price rows**.
- **Text and characters (revision 9):**
  - The file is decoded as strict UTF-8; invalid bytes refuse. A byte-order mark is not
    removed, so it spoils the first line and the run refuses.
  - CR, LF and CRLF each end a record and may be mixed. A line ending after the last
    record adds nothing; a further empty line is a blank line.
  - Quote characters are ordinary characters: no field is quoted and every record is
    one physical line. A value holding a quote fails its own check (not a number,
    another date, a ticker not in the master), except `lastupdated`, which is never read
    and may hold anything but a comma or a line break.
  - Every other character (a NUL included) is part of its value and must pass that
    value's check. A field longer than 131,072 characters is malformed and refuses.
  - A number is ASCII: optional sign, digits with an optional point, or a point and
    digits, then an optional exponent. Text such as `nan`, `inf` or hexadecimal refuses.
    A non-finite value can only come from overflow (for example `1e400`), which makes
    the row missing.
  - After stripping, the date must equal the session date as YYYY-MM-DD, and the ticker
    must equal a master stock-price ticker exactly, case included.
  - A file with no data line (only header or blank lines) refuses.
- **Skipped and counted:** a header line (stripped values equal to the column names,
  in order) **wherever it stands**; blank lines (empty, only spaces and tabs, or ten
  empty fields); exact duplicate lines, judged on the **stripped text** of all ten
  values (one kept). Lines that differ in any stripped value, even "1.0" against
  "1.00", are not duplicates: they refuse as one ticker on differing lines.
- **Row treated as missing for that session** (the run goes on), counted privately by
  the first reason that applies: any of `high`, `low`, `close`, `closeadj`,
  `closeunadj` or `volume` not finite; `close`, `closeadj` or `closeunadj` zero or
  below, or `volume` below zero; any of those prices at or above 10,000,000, or
  `volume` at or above 10¹².
- `open` and `lastupdated` are never read by the rules.
- **Consequence:** such a row is a missing file row for that security and session in
  every rule that reads the file (the 63-session dollar-volume window, the prior close
  and $5 floor, the history count, the identity check, the range screen, the
  corporate-event formulas, beta), exactly as if it were absent. Nothing else changes.
- **Bound before the claim:** see the support table.

**Securities master.** As registered for the earnings trials, each security's last
recorded category, exchange, ticker and identifier apply over its whole priced life.
A company that later moved off the listed exchanges or changed category is out for
its whole life. A pre-claim count bounds this (support table, "excluded by later
attributes").

### Symbol identity (OP16; review finding 4)

The master holds each company's **latest** ticker. Looked up naively, it can return
another company's prints. Identity is therefore checked over whole spans, not per
session.

**Covered securities.** Every master security that is a universe member on at least
one session from 2016-01-04 through the last entry session. The set depends only on
the daily file and the master. A **file session** is an exchange-calendar session on
which the security has a file row not treated as missing.

**Lookup steps, in fixed order.** Each ticker has a trailing digit suffix removed if it
is letters (dots allowed) followed by digits (the master appends one to some delisted
tickers; the broker rejects it), and is then upper-cased.
1. The master ticker.
2. Then, only where triggered (below), each ticker in the master's related-tickers
   field, in the order listed (2.1, 2.2, …), skipping empty entries, repeats and any
   ticker equal to an earlier step's (compared after the suffix rule and upper-casing).

**What the broker tests showed, and what is not relied on (revision 11).** In 46 test
calls the broker's answers fit a model in which it resolves (symbol, `asof`) to a
security and, when that security has no print in the range, falls back to whatever was
recorded under the literal symbol. That model is an observation; the broker does not
document it. Nothing here relies on it. Every range lies inside the security's own file
life, every `asof` is a date inside the range, and **identity acceptance against the
daily-file close is what protects against a fallback answer**.

**Requests (revisions 10–11).**
- **One request per security, step and range, one symbol each.** Symbols never share a
  request.
- **Wire format (revision 17; proposed, OWNER, OP32):** `symbols` = the one upper-case
  ticker; `start` = `YYYY-MM-DDT00:00:00` of the range's first file session followed by
  that date's America/New_York offset (`-05:00` or `-04:00`, from stdlib zoneinfo);
  `end` = `YYYY-MM-DDT23:59:59` of the last file session with its offset; `asof` =
  date-only YYYY-MM-DD; `limit` = 10000; `feed` = sip; `page_token` only on continuation
  pages; no other parameter. No New York date after 2025-12-31 is ever sent (the last
  possible end is `2025-12-31T23:59:59-05:00`). Every request kind uses these bounds.
  Range ends are exchange sessions, never a Sunday, so a daylight-saving change (02:00
  on a Sunday) never falls on a bound.
  - **Why:** the broker filters prints by timestamp against bounds read in UTC and
    groups them by New York date. Date-only bounds therefore return the previous New
    York evening (from 19:00 in winter, 20:00 in summer) as an extra row and cut the
    last day's prints from that hour on. New York-midnight bounds return whole New York
    days (finding 15).
  - **Status (revision 20): ADOPTED** by revision 19's pre-fixed outcome (ii) with plain
    O and 6 equality on every interior session in D1/D2 and P1/P2; T2's failure stays on
    record. The contract string is exactly: "ADOPTED in revision 20 by revision 19's
    pre-fixed outcome (ii) with plain O and 6 equality on every interior session in D1/D2
    and P1/P2; T2's failure stays on record". (Revision 19 had them not adopted after T2
    failed; date-only bounds stay withdrawn.)
- **Phase 1 (step 1, every covered security):** range = the security's file life inside
  2016-01-04 to 2025-12-31; `asof` = the last file session of that range. Why: the
  master holds the latest ticker, so the last file session is the one date in the range
  on which the security is known to hold it; an earlier `asof` could resolve the ticker
  to an earlier, different holder. A last-session `asof` over a rename gave the same
  prints as per-session requests on 8 of 8 tested sessions (finding 12; two
  securities, thin evidence, scaled up by the sample's cross-check). A security whose
  master ticker was adopted after its last file session may get no prints, or another
  owner's prints, here; identity acceptance rejects the latter, and phase 2 rescues the
  security if a related ticker covers it.
- **Uncovered (revision 12):** a file session on which no step tried so far supplies
  prints from an accepted span. A session whose prints were removed by the multiple-print
  guard or by a tuple collision is uncovered even inside an accepted span, unless a later
  step supplies it. The guard and collisions are applied before every trigger evaluation.
- **Causal shortfall (revision 12):** a session that no step tried so far causally
  accepts, while at least one tried step's causal window for it has at least 20 compared
  sessions and fails the 98% test. (A session whose every window has fewer than 20 can
  never pass, so no lookup could fix it.)
- **Trigger:** a calendar year of a security with related tickers is triggered if it
  holds an uncovered session inside a rejected span, or a causal-shortfall session, or at
  least 3 uncovered sessions in all. One or two isolated uncovered sessions (typically a
  halt) do not trigger; their miss cause is whichever of `no_prints_any_step`,
  `conflicting_prints_on_code` or `collision` applies.
- **Phase 2 (per triggered year):** the year's **target sessions** are every uncovered
  file session and every causal-shortfall session of that year, as fixed when triggers
  were frozen (revision 14). Range = from 30 file sessions before the first target
  session (crossing the calendar-year start if needed, never before the start of the
  phase-1 range), so a causal window of 20 compared sessions can form, to the last
  target session; `asof` = the first target session, whichever kind it is. The master gives no dates for related
  tickers, so this is the date the lookup is meant to serve, not a verified holding date.
  **Year order (revision 13):** every year's trigger state is fixed once, after phase 1
  with the guard applied and collisions resolved. Each security's triggered years are
  then processed in ascending order. Related tickers are requested one at a time; after
  each, that year's own sessions are re-evaluated (guard, whole-span and causal
  acceptance, on this security's data only, without collisions with other securities);
  stop when that year is no longer triggered or the list is exhausted. Prints a request
  fetches for another year through the lookback may be used there (first accepted step
  wins) but never re-open or close another year's trigger. Collisions across securities
  are resolved again once phase 2 is complete.
- **What the acquisition reads to decide phase 2:** print presence, same-session identity
  comparisons, and same-session print-tuple equality for collisions. Nothing else
  computed from prices.
- **Order:** within each phase, ascending SHA-256 of the UTF-8 string `20261210|`
  followed by the security id exactly as the master writes it.
- **Paging (revision 14):** every request is paged to the end. The acquisition refuses
  on a repeated page token, on a page with no day entry that still carries a next-page
  token, and on a request needing more than ceil(file sessions in its range ÷ 1,000) + 2
  pages. Pages observed so far ended at about 1,100–1,879 name-sessions (findings 6 and
  25); a whole-window request of 2,515 sessions took 2 pages against a cap of
  ceil(2,515 ÷ 1,000) + 2 = 5, so an honest answer never reaches the cap, while a broker
  loop cannot spend the whole cumulative budget on one request.
  - **A date split across pages (revision 18):** if one date's rows arrive on two or more
    pages of the same request, they are merged: all prints, in page order and then in
    returned order within each page, none dropped. Merging happens only within one
    request, never across requests. Split dates are counted and published. This is fixed
    before T3, which checks whether it happens.
- **Rows dated outside the range (revision 17):** any response row dated outside the
  sent range, in New York dates, refuses the acquisition. There is no edge allowance.
  - **Rows on a non-session (revision 20; revision 18 refused them):** a row dated
    inside the sent range on a date that is not an exchange session is **dropped whole**:
    it never supplies any print, official price, identity close, collision tuple or
    presence. It is counted and published by year, and any plain O or 6 print inside
    such a row is **gated at 0** (sample and audit). A row dated outside the sent range
    still refuses.
  - **Why the change:** P1 and P2 both held one such row (a Saturday, one opening-side Q
    print on code P, identical in both formats); the old refusal would stop the
    acquisition for a heavily traded symbol. This is not the edge allowance returning:
    edge rows were dated exchange sessions **outside** the sent range and showed the
    range semantics was not understood; a non-session row lies **inside** the range,
    cannot carry a session's official auction, and any plain O or 6 in one blocks.
  - **Exchange session (revisions 20–21):** a date listed as a session (full or early
    close) in the pinned session list: `pandas-market-calendars` **5.3.2** (the runtime
    pin in `constraints.txt`; `constraints-dev.txt`'s 5.1.1 is not used), calendar XNYS,
    through `ai_trading.utils.market_calendar`, no rule-based fallback, no other
    version. The list from 2014-10-01 to 2025-12-31 is pinned by SHA-256 in the contract
    and the acquisition binding. **Hashed text:** UTF-8, one line per session in
    ascending date order, `YYYY-MM-DD,full` or `YYYY-MM-DD,early` (early when the
    calendar's close that day is earlier than its regular close), each line ending with a
    single `\n`, nothing else. The builder computes it; the tool refuses while it is
    empty or differs. **Recorded (revision 22):**
    `3497434ed5de6ba7b6dcbad19707c3ad09ea46ed13fe9e95d3f18bca61ffc181`, computed by the
    builder from 5.3.2, XNYS, over 2014-10-01 to 2025-12-31, matching every assertion. **Asserted:** 2,830 sessions, of which 25 early closes (2014-11-28,
    2014-12-24, 2015-11-27, 2015-12-24, 2016-11-25, 2017-07-03, 2017-11-24, 2018-07-03,
    2018-11-23, 2018-12-24, 2019-07-03, 2019-11-29, 2019-12-24, 2020-11-27, 2020-12-24,
    2021-11-26, 2022-11-25, 2023-07-03, 2023-11-24, 2024-07-03, 2024-11-29, 2024-12-24,
    2025-07-03, 2025-11-28, 2025-12-24); 2018-12-05 and 2025-01-09 are **not** sessions.
  - **Gate (revision 21):** exchange sessions on which no covered security (in the
    sample: no sample security) has a file row and none has a print must number 0. It
    catches a closed day the calendar lists as a session; the gate on plain O or 6 in
    non-session rows catches the opposite error. The price file may hold day-files on dates the
    exchange was closed, so a file's presence is not a session. A day-file dated on a
    non-session is not read by any rule: it is never a file session, never starts or ends
    a night, and never enters a ranking window.
  - **History:** revisions 15–16 dropped one edge row dated the calendar day before a
    date-only start. Revision 16 fixed in advance what three confirmation calls would
    change. Outcome b's trigger ("the edge row is not a subset of the previous day's own
    answer") fired as written, so the allowance is removed. It fired because a date-only
    request for a day also cuts that day's own late print at its end, which the table did
    not anticipate; in substance the calls matched the UTC explanation. The table is
    applied as written, not re-argued. The reviewer who proposed call b notes that its
    own date-only end cut the very print it was meant to contain: a design error in the
    call, not in the reading of its result.
- **End of a range (revision 17):** with whole New York days nothing real is cut at
  either end (the bounds leave out only 23:59:59 to 24:00 New York, when no auction print
  occurs). Under date-only bounds the last day of every range lacked its prints from
  19:00 or 20:00 New York on; in the tests that was a closing-side M print on code N in
  the 19:00 hour.
- **Late prints and gates (revision 17):**
  - **Dropped:** the gate on plain O or 6 inside edge rows (edge rows now refuse), and
    the gate on plain O or 6 at or after 19:00 New York on non-last sessions: whole days
    remove the position dependence it guarded, since a late plain O or 6 is now seen on
    every session in every position and the rules treat it the same wherever it falls.
  - **Published:** plain O or 6 prints stamped at or after 19:00 New York, by year (one
    would become the latest plain 6, or trigger the guard); sessions with more than one M
    or Q print on the chosen code.
  - **Gate (revision 18):** sessions where a later M (or Q) on the chosen code differs
    in price from the earliest, at most **0.1% of universe name-sessions in every year**,
    in the sample and the audit. A re-sent official message at another price is most
    likely a correction that the latest-plain-6 rule may miss; 0.1% (the range screen's
    level) keeps any such error far below the effect the trial can detect, and it costs
    nothing if the late M is a repeat, as in the tests.
  - **What that gate can see now (revision 20):** under the adopted bounds no print at or
    after 19:00 New York was returned in any answer so far (4,112 name-sessions). The gate
    sees a later M or Q re-sent the same afternoon or evening before 19:00 at another
    price. A late-evening message of the kind seen only at date-only start edges is not
    returned and cannot be gated, but then no rule can read it either. The evidence that
    the adopted bounds lose no plain 6 is P1/P2 (2,513 of 2,513 interior sessions) and
    D1/D2: date-only bounds hold each interior day to 00:00 UTC of the next, and both
    formats returned identical plain O and 6 tuples. That is two symbols, not every
    security; stated as a limitation.
  - **Stays:** the same-step overlap gate (below), now a plain consistency check.
- **Where M and Q prints are read:** only in the Q/M equality cross-check, which now
  compares the **earliest** M (or Q) on the chosen code with the official close (or
  open); later ones are not compared but are counted, and a price difference is gated. The identity close, the official prints,
  the guard, collisions, the range screen and the cross-check use plain O and 6 only.
  Under date-only bounds a range's last day lacked its late M print and the day before
  its start came back with one; neither affected any decision.
- **Overlapping requests of one step (revision 16; kept):** a session inside two requests
  of the same step (the same symbol, for example a phase-2 lookback reaching the previous
  year's request) is supplied by the request in which it is not the last day; if it is
  the last day in both or in neither, by the later-starting request. The other answer is
  never merged in. **Gate (revision 27, G4):** only sessions where both requests'
  answers are identity-accepted for this security and differ in plain O or 6 tuples are
  counted and gated at 0; every other difference is published by kind (one side empty; a
  different owner under a different `asof`; differing fields).
- **Last-session check (revision 27, G3 outcome L1):** for each phase-1 range whose last
  file session is 2025-12-31 (`development_end`), whether that session has a plain O or
  6 print; published; above 5% of those ranges failing, the sample mark and the support
  audit refuse (an end-date fault would make nearly all fail). Ranges ending earlier, on
  a delisting day, without a final auction are published separately with no gate; "no
  later print" already handles them.
- **Budget guard:** a ceiling of **8,000 calls** for the full acquisition, **cumulative
  over every attempt** under this contract revision, pages and retries included;
  raising it needs a contract revision before registration. Projections after 100
  phase-1 securities and before phase 2; either above the ceiling refuses, and reaching
  it stops and refuses. A journaled page may be reused by a later attempt only if it was
  written under the identical request (same SHA-256 of every wire parameter, page token
  included) in the full acquisition's own journal; sample pages are never reused. A
  withdrawal and re-registration (a new revision) starts a new count; that is acceptable
  because no claim has been made. The ceilings (8,000 full, 3,000 sample) and the
  calibration count (100) are pinned values the tool matches exactly.
- **Call ledger (revision 14):** one ledger per scope (sample, full), in a directory the
  tool derives itself from the user's home directory and the trial's hypothesis id
  (`~/.local/state/ai-trading-research/<hypothesis id>/`), outside every checkout and
  independent of every command-line argument. It holds counts only (scope, contract
  binding hash, attempt id, running total, time). The ceiling compares the sum for the
  same scope and binding across every attempt and directory. An exclusive lock on that
  directory is taken before the first call and held for the whole run: one acquisition
  process at a time, any scope; a run refuses if the lock is held.
- **Estimate:** about 2,100–3,300 calls (IR10).

**Multiple prints on one code (revision 11).** Within one step's answer, a session with
more than one plain O, or more than one plain 6, on the same one of the codes N, A, Q
and T at different prices gets no prints from that step. Other venues' codes are ignored
here, as everywhere (revision 14): they never supply an official print or an identity
close, so a disagreement among them says nothing about the listing exchange's auction.
**In span and causal acceptance it is not a compared session** (revision 27, G1 outcome
C; until then it counted as a disagreement), the same as a collision-removed session; it
still supplies no prints, and its count stays gated by year. The tests showed one owner per answer (findings 9 and 10), not that it
is the right owner, so this is a cheap guard against an answer that merges two owners;
ownership is checked by identity acceptance.

**Span.** For one security and one step: a maximal run of consecutive exchange
sessions, inside one calendar year and inside the security's priced life (its first
to last file row), on each of which that step returns at least one plain O or plain
6 print. A session where the step returns no such print ends the run.

**Identity close** (used only for this check): on each session, the latest plain 6
print from the first of codes N, A, Q, T that has one.

**Acceptance.** A span is accepted when, over its sessions that have both an identity
close and a file row, at least **98%** of identity closes are within **max(1 cent,
2 bps)** of the file's `closeunadj`, and there is at least one such session.

**Use.** On each session, the prints come from the first step (in the order above)
whose span containing that session is accepted. **Every print in an accepted span is
used**, including sessions whose own close disagrees and sessions with an open only.
No session is dropped for its own disagreement. A session covered by no accepted span
has no prints (missing; counted).

**Collisions (revision 12).** Two securities collide on a session if any used plain O or
6 print tuple (same session, exchange code, timestamp, condition, size and equal price)
appears under both. The colliding step's prints on that session are removed for both
securities; a later step in the lookup order may still supply the session. Counted.
- **What it catches (revision 13):** the same prints supplied to two securities (a
  duplicated answer, or one side falling back to the other's literal prints). It does
  **not** catch a pure ticker swap, in which each security receives the other's distinct
  prints; that case rests on identity acceptance and the residual already stated (a
  wrong-company stretch of up to 2% of a span).
- **Resolution (revision 13):** in simultaneous rounds until none remain. Each round
  computes span acceptance with collision-removed sessions excluded, takes the used
  tuples, finds every collision at once and removes them all. Removals are never undone,
  so the result is unique and does not depend on the order of securities. Rounds run
  after phase 1 and again after phase 2.
- **Collision-removed sessions are excluded** from the compared sessions of span and
  causal acceptance: a duplicate is not evidence that the step names the wrong company,
  and counting it as a disagreement would let a few duplicates reject a whole span.
- **Equal lookup symbols alone are no longer a collision.** With a per-security `asof`
  the broker follows each security's own rename chain, so two securities can share a
  lookup symbol (for example a renamed company's latest ticker and a delisted company's
  suffix-stripped old ticker) and each receive its own prints, each accepted by identity.
  Revision 11 would have removed both. Such same-symbol overlaps are now only counted and
  published.

**Rejected and empty answers.** An HTTP 400 naming the symbol is recorded once for that
security and symbol as rejected; no confirm-alone call, no retry on other dates or ranges.
This rests on five symbols in 15 calls (finding 7), all rejected under every `asof`
tried: an extrapolation. If a once-rejected symbol would have supplied prints elsewhere,
those sessions stay uncovered and are counted: `symbol_rejected` when every tried step
was rejected, otherwise `no_prints_any_step`, or `no_accepted_identity_span` when another
step returned prints that were not accepted. Never a wrong price. The number of
securities with a rejected phase-2 symbol is published. An HTTP 200 answer with
no prints for the symbol over all pages is recorded as **empty**, distinct from
rejected. A response holding another symbol, or any other error not resolved by the
transient-retry rule, refuses the acquisition.

**What is published.** The number of name-sessions in unaccepted spans (inside a
rejected span and inside no accepted span), by year and by later delisting status; the
securities and years triggered only by a causal shortfall; the ranges failing the
last-session check. Agreement figures are kept outside the repository.

**Residual risk.** A wrong-company stretch of up to 2% of a span (at most about 5
sessions a year) could pass. A stretch that long and that short is unlikely; it is a
stated weakness.

**Later data in span acceptance (revision 5, stated openly).** A span runs to the end
of its calendar year, and it is accepted or rejected as a whole. So file rows and
prints dated **after** an entry session can decide whether that session has prints,
and with it the names' signals, the candidate count N₀ and every target. This is kept
on purpose, with these limits:
- **What it reconstructs.** Which company a ticker belonged to on a date is a public
  fact a trader knows in real time. Acceptance rebuilds that fact; it is not trading
  information.
- **What it reads.** Only the same-session closing print against the file's
  same-session `closeunadj`, and the presence (never the price) of opening prints. It
  never compares prices across sessions and never reads an opening price.
- **Bound before the claim.** Name-sessions in unaccepted spans may be at most **1% of
  universe name-sessions overall and 2% in any year**, or the support audit refuses.
  (The pool depends on the signal and is not known before the claim, so the universe
  is the base.) The audit also publishes, by year, the number of name-sessions whose
  status differs between whole-span acceptance and causal acceptance (below); it uses
  presence and same-session checks only.
- **Check after the claim: retiring condition 9.** The whole computation is redone
  with **causal acceptance**, and its mean d_t at 1 bp per side must be above zero.
  - **Causal acceptance:** the prints of session k under a step are usable if the
    step's run of consecutive print sessions ending at k−1 (not cut at calendar years;
    at most its last 252 sessions) has at least 20 sessions with both an identity close
    and a file row, and at least 98% of those agree within max(1 cent, 2 bps). Steps in
    the same order; the first accepted step wins. Collisions as above.
  - The listing timeline, screens and every other rule are unchanged, applied to the
    causally accepted prints.
- **`asof` and range (revisions 10–11).** Phase-1 `asof` is the security's last file
  session, a date after most of the sessions it serves; phase-2 `asof` is the first
  uncovered session of a year; every range is the security's own file life or part of
  it. In the tests `asof` followed renames and each answer carried one owner; whether a
  reused ticker is separated depends on an undocumented fallback, which is why the range
  bound and span acceptance stay. What this lets in: the security's ticker history up to
  its last file session, and when that life ended, the same kind of later information as
  the master's latest ticker. Phase-2 requests are chosen from whole-span and causal
  shortfalls together, so retiring condition 9 is not computed on data fetched with
  whole-span hindsight alone. Neither is trading information.
- **Why a retiring condition, not only a report:** it removes the doubt cheaply. It
  uses the same data, shares almost all name-nights with the primary, and needs only a
  mean above zero, so it costs little power. A pass that exists only when future
  agreement decides which names are kept would not be tradable.

### Listing exchange: a dated timeline per security (OP1; review finding 3)

The master's exchange is the latest one. Companies that moved between NYSE and NASDAQ
would be priced from the wrong venue in their earlier years. The listing exchange is
therefore read from the prints, as a dated timeline.

| Exchange | Codes | Order within the exchange |
| --- | --- | --- |
| NYSE | N | N |
| NYSE American | A | A |
| NASDAQ | Q, T | Q first, then T (OWNER ruling OP23: T accepted in all years) |

1. **Candidate exchange on a session:** the first of NYSE, NYSE American, NASDAQ (in
   that order) that has a plain O or plain 6 print in the session's identity-accepted
   prints. NYSE comes first because NASDAQ prints its own crosses in NYSE-listed
   names under T. A session with no such print has no candidate.
2. **Confirmation (revision 5, bounded).** Exchange X is *confirmed at session k* if,
   among the exchange sessions k to k+9 (ten sessions), at least 5 have a candidate and
   the first 5 of those candidates are all X. Sessions without a candidate inside the
   ten are skipped, but still count toward the ten.
3. **Timeline.** The listing exchange on session k is the exchange confirmed at k, if
   any; otherwise it is the listing exchange of session k−1 (carried forward). Before
   the first confirmation of a security, there is no listing exchange: no prices,
   counted.
4. **Strays.** A session whose candidate differs from its listing exchange is a stray.
   Strays are counted (cap 0.1% of universe name-sessions) and priced from the listing
   exchange only.
5. **Look-ahead bound.** The listing exchange of session k depends on sessions up to
   k+9 and on earlier sessions only, never further ahead. A change counts only when the
   new exchange holds for 5 consecutive candidate sessions. Which exchange listed a
   stock was public at the time and is not an outcome.

**The official open and close.** On every session, only the timeline exchange's codes
are acceptable, for both the open and the close:
- **Official open:** the earliest plain O print, from the first code in that
  exchange's list that has one. Ties on time: the first in returned order.
- **Official close:** the latest plain 6 print, from the first code in that exchange's
  list that has one. Ties on time: the last in returned order.
- **Nothing from the timeline exchange:** the price is missing. There is never a fall
  through to another venue. An outage at the listing exchange makes that session
  missing for its names.
- **Why earliest and latest:** a later O print from the same code is most likely a
  re-opening after a halt; a later 6 print is most likely a correction, which would
  also apply to a real fill.

**Ignored:** every other venue's opening and closing prints (for example P and T
prints in NYSE-listed names); Q and M messages (cross-check only, below); the
corrected consolidated close (condition 9).

**Pre-claim cross-checks (each changes no price):**
- **Q/M versus O/6** on the chosen code, where Q and M exist: at least 99% equal by
  year; otherwise the audit blocks. Disagreements change nothing.
- **Q versus T** on NASDAQ-timeline names where both have plain prints: at least 99%
  equal by year (opens and closes separately); otherwise the audit blocks. The count
  found 103 of 103 opens and 96 of 96 closes equal.
- Both are counted over all acquired name-sessions that have both prints. A year with
  nothing to compare does not block.
- Counted by year: NASDAQ-timeline names showing N- or A-coded plain prints;
  NYSE-timeline names showing A-coded plain prints.
- The timeline's last exchange against the master's exchange for still-listed names:
  disagreements counted, kept outside the repository.

### Bad-print screens (review finding 14; revision 4)

Two screens. Which one applies depends on **when the print is used**, not on the
print. Neither ever looks at the sign of a return. Book and control are treated
identically.

**0. Non-positive prices.** An official print with a price of zero or below is a bad
print: missing for every use, and counted with the range screen.

**1. Range screen (for prints whose day is over when they are used).** An official
open or close of session k must lie within the file's as-traded range for k:
[`low` × F, `high` × F], F = `closeunadj` / `close` on row k, tolerance max(1 cent,
1 bp of the print). It applies whenever a print of session k is used after the close
of k:
- every print in the signal at t except the open of t (all are from sessions up to
  t−1);
- the outcome leg after the fact: the entry close of t, the exit open of t+1, and a
  fallback exit close;
- the matched-control variables (intraday returns) and the pool's and bottom tenth's
  outcome prints.
A print outside its range is missing for that use, and counted. A print on a session
with no file row cannot be screened and is missing. Before the claim the screen runs
over every acquired universe print; above 0.1% of universe name-sessions the audit
blocks. Counts are kept outside the repository; only whether the audit blocked is
published.

**2. Decision band (for the open of t, used at 15:30 on t).** Row t's high and low are
not known at 15:30, so the open of t, in the signal's latest night and as the sizing
price, must instead lie within a band around the prior official close adjusted by the
ratio announced for t:
- reference = C_{t−1} ÷ s_t, with s_t the snapped split ratio if t is classified as a
  split, otherwise 1 (none or dividend);
- the open of t is usable at 15:30 if reference ÷ 3 ≤ O_t ≤ 3 × reference;
- if C_{t−1} is missing or the night t is unclassifiable, there is no band and the open
  of t is not usable at 15:30;
- the band is wide on purpose (a move from −67% to +200%), so it removes only gross
  errors, not large real moves. It compares two timestamps, so its counts are formed
  only after the claim and reported; it does not block.
- Later uses of the same open (as a past print or in an outcome) use the range
  screen.

### Corporate events (OP15; review finding 2)

Splits and dividends are read from the daily file by an exact rule with thresholds.
Anything the rule cannot classify is excluded, from both the signal and the outcome,
by a rule that never looks at the size or sign of the night's return.

**Inputs for night k** (session k−1 to session k), with U = `closeunadj`, S = `close`,
A = `closeadj` on the file rows of k−1 and k:
- split ratio x = (U_{k−1} / S_{k−1}) ÷ (U_k / S_k);
- dividend ratio g = (A_{k−1} / S_{k−1}) ÷ (A_k / S_k), and y = 1 − g;
- rounding bound: δ is the file's price step, in dollars, held in the contract field
  `corporate_events.price_step`. Its value is an input reading (IR7) fixed before
  registration; the audit, preflight and scoring refuse while it is empty.
  e_x = (δ/2) × (1/U_{k−1} + 1/S_{k−1} + 1/U_k + 1/S_k); e_y = the same with A in place
  of U.

**Classification:**

| Case | Rule | Result |
| --- | --- | --- |
| No split | \|x − 1\| ≤ max(0.01, 4 e_x) | s = 1 |
| Split | otherwise, the listed ratio nearest to x (relative distance; ties: smaller denominator) is within max(0.001, 4 e_x) of x, relatively | s = that ratio exactly |
| No dividend | \|y\| ≤ max(0.0001, 4 e_y) | y⁺ = 0 |
| Dividend or distribution | max(0.0001, 4 e_y) < y < 0.10 | y⁺ = y |
| Unclassifiable | \|x − 1\| above the no-split bound and no listed ratio within tolerance; y ≥ 0.10 (large special dividend, spin-off, return of capital); y below −max(0.0001, 4 e_y); a missing file row at k−1 or k | excluded |

**Listed split ratios (revision 4).** Every p/q in lowest terms with 1 ≤ p ≤ 10 and
1 ≤ q ≤ 10, p ≠ q; the forward ratios 12, 15, 20, 25, 30, 40 and 50 (over 1); their
reverse ratios (1 over 12, 15, 20, 25, 30, 40, 50); and the stock-dividend ratios
11/10, 21/20 and 51/50. Nothing else. With p and q up to 50 and a 0.5% tolerance
(revision 3), almost any ratio snapped to something (1.37 to 37/27), so a garbled ratio
or an unencoded distribution would have been read as a split. A short list of the
ratios companies actually use, with a 0.1% tolerance, makes a non-split land in
"unclassifiable" instead. IR7's false-event count on no-event nights stays the check.

A split and a dividend on the same night are both applied. A stock dividend of 2%, 5%
or 10% shows as a split (51/50, 21/20, 11/10); a 1% one is below the no-split bound and
is not detected. A spin-off that the file encodes as a distribution below 10%
is valued as one; at 10% or more it is excluded. Whether the file encodes spin-offs at
all is IR7.

**Night return:**

r_k = (s_k × O_k + y⁺_k × U_{k−1}) / C_{k−1} − 1

O_k and C_{k−1} are the official prints. y⁺ × U_{k−1} is the cash amount per pre-event
share (the file's factor is 1 − dividend ÷ prior close). A holder at the close before
the ex-date is entitled to the dividend.

**Fallback exit over several sessions.** When the exit falls back to the close of a
later session e, every session k from t+1 to e is classified. If any is
unclassifiable, the name-night is excluded. Otherwise, with m_k = s_{t+1} × … × s_k
(m_t = 1):

r = (m_e × C_e + Σ_{k=t+1..e} y⁺_k × U_{k−1} × m_{k−1}) / C_t − 1

Dividends are taken as cash, not reinvested.

**Excluded name-night.** It is an invalid night in the signal. As an outcome night, the
position is treated as not bought (zero weight, no cost), and the name is removed from
the equal-weighted pool and from every comparison average for that night. Counted.

**What is known at 15:30 on t (review finding 2, point 3).** Rows up to t−1 are known.
Row t is not. So for the signal's latest night (t−1 → t):
- no event classified at t: s = 1 and no dividend (no row-t value used);
- a split only: the snapped ratio p/q, which equals the split ratio announced before
  the open;
- a dividend (with or without a split), or unclassifiable: the night is left out of
  the signal.
Row t thus enters the signal only through whether t is a split or ex-date and the
split's announced ratio, both public before the open. No row-t rounding enters it.

### No look-ahead: exact statement (revision 5)

Every decision for entry session t (universe, signal, candidates, target, sizing,
selection) uses only information available by 15:30 on t, **with exactly two stated
exceptions**, both reconstructions of public facts, not trading information:
1. **Identity reconstruction** (which company a ticker was): prints and file rows up
   to the end of the span's calendar year may decide whether a session has prints, and
   each request uses the security's last file session as `asof` and its file life as
   range. Bounded by the 1%/2% gate and checked by retiring condition 9.
2. **The listing-exchange timeline** (where a stock was listed): sessions up to t+9.

No other data dated after t may affect any decision for t. Outcome-side screens
(range screen on the entry close and exit open) are applied after the fact, identically
to book and control, and never depend on the sign of a return.

### Signal (OP5, OP6, OP24)

- **Computed at 15:30 on session t:** the mean of the stock's valid night returns over
  the 20 nights ending at t's open (t−20 → t−19, …, t−1 → t).
- **A night is valid** when both prints exist and are positive, it is not excluded by
  the corporate-event rule, and it is not an earnings night. For the latest night the
  open must have printed before 15:30.
- **Earnings night (OP24):** an 8-K with Item 2.02 accepted on EDGAR from 10 minutes
  before the scheduled close of k−1 (15:50, or 12:50 on an early close) through 16:00
  on k (also on early-close days), both ends included; for the signal's latest night,
  through 15:30 on t. Acceptance times are each filing header's ACCEPTANCE-DATETIME
  read as New York wall time, as registered for the earnings trial. A filing marks the
  night for **every** security that shares its CIK.
- **Earnings coverage (revision 4).** Every security that is ever a universe member
  needs a CIK in the master and a fetched EDGAR filing list for that CIK over the
  window. The Item 2.02 data held from the earnings trial covers its $10-floor universe
  only, so the sec.gov acquisition is extended to every such CIK before registration
  (IR9). A CIK whose fetch failed makes the audit refuse. A security with no CIK in the
  master is treated as having no earnings nights, and is counted; above 0.5% of
  universe name-sessions the audit refuses.
- **Minimum:** at least 15 valid nights of the 20. The window is never extended.
- **Never used:** past intraday return.

**Why earnings nights are left out (review finding 8).** One earnings jump dominates a
20-night mean. With it, the top tenth in earnings season would be mostly recent
earnings winners, and a pass could be post-earnings drift, a different known effect.
The hypothesis is about persistent overnight order flow, so the signal excludes those
nights. This departs from the published sorts. The book restricted to names with no
earnings night in the window is reported.

### Selection and sizing (OP7, OP8; review findings 9, 10)

- **Candidates on t:** universe members with a valid signal. Their number is N₀.
- **Target per name:** $80,000 / floor(N₀ / 10).
- **Sizing price P_t:** the official open of t, if it printed before 15:30 and passes
  the decision band. Otherwise: the official close of t−1 (range-screened) divided by
  the split ratio classified for t (1 if none or dividend). If night t is
  unclassifiable, or neither price is available, there is no sizing price and the name
  is not in the pool (counted).
- **Eligible pool:** candidates with a sizing price below 2 × target. A higher price
  would round to zero shares, so those names are excluded from the pool, the book and
  the control alike (counted). This uses price levels only, not returns.
- **Top group:** the floor(N / 10) highest signals in the pool (N = pool size). Ties:
  security identifier, ascending.
- **Shares:** target ÷ P_t, rounded to the nearest whole share, half down.
- **Book:** about $80,000, no compounding, no leverage. The account is about
  $80,000–100,000; its cash covers small overshoots.
- **No entry on early-close sessions.**

### Trade, fills and missing prints (OP16)

The book and the control follow the same rules.

- **Entry:** market-on-close, sent before the broker's 15:50 cut-off. Filled at the
  official close of t.
- **No official close on t:** the order is cancelled and the slot is cash (return 0).
  In the control the name also counts as return 0. Counted.
- **Exit:** market-on-open, sent after 19:00 on t or before 09:28 on t+1. Filled at the
  official open of t+1, whatever time it prints.
- **No official open on t+1:** sold in the closing auction of the first session from
  t+1 on that has an official close, at that print. Same in the control. Counted.
- **No later print on or before 2025-12-31:** exit at the entry price (return 0),
  reported under a −30% stress. This values a stock-for-stock merger at zero; it is
  an approximation. Counted.
- **A sale and a purchase in the same auction** are two trades, each charged.

### Control and statistic (OP9, OP12)

- **Position weight:** w = shares × official close of t ÷ $80,000. Weights are not
  normalized; Σw is reported.
- **Book return:** R_t = Σ w × r − 2 × c × Σ w, with c the per-side cost.
- **Pool return:** EW_t = the plain average of r over the pool for night t (no close:
  0; same fallback exits; excluded name-nights removed). No cost.
- **Paired difference:** d_t = R_t − EW_t.
- **Filled position (one definition, used everywhere: R_t, Σw, scored nights and the
  inconclusive rule).** A selected name with at least one share whose official close
  on t is present and passes the range screen, and whose outcome path is not
  excluded: night t+1 is classified, and if the exit falls back to the close of a later
  session e, every session t+1 to e is classified. A fallback that crosses an
  unclassifiable session makes the name-night excluded, so the position is **not**
  filled. A position with no later print (exit at the entry price) **is** filled. The
  same definition applies to the bottom tenth.
- **Scored night:** an entry session with at least 30 filled positions.
- **Statistic:** the mean of d_t over scored nights, in bps.
- **Bootstrap:** circular blocks of 21 consecutive scored nights. Each replicate has n
  values, built from ceil(n / 21) blocks with uniformly drawn starts, the last block
  cut. 10,000 replicates, seed 20261209, lower bound at the 1.25th percentile, linear
  quantile. The implementation is `ai_trading.tools.intraday_momentum_trial.bootstrap_means`,
  as used by the weak-close runner.

**Why this control.** A long-only rule earns the market's overnight return with no
skill, so cash is not enough. Against the pool only the selection counts. The pool
contains the top group, which shrinks d_t by about a tenth (conservative). Beta,
volatility and past intraday return are handled by retiring conditions 5 and 8.
Long-short is reported only (OP10).

### Costs (OP11)

| Tier | Per side | Role |
| --- | --- | --- |
| Primary | 1 bp | Decides |
| Stress | 2 bps | Mean must stay above zero (retiring condition 1) |
| Half | 0.5 bp | Reported only. A pass only at 0.5 bp is not a pass. |
| High | 5 bps | Reported only. |

- **Fee level.** Commission is zero. The SEC fee on sales ranged from about $5 to $28
  per million over 2016–2025 (a reported cut to zero in 2025 is unverified), about
  0.3–0.4 bp on a $1,600 sale after rounding up to whole cents. The FINRA trading
  activity fee rounds up per trade and can reach 0.1–0.2 bp on low-priced orders.
  About 0.2–0.3 bp per side on average. Odd lots do take part in the NYSE and Nasdaq
  auctions.
- **1 bp** adds a margin and matches the weak-close contract. **This is the crux:**
  every night pays two sides on the whole book, 2 bps a night at 1 bp.
- **What no tier covers:** the real risk is that the fill is not the printed auction
  price (routing, cut-offs, halt crosses). No cost figure represents that.

### The single primary pass criterion

**The bootstrap lower bound of the mean nightly difference d_t (book net of 1 bp per
side, minus the equal-weighted pool) is above zero.**

### Retiring conditions (OP13)

All must hold. Each can only stop a pass, never create one.

1. **Stress cost.** Mean d_t at 2 bps per side above zero.
2. **Cash.** Mean R_t at 1 bp per side above zero. Given condition 1 this binds only
   if the pool's overnight mean is below about −2 bps a night; it rarely will.
3. **Years.** K = the number of calendar years in the scoring window with at least 200
   scored nights (2016 is expected to have about 230). Mean d_t above zero in at least
   ceil(0.6 × K) of those K years. Years with fewer scored nights are ignored here.
4. **Recent years.** Mean d_t above zero over entry dates 2021–2025.
5. **Matched control: bootstrap lower bound above zero** (review finding 7). Each
   position is compared with pool names outside the top group in the same cell of
   three terciles (breakpoints over the whole pool, top group included):
   - trailing intraday return: mean of (official close ÷ official open − 1) over
     sessions t−20 to t−1, at least 15 valid;
   - trailing beta: slope of 250 daily total returns (`closeadj`) ending t−1 on the
     same days' equal-weighted mean of the day's top-500 universe, at least 120 valid;
   - trailing overnight volatility: standard deviation of the signal's valid nights.
   - **Terciles:** breakpoints are the 1/3 and 2/3 quantiles (linear) of the variable
     over the pool names that have it. A value at or below the lower breakpoint is
     tercile 1; at or below the upper, tercile 2; above, tercile 3. A value exactly on
     a breakpoint goes to the lower tercile.
   - A cell with fewer than 5 comparison names, or a position missing beta or
     volatility, uses its intraday tercile alone. If that has no comparison names, or
     the position lacks intraday data, it uses EW_t. Counted.
   - Comparison names follow the pool's rules (no close: 0; same fallback exits).
   - M_t = Σ w × (matched average). The statistic is R_t − M_t at 1 bp per side.
     Same bootstrap. The lower bound must be above zero.
6. **Event nights neutralized.** Mean d_t above zero when, on every outcome night that
   is an earnings night (8-K Item 2.02 accepted from 15:50 on t through 16:00 on t+1)
   or has a classified split or dividend at t+1, the position's gross return is
   replaced by EW_t. The position still pays its cost.
7. **Outliers.** Drop the ceil(0.01 n) nights with the largest d_t at 1 bp per side;
   the mean of the rest at 1 bp is above zero.
8. **Top beats bottom, gross** (review finding 7). The bottom tenth (the floor(N/10)
   lowest signals), with the same sizing and fill rules, gives B_t. Mean of (gross R_t
   − gross B_t) above zero. The bottom tenth carries the same volatility and attention
   loading, so this isolates persistence. It needs no short sale.

9. **Causal identity acceptance** (revision 5). Recompute everything with causal
   acceptance (see "Later data in span acceptance"); mean d_t at 1 bp per side above
   zero.

**Retire:** support adequate, the claim made, and the primary or any retiring
condition fails. Nothing is re-tuned. What closes is the scope in OP20.

### Before the claim: what may be computed (review finding 13)

The acquisition holds opening and closing prints, which are prices. Before the claim:
- **Allowed:** checks that compare one price level with one level from the same
  session: span identity, IR3, the range screen, Q/M and Q/T equality, the
  sizing-price level against the target, and (revision 12) the multiple-print guard
  (within one session and code), the tuple-equality collision (across securities on one
  session) and the sample's cross-check (between two answers for one session). Also allowed: the universe ranking (median
  of each row's `close × volume`), and the corporate-event **classification**, which
  uses only each row's adjustment factors (U/S and A/S) and outputs a class and a
  snapped split ratio; the dividend amount is not output before the claim. Each
  outputs booleans, classes or counts only.
- **After the claim only:** the decision band (it compares the open of t with the
  close of t−1).
- **Forbidden:** any quantity that combines prices from two different timestamps:
  night returns, intraday returns, the signal, selection, betas, any d_t.
- **How the tool enforces it:**
  - Pre-claim stages receive prints only through those named check functions.
  - A test perturbs prices by a strictly increasing function of (session, exchange
    code, timestamp, price) only, **never of the security**, so equal prints stay equal
    and different prints stay different, keeping each inside its range and identity
    tolerance, and asserts no pre-claim output other than those checks' counts changes.
  - The pre-registration sample stage is a pre-claim stage under all of these rules,
    with the same output flags.
  - The audit and preflight write `returns_computed: false` and
    `cross_timestamp_price_functions: false`.
- The probe and count records must say whether raw responses were kept, and that no
  return was formed from them.

### Support: before and after the claim (OP18)

**Before the claim** (dates, print presence, the universe ranking, and the level
checks above). A failure blocks without consuming the budget.

| Pre-claim threshold | Value |
| --- | --- |
| Entry sessions (early closes excluded) whose candidate count N₀ is at least 300 | at least 2,200 |
| Years with at least 200 such sessions | at least ceil(0.9 × W) of the W calendar years in the scoring window (W = 10 for 2016–2025) |
| Median N₀ per entry session | at least 450 |
| Universe name-sessions with both official prints, each year | at least 97% |
| Universe names without an official close on the entry session | at most 1% |
| Universe names without an official open on the next session | at most 1% |
| Universe names with no later print on or before 2025-12-31 | at most 0.2% |
| Missing-print share, later-delisted versus still-listed names (absolute difference, pooled over all years; also published by year) | at most 2 percentage points |
| Name-sessions in unaccepted identity spans (share of universe name-sessions) | at most 1% overall and 2% in any year; published by year and delisting status |
| Name-sessions whose status differs between whole-span and causal acceptance | published by year |
| Untraced misses (closed list below) | 0 |
| `related_tickers_not_tried` misses (revision 13) | 0 |
| Stray listing-exchange sessions | at most 0.1% |
| Sessions removed by the multiple-print guard (more than one O, or 6, on one code at different prices) | at most 1%, by year |
| Phase-1 ranges whose last file session has no plain O or 6 print | at most 5% |
| Q/M and Q/T equality, by year | at least 99% each (blocks otherwise) |
| Bad-print screen violations | at most 0.1% (only whether it blocked is published) |
| Unclassifiable corporate events | counted by year; at most 0.5% of universe name-nights |
| Excluded by later attributes (defined below) | published by year; the audit blocks if above 2% of universe name-sessions in any year |
| Universe securities with no CIK in the master | at most 0.5% of universe name-sessions |
| CIKs whose EDGAR fetch failed | 0 |
| Universe CIKs neither parsed nor listed as failed (`cik_not_attempted`) | 0 |
| Day-file rows treated as missing whose security is a universe member on that row's session, as a share of universe name-sessions (revision 7) | at most 0.1% in every year; count private, pass/fail public |
| Input readings IR1–IR10 (IR11 replaced by OP23 and the Q/T check) | each recorded and passed |

**Excluded by later attributes (revision 4).** Counted narrowly: securities whose
master **category** is in the universe's categories but whose master **exchange**
(last recorded) is outside NYSE, NASDAQ and NYSEMKT (for example OTC, NYSEARCA, BATS
or blank), and which on some session t would have entered the top 500 if added to
the ranking, with `closeunadj` of t−1 at least $5 and at least 63 rows before t. Each
such name-session counts. These are mostly companies that later failed or left the
exchanges: the survivorship the master's last-recorded attributes create. ADRs and
other permanent categories are not counted, because they were never eligible. The 2%
cap: if such names differed from the pool by as much as 25 bps a night, 2% of the
pool would move its mean by at most 0.5 bp, a quarter of the smallest detectable
effect. Above 2% the bias could matter, so the audit blocks.

**After the claim, before any d_t is formed** (review finding 11). The tool computes
the signal and the selection, then writes the inconclusive verdict from counts alone:
- fewer than 2,200 scored nights; or
- more than 1% of filled positions needing a fallback exit (filled as defined under
  "Control and statistic"; numerator: filled positions whose exit is a fallback).
These need only print presence, corporate-event classes and the next session with a
close, so they are computed before any return.
Only if neither holds does it form any return. An inconclusive result consumes the
budget. Recommended (OWNER, OP21): it also closes the idea, with no new budget.

### Clarifications (revision 6)

1. The top group is "floor(N / 10), N = pool size", in the field and in the pinned
   values alike.
2. Before the claim the decision band cannot be applied (it compares two times). The
   support audit counts the signal's latest night on presence and classes alone, so
   pre-claim N₀ is an upper bound. Band counts are formed after the claim only.
3. Audit coverage and the trade-share gates (no close, no next open, no later print)
   are counted on presence **before** the screens. The screens are gated on their own.
4. A name-session's acceptance status is the chosen lookup step (1, or 2.k with its
   related ticker; revision 10), none, or collision. "Status differs" means whole-span and causal
   acceptance give different statuses.
5. In the inconclusive rule, a filled position with no later print counts as a
   fallback exit.
6. A scored night counts only the top group's filled positions.
7. If no year has 200 scored nights (K = 0), retiring condition 3 fails.
8. A name whose tried steps are partly rejected and partly empty gets
   `no_prints_any_step` (causes 1 and 2 each need every tried step).
9. A session on which a symbol was never requested counts as a session without prints:
   it ends a run, for whole-span spans and causal acceptance alike. With per-security
   ranges (revision 10) this arises only outside a security's file life and for step 2
   not tried.
10. A universe CIK neither parsed nor listed as a failed fetch is its own blocking
    reason (`cik_not_attempted`).
11. The earnings windows of nights k and k+1 overlap from 10 minutes before the
    scheduled close of k to 16:00 on k; a filing then marks both nights. Intended: such
    a release can move both the close of k and the next open, and marking both only
    removes nights, which is conservative.

### Reported only (decides nothing)

- Long-short (top minus bottom tenth), at 1 bp per side, no borrow cost; the bottom
  tenth alone; all ten tenths.
- The top group's next-day intraday return (the "tug of war").
- The book restricted to names with no earnings night in their 20-night window.
- Overlap with retired five-session reversal: the share of top-group names in the
  bottom tenth of the pool by 5-session close-to-close return.
- Frictionless equal weights; cost tiers 0.5 and 5 bps; mean Σw; a regression of d_t
  on EW_t.
- The −30% stress for exits with no later print.
- Splits by year, night length, listing exchange, and earnings or ex-dividend nights.
- Counts: unfilled entries, fallback exits, excluded high-priced names, late opens,
  excluded corporate-event nights.

## Input readings that gate registration

Facts about the data files, not rule values. Results are recorded as counts and
pass/fail only. **Nothing about the licensed file's quality goes into this
repository**: IR3 and IR7 are recorded only as "checked; result kept outside the
repository".

**Pre-registration sample (revisions 11–12; OWNER, OP29).** The full acquisition
happens only **after** registration, so no full price history is on disk when the
contract is frozen. Before registration, the tool checks the rules on a seeded sample.
It is a **feasibility gate**; the exact coverage gate is the pre-claim support audit on
the full acquisition.
- **Draw:** 200 covered securities, seed 20261210: 100 that the master marks as later
  delisted and 100 others, each stratum taken in ascending SHA-256 of the UTF-8 string
  `20261210|sample|` followed by the security id (all of a stratum if it has fewer than
  100). The delisted half is over-weighted, which biases coverage low (conservative).
- **Isolation (revision 12):** the stage writes only inside its own directory and
  refuses to start if that directory exists. Its journal is separate from the full
  acquisition's. Every file it creates is listed in its manifest. It runs under the
  pre-claim rules above, with the same output flags.
- **Acquisition:** the same rules as the full acquisition, applied to the sample only,
  with its own ceiling of **3,000 calls**, cumulative over attempts. The calibration
  after 100 phase-1 securities, the before-phase-2 projection and a before-cross-check
  projection (calls so far + cross-check name-sessions × (1 + the security's related
  tickers), an upper bound) all use this ceiling; **cross-check calls count toward it**.
- **Re-count:** at least **200 name-sessions a year**, 2016–2025, at most 2 per session,
  seed 20261210, from sessions on which a sample security is a universe member, counted
  under the final rules with the closed miss-cause list.
- **Cross-check (revision 12):** 100 of those name-sessions a year (at most 2 per
  session), seed 20261210.
  - **Target:** for that session, the raw answer of the range request of the symbol
    whose accepted span supplies the session; if none does, the raw answer of the
    phase-1 (master-ticker) range request, whatever its acceptance.
  - **Per-session requests:** `start` = `end` = the session and `asof` = the session
    date, first for the target's symbol, then, if the answer differs, each related
    ticker in order. A symbol journaled as rejected for that security in any phase is
    never sent (counted as "not sent: rejected").
  - **Identical** if the set of plain O and 6 print tuples (code, timestamp, condition,
    size, equal price) of some per-session answer equals the target's; both empty counts
    as identical and is counted separately. **Not comparable** if the target's symbol was
    rejected (counted; nothing sent).
  - **Bounds (revision 17):** each per-session request uses the same New York-midnight
    bounds, so both answers hold the whole New York day and are compared on every plain O
    and 6 tuple, with no time cut (the 19:00 cut of revisions 15–16 is removed).
  - **Published:** identical through the target's own symbol, identical through another
    symbol, both empty, mismatches by kind (a print in one answer only; the same print
    with a different field), not comparable.
  - **What it tests:** request mechanics (a range against per-session requests, a late
    `asof` against the session's own), **not identity**. A fallback answer would match its
    own per-session request; identity rests on the file-close comparison alone.
- **Edge probe (revision 21; OWNER, OP34): included.** The owner chose option A on
  2026-12-11. The contract's status string is exactly: "included: the owner chose option
  A of OP34 on 2026-12-11".
  - **Question:** is any plain O or 6 reachable only through a date-only start edge, so
    that the adopted bounds, and every within-format check, would miss it?
  - **Selection:** from the cross-check's name-sessions, those whose session D is
    followed by an exchange session D+1 on the next calendar day; for each year
    2016–2025, 5 with D in winter (New York offset `-05:00`) and 5 in summer (`-04:00`),
    in ascending SHA-256 of `20261210|edge_probe|` + year + `|` + security id + `|` + D
    (all eligible if fewer than 5); about 100 in all.
  - **Request:** one date-only request, start = end = D+1, for the cross-check target's
    symbol with the target range request's `asof`. **Its bounds** include from 19:00 New
    York on D (20:00 in summer) to 18:59:59 New York on D+1 (19:59:59 in summer); the row
    dated D is the edge row.
  - **Record:** for every print in the edge row, condition, code, exact timestamp, size,
    and a same-session flag for an identical tuple in D's range answer; no price.
  - **Empty edge:** no row dated D, or one with no prints, counts as nothing hidden and
    is counted separately.
  - **Diagnostic only:** exempt from the out-of-range refusal; never enters data, the
    cache, presence, spans, collisions or acceptance; pages deleted with the sample's.
  - **Outcomes, fixed now:** no edge row holds a plain O or 6 absent from D's range
    answer: recorded, the limitation stands. Any such print: the new mark `edge_probe`
    fails and the design is reopened before registration.
  - **Cost:** about 100 calls, in the sample ledger and its 3,000 ceiling (the
    before-cross-check projection adds them); the sample estimate becomes about
    1,400–2,000 calls.
  - **Alternative (no probe):** the limitation is published with the open side named as
    unchecked: nothing compares the official open with an independent source, and
    nothing tests whether the date-only start-edge path carries plain prints.
- **Must show:** IR1 at least 99%; IR4 at least 97% in every year with untraced = 0
  (misses cluster by security, so this is conservative); IR6 gap at most 2 points,
  **pooled over all years** (per year it would be close to a coin flip at this size); the
  cross-check identical in at least 99% of comparable name-sessions pooled, with **at
  most 2 mismatches in any year** (at 100 a year a single benign difference, such as a
  late correction, does not block); the last-session check failing in at most 5% of
  sample ranges; a projected full acquisition within the 8,000 ceiling; the
  late-print gates, including sessions without any data at 0 (revision 21); and, if
  OP34 includes it, `edge_probe`.
- **Afterwards (revision 12):** once the counts are written, every file the stage
  created that holds a print or a value derived from one (pages, parsed intermediates,
  the journal, cross-check answers, any log that holds one) is deleted; the manifest keeps
  each deleted file's SHA-256 (of the raw page bytes for pages) and the counts. The full
  acquisition uses its own directory and journal and fetches everything again.
  - **Every attempt** refuses to start if the sample directory still holds a
    print-bearing file, or if any entry of its own journal (page, rejected or empty) was
    written before the registration time or carries another acquisition's id (bound to
    the registered contract hash).
  - **The first attempt only**, while its journal is empty, also refuses if its directory
    holds any file whose SHA-256 is in the sample manifest. Later attempts skip that
    check, because a re-fetched page may legitimately equal a sample page (revision 13).
  - Each journal entry is a metadata record (acquisition id, attempt, write time, hash
    of the wire parameters, and for a page the SHA-256 of its raw bytes); the raw
    response bytes are stored unchanged in a file referenced by that hash.
- **Attempts (revision 14):**
  - Before an attempt's first call, the tool records {attempt id, sample directory,
    contract binding, start time} in `sample_attempts.jsonl` in the ledger directory.
    Each attempt writes its own manifest, named by its attempt id; none is overwritten.
  - `acquire-sample` and the full acquisition refuse while any recorded attempt has no
    deletion record or its directory holds anything but its manifest.
  - A killed attempt is cleaned by a deletion-only command that sends no network
    request: it deletes everything in that directory but the manifest, records each
    SHA-256 and the deletion, and marks the attempt incomplete. Its counts decide
    nothing; its calls stay in the ledger.
  - Under one contract revision, the first attempt that writes all its counts is final;
    another `acquire-sample` under that revision is refused, and after registration
    `acquire-sample` is always refused.
  - **Binding to registration:** the full acquisition requires the final attempt's
    manifest with every mark passed. At registration that manifest's SHA-256 is written
    into the contract (`result_manifest_sha256`), so it is part of the registered hash;
    the full acquisition refuses if it is missing, differs or records a failed mark.
    Registration alone is not enough: the binding makes the feasibility gate a
    precondition that can be checked afterwards.
- **Stability count (revision 12):** after registration, for each full-acquisition
  request identical to a sample request, the SHA-256 of the re-fetched page's raw bytes
  is compared with the recorded one; the number of mismatches is published and decides
  nothing.
- **After registration:** the full acquisition's coverage is gated by the pre-claim
  support audit. A failure there blocks before the claim, costs no budget, and leads to
  withdrawal and re-registration.

**Miss causes (closed list, revision 12).** A universe name-session without an official
open (or close) gets exactly one cause, tested in this order:
1. `symbol_rejected`: every tried step's symbol was rejected (HTTP 400);
2. `absent_from_response`: every tried step returned an empty answer (HTTP 200, no
   prints over its range);
3. `no_prints_any_step`: every tried step returned no plain O or 6 print that session
   (includes a mix of rejected and empty steps);
4. `conflicting_prints_on_code`: every tried step that returned plain prints that
   session had them removed by the multiple-print guard;
5. `collision`: every tried step that returned plain prints that session had them
   removed by the guard or a tuple collision, at least one by a collision;
6. `related_tickers_not_tried`: the session is uncovered, lies inside a rejected span,
   the security has related tickers, and none was requested over it (expected 0 under
   the trigger; **gated at 0** in the support audit and the sample, revision 13);
7. `no_accepted_identity_span`: some step returned prints, but no accepted span covers
   the session;
8. `no_listing_exchange`: before the security's first confirmation;
9. `no_print_from_listing_exchange`: verified, not assumed: the accepted step's prints
   that session hold no plain O (or 6) on any code of the listing exchange;
10. `bad_print`: removed by the non-positive or range screen (**private**);
11. `no_file_row_for_screen` (**private**);
12. `untraced`: anything else.

**Gate: untraced = 0.** Every other cause is a mechanical test, so an untraced miss
can only be a bug (a dropped print, a bad merge). Blocking on one costs nothing before
the claim.

**What is public and what is private.**
- **Public** (`recount_coverage.json` and the public support-audit file): coverage by
  year, counted on presence **before** the screens; misses by causes 1–9 and 12;
  unaccepted-span counts; the whole-span-versus-causal count; delisted-versus-listed
  gap; strays; conflicting prices; Q/M and Q/T equality; later-attributes and no-CIK
  counts; and a pass/fail flag for every private gate.
- **Private** (written outside the repository): causes 10 and 11; range-screen counts;
  identity agreement figures; timeline-versus-master disagreements; IR3 and IR7
  details.

| Reading | Question | Gate |
| --- | --- | --- |
| IR1 | Do the timeline and code rules give exactly one open and one close on the listing exchange? NYSE American's code? | At least 99%, over sampled name-sessions whose prints come from an identity-accepted step (identity failures are measured by IR4 and the unaccepted-span gate). NYSE American: among sampled securities with master exchange NYSEMKT, at least one session with an A-coded plain print; one with plain prints but none coded A fails IR1; none in the sample is recorded "not confirmable" and does not fail (revision 14) |
| IR2 | Q/M equal to O/6 on the chosen code, where both exist | At least 99% by year (count found 561 of 561 opens, 562 of 562 closes) |
| IR3 | Official close against the file's `closeunadj` | Threshold: at least 99% of sampled name-sessions within max(1 cent, 2 bps), every difference above 0.25% traced. Recorded only as "checked; result kept outside the repository" |
| IR4 | Coverage by year on the re-count | At least 97% every year, every miss traced; a failing year changes the contract before registration (cut from the start only) |
| IR5 | Print timing | Recorded; opens after 15:30 count as missing for the signal. The 3 closes stamped before the regular close in the count are traced against the early-close calendar |
| IR6 | Coverage in later-delisted versus still-listed names | Gap at most 2 percentage points |
| IR7 | Corporate events: the file's price step δ; the dividend-factor convention on a sample of known events from a free source; false events on sampled no-event nights; whether spin-offs are encoded as distributions | δ recorded; at least 95% match; **0 false events**; spin-offs encoded in at least 95% of sampled cases, else registration stops for an owner ruling. Recorded only as "checked; result kept outside the repository" |
| IR8 | Early closes carry a listing-exchange 6 print | Recorded |
| IR9 | Item 2.02 coverage: every universe security's CIK fetched from sec.gov over the window | Every fetch succeeded; no-CIK securities at most 0.5% of universe name-sessions. Until the extension is done the audit refuses |
| IR10 | Acquisition load | Full acquisition about 2,100–3,300 calls, ceiling 8,000; pre-registration sample about 1,300–1,900, ceiling 3,000 (revision 12; arithmetic in the contract) |
| IR11 | Q and T on NASDAQ-timeline names | Replaced by the OWNER ruling OP23 and the pre-claim Q/T equality check (at least 99% by year) |

**Pinned values (revision 5).** The tool refuses a contract in which any of these
differs: `max_trials` 1; the re-count's 200 name-sessions a year, at most 2 names per
session and seed 20261210; costs 1 bp (decides) and 2 bps (stress); the reported cost
tiers 0.5 and 5 bps; the book notional $80,000 and the target $80,000 / floor(N₀/10);
the bootstrap's 21-night blocks, 10,000 replicates, seed 20261209 and 0.0125 quantile;
the 20-night lookback, 15 valid nights, top group "floor(N / 10), N = pool size" and 500-name universe.

**How a reading passes.** Each reading's `result` passes only as the string `"passed"`
or an object with `"passed": true`. Anything else, including empty, fails. IR3 and IR7
are written as `{"passed": true, "recorded_as": "checked; result kept outside the
repository"}`: the flag says only that the pre-set threshold was met.

## Power (assumption, not measurement)

- **Nights:** about 2,450–2,470 scored nights.
- **Assumption:** the standard deviation of d_t is about **30 bps**. A judgment, **not
  measured from any price data**.
- **Standard error:** about 0.6 bps. **Smallest reliably detectable net mean**
  (one-sided 1.25% bound, 80% power): about **1.9 bps a night**; about 2.4 bps with a
  1.3 inflation for slow-moving tilts; about 3.1 bps at 50 bps of standard deviation.
- **Gross needed:** about 4 bps a night above the pool. Retiring condition 1 alone needs
  a gross mean above 4 bps.
- Retiring condition 5 is now a second lower bound. If the matched difference is close
  to d_t, it costs a few points of power; if tilts explain part of d_t, it binds.
- **Against the literature:** the long side was about 6.7 bps over the market with the
  9:30–10:00 price, perhaps 4–5 with the opening quote (an assumption), in 1993–2013,
  in broader and smaller stocks. Leaving out earnings nights may lower it further.

## What a result would and would not mean

- **A pass** says: in 2016–2025, buying the top tenth of past overnight winners
  (earnings nights left out) among the 500 most liquid US stocks at the listing
  exchange's closing auction and selling at its next opening auction beat the
  equal-weighted pool, net of 1 bp per side, by a margin the bootstrap separates from
  zero; it beat stocks of similar beta, volatility and recent daytime return; and it
  beat the bottom tenth.
- **A pass does not say** that the broker's orders fill at those prints (paper cannot
  test this), anything about capacity above about $80,000 or about 2026, or that real
  money is justified. **What a pass permits is OP19:** planning only, at most a forward
  record of prints with no orders.
- **A fail** rules out a net effect above roughly 2–2.5 bps a night in these stocks in
  2016–2025. It cannot rule out a smaller one, which these costs would eat anyway.

## Overlap and multiple testing

- `earnings_announcement_trial_20261207` (retired): the same 500-name universe rule
  and daily file, market-on-close entries; it covered the pre-release run-up. This
  draft leaves earnings nights out of its signal to avoid post-release drift.
- `weak_close_trial_20261120` (retired): closing-auction entries in SPY and QQQ. Its
  result table has no overnight decomposition.
- `swing_reversal_trial_20261115` (retired): five-session reversal in 300 stocks. The
  overlap through the "tug of war" is reported.
- `opening_range_trial_20261118` read one-minute bars of about 1,160 single stocks for
  2016–2025, including bars at the open and close. No overnight figure was reported.
- **Count, settled from `config/research_reset.json`:** the weak-close contract counted
  twelve hypotheses; one was scored since (`earnings_announcement_trial_20261207`;
  its withdrawn 2026-12-06 registration consumed nothing). This is the **fourteenth**.
  At the 1.25% bound, the chance of at least one false pass in fourteen independent
  tries is about 16%.

## Data sources and cost

- **Broker historical-auctions endpoint** (SIP feed; several symbols and a date range
  per request; history allowed when the query ends at least 15 minutes in the past).
  Rate limit shared with the running bot, so acquisition runs outside market hours.
- **Licensed daily price file** (already held), from 2014-10-01 to 2025-12-31:
  ranking, corporate events, beta, identity and range checks. Nothing from it is
  published.
- **SEC EDGAR** 8-K Item 2.02 acceptance times (free).
- **Load (IR10):** full acquisition about 2,100–3,300 calls (ceiling 8,000); sample
  about 1,300–1,900 (ceiling 3,000). **No paid data** (OP22).

## Known weaknesses

- **Paper trading cannot confirm the fills.** The paper account fills `opg` and `cls`
  orders at the quote.
- **Broker mechanics are from documentation, not tested:** `opg` rejected 09:28–19:00,
  `cls` rejected 15:50–19:00; routing to the primary auction; whole shares only;
  unfilled orders cancelled; an order just before 15:50 might miss the exchange's own
  cut-off; whether a Nasdaq market-on-open order joins a halt cross is unverified.
- **Why the exact listing-exchange rule matters.** Other venues' prints differed in
  price from the chosen print on 88 of 190 opens and 74 of 177 closes in the count. A
  looser rule would price fills no auction order received.
- **Identity spans** can pass a wrong-company stretch of up to 2% of a span.
- **Two stated uses of later data:** identity spans (to the end of the calendar year;
  bounded at 1%/2% and checked by retiring condition 9) and the listing timeline (up
  to 9 sessions ahead). Both reconstruct public facts.
- **Corporate events** depend on the file's adjustments; unclassifiable nights are
  excluded and counted. A spin-off the file does not encode would show as a fake loss
  (IR7).
- **Earnings dates.** An Item 2.02 8-K can be filed up to four business days late, so
  some earnings nights stay in the signal and outcome.
- **Survivorship** through the master's last recorded attributes, bounded by the
  "excluded by later attributes" count.
- **Later metadata** (master attributes, current symbol map) is used.
- **Beta, volatility and attention tilts** are handled by retiring conditions 5 and 8,
  not removed.
- **Fallback exits** mix in daytime returns; capped.
- **Capacity** above about $80,000 is not tested. **Taxes** are ignored.
- **Account type** (margin-type, to avoid settlement violations) is unverified.

## Coverage probe (to be filled by the coordinator)

Filled by the coordinator on 2026-12-09. Counts, condition codes, exchange codes
and pass/fail flags only. No price, price change or return was kept or looked at.

**Sample.** 300 name-sessions: 10 random sessions in each year 2016–2025 (seed
20261209), and on each session one random domestic common stock (price at least $5)
from each of three dollar-volume rank bands that day: 1–100, 101–500, 501–1,000.

**Method.** The broker's historical-auctions endpoint (several symbols and a date
range per request, SIP feed, `asof` the session date). For 100 of the 300, the raw
trade records after 09:30 and after 16:00 were also read to look for the Q and M
messages.

| Reading | Result |
| --- | --- |
| IR1 official message | **Does not hold as drafted.** No Q or M message was found in any sampled session of 2016–2020 (0 of 150); 20 of 30 in 2021; 118 of 120 in 2022–2025. The plain opening (O) and closing (6) prints exist in every year. For NYSE-listed names the listing exchange's print carries exchange code N throughout. For NASDAQ-listed names it carries code T in 2016–2020 and code Q from 2021–2022 on. Other exchanges also print their own opens and closes for the same name (codes P and T), mostly from 2021. |
| IR2 Q vs O, M vs 6 | Where the listing exchange showed both a plain and an official print, the two had the same price in 131 of 131 opens and 131 of 131 closes (all 2021–2025). |
| IR3 close vs daily file | Checked. The result is kept outside this repository under the data licence. |
| IR4 coverage by year | Both an opening and a closing auction print found: 286 of 300. By year 2016–2025: 28, 28, 29, 28, 28, 28, 29, 29, 29, 30 of 30. **Not resolved against the 97% gate:** 30 a year cannot separate 93% from 97%, and the 14 misses were not traced (ticker renames are the likely cause). |
| IR5 print timing | Not read. |
| IR6 delisted vs listed coverage | Partly read. Six sampled names carry a digit suffix in the daily file's master that the broker rejects; with the suffix removed and `asof` the session date, all six returned prints. A full mapping rule is still needed. |
| IR7 corporate-action convention | Not read. |
| IR8 early closes | Not read. |
| IR9 Item 2.02 coverage | Not read. |
| IR10 acquisition load | The auctions endpoint returns both prints per name-session, so trade records and the daily-bar shortcut are not needed. The page size limit was not measured; the expected load is hundreds to a few thousand requests. |

**What this changes in the draft (applied in revision 2: the owner approved option
(a); see "Prices used" and "Symbol mapping").**

- The price rule cannot be "Q and M messages": they do not exist before 2021. The
  candidates are (a) the listing exchange's plain opening and closing prints for
  the whole window, with Q and M as a cross-check where they exist, or (b) a window
  that starts in 2022 and uses Q and M only, which roughly halves the nights.
- The rule must name the listing exchange's code by era for NASDAQ-listed names.
- On 13 of 286 sampled sessions the plain opening prints from different exchanges
  carried different prices, so "the listing exchange's print" must be exact.
- The symbol mapping for renamed and delisted names must be written down and
  re-counted on a larger sample before IR4 can pass.

Probe record: 2026-12-09, 04:37–04:50 UTC, outside market hours; 430 requests in
three runs (12, 300 and 118); no failed request other than six rejected symbols,
which were retried one by one. Scripts `probe.py` (sha256 `395956c13799262109107f7184bd3a94a40bb452ff40fd10d416b8a5aea3fe01`) and
`probe2.py` (sha256 `8b5a2b1cdc03f0e787d982d721fadeb159dd44f99f6587d7f247fd95984324e9`), sample and count files are kept read-only
outside every checkout with a `SHA256SUMS` manifest.

### Larger count (2026-12-09)

Counts, codes, time buckets and flags only. No price, price change or return was kept
or looked at. Comparisons with the licensed daily file were made and are kept outside
this repository.

- **Sample.** 1,300 name-sessions: in each year 2016–2025, 25 random sessions plus the
  day-after-Thanksgiving early close; on each, 5 random names from revision 2's pool
  (by the master's last recorded exchange). Seed 20261210. Historical-auctions
  endpoint, one multi-symbol request per session, `asof` the session date, suffix
  stripped. 372 requests, no errors.
- **Coverage under revision 2's rule:** 1,198 of 1,300 (92.2%). By year 2016–2025:
  110, 118, 115, 117, 121, 122, 118, 122, 127, 128 of 130. **Fails the 97% gate in
  every year before 2024.** Master says delisted: 126 of 139 found; not delisted: 1,072
  of 1,161. Early closes: 46 of 50. All 13 digit-suffix names found after stripping.
- **All 102 misses traced to two causes:**
  1. Symbol mapping (55): the master's latest ticker with `asof` misses renamed
     companies. 42 were found with no `asof`; all 55 under one of the master's related
     tickers with `asof`.
  2. Listing-exchange switchers (47): 34 listed on NYSE then (printed under N only),
     master says NASDAQ; 9 listed on NASDAQ then (T or Q), master says NYSE; 4 listed
     on NYSE American then (A), master says NYSE.
- **Codes by era:** NYSE names N in every year. NASDAQ names: T in 2016–2020 (193 of
  193); 2021: Q 38, T 19; 2022–2025: Q 192, T 5 (opens) and Q 184, T 13 (closes).
- **Q against T** where both printed: equal in 103 of 103 opens and 96 of 96 closes.
- **Q/M against plain prints:** equal in 561 of 561 opens and 562 of 562 closes
  (2021–2025); none earlier.
- **More than one plain print from the chosen code:** opens 0 of 1,198; closes 3 of
  1,198 (all three at different prices).
- **Another venue also printed:** 190 opens (88 at a different price from the chosen
  print); 177 closes (74 at a different price).
- **Timing:** opens by 09:31 in 1,141, 09:31–09:45 in 57, none later. Closes within 5
  minutes of the close in 1,188, later in 7, before the regular close time in 3
  (probably early closes other than the day after Thanksgiving; not traced).
- **Early closes:** 46 of 50 found, conditions O and 6, closes within 5 minutes of
  13:00.
- No trade condition other than O, Q, 6 and M appeared in the endpoint's output.
- **Page size:** the 10,000 limit counts prints, not name-sessions; expected load
  roughly 2,000–3,000 requests for the whole window.
- **What this changed:** the listing-exchange timeline (A′) and span identity (B′)
  replace the coordinator's per-session proposals A and B. **IR4 must be re-counted
  under the final rules on at least 200 name-sessions a year before registration**; the
  tool does this as a counts-only stage.
- **Still to be stated by the coordinator:** whether raw responses of the probe and
  the count were kept, and that no return was formed from them.

### Broker `asof` test (2026-12-09, about 23:50 UTC)

Thirty calls to the historical-auctions endpoint, outside market hours; counts, dates,
keys and error kinds only, no price kept. Test names were public examples, not taken
from the licensed file.
- A later ticker resolves back through a rename (all 10 sessions, with `asof`
  2025-12-31 and without `asof`).
- An old ticker with a late `asof` over a post-rename range answers empty (HTTP 200);
  with an earlier `asof` it answers. Requests without `asof` behave unclearly.
- A reused ticker returns prints for both owners whatever the `asof` and range.
- A delisted name returns with `asof` its last day.
- Three symbols with one `asof` in one request work.
- A page holds about 1,100–1,650 name-sessions whatever the `limit`.
- Five rejected symbols were rejected under every `asof` tried (15 of 15).

**Second round (2026-12-10, about 05:50 UTC; the review's tests).** Sixteen calls,
every one with an explicit `asof`; counts, dates, keys, exchange codes and equality flags
only, no price kept.
- An old ticker with a late `asof` over a pre-rename range returned all 10 sessions, as
  with an early `asof` (finding 8). The earlier empty answer was over a post-rename range.
- A renamed ticker over a period when a different listed product used it returned the
  `asof` owner only: codes Q and T, at most one plain O and one plain 6 per code per
  session, none on the other product's code (finding 9).
- One range spanning two owners of a reused ticker, with the first owner's `asof`,
  returned only the first owner's sessions (finding 10).
- A date-only end date is inclusive; an end of 2025-12-31 includes that session
  (finding 11). Qualified by the third round: the end date's row is returned, but
  without its prints stamped from 19:00 (winter) or 20:00 (summer) New York on.
- A range request with last-session `asof` and per-session requests with `asof` = the
  session date gave identical prints on 8 of 8 sessions (finding 12).
- All 46 calls fit an undocumented model: resolve (symbol, `asof`) to a security, and fall
  back to the literal symbol when that security has no print in the range. Not relied on.

**Pre-registration sample, attempt 1 (revision 14, 2026-12-10).** Counts only.
- Phase 1 completed for all 200 securities: 318 calls, 367,076 name-sessions (the
  calibration had projected 317).
- Before phase 2: 143 triggered (security, year) pairs across 43 securities, at most 343
  phase-2 requests, projected 661 of 3,000.
- The third phase-2 call refused: the response held a row dated one file session before
  the request's start, a case revision 14 did not cover (revision 15 adds the rule).
- The tool deleted 335 files and recorded the attempt incomplete, not final. Ledger under
  revision 14: 321 calls. Nothing was read beyond counts and request bookkeeping.
- **Same contract (revision 16):** for the sample's ceiling, its final attempt and its
  retry rule, "the same contract" means the same **acquisition binding** (the hash of
  the rule values that decide the request set, as the tool computes it). A revision that
  changes only wording keeps the binding, its count and its final attempt.
- **Budget:** the 3,000-call ceiling counts calls under one binding. Revision 14's 321
  calls stay under its binding and do not carry into a new binding's 3,000, but **total
  sample calls across all bindings are capped at 6,000, the 321 included** (pinned;
  OWNER, OP30).
- **Final attempt and retry:** under one binding the first attempt that writes all its
  counts is final. Revision 14's binding had none (attempt 1 was incomplete). After a
  final attempt with a failed mark, a new sample is allowed only under a revision whose
  binding changes a rule bearing on that mark, with the failed mark and the rule named in
  the revision log. An incomplete attempt needs no such reason.
  - **Structured field (revision 20):** that revision-log entry carries
    `failed_marks_addressed`, a list of mark names from `must_show_names` (`IR1`, `IR4`,
    `IR6`, `cross_check`, `projection`, `last_session`, `late_print_gates`). The tool
    refuses a new sample unless the list is present, non-empty and names only marks that
    failed.
- **Start conditions for the second sample (revisions 21–22):** a sample may start only
  after the design and code reviews of the revision it runs under, with the tool synced
  and pinned to it, the session-list hash filled in and the pin reviewed, **the owner's
  fresh word on that revision**, and the tool's own preconditions. The owner's word of
  2026-12-10 predated the rule changes of revisions 20 and 21. **For revision 22:** the
  owner gave the fresh word on 2026-12-11: 200 securities, a hard ceiling of 3,000
  broker calls, outside market hours, one process. The session-list hash is recorded.
  The second sample starts only after the tool is pinned to revision 22 and that pin is
  reviewed.
- **Confirmation calls: outcomes fixed in advance (revision 16; made 2026-12-10, results
  below).** Counts, timestamps, codes and tuple equality only.

  | Call | Request (stopped request's symbol and `asof`) |
  | --- | --- |
  | a | date-only start = end = 2021-11-18 |
  | b | date-only start = end = 2021-11-17 |
  | c | start 2021-11-18T00:00:00-05:00 (New York midnight), end date-only 2021-11-18 |

  | If | Then |
  | --- | --- |
  | a: every print of the edge row is stamped at or after 00:00 UTC of 2021-11-18 and none is a plain O or 6; b: the edge row's tuples are exactly 2021-11-17's tuples stamped at or after that instant; c: the edge row disappears | The explanation is confirmed. Revision 16's rule stands unchanged. New York-midnight bounds become a tested option that a later revision may adopt with the owner's word. |
  | a: any print of the edge row is stamped before 00:00 UTC of 2021-11-18 | The explanation is wrong. The next revision removes the edge allowance: every out-of-range row refuses. |
  | a: any plain O or 6 in the edge row | Late official prints are real. The next revision extends every sent end by one calendar day (never past 2025-12-31). |
  | b: the edge row's tuples are not a subset of 2021-11-17's answer | The broker returns different data at the edge. The next revision removes the edge allowance. |
  | c: the edge row persists with a New York-midnight start | The cause is not a UTC reading of the start. The next revision removes the edge allowance. |

  A combination of outcomes applies every listed change. The table is fixed before the
  calls are made.
- **Results (third round, 2026-12-10, owner approved; 3 calls).**
  - **a**, date-only 2021-11-18: an edge row dated 2021-11-17 with one closing-side M
    print on code N in the 19:00 hour New York, stamped at or after 00:00 UTC of
    2021-11-18, no plain O or 6; the 2021-11-18 row with 8 prints, none in the 19:00
    hour.
  - **b**, date-only 2021-11-17: an edge row dated 2021-11-16 with one such M print; the
    2021-11-17 row with 8 prints and **without** the 19:00-hour M print that call a
    returned under 2021-11-17.
  - **c**, New York-midnight bounds for 2021-11-18: one row dated 2021-11-18, 8 prints,
    no edge row.
  - **Against the table:** a as predicted; c as predicted; **b's trigger fired as
    written** (call a's edge row is not a subset of call b's answer, because call b's own
    end bound cut that print). Consequence applied: the edge allowance is removed.
- **Further test calls before New York-midnight bounds are relied on (revision 18;
  proposed with OP32; about 7–8 calls; not made).**
  - **What every call's bounds include and cut:** all use New York-midnight bounds, which
    include the whole New York day of every date in the range and cut only 23:59:59 to
    24:00 New York, when no auction print occurs. No call uses date-only bounds.
  - **Dropped from revision 17:** T1 (it only showed that `-04:00` parses, which T4 sends
    anyway; in summer the late print falls before 00:00 UTC, so even a broker ignoring the
    offset would pass it) and T3's date-only twin (its predicted edge row appears only
    after a winter evening with a late print: the same kind of conditional prediction
    that made call b fire).

  | Call | Request | What its bounds include | Predicted | Otherwise |
  | --- | --- | --- | --- | --- |
  | T2 | The confirmation symbol, `asof` 2022-01-03, start = end = 2021-11-17 (`-05:00`) | 2021-11-17, 00:00:00–23:59:59 New York; the evening of 2021-11-16, which has a 19:00-hour M print, lies outside | Exactly one row, dated 2021-11-17, whose tuples are call b's 8 plus the 19:00-hour M print call a returned under 2021-11-17 (9) | Any other row or tuple set: OP32 is not adopted; the design is reopened |
  | T6 | The stopped phase-2 request re-sent exactly (its symbol, its `asof`, its first and last file session as first sent), with per-date offsets | Whole New York days of the range; the evening before the start, which had a late print, lies outside | Every row dated an exchange session inside the range; none before the start; none on a non-session; pages within the cap | A row outside the range or on a non-session: OP32 is not adopted; reopened. Pages beyond the cap: the page rule is reviewed before adoption |
  | T3 | One request (2–3 calls with paging) for a NASDAQ-listed public example chosen by the coordinator, about 1,300 file sessions ending 2021-12-31, `asof` 2021-12-31 | Whole New York days of the range; nothing before the start or after 2021-12-31 | Every row dated an exchange session inside the range; no date on two pages; pages within the cap (4) | A row outside the range or on a non-session: not adopted; reopened. A date split across pages: the merge rule already fixed applies, no new revision, the split is recorded. Pages beyond the cap: the page rule is reviewed |
  | T4 | 2021-03-11 (`-05:00`) to 2021-03-16 (`-04:00`) across the spring change, for the confirmation symbol (or the NASDAQ example if outside its life); 2021-11-04 (`-04:00`) to 2021-11-09 (`-05:00`) across the autumn change, for the NASDAQ example | Whole New York days of each range, start and end with different offsets | Rows only for the exchange sessions inside each range, none missing next to the change, no row outside | A row outside or a session missing next to the change: the offset rule is corrected and T4 repeated before adoption |
  | T5 | A security alive at the end of 2025 (a public example chosen by the coordinator), `asof` 2025-12-31, start = end = 2025-12-31 (`-05:00`) | 2025-12-31, 00:00:00–23:59:59 New York (to 2026-01-01T04:59:59Z) | The end bound is accepted; exactly one row, dated 2025-12-31 | A refusal or any 2026 row: ranges ending on 2025-12-31 end at `2025-12-31T18:59:59-05:00` instead, that day's prints from 19:00 New York on are reported as cut, and any 2026 row refuses |

  Fixed before the calls are made; a combination applies every listed consequence; the
  wording is applied as written. Public examples are named in the result only as chosen
  by the coordinator.
- **Results of the bounds tests (fourth round, 2026-12-10, owner approved; 6 calls).**
  - **T2: PREDICTION FAILED.** One row dated 2021-11-17 with 8 prints, not 9: the
    19:00-hour closing-side M print that the date-only request for 2021-11-18 returned
    under 2021-11-17 did not come back. No other row.
  - **T6:** as predicted, reconstructed (start 2021-11-18, end the last 2022 file session,
    `asof` 2022-01-03; the original's exact targets cannot be recovered, so the start is
    the earliest the rule allows): 281 rows for 281 sessions, one page, none before the
    start, none on a non-session, none missing.
  - **T3:** rows as predicted (1,301 for 1,301 sessions, none outside, none on a
    non-session, none missing), but all on **one page**: paging and split dates were not
    exercised.
  - **T4:** as predicted at both clock changes. **T5:** as predicted; the year-end bound
    was accepted.
  - Across the six answers (1,592 name-sessions) no print is stamped at or after 19:00 New
    York, and no print's New York date differs from its row date.
  - **Consequence applied as written:** T2's "otherwise": New York-midnight bounds are
    not adopted; the design is reopened. The prediction is not reinterpreted. What stays
    unexplained: why the late M print a date-only request returned is absent when the
    bounds cover its whole New York day (its exact timestamp was not recorded in round
    three).
- **Candidate explanations.** H1: the two formats select by different things (date-only
  by the UTC timestamp range, timestamp bounds by another field or path), so the late M
  is real data only the date-only path reaches. H2: the late M appears only at a date-only
  request's start edge, not as a print of its own day in either format. H3: a placeholder
  timestamp at exactly 00:00:00 UTC; on its own it does not explain the absence. H4: an
  offset ignored at the end only; rejected (T6 shows no interior late print).
- **What the trial needs.** It reads plain O and 6 prints, and the earliest M or Q on the
  chosen code. The late M is never the earliest, so its absence is neutral for every
  rule. The real risk is a format that omits a late **plain 6** (an as-of correction) the
  other holds. The sample's cross-check compares answers **within one format**, so only a
  test across formats can see that.
- **Reopened design: format-equality calls (revision 19; OWNER, OP33; 6–8 calls; not
  made).** New York-midnight bounds are adopted only if a **new property** holds: plain O
  and 6 tuples identical under both formats on every interior session.
  - **Recording:** in D1 and D2, for every print stamped at or after 16:30 New York, its
    exact timestamp as returned, condition, exchange code, size and every other field
    except the price, plus a same-session flag for an equal-price print in the other
    answer; in P1 and P2, per session, the set of plain O and 6 tuples (code, exact
    timestamp, condition, size) and an equal-price flag.

  | Call | Calls | Request | What its bounds include and cut |
  | --- | --- | --- | --- |
  | D1 | 1 | Confirmation symbol, `asof` 2022-01-03, date-only 2021-11-15 to 2021-11-19 | From 19:00 New York on 2021-11-14 (a possible edge row) to 18:59:59 on 2021-11-19 (that day's prints from 19:00 cut); 2021-11-15 to 2021-11-18 whole by timestamp, 19:00-hour prints included |
  | D2 | 1 | The same symbol and `asof`, `2021-11-15T00:00:00-05:00` to `2021-11-19T23:59:59-05:00` | Whole New York days; cuts nothing but 23:59:59–24:00 |
  | P1 | 2–3 | A NASDAQ-listed public example chosen by the coordinator with a full 2016–2025 life, `asof` 2025-12-31, `2016-01-04T00:00:00-05:00` to `2025-12-31T23:59:59-05:00` | Whole New York days, about 2,515 sessions; cuts nothing; exercises paging |
  | P2 | 2–3 | P1's date-only twin (same symbol, `asof`, dates) | From 19:00 New York on 2015-12-31 (a possible edge row) to 18:59:59 on 2025-12-31; compared only on sessions interior to P2 (2016-01-04 to 2025-12-30) |

  | If | Then |
  | --- | --- |
  | (i) D1's interior rows (2021-11-16, -17, -18) hold the 19:00-hour M and D2's do not (the formats select differently) | Adopt only if plain O and 6 tuples are identical on every interior session in D1/D2 and in P1/P2; record that timestamp bounds omit some late M prints, which no rule reads |
  | (ii) Neither shows it on an interior day (D1 may show one only in an edge row dated 2021-11-14): an artefact of a date-only start edge | Adopt if the same equality holds; T2's failed prediction stays on record as a wrong expectation about the day's content |
  | (iii) Both show it on interior days | New York-midnight bounds lose the last day's late prints: do not adopt; the next design must measure whether such a loss can reach a plain 6 |
  | Any interior plain O or 6 tuple in one answer only (D1/D2 or P1/P2) | Do not adopt: the trial's prints would depend on the format |
  | Anything else (D2 shows it and D1 does not; a row outside either range; exact timestamps contradicting the recorded hours) | Not understood: do not adopt; reopen |
  | P1 on one page | Record that a one-symbol request inside 2016–2025 does not page; the page cap and no-token refusal stay as guards; paging is covered by unit tests |
  | A date split across pages | The merge rule in "Paging" already applies; no re-run |

  - **Adoption condition:** (i) or (ii), **and** the equality on every interior session in
    D1/D2 and P1/P2. Then a revision records the adoption and the wire format becomes
    operative.
  - **Why this is not arguing the table:** "reopened" licenses new evidence and a new
    decision. Adoption would rest on a different property, tested by calls fixed in
    advance, not on reusing T2's evidence to reverse T2's outcome.
  - **If not adopted:** the honest end state may be that this endpoint's data cannot be
    fetched with a stable, format-independent day. The owner would then choose between
    per-session date-only requests that accept the cut (a different cost profile) and
    stopping.
- **Why no other format is available.** UTC-day bounds with edge rows dropped would
  restore the edge allowance that outcome b removed. Bounds extended into the next UTC
  day would return rows dated after the end, which refuse, and would need an allowance
  too. Either undoes a consequence already applied.
- **Results of the format-equality calls (fifth round, 2026-12-10, owner approved OP33;
  8 calls).**
  - **D1** (date-only 2021-11-15 to 2021-11-19): 5 rows of 8 prints, no extra row
    (2021-11-14 is a Sunday), no print at or after 16:30 New York: the interior days hold
    no 19:00-hour M. **D2** (New York-midnight, same range): 5 rows of 8 prints, none at
    or after 16:30. **D1 against D2:** plain O and 6 tuples identical, price included, on
    every interior day; every print identical on all 5 days.
  - **P1** (New York-midnight, 2016-01-04 to 2025-12-31, a NASDAQ-listed public example
    chosen by the coordinator) and **P2** (its date-only twin): 2 pages each (1,879 and
    636 rows), 2,515 rows; no date on two pages; no row outside the range; no exchange
    session without a row; no print at or after 19:00 New York. **P1 against P2:** plain
    O and 6 tuples identical, price included, on 2,513 of 2,513 interior sessions; every
    print identical.
  - **Unexpected, in both P1 and P2:** one row dated a non-session, Saturday 2024-07-20,
    holding a single opening-side Q print on code P stamped 09:33:13 New York that day;
    no plain O or 6. P1 was re-sent (2 calls) to identify it.
  - **Against revision 19's table:** outcome **(ii)**, and the equality condition holds in
    both pairs: **New York-midnight bounds are adopted.** T2's failure stays on record as
    a wrong expectation about the day's content.
  - **The late M of finding 13** is recorded as an artefact of a date-only range's start
    edge: it appeared only when a date-only range started the next morning (findings 13
    and 14), never on an interior day under either format. Still not understood: what the
    print is (a closing-side M on code N stamped at or after 00:00 UTC yet grouped under
    the previous New York date), why only a date-only start boundary reaches it, and its
    exact timestamp, never recorded. No rule reads it.
  - **What D1 could not show (revision 21):** D1 started on a Monday, so its start edge
    was a Sunday evening and it could never re-observe the late M at a start edge.
    "Edge-only" therefore rests on findings 13 and 14 alone. What D1 and D2 do show is
    that the M is absent on interior days in both formats (D1's date-only bounds held
    00:xx UTC of each following day, so a print stored then would have come back). From
    now on every decision table scopes its catch-all row explicitly.
  - **Finding 28 against the table:** the residual row ("anything else: D2 shows it and
    D1 does not; a row outside either range; exact timestamps contradicting the recorded
    hours") concerns differences between formats and the late M. The Saturday row lies
    inside both ranges, is identical in both formats, holds no late M, and its timestamp
    agrees with its own row date, so it does not trigger that row and does not bear on the
    format choice. It is recorded here rather than left implied. It did conflict with
    revision 18's refusal of non-session rows, which this revision changes.
- **Test calls.** They are not sample calls: not in the call ledgers, not in the sample
  caps (3,000 per binding, 6,000 across bindings). Rounds so far: 30 + 16 + 3 + 6 + 8 =
  **63 of the pinned 100**. Every round: the owner's word first; outcomes fixed in the contract before the
  calls; counts, codes, exact timestamps and same-session equality flags only, no price
  written, displayed or compared across timestamps; every decision about request
  mechanics, never about which securities or years a format covers better; symbols are
  public examples or the single stopped request's symbol; scripts and results hashed
  outside the repository; no test page reused by the sample or the acquisition.
- **What the earlier date-only evidence still supports.** Findings 1–12 used date-only
  bounds. Their conclusions about which security a symbol and `asof` return (rename
  chains, one owner per answer, rejections) do not depend on the bounds; their session
  counts may include an edge row or miss a last day's late print, which does not change
  those conclusions. Finding 11 still shows the end date's row is returned, but without
  its prints from 19:00 or 20:00 New York on; it says nothing about the new bounds.
  Finding 12 (8 of 8 sessions equal) supports equality on sessions without late prints;
  T3 and the sample's cross-check test it under the new bounds.

**Pre-registration sample, attempt 2 (revision 22, 2026-12-11): FINAL, four marks
failed.** Counts only. Nothing is re-run under revision 22's binding.

| Mark | Result |
| --- | --- |
| IR1 | Pass: pooled 0.998 (2021 alone below 0.99) |
| cross_check | Pass: 999 of 1,000 identical |
| edge_probe | Pass: 100 probes, 85 empty edges, 15 edge prints, all closing-side M on code N stamped milliseconds after 00:00:00 UTC of the next day; no plain O or 6 |
| projection | Pass: 3,646 projected full-acquisition calls (ceiling 8,000) |
| **IR4** | **Fail:** 2021 at 0.655 (131 of 200 with both prints; 67 misses per side inside rejected identity spans, 2 removed by the guard); every other year 0.99–1.0 |
| **IR6** | **Fail:** pooled gap 0.0208 (0.0031 without 2021) |
| **last_session** | **Fail:** 22 of 200 phase-1 ranges without a plain O or 6 on their last file session |
| **late_print_gates** | **Fail:** 80 plain O or 6 prints in non-session rows, all in the 124 rows dated Saturday 2024-07-20; 150 same-step overlap disagreements |

- **Calls:** 1,708 (phase 1 318, phase 2 267, cross-check and edge probe the rest).
  Sample calls across bindings: 2,029 of 6,000 (321 + 1,708). Test calls: 63 of 100.
- **Other counts:** untraced misses 0; related tickers not tried 0; sessions without any
  data 0; later M or Q at a different price 0 in every year; Q/M and Q/T equal wherever
  compared; no date split across pages.
- **What the totals show:** 2021 is the only failing coverage year, and its misses sit
  inside rejected identity spans. The NYSE-timeline print counts fall in 2021 and
  recover in 2022; the NASDAQ ones do not fall. The Saturday row of finding 28 recurs
  for many securities and carries plain prints.
- **What the records cannot answer:** the tool kept totals only, and the pages are
  deleted. So it is not known which sessions inside the rejected 2021 spans disagreed,
  or why (no plain 6 on the listing code, a disagreeing plain 6, a guarded session, or no
  file row); which of the 22 failing ranges end at 2025-12-31 (the end-date fault the
  check was designed for) rather than at a delisting; what the Saturday prints repeat;
  and which same-step pairs disagreed, and of which kind. The diagnostic below answers
  the first three with new counts; the fourth would need a phase-2 rerun and is not
  asked.
- **A 2021 cut is not available.** A failing year is cut from the start only. Cutting at
  2021 would leave 2022–2025, about 1,000 nights, below the 2,200-night support minimum.
  Excluding 2021 as a middle-year hole is not a pre-registered option; it would need an
  explicit, owner-approved amendment recorded as post-coverage.

**Diagnostic before any rule change (revision 23; OWNER, OP35, approved on 2026-12-11; 31
calls).** The owner approved it on 2026-12-11: 31 calls in the 6,000-call sample cap,
outside market hours, one process. Contract status string: "approved: the owner
approved OP35 on 2026-12-11 (31 calls in the 6,000-call sample cap, outside market
hours, one process)". **The outcome tables below are exactly as fixed in revision 23,
before the owner's word and before any diagnostic call; revision 24 changes none of
them.** It runs only after the tool is built and pinned to revision 24 and that build is
reviewed.
- **Nature:** a sample-stage diagnostic, not test calls, because it must look at sample
  securities. Own directory; under the pre-claim price rules with the same output
  flags; counts, booleans and codes only (identity agreement kept privately); every
  print-bearing file deleted afterwards, hashes kept; recorded in the attempts file as a
  diagnostic, never final; calls counted in the 6,000-call sample cap (2,060 after it).
  It never decides a mark: its counts decide only which rule questions are open.

**G1. 2021 identity (28 calls).** 24 sample securities on the NYSE timeline with 2021
file sessions, and 4 on the NASDAQ timeline as controls, each group in ascending SHA-256
of `20261210|diag|` + security id. Each gets exactly its phase-1 request (master ticker,
`asof` = its last file session, New York-midnight bounds) cut to its 2021 file sessions,
one page. **Its bounds include** whole New York days from its first to its last 2021
file session and cut nothing real. **Recorded per session:** plain O and plain 6 counts
on N and whether the N plain 6 prints carry more than one price; M on N present, and
equal to the chosen plain 6 or not; the code the identity close came from; whether a
file row exists; whether the identity close agrees with the file close (private); the
month. Span acceptance is recomputed as in revision 22, and each disagreeing or
uncompared session inside a rejected 2021 span gets the first cause that applies: (4) no
file row; (3) removed by the guard; (1) no plain 6 on N; (2) a plain 6 on N that
disagrees with the file close.

| Outcome | Condition | Reading | Consequence |
| --- | --- | --- | --- |
| A | Cause 1 is at least 2/3 of the classified sessions | The source lacks the listing exchange's plain close there; the identity close fell through to another venue | Permitted: the identity close only from the timeline exchange's codes. Also count, for the 24 names, the share of 2021 sessions with a plain 6 on N; below 0.97, 2021 fails under the price rule itself and the stop rule applies unless the owner changes OP1 |
| B | Cause 2 is at least 2/3 | The source's N close (self-consistent with its M) and the reference close differ for these names in 2021 | No rule change from the sample; owner decision under the stop rule |
| C | Cause 3 is at least 2/3 | Duplicate plain prints at different prices on N cause the rejections | Permitted: guarded sessions not compared in acceptance; still removed from use; guard count still gated by year |
| D | No cause reaches 2/3 (every split not in A, B or C) | Mixed | Each cause reported; no rule follows; treated like B |
| E | No rejected 2021 span, or no classified session, among the 24 | Not reproduced on this selection | Reported; no rule follows; treated like D |
| Controls | Any of causes 1–3 in more than 2% of a NASDAQ control's 2021 sessions | Not NYSE-specific | Reported; G1 treated like D whatever the NYSE split |

**G2. Saturday 2024-07-20 (2 calls).** One NYSE-timeline and one NASDAQ-timeline sample
security alive on 2024-07-19 (the first of each in G1's order), each with its phase-1
symbol and `asof`, New York-midnight bounds 2024-07-18 to 2024-07-22. **Its bounds
include** whole New York days Thursday to Monday, the weekend included. **Recorded:**
for each Saturday print and each Friday print, condition, code, time of day to the
second and size; for each Saturday print, whether a Friday print has the same condition,
code, size and time of day (no price compared across dates); whether Friday holds its
plain O and 6.

| Outcome | Condition | Consequence |
| --- | --- | --- |
| S1 | Every Saturday print matches a Friday print on those fields, and Friday holds its plain O and 6 | A re-dated duplicate. Permitted: rows dated a Saturday or Sunday are dropped and counted, not gated; the gate stays for weekday non-session rows (its purpose: a calendar marking a real session closed) |
| S2 | Friday lacks its plain O or 6 and Saturday holds them | Prints moved to Saturday. Permitted: the same weekend rule; Friday's prints count as missing (no moving of prints between dates); counted |
| S3 | Anything else, explicitly including: no Saturday row in either answer; Saturday prints only partly matched; a Sunday row; Friday lacking prints Saturday does not hold | Described; the gate is kept; owner decision |

**G3. The last session at the window end (1 call).** One multi-symbol per-session request
for 2025-12-31, `asof` 2025-12-31, New York-midnight bounds, for every sample security
whose phase-1 range ends then (a diagnostic exemption from the one-symbol rule; their
phase-1 `asof` is that same date). **Its bounds include** the whole New York day.
**Recorded per symbol:** a plain O or 6 present; absent from the answer; rejected.

| Outcome | Condition | Consequence |
| --- | --- | --- |
| L1 | At most 5% of the non-rejected symbols lack a plain O or 6 (absent counts as lacking) | An end-date fault is ruled out. Permitted: restrict the last-session check to ranges ending at `development_end`, its stated purpose since revision 15; publish delisting-day ranges without a final auction separately (no gate) |
| L2 | Every other result: more than 5% lack one, or every symbol rejected | A real window-end problem: not restricted; investigate |

**G4. Same-step overlaps (no calls).** Which pairs disagreed was not recorded. Permitted
after the diagnostic whatever G1–G3 show: gate only sessions where **both** requests'
answers are identity-accepted for this security and differ in plain O or 6 tuples;
publish every other difference by kind (one side empty; a different owner under a
different `asof`; differing fields).

**Corrections of the diagnostic's mechanics (proposed in revision 25; approved by the
owner on 2026-12-11, option A each; no diagnostic call has been sent).** Contract
statuses: "approved: the owner approved OP37 on 2026-12-11" and "approved: the owner
approved OP38 on 2026-12-11". Each applies only once its contract status
reads its approved string; until then the diagnostic runs as fixed in revisions 23–24 or
not at all. G1's and G2's tables are unchanged.
- **OP37, G3: one rejected symbol must not decide the outcome.** G3 is one multi-symbol
  request; the broker answers a request containing one invalid symbol with HTTP 400 and
  answers for none of the others, and revision 23's catch-all would then read L2, "a real
  window-end problem", which the evidence would not show.
  - **Before the call:** leave out of G3 any security whose phase-1 request in the
    second sample (attempt 2, revision 22: its master ticker over its phase-1 range, `asof`
    = its last file session) has no first-page key in that attempt's final manifest (the
    SHA-256 of the canonical JSON of the request's wire parameters with no `page_token`,
    as the tool records page keys). A rejected request wrote no page; the same symbol with
    the same `asof` would be rejected again. The number left out is published.
  - **A rejected G3 request** is "not determined: request rejected", not L2. It may be
    re-sent once without the symbol the error names, within OP38's allowance. L1 and L2
    are read only from an answered request; in an answered request an absent symbol still
    counts as lacking. If the re-send is also rejected, or the allowance is used up, G3 is
    not determined: no permitted change follows for the last-session check, nothing is read
    as a window-end problem, and the question stays open.
  - **Why this is a correction of mechanics, not of an outcome:** it changes how the one
    request is formed and how a request-level rejection is read, after the owner approved
    the tables and before any call. L1's and L2's thresholds (5% of non-rejected symbols
    lacking a plain O or 6) and their consequences are untouched; the only text no longer
    covered by L2 is a rejection of the whole request.
- **OP38, retries and per-group readings.** There are exactly 31 requests under a 31-call
  ceiling, and the readings were to be computed only after the last fetch, so one
  transient retry would end the run with nothing and the budget spent for good.
  - **Allowance:** 9 calls beyond the 31 planned requests, for transient retries (at most
    one per request) and the single G3 re-send; a ceiling of **40** calls in total, over
    every run of the binding; inside the 6,000-call sample cap (at most 2,069 after it).
    Why 9: at the few-percent rate of 502 and 504 answers seen this week, 31 requests
    expect one or two retries; 9 covers that with margin plus the G3 re-send, and one retry
    per request keeps a failing endpoint from eating it.
  - **Per-group readings:** each group's reading is computed and written as soon as its
    fetches finish (G1, then G2, then G3), so a later failure cannot lose an earlier
    group's result. Deletion still happens at the end or on any refusal.
  - **If the allowance runs out,** or a request fails after its one retry, the group in
    progress and every group not started are "not determined", never a letter; earlier
    readings stand. "Not determined" is not an outcome under the stop rule: no permitted
    change follows for that group, and repeating it would need the owner's word in a new
    revision.
- **Record note on G1 (no change to its table).** G1's NYSE and NASDAQ groups come from
  the master's last recorded exchange, because the sample's prints are deleted, while the
  table asks for securities "on the NYSE timeline" in 2021. A security that changed
  exchange after 2021 is grouped by its later exchange, and its per-session codes show
  it. A G1 security whose 2021 sessions with a plain O or 6 have them, for more than half
  of those sessions, only on the other group's codes is "on the other exchange in 2021":
  counted, published, reported separately, and not counted toward A to D or the controls
  row (it is not on the timeline the table names). No replacement is drawn, so fewer than
  24 (or 4) may be classified.

**Rule changes: permitted and ruled out (revision 23).**
- **Permitted** only where a rule's change follows its stated purpose and the outcome
  above; **no threshold changes**; each recorded with its reason and the failed mark it
  addresses. By outcome: A, the identity close only from the timeline exchange's codes;
  C, guarded sessions not compared; B, D or E, none; S1 or S2, the weekend rule; S3,
  none; L1, the last-session check restricted to `development_end`; L2, none; G4, the
  overlap gate on identity-accepted answers only.
- **Ruled out in advance:** lowering the 0.98 identity acceptance; month-length or other
  shorter spans; a named-date exception (2024-07-20 or 2021); raised tolerances or caps
  (the 5% last-session cap, the overlap gate at 150); choosing among rule variants by
  which one passes.
- **In reserve, not now:** causal-window acceptance as the primary rule; one `asof` per
  (security, step) across its triggered years.

**Records the tool must keep next time (revision 23).** For the diagnostic and the
third sample, kept in the private manifest after the pages are deleted, counts, codes
and booleans only, never a price: per (security, year), misses by cause; per rejected
identity span, the security, step, year, sessions compared and agreeing (private) and
the G1 cause counts; per same-step overlap difference, the security, step, session,
kind and which fields differ; per last-session failure, the security, range end, whether
it is `development_end`, later delisting status, and whether the file has a row; per
non-session row, the date, weekday, and per print the condition, code, time of day, size
and whether a same-field print exists on the preceding session; per triggered (security,
year), the trigger kind and each related ticker's outcome.

**Stop rule (revision 23; adopted by the owner, OP36, on 2026-12-11; contract status
string "adopted: the owner approved OP36 on 2026-12-11").** The hypothesis is
recorded as **"not testable at auction prices with this source"**, with no trial budget
consumed (nothing was claimed, so the closure scope does not apply), if:
- G1 comes out B, D or E (or the controls row) and the owner approves no amendment for
  2021; or
- G1 comes out A, the share of 2021 sessions with a plain 6 on N is below 0.97, and the
  owner does not change OP1 (for example to use the M message where the plain 6 is
  absent, stated for all years); or
- the third sample fails any mark.

Switching to the licensed file's consolidated open and close would be a **different
hypothesis** (consolidated prices, not the auction prints the trade would get) needing
its own pre-registration, not a rescue of this one.

**Third sample.** After the diagnostic and a revision applying only permitted changes,
one more final sample may run under that revision, and only with the owner's fresh word on
that revision (still pending).
That revision's log entry carries `failed_marks_addressed`: `IR4`, `IR6`, `last_session`,
`late_print_gates`. About 1,700 calls, within the 3,940 left after the diagnostic.

**Diagnostic result (2026-12-11, owner-approved, tool pinned to revision 26).** Letters
and counts only. 31 calls of the 40 ceiling (G1 28, G2 2, G3 1), no G3 re-send; sample
calls across bindings 2,060 of 6,000.
- **G1: C.** 67 classified sessions, all cause 3 (removed by the guard); causes 1, 2 and
  4: none. 6 of the 24 NYSE names had a rejected 2021 span, with 8 to 14 guarded
  sessions each. The controls row did not fire: each of the 4 NASDAQ controls had 0 of
  252 sessions with causes 1–3. No name was on the other exchange in 2021.
  - **The 0.958 share** (5,796 of 6,048 name-sessions with a plain 6 on N) matters only
    under outcome A. The 252 sessions without are exactly one name's: that name's
    2021-cut request answered empty, and every 2021 session of the other 23 had a plain
    6 on N. The diagnostic cannot tell whether that security's 2021 sessions were covered
    in the second sample (for example through a related ticker); no rule follows, and the
    third sample's per-(security, year) miss records will show its cause.
- **G2: S3.** Reason recorded: "Saturday prints only partly matched". In fact none
  matched: each answer held one Saturday row (4 prints in the NYSE answer, 1 in the
  NASDAQ answer) and no Sunday row, and none of the Saturday prints matched a Friday
  print on condition, code, time of day and size. Friday held its plain O and 6 in both.
  The NYSE answer's Saturday row held a plain open and no plain close; the NASDAQ
  answer's held neither.
- **G3: L1.** 109 symbols, none left out beforehand, the request answered (no
  re-send), none rejected, 1 lacking (absent): 0.9%.
- **G4:** no calls.

**Changes applied (revision 27; only what the fixed tables permit; no threshold
changed).**

| Change | Outcome | Reason | Failed mark addressed |
| --- | --- | --- | --- |
| Guarded sessions not compared in span and causal acceptance; still removed from use; guard count still gated by year | G1 C | Acceptance is about which company a ticker names; every classified session in the rejected 2021 spans was a guarded session on N (cause 3), and none fell under cause 2 | IR4, IR6 |
| Last-session check limited to ranges ending at `development_end`; delisting-day ranges published separately, no gate | G3 L1 | Its stated purpose since revision 15 is a systematic end-date fault, which G3 ruled out | last_session |
| Overlap gate only on identity-accepted answers that differ; other kinds published | G4 | The gate's purpose is a real inconsistency in request mechanics; an empty side or a different owner under a different `asof` are expected kinds | late_print_gates |

**Not changed:** G2 came out S3, which permits no rule change and keeps the gate on
plain O or 6 in non-session rows. The Saturday rows are an open owner decision (OP39).

**Expected status of the four failed marks** (from the diagnostic's counts and the second
sample's totals only; no new computation from prices, no broker call; not a forecast):

| Mark | Expected |
| --- | --- |
| IR4 | Addressed for the rejected spans on G1's evidence: with guarded sessions not compared, those spans' compared sessions all agree; the guarded sessions themselves stay missing (about 1% of those names' 2021 sessions). Not certain for names outside G1 |
| IR6 | Addressed if 2021 coverage recovers: the pooled gap was 0.0031 without 2021 |
| last_session | Addressed: G3 found 1 of 109 ranges ending at `development_end` lacking, under 5% |
| late_print_gates | **Not addressed.** The overlap part is changed (its effect unknown, since the second sample did not record kinds), but the non-session part is not: the second sample's 80 plain prints in the Saturday 2024-07-20 rows would recur for the same seeded securities. A third sample as written is expected to fail this mark and trigger the stop rule |

Audit note: the guard's own yearly cap (1% of universe name-sessions) becomes the
binding check on 2021's guarded sessions in the pre-claim audit; G1's 67 of 6,048 NYSE
name-sessions (1.1%) shows it may be close.

**The Saturday rows (open; OWNER, OP39).** The second sample failed `late_print_gates`
on 80 plain O or 6 prints, all in the 124 rows dated Saturday 2024-07-20. G2 showed they
are not re-dated copies of Friday's prints. The table's consequence for S3 is: gate
kept, owner decision. The options:
- **a. Stop now, by the owner's decision** (recommended; **chosen by the owner on
  2026-12-11**): an owner's decision in anticipation of the stop rule's third condition,
  not the rule firing; "not testable at auction prices with this source", no third
  sample, no trial budget consumed, about 1,700 sample calls not spent.
- **b. Run the third sample as written:** expected to fail `late_print_gates` again and
  then trigger the stop rule; about 1,700 calls for a near-certain outcome, though it
  would measure the C, L1 and G4 changes.
- **c. An owner amendment by purpose (stated, not adopted):** rows dated a Saturday or
  Sunday are dropped and counted, not gated; the gate stays for weekday non-session rows.
  *For:* the gate's stated purpose is to catch a calendar that marks a real session
  closed, and US equities had no weekend session in 2014–2025; Friday held its plain O
  and 6. *Against:* it is exactly the rule the fixed table permitted only under S1 or
  S2, adopted after S3 came out; every known weekend row is on one date, so in effect it
  works like a named-date exception; and the Saturday prints are unexplained auction-type
  prints, a plain open among them, which questions how the source dates prints, the very
  question the gate exists to surface.
- **d. A further diagnostic** of what the Saturday prints are: more calls and one more
  adaptation, and any rule it led to would again come after the fact. It could not lead
  to a passing sample: under S3 the gate is kept whatever the further calls show.

Ruled out: a named-date exception for 2024-07-20; choosing a variant by which one passes.

**Third sample.** Only after OP39, with the owner's fresh word on the revision it runs
under; its log entry carries `failed_marks_addressed`: `IR4`, `IR6`, `last_session`,
`late_print_gates` (the last for the G4 change to the overlap part). The acquisition
binding changes in revision 27 (acceptance and the guard are bound), so a new binding's
3,000-call count applies, within the 3,940 left of the 6,000 cap.

**Stopped download.** The first full download under revision 9's per-session plan was
stopped after 12,000 calls with 66 of 10,126 requests completed: every 400-symbol
session request met about 89 symbols the broker rejects, each costing two calls.
Nothing from it was read beyond request bookkeeping, and its raw directory is
discarded.

## Record: what the drafter has seen

**Changes since revision 26 (revision 27; diagnostic result and permitted changes):**

| Item | Revision 27 |
| --- | --- |
| Diagnostic | G1 C, G2 S3, G3 L1; 31 calls; 2,060 of 6,000 sample calls |
| C | Guarded sessions not compared in acceptance (IR4, IR6) |
| L1 | Last-session check limited to ranges ending at `development_end` (last_session) |
| G4 | Overlap gate on identity-accepted answers only (late_print_gates) |
| S3 | No change; the Saturday rows open as OP39 (recommended: record the stop rule now) |
| Thresholds | None changed |

**Changes since revision 25 (revision 26; records only):**

| Item | Revision 26 |
| --- | --- |
| OP37 | Approved by the owner on 2026-12-11, option A; status set to its approved text |
| OP38 | Approved by the owner on 2026-12-11, option A; status set to its approved text |
| Start | The diagnostic runs only after the tool is pinned to revision 26 and that pin is reviewed |
| Unchanged | Every other key, G1 to G4's tables and the OP35 texts included |

**Changes since revision 24 (revision 25; proposed corrections, pending the owner):**

| Item | Revision 25 |
| --- | --- |
| OP37 | G3: leave out securities whose second-sample phase-1 request had no page; a rejected G3 request is "not determined", with one re-send; L1 and L2 untouched |
| OP38 | 9 retry calls (diagnostic ceiling 40); each group's reading written when its fetches finish; an exhausted allowance gives "not determined", never a letter |
| G1 note | Grouping by the master's exchange recorded; securities on the other exchange in 2021 reported separately |
| Unchanged | Everything else in revisions 23 and 24, G1's and G2's tables included; no acquisition or acceptance rule |

**Changes since revision 23 (revision 24; records only, no rule change):**

| Item | Revision 24 |
| --- | --- |
| OP35 | Approved by the owner on 2026-12-11: the 31-call diagnostic (G1 28, G2 2, G3 1, G4 none), in the 6,000-call sample cap, outside market hours, one process |
| OP36 | Adopted by the owner on 2026-12-11: the stop rule as written |
| Outcome tables | Unchanged from revision 23; fixed before the owner's word and before any diagnostic call |
| Start | The diagnostic runs after the tool is built and pinned to revision 24 and that build is reviewed; a third sample still needs a following revision with `failed_marks_addressed` and the owner's fresh word |

**Changes since revision 22 (revision 23; second sample final, four marks failed):**

| Item | Revision 23 |
| --- | --- |
| Attempt 2 | Recorded as final: IR1, cross_check, edge_probe, projection passed; IR4, IR6, last_session, late_print_gates failed; 1,708 calls; 2,029 of 6,000 |
| Diagnosis | What the totals show and what they cannot answer; a 2021 cut is not available |
| Diagnostic | G1–G4, 31 calls in the sample cap, outcomes fixed with explicitly scoped catch-alls (OP35) |
| Rule changes | Permitted per outcome only by stated purpose; fitted changes ruled out in advance; no threshold changes |
| Stop rule | Written into the contract (OP36); a file-only version would be a different hypothesis |
| Records | What the tool must keep next time |
| Third sample | After the diagnostic and a permitted-changes revision, with the owner's fresh word and `failed_marks_addressed` |

No acquisition or acceptance rule changed.

**Changes since revision 21 (revision 22; records only, no rule change):**

| Item | Revision 22 |
| --- | --- |
| Session list | SHA-256 `3497434ed5de6ba7b6dcbad19707c3ad09ea46ed13fe9e95d3f18bca61ffc181`, computed by the builder, matching every assertion |
| OP34 | Decided by the owner on 2026-12-11: option A, the edge probe is included |
| Second sample | The owner's fresh word on 2026-12-11 for revision 22: 200 securities, hard ceiling 3,000 broker calls, outside market hours, one process |
| Binding | Changes only through the session-list hash; the edge-probe status lies in `pre_registration_sample`, which the tool's acquisition binding does not include |
| Reviews complete | Code reviews 5 (`CODE_REVIEW_5.md`) and 6 (`CODE_REVIEW_6.md`); design reviews `REVIEW_REV15.md` (revisions 14–15), `REVIEW_REV17.md` (16–17, with "After the bounds tests" for 18–19) and `REVIEW_REV20.md` (19–20); revision 21 answered `REVIEW_REV20.md` and was read by code review 6, with no separate design-review file named. All kept outside the repository |
| Start | Only after the tool is pinned to revision 22 and that pin is reviewed |

**Changes since revision 20 (revision 21; review of revision 20):**

| Item | Revision 21 |
| --- | --- |
| C1 calendar | `pandas-market-calendars` 5.3.2, XNYS; session list 2014-10-01 to 2025-12-31 pinned by SHA-256 (hashed text defined; builder fills it); 2,830 sessions, 25 early closes and the closures 2018-12-05 and 2025-01-09 asserted; gate at 0 on sessions without any data |
| C2 universe wording | Every count and window in exchange-session rows; a clarification unless the builder finds the tool counted non-session rows, then a recorded binding change |
| E-P edge probe | About 100 diagnostic date-only requests in the sample, outcomes fixed, a new mark `edge_probe` (OP34, recommended include); the alternative names the open side as unchecked |
| G1 owner's word | The second sample needs the owner's fresh word on the revision it runs under |
| Record | D1 could not re-observe the edge artefact; catch-all rows scoped from now on |

Nothing declined.

**Changes since revision 19 (revision 20; format-equality results):**

| Item | Revision 20 |
| --- | --- |
| Bounds | Outcome (ii) with equality on 2,513 of 2,513 and every D1/D2 interior day: adopted; `wire_format_status` set to one exact string |
| Late M (finding 13) | A date-only start-edge artefact; what is not understood stated |
| Finding 28 | Recorded as outside the table's residual row and neutral to the format choice |
| Non-session rows | Dropped and counted instead of refused; plain O or 6 in them gated at 0; out-of-range rows still refuse |
| Exchange session | Defined by the exchange calendar; non-session day-files not read |
| Later-M gate | What it can and cannot see under the adopted bounds; P1/P2 as the plain-6 evidence |
| Paging | 2 pages at 1,879 rows for a whole window; within the cap of 5 |
| Retry rule | `failed_marks_addressed` with `must_show_names` |
| Second sample | Owner's condition met; start after this revision's reviews and the tool sync |
| Test calls | 63 of 100 |

Nothing declined.

**Changes since revision 18 (revision 19; bounds-test results):**

| Item | Revision 19 |
| --- | --- |
| OP32 | Approved by the owner on 2026-12-10, subject to the calls; T2 failed, so adoption is suspended by the contract's own gate |
| Bounds | Not adopted; design reopened; no acquisition may start |
| Reopened path | Plain O and 6 equality across formats on every interior session, tested by D1, D2, P1, P2 with outcomes fixed in advance (OP33) |
| Other formats | None available without undoing an applied consequence |
| Test calls | 55 used; a pinned cap of 100 across all rounds; recording and discipline rules |

Nothing declined.

**Changes since revision 17 (revision 18; review of revision 17):**

| Item | Revision 18 |
| --- | --- |
| B-1 bounds-test table | T1 and T3's date-only twin dropped; T6 (the stopped phase-2 request re-sent) added; T4's prediction made checkable; each call states what its own bounds include and cut; about 7–8 calls |
| S-1 non-session rows | Refuse, counted |
| S-2 a date split across pages | Merged within one request, none dropped, counted; fixed before T3 |
| S-3 re-sent official message | A later M or Q at a different price gated at 0.1% of universe name-sessions by year |
| Owner approvals (2026-12-10) | OP31 (the confirmation calls), OP30 (the 6,000 cap) and a second sample attempt recorded as approved |
| Finding 11 | Qualified in the prose: the end date's row lacks its late prints |
| Call b | One line records that its own date-only end cut the print it was meant to contain |

Nothing declined.

**Changes since revision 16 (revision 17; confirmation-call results):**

| Item | Revision 17 |
| --- | --- |
| Confirmation calls | a and c as predicted; b's trigger fired as written; consequence applied: edge allowance removed, every out-of-range row refuses |
| Bounds | Date-only withdrawn; New York-midnight RFC 3339 bounds proposed for every request (OWNER, OP32), with about 9 further test calls and their outcomes fixed in advance; no acquisition until both |
| End of a range | Nothing real is cut under whole-day bounds; the last-session check stays |
| Gates | Edge-row and late-print gates dropped (whole days remove the position dependence); overlap gate stays; late prints and extra M/Q prints published |
| Cross-check | 19:00 cut removed; whole-day comparison |
| M and Q prints | Read only by the Q/M check, which uses the earliest M or Q on the chosen code |
| Budget | Revision 16's rules unchanged; test calls counted outside the ledgers (49 so far) |

Nothing declined.

**Changes since revision 15 (revision 16; review of revision 15):**

| Item | Revision 16 |
| --- | --- |
| E1 edge allowance | Only the calendar day before the start, with every print at or after 00:00 UTC of the start; anything else refuses |
| E2 late official prints | Two counts gated at 0 in the sample and the audit; a non-zero count leads to a one-day end extension in a later revision, not adopted now |
| E3 overlapping requests | Supplied by the request in which the session is not the last day, else the later-starting one; disagreements gated at 0 |
| E4 same contract and budget | One notion (the acquisition binding); 6,000 calls across bindings (OP30); a retry after a failed final attempt only under a revision tied to the failed mark |
| Confirmation calls | Outcomes fixed in a decision table before the calls |
| Wording | "Phase-1 ranges never meet it" corrected to "did not meet it in attempt 1" |

Declined: adopting the one-day end extension now (measure first); the reviewer's 9,000
cap (6,000 chosen; OP30).

**Changes since revision 14 (revision 15; first sample attempt):**

| Item | Revision 15 |
| --- | --- |
| Row dated outside the range | Keep the date-only wire format (option A): use only rows inside the sent range; one edge row dated the session before the start is dropped whole and counted; any other out-of-range row refuses |
| End of a range | No rule: official prints are hours before the possible cut; a published count of late O and 6 prints on non-last sessions bounds the effect |
| Cross-check | Same edges; compared on tuples stamped before 19:00 New York |
| Sample budget and final attempt | Per revision: revision 14's 321 calls stay under its binding; revision 15 starts at 0 of 3,000; its first complete attempt is final |
| OP29 | Decided by the owner on 2026-12-10: sample first |

Declined: option B (RFC 3339 New York-midnight bounds), which would change the pinned
wire format on an untested behaviour, while option A is correct whether or not the
explanation holds.

**Changes since revision 13 (revision 14; contract side of code review 4):**

| Item | Revision 14 |
| --- | --- |
| B1 ledger | One ledger per scope at a tool-derived location outside every checkout, counts only, exclusive lock for the whole run, one process at a time |
| S1 one request spending the budget | Empty page with a token refuses; page cap ceil(sessions ÷ 1,000) + 2 |
| S2 unpinned ceilings | 8,000, 3,000 and the calibration count 100 in `pinned_values` |
| S3 cross-check re-sends rejected symbols | Never sent; counted "not sent: rejected" |
| S4 killed sample | Attempts record, one manifest per attempt, deletion-only clean-up, refusal while any attempt is uncleaned |
| S5 sample after registration | Refused after registration and after a final attempt; the full acquisition needs the final all-passed manifest, bound by hash at registration |
| S6 IR1 | Denominator: sessions from an accepted step; NYSE American confirmation defined |
| S7 start checks | Every journal entry kind checked |
| Q1 phase-2 targets | Uncovered plus causal-shortfall sessions; range start and `asof` from the first target |
| Q2 guard codes | N, A, Q and T only |
| Sample projection | Uses the final attempt's own calls only |

Nothing declined.

**Changes since revision 12 (revision 13; the reviewer's re-check):**

| Item | Revision 13 |
| --- | --- |
| C1 resumed acquisition refused itself | Sample-hash check on the first attempt only (empty journal); every attempt checks the acquisition id and registration time and refuses leftover sample files; journal holds raw page bytes plus metadata; stability check on raw bytes |
| C2 collision order and acceptance | Simultaneous rounds to a unique result; collision-removed sessions excluded from span and causal acceptance |
| C3 phase-2 year order | Triggers fixed once after phase 1; years ascending; per-year stop on own sessions without cross-security collisions; lookback never changes another year's trigger; collisions resolved again after phase 2 |
| C4 gate | `maximum_related_tickers_not_tried` = 0 |
| W1 wording | The collision rule catches the same prints under two securities, not a pure swap |

Nothing declined. The revision-4 rows of the record tables below are history; do not
sync to them.

**Changes since revision 11 (revision 12; review of revision 11, S1–S7):**

| Item | Revision 12 |
| --- | --- |
| S1 same-symbol collision removed correct prints | Collisions are tuple equality only and remove only the colliding step's prints (a later step may supply the session); same-symbol overlaps counted, nothing removed |
| S2 sample pages reusable | Sample in its own directory and journal; every print-bearing file deleted, hashes kept; the full acquisition refuses any pre-registration file; a published stability count after registration |
| S3 new comparisons not allowed | Guard, tuple collision and cross-check on the allowed list; the sample stage under the pre-claim rules; the perturbation depends on the print, never the security |
| S4 cross-check demanded perfection | 100 name-sessions a year; pooled 99% with at most 2 mismatches a year; a defined target, "both empty" and "not comparable"; described as a test of request mechanics, not identity |
| S5 miss-cause mislabels | "Uncovered" includes guard- and collision-removed sessions; causes re-ordered and reworded; `related_tickers_not_tried` now a fault detector |
| S6 causal trigger and lookback | Causal shortfall over every step tried; phase-2 lookback of 30 file sessions, crossing the year start |
| S7 sample budget and IR6 | Sample ceiling 3,000 for all its projections, cross-check calls counted; IR6 pooled over years (full audit also pooled, published by year) |
| Review section 4 | Phase-1 "not found" sentence corrected; "one owner per answer", not "the right owner"; the no-retry rule for rejected symbols stated as an extrapolation from five symbols, with the miss causes it lands in |
| Review section 5 | "What registration would need" item 4 no longer names revision 4 |
| N2, N3, N4 | Ceiling reset on re-registration stated; collision removes only the colliding step; stability check added |

Nothing declined. The sample ceiling rises from 2,000 to 3,000 because the cross-check
doubles to 100 name-sessions a year.

**Changes since revision 10 (revision 11; review of revision 10 and broker round 2):**

| Item | Revision 11 |
| --- | --- |
| R10-1 late `asof` for related tickers | Phase 2 per triggered year, range inside the file life, `asof` = first uncovered session; phase 1 keeps the last-session `asof` (the one date the master ties to the latest ticker; finding 12); the fallback model stated as an observation, identity acceptance as the protection |
| R10-2 re-count needs the full download | Seeded 200-security sample before registration, with re-count and a per-session cross-check; raw pages deleted afterwards; full acquisition after registration (OP29) |
| R10-3 merged owners | Multiple-print guard (more than one O or 6 on a code at different prices: no prints from that step; a disagreement in acceptance) |
| R10-4 wire format | Date-only inclusive dates (finding 11), `asof` date, `limit` 10000, `feed` sip, upper-case symbol; last-session check gated at 5% |
| R10-5 hindsight in fetching | Trigger on rejected spans, causal shortfalls and 3+ uncovered sessions; securities triggered only causally published |
| R10-6 trigger equals gate | Trigger no longer a 98% share; collisions resolved first and uncovered; new causes `related_tickers_not_tried` and `conflicting_prints_on_code` |
| R10-7 evidence | Second test round recorded (46 calls in all) |
| R10-8 ticker swap | Collisions also by identical print tuples |
| R10-9 budget re-runs | Ceiling cumulative over attempts; cache reuse only for identical requests; hash string, file session and ticker comparison pinned |
| Notes | Positions exiting after the last file session reported (N1); prose brought into line with the JSON (N5) |

Declined, with reasons: dropping every pre-registration check (R10-2 a) in favour of the
sample and cross-check; RFC 3339 timestamps (R10-4), since date-only dates are inclusive;
a trigger on any single uncovered session (R10-5), to keep phase 2 bounded.

**Changes since revision 9 (revision 10):** the per-session lookup chain is replaced
by one range request per security and step (`symbol_identity.covered_securities`,
`lookup_steps_in_order`, `requests` with phases, trigger and budget guard,
`rejected_symbol`, `multi_symbol_requests`, `collision`, `later_data_statement`);
`no_look_ahead` exception 1, `after_development_end`, three clarifications, three
miss-cause definitions, the re-count source, IR10, the load estimate and the owner
list follow; owner decision OP28 added. Drafter's departures from the coordinator's
design: phase 2 is conditional with an exact trigger (the share of securities with
related tickers cannot be estimated without reading the licensed master); the call
estimate is 2,000–4,000 rather than 3,000–5,000 (arithmetic in IR10); a seeded random
order makes the 100-security calibration a fair sample.

**Changes since revision 8 (revision 9):** `daily_file.bad_values` gains
`quote_characters`, `text_encoding`, `line_endings`, `other_characters`,
`number_syntax` and `exact_matches`, and `refuse_the_run` adds invalid UTF-8, the field
length limit and a file with no data line. Each states what the code already does.

**Changes since revision 7 (revision 8):** `daily_file.bad_values` gains
`whitespace`, `line_fields` and `order_of_checks`, and its `refuse_the_run` and
`skipped_and_counted` lists are reworded: the master-ticker refusal the code makes;
only spaces and tabs stripped; exactly 10 fields on every non-blank line; duplicates
judged on stripped text (as the coordinator recommended); header lines anywhere and
whitespace-only lines skipped.

**Changes since revision 6 (revision 7):** added `daily_file.bad_values` (the rule the
tool implements, stated because the contract was silent), the support threshold
`maximum_share_day_rows_treated_missing_among_universe_name_sessions` (0.1% a year;
each such row costs a name about two nights, so 0.1% is about 0.2% of name-nights;
more suggests a systematic export or parsing fault, which must stop the run before
the claim), day-file counts in the private outputs, and owner decision OP27.

**Changes since revision 5 (revision 6; from the builder's sync):** item 1 changed
(the pinned top-group text now matches the field); items 2–11 confirmed and written out
under "Clarifications (revision 6)". Nothing declined.

**Changes since revision 4 (revision 5; from the independent code review):**

| # | Point | Revision 5 rule |
| --- | --- | --- |
| 1 | Identity acceptance uses later data | Kept, stated openly: a reconstruction of public facts; reads only same-session closes and opening-print presence; gate 1% overall and 2% a year of universe name-sessions in unaccepted spans; whole-span-versus-causal count published; new retiring condition 9 (causal acceptance, mean above zero) |
| 2 | Timeline look-ahead unbounded | Confirmation over sessions k to k+9 (first 5 candidates the same); otherwise carried forward; no exchange before the first confirmation |
| 3 | Recount publishes screen counts | Public and private outputs listed; screen counts private, pass/fail public |
| 4 | "Every miss traced" vacuous | Closed list of ten causes, cause 7 verified; gate untraced = 0 |
| 5 | Two filled counts | One definition of a filled position for scoring and the inconclusive rule |
| 6 | Pinned numbers; positive prices | Pinned-values list; a non-positive print is a bad print |
| — | No-look-ahead statement | Reworded to name exactly the two exceptions |

Declined: none. Code-only findings (pagination guard, memory, tests, claim token,
retries, ties on string ids, dead code, page splits) are for the tool, not the
contract.

**Changes since revision 3 (revision 4; the builder syncs the tool to these):**

| # | Builder's point | Revision 4 rule |
| --- | --- | --- |
| 1 | No field for the price step | `corporate_events.price_step` (dollars); an IR7 reading fixed before registration; refuse while empty |
| 2 | `asof` on range requests | Steps 1 and 3: one request per session, `asof` = session, up to 400 symbols per chunk; step 2: one request per calendar year, no `asof` (confirmed) |
| 3 | Collision grain | Same lookup symbol under the same `asof` mode on the same session (confirmed) |
| 4 | "Explicitly empty" | Changed: a symbol absent from a successful, fully paged response has no prints (counted); refuse only on an unresolved error, an unread page or an unrequested symbol |
| 5 | Re-count seed | 20261210 |
| 6 | Ties on the close | Last in returned order (confirmed); open ties: first in returned order |
| 7 | Print with no file row | Missing (confirmed) |
| 8 | Unclassifiable night t | No sizing price; name not in the pool (confirmed); the open of t needs the decision band |
| 9 | Fallback exit | Compounds splits and cash dividends over sessions t+1 to e by the stated formula; any unclassifiable session excludes the name-night (confirmed) |
| 10 | Delisted gap | Absolute difference (confirmed) |
| 11 | Later attributes | Changed: counted narrowly (allowed category, exchange outside the three, would have ranked top 500); blocks above 2% |
| 12 | Q/M and Q/T counts | Over all acquired name-sessions with both; a year with none does not block (confirmed) |
| 13 | Unaccepted spans | Inside a rejected span and inside no accepted one (confirmed) |
| 14 | Terciles | Linear 1/3 and 2/3 quantiles over names with the variable; on a breakpoint, lower tercile; empty intraday cell uses EW_t (confirmed) |
| 15 | K in condition 3 | Changed: K = years in the scoring window with at least 200 scored nights |
| 16 | Open screened with row t's high and low | Changed: decision band (one third to three times the ratio-adjusted prior close) for the open of t at 15:30; range screen only for prints whose day is over when used |
| 17 | Split snapping too loose | Changed: a short list of ratios (p, q ≤ 10; 12–50 and reverses; 11/10, 21/20, 51/50) with 0.1% tolerance |
| 18 | Earnings window times | Changed start: 10 minutes before the scheduled close of k−1 (12:50 on early closes); end 16:00 on k; both ends included |
| 19 | Shared CIK | Marks every security with that CIK (confirmed) |
| 20 | Reading results | Pass only as `"passed"` or `{"passed": true}`; IR3 and IR7 carry the "checked" note (confirmed) |
| — | Load | About 4,000–8,500 requests |
| — | Support years | W = calendar years in the scoring window (10), distinct from K in retiring condition 3 |
| — | Pre-claim | The decision band runs only after the claim; the range screen is the only pre-claim screen |
| — | Earnings coverage | sec.gov acquisition extended to every universe CIK before registration (IR9); audit refuses until then; no-CIK names have no earnings nights, capped at 0.5% |

**Read:**
- the insider-cluster draft set (its shelved header gives entry-side counts only);
- the weak-close contract and amendment, **including its retired result table** (SPY
  and QQQ figures, no overnight decomposition);
- field names and rules of the earnings trial contract (no result figures), its
  runner's column and volume handling, and commit subjects saying it was retired;
- `ai_trading/tools/experiment_ledger.py` (registration and claim checks) and the
  bootstrap function named above;
- the list of registered trial identifiers;
- extracted text of Lou, Polk and Skouras (2019) and Aboody et al. (2018);
- **revision 2:** the coordinator's first probe section (counts and codes only);
- **revision 3:** independent review 1 and the coordinator's larger-count findings,
  **except** the lines marked for local use only, whose figures are not repeated here.
  The drafter saw those two lines' counts (closes and opens against the file); no
  value in this draft was set from them.

**Not read:** any market price, quote, trade or return; `docs/CODEX_HANDOFF.md`; the
probe's or count's own files; the research-candidates worktree.

**Timing.** Revision 1 (896a8f4d2) before any probe; probe section 422d0618c;
revision 2 (1291388f7) after the probe's counts; revision 3 after review 1 and the
larger count.

**Changed in revision 3 (all after the counts, none from any return):**

| Review finding | Change |
| --- | --- |
| 1 Volume basis | Dollar volume = `close × volume` (earnings trial's rebuild); columns named |
| 2 Corporate events | Exact classification with thresholds, formula, spin-off rule, exclusion, what is known at 15:30, IR7 false-event count |
| 3 Listing exchange | Dated timeline from prints (5-session rule), only its codes, open and close from the same exchange |
| 4 Symbol identity | Lookup chain with span acceptance (98%, max(1 cent, 2 bps)); only unaccepted-span counts published |
| 5 IR11 | OWNER ruling OP23: T accepted in all years, with a Q/T equality check |
| 6 Registration fields | `campaign_id`, `development_start`, `scoring_start`, `holdout_start`, `holdout_end`, claim interval, `feed`, concrete print start |
| 7 Tilts | Retiring condition 5 is a lower bound with a 3×3×3 cell; new condition 8 (top beats bottom, gross) |
| 8 Earnings selection | Earnings nights left out of the signal; restricted book reported |
| 9 Split-day sizing | Sizing from the official open of t, else the split-adjusted prior close |
| 10 Book versus control | Same missing-close rule; unbuyable names out of the pool; R_t stated, Σw reported |
| 11 Inconclusive | Verdict written from counts before any return; OP21 recommends closure (OWNER) |
| 12 IR3 | Threshold stated; recorded only as checked, result outside the repository |
| 13 Pre-claim prices | Allowed and forbidden computations, enforcement, output flags |
| 14 Bad prints | Range screen against the file's high and low |
| 15 Condition 5 details | Beta, intraday, breakpoints, missing data defined |
| 16 Survivorship | "Excluded by later attributes" count and cap; IR6 gap 2 points |
| 17 Count size | Re-count at 200 a year, at most 2 names a session, all misses traced |
| 18 Metadata after 2025 | Invariant reworded; later metadata listed |
| Minor 19–24, 26–32 | Year counts as ceil(0.6 K); trimming defined; bootstrap mechanics; EDGAR basis; universe details; Q/M disagreements change nothing and block above 1%; cost wording; halt-cross item; condition 2 note; first-entry wording; count settled; calendar fallback refused; "no later print" wording |

**Declined or only partly adopted:**
- **Review 3, step 5 (record agreement figures off-repository with a hash):** adopted
  in substance (kept outside), but no hash of a private file is put in the contract;
  the coordinator's rule is that IR3 and IR7 are recorded only as "checked; result
  kept outside the repository". IR3's threshold itself is published, because it is a
  rule, not a finding about the file.
- **Review 8, retiring version:** not adopted as a retiring condition. Leaving earnings
  nights out of the signal removes the selection channel directly; the restricted book
  is reported. Earnings nights in the outcome stay neutralized by condition 6.
- **Review 7, option 1 alternative (mean at 2 bps):** not needed; the lower bound was
  adopted.
- **Minor 25:** no change needed (it confirms no shared print beyond finding 2).

**No retired trial's result shaped any value here.** The 20 nights, the top tenth and
the $5 floor follow Lou, Polk and Skouras; the 500 names and the volume rebuild follow
the earnings trial; the costs, blocks, replicates and bound follow the weak-close
contract; the identity and timeline thresholds follow the coordinator's rulings.

## What registration would need

1. The owner's decisions, including the OWNER items OP0, OP10, OP11, OP19, OP20, OP21,
   OP23, OP27, OP28, OP39, and OP29 to OP38 (decided); and the owner's fresh word for a
   third sample, if OP39 leads to one.
2. The pre-registration sample's final attempt completed with every mark passed, its
   print-bearing files deleted, and its manifest's SHA-256 written into the contract
   (`result_manifest_sha256`); input readings IR1–IR10 passed, including the file's
   price step (IR7).
3. The sec.gov acquisition extended to the CIK of every security that is ever a
   universe member (IR9). Until then the support audit refuses.
4. The runner and its tests (built on this branch) synced to this revision of the
   contract line by line, and reviewed.
5. A registered contract, an amendment record stating the closure scope in
   `config/research_reset.json`, and a ledger.
6. After registration, the full acquisition under the budget guard; then the pre-claim
   support audit. The claim and the single scoring each need the owner's
   separate word.
