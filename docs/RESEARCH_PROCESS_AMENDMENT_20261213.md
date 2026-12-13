# Research process amendment: December 13, 2026 (long-short usability book)

**Approved by the owner on 2026-12-13; in force once merged to main.** Narrow amendment to
D5 (usability rule) and D2 (idea card item 10) of the
[amendment of December 12, 2026](RESEARCH_PROCESS_AMENDMENT_20261212.md). Paper account only.

**Why.** All six cards of the first slate failed Gate 1 under blind review on 2026-12-13.
One stated reason: the usability rule scored only "long book minus beta x IWM", while much
of the published anomaly return sits on the short side. The owner permits shorting
(2026-12-07) and approved a declared long-short book on 2026-12-13. Author and reviewer
also found card item 10 ambiguous.

## What changes

1. **Long-short book, declared alternative.** The long-minus-IWM book stays the default.
   A card may instead declare, on the card and in the contract before registration, a
   book = long leg minus short leg, dollar-neutral at each rebalance, returns per unit of
   long-leg notional (the default book is also one unit long against one unit short, so
   the 2% hurdle compares like with like). A residual IWM hedge only if declared before
   registration, with beta 1 or beta estimated on 1998-2004 data only, IWM costs included.
   Without a declared hedge, the mean and lower bound are computed both raw and minus
   beta-hat x IWM (full-sample slope, reported); the lower of each governs.
2. **Deciding test, unchanged in kind.** The one full-sample characteristic-matched test at
   the 1.25th-percentile lower bound (D4, D5 items 1-2; Holm across declared variants).
   Each leg is matched inside its own eligible universe; the statistic is long-leg excess
   minus short-leg excess over matched stocks, per unit of long-leg notional, net of both
   legs' per-side costs and the borrow fee at the contract's stress tier.
3. **Short-leg eligibility,** at each rebalance from data before the rebalance session:
   domestic common stock inside the top 1,000 by 63-session average dollar volume, ranked
   among the domestic common stocks of the price file before any price floor (D9's ranking
   wording); prior close at least $5; at least 252 sessions of price history; not in the
   long leg. Reasons: borrow supply is thin for small, newly listed names; the broker's
   short maintenance is 100% under $5 (at $5 or more, the greater of $5 a share or 30%);
   252 sessions also feeds the matched benchmark's prior 12-month return. The contract's
   sizing checks maintenance margin for both legs. A long-short hypothesis uses the 2026
   block (D9) only if its registered rules keep both legs outside the top 500 at every
   rebalance; otherwise its out-of-time check uses outcomes after 2026-12-08 only.
4. **Pessimistic cost tier:** each leg's own per-side cost on both legs; a stock-borrow
   fee of at least **1% a year of short notional** (or the card's higher cited figure);
   **no rebate** credited on short-sale proceeds; margin interest on any overnight debit
   the contract's sizing implies, at no less than the broker's published standard margin
   rate on the card's date. The contract states equity per unit of long-leg notional, at
   least 1.0 (Regulation T: 50% initial on each leg); at 1.0 a dollar-neutral book needs
   no debit, so financing is charged only where sizing or timing creates one.
   The contract's delisting-return rule is pessimistic for each side separately: an
   assumed negative delisting return is never credited as a gain to the short leg.
5. **Thresholds unchanged:** mean net at least 2% a year and one-sided 10% lower bound
   above zero; the owner may decline a pass, never trade a fail.
6. **The card must state:** historical borrow availability is unobservable in the data on
   hand; shortability must be confirmed on the paper account before any use.
7. **Reported, not deciding:** each leg's result separately, and the borrow fee at which
   the book's mean net falls to 2% a year.
8. **Item 10 clarified** (Edit 2).

**The 1% floor is a judgement.** It equals the cost if a fifth of the short leg were
specials at D'Avolio's 4.30% and the rest general collateral at 0.17%: 0.2 x 4.30 +
0.8 x 0.17 = 1.0%. That mixes two sources: D'Avolio's specials share was 9%; the 20% is
Drechsler and Drechsler's high-fee share. The liquid, easy-to-borrow segment should sit
below it; the floor covers what history cannot show, and item 7's break-even fee shows
how much the result depends on it.

**Sources** (retrieved 2026-12-13): [P] read; [S] search summary.
- [P] D'Avolio (2002), "The Market for Borrowing Stock", JFE 66, abstract: 91% of borrowed
  stocks general collateral at 17 bps a year on average; 9% specials averaging 4.30%.
  https://www.aqr.com/insights/research/journal-article/the-market-for-borrowing-stock
- [S] Drechsler and Drechsler (2014), abstract via a fetch tool's paraphrase, NBER w20282: eight large anomalies
  largely vanish in the roughly 80% of stocks with low short fees and are amplified in
  high-fee stocks. https://ideas.repec.org/p/nbr/nberwo/20282.html
- [P] Alpaca, "Margin and Short Selling" (page dated 2026-12-09): shorts limited to
  easy-to-borrow names (locate needed otherwise), easy-to-borrow borrow fee zero; standard
  margin rate 6.75% a year on overnight debit; Reg T 50% initial; short maintenance 100%
  under $5, else the greater of $5 a share or 30% (re-checked). No statement on a rebate. https://docs.alpaca.markets/docs/margin-and-short-selling

## Edit 1: `config/research_reset.json`

Before: `research_process` had no `amendments` key; `benchmark.usability_rule` ended at
`"owner_may_not_trade_a_fail": true`; `confirmation.optional_designs_if_declared` ended
at `"shrinkage_reported_beside_lower_bound"`. After: `research_process.amendments` holds
one entry (date, this record, scope); `usability_rule` gains `"default_book":
"long_minus_iwm"` and `long_short_alternative` with keys `added`, `record`,
`requires_declaration_on` (`idea_card`, `contract_before_registration`), `book`,
`residual_iwm_hedge`, `deciding_test`, `short_leg_eligibility`, `d9_pre_holdout_block`,
`maintenance_margin_check`, `delisting_return_rule`, `pessimistic_costs`
(`trading`, `borrow_fee_floor_per_year_of_short_notional: 0.01`, `short_proceeds_rebate:
"none credited"`, `margin_financing`, `sources`), `thresholds: "same as the default
book"`, `reported_not_deciding`, `card_must_state`; the designs list gains
`"declared_long_short_book"`. The values state items 1-7 above; the exact after-text is the file itself. No existing key or value
changes.

## Edit 2: `docs/research/IDEA_CARD_TEMPLATE.md`

- Item 1 before `holding period, long/hedged)`; after `holding period, long/hedged/long-short)`.
- Item 4 adds: `long-short: the short leg's segment within the short-leg eligibility rule`.
- Item 6 adds: `long-short: borrow fee (pessimistic at least 1% a year of short notional),
  rebate (none in pessimistic), margin rate and debit (public sources)`.
- Item 10 keeps its line and adds: "Central = prior_c x power_c + (1 - prior_c) x 0.0125,
  where prior_c is the prior that the decayed central effect is real and power_c =
  Phi(m - 2.24) (Phi(m - 2.50) with two declared variants, Phi(m - 2.64) with three),
  m = (effect - costs) x sqrt(years) / noise, all yearly figures at central inputs
  (Appendix B of the 2026-12-12 proposal). Pessimistic = the same formula at the
  pessimistic effect, costs and noise, with the prior that an effect at least that large
  is real. Governing = the lower of the central and pessimistic figures; the gates use
  the lower of the author's and the reviewer's (item 14)."
- Item 13 before `usability rule (D5) and what a pass`; after `usability rule (D5) and its
  book; what a pass`.
- New closing paragraph: declaration before registration, the required borrow statement,
  the two reported-only figures, and a pointer to `long_short_alternative`.

Check against the proposal: central and the 0.0125 term match Appendix B (Track A,
pi_post = pi). 2.50 follows from the proposal's own rule (Bonferroni bound on Holm at
0.0125: z(0.0125/2) = 2.50, as z(0.0125/3) = 2.64). The proposal never says which figure
governs; the pessimistic one is not always lower, because its prior is higher.

## Edit 3: `docs/RESEARCH_RESET.md`

Before: "a hedged-book rule fixed in the contract decides whether a pass is worth
trading." After: the same, then ": long book minus IWM by default, or, since the
amendment of December 13, 2026, a dollar-neutral long-short book declared on the card and
in the contract before registration, with the same thresholds." `AGENTS.md` is not edited:
it does not state the usability rule, and it already points to the policy file.

## Edit 4: `tests/config/test_research_process_policy.py`

Three tests pin: default book, beta and thresholds unchanged; the long-short book needs
both declarations, keeps the thresholds, the eligibility rule, borrow floor, no-rebate,
the raw and beta-hat x IWM check, net-of-cost deciding test, D9 condition, per-side
delisting rule, reported-only figures and the two card statements, and this record
exists; the designs list entry `declared_long_short_book`; gates 0.10/0.25, decay factors,
quantile 0.0125, the yearly limit of 4, exploration not active, `unregistered_search`
paused.

## Added on review; owner to confirm at merge

1. Item 10: governing = the lower of the central and pessimistic figures (not the
   pessimistic figure alone); two-variant threshold 2.50 added.
2. The 1% borrow floor kept and labelled a judgement; each leg's result and the
   break-even borrow fee are reported, not deciding.
3. The contract's sizing checks maintenance margin for both legs (rationale corrected
   from the broker page).
4. Delisting returns pessimistic for each side separately.
5. Design-list entry named `declared_long_short_book`.
6. Deciding test at the stress tier, with borrow. Stricter than the long-book habit (D5
   item 2: lower bound at the contract's primary tier, mean at its stress tier).

Not adopted: requiring the long leg alone to show an effect; per-leg reporting covers it.

## What does not change

`enabled` (true), `paused_work`, `allowed_work`, holdout dates, consumed budgets, gate
thresholds, decay factors, the yearly test limit, D6 (not active), the real-money gate
text (O7's gap, "exposure-matched SPY", fits a long-short book no better) and every
`AGENTS.md` section 8 prohibition. No retired hypothesis is reopened. The six failed cards
are not re-scored; a new card is a new idea.

## Risks

- **Unobservable borrow.** No historical borrow, locate or short-interest data is on hand;
  the liquidity and price filters are a proxy. Anomaly returns concentrated in high-fee
  names may vanish in this segment (Drechsler and Drechsler); a card should say why its
  short-leg effect survives there.
- **Squeeze and recall.** Shorts can be recalled or squeezed, losses are unbounded, and
  daily data hide forced buy-ins.
- **Cost uncertainty.** Borrow fees and margin rates change; the 1% floor is a judgement
  from 2002-era fees and one abstract. Paper fills do not show borrow costs.

## Rollback

Revert the commit. The new keys are read by no code; `enabled` stays true either way.
A contract registered under this amendment keeps its registered terms.
