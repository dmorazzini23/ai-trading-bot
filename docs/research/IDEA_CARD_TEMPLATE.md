# Idea card template

```text
IDEA CARD <id> v1 <date> author: <...> reviewer: <...>
1  Rule in one sentence (signal, entry, exit, holding period, long/hedged/long-short)
2  Mechanism; who is on the other side; why it survives at this account size
3  Evidence labelled [P] read / [S] summary / [M] memory; publication year;
   post-publication or out-of-sample estimate if one exists
4  Segment: filters, price and dollar-volume floors, capacity per position;
   long-short: the short leg's segment within the short-leg eligibility rule
5  Effect after decay: central __, pessimistic __ (sources)
6  Costs per side for that segment: central __, pessimistic __ (public sources);
   long-short: borrow fee (pessimistic at least 1% a year of short notional),
   rebate (none in pessimistic), margin rate and debit (public sources)
7  Events a year, holding period, concurrent positions, years available
8  Noise: stock-level and style daily sd; expected dependence (D6)
9  Track (A literature / B novel); deciding test and threshold
10 Pass probability: central, pessimistic, prior on pessimistic, governing
   Central = prior_c x power_c + (1 - prior_c) x 0.0125, where prior_c is the prior that
   the decayed central effect is real and power_c = Phi(m - 2.24) (Phi(m - 2.50) with
   two declared variants, Phi(m - 2.64) with three), m = (effect - costs) x sqrt(years)
   / noise, all yearly figures at central inputs (Appendix B of the 2026-12-12 proposal).
   Pessimistic = the same formula at the pessimistic effect, costs and noise, with the
   prior that an effect at least that large is real. Governing = the lower of the central
   and pessimistic figures; the gates use the lower of the author's and the reviewer's
   (item 14).
11 Overlap with consumed, closed, shelved or drafted ideas; 2026 inspiration? (D9)
12 Datasets and qualification records (D3); downloads needing the owner's word
13 Build days; usability rule (D5) and its book; what a pass is worth in dollars
14 Reviewer's blind figure; GOVERNING = min(author, reviewer)
```

Commit the card before any data look. Never edit it after a data look; a new card is a new idea.
The reviewer computes the pass probability before seeing the author's figure. While the
exploration track is not active, Gate 1 unlocks building data tools only.

A long-short book (amendment of 2026-12-13) must be declared on the card and in the
contract before registration, and the card must state: "Historical borrow availability is
unobservable in the data on hand; shortability must be confirmed on the paper account
before any use." Each leg's result and the borrow fee at which the book's mean net falls
to 2% a year are reported, not deciding. Terms: `research_process.benchmark.usability_rule.long_short_alternative`
in `config/research_reset.json`.
