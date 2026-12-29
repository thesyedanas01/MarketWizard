# New plan

Written on 29 December 2026, after the first five steps of [STEPS.md](STEPS.md). It says where the shortcoming lies, with numbers, and what changes. Where the two differ, this file counts. Everything here was measured on fake markets. The real market's direction has not been looked at.

**The goal is the same:** an AI that finds its own edge in raw price and volume, says long or short for NQ, ES and YM with a confidence score, and has proven it on years it has not seen. Costs are not part of the goal. They are reported next to it.

## 1. In short

Two different things hold us back, and until now we worked on only one of them.

1. **The method is not good enough yet.** For strong patterns (Sharpe 2) the data would allow nearly 100% passes. We reach about 50%.
2. **The data is not wide enough for weak patterns.** For weak ones (Sharpe 1), which are more likely in reality, even a perfect method could prove only about one in six. NQ, ES and YM move so much alike that they count as **1.07 independent markets**, not three.

No network, however large, can fix the second one. **More independent markets can.** That is the main change.

## 2. What the outputs say

| Output | Number | Meaning |
|---|---|---|
| Random rules, full exam | 45% passes at Sharpe 2, 7.5% at Sharpe 1 | the mark to beat, and a warning about weak patterns |
| No network, raw past moves | finds 0.32 | a network is worth having (0.63 on the same markets) |
| Network trained on one market | about 10 on learned years, about 0 on unseen years | it memorises |
| Tiny, small, medium reader | sees 1.07, 1.15, 1.18. Finds 0.63, 0.63, 0.53 | size is not the bottleneck |
| By kind of pattern | nearly blind to 3 of 10 kinds, at every size | gaps in what it practised, not in its capacity |
| Four other last layers | none better | the last layer is not badly built. It has too little evidence |
| Random rules, year by year, Sharpe 2 patterns | 0.59 in 2013, 0.83 in 2023 | more years help, but slowly |

### How much could any method find?

A perfect learner has to pick the one true pattern among many that are only luck. Share of runs in which it passes our mark ([calculation](research/limits.py), simplified, no market data):

| Patterns to choose from | Sharpe 0.5 | Sharpe 1 | Sharpe 1.5 | Sharpe 2 |
|---|---|---|---|---|
| 1 (already known) | 18% | 84% | 100% | 100% |
| 10 | 8% | 58% | 98% | 100% |
| 100 | 4% | 39% | 91% | 100% |
| 1,000 | 1% | 16% | 78% | 99% |

- **At Sharpe 2 the limit is the method.** There is a lot of room above our 50%.
- **At Sharpe 1 the limit is the evidence.** Searching widely, which is what discovery means, makes it worse.
- How many patterns our methods really choose from is not known. 1,000 is an assumption. The direction of the result does not depend on it.

### What more independent markets would do

The same perfect learner with 1,000 patterns, when several independent markets share the pattern:

| Markets | Sharpe 0.5 in each | Sharpe 0.75 in each | Sharpe 1 in each |
|---|---|---|---|
| 1 (what we have) | 1% | 3% | 13% |
| 2 | 2% | 20% | 66% |
| 4 | 13% | 76% | 99% |
| 8 | 66% | 100% | 100% |

**Our own laptop network shows the same** ([test](research/breadth.py), 40 hidden patterns of Sharpe 1, four independent fake markets):

| | Finds | Passed |
|---|---|---|
| Learn from one market, trade that one | 0.19 | 14% |
| Learn from four, trade one | 0.31 | 20% |
| **Learn from four, trade all four** | **0.62** | **48%** |

The gain of 0.44 has an uncertainty of 0.06. No other change so far comes close.

### Are real patterns shared between markets?

Not known for ours, and this is the weak point of the idea. There is good evidence that some are: [one study](https://pure.eur.nl/en/publications/hedging-demand-and-market-intraday-momentum/) of more than 60 futures on stocks, bonds, commodities and currencies found the same intraday pattern in all four groups. A known neural network for futures was trained on [88 contracts at once](https://arxiv.org/abs/1904.04912), not on three. A pattern that exists only in stock indices would gain nothing from other markets, so section 4 tests that case as well.

## 3. What stays

- Raw price and volume only. No strategy and no indicator from us.
- Learn to read on fake markets first, then learn what pays in a small last layer of 128 numbers.
- Walk-forward from 2013 to 2023, the same pass mark, 2024 on locked, one real test.
- At most 5% false passes, at least 80% passes for the patterns the exam promises to find.
- Every experiment is written down, one change at a time.

## 4. What changes

### A. Five groups of markets instead of one

| Group | Markets | |
|---|---|---|
| Stock indices | NQ, ES, YM | have |
| Government bonds | ZN, ZB, ZF | new |
| Metals | GC, SI, HG | new |
| Currencies | 6E, 6B, 6J | new |
| Energy | CL, HO, RB | new |

- **Three per group,** because the reader always reads three related markets. So it can stay as it is.
- All are in the same Databento dataset we already use, and trade nearly around the clock. Their exact hours and roll months must be checked first: ours are written for quarterly index contracts.
- **They are not fully independent.** The effective number is measured before anything is built on it.
- The goal does not change: the calls that count at the end are those for NQ, ES and YM. The other groups are teachers and witnesses.

### B. The last layer learns from all groups

It learns one shared answer from all groups, and may move away from it for a single group only as far as that group's own evidence goes. How strongly it is held to the shared answer is chosen on practice markets, between "all the same" and "each on its own".

### C. A second exam

The first exam hides patterns in one group only. The second one hides them in five.

| | Exam 1 (done) | Exam 2 |
|---|---|---|
| Groups | 1 | 5, each with its own coin flips |
| Strength in each group | 0.5 to 3 | 0.5, 0.75, 1, 1.5 |
| Where the pattern is | indices | in all groups, in three of five, or only in the indices |
| Nothing hidden | 200 | 200 |
| Gate | 80% at Sharpe 2 | **80% at Sharpe 1 when all groups share it**, at most 5% false passes, better than random rules |

This is not a lower bar. The pass mark is the same, and the hidden patterns are half as strong. Results for the other two cases are reported, so it is known what the method would miss.

**Two results are judged in the real test:** all groups together, which shows whether the pattern is real, and NQ, ES and YM alone, which is what the dashboard would show. Because these are two chances, both marks become stricter before the lock.

### D. The reader

Round one is ready on Kaggle: practice drawn by the computer, a look back at earlier days, livelier markets. It repairs the blind spots. Then the 5-minute detail inside each half hour. Larger sizes only at the end, always with 128 numbers for the last layer.

### E. Rule evolution runs in parallel

It no longer waits for the network. It needs only the laptop's processor, uses the same groups and the same exam, and is the second independent chance. It starts with the gap in the language: a rule must be able to name the market it means.

## 5. Order and dates

| When | What | Done when |
|---|---|---|
| until 3 January | Reader, round one, on Kaggle. Names for markets in the rule language. Price of the new data looked up | the changes are kept or dropped, and the price is known |
| until 8 January | New data downloaded and built, one group at a time, because the disk has only 11 GB free | same checks as for the indices: rolls, holes, hours. Effective number of independent markets known |
| until 12 January | Fake markets and last layer for five groups | tests pass, and the gain of section 2 is seen again with the real correlations between groups |
| until 15 January | Exam 2 built, and taken by random rules | the new mark to beat is known |
| until 22 January | Reader, round two (5-minute detail), then sizes. First version of rule evolution | one design each, chosen on practice markets |
| until 5 February | Both methods take exam 2 | passed or not |
| **10 February** | **Lock**, with a full rehearsal | |
| after that | Real test, once. Then January 2024 to June 2025, live paper trading, dashboard | |

## 6. Decisions fixed in advance

| If | Then |
|---|---|
| The reader sees 1.4 or more after round one | go on as planned |
| 1.2 to 1.4 | one more round on its practice |
| below 1.2 | rule evolution becomes the main method, the network second |
| The new data costs more than we want to pay | two groups instead of four: bonds and currencies. Without any, we stay with the indices and say openly that only strong patterns can be found |
| The groups count as fewer than 2.5 independent markets | other markets are looked for before exam 2 is built |
| No method passes exam 2 by 5 February | the real market is not touched. The result is the engine and its measured limits |

## 7. What can still go wrong

- **Real patterns may not be shared.** Then breadth does not help, and only strong patterns in the indices can be proven.
- **There may be no pattern strong enough.** No plan changes that. This one makes the answer mean more: a "no" would then also cover weaker patterns, as long as they are shared.
- **The limits in section 2 are simplified.** Real patterns resemble each other and fade. The numbers show the direction and rough size, not exact chances.
- **More data means more work:** other hours, other roll months, holes. A mistake there looks like a pattern. So every group passes the same checks as the indices before it is used.
