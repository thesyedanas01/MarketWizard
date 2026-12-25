# Discovery engine: plan

**Question.** Can an AI, given only OHLCV history and no trading strategy, discover rules for NQ, ES and YM that still make money on years it has not seen?

**Status:** steps 1 and 2 of section 10 are built: the data and the scrambler (`src/market.py`), the rule language and its scoring (`src/rules.py`). No search has been run, on real or scrambled data.

## 1. What decides the design

| Fact | Source | Consequence |
|---|---|---|
| 3,461 usable trading days from June 2010 to 2023, and the three indices mostly move together | our data | Data is scarce, not computing power. The engine must be simple and hard to fool |
| A perfectly known rule with a Sharpe ratio of 0.9 passes a five-year test 52% of the time, and an eleven-year test 85% of the time | calculated: Sharpe x square root of years | The test must use as many unseen years as possible, and must state what it could have missed. This is why 2010-2016 was added |
| Testing 50,000 random formulas on the full history takes about 6 minutes on the laptop, using four cores | measured | One search is cheap, hundreds of them are not. The number of formulas and repeat runs has to be chosen with care |
| Models that predicted every minute with a fixed target found nothing tradable | [PLAN.md](PLAN.md), section 13 | Learn from profit, and let the engine choose when to trade and how long to hold |

## 2. Overview

```
raw OHLCV -> 30-minute grid -> SEARCH -> ARCHIVE of different rules -> LUCK FILTER -> ENSEMBLE -> long / short / flat
                                  ^                                        ^
                       fake data with hidden patterns           scrambled data with none
                       (can it find a real one?)                (what does luck look like?)
```

The unit being tested is the **whole process**, not one formula. Each year the process searches the past, builds its rules, and trades the next year.

## 3. What the engine sees and does

- **Data:** open, high, low, close and volume of NQ, ES and YM in 30-minute candles built from the 1-minute data, plus the clock. No indicators and no strategy concepts.
- **Day:** 18:00 to 16:00 New York time, 44 candles. The hour after 16:00 is left out because its trading hours changed in 2012, 2015 and 2021.
- **Dropped days:** 27, where a market has holes between 9:30 and 13:00, mostly gaps at the data vendor.
- **Decision:** every 30 minutes of that day: long, short or flat, for each index. Filled at the next 1-minute open. Always flat by 16:00.
- **Holding time:** not set by us. A position lasts for as long as its rule stays true.
- **Costs:** left out of the score and of the pass mark. The engine looks for patterns, whether or not they are large enough to trade. The result after costs (2 ticks of slippage and $4.50 per round trip) is reported next to it.
- **Mirror rule:** every rule is applied to the market and to its upside-down copy. The first gives longs, the second gives shorts. A rule cannot win just because the market rose. The price of this is that a pattern that only works in one direction is harder to find.

## 4. The search

A rule is a small program such as `A > B and C > D`. The engine writes A, B, C and D itself from general pieces:

| Pieces | Examples |
|---|---|
| Raw series | open, high, low, close, volume, minute of day, the same for the other two indices |
| Over recent candles | average, highest, lowest, spread, change, over 1 to 96 candles |
| Over the same time on earlier days | the same operations, over 2 to 20 days |
| Since a moment today | value at, or highest, lowest, average since, any half hour. The engine picks the time |
| Arithmetic | add, subtract, multiply, divide, absolute value, minimum, maximum |

- **Units are checked:** a price can be compared with a price, never with a volume. This removes meaningless formulas.
- **Causal by construction:** no piece can reach forward in time. Tests will replace the future with noise and require identical output.
- **Method: genetic programming with a diversity archive.** Formulas are combined and mutated. Instead of one winner, the engine keeps the best rule in each niche: trades with or against the last move, short or long holds, rare or frequent, and time of day.
- **Score:** strength of daily profit (mean over its uncertainty), in the worst part of the training years as well as overall, minus a penalty for length. At most 15 pieces per rule.
- **Fixed budget:** 50,000 formulas per search. Searching more also finds more luck, so the budget is part of the design. The longer history makes each search slower, so the budget is settled, once, after the evaluator is timed and before the gate is run.

### Why this method

| Alternative | Why not first |
|---|---|
| Reinforcement learning and GFlowNets (AlphaGen, [AlphaSAGE](https://arxiv.org/abs/2509.25055)) | Reported on daily data for large groups of stocks. Their strength is searching efficiently, and our search is already cheap. Worth comparing later |
| A large language model that proposes formulas | It has already read about known strategies and about 2017-2023. It would be remembering, not discovering |
| A transformer predicting the next candle | Tried here, and tested by others on NQ and ES ([preprint](https://arxiv.org/abs/2611.12141)). No useful direction skill |
| A neural network trained on profit ([Deep Momentum Networks](https://arxiv.org/abs/1904.04912)) | A serious rival. It is step 6 |

Formula search is also the only one whose discoveries can be read and explained. A recent [survey](https://arxiv.org/abs/2608.01789) does not rank these methods. It names unreliable scoring as the most urgent problem, which is what sections 5 and 6 address.

## 5. Telling discovery from luck

1. **Scrambled markets.** Every 30-minute candle is randomly turned upside down, for all three indices together, and the prices are rebuilt. Volatility, volume, time of day and the link between the indices survive. Any pattern in direction is destroyed.
2. **Luck filter.** The same full search is run on scrambled copies of the training years. A rule is kept only if it scores above the 95th percentile of the *best* rules found there.
3. **Ensemble.** Up to 10 surviving rules that behave differently, equally weighted. If none survives, the answer is flat.

## 6. Proving the engine before using it

**All building and tuning happens on scrambled data. The real market is not looked at until the engine is frozen.**

Known patterns are planted in scrambled data at Sharpe ratios of 0.5, 1, 1.5, 2 and 3:

- continuation after an unusually large move
- reversal after an earlier high or low is broken
- the day's move so far continuing at a certain time of day. A drift that always points the same way is left out, because the mirror rule cancels it
- a move that only follows unusual volume
- one pattern the engine's pieces cannot express exactly

**Gate, to be passed before real data:**

- with nothing planted, the whole process passes the final test in at most 5% of runs
- with a Sharpe 2 pattern planted, it passes in at least 80%
- the detection rate at every strength is reported, so a negative result has a meaning

At most three engine versions. If none passes, the method cannot answer the question with this much data, and that is the finding. The choice then is more markets or stopping.

## 7. The real test, run once

| Search on | Trade |
|---|---|
| June 2010 to 2012 | 2013 |
| June 2010 to 2013 | 2014 |
| one more year each time | ... |
| June 2010 to 2022 | 2023 |

Eleven unseen years in total. 2010-2016 has never been looked at in this project, so the results for 2013-2016 are also shown separately.

**Pass mark, both needed:**

- average daily profit over 2013-2023 above zero, with the whole 95% range above zero
- better than 95% of complete runs on scrambled markets

**The hidden answer key.** A published momentum rule makes money on 2017-2023 in our own check (Sharpe 0.90 after costs, +0.41 to +4.29 basis points a day). The engine is not told about it. Afterwards we measure whether its rules behave like it.

| Outcome | Meaning |
|---|---|
| Passes, behaves like momentum | the AI rediscovered a known edge by itself |
| Passes, behaves differently | a possible new edge |
| Fails, though the gate was passed | no edge strong enough for the engine to detect. Section 6 says how strong that is |

**After a pass:** one run on January 2024 to June 2025 as a sanity check, then live paper trading. That period is short, so even a real edge of momentum's strength would clearly pass only about 20% of the time. It can raise doubts but cannot prove the edge.

## 8. Then

- **Step 6, neural rival.** A small causal network on the same raw candles, trained directly on profit, with the same mirror rule, gate and test. It counts as a second attempt and is reported as one.
- **Live loop.** Search again every year, as in the test. Drop a rule when its live result falls below the worst 5% of what its history allows. Record every call before its outcome.
- **Confidence.** The share of rules that agree, converted to a probability using past unseen years only.
- **Dashboard.** Long, short or flat, confidence, and the rule in plain words. Built only if something passes.
- **More markets.** Gold, oil and bonds would add more independent evidence than any change to the model. They need new data.

## 9. Known limits

- A pass shows a pattern, not a profitable one: without costs in the score, the engine may prefer rules that trade often for less than a tick. Only the result after costs says whether it can be traded.
- Costs weigh more in the early years: a round trip cost 1.2% to 4.1% of a typical day's range (yearly medians) in 2010-2016, against 0.2% to 1.4% in 2020-2023. An edge that is real today may not have paid then.
- 2017-2023 has been studied before in this project. The half-hour decisions and open-ended holding were chosen after seeing the momentum result, so finding momentum is less surprising than it would be otherwise.
- A related project has already used 2024 and 2025. Only new live data is a fully clean test.
- The choice of pieces is itself human knowledge, though far less than a strategy.
- A discovered edge can fade like any other.

## 10. Build order

1. Data grid, cost model and the scrambler, with tests
2. Formula language and fast evaluator, with lookahead tests
3. Search and archive
4. Planted patterns and the gate
5. Freeze, commit, then the real test, once
6. Neural rival
7. Live loop and dashboard, only after a pass
