# New plan

Written on 29 December 2026, after the first five steps of [STEPS.md](STEPS.md). It says where the shortcoming lies, with numbers, and what changes. Where the two differ, this file counts. The methods were measured on fake markets only. The real market's direction has not been looked at.

**The goal is the same:** an AI that finds its own edge in raw price and volume, says long or short for NQ, ES and YM with a confidence score, and has proven it on years it has not seen. Costs are not part of the goal. They are reported next to it.

## 1. In short

Two different things hold us back, and until now we worked on only one of them.

1. **The method is not good enough yet.** For strong patterns (Sharpe 2) the data would allow nearly 100% passes. We reach about 50%.
2. **There is too little evidence for weak patterns.** For weak ones (Sharpe 1), which are more likely in reality, even a perfect method could prove only about one in six. NQ, ES and YM move so much alike that they count as **1.07 independent markets**, not three.

No network, however large, can fix the second one. The first version of this plan wanted to add bonds, metals, currencies and energy. That is not possible: **only NQ, ES and YM are available.** So the extra evidence has to come from the one-minute data we already have.

**The main change: decide every 5 minutes instead of every 30.** That gives 264 decisions a day instead of 44, so a smaller skill is enough to be proven.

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

### What more decisions would do

Sharpe ratio of the same small skill at different speeds ([measured](research/more_bets.py) on ES, 2013 to 2023, using only the size of the moves, never their direction):

| Decide every | Decisions a day | Right 50.2% of the time | 50.5% | 51% | 52% | Needed for Sharpe 2 |
|---|---|---|---|---|---|---|
| 30 minutes (now) | 44 | 0.23 | 0.59 | 1.17 | 2.34 | 51.7% |
| 15 minutes | 88 | 0.33 | 0.83 | 1.65 | 3.31 | 51.2% |
| 10 minutes | 132 | 0.40 | 1.01 | 2.01 | 4.03 | 51.0% |
| **5 minutes** | **264** | **0.57** | **1.42** | **2.84** | **5.67** | **50.7%** |

- **Being right 51% of the time** is worth Sharpe 1.2 at 30 minutes and 2.8 at 5 minutes. In our exam, random rules pass 7.5% of the patterns at Sharpe 1 and 45% at Sharpe 2.
- **The exam does not get easier.** A Sharpe 2 pattern is as hard to find as before. What changes is how small a skill reaches Sharpe 2.
- **The weak point:** the table assumes the same skill at every speed. Whether real 5-minute moves are as predictable as half-hourly ones is not known, and fake markets cannot tell. Only the real test can.

### Why not other ways

| Idea | Decision |
|---|---|
| Other markets | the best way on paper: our laptop network went from 14% to 48% passes with four independent fake markets ([test](research/breadth.py)). Not available to us |
| Years before 2010 | not in our data |
| Counting NQ, ES and YM as three | they are nearly one market, so this would only make us feel safer |
| The indices against each other, such as NQ against YM | worth having, see section 4 C |

## 3. What stays

- Raw price and volume of NQ, ES and YM only. No strategy and no indicator from us.
- Learn to read on fake markets first, then learn what pays in a small last layer of 128 numbers.
- Walk-forward from 2013 to 2023, the same pass mark, 2024 on locked, one real test.
- At most 5% false passes, at least 80% passes at Sharpe 2, better than random rules.
- Every experiment is written down, one change at a time.

## 4. What changes

### A. A decision every 5 minutes

- **Why 5.** It gives the most decisions of the speeds we measured. 10 minutes was the first choice, because it needs half the computing time. The change was made on 29 December 2026, before any real result, and the speed is not changed after one.
- **The price of it:** more computing time, and at this speed jumps between buying and selling price can look like a pattern. The one-minute wait below is the protection.
- **Slower patterns are not lost.** A position can be held over many decisions, so what works over half an hour or a day can still be learned.
- **Safety:** a position starts one full minute after the candle it was decided on, so a price that merely bounces back is much harder to earn. **Built and tested** (`src/crossed.py`).
- **Fake markets** turn each 5-minute candle upside down instead of each half hour. All tests against looking into the future are repeated at the new speed.

### B. Seven candle sizes at once

At every decision the network sees the candles of all sizes as they stand at that minute:

| Size | 1 minute | 5 minutes | 15 minutes | 1 hour | 4 hours | 1 day | 1 week |
|---|---|---|---|---|---|---|---|
| Candles shown | 30 | 36 | 32 | 48 | 24 | 20 | 8 |
| Reaches back | half an hour | 3 hours | 8 hours | 2 days | 4 days | a month | 2 months |

- **Why:** how a large candle opens, stretches and closes may affect the small ones. In one long row of small candles this is hard to notice. The same half hour on earlier days was one of the blind spots.
- **It is still raw data.** All sizes are built from the same one-minute candles. We do not tell the network which size matters or how they are linked. It adds no new evidence, but makes some patterns easier to see.
- **The danger is the unfinished candle.** At 10:20 the day has no close yet. It is shown only as far as it has come, together with how far that is. Tests change everything after a decision and check that nothing the network sees changes. **Built and tested** (`src/timeframes.py`).
- **It replaces the round with 5-minute detail** and most of the long memory.
- **Practice patterns of this kind are built** (`src/crossed.py`). A finished or still open large candle (15 minutes to 1 week) decides what happens next, alone or together with a small candle (1 minute to 1 hour). We chose the building blocks, such as "closed near its high" or "broke the candle before and came back". The computer draws the combination, the hours and the direction, so nothing says which of them is true in the real market.
- **Checked:** 378 such patterns, followed through four fake markets with nothing hidden, had an average Sharpe ratio of 0.015, with an uncertainty of 0.016. So there is nothing to earn unless something was hidden.
- **The exam gets its own patterns of this kind,** not these.
- **It has to earn its place.** It is compared with 5-minute candles only, on the same practice markets.
- **Weekly candles are context.** There are only about 700 weeks, so a pattern that lives in weeks alone can hardly be proven.

### C. The indices against each other

Half-hourly, the move of NQ against YM has almost no connection with the move of all three together (correlation -0.02), and it carries 0.56 of the risk of a single index.

- **It is a second place where a pattern can live.** It is not more evidence for the same pattern.
- The model already gives a separate position for each index, so it can trade this. But it was never practised, and "the indices disagree" is one of the blind spots.
- So practice and exam get patterns that move one index against another. In practice, about three in ten of the drawn patterns do.

### D. The exam, rebuilt at the new speed

Same size, same strengths, same pass mark, new markets. The ten kinds of pattern stay, two about one index against another and two about large candles deciding small ones are added, and random rules take it first. Their old 45% no longer counts, because it was measured at 30 minutes.

### E. The reader

Round one is ready on Kaggle: practice drawn by the computer, a look back at earlier days, livelier markets. **It is still worth running.** It answers what to practise, and that does not depend on the speed. Then the change to 5 minutes and seven candle sizes. Larger sizes, including large, come at the end, always with 128 numbers for the last layer.

### F. Rule evolution runs in parallel

It no longer waits for the network. It needs only the laptop's processor, takes the same exam, and is the second independent chance. It starts with the gap in the language: a rule must be able to name the index it means.

### What it costs in time

Rough, six times the measured half-hourly times. It may turn out lower: with seven candle sizes the network sees everything it needs at each decision, so it does not have to read every candle in a row. This is measured first:

| | 30 minutes | 5 minutes |
|---|---|---|
| Random rules, full exam, laptop | about 3 hours | about 18 hours, over two nights |
| Train tiny, on a T4 | 6 minutes | about 35 minutes |
| Small | 25 minutes | about 2.5 hours |
| Medium | 2 hours | about 13 hours, two Kaggle sessions |
| Large | about 10 hours | about 60 hours: two weeks' allowance |

Averaging ten networks is realistic up to small. Of medium and large only one to three can be trained.

## 5. Order and dates

| When | What | Done when |
|---|---|---|
| until 3 January | Reader, round one, on Kaggle. 5-minute decisions, fake markets and practice patterns (done). Names for the indices in the rule language | the changes are kept or dropped, and all tests pass at the new speed |
| until 8 January | New exam built, and taken by random rules | the new mark to beat is known, at most 5% false passes |
| until 15 January | Reader at 5 minutes, with one candle size and with seven. First version of rule evolution | one reader design chosen on practice markets |
| until 22 January | Sizes from tiny to large | one size chosen, and 80% of 200 new practice markets passed at Sharpe 2 |
| until 5 February | Both methods take the exam | passed or not |
| **10 February** | **Lock**, with a full rehearsal | |
| after that | Real test, once. Then January 2024 to June 2025, live paper trading, dashboard | |

## 6. Decisions fixed in advance

| If | Then |
|---|---|
| The reader sees 1.4 or more after round one | go on as planned |
| 1.2 to 1.4 | one more round on its practice |
| below 1.2 | rule evolution becomes the main method, the network second |
| At 5 minutes the reader finds clearly less than at 30, for patterns of the same Sharpe ratio | the reasons are looked for on practice markets once. If that does not help, we go back to 10, then 30 minutes, still before any real result |
| A size is too slow for the free GPU time | the next smaller one is used |
| No method passes the exam by 5 February | the real market is not touched. The result is the engine and its measured limits |

**Result of round one** (29 December 2026, [experiments 11 to 15](reports/experiments.md)): the best reader sees **1.18**, just below 1.2, and finds 0.58, hardly more than before (0.56). So the third row applies, as fixed in advance:

- **Rule evolution becomes the main method** and is built first.
- **The network goes on as the second one.** It keeps the computer-drawn exercises and the look back at earlier days. A daily candle does not show the same time on earlier days, so the look back is added to the seven candle sizes. The livelier markets are dropped.
- **Its next problem is finding, not seeing.** The next idea to test is the one held back in [STEPS.md](STEPS.md), step 8: let the last stage practise on many fake markets with hidden patterns, so that it learns how to discover.

**Update, 30 December 2026** ([experiments 17 to 23](reports/experiments.md)): the cause of the gap was mostly luck in the profits, and part of it could be removed without new training. One candle now counts at most as much as a usual one, and the last layer starts from what 120 other fake markets taught it. On 80 practice markets the same reader finds 0.77 instead of 0.58 and passes **60% instead of 41%**. None of 60 markets with nothing hidden passed. The goal remains 80%, which needs about 0.93. Both ideas are used from now on, the limited profits also for the rules.

**Order of work, decided on 30 December 2026:** the network first, rule evolution second. The rule above put them the other way round when the network was stuck at the level of random rules. It is now ahead of them on the same markets. The exam and its marks stay the same.

### Mistakes so far, and what was changed

| Mistake | How it was noticed | Change |
|---|---|---|
| One network learned everything from one market | about 10 on learned years, about 0 on unseen ones | learn to read on fake markets first, then only a small last layer from profits |
| Size was expected to solve it | 40 times the weights saw a little more and found less | first fix what limits it, then grow |
| Better reading was expected to turn into profit | sees +0.17, finds +0.03 | the last layer was examined on its own |
| Faint signals were believed to be wiped out | letting them through made it worse | dropped |
| A few very large candles decided what was learned | limiting them gained 0.13 on 40 untouched markets | every candle counts at most as much as a usual one |
| Every market was started from nothing | what 120 other fake markets needed gained 0.06 more | the last layer starts from that experience |
| Patterns that move one index against another could not be traded at all | the network had one answer for all three | the last layer now has a second part for this |

### The next run

`notebooks/seven_kaggle.ipynb` trains five readers with all of this: three sizes, one that sees 5-minute candles only, and one that reads candle by candle.

| If | Then |
|---|---|
| Seven sizes find more than 5-minute candles only (more than twice the uncertainty) | they stay. Otherwise the simpler one is used |
| A larger size finds more | the next one up is tried. If not, the smallest good one is used |
| The best reader passes 80% of the patterns it never practised | it takes the new exam |
| 60% to 80% | more fake markets for its experience, and several readers averaged |
| Below 60%, which half-hour decisions already reach | the reasons are looked for once. If that does not help, back to slower decisions |

## 7. What can still go wrong

- **There may be no pattern strong enough.** No plan changes that. This one makes the answer mean more: a "no" would then also cover smaller skills than before.
- **Real skill may be smaller at 5 minutes than at 30.** Then the gain is smaller than the table says, or zero.
- **Quick patterns are often too small to pay for trading.** Costs are not part of our goal, but the result after costs is still reported, and it will probably look worse than at 30 minutes.
- **All evidence comes from one group of markets.** A pattern found here is shown for US stock indices only, and one unusual period counts fully.
- **The limits in section 2 are simplified.** Real patterns resemble each other and fade. The numbers show the direction and rough size, not exact chances.
