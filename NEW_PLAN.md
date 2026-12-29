# New plan

Written on 29 December 2026, after the first five steps of [STEPS.md](STEPS.md). It says where the shortcoming lies, with numbers, and what changes. Where the two differ, this file counts. The methods were measured on fake markets only. The real market's direction has not been looked at.

**The goal is the same:** an AI that finds its own edge in raw price and volume, says long or short for NQ, ES and YM with a confidence score, and has proven it on years it has not seen. Costs are not part of the goal. They are reported next to it.

## 1. In short

Two different things hold us back, and until now we worked on only one of them.

1. **The method is not good enough yet.** For strong patterns (Sharpe 2) the data would allow nearly 100% passes. We reach about 50%.
2. **There is too little evidence for weak patterns.** For weak ones (Sharpe 1), which are more likely in reality, even a perfect method could prove only about one in six. NQ, ES and YM move so much alike that they count as **1.07 independent markets**, not three.

No network, however large, can fix the second one. The first version of this plan wanted to add bonds, metals, currencies and energy. That is not possible: **only NQ, ES and YM are available.** So the extra evidence has to come from the one-minute data we already have.

**The main change: decide every 10 minutes instead of every 30.** That gives 132 decisions a day instead of 44, so a smaller skill is enough to be proven.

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
| **10 minutes** | **132** | **0.40** | **1.01** | **2.01** | **4.03** | **51.0%** |
| 5 minutes | 264 | 0.57 | 1.42 | 2.84 | 5.67 | 50.7% |

- **Being right 51% of the time** is worth Sharpe 1.2 at 30 minutes and 2.0 at 10 minutes. In our exam, random rules pass 7.5% of the patterns at Sharpe 1 and 45% at Sharpe 2.
- **The exam does not get easier.** A Sharpe 2 pattern is as hard to find as before. What changes is how small a skill reaches Sharpe 2.
- **The weak point:** the table assumes the same skill at every speed. Whether real 10-minute moves are as predictable as half-hourly ones is not known, and fake markets cannot tell. Only the real test can.

### Why not other ways

| Idea | Decision |
|---|---|
| Other markets | the best way on paper: our laptop network went from 14% to 48% passes with four independent fake markets ([test](research/breadth.py)). Not available to us |
| Years before 2010 | not in our data |
| Counting NQ, ES and YM as three | they are nearly one market, so this would only make us feel safer |
| The indices against each other, such as NQ against YM | worth having, see section 4 B |

## 3. What stays

- Raw price and volume of NQ, ES and YM only. No strategy and no indicator from us.
- Learn to read on fake markets first, then learn what pays in a small last layer of 128 numbers.
- Walk-forward from 2013 to 2023, the same pass mark, 2024 on locked, one real test.
- At most 5% false passes, at least 80% passes at Sharpe 2, better than random rules.
- Every experiment is written down, one change at a time.

## 4. What changes

### A. A decision every 10 minutes

- **Why 10.** 5 minutes would give more decisions, but doubles the computing time again, and at that speed jumps between buying and selling price can look like a pattern. 15 minutes gains too little. The choice is made now, before any real result, and is not changed later.
- **Slower patterns are not lost.** A position can be held over many decisions, so what works over half an hour or a day can still be learned.
- **It also answers the lost detail.** The network now reads 10-minute candles. This replaces the planned round with 5-minute detail.
- **Memory stays 20 days.** Reading them all in 10-minute candles means three times the work. So two designs are compared: everything in 10-minute candles, or half-hour candles for the long memory and 10-minute candles for the last hours.
- **Safety:** a position starts one full minute after the candle it was decided on, so a price that merely bounces back cannot be earned.
- **Fake markets** turn each 10-minute candle upside down instead of each half hour. All tests against looking into the future are repeated at the new speed.

### B. The indices against each other

Half-hourly, the move of NQ against YM has almost no connection with the move of all three together (correlation -0.02), and it carries 0.56 of the risk of a single index.

- **It is a second place where a pattern can live.** It is not more evidence for the same pattern.
- The model already gives a separate position for each index, so it can trade this. But it was never practised, and "the indices disagree" is one of the blind spots.
- So practice and exam get patterns that move one index against another.

### C. The exam, rebuilt at the new speed

Same size, same strengths, same pass mark, new markets. The ten kinds of pattern stay, two about one index against another are added, and random rules take it first. Their old 45% no longer counts, because it was measured at 30 minutes.

### D. The reader

Round one is ready on Kaggle: practice drawn by the computer, a look back at earlier days, livelier markets. **It is still worth running.** It answers what to practise, and that does not depend on the speed. Then the change to 10 minutes. Larger sizes, including large, come at the end, always with 128 numbers for the last layer.

### E. Rule evolution runs in parallel

It no longer waits for the network. It needs only the laptop's processor, takes the same exam, and is the second independent chance. It starts with the gap in the language: a rule must be able to name the index it means.

### What it costs in time

Rough, three times the measured half-hourly times:

| | 30 minutes | 10 minutes |
|---|---|---|
| Random rules, full exam, laptop | about 3 hours | about 9 hours, over night |
| Train tiny, on a T4 | 6 minutes | about 20 minutes |
| Small | 25 minutes | about 1.5 hours |
| Medium | 2 hours | about 6.5 hours |
| Large | about 10 hours | about 30 hours: several Kaggle sessions, or one week's allowance |

Averaging ten networks is realistic up to small. Of medium and large only one to three can be trained.

## 5. Order and dates

| When | What | Done when |
|---|---|---|
| until 3 January | Reader, round one, on Kaggle. 10-minute data and fake markets. Names for the indices in the rule language | the changes are kept or dropped, and all tests pass at the new speed |
| until 8 January | New exam built, and taken by random rules | the new mark to beat is known, at most 5% false passes |
| until 15 January | Reader at 10 minutes, both designs. First version of rule evolution | one reader design chosen on practice markets |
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
| At 10 minutes the reader finds clearly less than at 30, for patterns of the same Sharpe ratio | the design with half-hour memory is used. If that does not help either, we go back to 30 minutes |
| A size is too slow for the free GPU time | the next smaller one is used |
| No method passes the exam by 5 February | the real market is not touched. The result is the engine and its measured limits |

## 7. What can still go wrong

- **There may be no pattern strong enough.** No plan changes that. This one makes the answer mean more: a "no" would then also cover smaller skills than before.
- **Real skill may be smaller at 10 minutes than at 30.** Then the gain is smaller than the table says, or zero.
- **Quick patterns are often too small to pay for trading.** Costs are not part of our goal, but the result after costs is still reported, and it will probably look worse than at 30 minutes.
- **All evidence comes from one group of markets.** A pattern found here is shown for US stock indices only, and one unusual period counts fully.
- **The limits in section 2 are simplified.** Real patterns resemble each other and fade. The numbers show the direction and rough size, not exact chances.
