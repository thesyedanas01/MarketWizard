# Fixed steps

**Finished on 1 January 2027.** The direction signal did not pass the final test ([results](reports/experiments.md)). The steps for a dashboard and live paper signals were not carried out.

Written on 31 December 2026. It turns your definition of a good signal into the way the model learns and is judged. Where it differs from [fixed_plan.md](fixed_plan.md), this file counts. The rest of that plan stays: small networks, real data, simple opponents, one final test on sealed years.

**Decided on 31 December:** the model learns from the real years **2010 to 2021**. **2022 to 15 December 2026** stay sealed for the final test. Fake markets are no longer used to verify it.

All numbers below come from fake markets or pure coin flips. **Nothing here says anything about the real market yet.**

## 1. In short

1. **You are right about the marking.** We judged every candle of the day, and you want only the confident signals judged. The model was built and chosen for a goal you do not have.
2. **Our fake markets could never show what you want.** Even someone who knows the hidden pattern is right only 54.6% of the time in them. A 60 to 70% signal did not exist there.
3. **Long and short get their own confidence,** each from 0 to 100. Eight levels decide when they fire and close, and the system finds them itself.
4. **Your definition of a correct signal has one trap.** A model that knows nothing can be right 63% of the time with it. Three extra checks fix this, and your definition stays the headline.

## 2. Your definition, made exact

| | |
|---|---|
| **Two scores** | long confidence and short confidence, each 0 to 100, updated every 5 minutes |
| **A long fires** | when long rises above **x1** and short is below **x2** |
| **A long closes** | when long falls below **y1** or short rises above **y2** |
| **A short fires** | when short rises above **a1** and long is below **a2** |
| **A short closes** | when short falls below **b1** or long rises above **b2** |
| **Start and end price** | the first trade after one full minute, so nothing is assumed that could not be done live |
| **Correct** | long: the price is higher at the end than at the start. Short: lower. The size does not matter |
| **End of the day** | an open signal is closed at 16:00 New York |
| **Both scores high** | no signal: x2 and a2 take care of that |

### Why two scores are better than one

- **Rises and falls are different.** One score forces a short to be the exact opposite of a long.
- **"No idea" becomes visible.** Both scores are simply low.
- **Each side can fail alone.** Maybe only longs work. Then only longs are used.

The price: each side learns from fewer examples. So the two share one network and differ only in their last layer.

### What the number means

If 80 meant "80% chance", signals above 80 would have to be right 80% of the time. You expect 60 to 70%, so the score is a **strength**, not a chance. The dashboard shows both:

> **Long 84, short 12.** Past signals like this were right 58% of the time (212 signals).

Strength 84 means: stronger than 84% of this side's scores in the year before. That keeps the levels equally strict in every year and on both sides.

## 3. What we did wrong

| # | Mistake | What it did |
|---|---|---|
| 1 | **All 264 moments of a day counted,** also those where the model had hardly any opinion | the few good calls drowned in hundreds of weak ones |
| 2 | **The mark was profit compared with its ups and downs** (Sharpe ratio) | a trading question, while you ask for direction |
| 3 | **Fake patterns were weak and frequent:** about 9 half hours a day, right 54.6% of the time | the method was chosen for finding many weak edges, not few strong ones |
| 4 | **Confidence was never checked** | nobody knew if a higher score is right more often |
| 5 | **Signals had no start and no end** | your question, "was this long correct?", could not even be asked |
| 6 | **Short was the mirror image of long** | real differences between rises and falls were ignored |

**What was not wrong:** seeing all candle sizes at once, limited profits, testing only on later years, and the fake markets as a lie detector. Limited profits already go your way: they count direction more than size, and they were our biggest gain.

**To be honest:** a better reward makes the model aim at the right thing. It does not create an edge that is not there. The missing training on real data is still the biggest problem.

## 4. The trap, measured

I took pure coin flips, where nobody can know anything, and gave three simple scores to your definition: fire above 80, close at 55.

| Score | Right | Average move |
|---|---|---|
| Bets against the last hour | **63%** | zero |
| Ignores the price | 50% | zero |
| Follows the last hour | **37%** | zero |

**Why:** the first one closes as soon as the price comes back a little, so it collects many small wins. When the price does not come back, it waits, and takes a few large losses. The reverse happens to the third one: a good trend follower would look bad.

**So the model must never be rewarded for this percentage directly.** It would learn this trick, because that is much easier than learning the market.

It also hides real knowledge. On 40 fake markets with a pattern, our best half-hour network scored **47.8%** by your definition, although it does find patterns there. On 40 markets with nothing hidden it scored 51.1%.

### The three checks that fix it

1. **Fixed time.** Was the price higher 15 and 30 minutes, 1, 2 and 4 hours after the signal fired? The model cannot influence this.
2. **Points share.** Of all points moved during signals, how many went our way? Without knowledge it is 50%, whatever the levels are. The trick fails here.
3. **Drift.** Being always long over the same hours is right more than half of the time, simply because indices rose. A signal must beat that.

A signal system counts only if it passes your definition **and** all three.

## 5. Where we stand by this measure

Our best half-hour network, 40 fake markets each, right 2 hours after the signal fired:

| Confidence above | With a hidden pattern | Nothing hidden | Signals a year |
|---|---|---|---|
| 80 | 50.6% | 49.9% | 1,556 |
| 90 | 51.0% | 50.0% | 944 |
| 95 | 51.4% | 50.0% | 543 |
| 98 | 51.7% | 49.9% | 254 |

*Here the confidence is still the old single scale, where 50 means no opinion.*

- **Good:** higher confidence is right more often, and where nothing is hidden the result is 50%. So the confidence means something, and the check is fair.
- **Bad:** 51.7% is far from 60%. But someone who knows the answer reaches only 53.1% in this test, so these markets cannot tell us whether 60% is possible.

## 6. What is realistic

A signal that is right 60% of the time is a very strong edge if it comes often. With wins and losses of similar size:

| Right | 50 signals a year | 250 signals a year |
|---|---|---|
| 52% | Sharpe 0.4 | 0.8 |
| 55% | 0.9 | 2.0 |
| 60% | **1.8, excellent** | 4.0, hard to believe |
| 70% | 3.7, hard to believe | 8.3, almost surely a mistake |

So **60% is only realistic for rare signals,** about one a week. This is why the firing levels must be high, and why your idea of judging only confident signals is the right one.

But rare signals are harder to prove. On the five sealed years:

| Signals a year | Measured rate needed to rule out luck | True rate needed for a good chance (80%) to prove it |
|---|---|---|
| 25 | 60.0% | 63.8% |
| 50 | 57.1% | 59.7% |
| 125 | 54.5% | 56.2% |
| 250 | 53.2% | 54.4% |

*This assumes a luck level of 50%. If it is higher, all numbers rise with it.* So the model needs **at least 50 signals a year,** long and short together. Three signals that were all right prove nothing.

## 7. How the model learns it

1. **Eight candle sizes go in:** 1, 5 and 15 minutes, 1, 4 and 6 hours, 1 day and 1 week. A candle that is still open is shown only as far as it has come. Tests replace the future and check that nothing before it changes.
2. **Two separate questions** for 15 and 30 minutes, 1, 2 and 4 hours ahead: does a clear rise come, and does a clear fall come? Clear means larger than half of the move to be expected at that time in a market as lively as now.
3. **Neither side is rewarded all the time.** In about a third of all moments nothing clear follows. Then the right answer is "no" to both. Being sure and wrong costs far more than being unsure.
4. **The two scores** are the two answers, each compared with its own values in the year before.
5. **The eight levels are found last.** For each side, all allowed combinations on a grid are tried on past years. A combination counts by the lower of two numbers, "right" and "points share", less its uncertainty, averaged with its neighbours. So neither the trick from section 4 nor a single lucky combination can win.
6. **Two rules for the levels:** a side needs at least 25 signals a year, and it closes before the other side can fire. A side that was no better than a coin in the past stays silent.

The levels are chosen again before every year, from the years before it. These are the numbers the dashboard will use.

### What is compared

| Version | What it is |
|---|---|
| linear | the simple opponent |
| small | a network that learns from this market only |

Both learn from real data only. Every year from 2013 to 2021 is judged by networks that never saw it: 2017 by networks that learned up to 2015, while 2016 told them when to stop.

## 8. The steps

| # | When | What | Done when |
|---|---|---|---|
| 1 | 31 December | **The new marking and the eight levels** | built. Coin flips are exposed as worthless although they are right far more than half of the time |
| 2 | 31 December | **The new training** with eight candle sizes and two scores | built. The code cannot reach any day after 2021 |
| 3 | 31 December or 1 January | **The Kaggle run** on the real years 2010 to 2021 | the tables say: overfitted, underfitted, or neither |
| 4 | to 31 January | **Improve, or start over** with another training script, judged on 2015 to 2021 | one version is chosen, for written reasons |
| 5 | from 15 January | **Dashboard** at the same time | both scores, the open signal, and the record of past signals are shown live |
| 6 | 1 to 10 February | **Lock and final test** on 2022 to 2026, once | the result is written down, whatever it is |
| 7 | 10 February to mid-March | **Live paper signals,** at least four weeks. Report and viva | every signal is saved before its outcome is known |

### What this first run leaves out

| Planned | Now |
|---|---|
| Decision trees as a second simple opponent | not in this run. The next training script to try |
| Learning real candles first (volume, covered candles) | only the size of the next moves, as a side task |
| 5 minutes and the rest of the day as horizons | 15 and 30 minutes, 1, 2 and 4 hours |
| Scrambled copies as a lie detector | done on 31 December on ten copies: no sign of a leak. Results in [reports/experiments.md](reports/experiments.md) |
| The last layer's stronger hold and the habits learned on fake markets | replaced by early stopping, dropout and averaging. Limiting large moves is kept, as "clear" or "not clear" |

### What the run can say

| Result | Meaning | What follows |
|---|---|---|
| Direction known in old years, not in new ones | **overfitted** | fewer inputs, stronger limits, or another way of learning |
| Direction known in neither | **underfitted** | other goals or another network |
| Known in new years, but signals fail the checks | something is there, too weak for signals | other horizons and levels |
| Known in new years, and signals pass | **a candidate** | lock it, then open the sealed years |

**The sealed years are opened once, for a candidate only.** If every failed version were tested on them, one would soon look good by luck. The years 2013 to 2021 show overfitting just as well.

If the run finds nothing, it cannot say whether the market or the method is the reason.

## Round two: the same goal, learned properly

**What was wrong in round one.** Learning was so fast that the kept networks had seen the old years less than once on average (0.8 epochs). More than a third were best at the very first check. So round one shows that the network memorises quickly, but not what careful learning can reach.

| Changed | Round one | Round two |
|---|---|---|
| Learning speed | 0.001 | 0.0001 |
| Epochs | stopped after 2 to 9 | up to 40, stops after 6 without progress |
| Weight of the most confident tenth, long or short | 1 | 9, judged at fixed times ahead |
| When to stop | each network alone | ten networks together, on their common answer |
| Levels | any | average loss at most 1.2 average wins |

| Network | Weights | Question it answers |
|---|---|---|
| same | 684,111 | does better training alone help? |
| tiny | about 54,000 | does a smaller network help? |
| few | about 30,000 | do fewer inputs help? It sees the last 8 candles of every size, the three indices as one |

**Rules, fixed before the run:**

1. A network is a **candidate** if it is honest by every check and has at least 50 signals a year. *right* must be read beside *luck*, which is how often someone who knows nothing is right with wins and losses of the same size.
2. If several are candidates, the one with the highest points share, less its uncertainty, is taken. Of two that are equally good, the smaller one.
3. A candidate goes through the leak check on scrambled copies before anything else.
4. There are **at most three rounds** on 2015 to 2021. Each one makes a lucky result more likely.
5. 2022 to 2026 stay closed until one version is locked.

**Result, 31 December:** no candidate. One round is left. Details in [reports/experiments.md](reports/experiments.md).

The learning speed was chosen by looking at 2012 and 2013 only, with one small network. These years are not among the judged ones.

## Round three, the last one

| Version | What it is |
|---|---|
| trees | decision trees on the 338 numbers of the network `few` and the time. One set says whether anything clear comes, a second one whether it is a rise. Five of each, averaged |
| average | the mean confidence of the best three out of six: small and linear from round one, same, tiny and few from round two, and the trees. Who is best is decided again for every year, from the years before it: how much more often a confidence above 90 was right than the average of its hour, long and short alike |

**Rules, fixed before the run:**

1. A **candidate** must pass the same checks as in round two: honest, and at least 50 signals a year. If both pass, the one with the higher points share, less its uncertainty, is taken. It then goes through the leak check.
2. If neither passes, the rule from section 10 holds: **the simplest version is locked.** That is the linear model of round one, with the levels it chose for 2022 and later.
3. Either way the search on 2015 to 2021 **ends here.** No setting is changed after seeing the result.
4. Then the locked version is tested once on 2022 to 2026.

**Result, 1 January:** neither passes. The linear model of round one is locked. Details in [reports/experiments.md](reports/experiments.md).

*Changed on 1 January, before any result of this round was seen: at first all six were to be averaged.*

## 9. How success is judged, fixed now

On 2022 to 2026, with at least 50 signals a year:

| Level | What must be true |
|---|---|
| 1 | The system runs live, and the shown record is honest |
| 2 | Signals are right clearly more often than luck and than "always long" over the same times, **and** they pass the three checks. Around 55% can be enough |
| 3 | The same, and **60% or more are right. This is your goal** |

"Clearly" means outside the 97.5% range of luck. NQ, ES and YM move almost as one, so signals on the same day count as one piece of evidence.

**A trade signal network** on top, with stops and targets, comes only after level 2. It cannot repair a direction signal that does not work.

### The final test, written down on 1 January 2027 before 2022 to 2026 were opened

- **Official: the linear model of round one.** It learned from 2010 to 2020, and 2021 told it when to stop. It learns nothing afterwards. Its eight levels were chosen on 2013 to 2021: x1 99, x2 30, y1 50, y2 97, a1 99, a2 30, b1 50, b2 80.
- It reaches **level 2** if it passes every check at once: at least 50 signals a year, *right* above 50% and above drift, points share above 50%, each by 2.24 uncertainties, and more than 50% right after 2 hours. It reaches **level 3** if it also is right 60% of the time or more. *right* is shown beside *luck*.
- **Beside it, as information only:** the trees, which can fire longs only, and the average of the best three (linear, few, same). Both sides of the average were switched off by its levels, so only its confidence can be looked at. A good result of these two is a hint for later, not a proof.
- Also shown: how often the price went the right way in the 2 hours after a confidence above 90, against the average of the same hour and year, and how often the fixed formula knows the **size** of the next 2 hours.
- The program is [src/final.py](src/final.py). It runs once, on all days from January 2022 to December 2026. Nothing is changed afterwards, whatever the result.

**Result, 1 January 2027: not passed.** Right 48.4%, share of points 45.7%. Details in [reports/experiments.md](reports/experiments.md).

## 10. Decided in advance

| If | Then |
|---|---|
| Your measure looks good, but a check fails | it does not count |
| Only longs or only shorts work on 2015 to 2021 | only that side is locked |
| 60% appears only with fewer than 50 signals a year | the firing levels are lowered, even if the percentage drops |
| More than 65% are right on many signals | a mistake is assumed until the opposite is shown |
| Nothing beats luck on 2015 to 2021 | the simplest version is locked and tested anyway, and the dashboard says so |

## 11. Still open

Signals close at 16:00 New York for now. Letting them run overnight is the other choice.
