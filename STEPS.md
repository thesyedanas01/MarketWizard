# Steps

What gets built, in what order, how big, and what has to be true before moving on. The reasons behind the design are in [DISCOVERY.md](DISCOVERY.md).

**Goal:** an AI that finds its own edge in raw price and volume of NQ, ES and YM, proves it on years it has not seen, then runs live.

**Success:** a model that says long or short with a confidence score, passes the test on unseen years, and is right more often when it is more confident. Trading costs are not part of the goal. The result after costs is reported next to it.

## Rules for the whole project

1. **Fake markets until the lock.** The real market's direction is not looked at before step 11.
2. **Size is measured, not guessed.** Every method is tried from small to very large on practice markets, and the results choose. This is how overfitting and underfitting are both avoided.
3. **Practice and exam are kept apart.** Settings are chosen on practice patterns. The exam uses other patterns the method has never met.
4. **A step is finished only when its "done when" is met.** No step is skipped because an earlier result looks good.
5. **Every long run saves as it goes** and continues where it stopped.

## Overview

| Step | What | Where | Status |
|---|---|---|---|
| 1 | Data and fake markets | laptop | done |
| 2 | Rule language and scorer | laptop | done |
| 3 | First exam and a small check of it | laptop | done |
| 4 | Full-size exam | laptop | done |
| 5 | **GPU engine and speed measurement** | Colab | next |
| 6 | Build the neural network | laptop, Colab | |
| 7 | Choose its type and size on practice markets | GPU | |
| 8 | Neural network takes the exam | GPU | |
| 9 | Build rule evolution, choose its size, take the exam | GPU | |
| 10 | Lock everything | laptop | |
| 11 | **Real market, once** | GPU | |
| 12 | Second look: January 2024 to June 2025 | GPU | |
| 13 | Live paper trading | laptop | |
| 14 | Dashboard | laptop | |

Why this order: the exam comes before the methods, so it cannot be shaped to suit them. Speed is measured before sizes are fixed. Both methods are locked before either sees the real market, so one result cannot influence the other.

## Step 4. Full-size exam

The check in step 3 was small: 24 markets with nothing hidden and 2 per pattern and strength. It showed that the exam works, but 8 passes out of 10 could mean a true rate anywhere from 44% to 97%.

| | Step 3 | Step 4 |
|---|---|---|
| Exam patterns | 5 | 10, two of which fade or start part-way through the years |
| Practice patterns | none | 10 other kinds, with random settings |
| Strengths (yearly Sharpe ratio) | 2, 3 | 0.5, 1, 1.5, 2, 3 |
| Markets with a pattern | 20 | 1,000 (20 for each pattern and strength) |
| Markets with nothing hidden | 24 | 200 |
| Uncertainty of a pass rate near 80% | about 25 points either way | about 6 points either way |

**Done when** random rules have taken the whole exam. Their score is the mark both methods must beat. Run by `python src/exam.py`, which saves every market and continues after a stop.

The strength is the Sharpe ratio of trading the pattern itself from 2013 to 2023. The coin is loaded accordingly for each pattern.

**Result** ([report](reports/exam_random_rules.md)): random rules passed 1 of 200 markets with nothing hidden, and **45% of the markets with a Sharpe 2 pattern** (90 of 200). That is the mark to beat. Someone who knows the pattern passes all 200.

## Step 5. GPU engine and speed

**First, a small trial on the laptop** ([report](reports/network_trial.md)): done. A network that learns everything from one market memorises it, even with fewer than 10,000 weights. Splitting the job works better: first learn to read candles on fake markets, then learn only what pays. At laptop size this passed 41 of 80 new practice markets at Sharpe 2, against 35 for random rules. The main loss is in what so small a network can see. Steps 5 to 8 are changed accordingly.

- **First run:** four reader sizes, 4,096 rules, seven fake markets, tested on 40 practice markets (`src/reader.py`, [notebook](notebooks/reader.ipynb)). It answers the open question: does a larger reader see more?
- **Speed on a T4,** 5,000 training steps: tiny 6 minutes, small 25, medium 130, large about 10 hours. All four run on Kaggle in the background ([notebook](notebooks/reader_kaggle.ipynb)): large on one GPU, the others on the second.
- The rule scorer rewritten for the GPU before step 9, which is the step that needs it.
- Tests that the GPU and the laptop give the same results.
- Saving and resuming on Google Drive, tested by stopping a run on purpose.
- Measured: time to train a reader (step 6) at every size, and rules scored per second.

**Done when** results match and the total GPU time of steps 7 to 9 is written here.

**The cost to expect.** The first plan needed 132,000 network trainings for the exam. Now each of the 10 networks is trained once, on fake markets. For each of the 1,200 markets it only reads the candles, and a small last layer is solved for each year. If the total is still too long: use Colab and Kaggle together, then a rented GPU, and only then fewer markets.

## Step 6. Build the neural network

It learns in two stages:

1. **Reader.** Learns to read candles by imitating thousands of random rules on many scrambled markets. The rules are written at random and never chosen for profit, so this teaches it to notice things, not what to trade.
2. **Decision.** The reader stays fixed. A small last layer learns from the profits of the target market which of the things it notices pay.

| Part | Specification |
|---|---|
| Input per candle | open, high, low, close, volume of all three indices, and the time of day. Moves are divided by the recent typical candle size, volume by the usual volume at that time. No indicators |
| Memory | the last 880 candles (20 trading days) |
| Body | three candidates: **gated LSTM with input selection**, **xLSTM**, **LSTM with a patch transformer** |
| Size | five candidates: about 50 thousand, 250 thousand, 1 million, 5 million and 20 million weights |
| Output | a position from fully short to fully long, for each index, every 30 minutes |
| Mirror rule | built in: an upside-down market always gives exactly the opposite position |
| Goal of the reader | what thousands of random rules would hold, measured on fake markets it did not learn from |
| Goal of the last layer | profit of the target market, before costs |
| Against overfitting | few numbers are learned from the target market, they are held back towards zero, and 10 networks from different random starts are averaged |

The three bodies are the leaders of a [2026 comparison of 16 designs](https://arxiv.org/abs/2603.01820) on 15 years of daily futures, also trained on the Sharpe ratio. Ours is half-hourly data, so step 7 tests them again. It does not assume their ranking holds.

**Done when** tests show it cannot see the future, the mirror rule is exact, it can learn a very strong hidden pattern, and a stopped run resumes with the same result.

## Step 7. Choose type and size

- 3 bodies x 5 sizes, then the number of rules to imitate, the number of fake markets and the width of the last layer.
- On practice patterns of Sharpe 1, 1.5 and 2, since a real edge is more likely to be weak than strong.
- In rounds: all candidates on a few practice markets, the weaker half drops out, the rest get more markets. The last two are compared on 200 practice markets.
- For each candidate two numbers are compared: what it can **see** (the last layer is given the true answers) and what it **finds** by itself.

| What we see | Meaning | Action |
|---|---|---|
| Sees little | underfitting | larger reader, more rules, longer training |
| Sees much, finds little | overfitting in the last layer | narrower or more strongly held back |
| Finding no longer grows with size | right size | stop here |

If two sizes are equally good, the smaller one is taken.

**Done when** one design is written down here with every setting, and it passes at least 80% of 200 new practice markets at Sharpe 2. Otherwise it does not take the exam yet.

## Step 8. The neural network takes the exam

The complete process runs on all 1,200 markets, with the pass mark of step 11: learn from the past, trade the next year, for 2013 to 2023, 10 networks each time. A run with nothing hidden is compared with the other 199.

**Done when** all three are true:

- at most 5% of the markets with nothing hidden pass
- at least 80% of the markets with a Sharpe 2 pattern pass
- it finds more than random rules did in step 4 (45% at Sharpe 2)

Up to three versions. If one fails, the practice markets show why, and the next version takes the exam on newly made markets. **Idea held for a later version:** also teach the last stage on thousands of fake markets with random patterns, so that it learns *how to discover*. [TempoPFN](https://arxiv.org/abs/2510.25502) does this for general forecasting. We found no proof yet that it works for trading.

## Step 9. Rule evolution

**First, close a gap that step 4 found.** A rule sees "this index" and "the other two" but cannot say "NQ", so it cannot follow a leading index properly. The language gets a piece for which index is which. Random rules then take the exam again with the new language, and evolution has to beat that result.

| Part | Specification |
|---|---|
| Search size | 10 thousand, 100 thousand or 1 million rules per search, chosen on practice markets. More search also finds more luck |
| Population | 8 separate groups that sometimes exchange rules, so they do not all copy the same one |
| Archive | the best rule of each kind: with or against the move, short or long holds, rare or frequent, time of day |
| Luck filter | rules must beat the best ones found on scrambled copies of the same years |
| Result | up to 10 different rules, equally weighted |

**Done when** it has taken the same exam under the same three conditions. It is built even if the network passes, as the comparison, and also if the network fails, as the other chance.

## Step 10. Lock

- Code, settings and random starts committed, with a checksum of the data.
- A full rehearsal of step 11 on a fake market.
- Only methods that passed the exam go on. If none passed, the project ends here with that finding.

**Target: 10 February 2027.** That leaves about six weeks for steps 11 to 14 before the earliest deadline.

## Step 11. The real market, once

Learn from June 2010 up to each year, trade the next one, 2013 to 2023: eleven unseen years.

**Pass mark, both needed:** the whole 97.5% range of the average daily profit above zero, and better than 97.5% of the same method's 200 exam runs with nothing hidden. This is before costs.

A real edge can still miss this mark by bad luck: even a perfectly known rule passes 77% of the time at a Sharpe ratio of 0.9, and 97% at 1.25.

Reported with it: how often calls were right at each level of confidence, profit after costs, each year, each index, longs and shorts, 2013-2016 on its own, similarity to a [published momentum rule](https://github.com/thesyedanas01/MarketWizard/blob/concept-phase/research/momentum_check.py) that the methods are never told about, and the weakest pattern the exam showed the method can find.

**No changes and no second run, whatever the result.**

## Step 12. Second look

One run on January 2024 to June 2025. It is short, so it can raise doubts but cannot prove an edge. A related project has already used 2024 and 2025, so only live data is completely new.

## Step 13. Live paper trading

- Live prices, the same code as the test, and every call saved with its time before the outcome is known.
- At least four weeks. This proves that the system works live and matches its own backtest. It is too short to prove profit.

Reached only if step 11 passes.

## Step 14. Dashboard

Long, short or flat for NQ, ES and YM, with confidence, the live record, the backtest and its limits. Confidence is the chance measured on unseen years, not a number the model claims. The replay page of the [concept phase](https://github.com/thesyedanas01/MarketWizard/tree/concept-phase) is a starting point for the code.

## What could go wrong

| Risk | Plan |
|---|---|
| There is no edge strong enough to find | The exam tells how strong an edge would have been noticed. That is a complete research result |
| An edge exists but is smaller than costs | The model still counts as a success. The dashboard shows the result after costs, so nobody mistakes it for profit |
| Not enough GPU time | Known after step 5, before anything depends on it |
| Edges change over the years | The method learns again every year, and two exam patterns fade or start late |
