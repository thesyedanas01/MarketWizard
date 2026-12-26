# The full-size exam, taken by random rules

The simplest possible method takes the whole exam first, so there is a mark for the AI methods to beat. For each of 1,200 fake markets it writes 1,500 random rules. Then, for every year from 2013 to 2023, it trades the ten best so far that behave differently. Nothing here is real market direction, and all numbers are before costs.

Run by `python src/exam.py` (about 3 hours on a laptop), read with `exam.results`. The earlier, small check is in [exam_check.md](exam_check.md).

## Result

| | Passed | Rate | 95% range |
|---|---|---|---|
| Nothing hidden | 1 of 200 | 0.5% | 0.1% to 2.8% |
| Pattern with Sharpe 0.5 | 6 of 200 | 3% | 1% to 6% |
| Pattern with Sharpe 1 | 15 of 200 | 7.5% | 5% to 12% |
| Pattern with Sharpe 1.5 | 51 of 200 | 25.5% | 20% to 32% |
| **Pattern with Sharpe 2** | **90 of 200** | **45%** | **38% to 52%** |
| Pattern with Sharpe 3 | 146 of 200 | 73% | 66% to 79% |

- **The exam is honest.** It raised one false alarm in 200 markets with nothing in them. The limit is 5%.
- **The mark to beat is 45%** at Sharpe 2. A method needs 80% to go on to the real market.
- **The exam can be passed.** Someone who already knows the pattern passes 86% of the time at Sharpe 1, 99% at 1.5 and every time at 2. What is missing is discovery, not evidence.
- The small check had suggested 8 of 10. It used five patterns, two markets each, and was too small to rely on.

## By pattern

Passes out of 20 markets. With 20 markets, a difference of a few passes means little.

| Pattern | 0.5 | 1 | 1.5 | 2 | 3 | Average Sharpe reached when 2 was hidden |
|---|---|---|---|---|---|---|
| Failed break | 3 | 5 | 14 | 20 | 20 | 1.35 |
| Streak | 1 | 3 | 9 | 17 | 19 | 1.11 |
| Big move | 2 | 2 | 9 | 17 | 20 | 0.95 |
| Rhythm | 0 | 2 | 4 | 17 | 20 | 0.91 |
| Late day | 0 | 1 | 8 | 4 | 19 | 0.47 |
| Leader | 0 | 0 | 2 | 3 | 5 | 0.42 |
| Squeeze | 0 | 1 | 3 | 5 | 17 | 0.36 |
| Overnight | 0 | 0 | 2 | 4 | 11 | 0.36 |
| Volume | 0 | 1 | 0 | 3 | 14 | 0.27 |
| Long wick | 0 | 0 | 0 | 0 | 1 | -0.07 |

Random rules find four of the ten patterns reliably at Sharpe 2 and miss most of the others. Two were looked at more closely:

## Why long wick and leader were hardly ever found

Rules written by hand, tried on 8 other fake markets at strength 2 (`python research/hand_rules.py`):

| Pattern | Pattern itself | Best rule tried | Meaning |
|---|---|---|---|
| Long wick | 1.85 | 1.10, with 14 pieces | The language can say it, but random writing hardly ever arrives at so exact a rule. A search that improves its rules step by step has a chance |
| Leader | 1.93 | 0.84 with one rule, 1.89 with a rule for each index | **A gap in the language.** A rule sees "this index" and "the other two", and cannot say "NQ" |

The gap is closed in step 9, before rule evolution is built. The neural network does not have it, because it always sees the three indices in the same order. Random rules take the exam again with the improved language, so that the comparison in step 9 stays fair.

## Which half of the pass mark decides

There are two conditions: the whole 97.5% range of the average daily profit above zero, and better than 97.5% of the runs with nothing hidden. Over eleven years the first asks for a Sharpe ratio of about 0.68, the second for 0.46. For this method the first always decided. The runs with nothing hidden averaged a Sharpe ratio of -0.04, with a spread of 0.29. Pure chance would give 0 and 0.30.
