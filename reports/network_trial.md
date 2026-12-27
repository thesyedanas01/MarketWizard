# Laptop trial: can a small neural network find hidden patterns?

A cheap test before any GPU time is spent. It uses fake markets with practice patterns only, so the exam stays unseen. Run by `python research/network_trial.py`. All numbers are Sharpe ratios before costs.

## 1. Learning everything from one market fails

An LSTM with 9,766 weights was trained directly on profit, on 2010 to 2016 of four markets with a very strong pattern (Sharpe 3). It was then used on 2017 to 2020.

| Practice pattern | Pattern itself, unseen years | Learned years | Unseen years | Unseen, with much stronger protection |
|---|---|---|---|---|
| Yesterday, same time | 2.40 | 10.02 | -0.53 | -1.16 |
| Channel | 2.01 | 10.29 | 0.75 | 1.51 |
| Yesterday | 3.07 | 11.22 | -0.35 | 0.67 |
| Money flow | 2.39 | 10.82 | 0.24 | -0.48 |

It memorised the years it learned from. Strong dropout, input noise and early stopping ended most of the memorising, but it found something in only two of the four markets. About 1,600 days are too few to learn how to read candles and what pays at the same time. More weights would most likely memorise even more.

## 2. Splitting the job works better

1. **Learn to read candles.** The network imitates 256 random rules on fake markets. Nobody chose those rules for profit. They are exercises in noticing highs, lows, volume and time. There is no luck in this task and no limit on the data, so there is little to memorise.
2. **Learn what pays.** That network stays fixed. Only a last layer of 128 numbers learns from the profits of the target market, again for every year from 2013 to 2023, from the days before it.

Compared on the same markets with the random rules of step 4 (1,500 rules per market), patterns of strength 2:

| | Network: average | Passed | Random rules: average | Passed |
|---|---|---|---|---|
| 40 markets used to choose one setting | 0.63 | 18 | 0.51 | 16 |
| 40 new markets, nothing changed (101 to 140) | 0.69 | 21 | 0.60 | 17 |
| 40 more, nothing changed (201 to 240) | 0.67 | 20 | 0.63 | 18 |
| **All 80 new markets** | **0.68** | **41** | **0.61** | **35** |

- **The network is about level with random rules, perhaps slightly better.** On the 80 new markets it gained 0.06, with an uncertainty (one standard error) of 0.04. That can still be luck.
- **Few false alarms:** 1 of 30 markets with nothing hidden passed.
- **Not good enough yet.** About half of the patterns were found, and 80% are needed.

## 3. Where the strength is lost

On the 80 new markets the last layer was also given the true answers instead of profits. That shows what the network can see at all.

| | Average Sharpe | Passed |
|---|---|---|
| The pattern itself | 1.98 | |
| What the network can see | 1.09 | 56 of 80 |
| What it finds by itself | 0.68 | 41 of 80 |

**The larger loss is in seeing.** Even with the answers, this network would miss the 80%. It is small, imitated few rules, reproduced only 48% of what they do on an unseen market, and was only guaranteed the last two days of candles. The rest is lost in finding: telling what pays from luck, with only 3 to 13 years of days to learn from.

## What follows

- The network of step 6 is built in these two stages. The original plan, training everything on each market, is dropped.
- The reader gets larger, sees 20 days, and imitates thousands of rules on many fake markets. This needs a GPU.
- The exam becomes far cheaper: the reader is trained once, and only the small last layer is learned for each market and year.
- Whether a larger reader sees enough is not known yet. That is the next thing to measure, on markets 201 to 240, so every size can be compared with the numbers above.
