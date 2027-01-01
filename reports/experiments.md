# List of experiments

Every version tried since the first laptop trial, also the failed ones. All on fake markets with a practice pattern of strength 2, before costs. **Sees**: Sharpe ratio when the last layer is given the true answers. **Finds**: when it learns from profits only. Changes are judged against the version before them on the same markets.

| # | Date | What was tried | Markets | Sees | Finds | Passed | Decision |
|---|---|---|---|---|---|---|---|
| 1 | 26 Dec 2026 | Last layer trusts more what many random rules use | 1-20 | | 0.51 against 0.53 | 8 against 9 of 20 | dropped |
| 2 | 26 Dec 2026 | Last layer with every input scaled alike | 1-20 | | 0.55 against 0.53 | 9 against 9 of 20 | dropped, no clear gain |
| 3 | 29 Dec 2026 | Reader version 1, tiny (0.1 million weights) | 201-240 | 1.07 | 0.63 | 50% | the version to improve |
| 4 | 29 Dec 2026 | Reader version 1, small (1 million) | 201-240 | 1.15 | 0.63 | 48% | no gain in finding |
| 5 | 29 Dec 2026 | Reader version 1, medium (5 million) | 201-240 | 1.18 | 0.53 | 42% | no gain in finding |
| 6 | 29 Dec 2026 | No network: last layer on the last 16, 44 or 132 raw moves | 1-40 | | 0.32, 0.29, 0.27 against 0.63 | 10, 5, 6 against 18 of 40 | the network is worth having |
| 7 | 29 Dec 2026 | Last layer on the 8, 16, 32 or 64 strongest directions only | 1-20 | | 0.43, 0.47, 0.49, 0.53 against 0.53 | 6, 6, 8, 9 against 9 of 20 | dropped |
| 8 | 29 Dec 2026 | Trust mostly the imitated rules with the strongest evidence (4 strengths) | 1-20 | | 0.39 to 0.44 against 0.53 | 5 to 6 against 9 of 20 | dropped |
| 9 | 29 Dec 2026 | Average of 8 and the plain last layer (2 strengths) | 1-20 | | 0.50, 0.51 against 0.53 | 8, 9 against 9 of 20 | dropped |
| 10 | 29 Dec 2026 | Learn from four independent markets that share the pattern, and trade all four. **Strength 1**, laptop network | 501-540 | | 0.62 against 0.19 | 48% against 14% | largest gain so far, but other markets are not available to us. [NEW_PLAN.md](../NEW_PLAN.md) uses more decisions a day instead |
| 11 | 29 Dec 2026 | Tiny reader again, unchanged, on more markets | 301-460 | 1.01 | 0.56 | 42% | the version to compare 12 to 15 with |
| 12 | 29 Dec 2026 | Half of the exercises drawn by the computer | 301-460 | 1.07 (+0.064, uncertainty 0.014) | 0.57 (+0.016, 0.011) | 42% | kept: sees more |
| 13 | 29 Dec 2026 | A look back at the same half hour on the last five days | 301-460 | 1.08 (+0.074, 0.023) | 0.56 (+0.004, 0.016) | 41% | kept: sees more |
| 14 | 29 Dec 2026 | Half of the fake markets livelier | 301-460 | 1.00 (-0.003, 0.011) | 0.56 (+0.001, 0.008) | 41% | dropped: no gain. The test markets were not lively, so this does not show whether it would help on such markets |
| 15 | 29 Dec 2026 | 12, 13 and 14 together | 301-460 | 1.18 (+0.167, 0.032) | 0.58 (+0.025, 0.022) | 44% | sees more, does not clearly find more |
| 16 | 29 Dec 2026 | Random rules (0.63, 45%) and reader 3 (0.63, 50%) traded together, equal risk ([script](../research/together.py)) | 201-240 | | 0.69 (+0.065, uncertainty 0.025, against the network) | 52% | small gain, kept for the end |
| 17 | 30 Dec 2026 | Reader 15, last layer lets faint signals through (all directions scaled alike, 4 degrees) | 601-640 | 1.23 | 0.63 before, 0.45 at the full degree | 45%, 30% | dropped, the guess was wrong |
| 18 | 30 Dec 2026 | Reader 15, profits scaled by the usual size at that time of day | 601-640 | | 0.63 against 0.63 | 42% against 45% | no gain alone |
| 19 | 30 Dec 2026 | **Reader 15, one candle counts at most as much as a usual one, and the last layer is held back more.** Chosen among 25 versions on 601-640 | 641-680, untouched | 1.18 | 0.67 against 0.53 (+0.136, uncertainty 0.043) | 50% against 38% | **kept** |
| 20 | 30 Dec 2026 | **19, and the last layer knows from 120 other fake markets which directions patterns tend to need.** Learned from computer-drawn patterns, tested on ours. Chosen among 12 versions on 601-640 | 641-680, untouched | 1.18 | 0.73 against 0.67 (+0.058, 0.018) | 57% against 50% | **kept** |
| 21 | 30 Dec 2026 | Random rules chosen by limited profits as in 19 | 641-680 | | 0.56 against 0.49 (+0.078, 0.039) | 45% against 30% | the fair mark to compare 20 with |
| 22 | 30 Dec 2026 | 20 and 21 traded together | 641-680 | | 0.69 against 0.73 | 57% against 57% | no gain any more |
| 23 | 30 Dec 2026 | 20 on 60 markets with nothing hidden | 900-959 | | 0.00, uncertainty 0.04 | 0 of 60 | no false passes |
| 24 | 31 Dec 2026 | **The reader sees seven candle sizes and decides every five minutes.** Small, medium and large, on kinds of patterns it never practised | h1001-1100 | 1.16 | 0.62 for each size | 43%, 43%, 44% | size does not matter |
| 25 | 31 Dec 2026 | Small, 5-minute candles only | h1001-1100 | 0.82 | 0.42 against 0.62 (seven sizes +0.20, uncertainty 0.036) | 30% against 43% | **seven sizes kept** |
| 26 | 31 Dec 2026 | Small, on 40 markets with nothing hidden | n1-40 | | 0.11, uncertainty 0.04 | 1 of 40 | luck or a small leak, not settled |

**The same readers on 80 patterns drawn by the computer** (d1-d80). The exercises of 12 and 15 come from the same generator, so their gains here do not count on their own.

| Reader | Sees | Finds | Passed |
|---|---|---|---|
| 11, unchanged | 0.80 | 0.36 | 29% |
| 12, drawn exercises | 0.93 (+0.132, uncertainty 0.028) | 0.46 (+0.105, 0.017) | 36% |
| 13, look back | 0.92 (+0.116, 0.043) | 0.43 (+0.076, 0.029) | 30% |
| 14, lively | 0.82 (+0.014, 0.019) | 0.37 (+0.012, 0.012) | 30% |
| 15, all | 1.17 (+0.365, 0.056) | 0.53 (+0.171, 0.036) | 39% |

For comparison on markets 201-240: random rules find 0.63 and pass 45%. The laptop network of the [first trial](network_trial.md) sees 1.06, finds 0.67 and passes 50%.

**Where version 1 is blind** (sees, 4 markets for each kind, 201-240)

| Kind of pattern | Pattern itself | Tiny | Small | Medium |
|---|---|---|---|---|
| Disagree | 1.91 | 0.10 | 0.14 | 0.30 |
| Same time on earlier days | 1.96 | 0.37 | 0.39 | 0.28 |
| Quiet volume | 1.66 | 0.47 | 0.60 | 0.62 |
| Pullback | 2.17 | 1.03 | 1.16 | 1.29 |
| Busy market | 1.77 | 1.13 | 1.19 | 1.28 |
| Yesterday | 1.77 | 1.24 | 1.29 | 1.42 |
| Average | 1.73 | 1.33 | 1.38 | 1.40 |
| Opening range | 2.29 | 1.51 | 1.76 | 1.67 |
| Channel | 2.09 | 1.62 | 1.71 | 1.64 |
| Money flow | 2.24 | 1.86 | 1.89 | 1.90 |

**What this says so far**

- **A larger network of the same kind is not the answer.** With 40 times the weights it sees a little more (+0.11, uncertainty 0.04) and finds less (-0.10, uncertainty 0.03).
- **Seeing more only helps if the last layer does not grow with it.** More numbers to learn means more chances to be fooled by luck. This is an explanation that fits the results, not something tested on its own yet.
- **Better practice makes it see more, but hardly find more** (11 to 15). About three quarters of the gain in seeing comes from one kind of pattern, the same time on earlier days: 0.13 before, 1.35 after. Quiet volume went from 0.59 to 0.90. Disagree is still nearly invisible, 0.40 to 0.49.
- **The main loss is now between seeing and finding.** The reader could reach 1.18 on markets 301-460 and reaches 0.58.
- **Rules and the network fail on the same markets** (16): the link between their results, market by market, is 0.88. Together they find 0.94 on average on seven kinds of pattern and 0.12 on the other three: same time on earlier days, quiet volume and disagree.
- **Sees and finds are not measured alike.** For "sees" the last layer is hardly held back, for "finds" strongly. What the reader notices only faintly can therefore count as seen and still be impossible to find. Tested in 17: this explains only a small part of the gap. Letting faint signals through makes finding worse.
- **A few very large candles used to drown out the rest** (18 to 20). With limited profits and what other fake markets taught it, the same reader passes 60% instead of 41% on markets 601-680, without new training. The uncertainty of such a pass rate is about 5 points.
- **The network is now ahead of random rules** on the same markets: 0.73 against 0.56 (+0.162, uncertainty 0.067), both with limited profits.
- **A caution about 19.** In fake markets a pattern is as often right on small candles as on large ones. If a real edge lives mainly in the largest moves, limiting them hides part of it. The pass mark always uses the full, unlimited profit.
- **Earlier changes to the last layer (1, 2, 7, 8, 9) did not help.** They changed how it weighs its inputs, not how noisy its goal is.
- **Experiments 20 and 24 are not comparable:** other markets and another speed of decisions.
- **Judged by whole signals** (31 December): on markets 641-680, reader 20 is right 50.6% of the time two hours after its confidence passes 80, and 51.7% above 98. With nothing hidden it is 50%. But someone who knows the hidden pattern is right only 53.1% there, so these markets cannot show whether 60% is possible.

## The real market, first run (31 December 2026)

Learned from 2010 to 2021, judged on 2015 to 2021, each year by models that never saw it. 2022 and later stay sealed.

| | Small network, 10 averaged | Linear model, 5 averaged |
|---|---|---|
| Direction of clear moves, old years after longer learning | 63.1% | 56.3% |
| Direction of clear moves, new years, as used | 53.0% | 52.1% |
| Always saying "up" on the same moments (added later) | 53.3% | 53.3% |
| Better than guessing on new years | -0.04% | -0.31% |
| Signals a year | 815, only longs | 130, 94 of them longs |
| Right when closed | 70.5% | 62.4% |
| Share of points won | 52.8%, uncertainty 1.4 | 52.9%, uncertainty 2.9 |
| All checks passed | no | no |

- **70.5% right is mostly the known trap.** The average loss was about twice the average win.
- **Overfitted as probabilities, but the order holds.** Two hours after a confidence above 90, right more often than the average of the same hour and year by: network long +3.0 (uncertainty 0.8), short +1.2 (0.7), linear long +2.8 (0.7), short +2.7 (0.7) percentage points.
- It is mostly a bet against the last moves, but simple bets of that kind reach only +0.2 to +1.8. Entering 15 minutes later changes little.
- Checked afterwards for a leak, see below.

## Leak check on ten scrambled copies (31 December 2026)

Copies of the same years in which the candles look alike but the direction cannot be known. The complete process learned from scratch on each. Shown: two hours after a confidence above 90, percentage points right more often than the average of the same hour and year.

| | Real market | Ten copies, average | Highest copy |
|---|---|---|---|
| Network, long | +3.05 | +0.32, uncertainty 0.24 | +1.61 |
| Network, short | +1.18 | -0.10, uncertainty 0.23 | +1.09 |
| Linear, long | +2.83 | +0.43, uncertainty 0.24 | +1.77 |
| Linear, short | +2.74 | -0.22, uncertainty 0.13 | +0.65 |

- **No sign of a leak.** Direction of clear moves on new years: 49.7% to 50.4% on the copies, 53.0% (network) and 52.1% (linear) on the real market. **Correction:** that difference is no skill. The real market rose, and always saying "up" gives 53.3%. The table above is not affected, because it compares with the average of the same hour and year. The long side of the linear model is slightly positive on the copies, at 1.8 uncertainties, so a very small error is not excluded.
- **Most of the 70.5% is the way of trading, not knowledge.** The networks learned on the real market, with their levels, were let loose on two other scrambled copies. There they were still right 61.7% of the time, while winning only 48% to 49% of the points. The linear model: 56% to 57% right.
- "Percent right when closed" can therefore not be the only measure. 50% is not its zero point; for this network it is about 62%.
- This rules out one kind of mistake. It does not show that the skill is large enough to be useful, and nothing has passed all checks yet.

## Round two, learned slowly (31 December 2026)

Learning 10 times slower, up to 40 epochs, confident moments with nine times the weight, levels whose average loss is at most 1.2 average wins. Judged on 2015 to 2021. Rules were fixed before the run in [fixed_steps.md](../fixed_steps.md).

| | same, 684,111 weights | tiny, 54,207 | few, 29,775 |
|---|---|---|---|
| Epochs kept, average | 3.5 | 10.8 | 11.8 |
| Direction of clear moves, old years | 53.5% | 53.2% | 53.3% |
| Direction of clear moves, new years | 52.4% | 52.9% | 52.8% |
| Always saying "up" there | 53.3% | 53.3% | 53.3% |
| Above 90, long, points above the average of the hour | +2.3 (uncertainty 0.8) | +0.4 (0.7) | +2.1 (0.8) |
| Above 90, short | +2.2 (0.7) | +2.5 (0.8) | +2.4 (0.8) |
| Signals a year | 25 | 123 | 20 |
| Right, and what luck gives with such wins and losses | 63.4%, 61.0% | 60.3%, 58.9% | 59.9%, 58.0% |
| Share of points | 52.6% (6.7) | 51.5% (2.8) | 51.9% (6.4) |
| Candidate | no | no | no |

- **No candidate, and no better than round one.** Neither slow learning, nor a smaller network, nor fewer inputs helped.
- **Over all moments, no network of either round knew the direction better than always saying "up".** Earlier reports called 53% on new years a small skill. That was wrong.
- **A small difference in confident moments remains.** Four of five networks have it for longs, all five to some degree for shorts. They saw the same years and resemble each other, so this is not five independent proofs.
- The large network still memorises: its old years rise to 57%, new ones fall to 52%.
- **tiny was not tested fairly.** In most years it still said "up" everywhere when 6 epochs without progress ended its learning. In the two years in which it went on, 2017 and 2020, it memorised.

**Size instead of direction.** A fixed formula without learning, the last two hours compared with usual, says whether the next two hours move more than usual. 2015 to 2021, the middle taken from the year before: in the tenth where it expects most it is right 71.7% of the time, in the tenth where it expects least 69.5%, always 59.7%. This is a well-known property of markets and says nothing about up or down.

## Round three, the last one (1 January 2027)

Decision trees, and the average of the best three of all six models, chosen for every year from the years before it. Judged on 2015 to 2021, by rules written down before the run in [fixed_steps.md](../fixed_steps.md).

| | Trees | Average of the best three |
|---|---|---|
| Above 90, long, points above the average of the hour | +2.3 (uncertainty 0.7) | +3.3 (0.7) |
| Above 90, short | +1.7 (0.8) | +2.3 (0.7) |
| Signals a year | 99 | 59 |
| Right, and what luck gives with such wins and losses | 58.3% (2.0), 53.0% | 61.7% (2.4), 61.1% |
| Share of points | 55.4% (3.7) | 50.7% (6.7) |
| Right 2 hours after firing | 53.0% (2.4) | 50.5% (2.5) |
| Candidate | no | no |

- **Neither passes.** The trees come closest of all seven versions: their share of points is 1.5 uncertainties above 50. The rule asks for 2.24. The best of seven tries looks about this good by luck alone.
- Over all moments the trees do not beat always saying "up" either (53.2% against 53.8%, 2013 to 2021).
- The average has the best confident moments of all versions for longs, but the eight levels do not turn that into good signals.
- Chosen most often for the average: few, linear and small. The trees were chosen once, tiny and same never for a judged year.
- **The search on 2015 to 2021 ends here.** By the rule written down before, the linear model of round one is locked, with the levels it chose for 2022 and later.

## The final test on 2022 to 2026 (1 January 2027)

Opened once, with rules and program published beforehand ([fixed_steps.md](../fixed_steps.md), section 9, [src/final.py](../src/final.py)). 1,277 days, 3 January 2022 to 14 December 2026. No model learned anything after 2021. Before the test, every model gave exactly its old scores for 2021 again.

| | Linear, official | Trees, information only |
|---|---|---|
| Signals a year | 101 | 36, only longs |
| Right | **48.4%** (uncertainty 2.1) | 55.2% (3.8) |
| Luck, with wins and losses of that size | 52.8% | 56.1% |
| Share of points | 45.7% (3.4) | 49.2% (5.1) |
| Right 2 hours after firing | 47.5% (2.2) | 54.7% (3.9) |
| Passed | **no** | no |

Two hours after a confidence above 90, percentage points right more often than the average of the same hour and year:

| | 2015 to 2021 | 2022 to 2026 |
|---|---|---|
| Linear, long | +2.8 (0.7) | -0.2 (1.0) |
| Linear, short | +2.7 (0.7) | +0.8 (0.8) |
| Trees, long | +2.3 (0.7) | +0.9 (0.9) |
| Trees, short | +1.7 (0.8) | +2.4 (0.9) |
| Average of the best three, long | +3.3 (0.7) | +0.4 (1.0) |
| Average of the best three, short | +2.3 (0.7) | +0.5 (0.9) |

- **The direction signal does not work.** Level 2 is not reached. The signals were right slightly less often than luck, within the uncertainty.
- **The small difference in confident moments did not last** for the official model. It may have been luck from looking at many versions, or something that faded. This test cannot tell which. The models were also up to five years old here, while on 2015 to 2021 they were renewed every year.
- The short side of the trees kept its difference. It is one of six numbers, so this is a hint at most.
- **The size of the next two hours can be known.** The fixed formula was right 70.1% of the time in the tenth or so where it expected most, and 72.5% where it expected least (2015 to 2021: 71.7% and 69.5%). It held in each of the five years. It says nothing about up or down.
