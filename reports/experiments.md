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
- **Simple changes to the last layer do not help.** What is left is to teach the reader better, while keeping the last layer narrow.
