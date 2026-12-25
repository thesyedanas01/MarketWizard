# Is the exam fair?

Checked with the simplest possible method before any AI takes it: write 1,500 random rules, and each year trade the ten best so far that behave differently. Run by `python src/exam.py` on fake markets only.

**Nothing hidden:** 0 of 24 runs passed. The Sharpe ratios over 2013-2023 averaged -0.07 and ranged from -0.76 to 0.54.

**A pattern hidden:** Sharpe ratio of trading the pattern itself, and of the random rules, over 2013-2023.

| Pattern | Strength hidden | Pattern itself | Random rules | Passed |
|---|---|---|---|---|
| big move | 2 | 1.52 | 0.83 | yes |
| big move | 2 | 2.55 | 1.32 | yes |
| big move | 3 | 2.33 | 1.47 | yes |
| big move | 3 | 3.38 | 1.94 | yes |
| failed break | 2 | 1.19 | 0.96 | yes |
| failed break | 2 | 2.36 | 1.55 | yes |
| failed break | 3 | 2.42 | 1.87 | yes |
| failed break | 3 | 3.28 | 2.36 | yes |
| late day | 2 | 1.81 | 1.09 | yes |
| late day | 2 | 2.16 | 0.49 | no |
| late day | 3 | 2.84 | 1.75 | yes |
| late day | 3 | 2.91 | 1.30 | yes |
| volume | 2 | 1.92 | 0.26 | no |
| volume | 2 | 2.31 | 1.02 | yes |
| volume | 3 | 3.07 | 0.62 | no |
| volume | 3 | 3.32 | 1.39 | yes |
| rhythm | 2 | 2.37 | 1.10 | yes |
| rhythm | 2 | 2.08 | 0.91 | yes |
| rhythm | 3 | 3.30 | 1.55 | yes |
| rhythm | 3 | 2.86 | 1.37 | yes |

- **The patterns can be found:** 8 of 10 runs passed at Sharpe 2 and 9 of 10 at Sharpe 3. So a method that fails cannot blame the exam.
- **This is the mark to beat:** a neural network or an evolving search should find more than random rules do.
- **Small check:** two markets per pattern and strength, and 24 with nothing hidden. Only the first pass mark was applied (the 97.5% range above zero), not the comparison with scrambled runs. It shows the exam works. It does not count as passing it.
