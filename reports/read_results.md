# read: judged on 2020-2023, each year unseen by its model

## Prediction quality (log loss, lower is better)

| Model | Log loss | Ranking score for target hit (0.5 = guessing) |
|---|---|---|
| base | 1.0074 | 0.500 |
| price | 0.8891 | 0.635 |
| full | 0.8887 | 0.634 |

Improvement of full over base: +0.11872 (+0.11489 to +0.12259)

Improvement of full over price: +0.00035 (-0.00075 to +0.00149)

## Results after costs

| Rule | Trades | Per session | Target hit | Average R (95% range) |
|---|---|---|---|---|
| Take everything | 270,353 | 261.46 | 22.8% | -0.071 (-0.077 to -0.065) |
| Model (price): top 10% by expected R | 27,036 | 26.15 | 15.1% | +0.007 (-0.016 to +0.030) |
| Model (price): expected R above 0.05 | 24,742 | 23.93 | 14.9% | +0.011 (-0.014 to +0.035) |
| Model (full): top 10% by expected R | 27,036 | 26.15 | 17.4% | +0.006 (-0.024 to +0.035) |
| Model (full): expected R above 0.05 | 39,490 | 38.19 | 17.7% | -0.006 (-0.032 to +0.018) |
| Model (full), above 0.05, with the HTF SSMT | 10,298 | 9.96 | 16.0% | -0.009 (-0.056 to +0.036) |
| Model (full), above 0.05, not against it | 24,553 | 23.75 | 17.0% | +0.001 (-0.031 to +0.033) |
| Model (full), above 0.05, 2020 | 10,366 | 40.02 | 18.7% | -0.010 (-0.057 to +0.036) |
| Model (full), above 0.05, 2021 | 8,973 | 34.64 | 18.1% | +0.012 (-0.034 to +0.063) |
| Model (full), above 0.05, 2022 | 11,997 | 46.50 | 18.6% | -0.010 (-0.064 to +0.041) |
| Model (full), above 0.05, 2023 | 8,154 | 31.60 | 14.8% | -0.014 (-0.061 to +0.036) |

## Is the confidence score honest?

| Model says target chance | Rows | Actually hit |
|---|---|---|
| 7.0% | 20,140 | 6.4% |
| 12.6% | 42,807 | 13.2% |
| 17.5% | 45,146 | 18.3% |
| 22.5% | 40,512 | 22.7% |
| 27.7% | 50,315 | 28.3% |
| 32.3% | 56,002 | 31.7% |
| 36.6% | 14,374 | 34.2% |
| 41.7% | 1,057 | 34.5% |

Long-or-short lean was right 50.7% of the time (50.0% to 51.5%).
