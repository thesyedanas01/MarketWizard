# setups: judged on 2020-2023, each year unseen by its model

## Prediction quality (log loss, lower is better)

| Model | Log loss | Ranking score for target hit (0.5 = guessing) |
|---|---|---|
| base | 0.8674 | 0.502 |
| price | 0.7592 | 0.563 |
| full | 0.7628 | 0.560 |

Improvement of full over base: +0.10455 (+0.09861 to +0.11077)

Improvement of full over price: -0.00364 (-0.00569 to -0.00166)

## Results after costs

| Rule | Trades | Per session | Target hit | Average R (95% range) |
|---|---|---|---|---|
| Take everything | 25,082 | 24.26 | 29.0% | -0.179 (-0.200 to -0.158) |
| tCISD with the HTF SSMT | 14,915 | 14.42 | 28.8% | -0.181 (-0.208 to -0.156) |
| tCISD no HTF SSMT | 10,167 | 9.83 | 29.3% | -0.175 (-0.203 to -0.147) |
| tCISD against the HTF SSMT (ignored) | 11,897 | 11.51 | 28.9% | -0.168 (-0.195 to -0.141) |
| Guide: tCISD with daily bias | 10,650 | 10.30 | 28.5% | -0.187 (-0.218 to -0.156) |
| Guide: + right side of the true day open | 4,397 | 4.25 | 28.1% | -0.201 (-0.248 to -0.155) |
| Guide: + 9:00-10:30 (Freedom Model) | 453 | 0.44 | 29.1% | -0.136 (-0.269 to -0.003) |
| Model (price): top 10% by expected R | 2,509 | 2.43 | 24.1% | -0.038 (-0.088 to +0.015) |
| Model (price): expected R above 0.05 | 2,858 | 2.76 | 24.2% | -0.044 (-0.095 to +0.006) |
| Model (full): top 10% by expected R | 2,509 | 2.43 | 24.8% | -0.033 (-0.081 to +0.021) |
| Model (full): expected R above 0.05 | 2,875 | 2.78 | 24.9% | -0.044 (-0.090 to +0.005) |
| Model (full), above 0.05, with the HTF SSMT | 1,814 | 1.75 | 25.2% | -0.028 (-0.085 to +0.032) |
| Model (full), above 0.05, 2020 | 783 | 3.02 | 27.5% | -0.034 (-0.125 to +0.061) |
| Model (full), above 0.05, 2021 | 745 | 2.88 | 23.4% | -0.042 (-0.128 to +0.048) |
| Model (full), above 0.05, 2022 | 716 | 2.78 | 26.0% | -0.056 (-0.163 to +0.042) |
| Model (full), above 0.05, 2023 | 631 | 2.45 | 22.5% | -0.043 (-0.140 to +0.058) |

## Is the confidence score honest?

| Model says target chance | Rows | Actually hit |
|---|---|---|
| 6.6% | 713 | 5.2% |
| 12.8% | 866 | 11.5% |
| 17.8% | 1,603 | 22.8% |
| 22.8% | 3,540 | 27.8% |
| 27.7% | 6,714 | 30.3% |
| 32.4% | 7,073 | 32.0% |
| 37.1% | 3,506 | 32.5% |
| 42.8% | 1,053 | 33.2% |
