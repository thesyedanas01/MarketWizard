# Full-size networks against the small model, 2020 to 2023

Each year was predicted by models trained only on earlier years. Lower log loss is better. Trades are those the model likes that are not against the daily SSMT.

| Model | Log loss | Trades | Average R after costs (95% range) |
|---|---|---|---|
| Guess the average | 1.0074 | 0 | no trades |
| Small model, price | 0.8891 | 16,642 | +0.012 (-0.016 to +0.043) |
| Small model, concepts | 0.8887 | 24,553 | +0.001 (-0.031 to +0.032) |
| Neural, price | 0.8833 | 8,526 | +0.001 (-0.028 to +0.030) |
| Neural, concepts | 0.8855 | 9,198 | -0.004 (-0.034 to +0.026) |

- Do the concepts help the network? **No, it is worse**: log loss gain -0.00223 (-0.00313 to -0.00131).
- Does the network with concepts beat the small model on price? **Yes**: log loss gain +0.00357 (+0.00182 to +0.00541). Its trades are not better.

Small model means gradient boosting. Each network is a causal transformer with 5.1M weights, trained until it stopped improving on six held-back months, and averaged over three random starts (24 networks in total, on a Colab T4). The questions and what would follow from each answer were written in PLAN.md, section 13, before the run.
