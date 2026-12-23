# Neural model against the small model, 2020 to 2023

Each year was predicted by models trained only on earlier years. Lower log loss is better. Trades are those the model likes that are not against the daily SSMT.

| Model | Log loss | Trades | Average R after costs (95% range) |
|---|---|---|---|
| Guess the average | 1.0074 | 0 | no trades |
| Small model, price | 0.8891 | 16,642 | +0.012 (-0.016 to +0.043) |
| Small model, concepts | 0.8887 | 24,553 | +0.001 (-0.031 to +0.032) |
| Neural, price | 0.8874 | 10,549 | -0.020 (-0.048 to +0.005) |
| Neural, concepts | 0.8887 | 12,799 | -0.032 (-0.064 to +0.000) |

Do the concepts help the network? **Cannot tell, leaning worse**: log loss gain -0.00126 (-0.00245 to +0.00004).

Small model means gradient boosting. The network is a causal transformer with 1.5M weights, trained for 10 epochs per year on a Colab T4. Settings were fixed before the first run.
