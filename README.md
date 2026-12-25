# MarketWizard

An AI research system for NQ, ES and YM index futures. At any minute the market is open it answers one question: **long or short, at what price, and how likely is the target to be hit before the stop?** "No trade" is a valid answer.

It turns a discretionary trading method (Quarterly Theory and ICT concepts) into exact, tested code, then asks machine learning models whether those concepts actually predict anything.

![Replay page](docs/replay.png)

## The honest result so far

**No profitable edge has been found.** On 2020-2023 (the 9:30 rules: 2017-2023), with every year predicted by a model trained only on earlier years:

| | Average per trade after costs (95% range) |
|---|---|
| Every rule-based setup | -0.179R (-0.200 to -0.158) |
| Setups picked by the model | -0.044R (-0.090 to +0.005) |
| The trader's 9:30 model, as fixed rules | -0.142R (-0.240 to -0.040) |
| Any-time calls, gradient boosting | +0.001R (-0.031 to +0.033) |
| Any-time calls, small transformer (1.5M weights) | -0.032R (-0.064 to +0.000) |
| Any-time calls, full-size transformer (5.1M weights) | -0.004R (-0.034 to +0.026) |

1R is the amount risked on a trade. All models predict far better than guessing the average, but not well enough to pay for trading costs.

The strategy's concepts did not improve predictions over plain price data, for any model. The full-size transformer was trained with and without them, three times each per year, and the version without predicted measurably better. It also predicts better than gradient boosting, but its trades still only break even. The pass mark was written down before the run and was not met, so the locked years stay locked. Details: [setups](reports/setups_results.md), [any-time calls](reports/read_results.md), [small transformer](reports/neural_results.md), [full-size transformer](reports/neural_full_results.md), [9:30 model](reports/open_model_results.md).

This is a research project, not financial advice.

## How it works

![Architecture](docs/architecture.png)

The diagram shows the full design. Built so far: everything up to the replay page, with gradient boosting as the working model. The transformer was built and tested. It predicts slightly better, but does not trade better. The live feed comes next.

1. **Data.** 10 years of CME 1-minute bars, joined across contract rolls without letting later prices leak into earlier ones.
2. **Concept engine.** Divergences between the three indices, change-in-delivery entries, fair value gaps, true opens and more, each with an exact definition in [STRATEGY.md](STRATEGY.md).
3. **Labels.** Each possible trade is replayed on real prices with costs: target first, stop first, or neither.
4. **Models.** Gradient boosting as the baseline, and a causal transformer with attention over time and across the three indices. Its design was inspired by [Kronos](https://arxiv.org/abs/2508.02739) and [KiT](https://arxiv.org/abs/2609.34507), and the code is written from scratch.
5. **Replay page.** Plays any past day minute by minute, with the detected setups and the model's answer. The server never sends a minute that has not been played yet.

## Why the results can be trusted

- **No lookahead, and it is tested.** Tests replace all future prices with noise and check that no earlier feature, setup or prediction changes.
- **Replay matches training.** The page and the training pipeline must produce the same inputs and outcomes.
- **Walk-forward only.** Each year is judged by a model that never saw it. 2024 and 2025-2026 are locked for one final test.
- **Ambiguity counts against us.** If one bar touches both target and stop, it is a loss.
- **Uncertainty is reported.** Ranges come from resampling whole days, because trades on one day are related.
- **Experiments are counted,** so a lucky run is not mistaken for a discovery. See [PLAN.md](PLAN.md), section 13.

## Run it

Python 3.11. The price data is licensed and cannot be shared, so you need your own [Databento](https://databento.com) download: CME Globex, OHLCV-1m, NQ, ES and YM, one CSV per contract, in `data/raw/`.

```bash
pip install -r requirements.txt
python src/build_dataset.py       # raw files to clean bars
python src/state.py               # one time grid for the three indices
python src/make_examples.py       # setups, features and outcomes
python src/train.py setups && python src/evaluate.py setups
python src/train.py read && python src/evaluate.py read
python src/server.py              # replay page at http://127.0.0.1:8000
python src/predict.py "2022-03-08 03:10"     # or ask from the command line, New York time
```

The transformer trains on a free Colab GPU: `python src/pack_colab.py`, then [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb).

Tests: `python -m pytest`. Without the price data, only the tests that need none will run.

## Where things are

| Path | What |
|---|---|
| [src/concepts.py](src/concepts.py) | the strategy, as code |
| [src/labels.py](src/labels.py) | trade outcomes and costs |
| [src/open_model.py](src/open_model.py) | the 9:30 model, defined and committed before it was tested |
| [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py) | gradient boosting and its evaluation |
| [src/model.py](src/model.py), [src/pretrain.py](src/pretrain.py) | the transformer and its training |
| [src/replay.py](src/replay.py), [src/server.py](src/server.py), [web/](web) | the replay page |
| [tests/](tests) | lookahead, replay, fill and training tests |
| [src/market.py](src/market.py) | 30-minute candles from 2010 on, and scrambled copies with no pattern in direction |
| [src/rules.py](src/rules.py) | the language the engine writes its rules in, and how a rule is traded and scored |
| [src/exam.py](src/exam.py) | fake markets with hidden patterns that a method must find before it may see the real one |
| [STEPS.md](STEPS.md) | the steps of the current work, their size and pass marks |
| [DISCOVERY.md](DISCOVERY.md) | current work: a neural network and evolving rules that look for their own edge in raw price and volume |
| [PLAN.md](PLAN.md) | design decisions, evaluation plan and experiment log |

## Stack

Python, PyTorch, scikit-learn, Numba, pandas, FastAPI, and plain JavaScript on canvas.

## Credits

Quarterly Theory is by Trader Daye, the tCISD entry by Bucko (Oracle Insights), and many of the underlying ideas by ICT.
