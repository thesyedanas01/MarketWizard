# MarketWizard

Can an AI discover a trading edge by itself, from raw price and volume alone?

It gets 13 years of NQ, ES and YM index futures data and no strategy, no indicators and no hints. Two methods try to find rules that still work on years they have not seen: a **neural network** trained directly on profit, and **written rules that evolve**.

Most backtests look good because of luck. So before either method may touch the real market, it must pass an exam on fake markets where the right answer is known.

```
real candles -+-> up or down decided by coin flips --> FAKE MARKETS, some with a hidden pattern
              |                                              |
              |                          can the method find it, and stay silent when there is none?
              |                                              |
              |                                              v
              +---------------------------------> LOCKED METHOD learns from the past, trades the next year, once
```

## Status

| | |
|---|---|
| Data: 3,461 days in half-hour candles, June 2010 to 2023 | done |
| Rule language and scorer | done |
| Exam, checked on 44 fake markets | done |
| [Full-size exam](reports/exam_random_rules.md), 1,200 markets, taken by random rules | done |
| [Laptop trial of the neural network](reports/network_trial.md): about level with random rules, larger version needed | done |
| Full-size neural network, rule evolution, real test, live paper trading | to come |

**No edge has been claimed or tested yet in this phase.** In the [full-size exam](reports/exam_random_rules.md), a simple search among random rules found a strong hidden pattern in 45% of 200 markets and raised one false alarm in 200 empty ones. Both AI methods have to beat that, and need 80% to reach the real market.

- [NEW_PLAN.md](NEW_PLAN.md): what the results so far say, and what changes because of them
- [STEPS.md](STEPS.md): every step, its size, and what must be true before the next one
- [DISCOVERY.md](DISCOVERY.md): the design and the reasons for it

## Why the results can be trusted

- **No lookahead, and it is tested.** Tests replace all future candles with others and require every earlier decision to stay the same. A rule that cheats on purpose is caught.
- **The real market is used once,** after the code is locked. The pass mark is written down before the test.
- **Two methods, stricter marks.** Two chances to be lucky are paid for with a harder pass mark.
- **Every result has a sensitivity.** The exam shows how strong an edge must be for a method to notice it, so a negative result means something too.

## Run it

Python 3.11. The price data is licensed and cannot be shared, so you need your own [Databento](https://databento.com) download: CME Globex, OHLCV-1m, NQ, ES and YM, one CSV per contract. Put 2017 onwards in `data/raw/`, and June 2010 to 2016 in `data/raw_2010/`.

```bash
pip install -r requirements.txt
python src/build_dataset.py --early   # raw files to one clean series per index, 2010 to 2016
python src/build_dataset.py           # the same, 2017 onwards
python src/market.py                  # half-hour candles for all three
python src/exam.py                    # the exam, taken by random rules
python -m pytest                      # without the price data, only the tests that need none run
```

| Path | What |
|---|---|
| [src/build_dataset.py](src/build_dataset.py) | contracts, sessions and rolls |
| [src/market.py](src/market.py) | half-hour candles and the scrambler that makes fake markets |
| [src/rules.py](src/rules.py) | the language rules are written in, and how a rule is traded and scored |
| [src/exam.py](src/exam.py) | hidden patterns, the year-by-year test and the pass mark |
| [src/network.py](src/network.py) | what the network sees, the mirror rule, and the first version, which memorised |
| [src/reader.py](src/reader.py), [notebooks/](notebooks) | the two-stage network, and the notebook that trains it on Kaggle |
| [src/drawn.py](src/drawn.py) | patterns drawn by the computer, and livelier fake markets |
| [research/](research) | trials and side checks behind the reports |
| [tests/](tests) | lookahead, roll, profit and exam tests |

## The phase before this one

The project began by teaching models a trading method (Quarterly Theory and ICT concepts). It produced exact code for every concept, gradient boosting, two sizes of transformer (up to 5.1M weights) and a replay page.

**Result: no profitable edge.** On unseen years, trades picked by the best models broke even after costs, the rule-based setups lost, and the concepts did not improve predictions over plain price data. That is why the current phase gives the AI no concepts at all. All code and reports are kept under the tag [concept-phase](https://github.com/thesyedanas01/MarketWizard/tree/concept-phase).

This is a research project, not financial advice.
