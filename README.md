# MarketWizard

Can an AI discover a trading edge by itself, from raw price and volume alone?

It gets NQ, ES and YM index futures data and no strategy, no indicators and no hints. Every five minutes a neural network sees candles of eight sizes, from 1 minute to 1 week, and gives two separate confidences, one for long and one for short. Signals count only when the confidence is high.

**The first phase** used fake markets, where the right answer is known, to build and check the methods:

```
real candles -+-> up or down decided by coin flips --> FAKE MARKETS, some with a hidden pattern
              |                                              |
              |                          can the method find it, and stay silent when there is none?
              |                                              |
              |                                              v
              +---------------------------------> REAL MARKET, only what was learned from earlier years
```

**Now** the network learns from the real years 2010 to 2021, and every year is judged by networks that never saw it. 2022 to 2026 stay sealed for one final test ([steps](fixed_steps.md)).

## Status

| | |
|---|---|
| Data: 3,461 days in half-hour candles, June 2010 to 2023 | done |
| Rule language and scorer | done |
| Exam, checked on 44 fake markets | done |
| [Full-size exam](reports/exam_random_rules.md), 1,200 markets, taken by random rules | done |
| [Laptop trial of the neural network](reports/network_trial.md): about level with random rules, larger version needed | done |
| Network that sees all candle sizes at once: passes 43% of new practice markets, against 30% with 5-minute candles only | done |
| [Long and short confidence, learned from the real market](src/direction.py) and [signals with eight levels](src/signals.py) | finished. Three rounds on 2010 to 2021, then [one test](src/final.py) on 2022 to 2026 with rules fixed beforehand: **direction could not be predicted** (48.4% right). The size of the next two hours can: about 70% right when sure ([results](reports/experiments.md)) |
| Final test on the sealed years, dashboard, live paper signals | to come |

**No edge has been claimed or tested yet in this phase.** In the [full-size exam](reports/exam_random_rules.md), a simple search among random rules found a strong hidden pattern in 45% of 200 markets and raised one false alarm in 200 empty ones. The best network passed 57% on markets it had never been tuned on.

- [fixed_steps.md](fixed_steps.md): the present plan. What counts as a good signal, how it is learned, and how it is judged
- [fixed_plan.md](fixed_plan.md): why the plan changed
- Earlier plans: [NEW_PLAN.md](NEW_PLAN.md), [STEPS.md](STEPS.md), [DISCOVERY.md](DISCOVERY.md)

## Why the results can be trusted

- **No lookahead, and it is tested.** Tests replace all future candles with others and require every earlier decision to stay the same. A rule that cheats on purpose is caught.
- **The final years are used once.** The code removes every day from 2022 on before anything is learned.
- **A percentage alone is not trusted.** On coin flips, a signal rule that takes small wins and waits with losses is right about 60% of the time. So every result also shows the share of points won, the result after fixed times, and what always being long would have given.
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
