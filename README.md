# MarketWizard

Can an AI discover a trading edge by itself, from raw price and volume alone?

**Answer: not for direction, with anything tried here.** On five years no model had seen, 2022 to 2026, its signals were right 48.4% of the time. How *large* the next two hours will be can be known: a simple formula is right about 70% of the time when it is sure.

| On 2022 to 2026 | Right | What someone who knows nothing gets |
|---|---|---|
| Direction signals, official model | 48.4% | 52.8% |
| Large move in the next 2 hours, when sure | 70.1% | about 50% |
| Quiet next 2 hours, when sure | 72.5% | about 50% |

The AI got NQ, ES and YM index futures data and no strategy, no indicators and no hints. Every five minutes a model sees candles of eight sizes, from 1 minute to 1 week, and gives two separate confidences, one for long and one for short. Signals count only when the confidence is high.

**The first phase** used fake markets, where the right answer is known, to build and check the methods:

```
real candles -+-> up or down decided by coin flips --> FAKE MARKETS, some with a hidden pattern
              |                                              |
              |                          can the method find it, and stay silent when there is none?
              |                                              |
              |                                              v
              +---------------------------------> REAL MARKET, only what was learned from earlier years
```

**The second phase** learned from the real years 2010 to 2021, and every year was judged by models that never saw it. 2022 to 2026 stayed sealed for one final test, whose [rules](fixed_steps.md) were published before it ran.

![How a signal is made](docs/architecture.png)

The drawing shows the network of round one. It can be edited at excalidraw.com ([file](docs/architecture.excalidraw)).

## The most useful lesson: 70% right can mean nothing

The first network was right on **70.5%** of its signals. Three checks showed why that was not knowledge:

- Its average loss was about twice its average win. Someone who knows nothing is right 68% of the time with wins and losses of that size.
- Let loose on scrambled markets, where nothing can be known, it was still right 61.7% of the time.
- The linear model that learned beside it was the one tested on the final years. Its signals were right 62.4% of the time before, and 48.4% there.

All results, including the mistakes that were corrected, are in the [list of experiments](reports/experiments.md).

## Status

| | |
|---|---|
| Data: 4,223 days, June 2010 to December 2026 | done |
| Rule language and scorer | done |
| Exam, checked on 44 fake markets | done |
| [Full-size exam](reports/exam_random_rules.md), 1,200 markets, taken by random rules | done |
| [Laptop trial of the neural network](reports/network_trial.md): about level with random rules, larger version needed | done |
| Network that sees all candle sizes at once: passes 43% of new practice markets, against 30% with 5-minute candles only | done |
| [Long and short confidence, learned from the real market](src/direction.py) and [signals with eight levels](src/signals.py) | done: networks learned fast and [slowly](src/careful.py), then [decision trees](src/trees.py) |
| [Final test](src/final.py) on the sealed years, rules fixed beforehand | done, direction not passed |
| Dashboard and live paper signals | not built |

In the [full-size exam](reports/exam_random_rules.md), a simple search among random rules found a strong hidden pattern in 45% of 200 markets and raised one false alarm in 200 empty ones. The best network passed 57% on markets it had never been tuned on.

- [fixed_steps.md](fixed_steps.md): the last plan. What counts as a good signal, how it is learned, and how it is judged
- [fixed_plan.md](fixed_plan.md): why the plan changed
- Earlier plans: [NEW_PLAN.md](NEW_PLAN.md), [STEPS.md](STEPS.md), [DISCOVERY.md](DISCOVERY.md)

## Why the results can be trusted

- **No lookahead, and it is tested.** Tests replace all future candles with others and require every earlier decision to stay the same. A rule that cheats on purpose is caught.
- **The final years are used once.** The code removes every day from 2022 on before anything is learned. They were opened once, on 1 January 2027.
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
python src/timeframes.py              # every minute, for the candles of eight sizes
python src/direction.py data/out none linear 5 9999999999 real   # learn and judge the linear model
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
| [src/signals.py](src/signals.py), [src/direction.py](src/direction.py) | two confidences, eight levels, and learning from the real market |
| [src/careful.py](src/careful.py), [src/trees.py](src/trees.py) | slow learning, and decision trees |
| [src/final.py](src/final.py) | the one test on 2022 to 2026 |
| [src/drawn.py](src/drawn.py) | patterns drawn by the computer, and livelier fake markets |
| [research/](research) | trials and side checks behind the reports |
| [tests/](tests) | lookahead, roll, profit and exam tests |

## The phase before this one

The project began by teaching models a trading method (Quarterly Theory and ICT concepts). It produced exact code for every concept, gradient boosting, two sizes of transformer (up to 5.1M weights) and a replay page.

**Result: no profitable edge.** On unseen years, trades picked by the best models broke even after costs, the rule-based setups lost, and the concepts did not improve predictions over plain price data. That is why the current phase gives the AI no concepts at all. All code and reports are kept under the tag [concept-phase](https://github.com/thesyedanas01/MarketWizard/tree/concept-phase).

This is a research project, not financial advice.
