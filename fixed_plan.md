# Fixed plan

Written on 31 December 2026, after the first run with seven candle sizes. Nothing was coded or run for it. It asks why we are not where we want to be, and what to do about it. Once approved, it counts wherever it differs from [NEW_PLAN.md](NEW_PLAN.md) and [STEPS.md](STEPS.md).

**The goal:** an AI that reads raw price and volume of NQ, ES and YM, says long or short with a confidence score, and is right more often when it is more confident, on years it has never seen. Costs stay out of the goal, as decided.

## 1. In short

1. **We never trained on the real market.** All effort went into fake ones. That gave us an honest test, but no answer to the real question. This is the biggest mistake, and it was in my plan.
2. **The network learns from moves that are too short.** It judges itself on the next 5 minutes only, where almost everything is noise.
3. **It learned our exercises, not the market.** That is probably why small, medium and large give the same result.
4. **It is built to ignore a real feature of stock indices:** they do not rise and fall in the same way.

**The way forward:** train a small network on real data from 2010 to 2019, let it learn from several time horizons at once, let it stay out when it is unsure, and test it once on 2020 to 2026. Fake markets stay only as a lie detector. The dashboard is built at the same time, whatever the result.

## 2. Where we stand

| Result | Number |
|---|---|
| Best network with decisions every half hour | passes 60% of 80 practice markets |
| Seven candle sizes, decisions every 5 minutes | passes 43% of 100 practice markets of kinds it never practised |
| The same with 5-minute candles only | 30% |
| Small, medium, large | 43%, 43%, 44% |
| What it notices against what it earns | 1.16 against 0.62 |
| One index against another | 0 of 16 found |
| Markets with nothing hidden | 1 of 40 passed, but the average was 0.11 instead of 0, uncertainty 0.04 |
| Results on the real market | **none yet** |

The 60% and the 43% come from different markets and speeds, so they cannot be compared exactly.

## 3. Three people look at the same project

### The price action trader

- **"I do not trade every 5 minutes."** A trader waits for one or a few good situations a day. Our network must hold an opinion 264 times a day, and all of them count.
- **"I do not predict the next 5 minutes."** A setup plays out over half an hour to a few hours. Our network is only told what the next 5 minutes paid.
- **"Up and down are different."** Indices tend to climb slowly and fall fast, and they have risen over the long run. Our network is forced to treat an upside-down market as the exact opposite.
- **"Large candles set the scene."** This is the one idea from the trader's side that we have tested, and it helped: 43% against 30%.
- **"The big moves are where the money is."** Limiting them helped on fake markets, where patterns work equally on small and large candles. On real ones this may be different.

### The quant

- **The signal is tiny and the history is short.** Being right 51% of the time is already good. We have about 4,000 days, and three indices that move almost as one.
- **More weights cannot create evidence.** We tested size twice, and it did nothing twice.
- **Every extra try makes luck look better.** Around 30 experiments are fine on fake markets. On the real one they would not be.
- **There is no simple opponent on real data.** Without one, nobody can say whether a neural network is needed at all.
- **"Always long" is the opponent to beat.** Stock indices rose over these years. A model that learned only that has discovered nothing.

### The AI engineer

- **The practice task and the real task are different.** The network copies 4,096 rules and patterns that we designed. It then has to predict a market that nobody designed.
- **All sizes end in the same 128 numbers, trained on the same exercises.** They probably all learn the same summary of those exercises. Rare things do not fit into it.
- **The network never sees real structure in direction.** In a fake market, the direction of every hourly or daily candle comes from coin flips. The comparison with a scrambled human body is right for this part.
- **Learning everything from profits failed for a reason:** too few days for too many weights. Real data needs a small network, strong limits and richer things to learn from than profit alone.

## 4. What is probably wrong, most important first

**Measured** means we have numbers. **Calculated** means it follows from arithmetic and fits our numbers. **Suspected** means it fits, but was never tested.

| # | Problem | How sure | Can it be fixed? |
|---|---|---|---|
| 1 | No training on the real market | fact | yes |
| 2 | Little signal, few days, one market in effect | measured | no, only respected |
| 3 | It learns only from the next 5 minutes | calculated | yes |
| 4 | It learned a summary of our exercises | suspected | yes |
| 5 | Up and down are treated as mirror images | fact, its effect is unknown | yes |
| 6 | It must always have an opinion | fact, its effect is unknown | yes |
| 7 | One index against another does not work | measured, cause unknown | leave it out |
| 8 | Possibly a small leak | measured once, may be luck | check first |
| 9 | One yes-or-no mark for everything | judgement | yes |

### More about the main ones

**Problem 3.** Take a pattern that decides a whole half hour. Each 5-minute piece of it is mostly noise. When every piece is limited and judged alone, only about half of the evidence is left. By our rough formula, a network that earned 0.77 with half-hour goals would then earn about 0.6. We measured 0.62. So this alone could explain the step back from 60% to 43%.

**Problem 4.** This would explain two odd results at once: three sizes with practically the same score, and no success with one index against another, which is a rare kind of exercise.

**Problem 5.** The mirror rule was put in on purpose, so that a model could not pass just because the market rose. That danger is real, but there is a better protection: compare with "always long".

**Problem 8.** By construction, a fake market with nothing hidden has nothing to earn, and an earlier check gave 0.00. So luck is the likelier explanation. But a leak would make every real result worthless, so it is checked before real data is used.

## 5. The solutions

### A. Train on the real market

| Years | Use |
|---|---|
| **2010 to 2019** | open: train, compare, choose |
| **2020 to 15 December 2026** | sealed: one test with the final model |

Inside the open years the model always learns from the past and is judged on the next year: learn up to 2014 and judge 2015, and so on up to 2019. That gives five unseen years for choosing.

**To be honest about the sealed years:** earlier parts of this project tested trading concepts on some of them. Nothing from those tests goes into this model, but the report has to mention it.

### B. Learn the body first, then what pays

This is the answer to the human body comparison. Before any profit is involved, the network learns real candles by predicting things that really are predictable:

- how large the next moves will be
- how much volume will come
- candles that were covered up

This teaches real structure, and there is far more signal in it than in direction. The practice on fake markets is kept only if it helps on top.

### C. Learn from several horizons at once

For every decision: what happens in the next 5 minutes, 30 minutes, 2 hours, and until the end of the day. Every horizon is limited in the same way as now. The model decides which horizon it can say something about.

### D. Let it treat up and down differently

The mirror rule becomes a preference instead of a law: one main part that obeys it, and one small part that does not. Every result is shown next to "always long".

### E. Let it stay out

Confidence is the chance of being right, measured on unseen years. The model is judged on its most confident calls as well as on all of them. **The share is fixed now: the most confident 10%.** Below that, the dashboard says "no clear view".

### F. Small, simple, averaged

- The small network only. No medium, no large.
- Several networks from different random starts are averaged, which is the cheapest protection against luck.
- **Two simple opponents** get the same inputs: a linear model, and decision trees (gradient boosting). In the first phase of this project, trees did better than a transformer. If a simple model wins here too, it is used. That would be a valid result, not a defeat.

### G. Fake markets as a lie detector only

The complete process also runs on scrambled copies of the same years. If it finds an edge there, it fools itself, and the real result does not count.

## 6. What competes

All with seven candle sizes, several horizons and the same years:

| | Version | Question it answers |
|---|---|---|
| 1 | Linear model and decision trees | is a neural network needed at all? |
| 2 | Small network, real data only | your idea in its pure form |
| 3 | Small network, first learns real candles (B), then what pays | does learning the body first help? |
| 4 | Version 3 with the practice on fake markets added | was the fake practice useful? |

Five years are few. They can show that a version is bad, but not reliably which of two good ones is better. So if two are close, the simpler one is taken.

## 7. What stops

- larger networks
- the version that reads candle by candle
- new kinds of fake patterns
- one index against another. The final model gives one call for each index, and all three are learned together
- rule evolution, unless there is time left after the final test
- the large exam at 5 minutes. The scrambled copies in G replace it

## 8. Steps and dates

| When | What | Done when |
|---|---|---|
| 1 to 4 January | **Check for a leak:** 200 more markets with nothing hidden | the average is 0 within its uncertainty. Otherwise the cause is found first |
| 5 to 8 January | **Several horizons** (C), tested on the existing small network and practice markets | it beats the 5-minute goal by more than twice the uncertainty, or it is dropped |
| 9 to 18 January | **Real-data notebook:** the four versions, and their scrambled copies | tests pass, and years after 2019 cannot be reached by the code |
| 19 to 31 January | **Compare** on 2015 to 2019. At most three rounds | one version is chosen, for written reasons |
| from 15 January | **Dashboard,** at the same time, with whatever model exists | live candles in, long, short or "no clear view" with confidence out |
| 1 to 10 February | **Lock and final test** on 2020 to 2026, once | the result is written down, whatever it is |
| 10 February to mid-March | Live paper trading, at least four weeks. Report and viva practice | |

**No experiments after 10 February.**

## 9. How success is judged, fixed now

On 2020 to 2026, learning again every year from the past:

| Level | What must be true | What it means |
|---|---|---|
| 1 | The system runs live, and its confidence is honest: calls marked 52% are right about 52% of the time | a complete project |
| 2 | The most confident 10% of calls are right clearly more often than the rest, and more often than "always long" in the same moments | the AI knows when it knows something. **This is your definition of success** |
| 3 | The profit of all calls is clearly above zero and not explained by "always long". That takes a Sharpe ratio of about 0.85 | a proven edge before costs |

"Clearly" means outside the 97.5% range of luck. Levels 2 and 3 also need the scrambled copies to show nothing.

## 10. Decisions fixed in advance

| If | Then |
|---|---|
| The leak is real | nothing else happens until it is found |
| No version beats the simple models on 2015 to 2019 | the best simple model is locked |
| No version, simple or not, shows anything on 2015 to 2019 | the simplest one is locked and tested anyway. The dashboard shows it honestly |
| Something looks far too good, such as 60% right or more | a mistake is assumed until the opposite is shown |
| The final test fails | no second try. The report says how strong an edge would have been noticed |

## 11. What could still go wrong

- **There may be no edge in price and volume alone** that is strong enough to prove. No plan removes this risk.
- **Real data can be overfitted much faster than fake data.** That is why there are only four versions, three rounds and one test.
- **Seven sealed years instead of eleven** make a weak edge harder to prove. That is the price of training on real data now.
- **Problems 3 and 4 may turn out differently than thought.** I have been wrong before: faint signals were not the cause of the gap, and size did not help. That is why each fix is tested before it is kept.

## 12. What I need from you

1. A yes or no to opening the real years 2010 to 2019 and sealing 2020 to 2026.
2. A yes or no to the three levels of success in section 9.
3. As a trader: which horizon do you believe in most, 5 minutes, 30 minutes, 2 hours or the whole day? It will not be built in, but it is worth writing down before we see the answer.
