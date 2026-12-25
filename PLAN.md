# MarketWizard: a strategy-conditioned market model for NQ, ES and YM

Final-year CS engineering major project.

**Goal:** a trained model that watches NQ, ES and YM together and can say at any minute the market is open: long or short, at what price, and with what tested confidence. It runs in a browser tab. "No trade" is a valid answer.

**Research question:** does a neural model that sees raw price, all three indices, and the strategy's concepts judge setups better than (a) the same strategy as fixed rules, and (b) a simple model using the same concepts?

The project succeeds if it answers that question properly and the live system works. Profit is a result to be measured, not a promise.

| Part | Sections | Status |
|---|---|---|
| Data | 1-3 | done |
| Validation | 4 | checks run by hand, script still to write |
| Architecture | 5-7 | defined, prototype timed |
| Experiments | 8-9 | defined |
| Live system | 10 | defined |
| Build order, scope and risks | 11 | defined |
| Strategy | 12 | written, definitions and timeframes confirmed by the trader |
| First models (gradient boosting) | 13 | trained and judged on 2020-2023 |
| Replay page | 10 | built: `python src/server.py`, then http://127.0.0.1:8000 |
| Neural model | 7 | trained small and full-size, judged on 2020-2023. No gain over gradient boosting in profit, and concepts did not help either size |

## 1. Folder layout

```
MarketWizard/
  PLAN.md
  STRATEGY.md            concept definitions
  configs/               one file per experiment
  docs/                  architecture diagram (.excalidraw source, .png, .svg)
  data/
    raw/                 original Databento files, never edited
    processed/           nq/es/ym_1m.parquet + nq/es/ym_roll_context.parquet
    events/              detected concepts, candidates and labels
  reports/               validation output, roll dates, experiment results
  src/
    build_dataset.py     raw CSVs -> Parquet files (done)
    validate.py          checks on the Parquet files
    state.py             bars -> market state; used by BOTH training and live
    concepts.py          detects strategy concepts, proposes candidate setups
    labels.py            fills, costs, and what happened after each candidate
    make_examples.py     builds the two training tables
    train.py             gradient boosting, year by year
    evaluate.py          results against rivals and fixed rules
    predict.py           ask for an answer at any past minute
    replay.py            one past session, revealed minute by minute
    server.py            the replay page's local server
    model.py             the neural network
    neural_inputs.py     price and concept channels for every minute
    pretrain.py          trains it for one judged year, on a GPU
    neural_report.py     compares it with gradient boosting
    pack_colab.py        makes the file to upload to Drive
    live/                feed adapters, inference server
  web/                   replay viewer, which becomes the live signal page
  tests/                 no-lookahead, replay-match and fill tests
```

Keep `data/` out of git.

## 2. Source data

- Databento GLBX.MDP3, schema OHLCV-1m, 2017-01-01 to 2026-12-14, split by contract.
- Example filename: `glbx-mdp3-20170101-20261214.ohlcv-1m.ESH2.csv`
- The contract is the part between `ohlcv-1m.` and `.csv`. The rest of the filename also contains hyphens, so test only this part for spreads.
- Keep `condition.json`, `metadata.json` and `manifest.json` with the CSVs.

Before writing any code, open one CSV and confirm:
- the column names
- the timestamp format (text or nanosecond integer), in UTC
- that prices look normal. If they are around 10^12, divide by 1,000,000,000.

## 3. build_dataset.py

Do this separately for NQ, ES and YM, except the roll dates in step 6, which are shared.

1. **Keep outright contracts only.** The contract must match `^(NQ|ES|YM)[HMUZ]\d{1,2}$`. This drops spreads such as `ESH2-ESM2`.
2. **Load and combine** the remaining CSVs, keeping the contract name as a column.
3. **Convert time** from UTC to `America/New_York`. Never use a fixed offset, because of daylight saving.
4. **Assign a session date.** The CME session opens at 18:00 New York time the evening before, so `session_date` is the date of (New York local time + 6 hours). Sunday evening belongs to Monday.
5. **Resolve the full contract year.** The year digit repeats every 10 years: `ESH7` is March 2017 or March 2027. Choose the first matching expiry on or after the session date.
6. **Pick one contract per session:** the one with the highest total volume in the *previous* session. Never use the same session's volume, as that leaks future information. Once rolled forward, never roll back to an earlier expiry. Drop the first session, which has no previous volume. Decide the roll dates from ES and use them for all three, so SMT always compares the same expiry.
7. **Keep only rows from the chosen contract**, then sort by time.
8. **Save** to Parquet with the full day included, not just the window.
9. **Save roll context.** For each roll, save the *new* contract's rows from the previous session to `nq_roll_context.parquet` (and the same for es, ym). Step 7 discards these rows, but previous-day highs and lows on roll days need them. Keep them out of the main files.

Output columns:

| Column | Meaning |
|---|---|
| ts_utc | bar start time, UTC |
| ts_ny | bar start time, New York |
| session_date | CME session date |
| contract | e.g. ES-2022-03 |
| open, high, low, close | original, unadjusted prices |
| volume | contracts traded |
| is_roll | true for the first session on a new contract |

## 4. validate.py

Stop and fix the build if any of the first four checks fail.

- No duplicate timestamps within an instrument.
- Exactly one contract per session.
- high >= open, close, low, and low <= open, close. All prices above zero.
- Rolls happen about 4 times a year, in March, June, September and December.
- Count bars per session. A full session has 1,380. List sessions with fewer than 1,300.
- List days that `condition.json` marks as anything other than available, and decide whether to exclude them.
- Plot the close for each instrument over the full history and look at it.

## 5. Architecture overview

![Architecture](docs/architecture.png)

Editable source: `docs/architecture.excalidraw` (open it at excalidraw.com).

- **Market state:** turns closed bars into model inputs. Training and live use the same code.
- **Concept engine (precise code):** finds what is on the chart and proposes candidates. Its thresholds are deliberately loose, so it proposes too many.
- **Market encoder (learned):** reads the raw bars of all three indices.
- **Setup judge (learned):** decides which candidates are worth taking, using the full context. No rule says "take it if A, B and C".
- **Decision:** turns the judge's output into a tested confidence score, and either one trade or no trade.

The engine passes measurements, not verdicts: gap size relative to volatility, age, distance, time in cycle. The model learns how much each matters and when. It can reject or rank setups, but it does not invent setups outside the strategy.

### Design decisions backed by our data

Measured on 2017-2023 only. Random long and short entries, 9:00-11:28, 2R target, before costs. Made before the time window was removed.

| Finding | Consequence |
|---|---|
| Random entries average between -0.002R and +0.013R | The labelling method is unbiased. Any real edge must beat about zero, minus costs |
| With an 11:30 exit, 32-34% of trades with tight stops reach neither target nor stop. With wider stops it is 60-86% | A win/loss label is not enough. Predict three outcomes: hit, stopped, neither |
| Target and stop fell in the same 1-minute bar in at most 0.05% of trades | 1-minute data is precise enough for exits. Recheck if the strategy uses tighter stops |
| For the same relative stop, two ticks of slippage cost about 0.13R on ES, 0.07R on YM and 0.04R on NQ | Costs must be inside the decision, and they affect which index to trade |
| 1-minute correlations are 0.81-0.94. One shared factor explains about 92% of movement | Three indices are worth little more than one in sample size. Divergence lives in the small remainder, so give it to the model directly |
| A 3.7M-parameter prototype processes a full session in about 0.5 s on the laptop | Live inference needs no GPU |

"Tight" is a stop of 3 times the average 1-minute range of the last hour, "wider" is 6 to 12 times.

### What is borrowed and what is new

| Idea | Source | Here |
|---|---|---|
| Candles as relative values (gap, body, wicks, volume) | KiT | Used, reimplemented |
| Continuous projection, no token codebook | KiT | Used. Kronos has a 2^20 codebook, far too large for our data |
| Causal transformer over candles | Kronos | Used, so each bar sees only the past |
| Calendar embeddings | both | Replaced by position in the nested cycles |
| Conditioning through adaptive layer norm | KiT | Used for cycle phase, not stock identity |
| Pretrain, then specialise | Kronos | Used, at small scale |
| Forecast the future candles | both | Replaced by judging a specific setup |
| Attention across NQ, ES and YM at the same minute | ours | Lets the model learn divergence (SMT) |
| Strategy concepts as tokens | ours | Connects the strategy to the network |
| Pretraining on trade outcomes at every minute | ours | Stage 1 practises the same question stage 2 asks |

"Ours" means not taken from these two papers. Do a literature search before calling any of it new in the report.

Write all code from scratch and cite both papers. KiT's code is AGPL-3.0, so copying it would put this project under the same licence. Kronos is MIT.

- Kronos: https://github.com/shiyu-coder/Kronos (arXiv 2508.02739)
- KiT: https://github.com/Luciferbobo/KiT (arXiv 2609.34507)

## 6. Market state, concepts and labels

### state.py

- Input is the session so far, from 18:00 the evening before: up to 1,380 one-minute bars, for each index. Early in a session, also include the end of the previous one. Signals can be given at any minute.
- Values per bar:
  - gap, body, upper wick, lower wick, relative volume
  - distance from the session open, session high and session low so far
  - the part of the move the other two indices do not explain
  - a flag for minutes with no trades
- Scale each bar by volatility known at that bar, never by statistics of the whole window. Otherwise early bars would contain information from later ones.
- Add one summary token per completed cycle, previous day and previous week.
- A bar stamped 09:30 is only complete at 09:31. The model must not act on it before then.
- Missing minute means no trades: carry the last close forward, set volume to 0, and flag it.
- If one index has no data (YM on 2020-02-28), mask it. Do not invent it.
- Never compare raw prices of two contracts. The roll context file gives the offset between them.
- Fit any scaling on training data only.

Earlier levels are joined across rolls with a price offset measured in the session before the roll, so weekly levels need no extra roll data.

### concepts.py

- Each concept has one exact definition in STRATEGY.md.
- Every event stores two times: `happened_at` and `known_at`. Only `known_at` decides when the model may see it. A swing high needs later bars to confirm it, and SMT needs the swings on both indices.
- Events have a life: created, touched, filled, invalidated.
- Each event becomes a token: type, direction, index, size, age, distance from price, cycle position, state.
- Each candidate has an index, direction, order type, entry, stop and expiry.
- The same idea on NQ, ES and YM at the same time is one group. They are not three independent trades.

### labels.py

- **Market order:** enter at the next bar's open plus slippage.
- **Limit order** (for example, a return into a gap): filled only if price trades at least one tick *through* the level. A touch is not a fill. Keep unfilled candidates and report how many there were.
- For each target level (0.5R, 1R, 1.5R, 2R, 3R), record: hit, stopped, or neither before the time limit, plus the result in R at the time limit.
- If one bar touches both target and stop, count it as a stop. If a limit order fills and the stop is touched in the same bar, count it as a stop.
- Every trade closes within its session.
- Overlapping candidates share the same price move, so give them less weight in training.

## 7. The model

**First version, ready for Colab.** The trader chose to train on concepts, not on one fixed entry model. The network sees 15 price channels and 144 concept channels per minute and index. SSMT formed or failed, level swept, tCISD validated and tCISD entry are events on the minute they became known, so it can learn their order. Every other concept is given as its current state. The HTF rule is applied after the model.

- Width 128, 4 layers, about 1.5M weights, 10 epochs. Fixed before the first run.
- Run twice, with and without the concept channels. The difference is what the concepts add.
- Judged on the same any-time rows as gradient boosting, 2020-2023. 2024 on stays locked and is not in the upload.
- The setup judge below comes after this, and only if this version is promising.

The rest of this section is the full design.

About 3.7 million parameters planned, 5.1 million as built. Kronos-base has 102 million and trained on 12 billion candles. We have about 10.5 million, and the three indices move together, so a large model would memorise them. Also try a 1.1M version, and keep it if it does equally well.

**Market encoder.** 6 blocks, width 192, 6 heads. Each block has:

- causal attention along time, within each index
- attention across NQ, ES and YM at the same minute
- a feed-forward layer, with all layers conditioned on cycle phase

Because it is causal, one pass over a session gives a valid output at every minute. This makes training efficient.

**Setup judge.** Two small attention layers:

- each candidate is a query that reads the encoded bars, concept tokens and summary tokens
- candidates in the same group then compare with each other, so the model can prefer one index

**Outputs per candidate:**

- for each target level: probability of hit, stopped, neither
- average result when neither happens

Expected R after costs follows from these for every target level, so the model also says which target suits the setup.

### Training stages

1. **Pretraining, no strategy needed.** Uses all hours of the training years.
   - At every minute, for long and short, predict the same hit/stopped/neither outcomes for generic volatility-sized stops.
   - Hide a stretch of one index and reconstruct it from the other two.
2. **Setups.** Train the judge on labelled candidates, with a low learning rate on the encoder. Train 3 judges with different seeds on one shared encoder and average them.
3. **Calibration.** Adjust probabilities so that signals marked 60% win about 60% of the time, using only predictions the model made on years it had not trained on.

### Decision rule

Take the candidate and target with the highest expected R after costs, if it clears a fixed margin. Otherwise no trade. At most one open trade across the three indices.

### Trader judgement (extension)

In the replay viewer, the trader marks setups as take or skip with the future hidden, on 2017-2023 days only. A separate output then learns "would the trader take this?". Keep it separate from the confidence score, which must stay about market outcomes.

Not in the core: generating future candles by diffusion, as KiT does. It costs much more and does not directly answer "is this setup good?".

## 8. Split by time

One recipe, repeated each year: train on all earlier years, calibrate on earlier unseen-year predictions, judge on the next year.

| Years judged | Use |
|---|---|
| 2017-2019 | training only |
| 2020, 2021, 2022, 2023 | development. All design choices are made here |
| 2024 | rehearsal, run once with the recipe frozen |
| 2025 to 2026-12-14 | test, run once at the very end |
| after the final freeze | forward: live paper signals, logged and never edited |

- For 2025, train through 2024. For 2026, train through 2025. The *recipe* is frozen, and the weights are refreshed each year as they would be in real use.
- 2020 has no earlier predictions to calibrate on, so report it uncalibrated.
- If the 2024 rehearsal exposes a problem, fix it, record the change, and treat 2024 as a development year from then on.
- Never shuffle days across these sets. Pretraining follows the same split.
- The forward set is the strongest evidence, because the strategy itself was chosen by someone who has already seen 2025-2026 charts.

## 9. Evaluation

Write these down before running anything:

- **Main comparison:** full model against gradient boosting, on the same candidates.
- **Main measure:** prediction quality (log loss) on those candidates, compared day by day. It uses every candidate, so it detects differences that profit is too noisy to show.
- **Second measure:** average R per trade after costs.

| System | Question it answers |
|---|---|
| Take every candidate | Does the raw strategy have an edge? |
| Same setups at random times | Is it better than luck? |
| Fixed-rule strategy | Is the model better than an indicator? |
| Gradient boosting on concept measurements | Is a neural network needed? |
| Full model without concept tokens | Do the concepts help beyond proposing the candidate? |
| Full model without cross-index attention or remainder input | Does SMT help? |
| Full model without cycle conditioning | Does quarterly timing help? |
| Full model without pretraining | Does stage 1 help? |
| Kronos-small, sampled paths | Does a public foundation model do as well? |
| Full model | |

The live system uses whichever system wins in development, even if that is gradient boosting. That would still be a valid finding.

Kronos data is reported to run to June 2024, so compare with it on 2025-2026 only. Do not compare with KiT's released weights: they were trained through 2025 or into 2026, which overlaps our test years.

Also report:

- results at double slippage, per year and per index
- maximum drawdown and trades per week
- calibration chart and Brier score
- 95% ranges from resampling whole days, since trades on the same day are related
- the number of experiments tried, since the best of many looks good by luck

The test years have about 500 sessions. At one 2R trade a day, an average edge below roughly 0.13R cannot be told apart from luck.

**Compute:** only three variants need their own pretraining (full, no cross-index, no cycle). Over four development years that is 12 pretraining runs. The other variants reuse those encoders.

## 10. Live system

- **Feed adapter:** one interface with two versions, historical replay and live. Replay costs nothing and is enough for the demo.
- **Server:** Python (FastAPI). On each closed minute it updates the state, runs the model and pushes the result over a WebSocket.
- **Web page:** our own tab with NQ, ES and YM charts (TradingView's open-source Lightweight Charts). It shows concept drawings, cycle boundaries, and the signal with entry, stop, target and confidence.
- **Why this signal:** remove each concept token in turn and show which ones change the probability most. Do not present attention weights as an explanation.
- "No trade" is a normal output and will be the most common one. If data is late or missing, show that and give no signals.
- Log every signal, with the model version, before its outcome is known.
- Compare live inputs and signal rates with development, and warn if they drift.
- Signals only. The system never places orders.

An overlay on tradingview.com through a browser extension is an optional extra. It depends on page internals that can change, and their terms must be checked first. The data must come from our own feed, not from reading their page.

Live CME data is a separate paid service from the historical download. Check current prices before choosing a provider.

Required tests:

- **No lookahead:** cutting the data off at minute T must not change any output at or before T.
- **Replay match:** replaying a day through the live path must give exactly the training-time inputs.
- **Fills:** hand-made price paths with known answers for every order type and tie case.

## 11. Build order, scope and risks

Build one setup end to end first, then widen. Each step must pass before anything that depends on it starts.

| Step | Needs | Passes when |
|---|---|---|
| 1. Git, configs, `validate.py` | - | first four checks in section 4 pass |
| 2. Replay viewer | 1 | a past day plays minute by minute with the future hidden |
| 3. STRATEGY.md, **one setup only** | trader | exact definition and known-at time for each concept in it |
| 4. That setup end to end: state, concepts, labels, take-all, fixed rules, gradient boosting | 2, 3 | all tests pass, and 30 random days look right to the trader in the viewer |
| 5. Remaining concepts and setups | 4 | candidate count, fill rate and raw edge reported |
| 6. Encoder and pretraining | 1, cycle times | beats a simple volatility-and-time-of-day forecast in development |
| 7. Setup judge, ablations | 5, 6 | results table complete for 2020-2023 |
| 8. Freeze, 2024 rehearsal, test run | 7 | final numbers recorded once |
| 9. Live feed, paper signals, report | 8 | log running until submission |

Steps 5 and 6 can run at the same time. From step 4 onwards there is always a working demo.

**Scope**

| Must have | Should have | Extra |
|---|---|---|
| Steps 1-8 on replay, 1-2 setups | live feed and forward log, all setups, trader-judgement output | TradingView overlay, candle generation |

**Risks**

| Risk | Response |
|---|---|
| Too few candidates to train the judge | pretraining, small judge, loose thresholds, gradient boosting as fallback |
| Strategy has no raw edge | continue: whether the model finds a subset that works is the research question. Do not keep changing the strategy until the backtest looks good |
| Lookahead bug | known-at times and automatic tests, from step 4 |
| Good result by luck | main measure fixed in advance, single test run, experiment count |
| Time runs out | scope table above. Gradient boosting plus the live page is already a complete project |

Develop on the laptop (no NVIDIA GPU, 8 GB RAM) with a few months of data. Rent one GPU on vast.ai for steps 6-8. Upload only `src/`, `configs/` and the Parquet files, save checkpoints, and copy results back before destroying the instance.

## 12. Strategy

Definitions are in STRATEGY.md. The trader confirms the [CHOICE] items and checks detected setups on a chart.

## 13. First results

Gradient boosting (`src/train.py`), judged on 2020-2023. Each year was predicted by a model trained only on earlier years. Settings were fixed in advance, not tuned. 2024 and 2025-2026 are still untouched. Ranges are 95%. Full tables: `reports/setups_results.md` and `reports/read_results.md`.

Rules in force (run 5, all confirmed by the trader): tCISD only, the candle that made the SSMT may also validate it, and never against the SSMT of the next cycle up.

| Question | tCISD setups | Any-time read |
|---|---|---|
| Take everything, after costs | -0.179R (-0.200 to -0.158) | -0.071R (-0.077 to -0.065) |
| Model's picks (expected above 0.05R), after costs | -0.044R (-0.090 to +0.005) | +0.001R (-0.031 to +0.033) |
| Do guide concepts add to price data? (log loss gain) | no, worse: -0.00364 (-0.00569 to -0.00166) | no: +0.00035 (-0.00075 to +0.00149) |
| Long-or-short call right | not measured | 50.7% (50.0% to 51.5%) |

Does the HTF SSMT rule help? All tCISD entries, after costs:

| Setup is | Trades | Target hit | Average |
|---|---|---|---|
| with the HTF SSMT | 14,915 | 28.8% | -0.181R (-0.208 to -0.156) |
| no HTF SSMT standing | 10,167 | 29.3% | -0.175R (-0.203 to -0.147) |
| against it (ignored) | 11,897 | 28.9% | -0.168R (-0.195 to -0.141) |

What this means:

- **No edge is proven.** tCISD setups lose after costs. The model's own picks are slightly negative, and that loss is within the noise. The any-time picks are about break-even.
- **The HTF rule makes no measurable difference** to tCISD results. It stays because it is the trader's strategy, not because the data supports it.
- The setup confidence score is unreliable: it says 18% and gets 23%, says 43% and gets 33%. The any-time score is good up to about 32%, then too high.
- Costs are an assumption: 2 ticks slippage and $4.50 per round trip. Small stops suffer most.

### Neural model

The same transformer was trained with and without the concept channels, on 2020-2023 (`reports/neural_results.md`).

- With concepts: log loss 0.8887, picks -0.032R (-0.064 to +0.000).
- Price only: log loss 0.8874, picks -0.020R (-0.048 to +0.005).
- Concepts against price only: log loss gain -0.00126 (-0.00245 to +0.00004). Not a help.
- Gradient boosting with concepts: log loss 0.8887, picks +0.001R (-0.031 to +0.032).

**Decision,** fixed before the four-year result was seen: keep gradient boosting, stop tuning the network, finish the live system and report the finding. The planned setup judge and larger network are not built.


Earlier runs, setups picks after costs: run 1 -0.008R and run 2 -0.008R (both with itCISD, run 2 with fixed timeframes), run 3 -0.068R (tCISD only), run 4 -0.065R (HTF rule, stricter validation). Five runs have now been compared on 2020-2023, so small differences there mean little.

The replay page shows every detected setup on the chart.

### Does a tCISD predict direction at all?

No model involved. Every tCISD not against the HTF SSMT, 2017-2023, against the opposite trade at the same minute with the same size stop. 2R target, before costs.

| Cycle | Trades | tCISD | Opposite trade | Costs |
|---|---|---|---|---|
| Micro | 29,106 | -0.012R (-0.029 to +0.006) | +0.000R | 0.219R |
| 90-minute | 7,811 | -0.022R (-0.054 to +0.011) | +0.032R | 0.144R |
| Daily | 2,357 | -0.020R (-0.077 to +0.034) | +0.050R | 0.087R |
| 90-minute and daily, 9:00-10:30 | 945 | +0.069R (-0.028 to +0.159) | +0.029R | 0.090R |

The entry alone shows no directional signal, so more training on it cannot help. Next ideas must first beat the opposite trade here, before any network is trained on them.

### Is the fixed 2R target the problem?

The trader's idea: use 1.5R. Every tCISD not against the HTF SSMT, 2020-2023 (25,082 trades). 2.5R and the others were run alongside for context.

| Target | Hit | Before costs | Opposite trade | After costs |
|---|---|---|---|---|
| 1R | 47.9% | -0.005R | -0.001R | -0.172R |
| **1.5R** | 36.3% | -0.019R (-0.036 to -0.002) | +0.008R | -0.185R (-0.201 to -0.168) |
| 2R | 29.0% | -0.013R | +0.014R | -0.179R |
| 2.5R | 23.0% | -0.024R | +0.015R | -0.190R |
| 3R | 18.8% | -0.022R | +0.019R | -0.188R |

Gradient boosting retrained for 1.5R: picks -0.055R (-0.104 to -0.005), against -0.044R at 2R, and negative in all four years. The target is not the problem, so 2R stays.

### Full-size networks: written down before running

The trader chose to train the full-size pair, which reopens the earlier decision to stop at the small network. This is the design from section 7 (width 192, 6 layers). It has 5.1M weights, not the 3.7M estimated there, because the cycle conditioning takes more weights in the final code.

- Two networks, identical except for the inputs: price and concepts, or price only.
- Same data and any-minute question at all hours as the small run. Two things change: the size, and training now runs until it plateaus. The learning rate halves after 2 epochs without improvement on the six held-back months, and training stops after 6. The best epoch is kept. This was the trader's idea, adopted before any full-size result.
- Three random starts each, probabilities averaged. Only the average of all three counts.
- **Main question:** does the network with concepts have lower log loss than the one without, over 2020-2023, with the 95% range above zero?
- **Second question:** are its picks above zero after costs, with the 95% range above zero?
- 2024 opens only if both are yes. Otherwise size was not the limit, and network size is not tried again on this data.

**Result** (`reports/neural_full_results.md`), the average of all three starts:

| Network | Log loss | Picks after costs |
|---|---|---|
| Price and concepts | 0.8855 | -0.004R (-0.034 to +0.026) |
| Price only | 0.8833 | +0.001R (-0.028 to +0.030) |

- **Main question: no.** Concepts made the predictions worse: log loss gain -0.00223 (-0.00313 to -0.00131).
- **Second question: no.** The picks break even.
- Both full-size networks have lower log loss than the small ones and gradient boosting (0.8887), but that did not turn into better trades.
- So 2024 stays locked, and network size is not tried again on this data.

This does not show that the concepts are worthless to a trader. It shows that, as defined in `STRATEGY.md` and given to these models, they add nothing to what the models already get from price.

## 14. The 9:30 model: written down before running

The trader's own variant, from 104 manually backtested trades between July 2025 and June 2026 (70 wins, 28 losses, 6 break-even). It differs from the setups tested so far: it trades either index, reads everything on 1-minute candles, does not wait for a retest, and acts only at the open. The code is `src/open_model.py`.

| Part | Rule |
|---|---|
| Window | the confirming 1-minute candle closes between 9:31 and 9:50 |
| Manipulation (PO3) | an index sweeps its previous 90-minute (7:30-9:00) or 6-hour (0:00-6:00) low, with that new low made after 9:30, while another index holds. Mirrored for shorts |
| Higher cycle | a 90-minute SSMT is ignored when it is against the daily SSMT. A daily SSMT needs nothing above it |
| Confirmation | a 1-minute close above the open of the falling candles that made the low (CISD), or above the last bearish fair value gap (IFVG), whichever is lower |
| Displacement | the new leg has left a fair value gap |
| Entry | next 1-minute open, no retest |
| Stop | one tick beyond 70% retracement of the leg |
| Target | nearest untouched high of the session (5-minute swings, previous 90-minute and 6-hour highs) worth at least 1.5R, capped at 2.5R. None: no trade |
| Index | among those confirming in the same minute, the largest displacement times reward |
| Limits | first trade of the day only, closed at 12:00, no break-even stop |

**How the rules were chosen.** By agreement with the trader's journal only: 24 versions were compared on direction, index and entry price, and no profit was computed. On the 95 journal days read from the charts, the chosen version trades 75, agrees on direction on 56, on the index too on 26, and on nearly the same entry on 15. So this tests the trader's rules, not the trader's judgement, which clearly does more than the rules. The journal's own results are not evidence here.

**Pass mark,** on 2017-2023, run once. Both must hold:

- average result after costs above zero, with the whole 95% range above zero
- better than the opposite trade at the same minute, with the whole 95% range above zero

If it passes, the same code is run once on 2024, then on January to June 2025. July 2025 to June 2026 is no longer a clean test for this model. If it fails, this model is reported and not tuned. The splits by year, index and SSMT are for information and cannot rescue a fail.

**Result: failed both** (`reports/open_model_results.md`). 821 trades.

- After costs: -0.142R (-0.240 to -0.040). Before costs: +0.002R (-0.102 to +0.101).
- Against the opposite trade: -0.016R (-0.190 to +0.151).
- The target was hit 33.0% of the time. At the average reward of 2.04R, a coin flip would hit about 32.9%.

So these rules carry no directional information on 2017-2023, and the model is not tuned further. 2024 stays locked. What the rules cannot settle is the trader's own selection, since they reproduce only part of it. That needs trades written down before their outcome is known.
