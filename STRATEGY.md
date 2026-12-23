# Strategy: exact definitions

Exact code definitions, in our own words, of trading ideas by others: Quarterly Theory (Trader Daye), ICT concepts, and the tCISD (Bucko, Oracle Insights). Credit for the ideas is theirs. Mistakes in the definitions are ours.

**[CHOICE]** marks a place where the guide is vague and we picked one reading. The trader should confirm or correct these.

All times are New York. A signal may be given at any minute the market is open.

## Cycles

| Cycle | Quarters | Read on |
|---|---|---|
| Monthly | weeks | 4-hour candles |
| Weekly | days, Monday to Friday | 1-hour |
| Daily | 18:00, 00:00, 06:00, 12:00 | 15-minute |
| 90-minute | four per daily quarter, from 18:00 | 5-minute |
| Micro | four of 22.5 minutes per 90 | 1-minute |

- Confirmed by the trader: daily on 15-minute, 90-minute on 5-minute, micro on 1-minute. tCISD, hidden SSMT, PSP, fair value gaps and SMT fill all follow this.
- Candles are counted from 18:00 and restart every session, so the last 4-hour candle (14:00 to 17:00) is short.
- [CHOICE] A 1-minute bar belongs to the micro quarter in which it starts, so 09:22 is Q1 and 09:23 is Q2.
- [CHOICE] Friday is compared with Thursday, and Monday with Friday, as the guide allows.

## Concepts in the code

| Concept | Definition | Known when |
|---|---|---|
| True open | open of quarter 2: midnight (day), 07:30 style (90-minute), second micro quarter, Tuesday's session (week) | that bar closes |
| Stacked opens | 90-minute true open below the day's, price below both. Mirrored for shorts | bar close |
| SSMT | in this quarter at least one index has traded below its previous-quarter low, and at least one has not. Mirrored for highs | the sweeping bar closes |
| SSMT failure | all three have swept the level | bar close |
| Hidden SSMT | same test on candle closes, when no wick SSMT exists | candle close |
| tCISD mark | the very first candle to run past the previous quarter's extreme, on the index that swept. It must close bearish for a bullish SSMT, bullish for a bearish one. If not, look left to the most recent candle that did | candle close |
| tCISD valid | a candle closes beyond the mark's open while the SSMT still stands. When the mark is an earlier candle, the candle that made the SSMT may itself validate it. Confirmed by the trader | that close |
| tCISD entry | a later candle returns to the mark's open and closes back on the right side | that close |
| tCISD failure | before the entry, a candle closes beyond the mark's close the wrong way, or takes the SSMT extreme. No trade | that close |
| PSP | three-candle swing on at least one index, whose middle candle closed up on one index and down on another | candle 3 closes |
| Fair value gap | candle 3's low is above candle 1's high. Mirrored for shorts | candle 3 closes |
| SMT fill | a gap on two or more indices at once, filled to different stages: none, under half, over half, full | candle close |
| Closure signature | continuation: closed beyond the previous range. Reversal: swept one side and closed inside. Otherwise neutral | candle close |
| Draw on liquidity | distance to the previous 90-minute, 4-hour, 6-hour, day and week high and low | candle close |
| Premium / discount | place in the previous range of those same periods | candle close |
| Revolving open | open of the current 90-minute quarter | bar close |
| Defining range | high to low of 20:00 to midnight | midnight |

## Trades

- **Entry:** next 1-minute open after the signal candle closes.
- **Stop:** the SSMT extreme.
- **Target:** 2R, the guide's minimum. 1R and 3R results are also stored.
- [CHOICE] **Time limit:** 90 minutes (micro), 6 hours (90-minute), end of session (daily). Nothing is held past 17:00.
- [CHOICE] **Skipped:** setups whose costs exceed half the risk.
- **Costs:** 2 ticks of slippage plus $4.50 round trip per full-size contract. The trader confirmed the $4.50. The slippage is our assumption.

## Higher cycle SSMT comes first

The trader's rule: with a bullish daily SSMT, look for bullish 90-minute setups and ignore bearish ones.

| Trade | Follows |
|---|---|
| Micro setup | 90-minute SSMT |
| 90-minute setup | daily SSMT |
| Daily setup | weekly SSMT |
| Any-time read | daily SSMT |

- **Against it:** ignored. Never offered, and left out of training.
- **With it:** preferred. The model is told, along with the weekly, daily and 90-minute directions.
- **No standing SSMT above:** still allowed, and labelled. Confirmed by the trader.
- [CHOICE] **How long an SSMT sets the direction:** until all three sweep in its own quarter, or an index that made it later trades past the extreme it made, or a newer opposite SSMT forms on the same cycle. At most 10 sessions.

## Any-time read

For minutes with no setup, the model still scores long and short on each index:

- [CHOICE] stop at 6 times the average 1-minute range of the last hour, target 2R, limit 4 hours
- the answer includes "no trade" when the expected result does not cover costs

## Left out on purpose

- itCISD (inverse tCISD): removed as a signal at the trader's request

## In the guide but not in the code yet

- Monthly and yearly true opens, distortion weeks, quarterly and yearly cycles
- True order block, and entries one time frame below a PSP
- PSP soup and OSOK as separate setups. The model sees their parts, but they are not candidates
- Weekly and monthly swing trades held for days
- News calendar, Fed speakers, holidays. These need a separate data source
- Forex relations
- Break-even stop at 1R, partial exits