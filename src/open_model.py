"""The trader's 9:30 model as fixed rules, judged once. Definitions and pass mark: PLAN.md, section 14.

python src/open_model.py        2017-2023, writes reports/open_model_results.md

Inside the first 20 minutes after 9:30, a sweep that leaves a 90-minute or daily SSMT (manipulation)
is followed by a 1-minute close back through the move that made it (CISD or IFVG), with a fair value
gap in the new leg (displacement). Enter at the next open, stop beyond 70% of the new leg, target the nearest untouched high or low worth 1.5R or more.
"""
import numpy as np
import pandas as pd

from concepts import WARMUP_DAYS, bar_unit, direction, quarter_ids
from evaluate import by_day
from labels import cost_ticks, outcomes
from state import INDICES, M, ROOT, TICK, load_grid

OPEN, WINDOW, NOON = 930, 20, 1080  # minutes after 18:00: 9:30, its length, and 12:00
QUARTERS = {"90m": (810, 900), "daily": (360, 720)}  # start of the previous and of the current quarter
RETRACE, LEAST, MOST = 0.7, 1.5, 2.5  # stop depth, and the reward to risk the trader accepts
GAP_AGE = 30  # minutes a fair value gap can wait to be inverted


def confirmation(o, h, l, c, m):
    """Bullish: price whose close-through confirms the turn from the low at bar m. Lower of CISD and IFVG."""
    levels = []
    k = m if c[m] < o[m] else m - 1
    if c[k] < o[k]:
        while c[k - 1] < o[k - 1]:
            k -= 1
        levels.append(o[k])  # open of the run of falling candles that made the low
    for k in range(m, m - GAP_AGE, -1):
        if h[k] < l[k - 2]:
            if not (c[k:m + 1] > l[k - 2]).any():
                levels.append(l[k - 2])
            break
    return min(levels) if levels else np.inf


def untouched_highs(h, now):
    """Highs of this session that price has not traded back to: 5-minute swings, previous 90m and 6h quarters."""
    n = (now + 1) // 5
    five = h[:n * 5].reshape(n, 5).max(1)
    swing = np.flatnonzero((five[1:-1] >= five[:-2]) & (five[1:-1] > five[2:])) + 1
    spans = [(k * 5, k * 5 + 5) for k in swing] + list(QUARTERS.values())
    after = np.maximum.accumulate(h[:now + 1][::-1])[::-1]  # highest high from each bar on
    return np.array(sorted(h[a:b].max() for a, b in spans if after[b] < h[a:b].max()))


def candidates(bars, i, trend, unit):
    """Bullish trades confirmed by the close of minute i. Bearish is run on negated prices."""
    o, h, l, c = bars
    found = []
    ssmt, broke = [], np.zeros(3, bool)
    for cycle, (a, b) in QUARTERS.items():
        now = l[b:i + 1]
        swept = now.min(0) < l[a:b].min(0)
        fresh = b + now.argmin(0) >= OPEN  # manipulation belongs to the 9:30 candle
        if swept.any() and not swept.all() and (swept & fresh).any() and (cycle == "daily" or trend >= 0):
            ssmt.append(cycle)
            broke |= swept
    if not ssmt:
        return found
    for x in range(3):
        m = i - l[OPEN:i + 1, x][::-1].argmin()
        if not c[i, x] > confirmation(o[:, x], h[:, x], l[:, x], c[:, x], m):
            continue
        if not (l[m + 1:i + 1, x] > h[m - 1:i - 1, x]).any():
            continue  # no gap left behind: not a displacement
        top, low = h[m:i + 1, x].max(), l[m, x]
        stop = top - RETRACE * (top - low) - TICK[x]
        risk = c[i, x] - stop
        if risk < 2 * TICK[x]:
            continue
        reward = (untouched_highs(h[:, x], i) - c[i, x]) / risk
        reward = reward[reward >= LEAST]
        if len(reward):
            reward = min(reward[0], MOST)
            found.append({"index": x, "stop": stop, "target": c[i, x] + reward * risk, "reward": reward,
                          "extreme": low, "score": (top - low) / unit[x] * reward,
                          "ssmt": "+".join(ssmt), "broke": broke[x]})
    return found


def find_trades(g, first=WARMUP_DAYS):
    """The first confirmed trade of each session. Among indices confirming together: displacement x reward."""
    trend, unit, rows = direction(g, quarter_ids(g["sessions"]), "daily"), bar_unit(g), []
    fields = [np.asarray(g[f], np.float64) for f in ("open", "high", "low", "close")]
    for day in range(first, len(g["sessions"])):
        o, h, l, c = (f[day * M:(day + 1) * M] for f in fields)
        for i in range(OPEN, OPEN + WINDOW):
            b, best = day * M + i, []
            if not g["traded"][b].all():
                continue
            for side, bars in ((1, (o, h, l, c)), (-1, (-o, -l, -h, -c))):
                for r in candidates(bars, i, trend[b] * side, unit[b]):
                    for k in ("stop", "target", "extreme"):
                        r[k] *= side
                    best.append({"session": g["sessions"][day], "t": b + 1, "side": side, **r})
            if best:
                rows.append(max(best, key=lambda r: r["score"]))
                break
    return pd.DataFrame(rows)


def play(g, d, side=1):
    """R after the entry, before costs, and the costs. side=-1 takes the opposite trade, same distances."""
    prices, rows = [np.asarray(g[f]) for f in ("open", "high", "low", "close")], []
    for r in d.itertuples():
        entry = float(prices[0][r.t, r.index_])
        risk, gain = (entry - r.stop) * r.side, (r.target - entry) * r.side
        if risk < 2 * TICK[r.index_] or gain <= 0:  # opened beyond the stop or the target
            rows.append((np.nan, np.nan, 0))
            continue
        way = r.side * side
        code, result = outcomes(*prices, np.array([r.t]), np.array([r.index_]), np.array([way]),
                                np.array([entry - way * risk]), np.array([NOON - r.t % M]), np.array([gain / risk]))
        rows.append((result[0, 0], cost_ticks(r.index_) * TICK[r.index_] / risk, code[0, 0]))
    return np.array(rows).T


def main():
    g, rng = load_grid(), np.random.default_rng(0)
    assert g["sessions"].max() < pd.Timestamp("2024-01-01"), "later years are locked"
    d = find_trades(g).rename(columns={"index": "index_"})
    d["gross"], d["cost"], d["code"] = play(g, d)
    d["opposite"] = play(g, d, -1)[0]
    deep = d.assign(stop=d["extreme"] - d["side"] * TICK[d["index_"]])
    d["wide"] = np.subtract(*play(g, deep)[:2])
    days = len(g["sessions"]) - WARMUP_DAYS
    d = d.dropna(subset=["gross"]).reset_index(drop=True)
    d["net"] = d["gross"] - d["cost"]

    def cell(values, mask=slice(None)):
        x = values[mask].dropna()
        return "{:+.3f} ({:+.3f} to {:+.3f})".format(*by_day(x, d.loc[x.index, "session"], rng))

    lines = ["# The 9:30 model, 2017 to 2023", "",
             "Rules and pass mark were written in PLAN.md, section 14, before this was run. Ranges are 95%.", "",
             f"{len(d):,} trades in {days:,} sessions. Target hit {(d['code'] == 1).mean():.1%}, "
             f"stopped {(d['code'] == 2).mean():.1%}. Average reward to risk {d['reward'].mean():.2f}, "
             f"average cost {d['cost'].mean():.3f}R.", "", "| | Average R (95% range) |", "|---|---|",
             f"| **After costs** | **{cell(d['net'])}** |", f"| Before costs | {cell(d['gross'])} |",
             f"| Opposite trade, before costs | {cell(d['opposite'])} |",
             f"| **Better than the opposite trade by** | **{cell(d['gross'] - d['opposite'])}** |", "",
             "For information only, after costs:", "", "| | Trades | Average R (95% range) |", "|---|---|---|"]
    groups = [(str(y), d["session"].dt.year == y) for y in range(2017, 2024)]
    groups += [(name, d["index_"] == i) for i, name in enumerate(INDICES)]
    groups += [("Long", d["side"] > 0), ("Short", d["side"] < 0)]
    groups += [("Index that held", ~d["broke"].astype(bool)), ("Index that broke", d["broke"].astype(bool))]
    groups += [("Only a " + k + " SSMT" if "+" not in k else "Both SSMTs", d["ssmt"] == k)
               for k in ("90m", "daily", "90m+daily")]
    lines += [f"| {name} | {mask.sum():,} | {cell(d['net'], mask)} |" for name, mask in groups]
    lines.append(f"| Stop beyond the extreme instead | {d['wide'].notna().sum():,} | {cell(d['wide'])} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "reports" / "open_model_results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
