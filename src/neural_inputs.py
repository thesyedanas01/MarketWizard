"""Everything the neural model sees, minute by minute, and the question it must answer.

python src/neural_inputs.py --out FOLDER

Channels per minute and index:
  price     15 values describing the bar and where it sits in the day
  concepts  the strategy, as events on the minute they became known (SSMT formed or failed, level
            swept, tCISD validated, tCISD entry) and as the current state of every other concept
Row b uses bars up to and including b.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from concepts import CONTEXT_TF, CYCLES, bar_unit, context, divergence, quarter_ids, scan_tcisd, segments
from labels import TARGETS, outcomes
from make_examples import READ_LIMIT, READ_STOP
from state import FIELDS, M, load_grid

FIRST = 15  # sessions needed before the first one used
LAST = M - 30  # latest decision minute
PRICE = ["gap", "body", "upper", "lower", "alone", "volume", "traded", "volatility", "from_open",
         "from_high", "from_low", "from_last_high", "from_last_low", "from_last_close", "range"]
# How a channel changes when the market is turned upside down: (partner, sign)
PRICE_MIRROR = {"gap": ("gap", -1), "body": ("body", -1), "upper": ("lower", 1), "lower": ("upper", 1),
                "alone": ("alone", -1), "from_open": ("from_open", -1), "from_high": ("from_low", -1),
                "from_low": ("from_high", -1), "from_last_high": ("from_last_low", -1),
                "from_last_low": ("from_last_high", -1), "from_last_close": ("from_last_close", -1)}
CLOCK = {"quarter_day", "quarter_90", "quarter_micro", "minute_in_90"}  # the phase input has these


def phase_table():
    """[weekday, minute, 13]: position in each cycle, and the weekday."""
    minute = np.arange(M)
    waves = [f(2 * np.pi * minute / p) for p in (M, 360, 90, 22.5) for f in (np.sin, np.cos)]
    waves = np.broadcast_to(np.stack(waves, 1), (5, M, 8))
    days = np.broadcast_to(np.eye(5)[:, None], (5, M, 5))
    return np.concatenate([waves, days], 2).astype(np.float32)


class Market:
    """Price channels and outcome labels, one session at a time."""

    def __init__(self, g):
        self.g, self.unit = g, bar_unit(g)
        starts = np.arange(0, len(self.unit), M)
        high = np.maximum.reduceat(g["high"], starts, axis=0)
        low = np.minimum.reduceat(g["low"], starts, axis=0)
        close = np.asarray(g["close"][M - 1::M])
        day_range = pd.DataFrame(high - low).rolling(10, min_periods=5).mean().to_numpy()
        self.yesterday = [np.vstack([x[:1] * np.nan, x[:-1]]) for x in (high, low, close, day_range)]

    def price(self, day):
        """[index, minute, 15]"""
        part = slice(day * M, (day + 1) * M)
        o, h, l, c = (np.asarray(self.g[f][part]) for f in FIELDS)
        unit, volume = self.unit[part], np.asarray(self.g["volume"][part])
        ph, pl, pc, day_range = (x[day] for x in self.yesterday)
        before = np.vstack([np.asarray(self.g["close"][day * M - 1])[None], c[:-1]])
        top, bottom = np.maximum.accumulate(h), np.minimum.accumulate(l)
        usual = np.cumsum(volume, 0) / np.arange(1, M + 1)[:, None]
        move = (c - before) / unit
        x = [(o - before) / unit, (c - o) / unit, (h - np.maximum(o, c)) / unit, (np.minimum(o, c) - l) / unit,
             move - move.mean(1, keepdims=True), np.log((volume + 1) / (usual + 1)),
             np.asarray(self.g["traded"][part]), 3 * np.log(unit / day_range * 30),
             *(4 * (c - y) / day_range for y in (o[0], top, bottom, ph, pl, pc)), 4 * (top - bottom) / day_range]
        x = np.stack(x, 2).transpose(1, 0, 2).astype(np.float32)
        return np.clip(np.nan_to_num(x), -10, 10)

    def labels(self, day):
        """Outcome code for a decision after each bar: [index, minute, side, target]. -1: not asked."""
        code = np.full((3, M, 2, 3), -1, np.int8)
        part = slice(day * M, (day + 1) * M)
        path = [np.asarray(self.g[f][part]) for f in FIELDS]
        t, a, d = (x.ravel() for x in np.meshgrid(np.arange(1, LAST), [0, 1, 2], [1, -1], indexing="ij"))
        stop = path[3][t - 1, a].astype(np.float64) - d * READ_STOP * self.unit[part][t - 1, a]
        ok = np.asarray(self.g["traded"][part])[t, a] & ((path[0][t, a] - stop) * d > 0)
        t, a, d, stop = t[ok], a[ok], d[ok], stop[ok]
        found, _ = outcomes(*path, t, a, d, stop, np.full(len(t), READ_LIMIT), TARGETS)
        code[a, t - 1, (d < 0).astype(int)] = found
        return code


def concept_channels(g, q):
    """Yield (name, bullish values, bearish values or None, sign when mirrored)."""
    low, neg_high, T = np.asarray(g["low"]), -np.asarray(g["high"]), len(q["day"])
    for name in CONTEXT_TF:
        start, seg = segments(q[name])
        new = np.zeros(T, bool)
        new[start] = True
        formed, failed, first = [], [], []
        for x in (low, neg_high):
            on, swept = divergence(x, seg, start)
            before = np.r_[False, on[:-1]] & ~new
            formed.append(on & ~before)
            failed.append(before & ~on)
            first.append(swept & ~(np.vstack([swept[:1] & False, swept[:-1]]) & ~new[:, None]))
        for what, pair in (("ssmt_formed", formed), ("ssmt_failed", failed), ("level_swept", first)):
            yield f"{what}_{name}", *pair, 1
    done = {}
    for name, side, entries, valids in scan_tcisd(g, q):
        tf = CYCLES[name][1]
        valid, entry = np.zeros((T, 3), bool), np.zeros((T, 3), bool)
        valid[(valids[:, 0] + 1) * tf - 1, valids[:, 1]] = True  # known when that candle closes
        entry[(entries[:, 2].astype(int) + 1) * tf - 1, entries[:, 1].astype(int)] = True
        done[name, side] = valid, entry
    for name in CYCLES:
        for i, what in enumerate(("tcisd_valid", "tcisd_entry")):
            yield f"{what}_{name}", done[name, 1][i], done[name, -1][i], 1
    for name, group, kind, values in context(g, q):
        if group != "qt" or name.endswith("_against") or name in CLOCK:
            continue
        if kind == "pair":
            yield name, *values, 1
        elif kind == "position":
            yield name, np.asarray(values) - 0.5, None, -1
        else:
            yield name, values, None, -1 if kind == "signed" else 1


def squash(x):
    """One fixed scale for distances, ages and flags. Nothing is fitted to the data."""
    x = np.nan_to_num(np.asarray(x, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.sign(x) * np.log1p(np.abs(x))


def build(g, out, days):
    """Write x.npy [session, index, minute, channel], y.npy and about.json for the given sessions."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q, market = quarter_ids(g["sessions"]), Market(g)
    rows = (np.asarray(days)[:, None] * M + np.arange(M)).ravel()
    names, partner, columns = list(PRICE), dict(PRICE_MIRROR), []
    for name, a, b, sign in concept_channels(g, q):
        for label, values in ((name, a),) if b is None else ((f"{name}+", a), (f"{name}-", b)):
            names.append(label)
            other = label if b is None else name + ("-" if label.endswith("+") else "+")
            partner[label] = (other, sign)
            v = np.asarray(values)[rows]
            v = np.repeat(v[:, None], 3, 1) if v.ndim == 1 else v
            columns.append(squash(v).reshape(len(days), M, 3).transpose(0, 2, 1).astype(np.float16))
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.float16, (len(days), 3, M, len(names)))
    y = np.lib.format.open_memmap(out / "y.npy", "w+", np.int8, (len(days), 3, M, 2, 3))
    for i, d in enumerate(days):
        x[i, ..., :len(PRICE)] = market.price(d)
        x[i, ..., len(PRICE):] = np.stack([c[i] for c in columns], -1)
        y[i] = market.labels(d)
    x.flush(), y.flush()
    swap = [names.index(partner.get(n, (n, 1))[0]) for n in names]
    about = {"names": names, "price": len(PRICE), "swap": swap, "sign": [partner.get(n, (n, 1))[1] for n in names],
             "sessions": [str(g["sessions"][d].date()) for d in days], "grid_day": [int(d) for d in days]}
    (out / "about.json").write_text(json.dumps(about))
    return about


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    grid = load_grid()
    about = build(grid, parser.parse_args().out, np.arange(FIRST, len(grid["sessions"])))
    print(f"{len(about['sessions'])} sessions, {about['price']} price and "
          f"{len(about['names']) - about['price']} concept channels")
