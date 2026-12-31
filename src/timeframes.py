"""Candles of eight sizes at once, from 1 minute to 1 week, as they stand at the moment of a decision. Plan: NEW_PLAN.md.

python src/timeframes.py        builds data/processed/minutes.npz

A candle that is not finished yet is shown as far as it has come, never with its final high, low or close.
Everything is built from the 1-minute candles, so a fake market is made there and all sizes follow from it.
A day runs from 18:00 to 16:00 New York time, a week from Sunday evening to Friday. Arrays are [day, minute, index].
"""
import sys

import numba as nb
import numpy as np
import pandas as pd

import market
from market import INDICES, PRICES, PROCESSED

FILE = PROCESSED / "minutes.npz"
MINUTES = market.SLOTS * market.LENGTH
STEP = 5  # minutes between decisions. A fake market turns blocks of this length upside down
LAST = {"1m": 30, "5m": 36, "15m": 32, "1h": 48, "4h": 24, "6h": 20, "1d": 20, "1w": 8}  # candles shown, the open one included
SIZE = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "6h": 360}
USUAL = 20  # finished candles that say how large a candle normally is
DAYS = 14  # days that say how much volume is normal at this minute


def build():
    """Every minute of the days that market.py keeps. A minute without a trade stays at the last price."""
    with np.load(market.FILE) as f:
        days = f["days"]
    out = {p: np.zeros((len(days), MINUTES, 3), np.float32) for p in (*PRICES, "volume")}
    for i, name in enumerate(INDICES):
        parts = {}
        for kind in ("1m", "roll_context"):
            parts[kind] = pd.concat([pd.read_parquet(
                folder / f"{name.lower()}_{kind}.parquet",
                columns=["ts_utc", "ts_ny", "session_date", *PRICES, "volume", "is_roll"],
                filters=[("session_date", "<", pd.Timestamp(market.END))])
                for folder in (PROCESSED / "2010", PROCESSED)], ignore_index=True)
        df = parts["1m"]
        offset = market.log_offsets(df, parts["roll_context"])
        minute = market.session_minute(df["ts_ny"]).to_numpy()
        day = pd.Index(days).get_indexer(df["session_date"])
        keep = (minute < MINUTES) & (day >= 0)
        at = day[keep] * MINUTES + minute[keep]
        shift = offset.reindex(df["session_date"][keep]).to_numpy()
        grid = {}
        for p in PRICES:
            grid[p] = np.full(len(days) * MINUTES, np.nan)
            grid[p][at] = np.log(df[p].to_numpy()[keep]) + shift
        close = pd.Series(grid["close"]).ffill().bfill().to_numpy()
        for p in PRICES:  # measured from the first price, so that small numbers keep their precision
            x = np.where(np.isnan(grid[p]), close, grid[p]) - close[0]
            out[p][:, :, i] = x.reshape(-1, MINUTES)
        volume = np.zeros(len(days) * MINUTES, np.float32)
        volume[at] = df["volume"].to_numpy()[keep]
        out["volume"][:, :, i] = volume.reshape(-1, MINUTES)
        print(name, "done", flush=True)
        del parts, df, grid
    np.savez_compressed(FILE, **out, days=days)


@nb.njit(cache=True)
def _turn(o, h, l, c, sign, step):
    """In place: blocks of `step` minutes upside down where sign is -1, joined up again, all indices together."""
    for i in range(o.shape[1]):
        old = new = np.float64(o[0, i])
        for t in range(len(o)):
            s = sign[t // step]
            a, b = new + s * (h[t, i] - old), new + s * (l[t, i] - old)
            o[t, i] = new + s * (o[t, i] - old)
            h[t, i], l[t, i] = max(a, b), min(a, b)
            old, new = np.float64(c[t, i]), new + s * (c[t, i] - old)
            c[t, i] = new


def scramble(m, seed, step=STEP):
    """Whether the next block goes up or down becomes a coin flip. What happens inside a block stays as it was."""
    m = {k: v.copy() if k in PRICES else v for k, v in m.items()}
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], m["close"][..., 0].size // step)
    _turn(*(m[p].reshape(-1, 3) for p in PRICES), sign, step)
    return m


def load(seed=None, real=False):
    """A scrambled market for building and tuning. The real one must be asked for by name."""
    if (seed is None) == (not real):
        raise ValueError("Give a seed for a scrambled market, or real=True for the final, frozen test only")
    with np.load(FILE) as f:
        m = {k: f[k] for k in f.files}
    return m if real else scramble(m, seed)


def starts(days, name):
    """The first minute of every candle of this size, counted from the first minute of all."""
    day = np.arange(len(days)) * MINUTES
    if name == "1d":
        return day
    if name == "1w":  # 1 January 1970 was a Thursday
        week = (days.astype("datetime64[D]").astype(np.int64) + 3) // 7
        return day[np.r_[True, week[1:] != week[:-1]]]
    return (day[:, None] + np.arange(0, MINUTES, SIZE[name])).ravel()


@nb.njit(cache=True)
def _collect(o, h, l, c, v, normal, first, step):
    """All candles when finished [candle, index, 6], and the open one at the end of every step, with its number.

    As on a chart, a candle opens at its first trade. Until then it stays at the last price.
    """
    n = len(o)
    whole = np.zeros((len(first), 3, 6), np.float32)
    now = np.zeros((n // step, 3, 6), np.float32)
    which = np.zeros(n // step, np.int64)
    x = np.zeros((3, 6))
    traded = np.zeros(3, np.bool_)
    k = -1
    for t in range(n):
        if k + 1 < len(first) and first[k + 1] == t:
            k += 1
            traded[:] = False
            x[:, 4:] = 0.0
        for i in range(3):
            if not traded[i]:
                x[i, 0], x[i, 1], x[i, 2] = o[t, i], h[t, i], l[t, i]
                traded[i] = v[t, i] > 0
            x[i, 1], x[i, 2], x[i, 3] = max(x[i, 1], h[t, i]), min(x[i, 2], l[t, i]), c[t, i]
            x[i, 4] += v[t, i]
            x[i, 5] += normal[t, i]
        whole[k] = x
        if (t + 1) % step == 0:
            now[t // step], which[t // step] = x, k
    return whole, now, which


def normal_volume(volume):
    """The mean volume of each minute over the days before. The first day has only itself."""
    out = np.empty_like(volume)
    for d in range(len(volume)):
        out[d] = volume[max(0, d - DAYS):d].mean(0) if d else volume[0]
    return out


class Timeframes:
    """What is known at the end of every step: decision 0 is taken after the first five minutes, and so on."""

    def __init__(self, m, step=STEP):
        self.step, self.count = step, m["close"][..., 0].size // step
        normal = normal_volume(m["volume"])
        minutes = [m[p].reshape(-1, 3) for p in (*PRICES, "volume")] + [normal.reshape(-1, 3)]
        self.first = {name: starts(m["days"], name) for name in LAST}
        self.whole, self.now, self.which, self.usual = {}, {}, {}, {}
        for name, first in self.first.items():
            whole, now, which = _collect(*minutes, first, step)
            size = np.cumsum(np.vstack([np.zeros((1, 3)), whole[:, :, 1] - whole[:, :, 2]]), 0)
            end = np.arange(len(first) + 1)  # finished candles only, the open one is left out. One more, for what follows
            begin = np.maximum(end - USUAL, 0)
            usual = (size[end] - size[begin]) / np.maximum(end - begin, 1)[:, None]
            if name != "1w" and name != "1d" and SIZE[name] <= step:
                now = None  # always finished when a decision is taken
            self.whole[name], self.now[name], self.which[name] = whole, now, which
            self.usual[name] = np.maximum(usual, 1e-5).astype(np.float32)

    def at(self, decisions):
        """For each size: candles [decision, candle, index, 5], and how far the open one has come, 0 to 1.

        Prices are measured from the latest price, in usual candles of that size. Volume is compared with the usual
        volume of the same minutes. Candles from before the data starts are zero.
        """
        decisions, out = np.asarray(decisions), {}
        for name, last in LAST.items():
            k = self.which[name][decisions]
            ids = k[:, None] + np.arange(1 - last, 1)
            x = self.whole[name][np.maximum(ids, 0)]  # a copy, whose last candle is replaced by what is known now
            if self.now[name] is not None:
                x[:, -1] = self.now[name][decisions]
            price = (x[..., :4] - x[:, -1:, :, 3:4]) / self.usual[name][k][:, None, :, None]
            volume = np.log((x[..., 4:5] + 1) / (x[..., 5:6] + 1))
            seen = np.concatenate([np.clip(price, -20, 20), np.clip(volume, -4, 4)], -1)
            seen[ids < 0] = 0
            passed = (decisions + 1) * self.step - self.first[name][k]
            length = {"1d": MINUTES, "1w": 5 * MINUTES}.get(name) or SIZE[name]
            out[name] = seen, np.minimum(passed / length, 1).astype(np.float32)
        return out


if __name__ == "__main__":
    sys.exit(build())
