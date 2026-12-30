"""Patterns drawn by the computer, and fake markets that are livelier than coin flips. Plan: STEPS.md, step 5.

A drawn pattern weighs past moves in a random way, may look at one index, all, a difference or a vote, may need
unusual volume or size, and works at some hours for some candles. The same function follows a pattern through a market
(as practice for the reader) and hides one in it (to test what a method finds). It goes candle by candle and can
only use earlier ones.
"""
import numba as nb
import numpy as np

import exam
from market import SLOTS, flip, load
from network import inputs

DAYS = 5  # how many earlier days a pattern may look at


def draw(rng):
    """The numbers of a random pattern."""
    kind = rng.choice(["one", "window", "fading", "wave", "same time"], p=[0.1, 0.35, 0.2, 0.15, 0.2])
    n = int(np.exp(rng.uniform(np.log(2), np.log(97))))
    if kind == "one":  # a single candle, some time ago
        lags, weights = np.array([n - 2]), np.ones(1)
    elif kind == "window":
        first = int(rng.integers(0, 9)) if rng.random() < 0.3 else 0
        lags, weights = np.arange(first, first + n), np.ones(n)
    elif kind == "fading":
        lags = np.arange(min(3 * n, 132))
        weights = np.exp(-lags / n)
    elif kind == "wave":
        n = max(n, 4)
        lags = np.arange(min(2 * n, 132))
        weights = np.cos(2 * np.pi * lags / n + rng.uniform(0, 2 * np.pi)) * np.exp(-lags / n)
    else:  # the half hour to be traded, on earlier days
        lags = SLOTS * np.arange(1, rng.integers(1, DAYS + 1) + 1) - 1
        weights = np.ones(len(lags))
    index = rng.permutation(3)
    first = int(rng.integers(1, 30)) if rng.random() < 0.5 else 1
    return dict(lags=lags.astype(np.int64), weights=weights.astype(np.float64),
                series=int(rng.choice(3, p=[0.6, 0.2, 0.2])),  # moves, only their signs, or moves times volume
                combine=int(rng.choice(5, p=[0.15, 0.4, 0.15, 0.15, 0.15])),  # one, mean, difference, 2 or 3 votes
                a=int(index[0]), b=int(index[1]), unusual=float(rng.choice([0, 0.5, 1, 1.5])),
                gate=int(rng.choice(5, p=[0.5, 0.125, 0.125, 0.125, 0.125])),  # none, volume high, low, size high, low
                first=first, last=int(min(SLOTS, first + rng.integers(8, 44))) if first > 1 else SLOTS,
                hold=int(rng.integers(1, 5)), sign=float(rng.choice([-1, 1])))


@nb.njit(cache=True)
def _play(x, busy, size, lags, weights, series, combine, a, b, unusual, gate, first, last, hold, sign, coin, edge, way, slots=SLOTS):
    """The side of the pattern in every candle. Where edge is not negative, the market is made up along the way."""
    n = len(x)
    side, event = np.zeros(n), np.zeros(n)
    s, q = np.zeros(3), np.zeros(3)
    longest = lags[-1] + 1
    for k in range(n):
        t = k % slots
        if k > max(longest, 5 * slots) and first <= t < last:
            e = k - 1  # the last finished candle
            open_ = gate == 0 or (gate == 1 and busy[e] > 0.3) or (gate == 2 and busy[e] < -0.3) \
                or (gate == 3 and size[e] > 1.4) or (gate == 4 and size[e] < 0.6)
            if open_:
                s[:] = 0.0
                q[:] = 0.0
                for j in range(len(lags)):
                    i = e - lags[j]
                    for c in range(3):
                        v = way[i] * x[i, c]
                        if series == 1:
                            v = np.sign(v)
                        elif series == 2:
                            v *= np.exp(busy[i])
                        s[c] += weights[j] * v
                        q[c] += (weights[j] * v) ** 2
                if combine >= 3:
                    votes = np.sign(s[0]) + np.sign(s[1]) + np.sign(s[2])
                    event[k] = np.sign(votes) if abs(votes) == (1 if combine == 3 else 3) else 0.0
                else:
                    z = s[a] if combine == 0 else s.mean() if combine == 1 else s[a] - s[b]
                    usual = np.sqrt(q[a] if combine == 0 else q.mean() if combine == 1 else (q[a] + q[b]) / 8)
                    event[k] = np.sign(z) if abs(z) > unusual * usual else 0.0
        for j in range(k, k - 1 - min(hold - 1, t), -1):
            if event[j] != 0:
                side[k] = sign * event[j]
                break
        if edge[k] >= 0:
            p = (1 + edge[k]) / 2 if side[k] != 0 else 0.5
            way[k] = (side[k] if side[k] != 0 else 1.0) * (1.0 if coin[k] < p else -1.0)
    return side


@nb.njit(cache=True)
def _follow(rows, x, busy, size, lags, weights, series, combine, a, b, unusual, gate, first, last, hold, sign, slots):
    """The sides of _play in these candles only, for a market that stays as it is."""
    side = np.zeros(len(rows), np.int8)
    s, q = np.zeros(3), np.zeros(3)
    longest = max(lags[-1] + 1, 5 * slots)
    for r in range(len(rows)):
        t = rows[r] % slots
        for back in range(min(hold - 1, t) + 1):  # the latest event that still holds
            e = rows[r] - back - 1  # the last finished candle then
            if e + 1 <= longest or not first <= t - back < last:
                continue
            if (gate == 1 and busy[e] <= 0.3) or (gate == 2 and busy[e] >= -0.3) or (gate == 3 and size[e] <= 1.4) or (gate == 4 and size[e] >= 0.6):
                continue
            s[:] = 0.0
            q[:] = 0.0
            for j in range(len(lags)):
                i = e - lags[j]
                more = np.exp(busy[i]) if series == 2 else 1.0
                for c in range(3):
                    v = weights[j] * (np.sign(x[i, c]) if series == 1 else x[i, c] * more)
                    s[c] += v
                    q[c] += v * v
            if combine >= 3:
                votes = np.sign(s[0]) + np.sign(s[1]) + np.sign(s[2])
                event = np.sign(votes) if abs(votes) == (1 if combine == 3 else 3) else 0.0
            else:
                z = s[a] if combine == 0 else s.mean() if combine == 1 else s[a] - s[b]
                usual = np.sqrt(q[a] if combine == 0 else q.mean() if combine == 1 else (q[a] + q[b]) / 8)
                event = np.sign(z) if abs(z) > unusual * usual else 0.0
            if event != 0:
                side[r] = sign * event
                break
    return side


def _views(m):
    """Moves in units of the usual candle, volume against the usual, and size, the last two averaged over the indices."""
    moves, volume, _, _ = inputs(m)
    return moves[:, :, 3].astype(np.float64), volume.mean(1).astype(np.float64), np.abs(moves[:, :, 1] - moves[:, :, 2]).mean(1).astype(np.float64)


def held(patterns, m):
    """The side of each pattern in this market, [candle, pattern]."""
    x, busy, size = _views(m)
    off, way = np.full(len(x), -1.0), np.ones(len(x))
    return np.stack([_play(x, busy, size, *p.values(), off, off, way).astype(np.int8) for p in patterns], 1)


def signs(m, pattern, edge, seed):
    """Which candles to turn upside down (-1) to hide this pattern, and the side it was on, [candle]."""
    x, busy, size = _views(m)
    points = np.where(x.mean(1) >= 0, 1.0, -1.0)
    way = np.ones(len(x))
    coin = np.random.default_rng(seed).random(len(x))
    side = _play(points[:, None] * x, busy, size, *pattern.values(), coin, np.full(len(x), float(edge)), way)
    return way * points, side


def hide(m, pattern, edge, seed):
    """A fake market with this pattern in it, and the side it was on, [day, candle]."""
    sign, side = signs(m, pattern, edge, seed)
    return flip(m, sign), side.reshape(-1, SLOTS)


def edge_for(m, pattern, strength):
    """How much to load the coin for this Sharpe ratio, like exam.edge_for."""
    first, last = exam.splits(m["days"])[0][0], exam.splits(m["days"])[-1][1]
    points = np.where(inputs(m)[0][:, :, 3].mean(1) >= 0, 1.0, -1.0)
    body = (points * (m["close"] - m["open"]).reshape(-1, 3).mean(1)).reshape(-1, SLOTS)
    edge = 0.1
    for seed in (1, 2, 3):
        fake, side = hide(m, pattern, edge, seed)
        expected = (np.abs(side) * body).sum(1)[first:last].mean()
        spread = exam.daily(exam.follow(side), fake)[first:last].std()
        if not expected > 0 or (np.abs(side) > 0).mean() < 0.01:
            raise ValueError("hardly ever happens")
        edge = strength / np.sqrt(252) * spread / expected
        if edge > 0.6:
            raise ValueError("cannot be that strong")
    return float(edge)


def drawn_market(number, strength):
    """A practice market with a pattern drawn by the computer. The same number always gives the same market."""
    m = load(seed=30_000_000 + number)
    rng = np.random.default_rng([number, 77])
    for _ in range(50):
        try:
            pattern = draw(rng)
            return hide(m, pattern, edge_for(m, pattern, strength), 31_000_000 + number)
        except ValueError:
            continue
    raise ValueError(f"No usable pattern for {number}")


@nb.njit(cache=True)
def _lively(size, coin, pull, reach, fear):
    way = np.ones(len(size))
    for k in range(len(size)):
        p = 0.5 - fear[k] * (size[k] > 1.5)  # large candles fall more often than they rise
        n = reach[k]
        if k > n:
            s = 0.0
            for j in range(k - n, k):
                s += way[j] * size[j]
            p += pull[k] * np.sign(s)
        way[k] = 1.0 if coin[k] < p else -1.0
    return way


def lively(m, seed):
    """A fake market whose habits change every one to six months: following its last moves, or going against them,
    more or less strongly, with large candles that tend to be falls."""
    x, _, size = _views(m)
    rng, n = np.random.default_rng([seed, 78]), len(x)
    pull, reach, fear, k = np.zeros(n), np.ones(n, np.int64), np.zeros(n), 0
    while k < n:
        end = k + SLOTS * int(rng.integers(20, 126))
        pull[k:end], reach[k:end], fear[k:end] = rng.uniform(-0.15, 0.15), rng.integers(1, 45), rng.uniform(0, 0.15)
        k = end
    points = np.where(x.mean(1) >= 0, 1.0, -1.0)
    return flip(m, points * _lively(size, rng.random(n), pull, reach, fear))
