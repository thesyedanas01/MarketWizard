"""The exam every method must pass on fake markets before it may see the real one. Plan: DISCOVERY.md.

python src/exam.py        checks that the exam is fair, with the simplest method: the best of many random rules

A fake market is the real one with its half hours turned upside down at random. Hiding a pattern in it means
loading that coin: while the pattern is active, the candle goes its way a little more often than not. Candle
sizes, volume and time of day are untouched, so nothing but the direction gives the pattern away.

A method is a function learn(market, seed) that returns decide(market): the wanted position, -1 to 1, for
[day, candle, index]. The position for a candle may only use candles before it.
"""
import sys
from functools import partial
from multiprocessing import Pool

import numba as nb
import numpy as np

from market import PRICES, SLOTS, flip, load
from rules import Desk, pieces, random_rule, score, sharpe

PATTERNS = {
    "big_move": "after an unusually large candle, the next three go the same way",
    "failed_break": "after the high or low of the last 44 candles is broken, the next three go back",
    "late_day": "from 15:00 to 16:00 the move since 9:30 continues",
    "volume": "after a candle with unusual volume for its time of day, the next three go the same way",
    "rhythm": "a weighted mix of the last 32 moves points the way. Rules cannot say this exactly",
}
YEARS = range(2013, 2024)  # each is traded by a model that learned from the days before it
METHODS = 2  # the neural network and rule evolution: two chances to be lucky, so a stricter mark for each
LUCK = 0.05 / METHODS
Z = 2.2414  # half-width of a 97.5% range, in standard errors


@nb.njit(cache=True)
def _directions(kind, move, up, down, start, busy, coin, edge):
    """Direction of every candle and the side the pattern was on, one candle at a time.

    move, up, down: size of each candle's move, and its reach with and against it, averaged over the indices.
    """
    n, hold = len(move), 3
    way, side = np.ones(n), np.zeros(n)
    close, high, low = np.zeros(n), np.zeros(n), np.zeros(n)
    event, opened = np.zeros(n), 0.0
    weights = np.array([np.cos(2 * np.pi * j / 16) * np.exp(-j / 16) for j in range(32)])
    for k in range(n):
        t = k % SLOTS
        if k > SLOTS and t > 0:
            if kind == 2:
                if t >= 42:
                    side[k] = np.sign(close[k - 1] - opened)
            elif kind == 4:
                s = q = 0.0
                for j in range(32):
                    x = weights[j] * way[k - 1 - j] * move[k - 1 - j]
                    s += x
                    q += x * x
                side[k] = np.sign(s) if s * s > q else 0.0
            else:
                for j in range(k - 1, k - 1 - min(hold, t), -1):
                    if event[j] != 0:
                        side[k] = event[j]
                        break
        if side[k] != 0:
            way[k] = side[k] if coin[k] < (1 + edge) / 2 else -side[k]
        else:
            way[k] = 1.0 if coin[k] < 0.5 else -1.0
        before = close[k - 1] if k else 0.0
        close[k] = before + way[k] * move[k]
        high[k] = before + (up[k] if way[k] > 0 else down[k])
        low[k] = before - (down[k] if way[k] > 0 else up[k])
        if t == 31:
            opened = before + way[k] * start[k]
        if k >= SLOTS and t > 0:
            if kind == 0 and move[k] > 2.5 * move[k - SLOTS:k].mean():
                event[k] = way[k]
            elif kind == 1:
                event[k] = (low[k] < low[k - SLOTS:k].min()) - 1.0 * (high[k] > high[k - SLOTS:k].max())
            elif kind == 3 and busy[k] > 2:
                event[k] = way[k]
    return way, side


def _sizes(m):
    """What the pattern sees: the average of the three indices, with every candle pointing up."""
    o, h, l, c = (m[p].reshape(-1, 3).mean(1) for p in PRICES)
    before = np.r_[o[0], c[:-1]]
    points = np.where(c >= before, 1.0, -1.0)
    up, down = np.where(points > 0, h - before, before - l), np.where(points > 0, before - l, h - before)
    v = m["volume"].astype(np.float64)
    usual = np.full_like(v, np.inf)
    for d in range(14, len(v)):
        usual[d] = np.maximum(v[d - 14:d].mean(0), 1)
    return points, (points * (c - before), up, down, points * (o - before), (v / usual).mean(2).ravel())


def hide(m, pattern, edge, seed):
    """A fake market with a pattern in it, and the answer: the side the pattern was on, [day, candle]."""
    points, sizes = _sizes(m)
    coin = np.random.default_rng(seed).random(len(points))
    way, side = _directions(list(PATTERNS).index(pattern), *sizes, coin, edge)
    return flip(m, way * points), side.reshape(-1, SLOTS)


def edge_for(m, pattern, strength):
    """How much to load the coin so that trading the hidden pattern itself has this yearly Sharpe ratio."""
    if strength == 0:
        return 0.0
    points, (move, _, _, start, _) = _sizes(m)
    edge = 0.1
    for seed in (1, 2, 3, 4):
        fake, side = hide(m, pattern, edge, seed)
        expected = (np.abs(side) * (move - start).reshape(-1, SLOTS)).sum(1).mean()  # a day, for a sure coin
        spread = daily(np.repeat(side[:, :, None], 3, 2), fake).std()
        edge = strength / np.sqrt(252) * spread / expected
        if edge > 1:
            raise ValueError(f"{pattern} cannot be that strong")
    return edge


@nb.njit(cache=True)
def _fill(want, can):
    held = np.zeros_like(want)
    for a in range(want.shape[2]):
        for d in range(len(want)):
            now = 0.0
            for t in range(SLOTS):
                if can[d, t, a]:
                    now = want[d, t, a]
                held[d, t, a] = now
    return held


def daily(want, m, costs=False):
    """Profit of each day, averaged over the indices. An order that cannot be filled leaves the position as it is."""
    held = _fill(np.clip(np.asarray(want, np.float64), -1, 1), m["can"])
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    profit = (held * (after - m["open"])).sum(1)
    if costs:
        flat = np.zeros_like(held[:, :1])
        profit -= np.abs(np.diff(held, axis=1, prepend=flat, append=flat)).sum(1) * m["cost"].mean(1) / 2
    return profit.mean(1)


def cut(m, end):
    """The market up to day `end`. Copied, so that later days cannot be reached through it."""
    return {k: v[:end].copy() for k, v in m.items()}


def splits(days):
    """First and last+1 day number of each traded year."""
    year = days.astype("datetime64[Y]").astype(int) + 1970
    return [(int(np.searchsorted(year, y)), int(np.searchsorted(year, y, "right"))) for y in YEARS]


def walk_forward(learn, m, seed=0):
    """Learn from the past, trade the next year, for every year. Returns the wanted positions of all of them."""
    parts = []
    for start, end in splits(m["days"]):
        decide = learn(cut(m, start), seed)
        parts.append(decide(cut(m, end))[start:end])
    return np.concatenate(parts)


def traded(m):
    first, last = splits(m["days"])[0][0], splits(m["days"])[-1][1]
    return {k: v[first:last] for k, v in m.items()}


def peeks(decide, m, day, candle, seed=0):
    """True if a decision up to this candle changes when it and everything after it are replaced."""
    k = day * SLOTS + candle
    rng = np.random.default_rng(seed)
    other = {}
    for name, v in m.items():
        if name in (*PRICES, "volume"):
            flat = v.reshape(-1, 3).copy()
            flat[k:] = flat[rng.permutation(len(flat))[:len(flat) - k]] + (name in PRICES) * 0.5
            v = flat.reshape(v.shape)
        other[name] = v
    before, after = (np.asarray(decide(x)).reshape(-1, 3)[:k + 1] for x in (m, other))
    return not np.array_equal(before, after)


def passes(profit, luck=None):
    """Both needed: the whole 97.5% range of the daily profit above zero, and better than 97.5% of the Sharpe
    ratios `luck` that the same method got on markets with nothing hidden."""
    clear = profit.mean() > Z * profit.std(ddof=1) / np.sqrt(len(profit))
    if luck is None:
        return bool(clear)
    return bool(clear and (1 + np.sum(np.asarray(luck) >= sharpe(profit))) / (1 + len(luck)) <= LUCK)


# The simplest method, to check the exam itself. Rules cannot see the future (tests/test_rules.py), so each one
# is traded once over the whole history and every year chooses among them by the days before it.

def best_random_rules(m, rules, team=10, alike=0.7):
    """Daily profit over the traded years of the best rules so far that behave differently, equally weighted."""
    desk = Desk(m)
    profit = np.array([desk.daily(r) for r in rules])
    parts = []
    for start, end in splits(m["days"]):
        past = profit[:, :start]
        marks = np.array([score(p, pieces(r)) for p, r in zip(past, rules)])
        chosen = []
        for i in np.argsort(-marks)[:200]:
            if marks[i] > 0 and all(abs(np.corrcoef(past[i], past[j])[0, 1]) < alike for j in chosen):
                chosen.append(i)
            if len(chosen) == team:
                break
        parts.append(profit[chosen, start:end].mean(0) if chosen else np.zeros(end - start))
    return np.concatenate(parts)


def _one(rules, job):
    pattern, strength, edge, seed = job
    m = load(seed=seed)
    side = None
    if strength:
        m, side = hide(m, pattern, edge, seed + 1000)
    got = best_random_rules(m, rules)
    known = sharpe(daily(np.repeat(side[:, :, None], 3, 2), m)[-len(got):]) if strength else 0.0
    return pattern, strength, known, sharpe(got), passes(got)


def main(count=1500, nothing=24, strengths=(2, 3), repeats=2):
    rng = np.random.default_rng(0)
    rules = [random_rule(rng) for _ in range(count)]
    m = load(seed=0)
    jobs = [("nothing", 0, 0.0, s) for s in range(1, nothing + 1)]
    for p in PATTERNS:
        for s in strengths:
            jobs += [(p, s, edge_for(m, p, s), 100 + r) for r in range(repeats)]
    with Pool(4) as pool:
        for pattern, strength, known, got, ok in pool.imap(partial(_one, rules), jobs):
            print(f"{pattern:13} hidden {strength}  pattern itself {known:5.2f}  random rules {got:5.2f}  "
                  f"{'pass' if ok else '-'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
