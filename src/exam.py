"""The exam every method must pass on fake markets before it may see the real one. Plan: DISCOVERY.md.

python src/exam.py        the simplest method takes the exam: the best of many random rules. About 3 hours

A fake market is the real one with its half hours turned upside down at random. Hiding a pattern in it means
loading that coin: while the pattern is active, the candle goes its way a little more often than not. Candle
sizes, volume and time of day are untouched, so nothing but the direction gives the pattern away.

A method is a function learn(market, seed) that returns decide(market): the wanted position, -1 to 1, for
[day, candle, index]. The position for a candle may only use candles before it.
"""
import sys
import time
from functools import partial
from multiprocessing import Pool

import numba as nb
import numpy as np
import pandas as pd

from build_dataset import ROOT
from market import PRICES, SLOTS, flip, load
from rules import Desk, pieces, random_rule, score, sharpe

PATTERNS = {  # the exam
    "big_move": "after an unusually large candle, the next three go the same way",
    "failed_break": "after the high or low of the last 44 candles is broken, the next three go back",
    "late_day": "from 15:00 to 16:00 the move since 9:30 continues",
    "volume": "after a candle with unusual volume for its time of day, the next three go the same way",
    "rhythm": "a weighted mix of the last 32 moves points the way. Rules cannot say this exactly",
    "overnight": "from 9:30 to 11:00 the move since 18:00 is taken back",
    "squeeze": "after eight unusually quiet candles, a close outside their range continues for three",
    "leader": "when NQ has clearly outrun YM over eight candles, all three follow NQ",
    "streak": "after four candles the same way, the next two go back. Fades to nothing from 2010 to 2023",
    "long_wick": "after a candle with a long wick, the next three go away from the wick. Starts in 2015",
}
PRACTICE = {  # for choosing settings: other kinds, with settings drawn at random for every market
    "average": "the distance from the average of recent candles",
    "yesterday_time": "the direction of the same half hours on the last days",
    "channel": "the place inside the range of recent candles",
    "quiet_volume": "the last move, after a candle with little volume for its time of day",
    "opening_range": "a break of the range of the first candles from some time on",
    "yesterday": "the direction of the whole day before, at some hours",
    "disagree": "the majority, when the three indices went different ways",
    "busy_market": "the last candle, when recent candles are larger than those of the last week",
    "money_flow": "recent moves weighted by their volume",
    "pullback": "a larger move, after a small move against it",
}
KINDS = [*PATTERNS, *PRACTICE]
STRENGTHS = (0.5, 1, 1.5, 2, 3)
YEARS = range(2013, 2024)  # each is traded by a model that learned from the days before it
RESULTS = ROOT / "data" / "exam"
METHODS = 2  # the neural network and rule evolution: two chances to be lucky, so a stricter mark for each
LUCK = 0.05 / METHODS
Z = 2.2414  # half-width of a 97.5% range, in standard errors


def settings(pattern, seed):
    """The numbers in a pattern: fixed for the exam, drawn at random for practice.

    n: candles or days looked back on. x: how unusual something must be. sign: with (1) or against (-1).
    hold: candles it lasts. first, last: hours it works in.
    """
    if pattern in PATTERNS:
        return dict(n=8, x=1.0, sign=1.0, hold=2 if pattern == "streak" else 3, first=1, last=SLOTS)
    rng = np.random.default_rng([seed, KINDS.index(pattern)])
    n = {"yesterday_time": (1, 6), "opening_range": (1, 5), "disagree": (2, 13), "quiet_volume": (2, 9)}
    x = {"average": (0.5, 1.5), "channel": (0.7, 0.95), "quiet_volume": (0.5, 0.8), "busy_market": (1.1, 1.6),
         "money_flow": (0.5, 1.2), "pullback": (0.8, 1.6)}
    first = int(rng.integers(1, 33))
    return dict(n=int(rng.integers(*n.get(pattern, (8, 45)))), x=float(rng.uniform(*x.get(pattern, (1.0, 1.0001)))),
                sign=float(rng.choice([-1, 1])), hold=int(rng.integers(1, 5)), first=first,
                last=int(min(SLOTS, first + rng.integers(8, 33))))


def level(pattern, days):
    """How strong the pattern is on each day: 1, or less for the two that change over the years."""
    if pattern == "streak":
        return np.clip((np.datetime64("2024-01-01") - days) / (np.datetime64("2024-01-01") - days[0]), 0, 1)
    if pattern == "long_wick":
        return (days >= np.datetime64("2015-01-01")).astype(np.float64)
    return np.ones(len(days))


@nb.njit(cache=True)
def _directions(kind, n, x, sign, hold, first, last, move, up, down, start, busy, each, coin, edge):
    """Direction of every candle and the side the pattern was on, one candle at a time.

    move, up, down: size of each candle's move, and its reach with and against it, averaged over the indices.
    each: the moves of the three indices. edge: how much the coin is loaded in each candle.
    """
    size = len(move)
    way, side, event = np.ones(size), np.zeros(size), np.zeros(size)
    close, high, low = np.zeros(size), np.zeros(size), np.zeros(size)
    opened, evening, quiet = 0.0, 0.0, 0.0
    weights = np.array([np.cos(2 * np.pi * j / 16) * np.exp(-j / 16) for j in range(32)])
    warm = 5 * SLOTS if kind >= 10 else SLOTS
    for k in range(size):
        t = k % SLOTS
        if k > warm and t > 0:
            s = q = 0.0
            if kind == 2:
                if t >= 42:
                    side[k] = np.sign(close[k - 1] - opened)
            elif kind == 4:
                for j in range(32):
                    e = weights[j] * way[k - 1 - j] * move[k - 1 - j]
                    s += e
                    q += e * e
                side[k] = np.sign(s) if s * s > q else 0.0
            elif kind == 5:
                if 31 <= t < 34:
                    side[k] = -np.sign(quiet - evening)
            elif kind == 7:
                for j in range(k - 8, k):
                    e = way[j] * (each[j, 0] - each[j, 2])
                    s += e
                    q += e * e
                side[k] = np.sign(s) if s * s > q else 0.0
            elif kind >= 10 and kind not in (13, 14):
                if first <= t < last:
                    if kind == 10:  # average
                        mean = close[k - n:k].mean()
                        usual = move[k - SLOTS:k].mean() * np.sqrt(n / 3)
                        s = close[k - 1] - mean if abs(close[k - 1] - mean) > x * usual else 0.0
                    elif kind == 11:  # yesterday_time
                        for d in range(1, n + 1):
                            s += way[k - d * SLOTS] * move[k - d * SLOTS]
                    elif kind == 12:  # channel
                        top, bottom = high[k - n:k].max(), low[k - n:k].min()
                        place = (close[k - 1] - bottom) / max(top - bottom, 1e-12)
                        s = 1.0 if place > x else -1.0 if place < 1 - x else 0.0
                    elif kind == 15:  # yesterday
                        s = close[k - t - 1] - close[k - t - 1 - SLOTS]
                    elif kind == 16:  # disagree
                        votes = 0.0
                        for a in range(3):
                            e = 0.0
                            for j in range(k - n, k):
                                e += way[j] * each[j, a]
                            votes += np.sign(e)
                        s = votes if abs(votes) == 1 else 0.0
                    elif kind == 17:  # busy_market
                        if move[k - 6:k].mean() > x * move[k - 5 * SLOTS:k].mean():
                            s = way[k - 1] * move[k - 1]
                    elif kind == 18:  # money_flow
                        for j in range(k - n, k):
                            e = way[j] * move[j] * busy[j]
                            s += e
                            q += e * e
                        s = s if s * s > x * x * q else 0.0
                    elif kind == 19:  # pullback
                        big, small = close[k - 3] - close[k - 3 - n], close[k - 1] - close[k - 3]
                        usual = move[k - SLOTS:k].mean() * np.sqrt(n)
                        s = big if abs(big) > x * usual and big * small < 0 and abs(small) < abs(big) / 2 else 0.0
                    side[k] = sign * np.sign(s)
            else:
                for j in range(k - 1, k - 1 - min(hold, t), -1):
                    if event[j] != 0:
                        side[k] = sign * event[j]
                        break
        if side[k] != 0:
            way[k] = side[k] if coin[k] < (1 + edge[k]) / 2 else -side[k]
        else:
            way[k] = 1.0 if coin[k] < 0.5 else -1.0
        before = close[k - 1] if k else 0.0
        close[k] = before + way[k] * move[k]
        high[k] = before + (up[k] if way[k] > 0 else down[k])
        low[k] = before - (down[k] if way[k] > 0 else up[k])
        if t == 0:
            evening = before + way[k] * start[k]
        elif t == 30:
            quiet = close[k]
        elif t == 31:
            opened = before + way[k] * start[k]
        if k >= SLOTS and t > 0:
            if kind == 0 and move[k] > 2.5 * move[k - SLOTS:k].mean():
                event[k] = way[k]
            elif kind == 1:
                event[k] = (low[k] < low[k - SLOTS:k].min()) - 1.0 * (high[k] > high[k - SLOTS:k].max())
            elif kind == 3 and busy[k] > 2:
                event[k] = way[k]
            elif kind == 6 and t >= 9 and move[k - 8:k].mean() < 0.6 * move[k - SLOTS:k].mean():
                event[k] = 1.0 * (close[k] > high[k - 8:k].max()) - (close[k] < low[k - 8:k].min())
            elif kind == 8 and t >= 4 and abs(way[k - 3:k + 1].sum()) == 4 and move[k - 3:k + 1].min() > 0:
                event[k] = -way[k]
            elif kind == 9:
                body_top, body_low = max(close[k], before), min(close[k], before)
                reach = high[k] - low[k]
                if reach > 1.2 * (up[k - SLOTS:k] + down[k - SLOTS:k]).mean():
                    event[k] = 1.0 * (body_low - low[k] > 0.5 * reach) - (high[k] - body_top > 0.5 * reach)
            elif kind == 13 and first <= t < last and busy[k] < x:
                event[k] = np.sign(close[k] - close[k - n])
            elif kind == 14 and first + n <= t < last:
                a = k - t + first
                event[k] = 1.0 * (close[k] > high[a:a + n].max()) - (close[k] < low[a:a + n].min())
    return way, side


def _sizes(m):
    """What the pattern sees: the average of the three indices, with every candle pointing up."""
    o, h, l, c = (m[p].reshape(-1, 3) for p in PRICES)
    each = c - np.vstack([o[:1], c[:-1]])
    o, h, l, c = (p.mean(1) for p in (o, h, l, c))
    before = np.r_[o[0], c[:-1]]
    points = np.where(c >= before, 1.0, -1.0)
    up, down = np.where(points > 0, h - before, before - l), np.where(points > 0, before - l, h - before)
    v = m["volume"].astype(np.float64)
    usual = np.full_like(v, np.inf)
    for d in range(14, len(v)):
        usual[d] = np.maximum(v[d - 14:d].mean(0), 1)
    busy = (v / usual).mean(2).ravel()
    busy[:14 * SLOTS] = 1.0  # nothing to compare with yet
    return points, (points * (c - before), up, down, points * (o - before), busy, points[:, None] * each)


def signs(m, pattern, edge, seed, numbers=None):
    """Which candles to turn upside down (-1) to hide a pattern, and the side the pattern was on, [candle].

    numbers: the pattern's settings. Without them, practice patterns draw their own from the seed.
    """
    points, sizes = _sizes(m)
    coin = np.random.default_rng(seed).random(len(points))
    numbers = numbers or settings(pattern, seed)
    loaded = edge * np.repeat(level(pattern, m["days"]), SLOTS)
    way, side = _directions(KINDS.index(pattern), *numbers.values(), *sizes, coin, loaded)
    return way * points, side


def hide(m, pattern, edge, seed, numbers=None):
    """A fake market with a pattern in it, and the answer: the side the pattern was on, [day, candle]."""
    sign, side = signs(m, pattern, edge, seed, numbers)
    return flip(m, sign), side.reshape(-1, SLOTS)


def follow(side):
    """The positions of someone who knows the pattern."""
    return np.repeat(side[:, :, None], 3, 2)


def edge_for(m, pattern, strength, numbers=None):
    """How much to load the coin so that trading the hidden pattern itself has this Sharpe ratio in the traded years."""
    if strength == 0:
        return 0.0
    numbers = numbers or settings(pattern, 0)
    _, (move, _, _, start, _, _) = _sizes(m)
    first, last = splits(m["days"])[0][0], splits(m["days"])[-1][1]
    body = (move - start).reshape(-1, SLOTS) * level(pattern, m["days"])[:, None]
    edge = 0.1
    for seed in (1, 2, 3, 4):
        fake, side = hide(m, pattern, edge, seed, numbers)
        expected = (np.abs(side) * body).sum(1)[first:last].mean()  # a day, for a sure coin
        spread = daily(follow(side), fake)[first:last].std()
        if not expected > 0:
            raise ValueError(f"{pattern} hardly ever happens: {numbers}")
        edge = strength / np.sqrt(252) * spread / expected
        if edge > 1:
            raise ValueError(f"{pattern} cannot be that strong: {numbers}")
    return float(edge)


@nb.njit(cache=True)
def _fill(want, can):
    held = np.zeros_like(want)
    for a in range(want.shape[2]):
        for d in range(len(want)):
            now = 0.0
            for t in range(want.shape[1]):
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


# The full-size exam. Every market has its own number, so any machine can make it again, and a run can stop and go on.

def exam_jobs(nothing=200, each=20):
    """(number, pattern, strength). Numbers from 10,000 on are for the exam and never used in practice."""
    jobs = [("nothing", 0)] * nothing + [(p, s) for p in PATTERNS for s in STRENGTHS for _ in range(each)]
    return [(10_000 + i, *job) for i, job in enumerate(jobs)]


def exam_market(number, pattern, strength, edge):
    """The fake market with this number, and the answer to it (None if nothing is hidden)."""
    m = load(seed=number)
    return hide(m, pattern, edge, number + 1_000_000) if strength else (m, None)


def practice_market(number, strength):
    """A market to choose settings on: a pattern of another kind than the exam's, or nothing if strength is 0."""
    if not 0 < number < 10_000:
        raise ValueError("Practice numbers are 1 to 9,999")
    m = load(seed=number)
    if not strength:
        return m, None
    for attempt in range(20):  # some random settings hardly ever happen, or could not be that strong
        numbers = settings(pattern := list(PRACTICE)[number % len(PRACTICE)], number + attempt * 10_000)
        try:
            return hide(m, pattern, edge_for(m, pattern, strength, numbers), number + 1_000_000, numbers)
        except ValueError:
            continue
    raise ValueError(f"No usable settings for {pattern}")


def _one(folder, count, job):
    number, pattern, strength, edge = job
    m, side = exam_market(*job)
    rng = np.random.default_rng(number)
    profit = best_random_rules(m, [random_rule(rng) for _ in range(count)])
    known = daily(follow(side), m)[-len(profit):] if strength else np.zeros(len(profit))
    part = folder / f"{number}.part.npz"
    np.savez(part, pattern=pattern, strength=strength, profit=profit.astype(np.float32), known=known.astype(np.float32))
    part.replace(folder / f"{number}.npz")  # a file with its final name is always complete
    return number


def run(folder=RESULTS / "random_rules", count=1500, workers=4):
    """Random rules take the exam. Run it again after a stop: finished markets are skipped."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in exam_jobs() if not (folder / f"{j[0]}.npz").exists()]
    np.random.default_rng(0).shuffle(jobs)  # so that a part of the run is already a fair picture
    m = load(seed=0)
    edges = {(p, s): edge_for(m, p, s) for p, s in {(j[1], j[2]) for j in jobs if j[2]}}
    jobs = [(int(n), str(p), float(s), edges.get((p, s), 0.0)) for n, p, s in jobs]
    begin = time.time()
    with Pool(workers, maxtasksperchild=25) as pool:
        for i, _ in enumerate(pool.imap_unordered(partial(_one, folder, count), jobs), 1):
            left = (time.time() - begin) / i * (len(jobs) - i) / 60
            print(f"{i} of {len(jobs)} markets, about {left:.0f} minutes left", flush=True)


def results(folder):
    """One row per market: number, pattern, strength, Sharpe ratio of the pattern and of the method, passed."""
    rows, profits = [], []
    for path in sorted(folder.glob("[0-9]*[0-9].npz")):
        with np.load(path) as f:
            profits.append(f["profit"].astype(np.float64))
            rows.append([int(path.stem), str(f["pattern"]), float(f["strength"]), sharpe(f["known"]), sharpe(profits[-1])])
    luck = {r[0]: r[4] for r in rows if r[1] == "nothing"}
    for row, profit in zip(rows, profits):
        row.append(passes(profit, [v for k, v in luck.items() if k != row[0]]))  # a run is not compared with itself
    return pd.DataFrame(rows, columns=["number", "pattern", "strength", "known", "sharpe", "passed"])


if __name__ == "__main__":
    sys.exit(run())
