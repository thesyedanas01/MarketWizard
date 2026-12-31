"""Patterns in which a large candle decides what small ones do, drawn by the computer. Plan: NEW_PLAN.md, section 4.

python src/crossed.py 5        describes the patterns in practice markets c1 to c5

A pattern looks at a large candle, finished or still open, and often at a small one. It may need the large one to be
unusual in size or volume, works at some hours and for some time after the large candle began, and moves all three
indices together or one against another. We choose the building blocks, the computer the combination and direction.

A decision is taken every five minutes from what is known then, and filled one full minute later. Hiding a pattern
means loading the coin that turns blocks of five minutes upside down, like in exam.py. The market is made block by
block, so a pattern can only use what came before.
"""
import sys

import numba as nb
import numpy as np

import exam
import timeframes as tf
from market import PRICES
from timeframes import MINUTES, STEP

BLOCKS = MINUTES // STEP  # decisions a day
LARGE, SMALL = ("15m", "1h", "4h", "1d", "1w"), ("1m", "5m", "15m", "1h")
LENGTH = {"5m": 1, "15m": 15 // STEP, "1h": 60 // STEP, "4h": 240 // STEP, "1d": BLOCKS, "1w": 5 * BLOCKS}  # in blocks
SIGNS = ("closed up or down", "closed near its high or low", "has a long wick below or above",
         "closed beyond the candle before", "broke the candle before and came back", "is the third in a row the same way",
         "has the price now above or below its middle")
LOGIC = ("the large candle alone", "both the same way", "the small one against the large one", "the small one, if the large one is unusual")
GATES = ("", "large range", "small range", "high volume", "low volume")
WARM = 25 * BLOCKS  # before that, too few large candles are known
EPS = 2e-6  # far less than a tick. Smaller differences are rounding


def draw(rng):
    """The numbers of a random pattern."""
    large = int(rng.choice(len(LARGE), p=[0.15, 0.3, 0.25, 0.2, 0.1]))
    small = int(rng.integers(0, min(large + 2, len(SMALL))))
    logic = int(rng.choice(4, p=[0.3, 0.25, 0.25, 0.2]))
    now = bool(rng.random() < 0.35)  # the large candle that is still open, instead of the last finished one
    signs = rng.integers(0, len(SIGNS), 2)
    limit = [float(rng.uniform(*[(0, 0.6), (0.1, 0.3), (0.4, 0.6), (0, 1), (0, 1), (0, 1), (0, 1)][s])) for s in signs]
    length = LENGTH[LARGE[large]]
    begin, end = 0, length  # when it works, in blocks since the present large candle began
    if rng.random() < 0.6:
        share = rng.uniform(0.1, 0.5)
        begin, end = (int(length * (1 - share)), length) if now else (0, max(1, int(np.ceil(length * share))))
    index = rng.permutation(3)
    all_day = large >= 3 and end < length or rng.random() < 0.5
    first = 1 if all_day else int(rng.integers(1, BLOCKS * 2 // 3))
    return dict(large=large, small=small, now=now, large_sign=int(signs[0]), small_sign=int(signs[1]),
                large_limit=limit[0], small_limit=limit[1], logic=logic,
                gate=int(rng.integers(1, 5)) if logic == 3 or rng.random() < 0.3 else 0,
                who=int(rng.choice(3, p=[0.5, 0.2, 0.3])),  # votes of all, one leads all, one against another
                a=int(index[0]), b=int(index[1]), begin=begin, end=end, first=first,
                last=BLOCKS if all_day else int(min(BLOCKS, first + rng.integers(BLOCKS // 5, BLOCKS))),
                hold=int(np.exp(rng.uniform(0, np.log(25)))), direction=float(rng.choice([-1, 1])))


def describe(p):
    """The pattern in words."""
    names = ("NQ", "ES", "YM")
    large, small = LARGE[p["large"]], SMALL[p["small"]]
    text = f"{'open' if p['now'] else 'last finished'} {large} candle"
    text += "" if p["logic"] == 3 else f" {SIGNS[p['large_sign']]}"
    text += f" [{GATES[p['gate']]}]" if p["gate"] else ""
    text += f"; {small} candle {SIGNS[p['small_sign']]}; {LOGIC[p['logic']]}" if p["logic"] else ""
    who = ("votes of all three, all follow", f"{names[p['a']]} leads, all follow", f"{names[p['a']]} against {names[p['b']]}")[p["who"]]
    clock = [f"{(18 * 60 + t * STEP) // 60 % 24:02}:{t * STEP % 60:02}" for t in (p["first"], p["last"])]
    return (f"{text}; {who}; {'with' if p['direction'] > 0 else 'against'} it for {p['hold'] * STEP} minutes; decided "
            f"{p['begin'] * STEP} to {p['end'] * STEP} minutes after the {large} candle began, {clock[0]} to {clock[1]}")


@nb.njit(cache=True)
def _sign(x):
    return 1.0 if x > EPS else -1.0 if x < -EPS else 0.0


@nb.njit(cache=True)
def _read(x, usual, kind, limit, price):
    """What candle x[0] says, 1, 0 or -1. x[1] and x[2] are the two before. Rows are open, high, low, close."""
    o, h, l, c = x[0, 0], x[0, 1], x[0, 2], x[0, 3]
    size = h - l
    if size <= EPS:
        return 0.0
    if kind == 0:
        return _sign(c - o) if abs(c - o) > limit * usual else 0.0
    if kind == 1:
        place = (c - l) / size
        return 1.0 if place > 1 - limit else -1.0 if place < limit else 0.0
    if kind == 2:
        below, above = min(o, c) - l, h - max(o, c)
        return 1.0 if below > limit * size and below > above + EPS else -1.0 if above > limit * size and above > below + EPS else 0.0
    if kind == 3:
        return 1.0 if c > x[1, 1] + EPS else -1.0 if c < x[1, 2] - EPS else 0.0
    if kind == 4:
        up, down = h > x[1, 1] + EPS and c < x[1, 1] - EPS, l < x[1, 2] - EPS and c > x[1, 2] + EPS
        return 1.0 * down - 1.0 * up
    if kind == 5:
        s = _sign(c - o)
        return s if s == _sign(x[1, 3] - x[1, 0]) and s == _sign(x[2, 3] - x[2, 0]) else 0.0
    return _sign(price - (h + l) / 2)


@nb.njit(cache=True)
def _join(f, who, a, b):
    """The three indices' signs as one."""
    x = f[0] + f[1] + f[2] if who == 0 else f[a] if who == 1 else f[a] - f[b]
    return np.sign(x)


@nb.njit(cache=True)
def _play(o, h, l, c, v, normal, new, points, large, small, now, large_sign, small_sign, large_limit, small_limit, logic,
          gate, who, a, b, begin, end, first, last, hold, direction, coin, edge, only=0):
    """The side of the pattern in every block, and which blocks to turn. With a negative edge the market stays as it is.

    only: 1 or -1 for a pattern that exists on one side only.

    new[block, size]: a candle of this size begins here. points[block]: which way the block goes as it is.
    """
    n = len(new)
    side, way = np.zeros(n), np.ones(n)
    two = (0, 1)
    size_of = (large + 1, small - 1)  # column in `new`: 5m, 15m, 1h, 4h, 1d, 1w
    candles = np.zeros((2, 3, 4, 4))  # large and small, index, the open one and the three before, prices
    volume, before_volume = np.zeros((2, 3, 2)), np.zeros((2, 3, 2))
    ranges, count = np.zeros((2, 3, tf.USUAL)), np.zeros(2, np.int64)
    traded = np.zeros((2, 3), np.bool_)
    minute, minute_range = np.zeros((3, 3, 4)), np.zeros((3, tf.USUAL))
    price, f, since, left, held = np.zeros(3), np.zeros(3), 0, 0, 0.0
    price[:] = o[0]
    x = np.zeros((3, 4))
    for k in range(n):
        t = k % BLOCKS
        since += 1
        for j in two:
            if size_of[j] >= 0 and new[k, size_of[j]]:  # the open candle is finished
                if k > 0:
                    for i in range(3):
                        ranges[j, i, count[j] % tf.USUAL] = candles[j, i, 0, 1] - candles[j, i, 0, 2]
                        for q in range(3, 0, -1):
                            candles[j, i, q] = candles[j, i, q - 1]
                        before_volume[j, i] = volume[j, i]
                    count[j] += 1
                for i in range(3):
                    candles[j, i, 0] = price[i]
                volume[j], traded[j] = 0.0, False
                if j == 0:
                    since = 0
        if t == 0:
            left = 0
        # the decision, from what is known now
        if k >= WARM and first <= t < last and begin <= since < end:
            start = 0 if now else 1
            many = min(count[0], tf.USUAL)
            unusual, busy = 0.0, 0.0
            for i in range(3):
                usual = ranges[0, i, :many].mean() + 1e-9
                f[i] = _read(candles[0, i, start:start + 3], usual, large_sign, large_limit, price[i])
                unusual += (candles[0, i, start, 1] - candles[0, i, start, 2]) / usual / 3
                some = volume[0, i] if now else before_volume[0, i]
                busy += (some[0] + 1) / (some[1] + 1) / 3
            big = _join(f, who, a, b)
            open_ = gate == 0 or (gate == 1 and unusual > 1.3) or (gate == 2 and unusual < 0.75) \
                or (gate == 3 and busy > 1.25) or (gate == 4 and busy < 0.8)
            little = 0.0
            if logic > 0 and open_:
                for i in range(3):
                    if small == 0:
                        x[:] = minute[i]
                        usual = minute_range[i].mean()
                    else:
                        x[:] = candles[1, i, 1:4]
                        usual = ranges[1, i, :min(count[1], tf.USUAL)].mean()
                    f[i] = _read(x, usual, small_sign, small_limit, price[i])
                little = _join(f, who, a, b)
            event = 0.0
            if open_:
                if logic == 0 or (logic == 1 and little == big) or (logic == 2 and little == -big):
                    event = big
                elif logic == 3:
                    event = little
            if event != 0 and (only == 0 or direction * event == only):
                held, left = direction * event, hold
        if left > 0:
            side[k] = held
            left -= 1
        # the block itself
        if edge >= 0:
            p = (1 + edge) / 2 if side[k] != 0 else 0.5
            way[k] = (side[k] if side[k] != 0 else 1.0) * (1.0 if coin[k] < p else -1.0) * points[k]
        for i in range(3):
            s, at = way[k], price[i]
            old = np.float64(o[0, i] if k == 0 else c[k * STEP - 1, i])
            spread = 0.0
            for q in range(STEP):
                r = k * STEP + q
                one, two_ = at + s * (h[r, i] - old), at + s * (l[r, i] - old)
                op, top, low, cl = at + s * (o[r, i] - old), max(one, two_), min(one, two_), at + s * (c[r, i] - old)
                for j in two:
                    y = candles[j, i, 0]
                    if not traded[j, i]:  # a candle opens at its first trade
                        y[0], y[1], y[2] = op, top, low
                        traded[j, i] = v[r, i] > 0
                    y[1], y[2], y[3] = max(y[1], top), min(y[2], low), cl
                    volume[j, i, 0] += v[r, i]
                    volume[j, i, 1] += normal[r, i]
                back = STEP - 1 - q
                if back < 3:
                    minute[i, back, 0], minute[i, back, 1], minute[i, back, 2], minute[i, back, 3] = op, top, low, cl
                spread += (top - low) / STEP
                price[i] = cl
            minute_range[i, k % tf.USUAL] = spread
    return side, way


@nb.njit(cache=True)
def _event(k, whole, now, which, first, usual, small_whole, small_which, small_first, small_usual, price, large, small, open_now,
           large_sign, small_sign, large_limit, small_limit, logic, gate, who, a, b, begin, end, f, x, y):
    """What the pattern says at the start of block k, from finished tables of candles. f, x, y are for working in."""
    c = which[k - 1]
    new = c + 1 < len(first) and first[c + 1] == k * STEP
    since = 0 if new else k - first[c] // STEP
    if since < begin or since >= end:
        return 0.0
    done = c if new else c - 1  # the last finished large candle
    unusual, busy = 0.0, 0.0
    for i in range(3):
        for v in range(4):
            if not open_now:
                x[0, v], x[1, v], x[2, v] = whole[done, i, v], whole[done - 1, i, v], whole[done - 2, i, v]
            else:
                x[0, v] = price[k - 1, i] if new else now[k - 1, i, v]
                x[1, v], x[2, v] = whole[done, i, v], whole[done - 1, i, v]
        size = usual[done + 1, i]
        f[i] = _read(x, size, large_sign, large_limit, price[k - 1, i])
        unusual += (x[0, 1] - x[0, 2]) / size / 3
        if not open_now:
            busy += (whole[done, i, 4] + 1) / (whole[done, i, 5] + 1) / 3
        else:
            busy += 1 / 3 if new else (now[k - 1, i, 4] + 1) / (now[k - 1, i, 5] + 1) / 3
    big = _join(f, who, a, b)
    if (gate == 1 and unusual <= 1.3) or (gate == 2 and unusual >= 0.75) or (gate == 3 and busy <= 1.25) or (gate == 4 and busy >= 0.8):
        return 0.0
    if logic == 0:
        return big
    if logic < 3 and big == 0:
        return 0.0
    s = k * STEP - 1 if small == 0 else small_which[k - 1]
    if small > 0 and not (s + 1 < len(small_first) and small_first[s + 1] == k * STEP):
        s -= 1  # still open
    for i in range(3):
        for v in range(4):
            y[0, v], y[1, v], y[2, v] = small_whole[s, i, v], small_whole[s - 1, i, v], small_whole[s - 2, i, v]
        f[i] = _read(y, small_usual[k if small == 0 else s + 1, i], small_sign, small_limit, price[k - 1, i])
    little = _join(f, who, a, b)
    if logic == 3:
        return little
    return big if little == (big if logic == 1 else -big) else 0.0


@nb.njit(cache=True)
def _follow(rows, whole, now, which, first, usual, small_whole, small_which, small_first, small_usual, price, large, small, open_now,
            large_sign, small_sign, large_limit, small_limit, logic, gate, who, a, b, begin, end, start, last, hold, direction):
    """The sides of _play in these blocks only, for a market that stays as it is. Much faster."""
    side = np.zeros(len(rows), np.int8)
    f, x, y = np.zeros(3), np.zeros((3, 4)), np.zeros((3, 4))
    for r in range(len(rows)):
        t = rows[r] % BLOCKS
        for j in range(min(hold - 1, t) + 1):  # the latest event that still holds
            k = rows[r] - j
            if k < WARM or not start <= t - j < last:
                continue
            value = _event(k, whole, now, which, first, usual, small_whole, small_which, small_first, small_usual, price, large,
                           small, open_now, large_sign, small_sign, large_limit, small_limit, logic, gate, who, a, b, begin, end, f, x, y)
            if value != 0:
                side[r] = direction * value
                break
    return side


class Follower:
    """A market in which many patterns are to be followed, without changing it."""

    def __init__(self, tables):
        self.x = tables  # a timeframes.Timeframes
        minute = tables.whole["1m"]
        size = (minute[:, :, 1] - minute[:, :, 2]).reshape(-1, STEP, 3).mean(1)  # of the minutes in each block
        total = np.cumsum(np.vstack([np.zeros((1, 3)), size]), 0)
        k = np.arange(len(total))
        self.minute = (total[k] - total[np.maximum(k - tf.USUAL, 0)]) / tf.USUAL

    def side(self, p, rows=None):
        """The side of the pattern in these blocks, or in all."""
        rows = np.arange(self.x.count) if rows is None else rows
        x, large, small = self.x, LARGE[p["large"]], SMALL[p["small"]]
        # the first candle after the last one has a usual size too
        return _follow(rows, x.whole[large], x.now[large], x.which[large], x.first[large], x.usual[large], x.whole[small],
                       x.which[small], x.first[small], self.minute if small == "1m" else x.usual[small],
                       x.whole["5m"][:, :, 3], *p.values())


class Base:
    """A market prepared for hiding or following patterns."""

    def __init__(self, m):
        self.m = m
        self.flat = [m[p].reshape(-1, 3) for p in (*PRICES, "volume")]
        self.normal = tf.normal_volume(m["volume"]).reshape(-1, 3)
        blocks = np.arange(len(self.normal) // STEP) * STEP
        self.new = np.stack([np.isin(blocks, tf.starts(m["days"], name)) for name in LENGTH], 1)
        self.trade = trading(m)

    def earned(self, p):
        """What each block pays if all goes up, or a up and b down, from the fill to the end of the block."""
        x = self.m["close"].reshape(-1, STEP, 3)[:, -1].astype(np.float64) - self.trade["open"].reshape(-1, 3)
        return x.mean(1) if p["who"] < 2 else (x[:, p["a"]] - x[:, p["b"]]) / 3

    def play(self, p, edge=-1.0, seed=0, only=0):
        points = np.where(self.earned(p) >= 0, 1.0, -1.0)
        coin = np.random.default_rng(seed).random(len(points)) if edge >= 0 else points
        return _play(*self.flat, self.normal, self.new, points, *p.values(), coin, float(edge), only)


def trading(m):
    """The prices at which decisions are filled, as a market that exam.daily can score: [day, block, index].

    The first trade after one full minute. Without any trade in the block the position stays as it is.
    """
    shape = (len(m["days"]), BLOCKS, STEP, 3)
    volume, opened = m["volume"].reshape(shape)[:, :, 1:], m["open"].reshape(shape)[:, :, 1:]
    which = (volume > 0).argmax(2)[:, :, None]
    return dict(open=np.take_along_axis(opened, which, 2)[:, :, 0].astype(np.float64), can=(volume > 0).any(2),
                close=m["close"].reshape(shape)[:, :, -1].astype(np.float64), days=m["days"])


def positions(side, p):
    """What someone who knows the pattern holds, [day, block, index]."""
    out = np.zeros((len(side), 3))
    if p["who"] < 2:
        out[:] = side[:, None]
    else:
        out[:, p["a"]], out[:, p["b"]] = side, -side
    return out.reshape(-1, BLOCKS, 3)


def held(patterns, m):
    """The side of each pattern in this market, [block, pattern]."""
    base = Base(m)
    return np.stack([base.play(p)[0].astype(np.int8) for p in patterns], 1)


def hide(base, p, edge, seed, only=0):
    """A fake market with this pattern in it, and the side the pattern was on in every block."""
    side, way = base.play(p, edge, seed, only)
    m = {k: v.copy() if k in PRICES else v for k, v in base.m.items()}
    tf._turn(*(m[q].reshape(-1, 3) for q in PRICES), way, STEP)
    return m, side


def edge_for(base, p, strength):
    """How much to load the coin so that trading the pattern itself has this Sharpe ratio, like exam.edge_for."""
    years = exam.splits(base.m["days"])
    first, last, pays = years[0][0], years[-1][1], np.abs(base.earned(p))
    edge = 0.05
    for seed in (1, 2):
        m, side = hide(base, p, edge, seed)
        expected = (np.abs(side) * pays).reshape(-1, BLOCKS).sum(1)[first:last].mean()
        spread = exam.daily(positions(side, p), trading(m))[first:last].std()
        if not expected > 0 or (side != 0).mean() < 0.01:
            raise ValueError("hardly ever happens")
        edge = strength / np.sqrt(252) * spread / expected
        if edge > 0.6:
            raise ValueError("cannot be that strong")
    return float(edge)


def crossed_market(number, strength):
    """Practice market c<number>: the market, the side in every block, the pattern and the edge. Always the same."""
    base, rng = Base(tf.load(seed=40_000_000 + number)), np.random.default_rng([number, 79])
    for _ in range(50):
        p = draw(rng)
        try:
            edge = edge_for(base, p, strength)
        except ValueError:
            continue
        return *hide(base, p, edge, 41_000_000 + number), p, edge
    raise ValueError(f"No usable pattern for {number}")


if __name__ == "__main__":
    for number in range(1, 1 + int(sys.argv[1])):
        _, side, p, edge = crossed_market(number, 2)
        print(f"c{number}: {describe(p)}. In force {(side != 0).mean():.0%} of the time, right {(1 + edge) / 2:.1%}", flush=True)
