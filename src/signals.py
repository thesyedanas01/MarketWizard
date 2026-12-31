"""Signals from two confidences: when a long or a short fires, when it closes, and how good that was.

Long and short each have a confidence of their own, 0 to 100, all the time. 90 means: stronger than 90% of this side's
scores in the year before. Eight levels turn them into signals:

long   fires when long > x1 and short < x2,    closes when long < y1 or short > y2
short  fires when short > a1 and long < a2,    closes when short < b1 or long > b2

`choose` finds the levels, from the past only. A signal is right if the price moved its way between firing and closing.
That alone can be fooled: whoever takes small wins at once and waits with losses is right 60% of the time on coin flips.
So a second number is kept beside it, `share`: of all points moved during signals, the share that went the right way.
Without knowledge it is 50%, whatever the levels. Levels are chosen by the lower of the two. With `worst`, levels whose
average loss was larger than that many average wins are not allowed at all.

Prices are [day, block + 1]: where an order at the start of each block is filled, and the last price of the day.
"""
import numba as nb
import numpy as np

NAMES = ("x1", "x2", "y1", "y2", "a1", "a2", "b1", "b2")
FIRE = (80, 85, 90, 94, 97, 99)  # x1 and a1
QUIET = (30, 50, 70, 90)  # x2 and a2: how low the other side must be
FADE = (0, 15, 30, 50, 65, 80)  # y1 and b1. 0 never closes
AGAINST = (50, 65, 80, 90, 97)  # y2 and b2: how high the other side may get
YEAR = 250  # days a confidence is compared with
COIN = 0.5
FEWEST = 25  # signals a year on each side. Fewer prove nothing
TIMES = {"15m": 3, "30m": 6, "1h": 12, "2h": 24, "4h": 48}  # blocks after firing at which every signal is also judged


def confidence(raw, first):
    """Scores [day, block] as 0 to 100: the share of the scores in the year before that were lower. From day `first`."""
    out = np.zeros((len(raw) - first, raw.shape[1]))
    for d in range(first, len(raw)):
        past = np.sort(raw[max(0, d - YEAR):d], axis=None)
        out[d - first] = 100 * np.searchsorted(past, raw[d]) / len(past)
    return out


@nb.njit(cache=True)
def _side(own, other, price, fire, quiet, fade, against, way, out):
    """The signals of one side: day, block of firing, block of closing, move. Open ones are closed when the day ends."""
    n, blocks = 0, own.shape[1]
    for d in range(len(own)):
        begin = -1
        for t in range(blocks):
            if begin >= 0 and (own[d, t] < fade or other[d, t] > against):
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = d, begin, t, way * (price[d, t] - price[d, begin])
                n, begin = n + 1, -1
            if begin < 0 and own[d, t] > fire and other[d, t] < quiet:
                begin = t
        if begin >= 0:
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = d, begin, blocks, way * (price[d, blocks] - price[d, begin])
            n += 1
    return n


def play(long, short, price, levels):
    """All signals as rows: day, block of firing, block of closing, move in the signal's direction, side (1 or -1)."""
    parts = []
    for way, own, other, keys in ((1.0, long, short, NAMES[:4]), (-1.0, short, long, NAMES[4:])):
        out = np.zeros((long.size, 4))
        rows = out[:_side(own, other, price, *(float(levels[k]) for k in keys), way, out)]
        parts.append(np.column_stack([rows, np.full(len(rows), way)]))
    both = np.concatenate(parts)
    return both[np.lexsort((both[:, 1], both[:, 0]))]


@nb.njit(cache=True)
def _count(own, other, price, fire, quiet, fade, against, way, out):
    n = _side(own, other, price, fire, quiet, fade, against, way, out)
    right, total, size, square = 0.0, 0.0, 0.0, 0.0
    for i in range(n):
        x = out[i, 3]
        right += 1.0 if x > 0 else 0.5 if x == 0 else 0.0
        total, size, square = total + x, size + abs(x), square + x * x
    return n, right, total, size, square


@nb.njit(cache=True, parallel=True)
def _grid(own, other, price, fire, quiet, fade, against, way, fewest, worst):
    """How good each combination was: the lower of `right` and `share`, each less its uncertainty. NaN if not allowed."""
    shape = (len(fire), len(quiet), len(fade), len(against))
    good = np.full(shape, np.nan)
    for i in nb.prange(shape[0]):
        out = np.zeros((own.size, 4))
        for j in range(shape[1]):
            for k in range(shape[2]):
                for q in range(shape[3]):
                    if fade[k] >= fire[i] or against[q] < quiet[j]:
                        continue  # would close at the moment it fires
                    n, right, total, size, square = _count(own, other, price, fire[i], quiet[j], fade[k], against[q], way, out)
                    if n < fewest or size <= 0:
                        continue
                    if (size - total) * right > worst * (size + total) * (n - right):  # average loss against average win
                        continue
                    share = 0.5 + 0.5 * total / size
                    noise = 0.5 * np.sqrt(square / n) / (size / n) / np.sqrt(n)
                    good[i, j, k, q] = min(right / n - 0.5 / np.sqrt(n), share - noise)
    return good


def _steady(good):
    """Each result averaged with its neighbours, because a single lucky combination is worth nothing."""
    known = ~np.isnan(good)
    total, count = np.where(known, good, 0.0), known.astype(float)
    for axis in range(good.ndim):
        for x in (total, count):
            y = np.moveaxis(x, axis, 0)
            y[...] = y + np.concatenate([y[1:], 0 * y[:1]]) + np.concatenate([0 * y[:1], y[:-1]])
    return np.where(known, total / np.maximum(count, 1), -np.inf)


def choose(long, short, price, years, worst=np.inf):
    """The eight levels that were best on these days, which must all lie in the past. `years`: how many years they are.

    A side that was no better than a coin in the past, less the uncertainty, stays silent: its firing level is then 100.
    """
    grids = [np.array(x, float) for x in (FIRE, QUIET, FADE, AGAINST)]
    longs, shorts = (_steady(_grid(own, other, price, *grids, way, FEWEST * years, 1e18 if worst == np.inf else worst))
                     for own, other, way in ((long, short, 1.0), (short, long, -1.0)))
    # a side must be closed before the other one can fire: y2 <= a1 and b2 <= x1
    best, picked = -np.inf, None
    fire, against = grids[0], grids[3]
    for i in range(len(fire)):
        for j in range(len(fire)):
            one, two = np.where(against <= fire[j], longs[i], -np.inf), np.where(against <= fire[i], shorts[j], -np.inf)
            value = max(one.max(), COIN) + max(two.max(), COIN)
            if value > best:
                best, picked = value, (i, one, j, two)
    levels = {}
    for keys, at, side in ((NAMES[:4], picked[0], picked[1]), (NAMES[4:], picked[2], picked[3])):
        if side.max() <= COIN:
            levels.update(zip(keys, (100, 0, 0, 100)))
            continue
        j, k, q = np.unravel_index(side.argmax(), side.shape)
        levels.update(zip(keys, (int(fire[at]), QUIET[j], FADE[k], AGAINST[q])))
    return levels


def _rate(x, day):
    """A mean and its uncertainty, with all signals of a day counted as one piece of evidence."""
    if not len(x):
        return np.nan, np.nan
    mean = x.mean()
    apart = np.bincount(day.astype(int), x - mean)
    return float(mean), float(np.sqrt((apart ** 2).sum()) / len(x))


def marks(signals, price, years):
    """How good these signals were, in percent. `drift` is what always being on that side at the same hours gave."""
    day, begin, end, move, side = signals.T
    n = len(signals)
    row = dict(signals=n / years, longs=int((side > 0).sum()) / years)
    if not n:
        return row
    right, row["right_error"] = _rate(np.where(move == 0, 0.5, move > 0), day)
    size = np.abs(move).mean()
    share, row["share_error"] = _rate(0.5 + 0.5 * move / size, day)
    b, e = begin.astype(int), end.astype(int)
    seen = {}
    for x, y, s in zip(b, e, side):
        if (x, y, s) not in seen:
            seen[x, y, s] = (s * (price[:, y] - price[:, x]) > 0).mean()
    if (move > 0).any() and (move < 0).any():  # how often someone who knows nothing is right with wins and losses this large
        win, loss = move[move > 0].mean(), -move[move < 0].mean()
        row["luck"] = float(loss / (win + loss))
    drift = np.mean([seen[k] for k in zip(b, e, side)])
    row.update(right=right, share=share, drift=float(drift), hours=float((end - begin).mean() / 12))
    for name, blocks in TIMES.items():
        ok = b + blocks < price.shape[1]
        x = (side * (price[day.astype(int), np.minimum(b + blocks, price.shape[1] - 1)] - price[day.astype(int), b]))[ok]
        row[name], row[f"{name}_error"] = _rate((x > 0).astype(float), day[ok])
    return {k: v if k in ("signals", "longs", "hours") else 100 * v for k, v in row.items()}


def honest(row, z=2.2414):
    """Better than luck by every check: right more often than drift, points share and 2 hours above 50%, enough signals."""
    return bool(row["signals"] >= 2 * FEWEST and row["right"] - z * row["right_error"] > max(50, row["drift"])
                and row["share"] - z * row["share_error"] > 50 and row["2h"] > 50)
