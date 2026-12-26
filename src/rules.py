"""The language the discovery engine writes its rules in, and the code that trades and scores them.

A rule is a nested tuple, for example ("gt", ("close", 0), ("highest", ("high", 0), 20)): this index closed
above its highest price of the last 20 candles. A rule is worked out when a candle has finished and decides
the position for the next one, so no piece can use a later candle. Plan: DISCOVERY.md, section 4.

Every piece has a unit, and only equal units can be compared or added:
  price0, price1, price2     log prices of this index and of the other two
  volume0, volume1, volume2  contracts traded
  move                       a difference between two prices of one index
  number                     a ratio
  time                       the half hour, 0 to 43
"""
import sys
from collections import OrderedDict

import numba as nb
import numpy as np

from market import SLOTS

RAW = ("open", "high", "low", "close", "volume")
NUMBERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
CANDLES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 44, 64, 96)  # windows over recent candles
DAYS = (2, 3, 5, 10, 14, 20)  # windows over the same half hour of earlier days
RECENT = ("mean", "highest", "lowest", "spread", "change", "ago")
EARLIER = ("day_mean", "day_highest", "day_lowest", "day_spread", "day_change", "day_ago")
SINCE = ("at", "since_mean", "since_highest", "since_lowest")
WINDOWS = {**dict.fromkeys(RECENT, CANDLES), **dict.fromkeys(EARLIER, DAYS),
           **dict.fromkeys(SINCE, tuple(range(SLOTS)))}
MAX_PIECES = 15
PRICES = ("price0", "price1", "price2")
VOLUMES = ("volume0", "volume1", "volume2")


def unit(rule):
    """The unit of a rule's result. Raises ValueError if the pieces do not fit together."""
    op, *args = rule if isinstance(rule, tuple) else (rule,)
    if op in RAW and len(args) == 1 and args[0] in (0, 1, 2):
        return f"{'volume' if op == 'volume' else 'price'}{args[0]}"
    if op == "number" and args[0] in NUMBERS:
        return "number"
    if op == "clock" and args[0] in range(SLOTS):
        return "time"
    if op in ("time", "zero") and not args:
        return "time" if op == "time" else "move"
    if op in WINDOWS and len(args) == 2 and args[1] in WINDOWS[op]:
        u = unit(args[0])
        if u in (*PRICES, *VOLUMES, "move", "number"):
            differs = op in ("spread", "change", "day_spread", "day_change")
            return "move" if differs and u in PRICES else u
    elif op == "abs" and len(args) == 1:
        if unit(args[0]) in ("move", "number"):
            return unit(args[0])
    elif len(args) == 2:
        a, b = unit(args[0]), unit(args[1])
        if op in ("and", "or") and a == b == "yes/no":
            return a
        if op == "gt" and a == b != "yes/no":
            return "yes/no"
        if op in ("min", "max") and a == b and a not in ("yes/no", "time"):
            return a
        if op == "sub" and a == b and a in PRICES:
            return "move"
        if op in ("add", "sub") and (a == b and a in ("move", "number", *VOLUMES) or a in PRICES and b == "move"):
            return a
        if op == "mul" and b == "number" and a in ("move", "number", *VOLUMES):
            return a
        if op == "div" and a == b and a in ("move", "number", *VOLUMES):
            return "number"
    raise ValueError(f"does not fit: {rule}")


def pieces(rule):
    return 1 + sum(pieces(a) for a in rule[1:] if isinstance(a, tuple))


def text(rule):
    """The rule in readable form."""
    op, *args = rule
    if op in RAW:
        return op if args[0] == 0 else f"{op}[other {args[0]}]"
    if op == "number":
        return f"{args[0]:g}"
    if op in ("time", "zero"):
        return "time" if op == "time" else "0"
    if op == "clock" or op in SINCE:
        minutes = (18 * 60 + 30 * (args[-1] + (op == "clock"))) % 1440  # a rule decides when its candle ends
        clock = f"{minutes // 60:02d}:{minutes % 60:02d}"
        return clock if op == "clock" else f"{op}({text(args[0])}, {clock})"
    sign = {"gt": ">", "add": "+", "sub": "-", "mul": "x", "div": "/", "and": "and", "or": "or"}.get(op)
    if sign:
        return f"({text(args[0])} {sign} {text(args[1])})"
    return f"{op}({', '.join(text(a) if isinstance(a, tuple) else str(a) for a in args)})"


# Arrays are [view, candle]: three indices, then the same three upside down. A missing value is NaN, any
# result that needs one is NaN too, and a comparison with NaN is false. Results go into `out`, because asking
# Windows for fresh memory takes longer than the arithmetic, above all with several workers.

@nb.njit(cache=True)
def _recent(x, n, kind, out):
    """Mean (0) or spread (1) of the last n candles, the finished one included."""
    out[:] = np.nan
    for v in range(len(x)):
        a, base, s, q, bad = x[v], 0.0, 0.0, 0.0, 0
        for i in range(n - 1, x.shape[1]):
            if (i - n + 1) % 64 == 0:  # start afresh now and then, so rounding errors cannot build up
                base, s, q, bad = a[i] if a[i] == a[i] else 0.0, 0.0, 0.0, 0
                first = i - n + 1
            else:
                first = i
                e = a[i - n]
                if e == e:
                    s -= e - base
                    q -= (e - base) ** 2
                else:
                    bad -= 1
            for j in range(first, i + 1):
                e = a[j]
                if e == e:
                    s += e - base
                    q += (e - base) ** 2
                else:
                    bad += 1
            if bad == 0:
                out[v, i] = base + s / n if kind == 0 else np.sqrt(max(q / n - (s / n) ** 2, 0.0))
    return out


@nb.njit(cache=True)
def _join(x, back, sign, out):
    """At every candle, the higher (sign 1) or lower (sign -1) of the value now and `back` candles ago."""
    out[:, :back] = np.nan
    for v in range(len(x)):
        now, then, o = x[v, back:], x[v, :x.shape[1] - back], out[v, back:]
        for i in range(len(o)):
            a, b = now[i], then[i]
            o[i] = a + b if a != a or b != b else a if (a > b) == (sign > 0) else b
    return out


@nb.njit(cache=True)
def _earlier(x, n, kind, out):
    """Mean (0) or spread (1) at the same half hour of the n days before this one."""
    out[:] = np.nan
    s, q = np.empty(SLOTS), np.empty(SLOTS)
    for v in range(len(x)):
        for i in range(n * SLOTS, x.shape[1], SLOTS):
            base = x[v, i - SLOTS:i]
            s[:] = 0.0
            q[:] = 0.0
            for j in range(1, n + 1):
                row = x[v, i - j * SLOTS:i - j * SLOTS + SLOTS]
                for t in range(SLOTS):
                    e = float(row[t]) - float(base[t])
                    s[t] += e
                    q[t] += e * e
            for t in range(SLOTS):  # NaN in, NaN out
                spread = q[t] / n - (s[t] / n) ** 2
                out[v, i + t] = base[t] + s[t] / n if kind == 0 else np.sqrt(0.0 if spread < 0 else spread)
    return out


@nb.njit(cache=True)
def _since(x, start, kind, out):
    """Value at a half hour of today, or mean, highest, lowest from it until now (0 to 3)."""
    out[:] = np.nan
    for v in range(len(x)):
        for d in range(0, x.shape[1], SLOTS):
            base = float(x[v, d + start])
            s, best = 0.0, base
            for i in range(d + start, d + SLOTS):
                e = float(x[v, i])
                s += e - base  # NaN stays NaN from here on
                if s != s:
                    break
                if kind == 2:
                    best = max(best, e)
                elif kind == 3:
                    best = min(best, e)
                out[v, i] = base if kind == 0 else base + s / (i - d - start + 1) if kind == 1 else best
    return out


def _shift(x, k, out):
    out[:, :k] = np.nan
    out[:, k:] = x[:, :-k]
    return out


@nb.njit(cache=True)
def _divide(a, b, out):
    """a / b, or NaN where that is not a finite number."""
    for v in range(len(out)):
        for i in range(out.shape[1]):
            x = a[v, i] / b[v, i] if b[v, i] != 0 else np.nan
            out[v, i] = x if abs(x) <= 3.4e38 else np.nan
    return out


@nb.njit(cache=True)
def _trade(up, down, can, gain):
    """Positions held, daily profit before costs, and size traded, [day, candle, index]."""
    n = up.shape[1]
    held = np.zeros((n // SLOTS, SLOTS, 3), np.int8)
    profit = np.zeros((n // SLOTS, 3))
    traded = np.zeros((n // SLOTS, 3))
    for a in range(3):
        for d in range(n // SLOTS):
            now = 0
            for t in range(SLOTS):
                i = d * SLOTS + t
                want = int(up[a, i - 1]) - int(down[a, i - 1]) if i else 0  # the candle before has finished
                if want != now and can[d, t, a]:
                    traded[d, a] += abs(want - now)
                    now = want
                held[d, t, a] = now
                profit[d, a] += now * gain[d, t, a]
            traded[d, a] += abs(now)  # always flat at the end of the day
    return held, profit, traded


class Desk:
    """One market, ready to try rules on. Build it once and give it many rules."""

    def __init__(self, m, keep=30):
        o, h, l, c = (np.ascontiguousarray(m[p].reshape(-1, 3).T) for p in ("open", "high", "low", "close"))
        volume = m["volume"].reshape(-1, 3).T
        seen = {"open": np.vstack([o, -o]), "high": np.vstack([h, -l]), "low": np.vstack([l, -h]),
                "close": np.vstack([c, -c]), "volume": np.vstack([volume, volume])}
        rows = [[(i + k) % 3 + 3 * upside_down for upside_down in (0, 1) for i in range(3)] for k in range(3)]
        self.raw = {(name, k): x[rows[k]].astype(np.float32) for name, x in seen.items() for k in range(3)}
        self.time = np.tile(np.arange(SLOTS, dtype=np.float32), (6, len(m["open"])))
        after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
        self.gain = after - m["open"]  # from the start of each candle to the start of the next
        self.can, self.cost = m["can"], m["cost"].mean(1)
        self.memory, self.keep = OrderedDict(), max(keep, 2 * MAX_PIECES)
        self.spare = {np.float32: [], np.bool_: []}

    def _blank(self, kind=np.float32):
        """An array to write a result into, used before if possible."""
        return self.spare[kind].pop() if self.spare[kind] else np.empty(self.time.shape, kind)

    def _done(self, x):
        """Keep an array for later use, unless something still refers to it: our caller, this name, the count."""
        if sys.getrefcount(x) <= 3 and x.base is None:
            self.spare[x.dtype.type].append(x)

    def _extreme(self, x, n, sign, step=1):
        """Highest or lowest of n values `step` candles apart, the latest included: 1, then 2, 4, 8 of them and so on."""
        have, first = 1, x
        while have < n:
            more = min(have, n - have)
            wider = _join(x, more * step, sign, self._blank())
            if x is not first:
                self.spare[np.float32].append(x)
            x = wider
            have += more
        if x is first:
            x = self._blank()
            x[:] = first
        return x

    def value(self, rule):
        """The rule's value at the end of every candle. Recent results are remembered."""
        op, *args = rule
        if op in RAW:
            return self.raw[rule]
        if op == "time":
            return self.time
        if op in ("number", "clock", "zero"):
            return np.float32(args[0] if args else 0)
        if rule in self.memory:
            self.memory.move_to_end(rule)
            return self.memory[rule]
        out = self._work_out(op, args)
        self.memory[rule] = out
        if len(self.memory) > self.keep:
            _, old = self.memory.popitem(last=False)
            self._done(old)
        return out

    def _work_out(self, op, args):
        a = self.value(args[0])
        if op in WINDOWS:
            n, out = args[1], self._blank
            if a.ndim == 0:
                a = np.full_like(self.time, a)
            if op in ("mean", "spread"):
                return _recent(a, n, ("mean", "spread").index(op), out())
            if op in ("highest", "lowest"):
                return self._extreme(a, n, 1 if op == "highest" else -1)
            if op in SINCE:
                return _since(a, n, SINCE.index(op), out())
            if op in ("day_highest", "day_lowest"):
                best = self._extreme(a, n, 1 if op == "day_highest" else -1, SLOTS)
                shifted = _shift(best, SLOTS, out())
                self.spare[np.float32].append(best)
                return shifted
            if op in ("day_mean", "day_spread"):
                return _earlier(a, n, ("day_mean", "day_spread").index(op), out())
            past = _shift(a, n * SLOTS if op.startswith("day") else n, out())
            return np.subtract(a, past, out=past) if op.endswith("change") else past
        if op == "abs":
            return np.abs(a, out=self._blank())
        b = self.value(args[1])
        if op == "div":
            return _divide(*np.broadcast_arrays(a, b, self.time)[:2], self._blank())
        do, kind = {"gt": (np.greater, np.bool_), "and": (np.logical_and, np.bool_), "or": (np.logical_or, np.bool_),
                    "add": (np.add, np.float32), "sub": (np.subtract, np.float32), "mul": (np.multiply, np.float32),
                    "min": (np.minimum, np.float32), "max": (np.maximum, np.float32)}[op]
        return do(a, b, out=self._blank(kind))

    def trade(self, rule):
        """Long while the rule is true, short while it is true on the upside-down market, flat if both are."""
        yes = np.broadcast_to(self.value(rule), self.time.shape)
        return _trade(yes[:3], yes[3:], self.can, self.gain)

    def daily(self, rule, costs=False):
        """Profit of each day, as a fraction of price, averaged over the three indices."""
        _, profit, traded = self.trade(rule)
        return (profit - traded * self.cost / 2 if costs else profit).mean(1)


def sharpe(daily):
    spread = daily.std()
    return float(daily.mean() / spread * np.sqrt(252)) if spread > 0 else 0.0


def score(daily, size, parts=4, active=0.05, per_piece=0.02):
    """Yearly Sharpe ratio, half over all days and half in the worst quarter of them, less a charge for length."""
    if (daily != 0).mean() < active:  # too few trading days to judge
        return -np.inf
    worst = min(sharpe(p) for p in np.array_split(daily, parts))
    return (sharpe(daily) + worst) / 2 - per_piece * size


SMALLEST = {"move": 2, "number": 4, "yes/no": 4}  # pieces needed, constants aside. Prices and volumes need 1


def sees_price(rule):
    """Volume and time look the same upside down, so a rule made only of them could never trade."""
    return rule[0] in RAW[:4] or any(sees_price(a) for a in rule[1:] if isinstance(a, tuple))


def random_rule(rng, size=MAX_PIECES):
    size = int(rng.integers(SMALLEST["yes/no"], size + 1))  # short rules as often as long ones
    while not sees_price(rule := grow(rng, "yes/no", size)):
        pass
    return rule


def grow(rng, want, size):
    """A random piece with the wanted unit, of at most `size` pieces. Constants are only compared or multiplied with."""
    def pick(options):
        return options[rng.integers(len(options))]

    def pair(op, a, b):
        """Two different sides. The first gets a random share of the pieces."""
        need = SMALLEST.get(b, 1)
        for _ in range(100):
            left = grow(rng, a, int(rng.integers(SMALLEST.get(a, 1), size - need)))
            right = grow(rng, b, size - 1 - pieces(left))
            if left != right:
                return (op, left, right)
        raise RuntimeError(f"no two different sides for {op} {a} {b} in {size} pieces")

    def window(ops, u):
        op = pick(ops)
        return (op, grow(rng, u, size - 1), pick(WINDOWS[op]))

    if want == "yes/no":
        if size >= 9 and rng.random() < 0.4:
            return pair(pick(("and", "and", "or")), want, want)
        units = [PRICES[0]] * 4 + [*PRICES[1:], VOLUMES[0], "time", "move", "move"]
        units += ["number"] * 2 if size >= 6 else []
        of = pick(units)
        if of == "time":
            sides = [("time",), ("clock", int(rng.integers(SLOTS)))]
        elif of in SMALLEST and (size < 1 + 2 * SMALLEST[of] or rng.random() < 0.5):
            sides = [grow(rng, of, size - 2), ("zero",) if of == "move" else ("number", pick(NUMBERS))]
        else:
            return pair("gt", of, of)
        return ("gt", *(sides if rng.random() < 0.5 else sides[::-1]))

    small = size <= SMALLEST.get(want, 1) or rng.random() < 0.25
    if want in PRICES or want in VOLUMES:
        if small:
            return (pick(RAW[:4]) if want in PRICES else "volume", int(want[-1]))
        steady = [op for op in WINDOWS if want in VOLUMES or not op.endswith(("spread", "change"))]
        ways = [lambda: window(steady, want)] * 2
        if size >= (3 if want in PRICES else 4):  # volume has one series only, so one side needs a window
            ways += [lambda: pair(pick(("min", "max")), want, want)]
        if size >= 4 and want in PRICES:
            ways += [lambda: pair(pick(("add", "sub")), want, "move")]
        return pick(ways)()

    if want == "move":
        of = pick((PRICES[0], *PRICES))
        ways = [lambda: window([op for op in WINDOWS if op.endswith(("spread", "change"))], of)]
        if size >= 3:
            ways += [lambda: pair("sub", of, of)]
    else:
        of = pick(("move", "move", *VOLUMES)) if size >= 5 else pick(VOLUMES)
        ways = [lambda: pair("div", of, of)]
    if small:
        return pick(ways)()
    ways = ways * 2 + [lambda: window(tuple(WINDOWS), want), lambda: ("abs", grow(rng, want, size - 1))]
    if size >= SMALLEST[want] + 2:
        ways += [lambda: ("mul", grow(rng, want, size - 2), ("number", pick(NUMBERS)))]
    if size >= 2 * SMALLEST[want] + 1:
        ways += [lambda: pair(pick(("add", "sub", "min", "max")), want, want)]
    return pick(ways)()
