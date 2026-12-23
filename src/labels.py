"""What happened after an entry: stop first, target first, or neither before the time limit."""
import numba as nb
import numpy as np

from state import M, TICK, TICK_VALUE

TARGETS = np.array([1.0, 2.0, 3.0])  # in R, multiples of the initial risk
SLIPPAGE_TICKS = 2.0  # one tick in, one tick out
COMMISSION = 4.5  # dollars, round trip, full-size contract. Assumption: check your broker


def cost_ticks(index):
    return SLIPPAGE_TICKS + COMMISSION / TICK_VALUE[index]


@nb.njit(cache=True)
def outcomes(o, h, l, c, t, index, side, stop, limit, targets):
    """code: 0 neither, 1 target, 2 stop. result: R before costs. Same-bar ties are stops."""
    n = len(t)
    code = np.zeros((n, len(targets)), np.int8)
    result = np.zeros((n, len(targets)), np.float32)
    for i in range(n):
        a, d, begin = index[i], side[i], t[i]
        entry = o[begin, a]
        risk = (entry - stop[i]) * d
        end = min(begin + limit[i], (begin // M + 1) * M)
        open_targets = len(targets)
        for b in range(begin, end):
            worst = l[b, a] if d > 0 else h[b, a]
            best = h[b, a] if d > 0 else l[b, a]
            if (worst - stop[i]) * d <= 0:
                fill = min((o[b, a] - stop[i]) * d, 0.0)  # opened beyond the stop
                for k in range(len(targets)):
                    if code[i, k] == 0:
                        code[i, k], result[i, k] = 2, fill / risk - 1
                open_targets = 0
                break
            for k in range(len(targets)):
                if code[i, k] == 0 and (best - entry) * d >= targets[k] * risk:
                    code[i, k], result[i, k] = 1, targets[k]
                    open_targets -= 1
            if open_targets == 0:
                break
        for k in range(len(targets)):
            if code[i, k] == 0:
                result[i, k] = (c[end - 1, a] - entry) * d / risk
    return code, result


def label(g, t, index, side, stop, limit):
    """Outcome codes, R before costs, and cost in R for each entry."""
    t, index, side = (np.asarray(x, np.int64) for x in (t, index, side))
    stop, limit = np.asarray(stop, np.float64), np.asarray(limit, np.int64)
    prices = [np.asarray(g[f]) for f in ("open", "high", "low", "close")]
    code, result = outcomes(*prices, t, index, side, stop, limit, TARGETS)
    risk = (prices[0][t, index] - stop) * side
    cost = cost_ticks(index) * TICK[index] / risk
    return code, result, cost.astype(np.float32)
