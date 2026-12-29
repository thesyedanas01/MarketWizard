"""Does it help to learn from several independent markets that share a pattern? Uses the laptop network. Fake markets only.

python research/network_trial.py teach     first, 7 minutes
python research/breadth.py 501 541 1       patterns 501 to 540, strength 1: about 4 minutes. Used in NEW_PLAN.md

Every "market" is our three indices with their own coin flips, so the four are independent. Real markets are less so.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the four workers would get in each other's way
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch

import network_trial as trial
from network_trial import HIDDEN, SHRINK, SLOTS, exam, load, sharpe

MARKETS = 4


def make(number, strength):
    """The same practice pattern in four independent fake markets."""
    kind, market = list(exam.PRACTICE)[number % len(exam.PRACTICE)], load(seed=number)
    for attempt in range(20):
        numbers = exam.settings(kind, number + attempt * 10_000)
        try:
            edge = exam.edge_for(market, kind, strength, numbers)
            break
        except ValueError:
            continue
    for i in range(100 * number, 100 * number + MARKETS):
        yield exam.hide(load(seed=40_000_000 + i), kind, edge, 41_000_000 + i, numbers)[0]


def evidence(net, m, years):
    """What the reader sees, and the sums the last layer learns from, up to the start of every traded year."""
    seen, usual = trial.features(net, m)
    seen = np.vstack([seen[:1] * 0, seen[:-1]])
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    pays = (np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / np.vstack([usual[:1], usual[:-1]])).mean(1)
    square, answer, done, sums = np.zeros((HIDDEN, HIDDEN)), np.zeros(HIDDEN), 0, []
    for start, _ in years:
        for a in range(done * SLOTS, start * SLOTS, 20_000):
            b = min(a + 20_000, start * SLOTS)
            x = seen[a:b].astype(np.float64)
            square, answer = square + x.T @ x, answer + x.T @ pays[a:b]
        done = start
        sums.append((square, answer))
    return seen, sums, {k: m[k] for k in ("open", "close", "can", "days")}


def trade(all_markets, which, learn_from, years):
    """Daily profit in one market when the last layer has learned from these markets."""
    seen, _, m = all_markets[which]
    want = np.zeros(len(seen))
    for y, (start, end) in enumerate(years):
        square, answer = (sum(all_markets[i][1][y][part] for i in learn_from) for part in (0, 1))
        w = np.linalg.solve(square + SHRINK * np.trace(square) / HIDDEN * np.eye(HIDDEN), answer)
        usual = np.sqrt(w @ square @ w / (start * SLOTS * len(learn_from)))
        want[start * SLOTS:end * SLOTS] = np.clip(seen[start * SLOTS:end * SLOTS] @ w / (2 * usual), -1, 1)
    return exam.daily(exam.follow(want.reshape(-1, SLOTS)), m)[years[0][0]:years[-1][1]]


def one(number, strength):
    torch.set_num_threads(1)
    net = trial.Reader()
    net.load_state_dict(torch.load(trial.FOLDER / "body.pt"))
    markets = []
    for m in make(number, strength):
        years = exam.splits(m["days"])
        markets.append(evidence(net, m, years))
    alone = [trade(markets, i, [i], years) for i in range(MARKETS)]
    together = [trade(markets, i, range(MARKETS), years) for i in range(MARKETS)]

    def mark(profit):
        return [sharpe(profit), exam.passes(profit)]
    return [np.mean([mark(p) for p in alone], 0), np.mean([mark(p) for p in together], 0), mark(np.mean(together, 0))]


if __name__ == "__main__":
    first, last, strength = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    with Pool(4) as pool:
        rows = np.array(list(pool.imap(partial(one, strength=strength), range(first, last))), float)
    for i, name in enumerate(("learn from 1, trade 1", "learn from 4, trade 1", "learn from 4, trade all 4")):
        print(f"{name:27} finds {rows[:, i, 0].mean():.2f}, passed {rows[:, i, 1].mean():.0%}")
