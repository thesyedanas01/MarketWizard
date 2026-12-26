"""Could the rule language say the two patterns that random rules hardly ever found? Rules written by hand, on
fake markets that are not part of the exam. Used in reports/exam_random_rules.md, never shown to a method.

python research/hand_rules.py        about 20 seconds
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exam
from market import load
from rules import Desk, pieces, sharpe


def number(x):
    return ("number", x)


def long_wick():
    """The lower wick of one of the last three candles was large, compared with the usual candle."""
    wick = ("sub", ("min", ("close", 0), ("ago", ("close", 0), 1)), ("low", 0))
    usual = ("mean", ("sub", ("high", 0), ("low", 0)), 44)
    return ("gt", ("highest", wick, 3), ("mul", usual, number(0.75)))


def ahead(i, j):
    """Index i has clearly outrun index j over eight candles. 0 is the traded index, 1 and 2 the ones after it."""
    def lead(n):
        return ("sub", ("change", ("close", i), n), ("change", ("close", j), n))
    return ("gt", lead(8), ("mul", ("spread", lead(1), 8), number(3.0)))


def main(markets=range(50_001, 50_009), strength=2):
    found = {}
    for pattern in ("long_wick", "leader"):
        edge = exam.edge_for(load(seed=0), pattern, strength)
        for seed in markets:
            m, side = exam.hide(load(seed=seed), pattern, edge, seed + 1_000_000)
            years = slice(exam.splits(m["days"])[0][0], exam.splits(m["days"])[-1][1])
            desk = Desk(m)

            def add(name, profit):
                found.setdefault((pattern, name), []).append(sharpe(profit[years]))

            add("the pattern itself", exam.daily(exam.follow(side), m))
            if pattern == "long_wick":
                add(f"one rule, {pieces(long_wick())} pieces", desk.daily(long_wick()))
                continue
            profit = {(i, j): desk.trade(ahead(i, j))[1] for i in range(3) for j in range(3) if i != j}
            for pair, p in profit.items():
                add(f"one rule for all three indices, {pair[0]} ahead of {pair[1]}", p.mean(1))
            # the order is NQ, ES, YM, so NQ ahead of YM is another pair of numbers for each traded index
            add("one rule per index", np.mean([profit[-a % 3, (2 - a) % 3][:, a] for a in range(3)], 0))
    for (pattern, name), marks in found.items():
        print(f"{pattern:10} {name:52} {np.mean(marks):5.2f}  ({min(marks):.2f} to {max(marks):.2f})")


if __name__ == "__main__":
    main()
