"""How strong is the same small skill when decisions are made more often? Used in NEW_PLAN.md.

python research/more_bets.py        about 20 seconds

Only the size of the moves is used, never their direction. The skill is the chance of calling a move right, the same
at every speed, and one bet does not help another.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_dataset import PROCESSED
from market import session_minute

SPEEDS = (30, 15, 10, 5)
SKILLS = (0.502, 0.505, 0.51, 0.52)


def moves(name="es"):
    """Size of the move in each stretch, by day, as a share of the price, 2013 to 2023."""
    parts = [pd.read_parquet(folder / f"{name}_1m.parquet", columns=["ts_ny", "session_date", "open", "close"],
                             filters=[("session_date", ">=", pd.Timestamp("2013-01-01")), ("session_date", "<", pd.Timestamp("2024-01-01"))])
             for folder in (PROCESSED / "2010", PROCESSED)]
    df = pd.concat(parts, ignore_index=True)
    df["minute"] = session_minute(df["ts_ny"])
    df = df[df["minute"] < 1320]
    for speed in SPEEDS:
        g = df.groupby(["session_date", df["minute"] // speed]).agg(first=("open", "first"), last=("close", "last"))
        yield speed, (np.log(g["last"] / g["first"])).abs()


if __name__ == "__main__":
    print("minutes, bets a day |", *(f"right {s:.1%}" for s in SKILLS))
    for speed, size in moves():
        day = size.groupby(level=0)
        ideal, risk = day.sum().mean(), np.sqrt((size ** 2).groupby(level=0).sum().mean())
        print(f"{speed:7}, {1320 // speed:9} |", *(f"{(2 * s - 1) * ideal / risk * 252 ** 0.5:11.2f}" for s in SKILLS))
