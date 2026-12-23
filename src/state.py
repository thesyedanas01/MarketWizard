"""Market state: closed 1-minute bars of NQ, ES and YM on one fixed clock.

Grid: every session is 1,380 minutes, 18:00 to 16:59 New York. Shape [minute, index].
Prices are joined across contract rolls by adding a running offset known at the roll,
so distances to earlier levels are correct. raw price = grid price - offset.

Run: python src/state.py        builds data/processed/grid/ for 2017-2023
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
GRID = PROCESSED / "grid"
INDICES = ("NQ", "ES", "YM")
TICK = np.array([0.25, 0.25, 1.0])
TICK_VALUE = np.array([5.0, 12.5, 5.0])  # dollars per tick, full-size contract
M = 1380  # minutes per session
FIELDS = ("open", "high", "low", "close")


def session_minute(ts_ny):
    """Minutes since 18:00 New York wall-clock time."""
    return (ts_ny.dt.hour * 60 + ts_ny.dt.minute - 1080) % 1440


def roll_offsets(df, context):
    """Offset per session: at each roll add old close - new close, in the previous session."""
    sessions = pd.Index(sorted(df["session_date"].unique()))
    offset = pd.Series(0.0, index=sessions)
    for day in df.loc[df["is_roll"], "session_date"].unique():
        previous = sessions[sessions.get_loc(day) - 1]
        old = df[df["session_date"] == previous].set_index("ts_utc")["close"]
        new = context[context["session_date"] == previous].set_index("ts_utc")["close"]
        both = pd.concat([old, new], axis=1, join="inner").iloc[-1]
        offset[offset.index >= day] += both.iloc[0] - both.iloc[1]
    return offset


def build_grid(start, end, out=GRID):
    """Write the grid for sessions in [start, end)."""
    out.mkdir(parents=True, exist_ok=True)
    span = [("session_date", ">=", pd.Timestamp(start)), ("session_date", "<", pd.Timestamp(end))]
    columns = ["ts_utc", "ts_ny", "session_date", *FIELDS, "volume", "is_roll"]
    sessions = None
    for i, name in enumerate(INDICES):
        df = pd.read_parquet(PROCESSED / f"{name.lower()}_1m.parquet", columns=columns, filters=span)
        context = pd.read_parquet(PROCESSED / f"{name.lower()}_roll_context.parquet",
                                  columns=["ts_utc", "session_date", "close"])
        if sessions is None:
            sessions = pd.Index(sorted(df["session_date"].unique()))
            shape = (len(sessions) * M, len(INDICES))
            arrays = {f: np.lib.format.open_memmap(out / f"{f}.npy", "w+", np.float32, shape)
                      for f in (*FIELDS, "volume")}
            traded = np.lib.format.open_memmap(out / "traded.npy", "w+", bool, shape)
            offsets = np.zeros((len(sessions), len(INDICES)))
        offset = roll_offsets(df, context).reindex(sessions).ffill().fillna(0.0)
        offsets[:, i] = offset
        minute = session_minute(df["ts_ny"]).to_numpy()
        keep = minute < M  # drops stray prints in the 17:00 maintenance hour
        row = sessions.get_indexer(df["session_date"])[keep] * M + minute[keep]
        shift = offset.to_numpy()[row // M]
        seen = np.zeros(shape[0], bool)
        seen[row] = True
        close = np.full(shape[0], np.nan)
        close[row] = df["close"].to_numpy()[keep] + shift
        close = pd.Series(close).ffill().to_numpy()  # only ever carries the past forward
        for f in FIELDS:
            values = close.copy()
            values[row] = df[f].to_numpy()[keep] + shift
            arrays[f][:, i] = values
        volume = np.zeros(shape[0], np.float32)
        volume[row] = df["volume"].to_numpy()[keep]
        arrays["volume"][:, i] = volume
        traded[:, i] = seen
        del df
    np.save(out / "offsets.npy", offsets)
    (out / "sessions.json").write_text(json.dumps([str(s.date()) for s in sessions]))


def load_grid(path=GRID):
    grid = {f: np.load(path / f"{f}.npy", mmap_mode="r") for f in (*FIELDS, "volume", "traded")}
    grid["offsets"] = np.load(path / "offsets.npy")
    grid["sessions"] = pd.DatetimeIndex(json.loads((path / "sessions.json").read_text()))
    return grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2024-01-01", help="exclusive; later years are locked")
    args = parser.parse_args()
    build_grid(args.start, args.end)
    g = load_grid()
    print(len(g["sessions"]), "sessions;", "bars with trades:", g["traded"].mean(axis=0).round(3))
