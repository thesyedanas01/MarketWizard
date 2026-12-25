"""Half-hour candles for the discovery engine, 2010 to 2023, and scrambled copies with no pattern in direction.

python src/market.py        builds data/processed/half_hours.npz

Plan: DISCOVERY.md. A day runs from 18:00 to 16:00 New York time: 44 candles. The last hour is left out
because its trading hours changed in 2012, 2015 and 2021. Prices are logarithms joined across contract
rolls, so only differences between them mean anything. Arrays are [day, candle, index].
"""
import sys

import numpy as np
import pandas as pd

from build_dataset import INSTRUMENTS as INDICES, PROCESSED

FILE = PROCESSED / "half_hours.npz"
SLOTS, LENGTH, END = 44, 30, "2024-01-01"  # 2024 on stays locked
LATE = 5  # minutes. With no trade by then, an order at the start of the candle is not filled
TICK = np.array([0.25, 0.25, 1.0])
TICK_VALUE = np.array([5.0, 12.5, 5.0])  # dollars per tick, full-size contract
COMMISSION = 4.5  # dollars per round trip. Assumption: check your broker
MORNING = slice(31, 38)  # 9:30 to 13:00: a day with holes here is dropped
COST = 2 * TICK + COMMISSION * TICK / TICK_VALUE  # points per round trip: 2 ticks and the commission
PRICES = ("open", "high", "low", "close")


def session_minute(ts_ny):
    """Minutes since 18:00 New York wall-clock time."""
    return (ts_ny.dt.hour * 60 + ts_ny.dt.minute - 1080) % 1440


def log_offsets(df, context):
    """Added to the log price of each session, so a roll leaves no jump. Known at the roll."""
    sessions = pd.Index(np.sort(df["session_date"].unique()))
    offset = pd.Series(0.0, index=sessions)
    for day in df.loc[df["is_roll"], "session_date"].unique():
        previous = sessions[sessions.get_loc(day) - 1]
        old = df[df["session_date"] == previous].set_index("ts_utc")["close"]
        new = context[context["session_date"] == previous].set_index("ts_utc")["close"]
        both = pd.concat([old, new], axis=1, join="inner").iloc[-1]
        offset[offset.index >= day] += np.log(both.iloc[0] / both.iloc[1])
    return offset


def candles(name):
    """One row per session and half hour with any trade."""
    parts = {}
    for kind in ("1m", "roll_context"):
        frames = [pd.read_parquet(folder / f"{name.lower()}_{kind}.parquet",
                                  columns=["ts_utc", "ts_ny", "session_date", *PRICES, "volume", "is_roll"],
                                  filters=[("session_date", "<", pd.Timestamp(END))])
                  for folder in (PROCESSED / "2010", PROCESSED)]
        parts[kind] = pd.concat(frames, ignore_index=True)
    df = parts["1m"]
    offset = log_offsets(df, parts["roll_context"])
    df["minute"] = session_minute(df["ts_ny"])
    df = df[df["minute"] < SLOTS * LENGTH]
    out = df.groupby(["session_date", df["minute"] // LENGTH]).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), first=("minute", "first"), traded=("minute", "size"))
    out["raw"] = out["open"]
    shift = offset.reindex(out.index.get_level_values(0)).to_numpy()
    for p in PRICES:
        out[p] = np.log(out[p]) + shift
    return out


def build():
    tables = {name: candles(name) for name in INDICES}
    days = sorted(set.intersection(*(set(t.index.get_level_values(0)) for t in tables.values())))
    grid = pd.MultiIndex.from_product([days, range(SLOTS)])
    fields = [*PRICES, "volume", "first", "traded", "raw"]
    x = {f: np.stack([tables[n][f].reindex(grid).to_numpy(np.float64).reshape(-1, SLOTS) for n in INDICES], 2)
         for f in fields}
    whole = (np.nan_to_num(x["traded"][:, MORNING]).sum(1) >= 0.9 * 210).all(1)
    x = {f: v[whole] for f, v in x.items()}
    can = x.pop("first") - np.arange(SLOTS)[None, :, None] * LENGTH <= LATE  # NaN compares as False
    x.pop("traded")
    close = pd.DataFrame(x["close"].reshape(-1, 3)).ffill().bfill().to_numpy().reshape(x["close"].shape)
    for p in PRICES:  # a candle with no trade stays at the last price
        x[p] = np.where(np.isnan(x[p]), close, x[p])
    raw = pd.DataFrame(x["raw"].reshape(-1, 3)).ffill().bfill().to_numpy().reshape(close.shape)
    np.savez(FILE, **{p: x[p] for p in PRICES}, volume=np.nan_to_num(x["volume"]).astype(np.float32),
             can=can, cost=(COST / raw).astype(np.float32),
             days=np.array(days, "datetime64[D]")[whole])
    print(f"{whole.sum()} days kept, {(~whole).sum()} dropped for holes")


def flip(m, sign):
    """Turn candles upside down where sign is -1 and join them up again, all three indices together.

    A candle takes the gap before it along. Sizes, volume, time of day and the link between the indices stay.
    """
    shape = m["close"].shape
    o, h, l, c = (m[p].reshape(-1, 3) for p in PRICES)
    before = np.vstack([o[:1], c[:-1]])
    sign = sign[:, None]
    close = o[0] + np.cumsum(sign * (c - before), 0)
    start = np.vstack([o[:1], close[:-1]])
    top, bottom = start + sign * (h - before), start + sign * (l - before)
    new = {"open": start + sign * (o - before), "high": np.maximum(top, bottom),
           "low": np.minimum(top, bottom), "close": close}
    return {**m, **{p: v.reshape(shape) for p, v in new.items()}}


def scramble(m, seed):
    """Whether the next move is up or down becomes a coin flip, whatever came before."""
    return flip(m, np.random.default_rng(seed).choice([-1.0, 1.0], m["close"].size // 3))


def load(seed=None, real=False):
    """A scrambled market for building and tuning. The real one must be asked for by name."""
    if (seed is None) == (not real):
        raise ValueError("Give a seed for a scrambled market, or real=True for the final, frozen test only")
    with np.load(FILE) as f:
        m = {k: f[k] for k in f.files}
    return m if real else scramble(m, seed)


if __name__ == "__main__":
    sys.exit(build())
