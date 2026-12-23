"""Turn the grid into two training tables in data/events/.

setups: every tCISD entry, with the stop the strategy gives it. Those against the parent cycle's
        SSMT stay in the table for comparison, but train.py leaves them out.
read:   any-time long and short on each index, every 30 minutes, with a volatility-sized stop.
"""
import numpy as np
import pandas as pd

from concepts import READ_PARENT, WARMUP_DAYS, bar_unit, direction, features, find_setups, quarter_ids
from labels import TARGETS, cost_ticks, label
from state import M, ROOT, TICK, load_grid

EVENTS = ROOT / "data" / "events"
READ_STOP = 6.0  # times the average 1-minute range of the last hour
READ_LIMIT = 240  # minutes
MAX_COST = 0.5  # skip setups whose costs exceed half the risk
SETUP_EXTRA = ["cycle", "htf", "limit", "risk_units", "cost", "since_sweep", "since_valid",
               "displacement", "sweep_depth"]


def add_setup_extras(g, df, unit):
    """Entry, risk and scaled measurements. Entry is estimated by the last close."""
    bar, a = df["t"].to_numpy() - 1, df["index"].to_numpy()
    u = unit[bar, a]
    df = df.copy()
    df["risk_units"] = (np.asarray(g["close"])[bar, a] - df["stop"]) * df["side"] / u
    df["displacement"] /= u
    df["sweep_depth"] /= u
    return df


def save(name, g, q, df, extra):
    t, a, d = (df[x].to_numpy() for x in ("t", "index", "side"))
    # The decision sees the last close. The real entry is the next open, which must also be
    # on the right side of the stop, or there is no trade.
    risk = (np.asarray(g["close"])[t - 1, a] - df["stop"]) * d
    df["cost"] = cost_ticks(a) * TICK[a] / risk.where(risk > 0)
    entry_risk = (np.asarray(g["open"])[t, a] - df["stop"]) * d
    keep = (df["cost"] < MAX_COST) & (entry_risk >= 2 * TICK[a])
    print(f"{name}: {len(df):,} candidates, {keep.sum():,} kept after the cost filter")
    df = df[keep].reset_index(drop=True)
    code, result, cost = label(g, df["t"], df["index"], df["side"], df["stop"], df["limit"])
    X, names, groups = features(g, q, df["t"], df["index"], df["side"])
    X = np.column_stack([X, df[extra].to_numpy(np.float32)])
    np.save(EVENTS / f"{name}_X.npy", X)
    meta = df[["t", "index", "side", "stop", "limit"]].copy()
    meta["session"] = g["sessions"][df["t"].to_numpy() // M]
    meta["cost"] = cost
    for k, r in enumerate(TARGETS):
        meta[f"code_{r:.0f}R"], meta[f"result_{r:.0f}R"] = code[:, k], result[:, k]
    meta["htf"] = df["htf"].astype(int)
    if "cycle" in df:
        meta["cycle"] = df["cycle"]
    meta.to_parquet(EVENTS / f"{name}.parquet", index=False)
    pd.DataFrame({"name": names + extra, "group": groups + ["qt"] * len(extra)}).to_csv(
        EVENTS / f"{name}_features.csv", index=False)


def main():
    EVENTS.mkdir(parents=True, exist_ok=True)
    g = load_grid()
    q = quarter_ids(g["sessions"])
    unit, traded = bar_unit(g), np.asarray(g["traded"])
    close = np.asarray(g["close"])

    df = find_setups(g, q)
    df = df[df["t"] >= WARMUP_DAYS * M]
    df = df[traded[df["t"], df["index"]]].reset_index(drop=True)
    save("setups", g, q, add_setup_extras(g, df, unit), SETUP_EXTRA)

    days = np.arange(WARMUP_DAYS, len(g["sessions"]))
    slots = np.arange(0, M - 60, 30)  # the offset rotates daily so every minute is covered
    t = (days[:, None] * M + slots + 1 + days[:, None] * 7 % 30).ravel()
    t, a, d = (x.ravel() for x in np.meshgrid(t, [0, 1, 2], [1, -1], indexing="ij"))
    ok = traded[t, a]
    t, a, d = t[ok], a[ok], d[ok]
    df = pd.DataFrame({"t": t, "index": a, "side": d})
    df["stop"] = close[t - 1, a].astype(np.float64) - d * READ_STOP * unit[t - 1, a]
    df["limit"] = READ_LIMIT
    df["htf"] = direction(g, q, READ_PARENT)[t - 1] * d
    save("read", g, q, df, [])


if __name__ == "__main__":
    main()
