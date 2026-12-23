"""Ask the model: long or short right now, at what price, and how confident?

python src/predict.py "2023-06-14 10:05"        New York time

Uses only bars closed before that minute, and a model trained only on earlier years.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from concepts import READ_PARENT, WARMUP_DAYS, bar_unit, direction, features, find_setups, quarter_ids
from evaluate import MARGIN
from labels import cost_ticks
from make_examples import MAX_COST, READ_STOP, SETUP_EXTRA, add_setup_extras
from state import FIELDS, INDICES, M, TICK, load_grid
from train import MODELS, TARGET, YEARS, predict


def live_state(g, t):
    """The market as known at minute t. Later minutes are flat padding, never real data."""
    day = t // M
    first = max(day - WARMUP_DAYS - 5, 0)
    n = t - first * M
    size = (day - first + 2) * M  # rest of this session plus one dummy session
    out = {}
    for f in FIELDS:
        out[f] = np.empty((size, 3), np.float32)
        out[f][:n] = g[f][first * M:t]
        out[f][n:] = g["close"][t - 1]
    out["volume"] = np.zeros((size, 3), np.float32)
    out["volume"][:n] = g["volume"][first * M:t]
    today = g["sessions"][day]
    out["sessions"] = g["sessions"][first:day + 1].append(
        pd.DatetimeIndex([today + pd.offsets.BDay(1)]))
    return out, n


def load_models(year):
    return {k: joblib.load(MODELS / f"{k}_{year}.joblib") for k in ("read", "setups")}


def judge(s, t, offset, models):
    """Any-time read on each index at every minute in t, and any setup triggering at one of them."""
    t = np.asarray(t)
    q, unit = quarter_ids(s["sessions"]), bar_unit(s)
    a, d = np.tile(np.repeat([0, 1, 2], 2), len(t)), np.tile([1, -1], 3 * len(t))
    rows = pd.DataFrame({"source": "read", "t": np.repeat(t, 6), "index": a, "side": d})
    close = s["close"][rows["t"] - 1, a].astype(np.float64)
    rows["stop"] = close - d * READ_STOP * unit[rows["t"] - 1, a]
    rows["cost"] = cost_ticks(a) * TICK[a] / np.abs(close - rows["stop"])
    rows["htf"] = direction(s, q, READ_PARENT)[rows["t"] - 1] * d
    X, _, _ = features(s, q, rows["t"], a, d)
    p, expected = predict(models["read"], X, rows["cost"])
    rows["hit"], rows["stopped"], rows["expected"] = p[:, 1], p[:, 2], expected

    found = find_setups(s, q)
    found = found[found["t"].isin(t)].reset_index(drop=True)
    if len(found):
        found = add_setup_extras(s, found, unit)
        i = found["index"].to_numpy()
        risk = (s["close"][found["t"] - 1, i].astype(np.float64) - found["stop"]) * found["side"]
        found["cost"] = cost_ticks(i) * TICK[i] / risk.where(risk > 0)
        found = found[found["cost"] < MAX_COST].reset_index(drop=True)
    if len(found):
        X, _, _ = features(s, q, found["t"], found["index"], found["side"])
        X = np.column_stack([X, found[SETUP_EXTRA].to_numpy(np.float32)])
        p, expected = predict(models["setups"], X, found["cost"])
        found["hit"], found["stopped"], found["expected"] = p[:, 1], p[:, 2], expected
        found["source"] = "tCISD"
        rows = pd.concat([rows, found[[*rows.columns, "cycle", "limit", "mark_open", "mark_t"]]],
                         ignore_index=True)
    i = rows["index"].to_numpy()
    close, tick = s["close"][rows["t"] - 1, i].astype(np.float64), TICK[i]
    target = close + (close - rows["stop"]) * TARGET
    rows["grid_stop"] = rows["stop"]
    rows["entry"] = close - offset[i]
    rows["stop"] = ((rows["stop"] - offset[i]) / tick).round() * tick
    rows["target"] = ((target - offset[i]) / tick).round() * tick
    rows["index"] = np.array(INDICES)[i]
    rows["side"] = np.where(rows["side"] > 0, "LONG", "SHORT")
    return rows


def ranked(rows):
    """Best first. Trades against the higher cycle's SSMT go last and are never the answer."""
    return rows.assign(against=rows["htf"] < 0).sort_values(
        ["against", "expected"], ascending=[True, False]).drop(columns="against")


def read_market(g, t, models=None):
    """The answer at one minute."""
    s, now = live_state(g, t)
    return judge(s, [now], g["offsets"][t // M], models or load_models(g["sessions"][t // M].year))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("when", help="New York time, e.g. '2023-06-14 10:05'")
    when = pd.Timestamp(parser.parse_args().when)
    g = load_grid()
    shifted = when + pd.Timedelta(hours=6)
    session, minute = shifted.normalize(), shifted.hour * 60 + shifted.minute
    if session not in g["sessions"] or minute >= M or session.year not in YEARS:
        raise SystemExit("No answer: choose a trading minute in 2020-2023 (later years are locked).")
    t = g["sessions"].get_loc(session) * M + minute
    if not np.asarray(g["traded"][t - 5:t]).any():
        raise SystemExit("No answer: the market was closed.")
    rows = ranked(read_market(g, t))
    best = rows.iloc[0]
    print(f"\n{when:%a %Y-%m-%d %H:%M} New York\n")
    print(f"Lean: {best['side']} {best['index']} at {best['entry']:,.2f}   "
          f"stop {best['stop']:,.2f}   target {best['target']:,.2f} ({TARGET}R)")
    print(f"Confidence that the target is hit first: {best['hit']:.0%}   "
          f"stopped first: {best['stopped']:.0%}")
    print(f"Expected result after costs: {best['expected']:+.2f}R")
    print("Verdict:", "PAPER TRADE ONLY (no edge proven yet, see reports/)" if best["expected"] > MARGIN
          else "NO TRADE (not worth the costs)")
    table = rows[["source", "index", "side", "stop", "hit", "stopped", "expected", "entry",
                  "target", "htf"]].copy()
    table["htf"] = table["htf"].map({1: "with", 0: "none", -1: "AGAINST, ignored"})
    for column in ("hit", "stopped"):
        table[column] = (table[column] * 100).round().astype(int).astype(str) + "%"
    table["expected"] = table["expected"].map("{:+.2f}R".format)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
