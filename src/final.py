"""The one test on 2022 to 2026, with models that learned nothing after 2021. The rules are in fixed_steps.md, section 9.

python src/final.py build     the candles up to December 2026, in files of their own
python src/final.py check     do the kept models give the same scores for 2021 as on the day they were learned?
python src/final.py open      the test. It writes data/final/result.json and refuses to run a second time

Official is the linear model of round one. The trees and the average of the best three are shown beside it and prove
nothing. So is a fixed formula for the size of the next two hours.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import careful
import direction
import market
import signals
import timeframes as tf
import trees
from crossed import BLOCKS

ROOT = Path(__file__).resolve().parents[1] / "data"
OUT = ROOT / "final"
FILES = {"linear": "direction_1/real_linear", "few": "careful_1/real_few", "same": "careful_1/real_same", "trees": "trees_1/real_trees"}
TEAM = ("linear", "few", "same")  # the best three for the years after 2021, chosen from 2013 to 2021
FROM = np.datetime64("2019-01-01")  # two years of candles before the first score are more than any input looks back


def build():
    market.END = "2027-01-01"
    market.FILE, tf.FILE = (tf.PROCESSED / f"{name}_2026.npz" for name in ("half_hours", "minutes"))
    market.build()
    tf.build()


def load(until):
    with np.load(tf.PROCESSED / "minutes_2026.npz") as f:
        days = f["days"]
        some = (days >= FROM) & (days < until)
        return {k: f[k][some] for k in f.files}


def scores(name, m, first):
    """Long and short score of every block from day `first`, and the scores of 2021 as they were kept."""
    path = ROOT / FILES[name]
    if name == "trees":
        import lightgbm as lgb
        x = trees.inputs(m, OUT / "inputs.npy")
        grown = [[lgb.Booster(model_str=z) for z in pair] for pair in json.loads(path.with_suffix(".models").read_text())]
        return trees.answers(grown, x, np.arange(first * BLOCKS, len(m["days"]) * BLOCKS))[0].reshape(-1, BLOCKS, 2), np.load(path.with_suffix(".npy"))
    kept = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    nets = []
    for state in kept["nets"]:
        net = direction.Direction(kept["inputs"], **{**direction.VERSIONS, **careful.VERSIONS}[name], drop=0)
        net.load_state_dict(state)
        nets.append(net.eval())
    return direction.scores(nets, careful.look(m, "cpu", name), first, len(m["days"])), kept["before"].numpy()


def sure(raw, first):
    """Long and short confidence from day `first`, each compared with the year before."""
    return [signals.confidence(raw[:, :, side], first) for side in (0, 1)]


def team(each, before):
    """The mean confidence of the three. before: their confidences of 2021, which the first new days are compared with."""
    out = []
    for side in (0, 1):
        x = np.concatenate([np.mean([b[side] for b in before], 0), np.mean([e[side] for e in each], 0)])
        out.append(signals.confidence(x, len(before[0][side])))
    return out


def size(m, price, year):
    """How often a fixed formula knows whether the next 2 hours move more than usual. As in reports/experiments.md."""
    move, blocks = np.abs(direction.ahead(price, 24)), slice(0, BLOCKS - 24)
    usual = np.maximum(direction.before(move), 1e-6)
    lively = (direction.expected(m, price)[..., direction.AHEAD.index(24)] / usual)[:, blocks]
    big, out = (move / usual)[:, blocks], {}
    for y in range(2022, 2027):
        past, now = year == y - 1, year == y
        low, high = np.quantile(lively[past], (0.1, 0.9))
        more, x = big[now] > np.median(big[past]), lively[now]
        out[y] = dict(large=100 * float(more[x > high].mean()), quiet=100 * float((~more[x < low]).mean()),
                      always=100 * float(((x > np.median(lively[past])) == more).mean()))
    return out


def result(long, short, price, years, levels):
    found = signals.play(long, short, price, levels)
    span = len(price) / 252
    out = dict(levels=levels, marks=signals.marks(found, price, span), above90=direction.beyond(long, short, price, years), trust=direction.trust(long, short, price))
    out["sides"] = {k: signals.marks(found[found[:, 4] == w], price, span) for k, w in (("long", 1), ("short", -1))}
    out["honest"] = signals.honest(out["marks"]) if len(found) else False
    out["each"] = {str(y): signals.marks(np.column_stack([x[:, 0] - x0, x[:, 1:]]), price[x0:x1], (x1 - x0) / 252) for y, x, x0, x1 in direction.by_year(found, years)}
    return out


def check():
    OUT.mkdir(exist_ok=True)
    m = load(direction.SEAL)
    first = int(np.searchsorted(m["days"], np.datetime64("2021-01-01")))
    for name in FILES:
        now, then = scores(name, m, first)
        print(f"{name}: {len(now)} days of 2021, largest difference {np.abs(now - then).max():.5f}, scores spread over {then.std():.3f}", flush=True)


def test():
    assert not (OUT / "result.json").exists(), "The test was done. It is not repeated."
    m = load(np.datetime64("2027-01-01"))
    days, price = m["days"], direction.prices(m)
    begin, first = (int(np.searchsorted(days, np.datetime64(f"{y}-01-01"))) for y in (2021, 2022))
    year = days.astype("datetime64[Y]").astype(int) + 1970
    sides, before = {}, []
    for name in FILES:
        sides[name] = sure(scores(name, m, begin)[0], first - begin)
        print(name, "done", flush=True)
    for name in TEAM:
        with np.load(ROOT / f"{FILES[name]}.npz") as f:
            some = f["days"] >= np.datetime64("2021-01-01")
            before.append([f[side][some].astype(float) for side in ("long", "short")])
    sides["average"] = team([sides[name] for name in TEAM], before)
    got = {}
    for name, place in (("linear", FILES["linear"]), ("trees", FILES["trees"]), ("average", "trees_1/real_average")):
        levels = json.loads((ROOT / f"{place}.json").read_text())["next"]
        got[name] = result(*sides[name], price[first:], year[first:], levels)
        np.savez_compressed(OUT / f"{name}.npz", long=sides[name][0].astype(np.float32), short=sides[name][1].astype(np.float32), price=price[first:], days=days[first:])
    got["size"], got["days"] = size(m, price, year), [str(days[first]), str(days[-1]), len(days) - first]
    (OUT / "result.json").write_text(json.dumps(got, default=float))


if __name__ == "__main__":
    dict(build=build, check=check, open=test)[sys.argv[1]]()
