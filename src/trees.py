"""Round three, the last one: decision trees, and the average of the best models of all three rounds.

Trees ask questions one after another, such as "is the last hour below this line?", instead of weighing all numbers at
once. They are a different way of learning, so they may know what the networks do not.

Two sets of trees share the work, because the first question is easy and would hide the second one:

1. Does anything clear come at all, up or down?
2. If something clear comes, is it a rise? Learned from clear moves only, and from the same market upside down, which
   counts half.

Together they give the two scores: a clear rise is as likely as 1 and 2, a clear fall as likely as 1 and not 2. So both
confidences can be low at the same time. What the trees see is what the network `few` of careful.py saw, and the time.

python src/trees.py OUT WORK                learns and judges the trees. WORK holds the inputs, about 1 GB
python src/trees.py OUT average FILE...     the average of the best three, from confidences kept by direction.run
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

import careful
import direction
import signals
from careful import WORST
from crossed import BLOCKS, WARM
from direction import YEARS

SETTINGS = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1, lambda_l2=10.0)
MOST, WAIT, SEEDS = 1500, 100, 5
TOP = 3  # models that are averaged
APART = 5  # blocks. Neighbours are nearly the same, so each seed learns from every fifth block, and each from others


def inputs(m, path):
    """What the trees see, one row for each block, kept on disk because it is large."""
    sight = careful.Few.__new__(careful.Few)
    direction.Candles.__init__(sight, m, "cpu")
    x, n = np.lib.format.open_memmap(path, "w+", np.float32, (sight.eyes.count, sight.inputs + 1)), 0
    for part in sight.parts():
        x[n:n + len(part), :-1] = part.numpy()
        n += len(part)
    x[:, -1] = np.arange(len(x)) % BLOCKS
    x.flush()
    return np.load(path, mmap_mode="r")


def aims(m):
    """For each block, over all horizons: share of them with a clear move and how much that counts, share of rises among
    the clear moves and how much that counts."""
    clear, counts, _ = direction.goals(m)
    sides, total = (clear * counts[..., None]).sum(1), counts.sum(1)
    some = sides.sum(1)
    return some / np.maximum(total, 1), total / 5, sides[:, 0] / np.maximum(some, 1), some / 5


def grow(x, goal, weight, old, between, seed, turn=False, **changes):
    """Trees that answer one question. They stop growing when they no longer get better on the year in between."""
    def rows(k):
        k = k[weight[k] > 0]
        return np.asarray(x[k]), goal[k], weight[k]
    a, y, w = rows(old)
    if turn:
        order, sign = (z.numpy() for z in careful.Few.mirror())
        b = np.column_stack([a[:, order] * sign, a[:, -1]])
        a, y, w = np.concatenate([a, b]), np.r_[y, 1 - y], np.r_[w, 0.5 * w]
    most, wait = changes.pop("most", MOST), changes.pop("wait", WAIT)
    settings = {**SETTINGS, **changes, "objective": "cross_entropy", "seed": seed, "verbosity": -1, "deterministic": True, "force_row_wise": True}
    data = lgb.Dataset(a, y, weight=w, params=settings).construct()
    del a
    b, y, w = rows(between)
    return lgb.train(settings, data, most, valid_sets=[lgb.Dataset(b, y, weight=w, reference=data)], callbacks=[lgb.early_stopping(wait, verbose=False)])


def answers(grown, x, k):
    """The two scores of blocks k, and the chance that a clear move is a rise. The mean of all seeds."""
    out, chance = np.zeros((len(k), 2)), np.zeros(len(k))
    for part in np.array_split(np.arange(len(k)), len(k) // 50_000 + 1):
        row = np.asarray(x[k[part]])
        for some, rise in grown:
            p, q = (np.clip(z.predict(row), 1e-6, 1 - 1e-6) for z in (some, rise))
            out[part] += np.column_stack([np.log(p) + np.log(q), np.log(p) + np.log(1 - q)]) / len(grown)
            chance[part] += q / len(grown)
    return out, chance


def confidences(m, x, seeds=SEEDS, years=YEARS, keep=None, say=print, **changes):
    """As direction.confidences: every year from trees that never saw it, the year before told them when to stop."""
    some, much, rise, clear = aims(m)
    long, short, learned, begin = [], [], {}, time.time()
    for y, (stop, start, end) in direction.folds(m["days"]).items():
        final = y == YEARS[-1] + 1
        if y not in years and not (final and keep):
            continue
        between = np.arange(stop * BLOCKS, start * BLOCKS, APART)
        grown = [(grow(x, some, much, np.arange(WARM + s % APART, stop * BLOCKS, APART), between, s, **changes),
                  grow(x, rise, clear, np.arange(WARM + s % APART, stop * BLOCKS, APART), between, s, True, **changes)) for s in range(seeds)]
        raw, chance = answers(grown, x, np.arange(stop * BLOCKS, end * BLOCKS))
        raw = raw.reshape(-1, BLOCKS, 2)
        if final:
            Path(keep).write_text(json.dumps([[z.model_to_string() for z in pair] for pair in grown]))
            np.save(Path(keep).with_suffix(".npy"), raw)  # what new scores will be compared with
            say(f"  trees for {y} and later kept", flush=True)
            continue

        def right(k, q):
            return float(100 * (((q > 0.5) == (rise[k] > 0.5)) * clear[k])[rise[k] != 0.5].sum() / clear[k][rise[k] != 0.5].sum())
        old = np.arange(WARM, stop * BLOCKS, 25)
        new = np.arange(start * BLOCKS, end * BLOCKS)
        learned[y] = dict(old_right=right(old, answers(grown, x, old)[1]), new_right=right(new, chance[(start - stop) * BLOCKS:]), up=right(new, np.ones(len(new))),
                          steps=[pair[1].best_iteration for pair in grown], some=[pair[0].best_iteration for pair in grown])
        for z, side in ((long, 0), (short, 1)):
            z.append(signals.confidence(raw[:, :, side], start - stop))
        say(f"  trees {y}: direction right {learned[y]['old_right']:.1f}% on old years, {learned[y]['new_right']:.1f}% on {y}, always up {learned[y]['up']:.1f}%. "
            f"Trees {learned[y]['steps']}, {time.time() - begin:.0f} s", flush=True)
    return np.concatenate(long), np.concatenate(short), learned


def best(kept, years, before):
    """Names of the models whose high confidences were right most often in the years before this one, long and short alike."""
    past = years < before
    score = {}
    for name, k in kept.items():
        got = direction.beyond(k["long"][past], k["short"][past], k["price"][past], years[past])
        score[name] = (got["long_right"] + got["short_right"]) / 2
    return sorted(score, key=score.get, reverse=True)[:TOP]


def average(files):
    """Long and short confidence, price and days, and who was averaged in each year.

    Only the best models count. Who they are is decided again for every year, from the years before it, because whoever
    picks the winners of a year and then judges them on that year only measures luck. Nothing comes before the first
    year, so there all count. It is never judged."""
    kept = {Path(f).parent.name + "/" + Path(f).stem: dict(np.load(f)) for f in files}
    price, days = (next(iter(kept.values()))[k] for k in ("price", "days"))
    assert all(np.array_equal(k["days"], days) for k in kept.values())
    years, parts, chosen = days.astype("datetime64[Y]").astype(int) + 1970, ([], []), {}
    for y in np.unique(years):
        begin, first = np.searchsorted(years, (y - 1, y))
        end = np.searchsorted(years, y + 1)
        chosen[int(y)] = sorted(kept) if y == years[0] else best(kept, years, y)
        for side, part in zip(("long", "short"), parts):
            x = np.mean([kept[name][side][begin:end].astype(float) for name in chosen[int(y)]], 0)
            if y == years[0]:  # compared with itself
                x, first = np.concatenate([x, x]), len(x)
            part.append(signals.confidence(x, first - begin))  # the same models the year before, so that 90 means the same
    chosen["next"] = best(kept, years, years[-1] + 1)
    return np.concatenate(parts[0]), np.concatenate(parts[1]), price, days, chosen


if __name__ == "__main__":
    out, work, *files = sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=True)
    if work == "average":
        *x, chosen = average(files)
        got = direction.report(out, "real", "average", *x, {y: dict(models=names) for y, names in chosen.items()}, WORST)
        print(chosen)
    else:
        m = direction.market("real")[0]
        x = inputs(m, Path(work) / "inputs.npy")
        long, short, learned = confidences(m, x, keep=Path(out) / "real_trees.models")
        here = np.isin(m["days"].astype("datetime64[Y]").astype(int) + 1970, YEARS)
        got = direction.report(out, "real", "trees", long, short, direction.prices(m)[here], m["days"][here], learned, WORST)
    print({k: round(v, 1) for k, v in got["marks"].items()}, "honest", got["honest"])
