"""Do random rules and the network find different things? Experiment 16 in reports/experiments.md.

python research/together.py READER        about 8 minutes with 3 processes, 1 GB of memory. Saves after every market
"""
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exam
from rules import random_rule, sharpe

OUT = exam.ROOT / "data" / "trial" / "pair"


def one(save, n):
    import reader
    import torch
    torch.set_num_threads(1)
    m, _ = exam.practice_market(n, 2)
    years = exam.splits(m["days"])
    seen, usual = reader.features(reader.open_reader(save), m, batch=4)
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    pays = (np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / usual).mean(1)
    net = exam.daily(exam.follow(reader.decide(seen, pays, years)), m)[years[0][0]:years[-1][1]]
    rng = np.random.default_rng(n)
    rules = exam.best_random_rules(m, [random_rule(rng) for _ in range(1500)])
    part = OUT / f"{n}.part.npz"
    np.savez(part, net=net, rules=rules)
    part.replace(OUT / f"{n}.npz")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(3, maxtasksperchild=4) as pool:
        pool.map(partial(one, sys.argv[1]), [n for n in range(201, 241) if not (OUT / f"{n}.npz").exists()], chunksize=1)
    rows = []
    for path in sorted(OUT.glob("[0-9]*[0-9].npz")):
        with np.load(path) as f:
            net, rules = f["net"], f["rules"]
        both = net / net.std() + rules / (rules.std() + 1e-12)  # equal risk
        rows.append([sharpe(net), sharpe(rules), sharpe(both), exam.passes(net), exam.passes(rules), exam.passes(both)])
    x = np.array(rows, float)
    print("network, rules, both: finds", x[:, :3].mean(0).round(2), "passed", x[:, 3:].mean(0).round(3))
    print("link between the two, market by market", np.corrcoef(x[:, 0], x[:, 1])[0, 1].round(2))
    for i, name in enumerate(("network", "rules")):
        gain = x[:, 2] - x[:, i]
        print(f"both against {name}: {gain.mean():+.3f}, uncertainty {gain.std() / len(gain) ** 0.5:.3f}")
