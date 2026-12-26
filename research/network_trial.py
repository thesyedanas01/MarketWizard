"""Laptop trial: can a small neural network find hidden patterns? Result: reports/network_trial.md. Fake markets only.

python research/network_trial.py alone 2 3        learn everything from practice market 2, strength 3
python research/network_trial.py teach            learn to read candles by imitating random rules, 7 minutes
python research/network_trial.py check 101 141 2  then learn only what pays: markets 101 to 140, strength 2
"""
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import exam
import network
from market import SLOTS, load
from rules import Desk, random_rule, sharpe

FOLDER = ROOT / "data" / "trial"
RULES, HIDDEN, WARM, CHUNK = 256, 128, 2, 20  # the last two in days
SHRINK = 1.0  # how strongly the last layer is held back, chosen on practice markets 1 to 40


class Reader(nn.Module):
    """Turns candles into 128 numbers. Upside-down candles give exactly the opposite numbers."""

    def __init__(self):
        super().__init__()
        self.clock = nn.Embedding(SLOTS, 8)
        self.enter = nn.Linear(23, HIDDEN)
        self.body = nn.LSTM(HIDDEN, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 3 * RULES, bias=False)  # used only while imitating rules

    def read(self, moves, volume, time):
        return self.body(torch.tanh(self.enter(torch.cat([moves.flatten(-2), volume, self.clock(time)], -1))))[0]

    def forward(self, moves, volume, time):
        both = self.read(torch.cat([moves, network.mirror(moves)]), volume.repeat(2, 1, 1), time.repeat(2, 1))
        up, down = both.chunk(2)
        return up - down


def tensors(m):
    moves, volume, time, usual = network.inputs(m)
    return [torch.as_tensor(moves), torch.as_tensor(volume), torch.as_tensor(time)], usual


def signals(job):
    """What each rule would hold, [candle, index, rule]."""
    seed, rules = job
    desk = Desk(load(seed=seed))
    return np.stack([desk.trade(r)[0].reshape(-1, 3) for r in rules], 2)


def activity(job):
    return (signals(job) != 0).mean((0, 1))


def teach(steps=1500, batch=24, days=7):
    """Imitate rules nobody chose for profit, on scrambled markets. The third market is only for measuring."""
    rng = np.random.default_rng(77)
    tries = [random_rule(rng) for _ in range(700)]
    with Pool(4) as pool:
        active = np.concatenate(pool.map(activity, [(9001, tries[i::4]) for i in range(4)]))
        rules = [r for r, a in zip([r for i in range(4) for r in tries[i::4]], active) if a > 0.05][:RULES]
        answers = pool.map(signals, [(seed, rules) for seed in (9002, 9003, 9004)], chunksize=1)
    data = [tensors(load(seed=seed))[0] for seed in (9002, 9003, 9004)]

    def some(k, rng, n):
        at = rng.integers(16, len(data[k][2]) // SLOTS - days - 1, n)[:, None] * SLOTS + np.arange(days * SLOTS)
        y = torch.as_tensor(answers[k][at[:, WARM * SLOTS:]]).float().flatten(2)
        return [x[torch.as_tensor(at)] for x in data[k]], y

    torch.manual_seed(0)
    net = Reader()
    best = torch.optim.AdamW(net.parameters(), 4e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, 4e-3, steps, pct_start=0.1)
    for step in range(steps):
        x, y = some(step % 2, rng, batch)
        loss = (net.head(net(*x)[:, WARM * SLOTS - 1:-1]) - y).pow(2).mean()
        best.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        if (step + 1) % 100 == 0:
            with torch.no_grad():
                x, y = some(2, np.random.default_rng(0), 96)
                miss = (net.head(net(*x)[:, WARM * SLOTS - 1:-1]) - y).pow(2).mean((0, 1))
            print(f"step {step + 1}: explains {(1 - miss / y.pow(2).mean((0, 1))).mean():.3f} on the third market", flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), FOLDER / "body.pt")


@torch.no_grad()
def features(net, m):
    """The reader's numbers at the end of every candle, and the usual candle size."""
    data, usual = tensors(m)
    days = len(data[2]) // SLOTS
    out = np.zeros((days * SLOTS, HIDDEN), np.float32)
    starts = np.minimum(np.arange(0, days - WARM, CHUNK), days - CHUNK - WARM)
    for part in np.array_split(starts, 12):
        at = torch.as_tensor(part * SLOTS)[:, None] + torch.arange((CHUNK + WARM) * SLOTS)
        for start, f in zip(part, net(*[x[at] for x in data]).numpy()):
            out[(start + WARM) * SLOTS - 1:(start + WARM + CHUNK) * SLOTS] = f[WARM * SLOTS - 1:]
    return out, usual


def check_one(number, strength):
    """Year by year, the last layer learns from the days before. Once from profits, once from the true answers."""
    torch.set_num_threads(1)
    net = Reader()
    net.load_state_dict(torch.load(FOLDER / "body.pt"))
    m, side = exam.practice_market(number, strength)
    seen, usual = features(net, m)
    seen = np.vstack([seen[:1] * 0, seen[:-1]])  # a candle is traded on what was known before it
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    pays = (np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / np.vstack([usual[:1], usual[:-1]])).mean(1)
    side = np.zeros(m["close"].shape[:2]) if side is None else side
    goals = {"found": (pays, SHRINK), "visible": (side.ravel(), 0.001)}
    want = {name: np.zeros(len(seen)) for name in goals}
    years = exam.splits(m["days"])
    square, answers, done = np.zeros((HIDDEN, HIDDEN)), {name: np.full(HIDDEN, 1e-12) for name in goals}, 0
    for start, end in years:
        new, now = slice(done * SLOTS, start * SLOTS), slice(start * SLOTS, end * SLOTS)
        x = seen[new].astype(np.float64)  # only the days added since the last year, to save memory
        square += x.T @ x
        done = start
        for name, (goal, shrink) in goals.items():
            answers[name] += x.T @ goal[new]
            w = np.linalg.solve(square + shrink * np.trace(square) / HIDDEN * np.eye(HIDDEN), answers[name])
            want[name][now] = np.clip(seen[now] @ w / (2 * np.sqrt(w @ square @ w / (start * SLOTS))), -1, 1)
    row = [number, sharpe(exam.daily(exam.follow(side), m)[years[0][0]:years[-1][1]])]
    for name in goals:
        profit = exam.daily(exam.follow(want[name].reshape(-1, SLOTS)), m)[years[0][0]:years[-1][1]]
        row += [sharpe(profit), exam.passes(profit)]
    return row


def check(first, last, strength):
    rows = []
    with Pool(4) as pool:
        for row in pool.imap(partial(check_one, strength=strength), range(first, last)):
            rows.append(row)
            print("market {}: pattern {:.2f}, found {:.2f} {}, visible {:.2f} {}".format(*row), flush=True)
    x = np.array(rows, float)
    print(f"mean: pattern {x[:, 1].mean():.2f}, found {x[:, 2].mean():.2f}, visible {x[:, 4].mean():.2f}. "
          f"Passed {x[:, 3].sum():.0f} of {len(x)}, with the answers {x[:, 5].sum():.0f}")


def alone(number, strength):
    """Everything from one market: learn 2010 to 2016, then look at 2017 to 2020."""
    m, _ = exam.practice_market(number, strength)
    end, stop = exam.splits(m["days"])[4][0], exam.splits(m["days"])[7][1]
    part = exam.cut(m, stop)

    def watch(step, net):
        profit = exam.daily(network.decide([net], part), part)
        print(f"step {step}: learned years {sharpe(profit[20:end]):.2f}, unseen {sharpe(profit[end:stop]):.2f}", flush=True)

    network.train(exam.cut(m, end), watch=watch)


if __name__ == "__main__":
    what, *numbers = sys.argv[1:]
    {"alone": alone, "teach": teach, "check": check}[what](*[int(n) if n.isdigit() else float(n) for n in numbers])
