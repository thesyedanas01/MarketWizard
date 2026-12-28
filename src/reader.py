"""The reader: a network that learns to read candles by imitating random rules on fake markets. STEPS.md, steps 5 to 7.

The rules are written at random and never chosen for profit, so they teach it to notice things, not what to trade.
Afterwards it stays fixed, and a small last layer learns from the profits of a market which of the things it notices
pay. Runs on a GPU (notebooks/) or, slowly, without one.

python src/reader.py FOLDER PRACTICE MINUTES SIZE...   trains and tests these sizes, until the time is up
"""
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

import exam
from market import SLOTS, load
from network import inputs, mirror
from rules import Desk, random_rule, sharpe

SIZES = {  # about 0.1, 1, 5 and 20 million weights, the head for imitating not counted
    "tiny": dict(hidden=128, layers=1), "small": dict(hidden=256, layers=2),
    "medium": dict(hidden=560, layers=2), "large": dict(hidden=1120, layers=2)}
RULES = 4096
MARKETS = tuple(range(20_000_001, 20_000_007))  # seeds of the fake markets to learn from, never used elsewhere
HELD_OUT = 20_000_000  # one more, only to measure on
WARM = 20  # days read before an answer counts
SETTINGS = dict(steps=5000, batch=32, days=20, warm=10, rate=2e-3, decay=1e-4, seed=0)
SHRINK = 1.0  # how strongly the last layer is held back. Chosen on practice markets 1 to 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Exercises: what random rules hold on fake markets

def write_held(path, held):
    """Long, flat or short needs two bits, and positions change rarely, so the file is about nine times smaller."""
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, bits=np.packbits(np.stack([held.T > 0, held.T < 0]), axis=-1), candles=len(held))
    part.replace(path)


def read_held(path):
    """[candle, rule], 1 for long, -1 for short."""
    with np.load(path) as f:
        long, short = f["bits"]
        held = np.unpackbits(long, axis=-1, count=int(f["candles"])).view(np.int8)
        held -= np.unpackbits(short, axis=-1, count=int(f["candles"])).view(np.int8)
    return np.ascontiguousarray(held.T)


def _held(seed, rules):
    """Position of each rule on one of the indices, taken in turn: [candle, rule]."""
    desk = Desk(load(seed=seed))
    return np.stack([desk.trade(rule)[0][:, :, i % 3].ravel() for i, rule in rules], 1)


def _active(rules):
    return (_held(HELD_OUT, rules) != 0).mean(0)


def exercises(folder, count=RULES, markets=MARKETS, workers=None):
    """Write the rules and work out their positions. Markets already in the folder are skipped."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count()
    left = [seed for seed in (HELD_OUT, *markets) if not (folder / f"{seed}.npz").exists()]
    if not left:
        return
    rng, begin, rules = np.random.default_rng(5), time.time(), []
    with Pool(workers) as pool:
        while len(rules) < count:  # rules that hardly ever trade teach nothing
            tries = [(len(rules) + i, random_rule(rng)) for i in range(max(64, count // 4))]
            parts = [tries[i::2] for i in range(2)]  # always two, so the order is the same on every machine
            for part, active in zip(parts, pool.map(_active, parts)):
                rules += [rule for (_, rule), a in zip(part, active) if a > 0.05]
            print(f"{min(len(rules), count)} of {count} rules written, {time.time() - begin:.0f} s", flush=True)
        rules = list(enumerate(rules[:count]))
        for seed in left:
            parts = np.array_split(np.arange(count), workers)
            held = np.concatenate(pool.map(partial(_held, seed), [[rules[i] for i in p] for p in parts]), 1)
            write_held(folder / f"{seed}.npz", held)
            print(f"market {seed}: {time.time() - begin:.0f} s", flush=True)


# The network

class Reader(nn.Module):
    """Turns candles into `hidden` numbers. Upside-down candles give exactly the opposite numbers."""

    def __init__(self, hidden, layers, rules=RULES):
        super().__init__()
        self.clock = nn.Embedding(SLOTS, 16)
        self.enter = nn.Linear(3 * 4 + 3 + 16, hidden)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.bodies = nn.ModuleList(nn.LSTM(hidden, hidden, batch_first=True) for _ in range(layers))
        self.head = nn.Linear(hidden, rules, bias=False)  # used only while imitating

    def read(self, moves, volume, time):
        x = self.enter(torch.cat([moves.flatten(-2), volume, self.clock(time)], -1))
        for norm, body in zip(self.norms, self.bodies):
            x = x + body(norm(x))[0]
        return x

    def forward(self, moves, volume, time):
        both = self.read(torch.cat([moves, mirror(moves)]), volume.repeat(2, 1, 1), time.repeat(2, 1))
        up, down = both.chunk(2)
        return (up - down) / 2


def tensors(m, device=DEVICE):
    moves, volume, time, usual = inputs(m)
    return [torch.as_tensor(x, device=device) for x in (moves, volume, time)], usual


def windows(data, days, length):
    """Stretches of `length` days that start at the given days."""
    at = torch.as_tensor(days, device=data[0].device)[:, None] * SLOTS + torch.arange(length * SLOTS, device=data[0].device)
    return [x[at] for x in data]


def imitate(size, folder, save, minutes=None, markets=MARKETS, device=DEVICE, **changes):
    """Train a reader. It saves as it goes and continues from there. Stops early after `minutes`, unfinished.

    Returns True when all steps are done.
    """
    s = {**SETTINGS, **changes}
    folder, save = Path(folder), Path(save)
    seeds = (*markets, HELD_OUT)
    held = [torch.as_tensor(read_held(folder / f"{seed}.npz"), device=device) for seed in seeds]
    data = [tensors(load(seed=seed), device)[0] for seed in seeds]
    power = held[0].float().pow(2).mean(0).clamp(min=0.01)  # so that every rule counts the same, however often it trades
    torch.manual_seed(s["seed"])
    net = Reader(**SIZES.get(size, size) if isinstance(size, str) else size, rules=held[0].shape[1]).to(device)
    best = torch.optim.AdamW(net.parameters(), s["rate"], weight_decay=s["decay"])
    plan = torch.optim.lr_scheduler.OneCycleLR(best, s["rate"], s["steps"], pct_start=0.1)
    first, log, spent = 0, [], 0.0
    if save.exists():
        old = torch.load(save, map_location=device, weights_only=True)
        if old["settings"] != s:
            raise ValueError(f"{save} was made with other settings. Use another name")
        net.load_state_dict(old["net"])
        best.load_state_dict(old["best"])
        plan.load_state_dict(old["plan"])
        first, log, spent = old["step"], old["log"], old["spent"]
    length, begin = s["warm"] + s["days"], time.time()
    every = torch.arange(held[0].shape[1], device=device)
    parts = 1 + net.head.in_features // 400  # large networks take the batch in parts, to fit into the GPU

    def miss(k, days, some):
        """How far off the answers for these rules are, on stretches that start at these days."""
        x = windows(data[k], days, length)
        y = windows([held[k][:, some]], days, length)[0][:, s["warm"] * SLOTS:].float()
        guess = net(*x)[:, s["warm"] * SLOTS - 1:-1] @ net.head.weight[some].T
        return ((guess - y).pow(2) / power[some]).mean((0, 1))

    def explains(k):
        """Share of the rules' positions it gets right, on days spread over the whole market. 1 is perfect."""
        days = np.linspace(WARM, len(data[k][2]) // SLOTS - length, 48).astype(int)
        with torch.no_grad():
            wrong = torch.stack([miss(k, part, every) for part in np.array_split(days, 12)]).mean(0)
            return float((1 - wrong).mean())

    def keep(step):
        part = save.with_suffix(".part")
        torch.save(dict(net=net.state_dict(), best=best.state_dict(), plan=plan.state_dict(), step=step, log=log,
                        spent=spent + time.time() - begin, settings=s, shape=dict(hidden=net.head.in_features,
                        layers=len(net.bodies), rules=net.head.out_features)), part)
        part.replace(save)

    for step in range(first, s["steps"]):
        rng = np.random.default_rng([s["seed"], step])  # so that a stopped run goes on with the same days
        k = int(rng.integers(len(markets)))
        some = torch.as_tensor(rng.permutation(len(every))[:1024], device=device)  # a new share of the rules each time
        days = rng.integers(WARM, len(data[k][2]) // SLOTS - length, s["batch"])
        best.zero_grad()
        for part in np.array_split(days, min(parts, len(days))):
            (miss(k, part, some).mean() * len(part) / len(days)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        done = step + 1
        late = minutes is not None and time.time() - begin > 60 * minutes
        if done % 250 == 0 or done == s["steps"] or late:
            log.append((done, explains(0), explains(-1)))
            keep(done)
            left = (time.time() - begin) / (done - first) * (s["steps"] - done) / 60
            print(f"{size} step {done}: explains {log[-1][1]:.3f} on a market it learned from, {log[-1][2]:.3f} on a "
                  f"new one. About {left:.0f} minutes left", flush=True)
        if late:
            return done == s["steps"]
    return True


def open_reader(save, device=DEVICE):
    old = torch.load(save, map_location=device, weights_only=True)
    net = Reader(**old["shape"]).to(device).eval()
    net.load_state_dict(old["net"])
    return net


# The last layer, and the test on practice markets

@torch.no_grad()
def features(net, m, chunk=20, batch=16):
    """The reader's numbers known before every candle [candle, hidden], and the usual candle size known then."""
    device = net.head.weight.device
    data, usual = tensors(m, device)
    days = len(data[2]) // SLOTS
    out = torch.zeros(days * SLOTS + 1, net.head.in_features, device=device)
    starts = np.minimum(np.arange(0, days - WARM, chunk), days - chunk - WARM)
    for part in np.array_split(starts, max(1, len(starts) // batch)):
        for start, f in zip(part, net(*windows(data, part, chunk + WARM))):
            out[(start + WARM) * SLOTS:(start + WARM + chunk) * SLOTS + 1] = f[WARM * SLOTS - 1:]
    return out[:-1], np.vstack([usual[:1], usual[:-1]])


def decide(seen, goal, years, shrink=SHRINK):
    """The position for every candle of the traded years. For each year the last layer learns from the days before it."""
    width = seen.shape[1]
    goal = torch.as_tensor(goal, device=seen.device, dtype=torch.float64)
    square = torch.zeros(width, width, device=seen.device, dtype=torch.float64)
    answer, done, out = torch.zeros(width, device=seen.device, dtype=torch.float64), 0, np.zeros(len(seen))
    for start, end in years:
        for new in torch.arange(done * SLOTS, start * SLOTS, device=seen.device).split(20_000):
            x = seen[new].double()
            square += x.T @ x
            answer += x.T @ goal[new]
        done = start
        hold = shrink * square.trace() / width * torch.eye(width, device=seen.device, dtype=torch.float64)
        w = torch.linalg.solve(square + hold, answer)
        usual = (w @ square @ w / (start * SLOTS)).sqrt() + 1e-30
        now = seen[start * SLOTS:end * SLOTS].double() @ w / (2 * usual)
        out[start * SLOTS:end * SLOTS] = now.clamp(-1, 1).cpu().numpy()
    return out.reshape(-1, SLOTS)


def practice(folder, numbers, strength, workers=None):
    """Make practice markets and keep them in the folder: making one takes longer than testing on it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    left = [n for n in numbers if not (folder / f"{n}_{strength}.npz").exists()]
    with Pool(workers or os.cpu_count()) as pool:
        pool.map(partial(_practice_one, folder, strength), left, chunksize=1)
    return [folder / f"{n}_{strength}.npz" for n in numbers]


def _practice_one(folder, strength, number):
    m, side = exam.practice_market(number, strength)
    part = folder / f"{number}_{strength}.part.npz"
    np.savez(part, side=np.zeros(m["close"].shape[:2]) if side is None else side, **m)
    part.replace(folder / f"{number}_{strength}.npz")


def test(net, path):
    """Sharpe ratio on the unseen years: the pattern itself, what the reader finds, and what it can see at all."""
    with np.load(path) as f:
        m = {k: f[k] for k in f.files}
    side = m.pop("side")
    seen, usual = features(net, m)
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    pays = (np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / usual).mean(1)
    years = exam.splits(m["days"])
    traded = slice(years[0][0], years[-1][1])
    row = dict(market=Path(path).stem, pattern=sharpe(exam.daily(exam.follow(side), m)[traded]))
    for name, goal, shrink in (("finds", pays, SHRINK), ("sees", side.ravel(), 0.001)):
        if goal.any():
            profit = exam.daily(exam.follow(decide(seen, goal, years, shrink)), m)[traded]
            row[name], row[f"{name}_passed"] = sharpe(profit), exam.passes(profit)
    return row


def report(save, paths, out):
    """Test a reader on practice markets, and keep the result."""
    if not Path(out).exists():
        net = open_reader(save)
        rows = [test(net, path) for path in paths]
        Path(out).write_text(json.dumps(rows))
    rows = json.loads(Path(out).read_text())

    def mean(name):
        return float(np.mean([r[name] for r in rows if name in r] or [np.nan]))
    return dict(markets=len(rows), pattern=mean("pattern"), sees=mean("sees"), sees_passed=mean("sees_passed"),
                finds=mean("finds"), finds_passed=mean("finds_passed"))


def run(folder, practice_folder, minutes, sizes, **changes):
    """Train and test these sizes one after the other. What is unfinished when the time is up continues next time."""
    folder, begin = Path(folder), time.time()
    paths = sorted(Path(practice_folder).glob("[0-9]*[0-9].npz"))
    for size in sizes:
        if not (folder / f"{size}.json").exists():
            left = minutes - (time.time() - begin) / 60
            if left <= 0 or not imitate(size, folder / "exercises", folder / f"{size}.pt", left, **changes):
                print(f"{size}: time is up. It continues from here in the next run", flush=True)
                return
        print(f"{size} finished:", report(folder / f"{size}.pt", paths, folder / f"{size}.json"), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:])
