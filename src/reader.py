"""The reader: a network that learns to read candles by imitating random rules on fake markets. STEPS.md, steps 5 to 7.

The rules are written at random and never chosen for profit, so they teach it to notice things, not what to trade.
Afterwards it stays fixed, and a small last layer learns from the profits of a market which of the things it notices
pay. A name like tiny-days is a size and a variant. Runs on a GPU (notebooks/) or, slowly, without one.

python src/reader.py FOLDER PRACTICE MINUTES NAME...   trains and tests these readers, until the time is up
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

import drawn
import exam
from market import SLOTS, load
from network import inputs, mirror
from rules import Desk, random_rule, sharpe

SIZES = {  # about 0.1, 1, 5 and 20 million weights, the head for imitating not counted
    "tiny": dict(hidden=128, layers=1), "small": dict(hidden=256, layers=2),
    "medium": dict(hidden=560, layers=2), "large": dict(hidden=1120, layers=2)}
VARIANTS = {  # what version 2 may change, one at a time
    "base": {},  # version 1
    "drawn": dict(drawn=True),  # half of the exercises are patterns drawn by the computer instead of rules
    "days": dict(look_back=True),  # it is also shown the half hour to come as it was on the last five days
    "lively": dict(lively=True),  # half of the fake markets have trends, reversals and faster falls
    "all": dict(drawn=True, look_back=True, lively=True)}
RULES = 4096
WIDTH = 128  # numbers handed to the last layer, at every size
MARKETS = tuple(range(20_000_001, 20_000_007))  # seeds of the fake markets to learn from, never used elsewhere
HELD_OUT = 20_000_000  # one more, only to measure on
LIVELY = 100  # added to a seed for a livelier market
WARM = 20  # days read before an answer counts
SETTINGS = dict(steps=5000, batch=32, days=20, warm=10, rate=2e-3, decay=1e-4, seed=0)
SHRINK = 1.0  # how strongly the last layer is held back. Chosen on practice markets 1 to 40
FIRMER = 10.0  # the same for limited profits. Chosen on 601 to 640, confirmed on 641 to 680
OWN = 0.3  # how much of `habits` is left open for directions that no fake market needed. Chosen and confirmed there too
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Exercises: what random rules hold on fake markets

def fake(seed):
    m = load(seed=seed)
    return drawn.lively(m, seed) if seed >= HELD_OUT + LIVELY else m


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
    desk = Desk(fake(seed))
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


def _drawn(seed, patterns):
    return drawn.held(patterns, fake(seed))


def drawn_exercises(folder, seeds, count=RULES // 2, workers=None):
    """The same for patterns drawn by the computer."""
    folder, workers = Path(folder), workers or os.cpu_count()
    folder.mkdir(parents=True, exist_ok=True)
    left = [seed for seed in seeds if not (folder / f"{seed}_drawn.npz").exists()]
    if not left:
        return
    rng, begin, patterns = np.random.default_rng(6), time.time(), []
    with Pool(workers) as pool:
        def positions(seed, some):
            parts = [some[i:i + 32] for i in range(0, len(some), 32)]
            return np.concatenate(pool.map(partial(_drawn, seed), parts, chunksize=1), 1)
        while len(patterns) < count:
            tries = [drawn.draw(rng) for _ in range(max(64, count // 4))]
            patterns += [p for p, a in zip(tries, (positions(HELD_OUT, tries) != 0).mean(0)) if a > 0.05]
        for seed in left:
            write_held(folder / f"{seed}_drawn.npz", positions(seed, patterns[:count]))
            print(f"drawn patterns, market {seed}: {time.time() - begin:.0f} s", flush=True)


# The network

class Reader(nn.Module):
    """Turns candles into `hidden` numbers. Upside-down candles give exactly the opposite numbers."""

    def __init__(self, hidden, layers, rules=RULES, look_back=False, width=None):
        super().__init__()
        self.look_back = look_back
        self.clock = nn.Embedding(SLOTS, 16)
        self.enter = nn.Linear(3 * 4 + 3 + 16 + 3 * drawn.DAYS * look_back, hidden)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.bodies = nn.ModuleList(nn.LSTM(hidden, hidden, batch_first=True) for _ in range(layers))
        self.narrow = nn.Linear(hidden, width, bias=False) if width and width < hidden else nn.Identity()
        self.head = nn.Linear(min(hidden, width or hidden), rules, bias=False)  # used only while imitating

    def read(self, moves, volume, time, *past):
        x = self.enter(torch.cat([moves.flatten(-2), volume, self.clock(time), *past], -1))
        for norm, body in zip(self.norms, self.bodies):
            x = x + body(norm(x))[0]
        return self.narrow(x)

    def forward(self, moves, volume, time, *past):
        both = self.read(torch.cat([moves, mirror(moves)]), volume.repeat(2, 1, 1), time.repeat(2, 1),
                         *[torch.cat([p, -p]) for p in past])
        up, down = both.chunk(2)
        return (up - down) / 2


def earlier_days(moves):
    """At the end of every candle: the move of the candle to come, as it was on each of the last days, [candle, index x day]."""
    out = np.zeros((len(moves), drawn.DAYS, 3), np.float32)
    for day in range(1, drawn.DAYS + 1):
        back = day * SLOTS - 1
        out[back:, day - 1] = moves[:len(moves) - back, :, 3]
    return out.reshape(len(moves), -1)


def tensors(m, device=DEVICE, look_back=False):
    moves, volume, time, usual = inputs(m)
    seen = [moves, volume, time] + ([earlier_days(moves)] if look_back else [])
    return [torch.as_tensor(x, device=device) for x in seen], usual


def windows(data, days, length):
    """Stretches of `length` days that start at the given days."""
    at = torch.as_tensor(days, device=data[0].device)[:, None] * SLOTS + torch.arange(length * SLOTS, device=data[0].device)
    return [x[at] for x in data]


def imitate(name, folder, save, minutes=None, markets=MARKETS, device=DEVICE, **changes):
    """Train a reader. It saves as it goes and continues from there. Stops early after `minutes`, unfinished.

    Returns True when all steps are done.
    """
    size, _, variant = name.partition("-")
    s = {**SETTINGS, "variant": variant or "base", **changes}
    use = VARIANTS[s["variant"]]
    folder, save = Path(folder), Path(save)
    if use.get("lively"):  # every second market is a livelier one
        markets = [seed + LIVELY * (i % 2) for i, seed in enumerate(markets)]
    seeds = (*markets, HELD_OUT, HELD_OUT + LIVELY)

    def answers(seed):
        x = read_held(folder / f"{seed}.npz")
        if use.get("drawn"):
            x[:, x.shape[1] // 2:] = read_held(folder / f"{seed}_drawn.npz")
        return torch.as_tensor(x, device=device)
    held = [answers(seed) for seed in seeds]
    data = [tensors(fake(seed), device, use.get("look_back", False))[0] for seed in seeds]
    power = held[0].float().pow(2).mean(0).clamp(min=0.01)  # so that every rule counts the same, however often it trades
    torch.manual_seed(s["seed"])
    net = Reader(**SIZES[size], rules=held[0].shape[1], look_back=use.get("look_back", False), width=WIDTH).to(device)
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
    parts = 1 + net.enter.out_features // 400  # large networks take the batch in parts, to fit into the GPU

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
                        spent=spent + time.time() - begin, settings=s, shape=dict(hidden=net.enter.out_features,
                        layers=len(net.bodies), rules=net.head.out_features, look_back=net.look_back, width=WIDTH)), part)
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
            log.append((done, explains(0), explains(-2), explains(-1)))
            keep(done)
            left = (time.time() - begin) / (done - first) * (s["steps"] - done) / 60
            print("{} step {}: explains {:.3f} on a market it learned from, {:.3f} on a new one, {:.3f} on a new lively "
                  "one. About {:.0f} minutes left".format(name, *log[-1], left), flush=True)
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
    data, usual = tensors(m, device, net.look_back)
    days = len(data[2]) // SLOTS
    out = torch.zeros(days * SLOTS + 1, net.head.in_features, device=device)
    starts = np.minimum(np.arange(0, days - WARM, chunk), days - chunk - WARM)
    for part in np.array_split(starts, max(1, len(starts) // batch)):
        for start, f in zip(part, net(*windows(data, part, chunk + WARM))):
            out[(start + WARM) * SLOTS:(start + WARM + chunk) * SLOTS + 1] = f[WARM * SLOTS - 1:]
    return out[:-1], np.vstack([usual[:1], usual[:-1]])


def limited(m):
    """What each candle pays if held long, at most one usual candle of that time of day, so that a few large ones do
    not drown out all others. Usual is the mean size over the 20 days before."""
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    usual = np.vstack([(x := inputs(m)[3])[:1], x[:-1]])
    pays = (np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / usual).mean(1).reshape(-1, SLOTS)
    total = np.cumsum(np.vstack([np.zeros((1, SLOTS)), np.abs(pays)]), 0)
    day = np.arange(len(pays))
    first = np.maximum(day - 20, 0)
    size = (total[day] - total[first]) / np.maximum(day - first, 1)[:, None]
    size[0] = 1.0  # nothing to compare with yet
    return np.clip(pays / np.maximum(size, 0.02), -1, 1).ravel()


def habits(net, paths, own=OWN):
    """Which mixtures of the reader's numbers patterns tend to need, learned from fake markets whose answer is known.

    Returns a matrix for `decide`. These markets must be of another kind than those the method is tested on.
    """
    needed = []
    for path in paths:
        with np.load(path) as f:
            m = {k: f[k] for k in f.files}
        side = torch.as_tensor(m.pop("side").ravel(), dtype=torch.float64)
        end = exam.splits(m["days"])[-1][0] * SLOTS
        seen = features(net, m)[0][:end].cpu().double()
        square = seen.T @ seen
        w = torch.linalg.solve(square + 1e-3 * square.trace() / len(square) * torch.eye(len(square), dtype=torch.float64), seen.T @ side[:end])
        needed.append(w / (w @ square @ w / end).sqrt())
    needed = torch.stack(needed)
    spread = needed.T @ needed / len(needed)
    return torch.linalg.cholesky(spread + own * spread.trace() / len(spread) * torch.eye(len(spread), dtype=torch.float64))


def decide(seen, goal, years, shrink=SHRINK, habit=None):
    """The position for every candle of the traded years. For each year the last layer learns from the days before it."""
    width = seen.shape[1]
    turn = torch.eye(width, dtype=torch.float64) if habit is None else habit
    turn = turn.to(seen.device)
    goal = torch.as_tensor(goal, device=seen.device, dtype=torch.float64)
    square = torch.zeros(width, width, device=seen.device, dtype=torch.float64)
    answer, done, out = torch.zeros(width, device=seen.device, dtype=torch.float64), 0, np.zeros(len(seen))
    for start, end in years:
        for new in torch.arange(done * SLOTS, start * SLOTS, device=seen.device).split(20_000):
            x = seen[new].double()
            square += x.T @ x
            answer += x.T @ goal[new]
        done = start
        turned = turn.T @ square @ turn
        hold = shrink * turned.trace() / width * torch.eye(width, device=seen.device, dtype=torch.float64)
        w = turn @ torch.linalg.solve(turned + hold, turn.T @ answer)
        usual = (w @ square @ w / (start * SLOTS)).sqrt() + 1e-30
        now = seen[start * SLOTS:end * SLOTS].double() @ w / (2 * usual)
        out[start * SLOTS:end * SLOTS] = now.clamp(-1, 1).cpu().numpy()
    return out.reshape(-1, SLOTS)


def practice(folder, names, strength, workers=None):
    """Make practice markets and keep them in the folder. 12 has a pattern we thought up, "d12" one drawn by the computer."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    left = [n for n in names if not (folder / f"{n}_{strength}.npz").exists()]
    with Pool(workers or os.cpu_count()) as pool:
        pool.map(partial(_practice_one, folder, strength), left, chunksize=1)
    return [folder / f"{n}_{strength}.npz" for n in names]


def _practice_one(folder, strength, name):
    if str(name).startswith("d"):
        m, side = drawn.drawn_market(int(name[1:]), strength)
    else:
        m, side = exam.practice_market(name, strength)
    part = folder / f"{name}_{strength}.part.npz"
    np.savez(part, side=np.zeros(m["close"].shape[:2]) if side is None else side, **m)
    part.replace(folder / f"{name}_{strength}.npz")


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


def report(save, paths, out, kinds=(False, True)):
    """Test a reader on practice markets, and keep the result. kinds: with patterns we thought up, drawn ones, or both."""
    if not Path(out).exists():
        net = open_reader(save)
        rows = [test(net, path) for path in paths]
        Path(out).write_text(json.dumps(rows))
    rows = [r for r in json.loads(Path(out).read_text()) if r["market"].startswith("d") in kinds]

    def mean(name):
        return float(np.mean([r[name] for r in rows if name in r] or [np.nan]))
    return dict(markets=len(rows), pattern=mean("pattern"), sees=mean("sees"), sees_passed=mean("sees_passed"),
                finds=mean("finds"), finds_passed=mean("finds_passed"))


def run(folder, practice_folder, minutes, names, **changes):
    """Train and test these readers one after the other. What is unfinished when the time is up continues next time."""
    folder, begin = Path(folder), time.time()
    paths = sorted(p for p in Path(practice_folder).glob("*.npz") if ".part" not in p.name)
    for name in names:
        if not (folder / f"{name}.json").exists():
            left = minutes - (time.time() - begin) / 60
            if left <= 0 or not imitate(name, folder / "exercises", folder / f"{name}.pt", left, **changes):
                print(f"{name}: time is up. It continues from here in the next run", flush=True)
                return
        print(f"{name} finished:", report(folder / f"{name}.pt", paths, folder / f"{name}.json"), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:])
