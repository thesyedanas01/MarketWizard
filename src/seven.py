"""The reader that sees all candle sizes at once and decides every five minutes. Plan: NEW_PLAN.md, section 4.

It began with seven sizes. The eighth, 6 hours, came later, so readers saved before that cannot be opened any more.

Like reader.py it learns in two stages. First it imitates thousands of random rules and patterns on fake markets, which
teaches it to notice things. Then it stays fixed, and a small last layer learns from the profits of one market which of
them pay. The last layer has two parts: all three indices together, and one against another. Runs on a GPU (notebooks/).

python src/seven.py exercises FOLDER MARKETS DECISIONS WORKERS     writes the exercises
python src/seven.py train FOLDER RUN MINUTES:NAME...               trains readers. small-five is a size and a variant
python src/seven.py read FOLDER RUN MINUTES MARKET... -- NAME...   lets readers read practice markets, and tests them
"""
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

import crossed
import drawn
import exam
import market
import timeframes as tf
from crossed import BLOCKS, WARM
from market import PRICES, SLOTS
from rules import Desk, random_rule, sharpe
from timeframes import LAST, STEP

SIZES = {"tiny": dict(hidden=256, layers=1), "small": dict(hidden=512, layers=2), "medium": dict(hidden=1024, layers=3),
         "large": dict(hidden=2048, layers=3)}
VARIANTS = {"": {}, "five": dict(only=("5m",)),  # to see what the other candle sizes are worth
            "lstm": dict(steps_through=True)}  # each size is read candle by candle, instead of all at once
TASKS = dict(rules=768, slow=768, fast=768, crossed=1792)  # what is imitated. The first two decide every half hour
WIDTH = 128  # numbers handed to the last layer, at every size
HELD_OUT = 60_000_000  # seed of the market to measure on. Those to learn from follow it
HALF = market.LENGTH // STEP  # decisions in a half hour
SETTINGS = dict(steps=30_000, batch=4096, some=1024, rate=2e-3, decay=1e-2, seed=0)
FIRMER, OWN = 10.0, 0.3  # the last layer, as confirmed for reader.py
POOL = get_context("spawn").Pool  # a copy of a process that already uses the GPU can hang
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Fake markets

def halves(m):
    """The same market in half-hour candles, for everything that was written for them."""
    flat = [m[p].reshape(-1, 3) for p in (*PRICES, "volume")]
    x = tf._collect(*flat, flat[-1], np.arange(0, len(flat[0]), market.LENGTH), market.LENGTH)[0].astype(np.float64)
    out = {p: x[:, :, i].reshape(-1, SLOTS, 3) for i, p in enumerate((*PRICES, "volume"))}
    early = m["volume"].reshape(-1, SLOTS, market.LENGTH, 3)[:, :, :market.LATE + 1]
    return dict(out, can=(early > 0).any(2), cost=np.zeros((len(m["days"]), 3)), days=m["days"])


def practice(name, strength=2):
    """A practice market: the market, the side of its pattern in every block, and what a side of 1 holds of each index.

    h12: a half-hourly pattern we thought up. s12: one drawn by the computer. c12: large candles decide small ones.
    n12: nothing hidden.
    """
    kind, number, together = name[0], int(name[1:]), np.ones(3)
    if kind == "c":
        m, side, p, _ = crossed.crossed_market(number, strength)
        return m, side, crossed.positions(np.ones(BLOCKS), p)[0, 0]
    m = tf.load(seed=dict(h=50, s=51, n=52)[kind] * 1_000_000 + number)
    if kind == "n":
        return m, np.zeros(len(m["days"]) * BLOCKS), together
    half, rng = halves(m), np.random.default_rng([number, 81])
    for attempt in range(50):
        try:
            if kind == "h":
                pattern = list(exam.PRACTICE)[number % len(exam.PRACTICE)]
                numbers = exam.settings(pattern, 50_000 + number + attempt * 10_000)
                sign, side = exam.signs(half, pattern, exam.edge_for(half, pattern, strength, numbers), number, numbers)
            else:
                pattern = drawn.draw(rng)
                sign, side = drawn.signs(half, pattern, drawn.edge_for(half, pattern, strength), number)
        except ValueError:  # hardly ever happens, or cannot be that strong
            continue
        # whole half hours are turned. The five-minute blocks inside were already scrambled
        tf._turn(*(m[p].reshape(-1, 3) for p in PRICES), sign, market.LENGTH)
        return m, np.repeat(side, HALF), together
    raise ValueError(f"No usable pattern for {name}")


# What the network sees

class Eyes:
    """Everything known at the end of any block, ready for the network. The same as timeframes.at, on a GPU."""

    def __init__(self, tables, device=DEVICE):
        def put(x):
            return torch.as_tensor(x, device=device)
        self.device, self.count, self.step = device, tables.count, tables.step
        self.parts = {n: (put(tables.whole[n]), None if tables.now[n] is None else put(tables.now[n]), put(tables.which[n]),
                          put(tables.first[n]), put(tables.usual[n])) for n in LAST}
        five = tables.whole["5m"]
        self.close = put(five[:, :, 3])
        size = np.cumsum(np.vstack([np.zeros((1, 3)), five[:, :, 1] - five[:, :, 2]]), 0)
        end = np.arange(1, len(five) + 1)
        begin = np.maximum(end - 5 * BLOCKS, 0)
        self.usual = put(np.maximum((size[end] - size[begin]) / (end - begin)[:, None], 1e-5).astype(np.float32))

    def at(self, d):
        """For decisions d: candles [decision, candle, 15], how far the open ones have come [decision, 8], the time of the
        block to come, and that block and its half hour as they moved on each of the last five days [decision, 30]."""
        d = torch.as_tensor(d, device=self.device, dtype=torch.int64)
        candles, passed = [], []
        for name, last in LAST.items():
            whole, now, which, first, usual = self.parts[name]
            k = which[d]
            ids = k[:, None] + torch.arange(1 - last, 1, device=self.device)
            x = whole[ids.clamp(min=0)]
            if now is not None:
                x[:, -1] = now[d]
            price = ((x[..., :4] - x[:, -1:, :, 3:4]) / usual[k][:, None, :, None]).clamp(-20, 20)
            volume = ((x[..., 4:5] + 1) / (x[..., 5:6] + 1)).log().clamp(-4, 4)
            candles.append((torch.cat([price, volume], -1) * (ids >= 0)[:, :, None, None]).flatten(2))
            length = {"1d": tf.MINUTES, "1w": 5 * tf.MINUTES}.get(name) or tf.SIZE[name]
            passed.append((((d + 1) * self.step - first[k]) / length).clamp(max=1))
        k, back = d + 1, []
        start = k - k % HALF
        for day in range(1, drawn.DAYS + 1):
            for a, b in ((k, k + 1), (start, start + HALF)):  # both ended a day ago or more
                a, b = a - day * BLOCKS - 1, b - day * BLOCKS - 1
                move = (self.close[b.clamp(min=0)] - self.close[a.clamp(min=0)]) * (a >= 0)[:, None]
                back.append((move / self.usual[d]).clamp(-20, 20))
        return torch.cat(candles, 1), torch.stack(passed, 1).float(), k % BLOCKS, torch.cat(back, 1).float()


# Exercises: what rules and patterns hold on fake markets

def _quick(p):
    """A drawn pattern made for half hours, at five minutes."""
    same_time = len(p["lags"]) <= drawn.DAYS and ((p["lags"] + 1) % SLOTS == 0).all()
    return dict(p, lags=(p["lags"] + 1) * HALF - 1 if same_time else p["lags"], first=1 if p["first"] == 1 else p["first"] * HALF,
                last=p["last"] * HALF, hold=p["hold"] * 3)


def _follow_quick(tables, patterns, rows):
    five = tables.whole["5m"].astype(np.float64)
    close = five[:, :, 3]
    size = five[:, :, 1] - five[:, :, 2]
    total = np.cumsum(np.vstack([np.zeros((1, 3)), size]), 0)
    end = np.arange(1, len(five) + 1)
    begin = np.maximum(end - 5 * BLOCKS, 0)
    usual = np.maximum((total[end] - total[begin]) / (end - begin)[:, None], 1e-5)
    x = np.clip((close - np.vstack([five[:1, :, 0], close[:-1]])) / usual, -10, 10)
    busy, size = np.clip(np.log((five[:, :, 4] + 1) / (five[:, :, 5] + 1)), -4, 4).mean(1), (size / usual).mean(1)
    return np.stack([drawn._follow(rows, x, busy, size, *p.values(), BLOCKS) for p in patterns], 1)


def answers(tasks, m, tables, rows):
    """What each task holds in these blocks, [block, task]."""
    half, follower, out = halves(m), crossed.Follower(tables), []
    if tasks["rules"]:
        desk = Desk(half)
        out.append(np.stack([desk.trade(rule)[0][:, :, i % 3].ravel()[rows // HALF] for i, rule in tasks["rules"]], 1))
        del desk
    if tasks["slow"]:
        parts = [tasks["slow"][i:i + 64] for i in range(0, len(tasks["slow"]), 64)]
        out += [drawn.held(part, half)[rows // HALF] for part in parts]
    if tasks["fast"]:
        out.append(_follow_quick(tables, tasks["fast"], rows))
    if tasks["crossed"]:
        out.append(np.stack([follower.side(p, rows) for p in tasks["crossed"]], 1))
    return np.concatenate(out, 1).astype(np.int8)


def _tasks(counts, part):
    """Random tasks that are in force often enough to teach something, looked at in one fake market."""
    kind, seed = part
    rng, m, found = np.random.default_rng([seed, 83]), tf.load(seed=HELD_OUT), []
    tables, rows = tf.Timeframes(m), np.arange(WARM, len(m["days"]) * BLOCKS, 37)
    make = {"rules": lambda: (len(found), random_rule(rng)), "slow": lambda: drawn.draw(rng), "fast": lambda: _quick(drawn.draw(rng)),
            "crossed": lambda: crossed.draw(rng)}[kind]
    while len(found) < counts[kind]:
        tries = [make() for _ in range(min(64, counts[kind]))]
        active = (answers({**dict.fromkeys(TASKS, []), kind: tries}, m, tables, rows) != 0).mean(0)
        found += [t for t, a in zip(tries, active) if a > (0.02 if kind == "crossed" else 0.05)]
    return found[:counts[kind]]


def _exercise(folder, decisions, seed):
    """One fake market: a random choice of decisions, what is seen there, and what every task holds afterwards."""
    done = folder / str(seed)
    if done.exists():
        return
    tasks = pickle.loads((folder / "tasks.pkl").read_bytes())
    m = tf.load(seed=seed)
    tables = tf.Timeframes(m)
    d = np.sort(np.random.default_rng(seed).choice(np.arange(WARM, tables.count - 1), decisions, replace=False))
    part = folder / f"{seed}.part"
    part.mkdir(exist_ok=True)
    eyes = Eyes(tables, "cpu")
    seen = [[y.numpy() for y in eyes.at(some)] for some in np.array_split(d, max(1, len(d) // 2048))]
    del eyes
    for name, kind, x in zip(("candles", "passed", "clock", "past"), (np.float16, np.float16, np.int64, np.float16), zip(*seen)):
        np.save(part / f"{name}.npy", np.concatenate(x).astype(kind))
    del seen
    np.save(part / "held.npy", answers(tasks, m, tables, d + 1))
    part.rename(done)


def exercises(folder, markets, decisions, workers, counts=TASKS):
    folder, begin = Path(folder), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with POOL(workers, initializer=torch.set_num_threads, initargs=(1,), maxtasksperchild=2) as pool:
        if not (folder / "tasks.pkl").exists():
            kinds = [k for k in TASKS if counts[k]]
            found = dict(zip(kinds, pool.map(partial(_tasks, counts), [(k, i) for i, k in enumerate(TASKS) if counts[k]], chunksize=1)))
            tasks = {k: found.get(k, []) for k in TASKS}
            (folder / "counts.json").write_text(json.dumps([len(x) for x in tasks.values()]))
            (folder / "tasks.pkl").write_bytes(pickle.dumps(tasks))
            print(f"tasks written, {time.time() - begin:.0f} s", flush=True)
        seeds = [HELD_OUT + i for i in range(markets + 1)]
        for i, _ in enumerate(pool.imap(partial(_exercise, folder, decisions), seeds), 1):
            print(f"{i} of {len(seeds)} fake markets, {time.time() - begin:.0f} s", flush=True)


# The network

class Seven(nn.Module):
    """Turns what is seen into `width` numbers. Upside-down candles give exactly the opposite numbers."""

    def __init__(self, hidden, layers, tasks, only=tuple(LAST), steps_through=False, width=WIDTH):
        super().__init__()
        self.shape = dict(hidden=hidden, layers=layers, tasks=tasks, only=tuple(only), steps_through=steps_through, width=width)
        ends = np.cumsum([0, *LAST.values()])
        self.where = {name: (int(a), int(b)) for name, a, b in zip(LAST, ends[:-1], ends[1:]) if name in only}
        self.clock = nn.Embedding(BLOCKS, hidden)
        nn.init.normal_(self.clock.weight, std=0.02)
        self.past = nn.Linear(30 + len(LAST), hidden)
        if steps_through:
            self.enter = nn.ModuleDict({f"x{n}": nn.Linear(15, hidden // 4) for n in self.where})
            self.walk = nn.ModuleDict({f"x{n}": nn.LSTM(hidden // 4, hidden // 4, batch_first=True) for n in self.where})
            self.gather = nn.ModuleDict({f"x{n}": nn.Linear(hidden // 4, hidden) for n in self.where})
        else:
            self.enter = nn.ModuleDict({f"x{n}": nn.Linear(15 * (b - a), hidden) for n, (a, b) in self.where.items()})
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
                                    for _ in range(layers))
        self.narrow = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, width))
        self.head = nn.Linear(width, tasks, bias=False)  # used only while imitating

    def read(self, candles, passed, clock, past):
        x = self.clock(clock) + self.past(torch.cat([past, passed], -1))
        for name, (a, b) in self.where.items():
            part = candles[:, a:b] / 2
            if hasattr(self, "walk"):
                part = self.gather[f"x{name}"](self.walk[f"x{name}"](self.enter[f"x{name}"](part))[0][:, -1])
            else:
                part = self.enter[f"x{name}"](part.flatten(1))
            x = x + part
        for block in self.blocks:
            x = x + block(x)
        return self.narrow(x)

    def forward(self, candles, passed, clock, past):
        x = candles.unflatten(2, (3, 5))
        turned = torch.cat([-x[..., [0, 2, 1, 3]], x[..., 4:]], -1).flatten(2)
        both = self.read(torch.cat([candles, turned]), passed.repeat(2, 1), clock.repeat(2), torch.cat([past, -past]))
        up, down = both.chunk(2)
        return (up - down) / 2


def imitate(name, folder, save, minutes, device=DEVICE, **changes):
    """Train a reader for about this long, or until all steps are done. It saves as it goes and continues from there."""
    size, _, variant = name.partition("-")
    s = {**SETTINGS, **changes}
    folder, save = Path(folder), Path(save)
    old = torch.load(save, map_location=device, weights_only=True) if save.exists() else None
    if old and old["step"] >= old["steps"]:
        return
    seeds = sorted(int(p.name) for p in folder.iterdir() if p.name.isdigit())
    markets = [{f.stem: np.load(f, mmap_mode="r") for f in (folder / str(seed)).glob("*.npy")} for seed in seeds]
    new, known = markets[0], markets[1:]  # the first one is only measured on
    tasks, rows = int(new["held"].shape[1]), len(new["clock"])
    power = torch.as_tensor((np.asarray(new["held"][::3]) != 0).mean(0), device=device).float().clamp(min=0.02)

    def batch(step):
        rng = np.random.default_rng([s["seed"], step])  # so that a stopped run goes on with the same decisions
        x = known[rng.integers(len(known))]
        return pick(x, np.sort(rng.choice(rows, min(s["batch"], rows), replace=False)), np.sort(rng.choice(tasks, min(s["some"], tasks), replace=False)))

    def pick(x, at, some):
        return [torch.from_numpy(np.asarray(x[n][at])) for n in ("candles", "passed", "clock", "past")], torch.from_numpy(x["held"][at][:, some]), some

    def miss(got):
        seen, held, some = got
        seen = [x.to(device, non_blocking=True) for x in seen]
        seen = [x.float() if x.is_floating_point() else x for x in seen]
        some = torch.as_tensor(some, device=device)
        guess = net(*seen) @ net.head.weight[some].T
        return ((guess - held.to(device).float()).pow(2) / power[some]).mean(0)

    def explains(x):
        """Share of the tasks' positions it gets right, 1 is perfect. For each kind of task."""
        net.eval()
        with torch.no_grad():
            every = np.arange(tasks)
            wrong = torch.stack([miss(pick(x, at, every)) for at in np.array_split(np.arange(0, rows, max(1, rows // 16384)), 8)]).mean(0)
        net.train()
        right = (1 - wrong * power / torch.as_tensor((np.asarray(new["held"][::3]) != 0).mean(0), device=device).float().clamp(min=1e-3)).cpu().numpy()
        ends = np.cumsum([0, *json.loads((folder / "counts.json").read_text())]) if (folder / "counts.json").exists() else [0, tasks]
        return [round(float(right[a:b].mean()), 3) for a, b in zip(ends[:-1], ends[1:]) if b > a]

    def start():
        torch.manual_seed(s["seed"])
        net = Seven(**SIZES[size], **VARIANTS[variant], tasks=tasks).to(device)
        plain = [p for p in net.parameters() if p.ndim < 2]
        best = torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.ndim > 1]), dict(params=plain, weight_decay=0.0)],
                                 s["rate"], weight_decay=s["decay"])
        return net, best

    def learn(got, rate):
        for group in best.param_groups:
            group["lr"] = float(rate)
        best.zero_grad()
        loss = miss(got).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()

    net, best = start()
    first, log, steps = 0, [], s["steps"]
    if old:
        net.load_state_dict(old["net"])
        best.load_state_dict(old["best"])
        first, log, steps = old["step"], old["log"], old["steps"]
    begin, tried = time.time(), 60
    with ThreadPoolExecutor(3) as loader:
        ahead, step = {}, first

        def ready(step):
            for i in range(step, step + 6):
                if i not in ahead:
                    ahead[i] = loader.submit(batch, i)
            return ahead.pop(step).result()
        while step < steps:
            if not old and step == tried and minutes is not None:  # now the speed is known: as many steps as fit
                if device == "cuda":
                    torch.cuda.synchronize()
                each = (time.time() - clock) / (tried - 10)
                steps = int(min(steps, max(2 * tried, 0.93 * (60 * minutes - (time.time() - begin)) / each)))
                print(f"{name}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} million weights, {1000 * each:.0f} ms a step, {steps} steps", flush=True)
            if step == 10:
                clock = time.time()
            share = step / steps
            learn(ready(step), s["rate"] * min(1, (step + 1) / 500) * (0.02 + 0.98 * (1 + np.cos(np.pi * share)) / 2))
            step += 1
            if step % max(1, steps // 12) == 0 or step == steps:
                log.append([step, explains(known[0]), explains(new)])
                part = save.with_suffix(".part")
                torch.save(dict(net=net.state_dict(), best=best.state_dict(), step=step, steps=steps, log=log, shape=net.shape), part)
                part.replace(save)
                left = (time.time() - begin) / (step - first) * (steps - step) / 60
                print(f"{name} step {step}: explains {log[-1][1]} on a market it learned from, {log[-1][2]} on a new one. "
                      f"About {left:.0f} minutes left", flush=True)


def open_reader(save, device=DEVICE):
    old = torch.load(save, map_location=device, weights_only=True)
    net = Seven(**old["shape"]).to(device).eval()
    net.load_state_dict(old["net"])
    return net


# The last layer

@torch.no_grad()
def features(net, eyes, chunk=8192):
    """The reader's numbers known before every block, [block, width]. Zero for the first days."""
    out = torch.zeros(eyes.count, net.head.in_features, device=eyes.device)
    for d in torch.arange(WARM - 1, eyes.count - 1, device=eyes.device).split(chunk):
        out[d + 1] = net(*eyes.at(d))
    return out


def goals(trade):
    """What each block pays if held long, [block, index], and the same with a limit, [block, 4]: the mean of the three
    indices, and each one against that mean. The limit is one usual move at that time of day, over the 20 days before."""
    after = np.concatenate([trade["open"][:, 1:], trade["close"][:, -1:]], 1)
    pays = np.where(trade["can"], after - trade["open"], 0)
    mean = pays.mean(2, keepdims=True)
    y = np.concatenate([mean, pays - mean], 2)
    total = np.cumsum(np.concatenate([np.zeros((1, *y.shape[1:])), np.abs(y)]), 0)
    day = np.arange(len(y))
    first = np.maximum(day - 20, 0)
    usual = (total[day] - total[first]) / np.maximum(day - first, 1)[:, None, None]
    usual[0] = np.inf  # nothing to compare with yet
    return pays.reshape(-1, 3), np.clip(y / np.maximum(usual, 1e-6), -1, 1).reshape(-1, 4)


def summary(seen, m, side):
    """All that the last layer learns from, for each traded year: sums over the days before it."""
    pays, limit = goals(crossed.trading(m))
    y = torch.as_tensor(np.column_stack([limit, side]), device=seen.device, dtype=torch.float64)
    width, years = seen.shape[1], exam.splits(m["days"])
    square, answer, size, done, out = torch.zeros(width, width).to(y), torch.zeros(width, 5).to(y), torch.zeros(5).to(y), 0, []
    for start, _ in years:
        for at in torch.arange(done * BLOCKS, start * BLOCKS, device=seen.device).split(50_000):
            x = seen[at].double()
            square, answer, size = square + x.T @ x, answer + x.T @ y[at], size + y[at].pow(2).sum(0)
        done = start
        out.append((square.clone(), answer.clone(), size.clone(), start * BLOCKS))
    paid = torch.as_tensor(pays, device=seen.device, dtype=torch.float32)
    days = torch.stack([(seen * paid[:, i:i + 1]).unflatten(0, (-1, BLOCKS)).sum(1) for i in range(3)], 1)  # [day, index, width]
    return dict(square=torch.stack([o[0] for o in out]), answer=torch.stack([o[1] for o in out]), size=torch.stack([o[2] for o in out]),
                count=[o[3] for o in out], days=days, years=years)


def needed(s):
    """The mixture of the reader's numbers that this market's pattern needed, at unit risk. For `habit`."""
    square, answer, count = s["square"][-1], s["answer"][-1][:, 4], s["count"][-1]
    w = torch.linalg.solve(square + 1e-3 * square.trace() / len(square) * torch.eye(len(square)).to(square), answer)
    return w / (w @ square @ w / count).sqrt()


def habit(ws, own=OWN):
    """Which mixtures patterns tend to need, from fake markets of another kind than those tested on."""
    ws = torch.stack(list(ws)).double()
    spread = ws.T @ ws / len(ws)
    return torch.linalg.cholesky(spread + own * spread.trace() / len(spread) * torch.eye(len(spread)).to(spread))


def weigh(square, answer, size, count, turn, hold=FIRMER):
    """Weights at unit risk for these goals [width, goal], and how far their evidence is beyond luck, in standard errors."""
    eye = torch.eye(len(square)).to(square)
    turn = eye if turn is None else turn.to(square)
    turned = turn.T @ square @ turn
    solve = turn @ torch.linalg.solve(turned + hold * turned.trace() / len(turned) * eye, turn.T)
    w = solve @ answer
    if w.shape[1] == 3:  # one index against the others: what is bought equals what is sold
        w = w - w.mean(1, keepdim=True)
    noise = (size / count).sum()
    luck = solve @ square
    evidence = ((answer * w).sum() - noise * luck.trace()) / (noise * (2 * (luck @ luck).trace() / answer.shape[1]).sqrt())
    risk = (torch.einsum("ig,ij,jg->g", w, square, w).mean() / count).sqrt() + 1e-30
    return w / risk, float(evidence)


def decide(seen, s, together=None, against=None, both=True):
    """The position in every block of the traded years, [day, block, index]. Every year learns from the days before it.

    Each of the two parts counts as much as its evidence in the past.
    """
    out = np.zeros((len(seen), 3))
    for y, (start, end) in enumerate(s["years"]):
        one, sure = weigh(s["square"][y], s["answer"][y][:, :1], s["size"][y][:1], s["count"][y], together)
        w = one.repeat(1, 3)
        if both:
            two, sure_two = weigh(s["square"][y], s["answer"][y][:, 1:4], s["size"][y][1:4], s["count"][y], against)
            past = s["days"][:start].double()
            risk = [(torch.einsum("diw,wi->d", past, x) / 3).std() for x in (w, two)]
            sure, sure_two = max(sure, 0) + 0.1, max(sure_two, 0)
            w = (sure * w + sure_two * two * risk[0] / risk[1]) / (sure ** 2 + sure_two ** 2) ** 0.5
        at = slice(start * BLOCKS, end * BLOCKS)
        out[at] = (seen[at].double() @ w / 2).clamp(-1, 1).cpu().numpy()
    return out.reshape(-1, BLOCKS, 3)


def test(seen, m, side, legs, s, together=None, against=None):
    """Sharpe ratio on the unseen years: the pattern itself, what the reader finds, and what it can see at all."""
    trade, years = crossed.trading(m), s["years"]
    traded = slice(years[0][0], years[-1][1])

    def result(want):
        profit = exam.daily(want, trade)[traded]
        return sharpe(profit), bool(exam.passes(profit))
    row = {}
    row["finds"], row["passed"] = result(decide(seen, s, together, against))
    row["finds_together"], row["passed_together"] = result(decide(seen, s, together, both=False))
    if side.any():
        row["pattern"] = result(side.reshape(-1, BLOCKS, 1) * legs)[0]
        want = np.zeros((len(seen), 1))
        for y, (start, end) in enumerate(years):
            w, _ = weigh(s["square"][y], s["answer"][y][:, 4:], s["size"][y][4:], s["count"][y], None, 1e-3)
            want[start * BLOCKS:end * BLOCKS] = (seen[start * BLOCKS:end * BLOCKS].double() @ w / 2).clamp(-1, 1).cpu().numpy()
        row["sees"], row["sees_passed"] = result(want.reshape(-1, BLOCKS, 1) * legs)
    return row


def _prepare(folder, name):
    """A practice market in a file, made by another process while the GPU works."""
    path = Path(folder) / f"market_{name}.npz"
    m, side, legs = practice(name, 0 if name[0] == "n" else 2)
    np.savez(path, side=side, legs=legs, **m)
    return path


def keep(path, s):
    """The sums the last layer learns from, small enough to try other last layers later without a GPU."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, square=s["square"].float().cpu().numpy(), answer=s["answer"].cpu().numpy(), size=s["size"].cpu().numpy(),
             count=s["count"], days=(100 * s["days"]).half().cpu().numpy(), years=s["years"])


def read(folder, run, markets, names, minutes=np.inf, workers=2):
    """Let every reader read these markets. s and c markets below 1000 show what patterns need, the rest are tests.

    Finished markets are skipped, and after `minutes` no new one is begun.
    """
    folder, run = Path(folder), Path(run)
    nets = {n: open_reader(run / f"{n}.pt") for n in names}
    (run / "needed").mkdir(exist_ok=True)
    (run / "tests").mkdir(exist_ok=True)

    def teaches(market):
        return market[0] in "sc" and int(market[1:]) < 1000

    def target(name, market):
        return run / "needed" / f"{name}_{market}.npy" if teaches(market) else run / "tests" / f"{name}_{market}.json"
    left = [x for x in markets if not all(target(n, x).exists() for n in names)]
    habits, begin = {}, time.time()
    if not all(teaches(x) for x in left):
        for n in names:
            parts = {"together": [], "against": []}
            for path in sorted((run / "needed").glob(f"{n}_*.npy")):
                x = np.load(path)
                parts["together" if x[0] else "against"].append(torch.as_tensor(x[1:]))
            habits[n] = {k: habit(v) if len(v) >= 10 else None for k, v in parts.items()}
    with POOL(workers, maxtasksperchild=8) as pool:
        waiting = [pool.apply_async(_prepare, (folder, x)) for x in left[:workers + 1]]
        for i, name in enumerate(left):
            if time.time() - begin > 60 * minutes:
                print(f"time is up after {i} of {len(left)} markets", flush=True)
                break
            path = waiting[i].get()
            if len(waiting) < len(left):
                waiting.append(pool.apply_async(_prepare, (folder, left[len(waiting)])))
            with np.load(path) as f:
                m = {k: f[k] for k in f.files}
            path.unlink()
            side, legs = m.pop("side"), m.pop("legs")
            eyes = Eyes(tf.Timeframes(m))
            for n, net in nets.items():
                if target(n, name).exists():
                    continue
                seen = features(net, eyes)
                s = summary(seen, m, side)
                keep(folder / "summaries" / n / f"{name}.npz", s)
                if teaches(name):
                    np.save(target(n, name), np.r_[float(legs.min() > 0), needed(s).cpu().numpy()])
                else:
                    target(n, name).write_text(json.dumps(dict(market=name, kind=int(legs.min() > 0), **test(seen, m, side, legs, s, **habits[n]))))
                del seen, s
            del eyes
            if (i + 1) % 5 == 0 or i + 1 == len(left):
                print(f"{i + 1} of {len(left)} markets, {(time.time() - begin) / 60:.0f} minutes", flush=True)


if __name__ == "__main__":
    job, folder, *rest = sys.argv[1:]
    if job == "exercises":
        exercises(folder, *map(int, rest))
    elif job == "train":
        for one in rest[1:]:
            minutes, name = one.split(":")
            imitate(name, folder, Path(rest[0]) / f"{name}.pt", float(minutes))
    else:
        split = rest.index("--")
        read(folder, rest[0], rest[2:split], rest[split + 1:], float(rest[1]))
