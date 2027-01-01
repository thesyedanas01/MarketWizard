"""Learn a market directly: a long and a short confidence every five minutes, and signals from them. Plan: fixed_steps.md.

For 15 and 30 minutes, 1, 2 and 4 hours ahead, the network answers two separate questions: does a clear rise come, and does a
clear fall come? Clear means larger than half of the move to be expected at that time of day in a market as lively as
now. When nothing clear comes, both answers should be no, so neither side is rewarded all the time. Being sure and wrong
costs far more than being unsure.

Every year is judged by networks that never saw it: 2017 by networks that learned up to 2015, while 2016 told them when
to stop. The eight levels in signals.py are then chosen from the judged years before. Years
from 2022 on cannot be reached from here. At the end, networks for those years are learned and kept for the one test.

python src/direction.py OUT READER VERSIONS SEEDS UNTIL MARKET...

READER is a file from seven.py, or none. After UNTIL, in seconds since 1970, no new market is begun.
Markets: real (2010 to 2021), n12 (scrambled, nothing hidden), r12 (scrambled, a rare and strong pattern hidden).
"""
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as wrong, logsigmoid

import crossed
import signals
import timeframes as tf
from crossed import BLOCKS, WARM
from seven import DEVICE, Eyes, open_reader

SEAL = np.datetime64("2022-01-01")  # from here on locked for the one final test
YEARS = range(2013, 2022)  # each gets confidences from networks that never saw it
JUDGED = range(2015, 2022)  # each gets signals from levels chosen on the years before
AHEAD = tuple(signals.TIMES.values())  # blocks
CLEAR = 0.5
VERSIONS = {"linear": dict(hidden=0),  # the simple opponent
            "small": dict(hidden=192),  # a network that knows nothing at first
            "taught": dict(hidden=0)}  # a last layer on the reader of seven.py, which practised on scrambled markets
SETTINGS = dict(steps=1500, batch=2048, rate=1e-3, decay=0.05, drop=0.3, mirror=0.5, every=50, patience=8)


# Markets

def open_years(m):
    """Only the days before the seal, copied, so that nothing later is left in memory."""
    end = int(np.searchsorted(m["days"], SEAL))
    m = {k: v[:end].copy() for k, v in m.items()}
    assert m["days"][-1] < SEAL
    return m


def rare(number):
    """A scrambled market with what we are looking for: 50 to 150 signals a year whose direction is right 60 to 65% of
    the time when they end. A third of these patterns exists for longs only, a third for shorts only."""
    base, rng = crossed.Base(open_years(tf.load(seed=70_000_000 + number))), np.random.default_rng([number, 89])
    only, years = (0, 1, -1)[number % 3], len(base.m["days"]) / 252
    follower = crossed.Follower(tf.Timeframes(base.m))
    for _ in range(3000):
        p = crossed.draw(rng)
        if p["who"] == 2:  # one index against another has no direction of its own
            continue
        p["hold"] = int(rng.integers(6, 25))
        side = follower.side(p)
        side = np.where((side == only) | (only == 0), side, 0)
        if 50 <= count(side) / years <= 150:
            break
    else:
        raise ValueError(f"No usable pattern for {number}")
    low, high = 0.0, 0.8
    for _ in range(7):  # the load on the coin that makes the whole move right this often
        edge = (low + high) / 2
        m, side = crossed.hide(base, p, edge, 71_000_000 + number, only)
        low, high = (edge, high) if known(m, side)["right"] < 60 + number % 6 else (low, edge)
    return m, side, p


def count(side):
    s = side.reshape(-1, BLOCKS)
    return int(((s != 0) & (s != np.column_stack([np.zeros(len(s)), s[:, :-1]]))).sum())


def known(m, side):
    """The marks of someone who knows the hidden pattern."""
    s = side.reshape(-1, BLOCKS)
    levels = dict(zip(signals.NAMES, (50, 50, 50, 50) * 2))
    return signals.marks(signals.play(100.0 * (s > 0), 100.0 * (s < 0), prices(m), levels), prices(m), len(s) / 252)


def market(name):
    """The market, and the side of its hidden pattern in every block if there is one."""
    if name == "real":
        return open_years(tf.load(real=True)), None
    if name[0] == "n":
        return open_years(tf.load(seed=72_000_000 + int(name[1:]))), None
    return rare(int(name[1:]))[:2]


# What is to be learned

def prices(m):
    """Mean of the three indices, [day, block + 1]: where an order at the start of a block is filled, and the last price."""
    x = crossed.trading(m)
    return np.concatenate([x["open"], x["close"][:, -1:]], 1).mean(2)


def before(x, days=20):
    """Mean of each block over the days before, and a little over the blocks next to it. Nothing of the day itself."""
    total = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0)
    d = np.arange(len(x))
    first = np.maximum(d - days, 0)
    mean = (total[d] - total[first]) / np.maximum(d - first, 1)[:, None]
    wide = np.pad(mean, ((0, 0), (3, 3)), mode="edge")
    return np.stack([wide[:, i:i + x.shape[1]] for i in range(7)]).mean(0)


def expected(m, price):
    """The size of move to be expected at every decision, [day, block, horizon]: usual for that time of day, times how
    lively the last two hours were compared with usual."""
    close = m["close"].reshape(-1, tf.STEP, 3)[:, -1].astype(np.float64).mean(1)
    step = np.abs(np.diff(close, prepend=close[0])).reshape(-1, BLOCKS)
    flat, usual = step.ravel(), before(step).ravel()

    def last_hours(x):
        total = np.r_[0, np.cumsum(x)]
        k = np.arange(len(x))  # blocks before this one only
        return total[k] - total[np.maximum(k - 24, 0)]
    lively = np.clip(last_hours(flat) / np.maximum(last_hours(usual), 1e-9), 0.3, 4).reshape(-1, BLOCKS)
    return np.stack([before(np.abs(ahead(price, h))) * lively ** 0.7 for h in AHEAD], 2)


def ahead(price, h):
    """The move over the next h blocks, or to the end of the day if that comes first."""
    t = np.arange(BLOCKS)
    return price[:, np.minimum(t + h, BLOCKS)] - price[:, t]


def goals(m):
    """For every block: clear rise and clear fall [block, horizon, 2], what counts [block, horizon], and how large the
    move was, which is easier to learn and teaches the network what real candles are like."""
    price = prices(m)
    size = np.maximum(expected(m, price), 1e-6)
    move = np.stack([ahead(price, h) for h in AHEAD], 2) / size
    clear = np.stack([move > CLEAR, move < -CLEAR], 3).astype(np.float32)
    left = BLOCKS - np.arange(BLOCKS)[:, None]
    counts = np.broadcast_to(left >= np.array(AHEAD) / 2, move.shape).astype(np.float32)
    return (clear.reshape(-1, len(AHEAD), 2), counts.reshape(-1, len(AHEAD)).copy(),
            np.log1p(np.abs(np.clip(move, -10, 10))).reshape(-1, len(AHEAD)).astype(np.float32))


# The network

class Candles:
    """What the network sees, as one row of numbers for each decision, and the same upside down."""
    inputs = 15 * sum(tf.LAST.values()) + len(tf.LAST) + 30

    def __init__(self, m, device):
        self.eyes, self.device = Eyes(tf.Timeframes(m), device), device

    def at(self, k, both=False):
        """For blocks k, from what is known when they begin."""
        seen = self.eyes.at(k - 1)
        rows = [torch.cat([c.flatten(1) / 3, passed, past / 3], 1) for c, passed, _, past in ([seen, turned(seen)] if both else [seen])]
        return rows, seen[2]


class Taught:
    """The reader's numbers instead of the candles: how the picture differs from its mirror image, and what both share."""

    @torch.no_grad()
    def __init__(self, m, device, reader):
        net, eyes, parts = open_reader(reader, device), Eyes(tf.Timeframes(m), device), []
        for d in torch.arange(-1, eyes.count - 1, device=device).split(8192):
            seen = eyes.at(d.clamp(min=0))
            up, down = net.read(*seen), net.read(*turned(seen))
            parts.append(torch.cat([up - down, up + down], 1))
        self.x = torch.cat(parts)
        self.half, self.inputs, self.device = self.x.shape[1] // 2, self.x.shape[1], device
        known = self.x[WARM:folds(m["days"])[YEARS[0]][0] * BLOCKS]  # the scale, from days that are only learned from
        self.x = (self.x - torch.cat([0 * known[0, :self.half], known[:, self.half:].mean(0)])) / known.std(0).clamp(min=1e-6)

    def at(self, k, both=False):
        rows = [self.x[k]]
        if both:
            rows.append(torch.cat([-rows[0][:, :self.half], rows[0][:, self.half:]], 1))
        return rows, k % BLOCKS


class Direction(nn.Module):
    """One row of numbers in, two separate answers for each horizon out. Without hidden numbers it is a linear model."""

    def __init__(self, inputs, hidden, drop):
        super().__init__()
        self.clock = nn.Embedding(BLOCKS // 6, max(hidden, 1))  # half hours
        nn.init.zeros_(self.clock.weight)
        self.hidden, outputs = hidden, 3 * len(AHEAD)
        if hidden:
            self.enter = nn.Sequential(nn.Dropout(0.1), nn.Linear(inputs, hidden))
            self.body = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop))
            self.out = nn.Linear(hidden, outputs)
        else:
            self.out = nn.Linear(inputs, outputs)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, clock):
        if self.hidden:
            x = self.body(self.enter(x) + self.clock(clock // 6))
        x = self.out(x).unflatten(1, (len(AHEAD), 3))
        return x[..., :2], x[..., 2]


def turned(seen):
    """The same market upside down."""
    candles, passed, clock, past = seen
    x = candles.unflatten(2, (3, 5))
    return torch.cat([-x[..., [0, 2, 1, 3]], x[..., 4:]], -1).flatten(2), passed, clock, -past


def folds(days):
    """For each judged year: day numbers where learning ends, where the year begins, and where it ends."""
    year = days.astype("datetime64[Y]").astype(int) + 1970
    return {y: tuple(int(np.searchsorted(year, x)) for x in (y - 1, y, y + 1)) for y in (*YEARS, YEARS[-1] + 1)}


def way(answer):
    """The two answers as one: when something clear comes, how much more likely is a rise than a fall? In log odds."""
    return logsigmoid(answer[..., 0]) - logsigmoid(answer[..., 1])


def astray(answer, y, c):
    """How wrong that was, for the clear moves only. Knowing when the market is lively does not help here."""
    weight = c[..., 0] * y.sum(-1)
    return (wrong(way(answer), y[..., 0], reduction="none") * weight).sum() / weight.sum().clamp(min=1)


def learn(sight, aims, stop, start, version, seed, **changes):
    """Learn from the days before `stop`, and keep the state that knew the direction best from there to `start`.

    Returns that network, the same one at its last step, when it had learned too much, and the step that was kept."""
    s, device = {**SETTINGS, **changes}, sight.device
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, stop])
    net = Direction(sight.inputs, **VERSIONS[version], drop=s["drop"]).to(device)
    best = torch.optim.AdamW(net.parameters(), s["rate"], weight_decay=s["decay"])
    clear, counts, size = aims

    def miss(k, mirror=0.0, sizes=0.1):
        (rows, clock), y, c = sight.at(k, mirror > 0), clear[k], counts[k][..., None]
        answer, large = net(rows[0], clock)
        if not mirror:
            return astray(answer, y, c)
        loss = (wrong(answer, y, reduction="none") * c).sum() / (2 * c.sum()) + astray(answer, y, c)
        # upside down, a rise is a fall. This counts only half, because the two are not quite the same
        other, _ = net(rows[1], clock)
        y = y.flip(2)
        loss = (loss + mirror * ((wrong(other, y, reduction="none") * c).sum() / (2 * c.sum()) + astray(other, y, c))) / (1 + mirror)
        return loss + sizes * (((large - size[k]) ** 2) * c[..., 0]).sum() / c.sum()

    def check():
        net.eval()
        with torch.no_grad():
            x = float(torch.stack([miss(k) for k in torch.arange(stop * BLOCKS, start * BLOCKS, 5, device=device).split(8192)]).mean())
        net.train()
        return x
    lowest, kept, waited = np.inf, None, 0
    for step in range(s["steps"]):
        k = torch.as_tensor(rng.integers(WARM, stop * BLOCKS, s["batch"]), device=device)
        for group in best.param_groups:
            group["lr"] = s["rate"] * min(1, (step + 1) / 100)
        best.zero_grad()
        miss(k, s["mirror"]).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        if (step + 1) % s["every"] == 0:
            now = check()
            if now < lowest:
                lowest, kept, waited = now, {n: x.detach().clone() for n, x in net.state_dict().items()}, 0
            else:
                waited += 1
                if waited == s["patience"]:
                    break
    last = deepcopy(net).eval()
    net.load_state_dict(kept)
    return net.eval(), last, step + 1 - waited * s["every"]


@torch.no_grad()
def skill(nets, sight, aims, stop, first, last):
    """What is known about the direction of clear moves on these days, in percent: how much better than always giving the
    usual share of rises, and how often the more likely side was right.

    Good on the days it learned from but not above 0 on new ones: overfitted. About 0 on both: it learned nothing.
    """
    clear, counts, _ = aims
    past = torch.arange(WARM, stop * BLOCKS, 5, device=sight.device)
    many = (clear[past] * counts[past][..., None]).sum(0)
    usual, total = (many[:, 0] / many[:, 1]).log(), torch.zeros(4, dtype=torch.float64)
    for k in torch.arange(max(WARM, first * BLOCKS), last * BLOCKS, 5, device=sight.device).split(8192):
        (row,), clock = sight.at(k)
        x = way(torch.stack([net(row, clock)[0] for net in nets]).mean(0))
        weight, rise = counts[k] * clear[k].sum(-1), clear[k][..., 0]
        for i, y in enumerate((wrong(x, rise, reduction="none"), wrong(usual.expand_as(x), rise, reduction="none"), ((x > 0) == (rise > 0)).float(), torch.ones_like(x))):
            total[i] += float((y * weight).sum())
    return float(100 * (1 - total[0] / total[1])), float(100 * total[2] / total[3])


@torch.no_grad()
def scores(nets, sight, first, last):
    """Long and short score of every block from day `first` to `last`, the mean of all networks and horizons."""
    out = []
    for k in torch.arange(first * BLOCKS, last * BLOCKS, device=sight.device).split(8192):
        (row,), clock = sight.at(k)
        out.append(torch.stack([net(row, clock)[0].mean(1) for net in nets]).mean(0))
    return torch.cat(out).double().cpu().numpy().reshape(-1, BLOCKS, 2)


def one_by_one(sight, aims, fold, version, seeds, **changes):
    """The training of round one: every network learns and stops on its own."""
    nets, lasts, steps = zip(*[learn(sight, aims, *fold[:2], version, seed, **changes) for seed in range(seeds)])
    return nets, lasts, dict(steps=list(steps))


def confidences(m, version, seeds, reader=None, device=DEVICE, years=YEARS, say=print, keep=None, look=None, teach=one_by_one, **changes):
    """Long and short confidence for these years, [day, block], each from networks that never saw that year, and how
    much was learned each time. With `keep`, networks for the sealed years are learned from all years and saved there.
    `look` and `teach` replace what the networks see and how they learn, as in careful.py."""
    sight = look(m, device, version) if look else Taught(m, device, reader) if version == "taught" else Candles(m, device)
    aims = [torch.as_tensor(x, device=device) for x in goals(m)]
    long, short, learned, begin = [], [], {}, time.time()
    for y, (stop, start, end) in folds(m["days"]).items():
        final = y == YEARS[-1] + 1
        if y not in years and not (final and keep):
            continue
        nets, lasts, notes = teach(sight, aims, (stop, start, end), version, seeds, **changes)
        raw = scores(nets, sight, stop, end)
        if final:  # the scores of the last year are what new ones will be compared with
            torch.save(dict(nets=[net.state_dict() for net in nets], version=version, inputs=sight.inputs, before=torch.as_tensor(raw)), keep)
            say(f"  {version}: networks for {y} and later saved", flush=True)
            continue
        (old, old_right), (new, new_right) = skill(nets, sight, aims, stop, 0, stop), skill(nets, sight, aims, stop, start, end)
        (more, more_right), (after, after_right) = skill(lasts, sight, aims, stop, 0, stop), skill(lasts, sight, aims, stop, start, end)
        learned[y] = dict(old=old, new=new, old_right=old_right, new_right=new_right, **notes,
                          last_old=more, last_new=after, last_old_right=more_right, last_new_right=after_right)
        for x, side in ((long, 0), (short, 1)):
            x.append(signals.confidence(raw[:, :, side], start - stop))
        say(f"  {version} {y}: direction of clear moves right {old_right:.1f}% on the years it learned from, {new_right:.1f}% on {y}. "
            f"After learning longer {more_right:.1f}% and {after_right:.1f}%. "
            f"Steps kept {notes['steps']}, {time.time() - begin:.0f} s", flush=True)
    return np.concatenate(long), np.concatenate(short), learned


# The result

def judge(long, short, price, years, judged=JUDGED, worst=np.inf):
    """Signals of the judged years, with levels chosen on the years before each, and their marks. years: of each day."""
    rows, levels = [], {}
    for y in judged:
        past, now = years < y, np.flatnonzero(years == y)
        levels[y] = signals.choose(long[past], short[past], price[past], len(np.unique(years[past])), worst)
        x = signals.play(long[now], short[now], price[now], levels[y])
        x[:, 0] += now[0]
        rows.append(x)
    return np.concatenate(rows), levels


def beyond(long, short, price, years, blocks=24, above=90):
    """How much more often the price went the right way after a high confidence than on average at that hour in that year,
    in percentage points, with its uncertainty. And the same for the size of the move, in usual moves.

    The time is fixed, so neither the way signals close nor a rising market can make this look good.
    """
    move = ahead(price, blocks)[:, :BLOCKS - blocks]
    size = np.maximum(before(np.abs(ahead(price, blocks)))[:, :BLOCKS - blocks], 1e-6)
    out, week = {}, np.arange(len(price)) // 5
    for name, x in (("right", 50 * np.sign(move)), ("move", np.clip(move / size, -10, 10))):
        for y in np.unique(years):  # the hours next to it count too, one day a year is not enough for an average
            mean = np.pad(x[years == y].mean(0), 12, mode="edge")
            x[years == y] -= np.convolve(mean, np.ones(25) / 25, "valid")
        for side, confidence, way in (("long", long, 1), ("short", short, -1)):
            high = confidence[:, :BLOCKS - blocks] > above
            total, count = np.bincount(week, (way * x * high).sum(1)), np.bincount(week, high.sum(1))
            mean = total.sum() / max(count.sum(), 1)
            out[f"{side}_{name}"] = float(mean)
            out[f"{side}_{name}_error"] = float(np.sqrt(((total - mean * count) ** 2).sum()) / max(count.sum(), 1))
    return out


def by_year(found, years):
    """The signals of each judged year, with the first and last day number of that year."""
    for y in np.unique(years):
        x0, x1 = np.flatnonzero(years == y)[[0, -1]]
        yield y, found[(found[:, 0] >= x0) & (found[:, 0] <= x1)], x0, x1 + 1


def trust(long, short, price, blocks=24):
    """Is a higher confidence right more often? For each side and band: how often the price moved that way in 2 hours."""
    move, out = ahead(price, blocks)[:, :BLOCKS - blocks], {}
    for name, x, way in (("long", long, 1), ("short", short, -1)):
        x = x[:, :BLOCKS - blocks]
        for low, high in ((0, 20), (20, 50), (50, 80), (80, 90), (90, 95), (95, 98), (98, 101)):
            some = (x >= low) & (x < high)
            out[f"{name} {low}-{min(high, 100)}"] = 100 * float((way * move[some] > 0).mean()) if some.any() else np.nan
    return out


def report(out, name, version, long, short, price, days, learned, worst=np.inf, pattern=None):
    """Judge the confidences of all YEARS, and write everything down. price and days: of those years only."""
    year = days.astype("datetime64[Y]").astype(int) + 1970
    at = np.isin(year, JUDGED)
    found, levels = judge(long, short, price, year, worst=worst)
    found[:, 0] -= np.flatnonzero(at)[0]  # days counted from the first judged one
    row = signals.marks(found, price[at], len(JUDGED))
    sides = {k: signals.marks(found[found[:, 4] == w], price[at], len(JUDGED)) for k, w in (("long", 1), ("short", -1))}
    each = {str(y): signals.marks(np.column_stack([x[:, 0] - x0, x[:, 1:]]), price[at][x0:x1], 1) for y, x, x0, x1 in by_year(found, year[at])}
    result = dict(market=name, version=version, marks=row, sides=sides, each=each, learned={str(y): x for y, x in learned.items()}, honest=signals.honest(row) if len(found) else False,
                  levels={str(y): x for y, x in levels.items()}, trust=trust(long[at], short[at], price[at]))
    result["next"] = signals.choose(long, short, price, len(YEARS), worst)  # for the years after these
    if pattern is not None:
        result["pattern"] = pattern
    np.savez_compressed(Path(out) / f"{name}_{version}.npz", long=long.astype(np.float32), short=short.astype(np.float32), price=price, days=days)
    (Path(out) / f"{name}_{version}.json").write_text(json.dumps(result))
    return result


def run(out, seeds, names, versions, reader=None, until=np.inf, worst=np.inf, **changes):
    """Learn each market, judge it, and keep everything needed to choose levels again later without a GPU."""
    out, begin = Path(out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        left = [v for v in versions if not (out / f"{name}_{v}.json").exists()]
        if not left:
            continue
        if time.time() > until:
            print("time is up", flush=True)
            return
        m, side = market(name)
        price, year = prices(m), m["days"].astype("datetime64[Y]").astype(int) + 1970
        some = np.isin(year, YEARS)
        for v in left:
            long, short, learned = confidences(m, v, seeds, reader, keep=out / f"{name}_{v}.pt" if name == "real" else None, **changes)
            row = report(out, name, v, long, short, price[some], m["days"][some], learned, worst, known(m, side) if side is not None else None)
            print(f"{name} {v}: {row['marks'].get('signals', 0):.0f} signals a year, right {row['marks'].get('right', np.nan):.1f}%, points {row['marks'].get('share', np.nan):.1f}%, "
                  f"2 hours {row['marks'].get('2h', np.nan):.1f}%, honest {row['honest']}, {(time.time() - begin) / 60:.0f} minutes", flush=True)


if __name__ == "__main__":
    out, reader, versions, seeds, until, *names = sys.argv[1:]
    run(out, int(seeds), names, versions.split(","), reader, float(until))
