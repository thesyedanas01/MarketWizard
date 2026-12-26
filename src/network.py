"""The neural network: reads raw candles, answers long or short and how sure it is. Plan: STEPS.md, steps 5 to 8.

It gives one number from -1 to 1 for each index and candle. The sign is the direction, the size is the confidence.
It is trained on the Sharpe ratio of the profit those positions make, before costs. Nothing tells it what to look for.

This first version learns everything from one market, and memorises it (reports/network_trial.md). The next one learns
to read candles on fake markets first. The inputs and the mirror rule stay.
"""
import copy

import numpy as np
import torch
from torch import nn

from market import PRICES, SLOTS

WARM = 2 * SLOTS  # candles read before the first answer that counts
USUAL = 5 * SLOTS  # candles that say how large a move is normal now
DAYS = 14  # days that say how much volume is normal at this time
SMALL = dict(hidden=32, layers=1, dropout=0.1, noise=0.1, rate=3e-3, decay=1e-3, steps=600, batch=32, days=10,
             size_goal=0.1)


def _trailing(x, n):
    """Mean of the last n values, the latest included. Fewer at the start."""
    total = np.cumsum(np.vstack([np.zeros_like(x[:1]), x]), 0)
    end = np.arange(1, len(x) + 1)
    start = np.maximum(end - n, 0)
    return (total[end] - total[start]) / (end - start)[:, None]


def inputs(m):
    """What the network sees at the end of every candle: moves [candle, index, 4], volume [candle, index], time.

    Moves are measured from the close before, in units of the usual candle. Only this candle and earlier ones are used.
    """
    o, h, l, c = (m[p].reshape(-1, 3) for p in PRICES)
    before = np.vstack([o[:1], c[:-1]])
    usual = _trailing(h - l, USUAL) + 1e-6
    moves = np.stack([p - before for p in (o, h, l, c)], 2) / usual[:, :, None]
    v = m["volume"].astype(np.float64)
    past = np.stack([_trailing(v[:, t], DAYS) for t in range(SLOTS)], 1)
    normal = np.concatenate([v[:1], past[:-1]])  # the days before this one
    volume = np.log((v + 1) / (normal + 1)).reshape(-1, 3)
    return (np.clip(moves, -10, 10).astype(np.float32), np.clip(volume, -4, 4).astype(np.float32),
            np.tile(np.arange(SLOTS), len(v)), usual)


def mirror(moves):
    """The same candles upside down: every move changes sign, and high and low change places."""
    return -moves[..., [0, 2, 1, 3]]


class Network(nn.Module):
    def __init__(self, hidden, layers, dropout, **_):
        super().__init__()
        self.clock = nn.Embedding(SLOTS, 8)
        self.enter = nn.Linear(3 * 4 + 3 + 8, hidden)
        self.body = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.leave = nn.Linear(hidden, 6)

    def read(self, moves, volume, time):
        x = torch.cat([moves.flatten(-2), volume, self.clock(time)], -1)
        return self.leave(self.drop(self.body(self.drop(torch.tanh(self.enter(x))))[0]))

    def forward(self, moves, volume, time):
        """Position for the next candle, and the expected size of its move, [window, candle, index].

        The market and its upside-down copy are both read, and the difference is the answer. So an upside-down
        market always gets exactly the opposite position.
        """
        both = self.read(torch.cat([moves, mirror(moves)]), volume.repeat(2, 1, 1), time.repeat(2, 1))
        up, down = both.chunk(2)
        return torch.tanh(up[..., :3] - down[..., :3]), (up[..., 3:] + down[..., 3:]) / 2


def _windows(arrays, starts, length):
    at = torch.as_tensor(starts)[:, None] + torch.arange(length)
    return [a[at] for a in arrays]


def train(m, seed=0, watch=None, **changes):
    """A network that has learned from every day of m. watch(step, network) is called now and then."""
    s = {**SMALL, **changes}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    moves, volume, time, usual = inputs(m)
    after = np.concatenate([m["open"][:, 1:], m["close"][:, -1:]], 1)
    gain = np.where(m["can"], after - m["open"], 0).reshape(-1, 3) / np.vstack([usual[:1], usual[:-1]])
    size = np.log(np.abs(moves[:, :, 3]) + 0.1)
    data = [torch.as_tensor(np.asarray(a, np.float32)) for a in (moves, volume)] + [torch.as_tensor(time)]
    goal = [torch.as_tensor(a.astype(np.float32)) for a in (gain, size)]
    net = Network(**s)
    average = copy.deepcopy(net)
    best = torch.optim.AdamW(net.parameters(), s["rate"], weight_decay=s["decay"])
    plan = torch.optim.lr_scheduler.OneCycleLR(best, s["rate"], s["steps"], pct_start=0.1)
    length = s["days"] * SLOTS + WARM
    last = (len(time) - length) // SLOTS
    for step in range(s["steps"]):
        starts = rng.integers(0, last + 1, s["batch"]) * SLOTS
        x = _windows(data, starts, length)
        x[0] = x[0] + s["noise"] * torch.randn_like(x[0])
        want, expected = net(*x)
        gains, sizes = _windows(goal, starts, length)
        # the answer at the end of one candle is held during the next
        profit = (want[:, WARM - 1:-1] * gains[:, WARM:]).mean(2).unflatten(1, (-1, SLOTS)).sum(2)
        sharpe = profit.mean() / (profit.std() + 1e-6) * 252 ** 0.5
        loss = -sharpe + s["size_goal"] * (expected[:, WARM - 1:-1] - sizes[:, WARM:]).pow(2).mean()
        best.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        with torch.no_grad():  # the average of recent weights is steadier than the latest ones
            keep = min(0.98, step / (step + 10))
            for a, b in zip(average.parameters(), net.parameters()):
                a.lerp_(b, 1 - keep)
        if watch and (step + 1) % 50 == 0:
            watch(step + 1, average)
    return average.eval()


@torch.no_grad()
def decide(nets, m, chunk=20):
    """The wanted position for every candle, [day, candle, index], averaged over the networks. Zero for the first days."""
    moves, volume, time, _ = inputs(m)
    data = [torch.as_tensor(moves), torch.as_tensor(volume), torch.as_tensor(time)]
    days, warm = len(time) // SLOTS, WARM // SLOTS
    out = np.zeros((days * SLOTS + 1, 3))
    length = min(chunk, days - warm) * SLOTS + WARM
    starts = np.minimum(np.arange(0, days - warm, chunk), days - length // SLOTS) * SLOTS
    for part in np.array_split(starts, max(1, len(starts) // 64)):
        x = _windows(data, part, length)
        want = np.mean([net.eval()(*x)[0].numpy() for net in nets], 0)
        for start, w in zip(part, want):
            out[start + WARM:start + length + 1] = w[WARM - 1:]
    return out[:-1].reshape(days, SLOTS, 3)
