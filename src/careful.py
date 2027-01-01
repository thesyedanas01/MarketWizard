"""Round two of learning the real market: the same goals as direction.py, learned slowly and with weight on confident moments.

In round one most networks were stopped before they had seen every day once, because they learned too fast. Changed here:

1. A learning rate 10 times lower, and up to 40 epochs. An epoch is as many moments as there are in the years learned from.
2. After the first epoch, the moments in which the network itself is most confident, long or short, count nine times as
   much. They are judged at the fixed times ahead, not when a signal closes, so small wins cannot hide large losses.
   Which moments these are depends only on what the network sees, never on what came next. So honest answers stay best.
3. All networks of a year learn side by side and stop together, when their common answer knew the confident moments of the
   year in between best. One network alone stops by luck.
4. Levels whose average loss was larger than 1.2 average wins are not allowed.

Three networks, each different from the one before in one thing:
same   the network of round one, 684,111 weights
tiny   sees the same, but may keep only 16 numbers of it
few    sees a tenth of it: the last 8 candles of every size, as the mean of the three indices

python src/careful.py OUT VERSIONS SEEDS UNTIL MARKET...        as in direction.py
"""
import sys
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as wrong

import direction
import timeframes as tf
from crossed import BLOCKS, WARM
from direction import astray, way

VERSIONS = {"same": dict(hidden=192), "tiny": dict(hidden=16), "few": dict(hidden=64)}
SETTINGS = dict(epochs=40, batch=2048, rate=1e-4, decay=0.05, drop=0.3, mirror=0.5, checks=4, patience=6, top=0.1, extra=8.0)
WORST = 1.2
CANDLES = 8


class Few(direction.Candles):
    """The last candles of every size only, and the three indices as one. Few enough numbers to look them up only once."""
    inputs = 5 * CANDLES * len(tf.LAST) + len(tf.LAST) + 10

    @torch.no_grad()
    def __init__(self, m, device):
        super().__init__(m, device)
        self.x = torch.cat(list(self.parts()))
        self.order, self.sign = (x.to(device) for x in self.mirror())

    @classmethod
    def mirror(cls):
        """Upside down, open, high, low and close become minus open, low, high and close. The moves of earlier days turn too.
        Which number to take for each place, and its sign."""
        candle, rest = 5 * torch.arange(CANDLES * len(tf.LAST))[:, None], torch.arange(cls.inputs - 10 - len(tf.LAST), cls.inputs)
        return (torch.cat([(candle + torch.tensor([0, 2, 1, 3, 4])).flatten(), rest]),
                torch.cat([torch.tensor([-1.0, -1, -1, -1, 1]).repeat(len(candle)), torch.ones(len(tf.LAST)), -torch.ones(10)]))

    def parts(self):
        """The rows of all blocks, some thousands at a time."""
        ends = np.cumsum(list(tf.LAST.values()))
        shown = [i for end in ends for i in range(end - CANDLES, end)]
        for k in torch.arange(self.eyes.count, device=self.device).split(8192):
            candles, passed, _, past = self.eyes.at((k - 1).clamp(min=0))
            yield torch.cat([candles[:, shown].unflatten(2, (3, 5)).mean(2).flatten(1) / 3, passed, past.unflatten(1, (10, 3)).mean(2) / 3], 1)

    def at(self, k, both=False):
        x = self.x[k]
        return [x, x[:, self.order] * self.sign][:1 + both], k % BLOCKS


def look(m, device, version):
    return (Few if version == "few" else direction.Candles)(m, device)


def build(inputs, version, drop=0.0):
    return direction.Direction(inputs, **VERSIONS[version], drop=drop)


def importance(answer, top, extra):
    """1 for every moment, and `extra` more where the long or the short score is among the highest of these moments."""
    score = answer.detach().mean(1)
    return 1 + extra * (score > torch.quantile(score.float(), 1 - top, dim=0)).any(1).float()


@torch.no_grad()
def measure(nets, sight, aims, usual, first, last, every, s):
    """The common answer of all networks on these days. First how much closer it was on the direction of clear moves than
    always giving the `usual` share of rises, with confident moments counting more. Then how often the more likely side
    was right, in percent, in all moments and in the confident ones."""
    clear, counts, _ = aims
    blocks, answers = torch.arange(max(WARM, first * BLOCKS), last * BLOCKS, every, device=sight.device), []
    for k in blocks.split(8192):
        (row,), clock = sight.at(k)
        answers.append(torch.stack([net(row, clock)[0] for net in nets]).mean(0))
    answer, y = torch.cat(answers), clear[blocks]
    much, rise = importance(answer, s["top"], s["extra"])[:, None], y[..., 0]
    x, plain = way(answer), counts[blocks] * y.sum(-1)
    hit, weight, sure = ((x > 0) == (rise > 0)).float(), plain * much, plain * (much > 1)
    gain = (wrong(usual.expand_as(x), rise, reduction="none") - wrong(x, rise, reduction="none")) * weight
    return [float(gain.sum() / weight.sum()), float(100 * (hit * plain).sum() / plain.sum()), float(100 * (hit * sure).sum() / sure.sum())]


def learn(sight, aims, fold, version, seeds, **changes):
    """All networks of one year. Returns them as they were when they knew the year in between best, as they were at the
    end, and the curve: epoch, then the three numbers of `measure` for the old years, the year in between, the new year.

    The new year is only written down. It decides nothing here."""
    s, device, (stop, start, end) = {**SETTINGS, **changes}, sight.device, fold
    clear, counts, size = aims
    nets, steppers, dice = [], [], []
    for seed in range(seeds):
        torch.manual_seed(seed)
        nets.append(build(sight.inputs, version, s["drop"]).to(device))
        steppers.append(torch.optim.AdamW(nets[-1].parameters(), s["rate"], weight_decay=s["decay"]))
        dice.append(np.random.default_rng([seed, stop]))
    epoch = max(1, round((stop * BLOCKS - WARM) / s["batch"]))  # steps
    checks = {round(epoch * (i + 1) / s["checks"]) for i in range(s["epochs"] * s["checks"])} - {0}
    past = torch.arange(WARM, stop * BLOCKS, 5, device=device)
    many = (clear[past] * counts[past][..., None]).sum(0)
    usual = (many[:, 0] / many[:, 1]).log()

    def loss(net, k, extra):
        rows, clock = sight.at(k, True)
        total = 0
        for i, (row, y, share) in enumerate(((rows[0], clear[k], 1.0), (rows[1], clear[k].flip(2), s["mirror"]))):
            answer, large = net(row, clock)
            c = (counts[k] * importance(answer, s["top"], extra)[:, None])[..., None]
            total = total + share * ((wrong(answer, y, reduction="none") * c).sum() / (2 * c.sum()) + astray(answer, y, c))
            if not i:  # the size of the move, for every moment alike
                sizes = (((large - size[k]) ** 2) * counts[k]).sum() / counts[k].sum()
        return total / (1 + s["mirror"]) + 0.1 * sizes

    highest, kept, best, curve = -np.inf, None, 0, []
    for step in range(1, s["epochs"] * epoch + 1):
        for net, stepper, rng in zip(nets, steppers, dice):
            for group in stepper.param_groups:
                group["lr"] = s["rate"] * min(1, step / epoch)
            stepper.zero_grad()
            loss(net, torch.as_tensor(rng.integers(WARM, stop * BLOCKS, s["batch"]), device=device), s["extra"] if step > epoch else 0.0).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            stepper.step()
        if step not in checks:
            continue
        for net in nets:
            net.eval()
        old, between = measure(nets, sight, aims, usual, 0, stop, 25, s), measure(nets, sight, aims, usual, stop, start, 5, s)
        curve.append([step / epoch, old, between, measure(nets, sight, aims, usual, start, end, 5, s) if end > start else None])
        for net in nets:
            net.train()
        now = np.mean([x[2][0] for x in curve[-3:]])  # one check alone is noisy
        if now > highest or kept is None:
            highest, best, kept = now, step / epoch, [deepcopy(net.state_dict()) for net in nets]
        elif step / epoch >= best + s["patience"]:
            break
    lasts = [deepcopy(net).eval() for net in nets]
    for net, state in zip(nets, kept):
        net.load_state_dict(state)
        net.eval()
    return nets, lasts, dict(steps=[round(best * epoch)], epochs=best, until=step / epoch, curve=curve)


if __name__ == "__main__":
    out, versions, seeds, until, *names = sys.argv[1:]
    direction.run(out, int(seeds), names, versions.split(","), None, float(until), WORST, look=look, teach=learn)
