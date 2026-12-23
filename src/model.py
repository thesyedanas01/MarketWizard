"""Market encoder: a small causal transformer over 1-minute bars of NQ, ES and YM.

Each block attends along time within an index (past only), then across the three indices at the
same minute, and every layer is conditioned on where the minute sits in the quarterly cycles.
Ideas credited in PLAN.md section 5. Written from scratch.
"""
import torch
import torch.nn.functional as F
from torch import nn


def rotate(x):
    """Rotary position encoding along the second-to-last axis."""
    steps, width = x.shape[-2:]
    speed = 10000 ** (-torch.arange(0, width, 2, device=x.device) / width)
    angle = torch.arange(steps, device=x.device)[:, None] * speed
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.heads, self.causal = heads, causal

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (y.view(batch, steps, self.heads, -1).transpose(1, 2) for y in self.qkv(x).chunk(3, -1))
        if self.causal:
            q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out(y.transpose(1, 2).reshape(batch, steps, width))


class Block(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.time, self.across = Attention(width, heads, True), Attention(width, heads, False)
        self.feed = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))
        self.norms = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(3))
        self.phase = nn.Linear(width, 9 * width)
        nn.init.zeros_(self.phase.weight)
        nn.init.zeros_(self.phase.bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x, phase):
        batch, indices, steps, width = x.shape
        shift = self.phase(phase)[:, None].chunk(9, -1)

        def ready(i):
            return self.norms[i](x) * (1 + shift[3 * i]) + shift[3 * i + 1]

        y = self.time(ready(0).reshape(batch * indices, steps, width)).view(x.shape)
        x = x + self.drop(y) * (1 + shift[2])
        y = self.across(ready(1).transpose(1, 2).reshape(batch * steps, indices, width))
        x = x + self.drop(y.view(batch, steps, indices, width).transpose(1, 2)) * (1 + shift[5])
        return x + self.drop(self.feed(ready(2))) * (1 + shift[8])


class Encoder(nn.Module):
    """bars [batch, index, minute, inputs], phase [batch, minute, inputs] -> outcome scores.

    Output: [batch, index, minute, side (long, short), target (1R, 2R, 3R), (neither, target, stop)].
    """

    def __init__(self, bar_inputs, phase_inputs, width=64, layers=3, heads=4, drop=0.1):
        super().__init__()
        self.bars, self.which = nn.Linear(bar_inputs, width), nn.Parameter(torch.zeros(3, 1, width))
        self.phase = nn.Sequential(nn.Linear(phase_inputs, width), nn.SiLU())
        self.blocks = nn.ModuleList(Block(width, heads, drop) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, 18)

    def encode(self, bars, phase):
        x, phase = self.bars(bars) + self.which, self.phase(phase)
        for block in self.blocks:
            x = block(x, phase)
        return self.norm(x)

    def forward(self, bars, phase):
        x = self.encode(bars, phase)
        return self.head(x).view(*x.shape[:3], 2, 3, 3)
