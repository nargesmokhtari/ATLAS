from dataclasses import dataclass
from math import comb
from itertools import combinations_with_replacement
import torch
from torch import nn
import torch.nn.functional as F
from memory.omega import Memory


@dataclass(frozen=True)
class Config:
    dim: int = 64
    heads: int = 4
    layers: int = 2
    key: int = 4
    degree: int = 2
    expansion: int = 4
    window: int = 4  
    chunk: int = 16  
    ns: int = 5
    eta_max: float = 0.02
    dropout: float = 0.1

    @property
    def width(self):
        return comb(self.key + self.degree, self.degree) if self.degree else self.key


class Polynomial(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.degree = cfg.degree
        for p in range(2, self.degree + 1):
            ids = list(combinations_with_replacement(range(cfg.key), p))
            self.register_buffer(f"idx{p}", torch.tensor(ids))

    def forward(self, x):
        if not self.degree:
            return x
        parts = [torch.ones_like(x[..., :1]), x]
        for p in range(2, self.degree + 1):
            parts.append(x[..., getattr(self, f"idx{p}")].prod(-1))
        return torch.cat(parts, dim=-1)


class Gates(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.linear = nn.Linear(cfg.dim, cfg.heads * (3 + cfg.window))
        with torch.no_grad():
            self.linear.weight.mul_(0.2)
            bias = self.linear.bias.view(cfg.heads, -1)
            bias.zero_()
            bias[:, :3] = torch.tensor([4.6, 1.4, -1.0])

    def forward(self, x):
        c = self.cfg
        gates = self.linear(x).view(*x.shape[:2], c.heads, -1).transpose(1, 2).sigmoid()
        alpha, theta, eta, gamma = gates.split([1, 1, 1, c.window], -1)
        return torch.cat([alpha, theta, eta * c.eta_max, gamma], -1)


class Mixer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        channels = cfg.heads * (2 * cfg.key + cfg.width)
        self.features = Polynomial(cfg)
        self.qkv = nn.Linear(cfg.dim, channels, bias=False)
        self.conv = nn.Conv1d(channels, channels, 4, groups=channels)
        self.gates = Gates(cfg)
        self.memory = Memory(cfg)
        self.norm = nn.LayerNorm(cfg.width)
        self.project = nn.Linear(cfg.heads * cfg.width, cfg.dim, bias=False)

    def forward(self, x, cache):
        c = self.cfg
        state, history = cache if cache is not None else (None, None)
        z = self.qkv(x).transpose(1, 2)
        padded = F.pad(z, (3, 0)) if history is None else torch.cat([history, z], 2)
        z = self.conv(padded).transpose(1, 2)
        z = z.reshape(*x.shape[:2], c.heads, -1).transpose(1, 2)
        q, k, v = z.split([c.key, c.key, c.width], -1)
        q = self.features(F.normalize(q, dim=-1, eps=1e-6))
        k = self.features(F.normalize(k, dim=-1, eps=1e-6))
        y, state = self.memory(q, k, v, self.gates(x), state)
        y = self.project(self.norm(y).transpose(1, 2).flatten(2))
        return y, (state, padded[:, :, -3:].clone())


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mixer = Mixer(cfg)
        self.pre = nn.LayerNorm(cfg.dim)
        self.post = nn.LayerNorm(cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.ff = nn.Sequential(
            nn.Linear(cfg.dim, 4 * cfg.dim), nn.GELU(), nn.Linear(4 * cfg.dim, cfg.dim)
        )

    def forward(self, x, cache):
        y, cache = self.mixer(self.pre(x), cache)
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.post(x))), cache


class ATLAS(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        if min(cfg.window, cfg.chunk, cfg.key, cfg.heads, cfg.layers, cfg.ns) < 1 or cfg.degree < 0:
            raise ValueError(" model dimensions, degree and window settings")
        self.embed = nn.Embedding(vocab, cfg.dim)
        nn.init.normal_(self.embed.weight, std=0.03)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, vocab, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids, state=None):
        x = self.embed(ids)
        states = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if state is None else state[i])
            states.append(cache)
        return self.head(self.norm(x)), states
