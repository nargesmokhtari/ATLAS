from typing import NamedTuple
from math import sqrt, pi
import torch
from torch import nn
import torch.nn.functional as F


def read(weights, z):
    down, up = weights
    return z + F.gelu(z @ up.mT) @ down.mT


def omega(weights, keys, values, gamma):
    down, up = weights
    a = keys @ up.mT
    h = F.gelu(a)
    error = keys + h @ down.mT - values
    gelu_prime = 0.5 * (1 + torch.erf(a / sqrt(2))) + a * torch.exp(-0.5 * a.square()) / sqrt(
        2 * pi
    )
    dh = ((2 * error) @ down) * gelu_prime

    def windows(x):
        return x.unfold(2, gamma.size(-1), 1).transpose(-1, -2)

    def weighted_outer(left, right):
        return (windows(left) * gamma.unsqueeze(-1)).mT @ windows(right)

    return weighted_outer(2 * error, h), weighted_outer(dh, keys)


def newton_schulz(x, steps=5):
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ x
    return x.mT if tall else x


def scan(gate, increments, start):
    a = gate.unsqueeze(-1)
    u = increments
    first = a[:, :, :1] * start.unsqueeze(2) + u[:, :, :1]
    u = torch.cat((first, u[:, :, 1:]), dim=2)
    shift = 1
    while shift < u.size(2):
        u = torch.cat((u[:, :, :shift], u[:, :, shift:] + a[:, :, shift:] * u[:, :, :-shift]), 2)
        a = torch.cat((a[:, :, :shift], a[:, :, shift:] * a[:, :, :-shift]), 2)
        shift *= 2
    return u


class State(NamedTuple):
    weights: tuple
    momentum: tuple
    reference: tuple  
    keys: torch.Tensor
    values: torch.Tensor
    seen: int


class Memory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, hidden = cfg.width, cfg.expansion * cfg.width
        self.initial = nn.ParameterList(
            [
                nn.Parameter(torch.empty(cfg.heads, out, inp).uniform_(-(inp**-0.5), inp**-0.5))
                for out, inp in [(d, hidden), (hidden, d)]
            ]
        )

    def reset(self, batch):
        w = tuple(p.unsqueeze(0).expand(batch, -1, -1, -1).clone() for p in self.initial)
        history = w[0].new_zeros(batch, self.cfg.heads, self.cfg.window - 1, self.cfg.width)
        return State(w, tuple(torch.zeros_like(p) for p in w), w, history, history, 0)

    def forward(self, q, k, v, gates, state=None):
        cfg = self.cfg
        state = self.reset(q.size(0)) if state is None else state
        outputs = []
        start = 0
        while start < q.size(2):
            end = min(start + cfg.chunk - state.seen % cfg.chunk, q.size(2))
            length = end - start
            keys = torch.cat((state.keys, k[:, :, start:end]), 2)
            values = torch.cat((state.values, v[:, :, start:end]), 2)
            alpha, theta, eta, gamma = gates[:, :, start:end].split([1, 1, 1, cfg.window], -1)
            if state.seen < cfg.window - 1:
                positions = state.seen + torch.arange(length, device=k.device)
                ages = torch.arange(cfg.window - 1, -1, -1, device=k.device)
                gamma = gamma * (positions[:, None] >= ages)

            # ICML Eqs. 8–9. Apply eta after orthogonalizing the velocity.
            gradients = omega(state.reference, keys, values, gamma)
            weights, momentum = [], []
            for w, s, g in zip(state.weights, state.momentum, gradients):
                velocity = scan(theta, g, s)
                delta = -eta.unsqueeze(-1) * newton_schulz(velocity, cfg.ns)
                weights.append(scan(alpha, delta, w))
                momentum.append(velocity[:, :, -1].clone())

            outputs.append(read(weights, q[:, :, start:end].unsqueeze(-2)).squeeze(-2))
            last = tuple(w[:, :, -1].clone() for w in weights)
            seen = state.seen + length
            ref = last if seen % cfg.chunk == 0 else state.reference
            state = State(
                last,
                tuple(momentum),
                ref,
                keys[:, :, length:].clone(),
                values[:, :, length:].clone(),
                seen,
            )
            start = end
        return torch.cat(outputs, 2), state
