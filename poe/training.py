"""Simulated instances, labels and loss for the training of the networks (Section 3.3 of the paper)."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import simulated_returns
from .search import GAIN, features, settle

TH = 2e-4 * GAIN  # a flip is useful if its gain is larger than 2e-4, the accuracy of the batched solver


def batch_instances(rng, I, N, n, r1, dev="cpu"):
    """I simulated ratio instances of the same size, all with r = 1 (r1) or all with r < 1. For r = 1 the last output asks the
    solver for the constraint gamma'u >= 0."""
    Zs, G, th, rr = [], [], [], []
    for _ in range(I):
        Xi = simulated_returns(rng, N, n)
        g = Xi.mean(0)
        r = 1.0 if r1 else float(np.exp(rng.uniform(math.log(0.005), math.log(0.7))))
        s = 1 / Xi.std()
        z = [Xi - r / (1 + r) * g] + ([] if r1 else [Xi + r / (1 - r) * g])
        theta = 0.01 * float(np.exp(rng.uniform(-0.7, 0.7)))
        Zs.append(np.stack(z) * s)
        G.append(g * s)
        th.append(theta * s)
        rr.append(r)
    t = lambda v: torch.tensor(np.array(v), dtype=torch.float32, device=dev)
    pos = torch.ones(I, dtype=torch.bool, device=dev) if r1 else None
    return t(Zs), t(G), t(th), torch.full((I, N), 1.0 / N, device=dev), t(rr), pos


@torch.no_grad()
def all_flips(Z, gam, th, p, pos, S, u, al, iters):
    """settles the N flips of one set per instance -> values, solutions, multipliers and sets [I,N,...], and the value of the set
    itself, solved again with the same effort"""
    I, N = S.shape
    eye = torch.eye(N, dtype=torch.bool, device=S.device)
    T = S[:, None] ^ torch.cat([eye, torch.zeros(1, N, dtype=torch.bool, device=S.device)])[None]
    u0, a0 = u[:, None].expand(I, N + 1, -1).clone(), al[:, None].expand(I, N + 1, -1, -1).clone()
    v = settle(Z, gam, th, p, T, u0, a0, pos, iters=iters, rounds=2, tol=3e-4)
    return [x[:, :N] for x in v] + [torch.minimum(v[0][:, N], v[0].new_full((I,), 9.0))]


def loss_terms(o, g, c):
    """the two terms of the loss for scores o, gains g and candidates c [B,N]: usefulness (weighted cross-entropy, averaged over the
    candidates of the batch) and ranking (averaged over the states of the batch that have a useful flip)"""
    useful = (g > TH).float()
    weight = torch.tensor(3.0, device=o.device)
    l1 = F.binary_cross_entropy_with_logits(o, useful, reduction="none", pos_weight=weight)
    l1 = (l1 * c).sum() / c.sum().clamp_min(1)
    has, l2 = g.max(1).values > TH, o.new_zeros(())
    if has.any():
        share = g / g.sum(1, keepdim=True).clamp_min(1e-9)
        l2 = -(share * F.log_softmax(o.masked_fill(~c, -1e9), 1).clamp_min(-50)).sum(1)[has].mean()
    return l1, l2


@torch.no_grad()
def walk(rng, I, N, n, r1, steps, choose, iters=600, dev="cpu"):
    """states met by a search on I simulated instances. choose(X, C, g, cand) -> flip of each instance. Each state is yielded as
    (X, C, gains, candidates, valid, state of the solver); if no flip is useful, four random candidates are flipped."""
    Z, gam, th, p, r, pos = data = batch_instances(rng, I, N, n, r1, dev)
    S = torch.rand(I, N, device=dev) < 0.15 + 0.35 * torch.rand(I, 1, device=dev)
    c = [v[:, 0] for v in settle(Z, gam, th, p, S[:, None], pos=pos, iters=iters, rounds=3, tol=3e-4)]
    for _ in range(steps):
        val, u, al, S = c
        X, C, cand, S = features(Z, th, p, r, val, u, al)
        v2, u2, a2, S2, v0 = all_flips(Z, gam, th, p, pos, S, u, al, iters)
        g = ((torch.minimum(val, v0)[:, None] - v2) * cand).clamp_min(0) * GAIN
        valid = (u.norm(dim=-1) > 1e-6) & (val < 0.999)
        yield X, C, g, cand, valid, (data, torch.minimum(val, v0), u, al, S)
        k, ar = choose(X, C, g, cand), torch.arange(I, device=dev)
        stuck = g.max(1).values < TH
        nx = [v2[ar, k], u2[ar, k], a2[ar, k], S2[ar, k]]
        K = (torch.rand(I, N, device=dev) * cand).topk(4, 1).indices
        Sk = S.clone()
        Sk.scatter_(1, K, ~S.gather(1, K))
        kick = settle(
            Z, gam, th, p, Sk[:, None], u[:, None].clone(), al[:, None].clone(), pos, iters=iters, rounds=2, tol=3e-4
        )
        pick = lambda x, y: torch.where(stuck.view(-1, *[1] * (x.dim() - 1)), y, x)
        c = [pick(x, y[:, 0]) for x, y in zip(nx, kick)]
