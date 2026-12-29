"""Neural Set Search (Algorithm 2 of the paper, Steps 1 to 3) and the network FlipFormer (Section 3.2).

Local search over the set S of data points that are given up, guided by a network that sees only the data points
(margins, multipliers, angles), never the decision variables. One set of weights serves every n and N.
The complete algorithm, with the final checks of Step 4, is in poe/nss.py."""

import math
import time
import numpy as np
import torch
import torch.nn as nn
from .batch import solve_sets

GAIN = 50.0  # scale of the labels


# ---------------------------------------------------------------- network
class FlipFormer(nn.Module):
    """[*,N,F] point features and [*,N,N,E] pair features -> one score per data point (value of flipping it)."""

    def __init__(self, dim=96, heads=4, layers=4, F=12, E=3, pairs=True):
        super().__init__()
        self.cfg = dict(dim=dim, heads=heads, layers=layers, F=F, E=E, pairs=pairs)
        self.h, self.pairs = heads, pairs
        self.inp = nn.Sequential(nn.Linear(F, dim), nn.GELU(), nn.Linear(dim, dim))
        self.q = nn.ModuleList(nn.Linear(dim, 3 * dim) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.b = nn.ModuleList(nn.Sequential(nn.Linear(E, 16), nn.GELU(), nn.Linear(16, heads)) for _ in range(layers))
        self.n1 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.m = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)) for _ in range(layers)
        )
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, X, C):
        x = self.inp(X)
        B, N, d = x.shape
        for q, o, b, n1, n2, m in zip(self.q, self.o, self.b, self.n1, self.n2, self.m):
            Q, K, V = q(n1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            A = Q @ K.transpose(-1, -2) / math.sqrt(d // self.h)
            if self.pairs:
                A = A + b(C).permute(0, 3, 1, 2)
            x = x + o((A.softmax(-1) @ V).transpose(1, 2).reshape(B, N, d))
            x = x + m(n2(x))
        return self.out(x)[..., 0]


# ---------------------------------------------------------------- states
def objective(Z, theta, p, u):
    """Phi(u), margins t: Z [I,J,N,n], u [I,B,n]"""
    I, J, N, n = Z.shape
    t = (u @ Z.reshape(I, J * N, n).transpose(1, 2)).reshape(I, u.shape[1], J, N)
    t, j = t.min(-2)
    val = theta[:, None] * u.norm(dim=-1) + (p[:, None, :] * (1 - t).clamp(0.0, 1.0)).sum(-1)
    return val, t, j


def settle(Z, gam, theta, p, S, u=None, a=None, pos=None, iters=600, rounds=3, tol=1e-4, free=False):
    """Alternating step from the sets S [I,B,N] (True = given up): solve, give up exactly the points of loss > 1, repeat.
    Returns the best (val, u, a, S) met."""
    best = None
    for k in range(rounds):
        u, a, _, _ = solve_sets(
            Z, gam, theta, p, (~S).to(Z.dtype), iters=iters, u0=u, a0=a, pos=pos, tol=tol, free=free
        )
        val, t, _ = objective(Z, theta, p, u)
        S2 = t < 0
        if best is None:
            best = [val, u, a, S2]
        else:
            m = val < best[0]
            best = [
                torch.where(m, val, best[0]),
                torch.where(m[..., None], u, best[1]),
                torch.where(m[..., None, None], a, best[2]),
                torch.where(m[..., None], S2, best[3]),
            ]
        if bool((S2 == S).all()):
            break
        S = S2
    return best


def features(Z, theta, p, r, val, u, a, free=False):
    """state (one decision per instance: u [I,n], a [I,J,N]) -> point features, pair features, candidates"""
    I, J, N, n = Z.shape
    _, t, j = objective(Z, theta, p, u[:, None])
    t, j = t[:, 0], j[:, 0]
    S = t < 0
    al = a.sum(1) / p
    Zc = torch.gather(Z, 1, j[:, None, :, None].expand(I, 1, N, n))[:, 0]
    nr = Zc.norm(dim=-1).clamp_min(1e-12)
    C1 = (Zc @ Zc.transpose(1, 2)) / (nr[..., None] * nr[:, None])
    sup = torch.ones_like(u) if free else (u > 1e-5 * u.amax(-1, keepdim=True)).to(Z.dtype)
    Zs = Zc * sup[:, None]
    ns = Zs.norm(dim=-1).clamp_min(1e-12)
    C2 = (Zs @ Zs.transpose(1, 2)) / (ns[..., None] * ns[:, None])
    cand = S | (al > 1e-4)
    f = S.to(Z.dtype)
    rel = nr / nr.mean(-1, keepdim=True)
    pull = (C2 * (al * ns / ns.mean(-1, keepdim=True))[:, None]).sum(-1) / N * 10
    con = lambda v: v[:, None].expand(I, N)
    rank = t.argsort(-1).argsort(-1).to(Z.dtype) / N
    X = torch.stack(
        [
            t.clamp(-6, 6),
            t.abs().clamp_max(1.0),
            (1 - t).clamp(0, 6),
            al,
            f,
            cand.to(Z.dtype),
            rel,
            rank,
            pull,
            con(f.mean(-1)) * 4,
            con(r.log() / 3),
            con(torch.full_like(r, math.log(N / 50.0))),
        ],
        -1,
    )
    return X, torch.stack([C1, C2, C2 * C2], -1), cand, S


def flip(S, k):
    """S [N] bool, k [B] -> B sets with one flip each"""
    B = len(k)
    T = S[None].expand(B, -1).clone()
    T[torch.arange(B), k] = ~T[torch.arange(B), k]
    return T


def to_torch(inst, dtype=torch.float32, device="cpu"):
    s = 1.0 / np.std(inst.Xi)
    Zs = [z * s for z in inst.Zs()]
    T = lambda v: torch.tensor(np.asarray(v), dtype=dtype, device=device)
    pos = torch.tensor([True], device=device) if inst.r >= 1 else None
    return (
        T(np.stack(Zs))[None],
        T(inst.gamma * s)[None],
        T([inst.theta * s]),
        T(inst.p)[None],
        T([inst.r]),
        pos,
    )


def V_fail(x, Zs, p, theta):
    """exact worst-case probability of failure of the decision x (one sort), and its multiplier"""
    d = np.maximum(np.min([Z @ x for Z in Zs], axis=0), 0.0) / max(np.linalg.norm(x), 1e-300)
    o = np.argsort(d)
    c = np.cumsum(p[o] * d[o])
    j = int(np.searchsorted(c, theta, side="right"))
    return (
        (1.0, 0.0)
        if j == len(d)
        else (float(p[o][:j].sum() + (theta - (c[j - 1] if j else 0.0)) / d[o][j]), 1.0 / d[o][j])
    )


def admissible(inst):
    """a simple decision of X, used if no better one is known: the starting decision if it belongs to X, otherwise the best single
    component (classification: the first axis if the starting classifier is zero)"""
    x = np.asarray(inst.start(), float) if hasattr(inst, "start") else np.full(inst.n, 1.0 / inst.n)
    if getattr(inst, "free", False):
        return x if np.linalg.norm(x) > 1e-12 else np.eye(inst.n)[0]
    return x if inst.r < 1 or inst.gamma @ x >= 0 else np.eye(inst.n)[int(np.argmax(inst.gamma))]


# ---------------------------------------------------------------- the search (one instance)
@torch.no_grad()
def set_search(
    inst,
    score,
    budget=200,
    top=8,
    seed=0,
    x0=None,
    kick=4,
    iters=1200,
    trace=None,
    tol=1e-4,
    ref=True,
    scan=False,
    blocks=4,
    S0=None,
    ks=None,
    times=None,
):
    """score(X, C, cand, S, t) -> [N] (larger = tried first).  budget: number of sets S whose subproblem is solved.
    Returns the best decision found and the number of sets solved. trace: list that receives (sets solved, value).
    times: list that receives the seconds since the first set, for each entry of trace.
    """
    Z, gam, th, p, r, pos = to_torch(inst)
    N = inst.N
    free = getattr(inst, "free", False)
    rng = np.random.default_rng(seed)
    cnt = [0]
    st = lambda S, u=None, a=None: (
        cnt.__setitem__(0, cnt[0] + S.shape[1]),
        settle(Z, gam, th, p, S, u, a, pos, iters=iters, rounds=3, free=free),
    )[1]
    x0 = np.full(inst.n, 1.0 / inst.n) if x0 is None else x0
    m = np.min([z @ x0 for z in inst.Zs()], axis=0)
    S = np.zeros(N, bool)
    S[np.argsort(m)[: int(0.35 * N)]] = True
    S = S if S0 is None else np.asarray(S0, bool)  # S0: a given starting set (diversification check)
    cur = [v[0, 0] for v in st(torch.tensor(S)[None, None])]
    safe = admissible(inst)  # returned if every set gives u = 0
    if (
        float(cur[0]) >= 1 - 1e-5
    ):  # the start has collapsed (u = 0, value 1).  For every decision x, the set S(x) of its
        Zn = inst.Zs()
        I = np.eye(
            inst.n
        )  # failures satisfies phi(S(x)) <= V(x): take the best of a few cheap decisions (one sort each)
        C = (
            [x0]
            + list(I)
            + (list(-I) + list(rng.normal(size=(64, inst.n))) if free else list(rng.dirichlet(np.ones(inst.n), 64)))
        )
        C = [c for c in C if np.linalg.norm(c) > 1e-12 and (pos is None or inst.gamma @ c >= 0)]
        C = C if C else [safe]  # C is empty only if no decision is admissible
        V = [V_fail(c, Zn, inst.p, inst.theta) for c in C]
        b = int(np.argmin([v[0] for v in V]))
        safe = C[b]
        if V[b][0] < 1:
            xb = C[b]
            u0 = torch.tensor(V[b][1] * xb / np.linalg.norm(xb) * np.std(inst.Xi), dtype=Z.dtype)[
                None, None
            ]  # the point of the ray of x with Phi = V(x), in the units of the solver
            cur = [v[0, 0] for v in st(torch.tensor(np.min([z @ xb for z in Zn], axis=0) <= 0)[None, None], u0)]
    best = cur
    clock = time.perf_counter()

    def note():
        if trace is not None:
            trace.append((cnt[0], float(best[0])))
        if times is not None:
            times.append(time.perf_counter() - clock)

    note()
    while cnt[0] < budget:
        val, u, a, S = cur
        X, C, cand, S = features(Z, th, p, r, val, u[None], a[None], free)
        S = S[0]
        s = score(X, C, cand[0], S, X[0, :, 0]).masked_fill(~cand[0], -1e9)
        o = s.argsort(descending=True)[: int(cand.sum())]
        if len(o) == 0:  # no candidate: by Proposition 1, no flip can improve the value
            break
        left = budget - cnt[0]
        if ks is not None:  # the blocks of the k best ranked flips, for k in ks
            T = torch.cat([(S.clone().scatter_(0, o[:k], ~S[o[:k]]))[None] for k in ks if k <= len(o)][:left])
        elif blocks:  # half single flips, half blocks: the 2, 4, 8, ... best ranked flips at once
            sg = o[: max(1, min(top - blocks, left))]
            T = [flip(S, sg)]
            for b in range(1, blocks + 1):
                if 2**b <= len(o) // 2 and sum(len(t) for t in T) < left:
                    Tb = S.clone()
                    Tb[o[: 2**b]] = ~Tb[o[: 2**b]]
                    T.append(Tb[None])
            T = torch.cat(T)
        else:
            T = flip(S, o[: min(top, left)])
        k = range(len(T))
        T = torch.cat([T, S[None]]) if ref else T
        B = len(T)  # S itself is solved again with the same effort (not counted twice)
        new = st(T[None], u[None, None].expand(1, B, -1).clone(), a[None, None].expand(1, B, -1, -1).clone())
        if ref:
            cnt[0] -= 1
            val = min(float(val), float(new[0][0, -1]))
            if float(new[0][0, -1]) < float(best[0]):
                best = [v[0, -1] for v in new]
        i = int(new[0][0, : len(k)].argmin())
        if float(new[0][0, i]) < float(val) - tol:
            cur = [v[0, i] for v in new]
        else:  # no improvement among the first `top`: leave the local optimum
            val, u, a, S = best
            X, C, cand, S = features(Z, th, p, r, val, u[None], a[None], free)
            S = S[0].clone()
            c = torch.nonzero(cand[0])[:, 0].numpy()
            if len(c) == 0:  # the best set has no candidate
                break
            k = rng.choice(c, min(kick, len(c)), replace=False)
            S[k] = ~S[k]
            cur = [v[0, 0] for v in st(S[None, None], u[None, None].clone(), a[None, None].clone())]
        if float(cur[0]) < float(best[0]) - 1e-7:
            best = cur
        note()
    gap, scans = None, 0
    if scan:  # complete scan of the single flips, with dual bounds
        while True:
            val, u, a, S = best
            X, C, cand, S = features(Z, th, p, r, val, u[None], a[None], free)
            S = S[0]
            k = torch.nonzero(cand[0])[:, 0]  # the other flips are excluded by their zero multiplier
            if len(k) == 0:
                gap = 0.0
                break
            T = flip(S, k)
            B = len(k)
            cnt[0] += B
            scans += 1
            U, A, _, lo = solve_sets(
                Z,
                gam,
                th,
                p,
                (~T)[None].to(Z.dtype),
                iters=3000,
                u0=u[None, None].expand(1, B, -1).clone(),
                a0=a[None, None].expand(1, B, -1, -1).clone(),
                pos=pos,
                tol=1e-4,
                free=free,
            )
            v = objective(Z, th, p, U)[0][0]
            i = int(v.argmin())
            if float(v[i]) < float(val) - tol:
                best = [
                    w[0, 0]
                    for w in settle(
                        Z,
                        gam,
                        th,
                        p,
                        T[i][None, None],
                        U[:, i : i + 1],
                        A[:, i : i + 1],
                        pos,
                        iters=iters,
                        rounds=4,
                        free=free,
                    )
                ]
                note()
            else:
                gap = max(0.0, float(val) - float(lo.min()))
                break  # no single flip improves the value by more than gap
    x = best[1].double().numpy()
    if not free:
        x = np.maximum(x, 0)
        x = x / x.sum() if x.sum() > 0 else safe
    elif np.abs(x).sum() <= 1e-12:
        x = safe
    return (x, cnt[0], gap, scans, best[3].numpy()) if scan else (x, cnt[0])


def rule_near(X, C, cand, S, t):
    return -t.abs()


def rule_random(rng):
    return lambda X, C, cand, S, t: torch.tensor(rng.random(len(t)), dtype=X.dtype)


def rule_net(net):
    return lambda X, C, cand, S, t: net(X, C)[0]
