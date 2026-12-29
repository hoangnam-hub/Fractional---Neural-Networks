"""Numerical checks of the statements of Sections 2 and 3 on small random instances (an interior-point solver and the enumeration
of all the sets S are the reference). Proposition 5 is tested by check_ranking_loss.py.      python checks/check_theory.py"""

import itertools
import os
import sys

import cvxpy as cp
import numpy as np
import torch
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.certificate import certify, cone_norm, project
from poe.data import Instance
from poe.dca import phi
from poe.evaluator import certified_value
from poe.nss import load_network, neural_set_search
from poe.search import features, settle, to_torch

rng = np.random.default_rng(3)
worst = {}


def record(name, violation):
    worst[name] = max(worst.get(name, -np.inf), float(violation))


def cone_program(inst, S):
    """phi(S), a solution u and the multipliers alpha"""
    Zs, u, w = inst.Zs(), cp.Variable(inst.n, nonneg=True), cp.Variable(inst.N, nonneg=True)
    keep = np.nonzero(~S)[0]
    cons = [w[keep] >= 1 - Z[keep] @ u for Z in Zs]
    extra = [inst.gamma @ u >= 0] if inst.r >= 1 else []
    P = cp.Problem(cp.Minimize(inst.theta * cp.norm(u, 2) + inst.p[keep] @ w[keep]), cons + extra)
    if len(keep) == 0:
        return 1.0, np.zeros(inst.n), np.zeros((len(Zs), inst.N))
    value = P.solve(solver="CLARABEL")
    alpha = np.zeros((len(Zs), inst.N))
    for j, c in enumerate(cons):
        alpha[j, keep] = c.dual_value
    return value + inst.p[S].sum(), u.value, alpha


def one_shot(inst, S, V):
    """optimal value of R3-Q when the binary variables are fixed to the set S; V is the failure value of a known decision"""
    u, w, q = cp.Variable(inst.n, nonneg=True), cp.Variable(inst.N, nonneg=True), cp.Variable()
    gamma = inst.gamma if inst.r >= 1 else None
    cons = [cp.norm(u, 2) <= q, q <= V / inst.theta, w <= 1 - S] + ([inst.gamma @ u >= 0] if inst.r >= 1 else [])
    for Z in inst.Zs():
        M = 1 + V / inst.theta * np.array([cone_norm(-z, gamma)[0][0] for z in Z])
        cons.append(w + M * S >= 1 - Z @ u)
    if inst.p[S].sum() > V + 1e-12:
        return np.inf
    P = cp.Problem(cp.Minimize(inst.theta * q + inst.p @ w), cons)
    v = P.solve(solver="CLARABEL")
    return v + inst.p[S].sum() if P.status in ("optimal", "optimal_inaccurate") else np.inf


for rep in range(12):
    N, n, r = int(rng.integers(6, 9)), int(rng.integers(3, 12)), (1.0, 0.3)[rep % 2]
    inst = Instance(rng.normal(0.3, 1.0, (N, n)), r, float(rng.choice([0.05, 0.1, 0.2])), name="random")
    if r == 1 and (inst.gamma < 0).all():
        continue
    sets = [np.array(b, bool) for b in itertools.product([0, 1], repeat=N)]
    R = {tuple(S): cone_program(inst, S) for S in sets}
    best = min(R, key=lambda b: R[b][0])
    value, u, _ = R[best]
    if u.sum() > 1e-9:  # Theorem 1: the best set gives a decision with the value 1 - min phi, and no decision is better
        record("Theorem 1, optimal decision", abs(1 - certified_value(u / u.sum(), inst) - value))
        record("Lemma 2, Phi at the optimal point", abs(phi(u, inst.Zs(), inst.theta, inst.p) - value))
    if rep < 6 and value < 1 - 1e-6:  # Theorem 3: all the values of the binary variables, with the constants of a random decision
        starts = [x for x in rng.dirichlet(np.ones(inst.n), 50) if r < 1 or inst.gamma @ x >= 0]
        V = min([1 - certified_value(x, inst) for x in starts] + [1.0])
        record("Theorem 3, optimal value of R3-Q", abs(min(one_shot(inst, S, V) for S in sets) - value))
    for _ in range(300):
        x = rng.dirichlet(np.full(n, 0.5))
        V = 1 - certified_value(x, inst)
        record("Theorem 1, random decisions", value - V)
        if r < 1 or inst.gamma @ x >= 0:  # Proposition 3
            failures = np.min([Z @ x for Z in inst.Zs()], axis=0) <= 0
            record("Proposition 3, set of the failures", R[tuple(failures)][0] - V)
    gamma = inst.gamma if r == 1 else None
    for S in sets[::3]:
        v, _, alpha = R[tuple(S)]
        force = sum(alpha[j] @ Z for j, Z in enumerate(inst.Zs()))
        d = cone_norm(force, gamma)[0][0]
        record("Theorem 2, dual constraint", d - inst.theta)
        record("Theorem 2, dual value", abs(alpha.sum() + inst.p[S].sum() - v))
        noisy = np.maximum(alpha * rng.uniform(0.5, 2.0, alpha.shape), 0) * ~S  # Proposition 1: any multiplier
        noisy *= np.minimum(1.0, inst.p / np.maximum(noisy.sum(0), 1e-300))
        for k in [None] + list(np.nonzero(~S)[0]):
            a, T = noisy.copy(), S.copy()
            if k is not None:
                a[:, k], T[k] = 0, True
            f = sum(a[j] @ Z for j, Z in enumerate(inst.Zs()))
            for d in (cone_norm(f, gamma)[0][0], np.linalg.norm(np.maximum(f + rng.random() * (gamma if r == 1 else 0), 0))):
                record(
                    "Proposition 1, lower bounds",
                    inst.p[T].sum() + min(1, inst.theta / max(d, 1e-300)) * a.sum() - R[tuple(T)][0],
                )
        for k in range(N):  # Proposition 2
            T = S.copy()
            T[k] = ~T[k]
            if S[k]:
                record("Proposition 2(ii)", v - inst.p[k] - R[tuple(T)][0])
            elif alpha[:, k].sum() < 1e-8:
                record("Proposition 2(i)", abs(R[tuple(T)][0] - v - inst.p[k]))
    out = neural_set_search(inst, "rule")  # Theorem 4(iii), against the enumeration
    S = certify(inst, out["x"])["S"]
    for k in [None] + list(range(N)):
        T = S.copy()
        if k is not None:
            T[k] = ~T[k]
        record("Theorem 4(iii), flip gap", 1 - out["value"] - out["gap"] - R[tuple(T)][0])
for _ in range(200):  # projection on the cone of r = 1
    n = int(rng.integers(2, 10))
    g, v = rng.normal(0.2, 1, n), rng.normal(size=n)
    if g.max() <= 0:
        continue
    x = cp.Variable(n, nonneg=True)
    cp.Problem(cp.Minimize(cp.sum_squares(x - v)), [g @ x >= 0]).solve(solver="CLARABEL")
    record("projection for r = 1", np.abs(project(v, g) - x.value).max())
net = load_network(
    os.path.join(ROOT, "networks/flipformer.pt")
).double()  # Propositions 4 and 6, with the inputs of a state of the search
for rep in range(20):
    N, n, r = int(rng.integers(20, 40)), int(rng.integers(5, 30)), (1.0, 0.3)[rep % 2]
    inst = Instance(rng.normal(0.3, 1.0, (N, n)), r, 0.05, name="random")
    Z, gam, th, p, rr, pos = to_torch(inst, torch.float64)
    val, u, a, _ = [v[:, 0] for v in settle(Z, gam, th, p, torch.rand(1, 1, N) < 0.3, pos=pos)]
    score = lambda Z, th, u, a: net(*features(Z, th, p, rr, val, u, a)[:2])[0].detach()
    with torch.no_grad():
        ref, o, c = score(Z, th, u, a), torch.randperm(N), torch.randperm(n)
        record("Proposition 4(i), data points reordered", (score(Z[:, :, o], th, u, a[..., o]) - ref[o]).abs().max())
        record("Propositions 4(ii) and 6(ii), components", (score(Z[..., c], th, u[:, c], a) - ref).abs().max())
        record("Proposition 6(i), units", (score(100 * Z, 100 * th, u / 100, a) - ref).abs().max())
print("largest violations (they should be zero up to the accuracy of the solvers):")
for k, v in worst.items():
    print(f"  {k:42s} {max(v, 0):.1e}")

inst = Instance(np.array([[0.0, 1.0], [0.0, -3.0]]), 1.0, 0.01, name="endpoint")
print("example of Section 2.1, r = 1: values of the two assets", [certified_value(np.eye(2)[i], inst) for i in (0, 1)], end=", ")
print("value returned by Neural Set Search", neural_set_search(inst, "rule")["value"])


class Zero:  # decision with margins equal to zero: X is the simplex with two components, b = 0
    free, r, name, theta = False, 0.01, "zero margins", 0.1
    Xi, N, n = np.array([[1.0, 1.0], [0.0, -1.0], [0.0, -1.0]]), 3, 2
    p, gamma, y = np.array([0.8, 0.1, 0.1]), np.zeros(2), np.ones(3)
    Zs = lambda self: [self.Xi]
    start = lambda self: np.array([0.5, 0.5])


inst, x = Zero(), np.array([1.0, 0.0])
c, strict = certify(inst, x), np.zeros(3, bool)
bounds = [cone_program(inst, strict)[0]] + [cone_program(inst, np.eye(3, dtype=bool)[k])[0] for k in range(3)]
print("zero margins, x = (1, 0): value", round(c["value"], 5), "failures", np.nonzero(c["S"])[0] + 1, end=", ")
print("better decision of the same set", c["better"]["u"] / c["better"]["u"].sum(), "value", round(c["better"]["value"], 5))
print("  costs of the empty set (strictly negative margins) and its neighbors:", np.round(bounds, 5))

inst = Instance(np.array([[0.0, 1.0], [0.0, -3.0]]), 1.0, 0.01, name="endpoint")
out = neural_set_search(inst, "rule")
print("endpoint example: decision returned", out["x"], "admissible:", bool(inst.gamma @ out["x"] >= 0), "value", out["value"])


class Line:  # example after Theorem 4: n = 1, K = R, 10 data points at +1 and 90 at -1
    free, r, name, theta = True, 0.01, "line", 0.01
    Xi, N, n = np.array([[1.0]] * 10 + [[-1.0]] * 90), 100, 1
    p, gamma, y = np.full(100, 0.01), np.zeros(1), np.ones(100)
    Zs = lambda self: [self.Xi]
    start = lambda self: self.Xi.mean(0)


for x in (1.0, -1.0):
    inst = Line()
    f = lambda S: inst.p[S].sum() + min(
        minimize(
            lambda u: 0.01 * abs(u[0]) + 0.01 * np.maximum(1 - inst.Xi[~S, 0] * u[0], 0).sum(), [u0], method="Nelder-Mead"
        ).fun
        for u0 in (-1.0, 0.0, 1.0)
    )
    S = inst.Xi[:, 0] * x < 0
    A, B = S.copy(), S.copy()
    A[np.nonzero(~S)[0][0]], B[np.nonzero(S)[0][0]] = True, False
    print(
        f"example of Section 3.5, x = {x:+.0f}: phi(S) = {f(S):.3f}, phi of the two types of neighbors = {f(A):.3f}, {f(B):.3f}"
    )
