"""Certificate of a decision in double precision (Step 5 of Algorithm 2 and Theorem 4 of the paper).

For a decision x, let S = S(x) = {k : margin of x at k <= 0} be the set of its failures (Section 2.6). A data point with a margin
of zero is a failure, because the adversary moves it at no cost; numerically, a margin is zero if it is at most TIE times the
lengths of x and of the vector z_k.
For S and for its N neighbors S' = S with one data point flipped, a multiplier alpha of the first-order solver is repaired
so that it is feasible for the dual problem D(S'):
  1. negative entries and the rows of the data points given up are set to zero;
  2. a row k with sum_j alpha_kj > p_k is scaled to the sum p_k;
  3. with v = sum alpha_kj z_kj and d = norm of the projection of v on the cone K, alpha is multiplied by min(1, theta/d).
Then p(S') + sum(alpha) is a lower bound of phi(S'), whatever the accuracy of the solver. If a bound is not within the
tolerance, the problem is solved again by an interior-point solver, and its multiplier is repaired in the same way. The computation uses NumPy in
double precision, and SAFE = 1e-10 is subtracted from every bound. This is a numerical safeguard against rounding errors, not a proof
in interval arithmetic.

Data points outside S with a negligible multiplier need no new problem: the repaired multiplier of S, with row k set to zero
and scaled again, is feasible for S + {k}.
"""

import numpy as np
import torch

from .batch import solve_sets
from .search import V_fail, to_torch

SAFE = 1e-10
TIE = 1e-9


def failures(inst, x):
    """S(x) = {k : delta_k(x) <= 0}, and the margins relative to the lengths of x and z_k"""
    Z, x = np.stack(inst.Zs()), np.asarray(x, float)  # [J,N,n]
    M = Z @ x
    j = M.argmin(0)
    size = np.linalg.norm(Z[j, np.arange(inst.N)], axis=1) * np.linalg.norm(x)
    relative = M.min(0) / np.maximum(size, 1e-300)
    return relative <= TIE, relative


def cone_norm(v, gamma=None, free=False):
    """norm of the projection of the rows of v on K, and the multiplier a >= 0 of the half-space gamma'u >= 0.

    K = R^n (free), R^n_+ (gamma None), or R^n_+ with gamma'u >= 0. In the last case the projection is the positive part of
    v + a*gamma, where a = 0 if (v)^+ satisfies the half-space, and otherwise a > 0 is the root of gamma'(v + a*gamma)^+ = 0,
    a nondecreasing function of a. For every a >= 0 the norm of (v + a*gamma)^+ is at least the norm of the projection, so
    an inaccurate root still gives a valid bound."""
    v = np.atleast_2d(v)
    if free:
        return np.linalg.norm(v, axis=1), np.zeros(len(v))
    if gamma is None:
        return np.linalg.norm(np.maximum(v, 0), axis=1), np.zeros(len(v))
    f = lambda a: np.maximum(v + a[:, None] * gamma, 0) @ gamma
    lo, hi = np.zeros(len(v)), np.zeros(len(v))
    todo = f(lo) < 0
    if todo.any():
        hi[todo] = 1.0
        while True:
            bad = todo & (f(hi) < 0) & (hi < 1e12)
            if not bad.any():
                break
            hi[bad] *= 2
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            neg = f(mid) < 0
            lo, hi = np.where(todo & neg, mid, lo), np.where(todo & ~neg, mid, hi)
    return np.linalg.norm(np.maximum(v + hi[:, None] * gamma, 0), axis=1), hi


def project(v, gamma=None, free=False):
    """projection of one vector on K"""
    if free:
        return np.array(v, float)
    if gamma is None:
        return np.maximum(v, 0)
    return np.maximum(v + cone_norm(v, gamma)[1][0] * gamma, 0)


def repair(alpha, keep, p):
    """steps 1 and 2: alpha [B,J,N] -> nonnegative, zero outside keep [B,N], row sums at most p"""
    a = np.maximum(np.asarray(alpha, float), 0) * keep[:, None, :]
    s = a.sum(1)
    return a * np.where(s > p, p / np.maximum(s, 1e-300), 1.0)[:, None, :]


def lower_bounds(alpha, S, inst, scale):
    """valid lower bounds of phi for the sets S [B,N] from any multipliers alpha [B,J,N] (step 3)"""
    Z = np.stack([z * scale for z in inst.Zs()])  # [J,N,n]
    gamma = inst.gamma * scale if inst.r >= 1 else None
    a = repair(alpha, ~S, inst.p)
    v = np.einsum("bjk,jkn->bn", a, Z)
    d, _ = cone_norm(v, gamma, getattr(inst, "free", False))
    f = np.minimum(1.0, inst.theta * scale / np.maximum(d, 1e-300))
    return (inst.p * S).sum(1) + a.sum((1, 2)) * f - SAFE, a, v, d


def interior_point(inst, S, scale):
    """solution u [1,n] and multipliers alpha [1,J,N] of P(S) by the interior-point solver Clarabel (in the units of the first-order
    solver); used when the first-order solver is not accurate enough"""
    import cvxpy as cp

    Zs, keep, free = inst.Zs(), np.nonzero(~S)[0], getattr(inst, "free", False)
    alpha = np.zeros((1, len(Zs), inst.N))
    if len(keep) == 0:
        return np.zeros((1, inst.n)), alpha
    u, w = cp.Variable(inst.n, nonneg=not free), cp.Variable(len(keep), nonneg=True)
    rows = [w >= 1 - scale * Z[keep] @ u for Z in Zs]
    extra = [scale * inst.gamma @ u >= 0] if inst.r >= 1 else []
    cp.Problem(cp.Minimize(inst.theta * scale * cp.norm(u, 2) + inst.p[keep] @ w), rows + extra).solve(solver="CLARABEL")
    for j, c in enumerate(rows):
        alpha[0, j, keep] = c.dual_value
    return np.asarray(u.value, float)[None], alpha


@torch.no_grad()
def certify(inst, x, tol=1e-4, iters=3000):
    """Certificate of the decision x. Returns a dictionary:
    value   exact worst-case probability of success of x
    gap     V(x) - smallest lower bound among S and its N neighbors (0 if negative)
    better  None, or the best decision found among S and its neighbors, if it is better than x by more than tol
    S       set S(x) of the failures of x;  margin: smallest relative margin in absolute value;  solved: number of neighbors solved, the others are bounded without a problem
    violation  largest relative violation of the constraint of the dual ball by the first-order multipliers, before the repair"""
    free, scale = getattr(inst, "free", False), 1.0 / np.std(inst.Xi)
    Zs, N = inst.Zs(), inst.N
    x = np.asarray(x, float)
    V, lam = V_fail(x, Zs, inst.p, inst.theta) if inst.r < 1 or inst.gamma @ x >= 0 else (1.0, 0.0)
    u = lam * x / np.linalg.norm(x) / scale if lam > 0 else np.zeros(inst.n)  # units of the solver
    S, relative = failures(inst, x)

    def first_order(T, u0, a0, dtype, iters):
        Z, gam, th, p, _, pos = to_torch(inst, dtype=dtype)
        keep = torch.tensor(~T)[None].to(dtype)
        U, A, _, _ = solve_sets(Z, gam, th, p, keep, iters=iters, u0=u0, a0=a0, pos=pos, tol=tol / 10, free=free)
        return U[0].double().numpy(), A[0].double().numpy()

    J = len(Zs)
    u0 = torch.tensor(u)[None, None]
    # the set S itself, in double precision
    U, A = first_order(S[None], u0, None, torch.float64, 4 * iters)
    low, a, v, d = lower_bounds(A, S[None], inst, scale)
    if low[0] < V - tol:  # not accurate enough
        U, A = interior_point(inst, S, scale)
        low, a, v, d = lower_bounds(A, S[None], inst, scale)
    base = float(low[0])
    # neighbors S + {k} with a negligible multiplier: row k of the multiplier of S is set to zero
    Zn = np.stack([z * scale for z in Zs])
    gamma = inst.gamma * scale if inst.r >= 1 else None
    row = a[0].sum(0)  # [N]
    f = min(1.0, inst.theta * scale / max(d[0], 1e-300))
    bound = np.full(N, -np.inf)
    small = ~S & (row <= 1e-3 * inst.p)
    if small.any():
        k = np.nonzero(small)[0]
        vk = f * (v[0] - np.einsum("jb,jbn->bn", a[0][:, k], Zn[:, k]))
        dk, _ = cone_norm(vk, gamma, free)
        fk = np.minimum(1.0, inst.theta * scale / np.maximum(dk, 1e-300))
        bound[k] = (inst.p * S).sum() + inst.p[k] + fk * f * (row.sum() - row[k]) - SAFE
    todo = np.nonzero(bound < V - tol)[0]
    solved, best, violation = len(todo), (V, None, None), 0.0

    def compare(w, T):  # exact value of the decision given by the point w
        w = w if free else np.maximum(w, 0)
        if np.abs(w).sum() > 1e-12 and (inst.r < 1 or inst.gamma @ w >= 0):
            val = V_fail(w, Zs, inst.p, inst.theta)[0]
            if val < best[0] - tol:
                return val, T.copy(), w
        return best

    best = compare(U[0], S)
    if solved:
        T = np.repeat(S[None], solved, 0)
        T[np.arange(solved), todo] ^= True
        U = u0.float().expand(1, solved, -1).clone()
        A = torch.tensor(A)[None].float().expand(1, solved, J, N).clone()
        U, A = first_order(T, U, A, torch.float32, iters)  # all the other neighbors in one batch, in single precision
        low, _, _, d = lower_bounds(A, T, inst, scale)
        violation = float(np.max(d / (inst.theta * scale)) - 1)
        bound[todo] = np.maximum(bound[todo], low)
        for w, t in zip(U, T):
            best = compare(w, t)
        for k in np.nonzero(bound < V - tol)[0]:  # the few bounds that are not accurate enough
            if best[1] is not None:
                break
            t = S.copy()
            t[k] = ~t[k]
            U, A = interior_point(inst, t, scale)
            bound[k] = max(bound[k], lower_bounds(A, t[None], inst, scale)[0][0])
            best = compare(U[0], t)
    gap = max(0.0, V - min(base, float(bound.min())))
    return dict(
        value=1 - V,
        gap=gap,
        gap_set=max(0.0, V - base),
        S=S,
        solved=solved,
        margin=float(np.abs(relative).min()),
        violation=violation,
        better=None if best[1] is None else dict(value=1 - best[0], S=best[1], u=best[2]),
    )
