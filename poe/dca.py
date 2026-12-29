"""Ramp-loss form and difference-of-convex refinement.

    Phi(u) = theta*||u||_2 + sum_k p_k ramp( min_j z_kj'u ),   ramp(t) = (1 - t^+)^+,   u in the cone of X.
min_x V(x) = min_u Phi(u), with u = lam * x / ||x||_2 (lam: optimal multiplier of V(x)).
Phi = g - h with  g(u) = theta*||u|| + sum_k p_k max_j (1 - z_kj'u)^+   and   h(u) = sum_k p_k (-min_j z_kj'u)^+.
Each DCA step linearises h and solves one second-order cone program.
"""

import time
import numpy as np
from .evaluator import V_sort, worst_case_failure


def _scaled(inst):
    s = 1.0 / np.std(inst.Xi)
    return [Z * s for Z in inst.Zs()], inst.theta * s, inst.gamma * s


def phi(u, Zs, theta, p):
    t = np.min([Z @ u for Z in Zs], axis=0)
    return theta * np.linalg.norm(u) + float(p @ np.maximum(1.0 - np.maximum(t, 0.0), 0.0))


class DCA:
    """Refinement for one instance. The cone program is built once and re-solved with a new linear term."""

    def __init__(self, inst, solver="CLARABEL"):
        import cvxpy as cp

        self.inst, self.cp, self.solver = inst, cp, solver
        self.Zs, self.theta, self.gam = _scaled(inst)
        n, N = inst.n, inst.N
        self.u = cp.Variable(n, nonneg=True)
        self.w = cp.Variable(N, nonneg=True)
        self.s = cp.Parameter(n)
        cons = [self.w >= 1 - Z @ self.u for Z in self.Zs]
        if inst.r >= 1:
            cons.append(self.gam @ self.u >= 0)
        self.prob = cp.Problem(
            cp.Minimize(self.theta * cp.norm(self.u, 2) + inst.p @ self.w - self.s @ self.u), cons
        )

    def hinge_start(self):
        """Decision of the convex relaxation: the ramp is replaced by the hinge (1 - t)^+, i.e. the DCA subproblem with s = 0.

        A classical starting point that needs no learning; used by the method CR.
        """
        self.s.value = np.zeros(self.inst.n)
        try:
            self.prob.solve(solver=self.solver)
            u = np.maximum(self.u.value, 0.0)
        except Exception:
            u = None
        if u is None or u.sum() <= 1e-12:
            return np.full(self.inst.n, 1.0 / self.inst.n)
        return u / u.sum()

    def start_point(self, x):
        marg = self.inst.margins(x)
        if not np.all(np.isfinite(marg)):
            return None
        s = 1.0 / np.std(self.inst.Xi)
        d = np.maximum(marg * s, 0.0) / np.linalg.norm(x)
        V, lam, _ = V_sort(d, self.inst.p, self.theta)
        return None if lam <= 0 else lam * x / np.linalg.norm(x)

    def refine(self, x0, max_iter=30, tol=1e-7):
        """Returns x (never worse than x0 in terms of V), number of cone programs solved."""
        inst, p = self.inst, self.inst.p
        u = self.start_point(x0)
        if u is None:
            return x0, 0
        val, it = phi(u, self.Zs, self.theta, p), 0
        for it in range(1, max_iter + 1):
            T = np.stack([Z @ u for Z in self.Zs])  # [J, N]
            j = T.argmin(axis=0)
            neg = T.min(axis=0) < 0
            Zsel = np.stack(self.Zs)[j, np.arange(inst.N)]  # row k of the active inequality
            self.s.value = -(p[neg, None] * Zsel[neg]).sum(axis=0) if neg.any() else np.zeros(inst.n)
            try:
                self.prob.solve(solver=self.solver, warm_start=True)
            except Exception:
                break
            if self.u.value is None:
                break
            u_new = np.maximum(self.u.value, 0.0)
            val_new = phi(u_new, self.Zs, self.theta, p)
            if val_new > val - tol:
                if val_new < val:
                    u, val = u_new, val_new
                break
            u, val = u_new, val_new
        x = u / u.sum() if u.sum() > 1e-12 else x0
        if worst_case_failure(x, inst) > worst_case_failure(x0, inst):
            x = x0
        return x, it


def dca_multistart(inst, starts=10, seed=0, time_budget=None):
    """Baseline DCA-MS: DCA from random starting portfolios (first start: equal weights)."""
    rng = np.random.default_rng(seed)
    dca = DCA(inst)
    t0, best_x, best_V, done = time.time(), None, 2.0, 0
    for s in range(starts):
        x0 = (
            np.full(inst.n, 1.0 / inst.n)
            if s == 0
            else rng.dirichlet(np.full(inst.n, rng.choice([0.3, 1.0, 3.0])))
        )
        x, _ = dca.refine(x0)
        V = worst_case_failure(x, inst)
        done += 1
        if V < best_V:
            best_V, best_x = V, x
        if time_budget is not None and time.time() - t0 > time_budget:
            break
    return best_x, done


def grad_search(inst, starts=32, steps=300, lr=0.05, seed=0, x_init=None):
    """Adam on the exact objective V for this instance only; the best iterate is kept.

    x_init=None : baseline GRAD, from random starts (the first start is the equal-weight portfolio).
    x_init [S,n]: polishing of given portfolios (e.g. the candidates of the network); never worse than them.
    """
    import torch
    from .evaluator import V_torch

    if x_init is None:
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(1, starts, inst.n, generator=g, dtype=torch.float64) * 1.5
        w[0, 0] = 0.0
    else:
        w = torch.log(torch.tensor(np.asarray(x_init), dtype=torch.float64).clamp_min(1e-9))[None]
    w.requires_grad_(True)
    Xi = torch.tensor(inst.Xi)[None]
    gam = torch.tensor(inst.gamma)[None]
    r = torch.tensor([inst.r], dtype=torch.float64)
    th = torch.tensor([inst.theta], dtype=torch.float64)
    opt = torch.optim.Adam([w], lr=lr)
    best_V, best_x = 2.0, None
    for _ in range(steps):
        x = torch.softmax(w, dim=-1)
        V, loss = V_torch(x, Xi, gam, r, th)
        with torch.no_grad():
            i = int(V[0].argmin())
            if float(V[0, i]) < best_V:
                best_V, best_x = float(V[0, i]), x[0, i].numpy().copy()
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    return best_x
