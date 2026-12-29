"""Bisection method (EXACT in the paper): Algorithm 1 of Lejeune and Nguyen (2026), our own implementation.

Mixed-integer formulation for the reward-to-risk ratio:
    max eps
    s.t. theta*q - sum_k p_k v_k <= (1 - eps) h
         M_k zeta_k >= v_k + h,     M_k (1 - zeta_k) + z_kj'x >= v_k + h   (all j),
         q >= ||x||_2,  h >= 0,  v_k <= 0,  zeta_k binary,  x in the simplex.
Algorithm 1 is a bisection on eps; each iteration solves the mixed-integer second-order cone
program G_i obtained by fixing eps and maximising the slack of the first constraint.

Two solvers can be used: Gurobi (used in the paper) and SCIP (open source).
Data are rescaled internally (the problem is invariant when xi and theta are scaled together).
"""

import time
import numpy as np


def inst_p_dot(v, m):
    return float(np.mean(v))  # p_k = 1/N


def _scaled(inst):
    s = 1.0 / np.std(inst.Xi)
    Zs = [Z * s for Z in inst.Zs()]
    Mk = np.max([np.abs(Z).max(axis=1) for Z in Zs], axis=0)  # |z_kj'x| <= M_k on the simplex
    return Zs, Mk, inst.theta * s, inst.gamma * s


class _GurobiSub:
    def __init__(self, inst, threads=2, mip_gap=1e-4):
        import gurobipy as gp
        from gurobipy import GRB

        self.gp, self.GRB = gp, GRB
        Zs, Mk, th, gam = _scaled(inst)
        N, n = inst.N, inst.n
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        Mmax = float(Mk.max())
        self.x = m.addMVar(n, lb=0.0, ub=1.0, name="x")
        self.q = m.addVar(lb=0.0, ub=1.0, name="q")
        self.h = m.addVar(lb=0.0, ub=Mmax, name="h")  # an optimal h is a margin, hence <= M
        self.v = m.addMVar(N, lb=-Mmax, ub=0.0, name="v")
        self.zeta = m.addMVar(N, vtype=GRB.BINARY, name="zeta")
        m.addConstr(self.x.sum() == 1.0)
        m.addConstr(self.x @ self.x <= self.q * self.q)  # q >= ||x||_2
        m.addConstr(Mk * self.zeta >= self.v + self.h)
        for Z in Zs:
            m.addConstr(Mk * (1 - self.zeta) + Z @ self.x >= self.v + self.h)
        if inst.r >= 1:
            m.addConstr(gam @ self.x >= 0.0)
        self.pv = gp.quicksum(float(inst.p[k]) * vk for k, vk in enumerate(self.v.tolist()))
        self.th = th
        self.slack_con = m.addConstr(0.5 * self.h - th * self.q + self.pv >= 0.0, name="slack")
        m.Params.Threads = threads
        m.Params.MIPGap = mip_gap
        self.m = m

    def solve(self, eps, time_limit):
        m, GRB = self.m, self.GRB
        m.chgCoeff(self.slack_con, self.h, 1.0 - eps)
        m.setObjective((1.0 - eps) * self.h - self.th * self.q + self.pv, GRB.MAXIMIZE)
        m.Params.TimeLimit = max(time_limit, 0.1)
        m.optimize()
        if m.SolCount > 0:
            x = np.maximum(self.x.X, 0.0)
            h = self.h.X
            f = h - self.th * self.q.X + float(inst_p_dot(self.v.X, self.m))
            return "feasible", True, x / x.sum(), f / max(h, 1e-12)
        proven = m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)
        return "infeasible", proven, None, None


class _ScipSub:
    def __init__(self, inst, threads=2, mip_gap=1e-4):
        from pyscipopt import Model, quicksum

        self.inst, self.quicksum, self.Model, self.mip_gap = inst, quicksum, Model, mip_gap
        self.Zs, self.Mk, self.th, self.gam = _scaled(inst)

    def solve(self, eps, time_limit, x_fix=None):
        """x_fix: optional decision at which x is fixed (used only to check the model against the closed form)."""
        inst, qs = self.inst, self.quicksum
        N, n = inst.N, inst.n
        Mmax = float(self.Mk.max())
        m = self.Model()
        m.hideOutput()
        x = [
            m.addVar(lb=0.0, ub=1.0) if x_fix is None else m.addVar(lb=float(x_fix[i]), ub=float(x_fix[i]))
            for i in range(n)
        ]
        q = m.addVar(lb=0.0, ub=1.0)
        h = m.addVar(lb=0.0, ub=Mmax)
        v = [m.addVar(lb=-Mmax, ub=0.0) for _ in range(N)]
        ze = [m.addVar(vtype="B") for _ in range(N)]
        m.addCons(qs(x) == 1.0)
        m.addCons(qs(xi * xi for xi in x) <= q * q)
        for k in range(N):
            m.addCons(self.Mk[k] * ze[k] >= v[k] + h)
            for Z in self.Zs:
                m.addCons(self.Mk[k] * (1 - ze[k]) + qs(float(Z[k, i]) * x[i] for i in range(n)) >= v[k] + h)
        if inst.r >= 1:
            m.addCons(qs(float(self.gam[i]) * x[i] for i in range(n)) >= 0.0)
        slack = (1.0 - eps) * h - self.th * q + qs(float(inst.p[k]) * v[k] for k in range(N))
        m.addCons(slack >= 0.0)
        m.setObjective(slack, "maximize")
        m.setParam("limits/time", max(time_limit, 0.1))
        m.setParam("limits/gap", self.mip_gap)
        m.optimize()
        if m.getNSols() > 0:
            xv = np.maximum(np.array([m.getVal(xi) for xi in x]), 0.0)
            hv = m.getVal(h)
            f = hv - self.th * m.getVal(q) + sum(inst.p[k] * m.getVal(v[k]) for k in range(N))
            return "feasible", True, xv / xv.sum(), f / max(hv, 1e-12)
        return "infeasible", m.getStatus() == "infeasible", None, None


def algorithm1(
    inst,
    delta=0.01,
    solver="gurobi",
    beta_L=0.0,
    beta_U=1.0,
    x_start=None,
    sub_time_limit=60.0,
    total_time_limit=600.0,
    threads=2,
    verbose=False,
):
    """Bisection on the probability level eps.

    Start at the midpoint of [beta_L, beta_U]; solve G_i for the trial level eps_i;
      infeasible -> beta_U = eps_i, next trial = midpoint;
      feasible   -> beta_L = eps_i, next trial = max(level attained by the solution, midpoint);
      stop when two successive trial levels differ by at most delta.
    beta_L may be initialised with a certified lower bound (hybrid mode), x_start being the decision
    that attains it. A subproblem stopped by its time limit without a feasible point is treated as
    infeasible, and the run is then flagged proven=False.

    Returns: value (largest level attained by a solution found), upper (beta_U), x, n_sub, time, proven.
    """
    sub = (_GurobiSub if solver == "gurobi" else _ScipSub)(inst, threads=threads)
    t0 = time.time()
    eps = 0.5 * (beta_L + beta_U)
    best_x, best_level, n_sub, proven = x_start, beta_L, 0, True
    log = []
    while True:
        left = total_time_limit - (time.time() - t0)
        if left <= 0:
            proven = False
            break
        status, conclusive, x, level = sub.solve(eps, min(sub_time_limit, left))
        n_sub += 1
        proven = proven and conclusive
        if status == "infeasible":
            beta_U = eps
            eps_next = 0.5 * (beta_L + beta_U)
        else:
            beta_L = eps
            level = min(max(level, eps), beta_U)
            if level >= best_level:
                best_level, best_x = level, x
            eps_next = max(level, 0.5 * (beta_L + beta_U))
        log.append((eps, status, conclusive, beta_L, beta_U))
        if verbose:
            print(
                f"   eps={eps:.4f} {status:10s} conclusive={conclusive} -> [{beta_L:.4f}, {beta_U:.4f}]  t={time.time()-t0:.1f}s"
            )
        if abs(eps_next - eps) <= delta:
            break
        eps = eps_next
    return dict(
        value=best_level, upper=beta_U, x=best_x, n_sub=n_sub, time=time.time() - t0, proven=proven, log=log
    )
