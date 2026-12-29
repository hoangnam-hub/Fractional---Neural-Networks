"""Exact worst-case probability of exceedance of a given decision.

For a decision x, the worst-case probability of FAILURE over the Wasserstein ball is
    V(x) = max { sum_k p_k t_k : sum_k p_k d_k(x) t_k <= theta, 0 <= t_k <= 1 }
         = min_{lam >= 0} { lam*theta + sum_k p_k (1 - lam*d_k(x))^+ },
with d_k(x) = margin_k(x)^+ / ||x||_2 the distance of data point k to the failure region.
The worst-case probability of exceedance is 1 - V(x).
"""

import numpy as np


def V_sort(d, p, theta):
    """Fractional knapsack by sorting. Returns V, lam*, t* (optimal fractions)."""
    N = len(d)
    o = np.argsort(d, kind="stable")
    c = np.cumsum(p[o] * d[o])
    t = np.zeros(N)
    if c[-1] <= theta:  # the adversary can move every data point
        t[:] = 1.0
        return 1.0, 0.0, t
    j = int(np.argmax(c > theta))
    prev = c[j - 1] if j > 0 else 0.0
    lam = 1.0 / d[o[j]]
    t[o[:j]] = 1.0
    t[o[j]] = (theta - prev) * lam / p[o[j]]
    return float(p[o[:j]].sum() + (theta - prev) * lam), float(lam), t


def worst_case_failure(x, inst):
    """V(x) for an Instance. x must be in the simplex."""
    marg = inst.margins(x)
    if not np.all(np.isfinite(marg)):
        return 1.0
    d = np.maximum(marg, 0.0) / np.linalg.norm(x)
    return V_sort(d, inst.p, inst.theta)[0]


def certified_value(x, inst):
    """Exact worst-case probability of exceedance of x (a valid lower bound on the optimal value)."""
    return 1.0 - worst_case_failure(x, inst)


def empirical_value(x, inst):
    return float(np.mean(inst.margins(x) >= 0))


# ----------------------------------------------------------------------------------------------
# Differentiable, batched version (PyTorch)
# ----------------------------------------------------------------------------------------------
def V_torch(x, Xi, gamma, r, theta, kappa=1.0, eps=1e-12):
    """Batched exact V and training objective.

    x     [B, M, n]  candidates in the simplex
    Xi    [B, N, n]  data points,  gamma [B, n] their mean
    r     [B]        thresholds in (0, 1],  theta [B] radii
    Returns V [B, M] (exact) and loss [B, M] = V + kappa * plateau term.

    V is computed from the dual form: the minimum over lam is attained at lam = 0 or at a
    breakpoint lam = 1/d_j, so V = min(1, min_j { theta/d_j + mean_k (1 - d_k/d_j)^+ }).
    Autograd through this expression gives the gradient (envelope theorem).
    """
    import torch

    R = torch.einsum("bmn,bkn->bmk", x, Xi)  # [B, M, N] portfolio returns
    m = torch.einsum("bmn,bn->bm", x, gamma)  # [B, M]
    rr = r[:, None]
    cp = rr / (1 + rr)
    cm = torch.where(rr < 1, rr / (1 - rr).clamp_min(eps), torch.full_like(rr, 1e6))
    tau = torch.maximum(cp * m, -cm * m)  # r = 1: m < 0 gives a huge threshold
    marg = R - tau[:, :, None]
    d = torch.relu(marg) / x.norm(dim=-1, keepdim=True).clamp_min(eps)  # [B, M, N]
    th = theta[:, None]
    dj = d[:, :, :, None].clamp_min(eps)  # candidate breakpoints j
    val = th[:, :, None] / dj[..., 0] + torch.relu(1 - d[:, :, None, :] / dj).mean(dim=-1)  # [B, M, N]
    val = torch.where(d > eps, val, torch.full_like(val, 2.0))  # d_j = 0 is not a breakpoint
    V = torch.minimum(val.min(dim=-1).values, torch.ones_like(m))
    plateau = torch.relu(th - d.mean(dim=-1))  # positive exactly where V = 1
    return V, V + kappa * plateau
