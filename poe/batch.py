"""Batched first-order solver for the subproblems of the set search (torch, CPU or GPU).

For a set S of data points that are given up:
    phi(S) = p(S) + min_{u in K} theta*||u|| + sum_{k not in S} p_k * max(0, max_j (1 - z_kj'u))
           = p(S) + max { sum alpha : alpha >= 0, sum_j alpha_kj <= p_k*[k not in S], ||(Z'alpha + nu*gamma)^+|| <= theta }.
Restarted primal-dual hybrid gradient on many sets S of many instances at once. Any alpha gives, after scaling into
the ball, a valid lower bound of phi(S); any u gives a valid upper bound. Both are returned.
"""

import torch


def _proj_cap(a, cap):
    """projection of each pair (a_k1, a_k2) on {a >= 0, a_1 + a_2 <= cap_k};  a: [..., J, N]"""
    a = a.clamp_min(0.0)
    if a.shape[-2] == 1:
        return torch.minimum(a, cap.unsqueeze(-2))
    ex = (a.sum(-2) - cap).clamp_min(0.0)  # J = 2
    lo = a.min(-2).values
    both = ex <= 2 * lo
    red = torch.where(both, ex / 2, ex - lo).unsqueeze(-2)
    return torch.minimum((a - red).clamp_min(0.0), cap.unsqueeze(-2))


@torch.no_grad()
def solve_sets(
    Z, gam, theta, p, keep, iters=600, u0=None, a0=None, pos=None, check=100, tol=1e-4, free=False
):
    """Z [I,J,N,n] scaled points; mask rows with J=1 by duplicating;  gam [I,n];  theta [I];  p [I,N];
    keep [I,B,N] in {0,1};  pos [I] bool: add gamma'u >= 0 (r = 1); free: u has no sign constraint (classification).
    Returns u [I,B,n], alpha [I,B,J,N], upper [I,B], lower [I,B] of phi(S) (p(S) included)."""
    I, J, N, n = Z.shape
    B = keep.shape[1]
    Zf = Z.reshape(I, J * N, n)
    if pos is not None:  # extra dual variable nu >= 0 for gamma'u >= 0
        g = gam * pos[:, None].to(Z.dtype)
        gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ghat = (g / gn * Zf.norm(dim=-1).mean(-1, keepdim=True))[:, None, :]
        Zf = torch.cat([Zf, ghat], 1)
    v = torch.ones(I, n, 1, dtype=Z.dtype, device=Z.device) / n**0.5
    for _ in range(30):
        v = Zf.transpose(1, 2) @ (Zf @ v)
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    L = (Zf @ v).norm(dim=1).squeeze(-1) * 1.02  # operator norm of each instance
    cap = p[:, None, :] * keep
    u = torch.zeros(I, B, n, dtype=Z.dtype, device=Z.device) if u0 is None else u0.clone()
    a = torch.zeros(I, B, Zf.shape[1], dtype=Z.dtype, device=Z.device)
    if a0 is not None:
        a[..., : J * N] = _proj_cap(a0, cap).reshape(I, B, J * N)
    th = theta[:, None, None]
    # primal weight: ratio of the sizes of u (about 1/margin scale) and alpha (about p)
    w = torch.full((I, B, 1), 1.0, dtype=Z.dtype, device=Z.device)
    un0 = u.norm(dim=-1, keepdim=True)
    w = torch.where(
        un0 > 0, a.norm(dim=-1, keepdim=True).clamp_min(1e-3) / un0.clamp_min(1e-6), 0.02 * torch.ones_like(w)
    )
    one = torch.ones(Zf.shape[1], dtype=Z.dtype, device=Z.device)
    if pos is not None:
        one[-1] = 0.0
    best_up = torch.full((I, B), 9.0, dtype=Z.dtype, device=Z.device)
    best_lo = -best_up
    U, A = u.clone(), a.clone()
    pS = (p[:, None, :] * (1 - keep)).sum(-1)
    ub, ab = torch.zeros_like(u), torch.zeros_like(a)
    cnt = 0
    ur, ar = u.clone(), a.clone()

    def bounds(u, a):
        t = u @ Zf.transpose(1, 2)
        h = (1.0 - t[..., : J * N].reshape(I, B, J, N)).amax(-2).clamp_min(0.0)
        up = th[..., 0] * u.norm(dim=-1) + (cap * h).sum(-1) + pS
        if pos is not None:
            up = torch.where((t[..., -1] < -1e-6) & pos[:, None], torch.full_like(up, 9.0), up)
        nr = (a @ Zf if free else (a @ Zf).clamp_min(0.0)).norm(dim=-1)
        lo = (a[..., : J * N].sum(-1)) * torch.minimum(
            torch.ones_like(nr), th[..., 0] / nr.clamp_min(1e-12)
        ) + pS
        return up, lo

    for it in range(1, iters + 1):
        tau, sig = 0.99 / (L[:, None, None]) / 1.0 / w.clamp_min(1e-8), 0.99 / (L[:, None, None]) * w
        y = u + tau * (a @ Zf)
        y = y if free else y.clamp_min(0.0)  # min theta||u|| - alpha'Z u : prox step
        un = y * (1.0 - tau * th / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_min(0.0)
        t = (2 * un - u) @ Zf.transpose(1, 2)
        an = a + sig * (one - t)
        head = _proj_cap(an[..., : J * N].reshape(I, B, J, N), cap).reshape(I, B, J * N)
        an = torch.cat([head, an[..., -1:].clamp_min(0.0)], -1) if pos is not None else head
        u, a = un, an
        ub += u
        ab += a
        cnt += 1
        if it % check == 0 or it == iters:
            for uu, aa in ((u, a), (ub / cnt, ab / cnt)):
                up, lo = bounds(uu, aa)
                m = up < best_up
                best_up = torch.where(m, up, best_up)
                U = torch.where(m[..., None], uu, U)
                m = lo > best_lo
                best_lo = torch.where(m, lo, best_lo)
                A = torch.where(m[..., None], aa, A)
            # restart from the average, new primal weight from the distance travelled
            um, am = ub / cnt, ab / cnt
            du, da = (um - ur).norm(dim=-1, keepdim=True), (am - ar).norm(dim=-1, keepdim=True)
            ok = (du > 1e-7) & (da > 1e-9)
            w = torch.where(
                ok,
                torch.exp(0.5 * torch.log((da / du.clamp_min(1e-12)).clamp_min(1e-12)) + 0.5 * torch.log(w)),
                w,
            )
            u, a = um, am
            ur, ar = u.clone(), a.clone()
            ub.zero_()
            ab.zero_()
            cnt = 0
            if (best_up - best_lo).max() < tol:
                break
    return U, A[..., : J * N].reshape(I, B, J, N), best_up, best_lo
