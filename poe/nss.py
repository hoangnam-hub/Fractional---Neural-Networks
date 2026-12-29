"""Neural Set Search, complete algorithm (Algorithm 2 of the paper).

from poe.nss import load_network, neural_set_search
net = load_network("networks/flipformer.pt")
result = neural_set_search(inst, net)        # inst: see poe/instances.py
result["value"]                              # exact worst-case probability of success of the decision result["x"]
result["gap"]                                # flip gap: no single flip improves the value by more than this
"""

import time

import numpy as np
import torch

from .certificate import certify
from .cls import accuracy_wc
from .data import Instance
from .dca import DCA
from .evaluator import certified_value
from .networks import load_network
from .search import admissible, objective, rule_near, rule_net, rule_random, set_search, settle, to_torch

TIE = 1e-4  # tolerance zeta of the paper


def score_function(order, seed=1):
    """order of the candidates: a network, "rule" (margin closest to zero first) or "random" """
    if order == "rule":
        return rule_near
    if order == "random":
        return rule_random(np.random.default_rng(seed))
    return rule_net(order)


def decision(inst, u):
    """decision of X proportional to the point u of the cone, with its exact value"""
    u = np.asarray(u, float)
    if getattr(inst, "free", False):  # classification: any direction is a decision
        u = u if np.abs(u).sum() > 1e-12 else admissible(inst)
        return dict(value=float(accuracy_wc(u, inst)), x=u, given_up=int((inst.Xi @ u < 0).sum()))
    u = np.maximum(u, 0)
    x = u / u.sum() if u.sum() > 1e-12 else admissible(inst)
    if isinstance(inst, Instance):  # reward-to-risk ratio
        return dict(value=float(certified_value(x, inst)), x=x)
    return dict(value=float(accuracy_wc(x, inst)), x=x, given_up=int((inst.Xi @ x < 0).sum()))


def polish(inst, d):
    """concave-convex procedure from the decision d (reward-to-risk ratio only); never worse than d"""
    y = decision(inst, DCA(inst).refine(np.array(d["x"]))[0])
    return y if y["value"] >= d["value"] else d


@torch.no_grad()
def random_decisions(inst, seed):
    """Step 4: the best result of settling the sets of 64 random decisions, 32 with their failures and 32 with their
    35 % smallest margins as first set"""
    Z, gam, th, p, _, pos = to_torch(inst)
    free = getattr(inst, "free", False)
    g = torch.Generator().manual_seed(9000 + seed)
    best = None
    for half in (0, 1):
        W = torch.randn(1, 32, inst.n, generator=g)
        W = W if free else (1.5 * W).softmax(-1)
        t = objective(Z, th, p, W)[1]
        S = t < 0 if half == 0 else t.argsort(-1).argsort(-1) < int(0.35 * inst.N)
        b = settle(Z, gam, th, p, S, pos=pos, iters=1200, rounds=30, free=free)
        k = int(b[0][0].argmin())
        if best is None or float(b[0][0, k]) < best[0]:
            best = (float(b[0][0, k]), b[1][0, k].double().numpy(), b[3][0, k].numpy())
    return decision(inst, best[1]), best[2]


def certificate_step(inst, x):
    """Step 5: certificate of the decision x in double precision; moves as long as S or a neighbor gives a better decision"""
    moves = 0
    c = certify(inst, x)
    while c["better"] is not None:
        d = decision(inst, c["better"]["u"])
        if d["value"] <= c["value"] + TIE:  # the decision is evaluated after scaling to X
            break
        x, moves = d["x"], moves + 1
        c = certify(inst, x)
    return np.asarray(x, float), dict(
        value=float(c["value"]),
        gap=float(c["gap"]),
        given_up=int(c["S"].sum()),
        cert_solved=int(c["solved"]),
        cert_violation=float(c["violation"]),
        cert_moves=moves,
    )


def neural_set_search(inst, order, seed=1, budget=200, blocks=4, moves=None, checks=True, certificate=True):
    """Solves one instance.

    order    network, "rule" or "random";   budget: number B of sets settled in Step 2
    blocks   4: moves with 4 single flips and the blocks of the 2, 4, 8, 16 best candidates; 0: 8 single flips
    moves    sizes of the blocks tried at each step instead of these moves, for example (1, 2, 3, 4, 6, 8, 12, 16)
    checks   Step 4 (64 random decisions);   certificate: Step 5 (certificate in double precision)

    Returns a dictionary: x (decision), value (exact worst-case probability of success), gap (flip gap of the certificate),
    given_up (number of data points given up), sets (sets solved), trace (sets, value of Phi), times (seconds, for the entries
    of trace), stages (seconds and value after Steps 3, 4 and 5), time."""
    start = inst.start() if hasattr(inst, "start") else None
    ratio, trace, times, t0 = isinstance(inst, Instance), [], [], time.time()
    x, sets, gap, scans, S = set_search(  # Steps 1 to 3
        inst,
        score_function(order, seed),
        budget=budget,
        seed=seed,
        x0=start,
        trace=trace,
        scan=True,
        blocks=blocks,
        ks=moves,
        times=times,
    )
    t_search = time.time() - t0
    d = decision(inst, x)
    if ratio:
        d = dict(polish(inst, d), given_up=int(S.sum()))
    out = dict(
        d,
        gap=gap,
        sets=sets,
        scans=scans,
        trace=trace,
        times=times,
        t_search=t_search,
        moved=False,
        pre_value=d["value"],
    )
    out["stages"] = [(time.time() - t0, d["value"])]
    if checks:  # Step 4, performed once
        r, S0 = random_decisions(inst, seed)
        if r["value"] > d["value"] + TIE:  # move to this decision and repeat Step 3
            x, _, gap, _, S = set_search(inst, rule_near, budget=0, seed=seed, x0=start, scan=True, S0=S0)
            d = decision(inst, x)
            if ratio:
                d = dict(polish(inst, d), given_up=int(S.sum()))
            if r["value"] > d["value"]:
                d = dict(r, given_up=d["given_up"])
            out.update(d, gap=gap, moved=True)
        out["stages"].append((time.time() - t0, out["value"]))
    if certificate:  # Step 5
        x, c = certificate_step(inst, out["x"])
        out.update(c, x=x)
        out["stages"].append((time.time() - t0, out["value"]))
    out["time"] = time.time() - t0
    return out
