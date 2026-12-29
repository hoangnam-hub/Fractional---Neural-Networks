"""The three descent methods SR, CR and NP of Section 4.1, for the reward-to-risk ratio.

    python experiments/descents.py --method NP --limit 3 --compare         (needs data/monthly_returns.csv)

The smoothed ramp loss of Ho-Nguyen and Wright (2023),
    theta*||u|| + sum_k p_k psi( margin of u at k ),   psi(t) = s*log(1 + exp((1-t)/s)) - s*log(1 + exp(-t/s)),   s = 0.05,
is minimized by L-BFGS from 32 starting decisions with u = exp(a)*softmax(w); for r = 1, the constraint gamma'u >= 0 is
handled by a penalty and checked exactly in the evaluation. The best result is refined by the concave-convex procedure.
SR: 32 random decisions. CR and NP: a proposal, 15 random perturbations of it and 16 random decisions, where the proposal is
the solution of the convex relaxation (CR) or the best portfolio returned by a network (NP); the refined proposal also counts.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.dca import DCA, _scaled
from poe.evaluator import certified_value
from poe.instances import RETURNS, instances
from poe.model import build

STARTS, SMOOTH, EVALUATIONS = 32, 0.05, 300


def random_starts(n, seed):
    X = np.exp(np.random.default_rng(1000 + seed).normal(0, 1.5, size=(STARTS, n)))
    X[0] = 1.0
    return X / X.sum(axis=1, keepdims=True)


def guided_starts(x, X, seed):
    P = x[None, :] * np.exp(np.random.default_rng(2000 + seed).normal(size=(STARTS // 2 - 1, len(x))))
    return np.vstack([x[None, :], P / P.sum(axis=1, keepdims=True), X[: STARTS // 2]])


def descend(inst, x0, Z, theta, gamma, p, dca):
    """L-BFGS on the smoothed problem from the decision x0"""
    u0 = dca.start_point(x0)  # the point of the ray of x0 with Phi(u0) = V(x0)
    if u0 is None:  # V(x0) = 1: x0 is scaled so that the median margin is one
        m = np.min([z.numpy() @ x0 for z in Z], axis=0)
        u0 = x0 / max(float(np.median(np.abs(m))), 1e-9)
    a = torch.tensor(np.log(u0.sum()), dtype=torch.float64, requires_grad=True)
    w = torch.tensor(np.log(np.maximum(x0, 1e-12)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [a, w],
        lr=1.0,
        max_iter=EVALUATIONS,
        max_eval=EVALUATIONS,
        history_size=10,
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        u = torch.exp(a) * torch.softmax(w, dim=0)
        t = torch.stack([z @ u for z in Z]).min(dim=0).values
        f = theta * torch.linalg.norm(u) + p @ (SMOOTH * F.softplus((1 - t) / SMOOTH) - SMOOTH * F.softplus(-t / SMOOTH))
        if inst.r >= 1:
            f = f + 10.0 * torch.relu(-(gamma @ u))
        f.backward()
        return f

    try:
        opt.step(closure)
    except Exception:
        pass
    x = torch.softmax(w, dim=0).detach().numpy()
    return x / x.sum() if np.all(np.isfinite(x)) else x0


class Descents:
    def __init__(self, network):
        ck = torch.load(network, map_location="cpu", weights_only=False)
        self.model = build(ck["cfg"])
        self.model.load_state_dict(ck["model"])
        self.model.eval()

    def run(self, inst, seed, method, limit=None):
        """dictionary with the decision x, its value, the time, and the trace (seconds, best value so far)"""
        t0, trace, best = time.time(), [], [0.0]
        value = lambda x: certified_value(x, inst)

        def note(x):
            best[0] = max(best[0], value(x))
            trace.append((time.time() - t0, best[0]))

        Zs, theta, gam = _scaled(inst)
        Z = [torch.tensor(z, dtype=torch.float64) for z in Zs]
        gamma, p = torch.tensor(gam, dtype=torch.float64), torch.tensor(inst.p, dtype=torch.float64)
        dca, X, proposal = DCA(inst), random_starts(inst.n, seed), None
        if method == "NP":
            f = lambda v: torch.tensor(v, dtype=torch.float32)
            with torch.no_grad():
                P = self.model(f(inst.Xi)[None], f(inst.gamma)[None], f([inst.r]), f([inst.theta]))[0].double().numpy()
            proposal = max(P / P.sum(axis=1, keepdims=True), key=value)
        elif method == "CR":
            proposal = dca.hinge_start()
        if proposal is not None:
            note(proposal)
            X = guided_starts(proposal, X, seed)
        ends = []
        for x0 in X[:limit]:
            ends.append(descend(inst, x0, Z, theta, gamma, p, dca))
            note(ends[-1])
        x = max(ends + ([proposal] if proposal is not None else []), key=value)
        x = max([dca.refine(x)[0], x], key=value)
        note(x)
        if proposal is not None:
            x = max([x, dca.refine(proposal)[0]], key=value)
            note(x)
        return dict(x=x, value=value(x), time=time.time() - t0, trace=trace)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("SR", "CR", "NP"), default="NP")
    ap.add_argument("--returns", default=RETURNS)
    ap.add_argument("--network", default=os.path.join(ROOT, "networks", "portfolio_network.pt"))
    ap.add_argument("--part", default="0/1", help="i/m: the instances i, i+m, i+2m, ...")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare", action="store_true", help="compare with results/ratio/descents.csv")
    a = ap.parse_args()
    torch.set_num_threads(1)
    with open(os.path.join(ROOT, "results/ratio/descents.csv")) as fh:
        stored = {r["name"]: float(r[a.method]) for r in csv.DictReader(fh)}
    methods, (i, m) = Descents(a.network), map(int, a.part.split("/"))
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    out = os.path.join(ROOT, "output", f"ratio_{a.method}.jsonl")
    for par, build_instance in instances("ratio", returns=a.returns)[i::m][: a.limit]:
        inst = build_instance()
        r = methods.run(inst, par["seed"], a.method)
        diff = f" | stored {stored[inst.name]:.4f}, difference {abs(r['value'] - stored[inst.name]):.1e}" if a.compare else ""
        print(f"{inst.name}: value {r['value']:.4f}, {r['time']:.1f} s{diff}", flush=True)
        with open(out, "a") as fh:
            fh.write(
                json.dumps(dict(name=inst.name, **par, value=r["value"], time=r["time"], x=[float(v) for v in r["x"]])) + "\n"
            )
