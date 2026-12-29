"""Classical methods for the three other problems (Table 15): convex relaxation (HINGE), concave-convex procedure started from it
(CCP) and the best result of this procedure from random decisions (MS).

    python experiments/references.py --problem supply --limit 3 --compare

For safety_first and supply, the multi-start procedure has four parts: (1) 32 random decisions, the first set being the failures
of the decision; (2) 32 decisions with the 35 % smallest margins as first set; (3) and (4) batches of 32 of both types until the time
of Neural Set Search on the same instance is reached. Parts (3) and (4) depend on the speed of the computer; with --compare, the number
of batches stored in results/multistart_*.jsonl is used. For classification, the procedure is part (1).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.batch import solve_sets
from poe.instances import KEEL, PROBLEMS, RETURNS, instances
from poe.nss import decision
from poe.search import objective, settle, to_torch


@torch.no_grad()
def relaxation(inst):
    """HINGE and CCP"""
    Z, gam, th, p, _, _ = to_torch(inst)
    free, t0 = getattr(inst, "free", False), time.time()
    u, a, _, _ = solve_sets(Z, gam, th, p, torch.ones(1, 1, inst.N), iters=6000, tol=1e-5, free=free)
    hinge = dict(decision(inst, u[0, 0].double().numpy()), time=time.time() - t0)
    S = objective(Z, th, p, u)[1] < 0
    b = settle(Z, gam, th, p, S, u, a, iters=3000, rounds=30, free=free)
    return hinge, dict(decision(inst, b[1][0, 0].double().numpy()), time=time.time() - t0)


@torch.no_grad()
def multistart(inst, generator_seed, first=None, batches=1, seconds=None):
    """best decision after batches of 32 random decisions. first: "failures", "smallest" (35 % smallest margins) or None (alternate);
    seconds: go on until this time. The first decision of a single batch has equal components (classification: class means)"""
    Z, gam, th, p, _, _ = to_torch(inst)
    free, t0 = getattr(inst, "free", False), time.time()
    g = torch.Generator().manual_seed(generator_seed)
    best, k = (9.0, None), 0
    while time.time() - t0 < seconds if seconds is not None else k < batches:
        W = torch.randn(1, 32, inst.n, generator=g)
        W = W if free else (1.5 * W).softmax(-1)
        if first is not None:
            W[0, 0] = torch.tensor(inst.start(), dtype=torch.float32)
        t = objective(Z, th, p, W)[1]
        failures = first == "failures" or (first is None and k % 2 == 0)
        S = t < 0 if failures else t.argsort(-1).argsort(-1) < int(0.35 * inst.N)
        b = settle(Z, gam, th, p, S, iters=1200, rounds=30, free=free)
        q, k = int(b[0][0].argmin()), k + 1
        if float(b[0][0, q]) < best[0]:
            best = (float(b[0][0, q]), b[1][0, q].double().numpy())
    if best[1] is None:
        return dict(value=0.0, time=0.0, starts=0)
    return dict(decision(inst, best[1]), time=time.time() - t0, starts=32 * k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", choices=PROBLEMS[1:], default="supply")
    ap.add_argument("--returns", default=RETURNS)
    ap.add_argument("--keel", default=KEEL)
    ap.add_argument("--part", default="0/1", help="i/m: the instances i, i+m, i+2m, ...")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    read = lambda f, part=None: {
        e["name"]: e for e in map(json.loads, open(os.path.join(ROOT, "results", f))) if part in (None, e.get("part"))
    }
    stored, cone = read(a.problem + ".jsonl"), not a.problem.startswith("classification")
    more = (
        [read(f"multistart_{a.problem}.jsonl", q) for q in ("second", "third", "fourth")]
        if cone and a.problem != "supply_new"
        else []
    )
    i, m = map(int, a.part.split("/"))
    for par, build in instances(a.problem, returns=a.returns, keel_file=a.keel)[i::m][: a.limit]:
        inst, s = build(), par["seed"]
        e = stored[inst.name]
        hinge, ccp = relaxation(inst)
        runs = [multistart(inst, s, "failures")]
        if cone:
            runs.append(multistart(inst, 1000 + s, "smallest"))
            if a.compare and not more:  # supply_new: one run with batches of both types
                runs.append(multistart(inst, 5000 + s, batches=e["MS"]["starts"] // 32 - 2))
            elif a.compare:
                runs += [
                    multistart(inst, base + s, batches=q[inst.name]["starts"] // 32) for base, q in zip((5000, 7000), more[1:])
                ]
            else:
                left = e["net"]["time"] - sum(r["time"] for r in runs)
                runs.append(multistart(inst, 5000 + s, seconds=max(0.0, left)))
        best = max(r["value"] for r in runs)
        line = f"{inst.name}: HINGE {hinge['value']:.4f}, CCP {ccp['value']:.4f}, MS {best:.4f} ({sum(r['starts'] for r in runs)} starts)"
        if a.compare:
            values = [e["MS"]["value"]] + [q[inst.name]["value"] for q in more]
            d = [abs(hinge["value"] - e["HINGE"]["value"]), abs(ccp["value"] - e["CCP"]["value"]), abs(best - max(values))]
            line += " | differences from the stored values: " + ", ".join(f"{v:.1e}" for v in d)
        print(line, flush=True)
