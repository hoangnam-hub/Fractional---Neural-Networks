"""Method ONE-SHOT (Table 17): the mixed-integer model R3-Q of Theorem 3, solved by Gurobi without bisection.

    python experiments/exact_one_shot.py --returns data/monthly_returns.csv             (30 instances, needs a full Gurobi licence)
    python experiments/exact_one_shot.py --test                                         (one small simulated instance)

The known decision of Theorem 3 is that of the convex relaxation after the concave-convex procedure; no result of Neural Set Search
is used. Paper: 16 threads, tolerance 0.01, 3600 s per instance. For r = 1 the constant M_k uses the norm of (-z)^+, which is at
least the norm of the projection on the cone (Proposition 1(iii) with a = 0), so it is valid.
One JSON line per instance is added to output/exact_one_shot.jsonl; finished instances are skipped.
"""

import argparse
import json
import os
import sys
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.data import Instance, simulated_returns
from poe.dca import DCA
from poe.evaluator import certified_value
from poe.instances import RETURNS, instances

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--seeds", default="1")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--limit", type=float, default=3600.0, help="seconds per instance")
ap.add_argument("--only", default="", help="only the instances whose name contains this text")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()


def solve(inst, par):
    dca = DCA(inst)
    known = certified_value(dca.refine(dca.hinge_start())[0], inst)
    scale = 1.0 / np.std(inst.Xi)
    Zs, theta, gamma = [Z * scale for Z in inst.Zs()], inst.theta * scale, inst.gamma * scale
    n, N, V = inst.n, inst.N, 1.0 - known + 1e-6
    radius = V / theta  # theta*||u|| <= Phi(u) <= V at an optimal point
    m = gp.Model()
    m.Params.OutputFlag, m.Params.Threads, m.Params.TimeLimit = 0, a.threads, a.limit
    m.Params.MIPGapAbs, m.Params.MIPGap, m.Params.IntFeasTol = 0.01, 0.0, 1e-7
    u, q = m.addMVar(n, lb=0.0, ub=radius), m.addVar(ub=radius)
    w, s = m.addMVar(N, ub=1.0), m.addMVar(N, vtype=GRB.BINARY)
    m.addConstr(u @ u <= q * q)
    m.addConstr(s.sum() <= int(np.floor(V * N + 1e-9)))
    m.addConstr(w <= 1 - s)
    for Z in Zs:
        M = 1.0 + radius * np.linalg.norm(np.minimum(Z, 0.0), axis=1)
        m.addConstr(w + M * s >= 1.0 - Z @ u)
    if inst.r >= 1:
        m.addConstr(gamma @ u >= 0.0)
    m.setObjective(theta * q + (w.sum() + s.sum()) / N, GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    e = dict(name=inst.name, **par, known=known, time=time.time() - t0, upper=float(1.0 - m.ObjBound))
    e.update(proven=m.Status == GRB.OPTIMAL, value=None, x=None)
    if m.SolCount and u.X.sum() > 1e-9:
        x = np.maximum(u.X, 0.0)
        x /= x.sum()
        e.update(value=float(certified_value(x, inst)), x=[float(v) for v in x])
    return e


if a.test:
    e = solve(Instance(simulated_returns(np.random.default_rng(1), 20, 15), 0.1, 0.01, name="test"), {})
    print({k: v for k, v in e.items() if k != "x"})
    sys.exit()
out = os.path.join(ROOT, "output", "exact_one_shot.jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(line)["name"] for line in open(out)} if os.path.exists(out) else set()
for par, build in instances("ratio", returns=a.returns):
    inst = build()
    if par["N"] not in (50, 100) or str(par["seed"]) not in a.seeds.split(",") or inst.name in done or a.only not in inst.name:
        continue
    e = solve(inst, par)
    with open(out, "a") as fh:
        fh.write(json.dumps(e) + "\n")
    print({k: v for k, v in e.items() if k != "x"}, flush=True)
