"""Bisection method EXACT (Table 16): Algorithm 1 of Lejeune and Nguyen (2026), our implementation in poe/exact.py.

    python experiments/exact_bisection.py --returns data/monthly_returns.csv            (90 instances, needs a full Gurobi licence)
    python experiments/exact_bisection.py --test                                        (one small simulated instance, about one minute)

One mixed-integer second-order cone program per trial level, tolerance 0.01. Paper: 16 threads, 600 s per program, 3600 s per instance.
One JSON line per instance is added to output/exact_bisection.jsonl; finished instances are skipped.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.data import Instance, simulated_returns
from poe.evaluator import certified_value
from poe.exact import algorithm1
from poe.instances import RETURNS, instances

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--solver", choices=("gurobi", "scip"), default="gurobi")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--program", type=float, default=600.0, help="seconds per mixed-integer program")
ap.add_argument("--total", type=float, default=3600.0, help="seconds per instance")
ap.add_argument("--only", default="", help="only the instances whose name contains this text")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()


def solve(inst, par):
    res = algorithm1(inst, solver=a.solver, sub_time_limit=a.program, total_time_limit=a.total, threads=a.threads)
    x = res["x"]
    keys = ("value", "upper", "proven", "n_sub", "time")
    value = None if x is None else float(certified_value(x, inst))
    return dict(
        name=inst.name, **par, **{k: res[k] for k in keys}, certified=value, x=None if x is None else [float(v) for v in x]
    )


if a.test:
    e = solve(Instance(simulated_returns(np.random.default_rng(1), 20, 15), 0.1, 0.01, name="test"), {})
    print({k: v for k, v in e.items() if k != "x"})
    sys.exit()
out = os.path.join(ROOT, "output", "exact_bisection.jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(line)["name"] for line in open(out)} if os.path.exists(out) else set()
for par, build in instances("ratio", returns=a.returns):
    inst = build()
    if par["N"] not in (50, 100) or inst.name in done or a.only not in inst.name:
        continue
    e = solve(inst, par)
    with open(out, "a") as fh:
        fh.write(json.dumps(e) + "\n")
    print({k: v for k, v in e.items() if k != "x"}, flush=True)
