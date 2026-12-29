"""Computes the stored values and certificates again from the stored decisions.

    python checks/check_results.py --problem supply --order net               (all the instances)
    python checks/check_results.py --problem classification_digits_cancer --limit 20

1. The worst-case value of each decision is computed with a second implementation, written from the definition: the adversary moves
   the closest data points into the region of failure until its budget theta is spent.
2. The certificate (Step 5) is computed again with poe/certificate.py.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.certificate import certify
from poe.instances import KEEL, PROBLEMS, RETURNS, instances

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--problem", choices=PROBLEMS, default="supply")
ap.add_argument("--order", choices=("net", "rule", "random", "linear"), default="net")
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--keel", default=KEEL)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
torch.set_num_threads(1)


def adversary(inst, x):
    """worst-case probability of success, from the definition"""
    margins = np.min([Z @ x for Z in inst.Zs()], axis=0) / np.sqrt(x @ x)
    if inst.r == 1 and inst.gamma @ x < 0:
        return 0.0
    budget, failed = inst.theta, 0.0
    for d in np.sort(np.maximum(margins, 0)):
        cost = d / inst.N
        if cost > budget:
            return 1 - failed - budget / d
        budget, failed = budget - cost, failed + 1 / inst.N
    return 0.0


name = f"ratio/{a.order}" if a.problem == "ratio" else a.problem
with open(os.path.join(ROOT, "results", name + ".jsonl")) as fh:
    stored = {e["name"]: e if a.problem == "ratio" else e[a.order] for e in map(json.loads, fh)}
difference, gap, stored_gap, count = 0.0, 0.0, 0.0, 0
for par, build in instances(a.problem, returns=a.returns, keel_file=a.keel)[: a.limit]:
    inst = build()
    e = stored[inst.name]
    x = np.array(e.get("x") or e["u"])
    c = certify(inst, x)
    difference = max(difference, abs(adversary(inst, x) - e["value"]), abs(c["value"] - e["value"]))
    gap, stored_gap, count = max(gap, c["gap"]), max(stored_gap, e["gap"]), count + 1
print(
    f"{a.problem}, order {a.order}: {count} decisions, largest difference of the values {difference:.1e}, largest flip gap {gap:.1e}"
)
print(f"(stored: {stored_gap:.1e})")
