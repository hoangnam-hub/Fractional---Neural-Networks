"""Runs Neural Set Search on the instances of the paper.

    python experiments/run_nss.py --problem supply --order net --limit 3 --compare

--problem  ratio | safety_first | supply | classification_digits_cancer | classification_keel
           (ratio and safety_first need data/monthly_returns.csv, classification_keel needs the KEEL file: data/README.md)
--order    net (network) | rule (margin closest to zero first) | random
--compare  compares each value with the stored one (same tolerance as in the paper: 1e-4)
--part     i/m runs the instances i, i+m, i+2m, ... so that several processes can share the work

One JSON line per instance is added to output/<problem>_<order>.jsonl; finished instances are skipped.
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.instances import KEEL, PROBLEMS, RETURNS, instances
from poe.nss import load_network, neural_set_search

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--problem", choices=PROBLEMS, default="ratio")
ap.add_argument("--order", choices=("net", "rule", "random"), default="net")
ap.add_argument("--network", default=os.path.join(ROOT, "networks", "flipformer.pt"))
ap.add_argument("--single-flips", action="store_true", help="8 single flips per step instead of 4 flips and 4 blocks")
ap.add_argument("--theta", type=float, default=None, help="other radius (default: the radius of the paper)")
ap.add_argument("--budget", type=int, default=200, help="number B of sets settled by the search")
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--keel", default=KEEL)
ap.add_argument("--part", default="0/1")
ap.add_argument("--limit", type=int, default=None, help="only the first instances")
ap.add_argument("--only", default="", help="only the instances whose name contains this text")
ap.add_argument("--out", default=None)
ap.add_argument("--compare", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)  # as in the paper: one core

tag = ("single_flips_" if a.single_flips else "") + (f"theta{a.theta:g}_" if a.theta else "")
label = (
    a.order
)  # name of the results: another network has its own file (for example networks/study/linear.pt -> linear)
if a.order == "net" and os.path.basename(a.network) != "flipformer.pt":
    label = os.path.splitext(os.path.basename(a.network))[0]
out = a.out or os.path.join(ROOT, "output", f"{a.problem}_{tag}{label}.jsonl")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
done = {json.loads(line)["name"] for line in open(out)} if os.path.exists(out) else set()
stored = {}
if a.compare:
    name = "ratio/other_radii" if a.theta else f"ratio/{tag}{label}" if a.problem == "ratio" else a.problem
    if not os.path.exists(os.path.join(ROOT, "results", name + ".jsonl")) or (
        label != a.order and a.problem != "ratio"
    ):
        sys.exit(f"no stored results for the network {label} on this problem: run again without --compare")
    with open(os.path.join(ROOT, "results", name + ".jsonl")) as fh:
        L = [json.loads(line) for line in fh]
    if a.theta:
        L = [e for e in L if e["theta"] == a.theta and e["order"] == a.order]
    stored = {e["name"]: e if a.problem == "ratio" else e[a.order] for e in L}

order = load_network(a.network) if a.order == "net" else a.order
i, m = map(int, a.part.split("/"))
count = 0
largest = 0.0
for par, build in instances(a.problem, theta=a.theta, returns=a.returns, keel_file=a.keel)[i::m]:
    if a.limit is not None and count >= a.limit:
        break
    inst = build()
    if a.only not in inst.name:
        continue
    count += 1
    if inst.name in done and not a.compare:
        continue
    res = neural_set_search(inst, order, seed=par["seed"], budget=a.budget, blocks=0 if a.single_flips else 4)
    line = f"{inst.name}: value {res['value']:.4f}, flip gap {res['gap']:.1e}, {res['time']:.1f} s"
    if inst.name in stored:
        diff = abs(res["value"] - stored[inst.name]["value"])
        largest = max(largest, diff)
        line += f" | stored {stored[inst.name]['value']:.4f}, difference {diff:.1e}"
    print(line, flush=True)
    if inst.name not in done:
        with open(out, "a") as fh:
            fh.write(json.dumps(dict(name=inst.name, **par, **{**res, "x": [float(v) for v in res["x"]]})) + "\n")
if stored:
    print(f"{count} instances, largest difference {largest:.1e}")
