"""Search on 40 simulated ratio instances with 200 or 300 data points (Section 4.7): value after 20 sets for the three orders.

python experiments/large_simulated.py --limit 2 --compare"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.instances import large_simulated
from poe.nss import load_network, score_function
from poe.search import set_search

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--budget", type=int, default=24)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--compare", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
orders = {"net": load_network(os.path.join(ROOT, "networks", "flipformer.pt")), "rule": "rule", "random": "random"}
with open(os.path.join(ROOT, "results", "large_simulated.jsonl")) as fh:
    stored = {e["name"]: e for e in map(json.loads, fh)}
after20 = lambda trace: 1 - min(v for sets, v in trace if sets <= 20)
for par, build in large_simulated()[: a.limit]:
    inst, line = build(), []
    for q, order in orders.items():
        trace = []
        set_search(inst, score_function(order, par["seed"]), budget=a.budget, seed=par["seed"], trace=trace)
        text = f"{q} {after20(trace):.4f}"
        if a.compare:
            text += f" (difference {abs(after20(trace) - after20(stored[inst.name][q]['trace'])):.1e})"
        line.append(text)
    print(f"{inst.name} (n = {par['n']}, N = {par['N']}, r = {par['r']}): " + ", ".join(line), flush=True)
