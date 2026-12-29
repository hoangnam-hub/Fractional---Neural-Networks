"""Classification with many more features than examples (Section 4.5): 512 random ReLU features of the 45 pairs of digits, N = 100,
20 % of the labels reversed. The search is compared, before Steps 4 and 5, with the multi-start concave-convex procedure that has
the same computing time.

    python experiments/many_features.py --theta 0.1 --limit 3 --compare

With --compare, the number of starts of the stored run is used instead of the time.
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from references import multistart

from poe.cls import make, pairs
from poe.nss import load_network, neural_set_search

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--theta", type=float, choices=(0.1, 0.5), default=0.1)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--compare", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
net = load_network(os.path.join(ROOT, "networks", "flipformer.pt"))
with open(os.path.join(ROOT, "results", f"classification_many_features_theta{a.theta}.jsonl")) as fh:
    stored = {e["name"]: e for e in map(json.loads, fh)}
for label, X, y in pairs("digits")[: a.limit]:
    inst = make(label, X, y, 100, 0.2, a.theta, 1, feats=512)
    r = neural_set_search(inst, net, checks=False, certificate=False)
    e = stored[inst.name]
    if a.compare:
        m = multistart(inst, 4242, batches=e["ms"]["starts"] // 32)
    else:
        m = multistart(inst, 4242, seconds=r["time"])
    line = f"{inst.name}: NSS {r['value']:.4f}, multi-start {m['value']:.4f} ({m['starts']} starts)"
    if a.compare:
        d = abs(r["value"] - e["net"]["value"]), abs(m["value"] - e["ms"]["value"])
        line += f" | differences from the stored values {d[0]:.1e}, {d[1]:.1e}"
    print(line, flush=True)
