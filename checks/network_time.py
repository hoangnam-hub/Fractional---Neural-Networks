"""Share of the computing time of the search that is spent in the forward passes of FlipFormer (Section 4.4).

    python checks/network_time.py --limit 60        (reward-to-risk ratio, needs data/monthly_returns.csv)

The results are written to output/network_time.json; those of the paper are in results/network_study/network_time.json."""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.instances import RETURNS, instances
from poe.nss import load_network
from poe.search import rule_net, set_search

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--limit", type=int, default=60)
a = ap.parse_args()
torch.set_num_threads(1)
net, spent, out = load_network(os.path.join(ROOT, "networks", "flipformer.pt")), [0.0], []
rank = rule_net(net)


def timed(*state):
    t = time.perf_counter()
    scores = rank(*state)
    spent[0] += time.perf_counter() - t
    return scores


for k, (_, build) in enumerate(instances("ratio", returns=a.returns)[: a.limit]):
    inst = build()
    if k == 0:
        set_search(inst, timed)  # warm-up
    spent[0], t = 0.0, time.perf_counter()
    set_search(inst, timed)
    total = time.perf_counter() - t
    out.append(dict(name=inst.name, N=inst.N, n=inst.n, search=round(total, 3), network=round(spent[0], 4)))
    print(f"{inst.name}: search {total:.2f} s, forward passes {100 * spent[0] / total:.1f} %", flush=True)
os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
with open(os.path.join(ROOT, "output", "network_time.json"), "w") as fh:
    json.dump(out, fh, indent=1)
