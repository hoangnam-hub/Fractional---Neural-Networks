"""Value of the search after 20 sets for one or several networks (no scan, no final checks): Tables 8 and 10.

    python experiments/value20.py --networks networks/flipformer_small.pt networks/study/linear.pt --problem ratio
    python experiments/value20.py --networks networks/study/whole_change_flip1.pt --moves 1,2,3,4,6,8,12,16

--moves    sizes of the blocks tried at each step; default: the moves of Algorithm 2
One JSON line per instance is added to output/value20/<problem>_<network>.jsonl; finished instances are skipped.
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.instances import KEEL, PROBLEMS, RETURNS, instances
from poe.networks import load_network
from poe.search import rule_net, set_search

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--networks", nargs="+", required=True)
ap.add_argument("--problem", choices=PROBLEMS, default="ratio")
ap.add_argument("--moves", default=None)
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--keel", default=KEEL)
ap.add_argument("--part", default="0/1", help="i/m: the instances i, i+m, i+2m, ...")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default=os.path.join(ROOT, "output", "value20"))
a = ap.parse_args()
torch.set_num_threads(1)
os.makedirs(a.out, exist_ok=True)
moves, (i, m) = a.moves and [int(k) for k in a.moves.split(",")], map(int, a.part.split("/"))
L = instances(a.problem, returns=a.returns, keel_file=a.keel)[i::m][: a.limit]
for path in a.networks:
    net, name = load_network(path), os.path.basename(path)[:-3]
    out = os.path.join(a.out, f"{a.problem}_{name}" + (f"_{i}" if m > 1 else "") + ".jsonl")
    done = {json.loads(line)["name"] for line in open(out)} if os.path.exists(out) else set()
    total = 0.0
    for par, build in L:
        inst, trace = build(), []
        if inst.name in done:
            continue
        start = inst.start() if hasattr(inst, "start") else None
        set_search(inst, rule_net(net), budget=24, seed=par["seed"], x0=start, trace=trace, ks=moves)
        v = 1 - min(value for sets, value in trace if sets <= 20)
        total += v
        with open(out, "a") as fh:
            fh.write(json.dumps(dict(name=inst.name, n=inst.n, N=inst.N, v20=v)) + "\n")
    print(
        f"{name}: {len(L)} instances of {a.problem}, mean value after 20 sets of the new runs {total / max(1, len(L) - len(done)):.4f}"
    )
