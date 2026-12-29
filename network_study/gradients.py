"""How the training algorithms treat the parts of FlipFormer (Section 4.2 of the paper).

    python network_study/gradients.py          ->  output/training.json   (stored copy: results/network_study/training.json)

1. Root mean square of the gradient of the loss at the start of the training, for the weights of the angle bias and for those of the
   queries, keys and values (3 random initializations, 10 mini-batches of 64 training states each).
2. Relative change of these weights during the training, |w_end - w_start| / |w_start|, for all the runs network_study/runs/opt_*.pt
   made by study.py (the start is recomputed from the seed).
3. Quantiles of the best gain of a state, over all the labeled states with a useful flip.
4. Latency of one forward pass of the final network on one processor core (median of 100 passes, in milliseconds).
"""

import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from poe.networks import build
from poe.nss import load_network
from poe.search import GAIN
from study import TH, load, loss_fn

PARTS = {"angle bias": "b.", "queries, keys, values": "q.", "feed-forward": "m.", "embedding": "inp."}


def part(d, prefix):
    return torch.cat([v.flatten() for k, v in d.items() if k.startswith(prefix)])


splits = load()
train = splits[0][100]
rms = {name: [] for name in PARTS}
for seed in range(3):
    torch.manual_seed(seed)
    net, rng = build("flip"), np.random.default_rng(seed)
    for _ in range(10):
        i = torch.tensor(rng.integers(len(train[0]), size=64))
        X, C, g, cand = [v[i] for v in train]
        net.zero_grad()
        loss_fn(net(X, C), g, cand).backward()
        grads = {k: p.grad for k, p in net.named_parameters()}
        for name, prefix in PARTS.items():
            rms[name].append(float(part(grads, prefix).pow(2).mean()))
gradient = {name: float(np.sqrt(np.mean(v))) for name, v in rms.items()}

best = torch.cat([part_[N][2].max(1).values for part_ in splits for N in (50, 100)])
best = best[best > TH] / GAIN
gains = {str(q): float(torch.quantile(best, q)) for q in (0.05, 0.5, 0.95)}

change = {}
for f in sorted(glob.glob(os.path.join(HERE, "runs", "opt_*.pt"))):
    r = torch.load(f, map_location="cpu", weights_only=False)
    torch.manual_seed(r["seed"])
    start = build("flip").state_dict()
    move = {
        name: float((part(r["model"], q) - part(start, q)).norm() / part(start, q).norm()) for name, q in PARTS.items()
    }
    change[os.path.basename(f)[:-3]] = dict(opt=r["opt"], lr=r["lr"], seed=r["seed"], **move)

torch.set_num_threads(1)
final, latency = load_network(os.path.join(ROOT, "networks", "flipformer.pt")), {}
with torch.no_grad():
    for N in (50, 100, 300):
        X, C, t = torch.randn(1, N, 12), torch.rand(1, N, N, 3), []
        for _ in range(120):
            begin = time.perf_counter()
            final(X, C)
            t.append(1e3 * (time.perf_counter() - begin))
        latency[N] = float(np.median(t[20:]))

out = os.path.join(ROOT, "output")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "training.json"), "w") as fh:
    # updates: number of AdamW updates of the three networks trained on the graphics card (from their last checkpoints)
    updates = dict(flipformer=2848, seed1=1408, no_angles=2016)
    json.dump(dict(updates=updates, gradient=gradient, best_gain=gains, latency=latency, change=change), fh, indent=1)
print("latency (ms):", latency)
print("best gain:", gains)
print("root mean square of the gradient:", {k: f"{v:.2e}" for k, v in gradient.items()})
for k, v in change.items():
    print(f"{k:26s}", {q: round(v[q], 3) for q in PARTS})
