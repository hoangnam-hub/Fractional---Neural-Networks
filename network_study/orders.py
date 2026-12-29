"""Do the two terms of the loss order the candidates differently? (Section 4.2)

    python network_study/orders.py        ->  output/orders.json

On the held-out states of moves.py: share of the pairs of candidates that are ordered differently by two networks. The networks trained with
the first term only (flip_useful) and with the second term only (flip_ranking) are compared for the same seed; two seeds of the same loss give
the level that is due to the training alone."""

import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from poe.networks import load_network

if len(sys.argv) > 1:
    sys.exit(__doc__)
os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
torch.set_num_threads(1)
states = [s for f in sorted(glob.glob(os.path.join(HERE, "held_out_*.pt"))) for s in torch.load(f, weights_only=False)]
nets = {
    (k, s): load_network(os.path.join(HERE, "runs", f"flip_{k}_s{s}.pt"))
    for k in ("useful", "ranking")
    for s in (0, 1, 2)
}
pairs = {
    "different terms": [(("useful", s), ("ranking", s)) for s in (0, 1, 2)],
    "first term, two seeds": [(("useful", s), ("useful", t)) for s, t in ((0, 1), (0, 2), (1, 2))],
    "second term, two seeds": [(("ranking", s), ("ranking", t)) for s, t in ((0, 1), (0, 2), (1, 2))],
}
R = {k: [[], []] for k in pairs}
with torch.no_grad():
    for s in states:
        c = s["cand"][0]
        o = {k: net(s["X"], s["C"])[0][c].numpy() for k, net in nets.items()}
        i, j = np.triu_indices(int(c.sum()), 1)
        for k, L in pairs.items():
            for a, b in L:
                R[k][0].append(float(np.mean((o[a][i] - o[a][j]) * (o[b][i] - o[b][j]) < 0)))
                R[k][1].append(float(o[a].argmax() != o[b].argmax()))
out = {k: dict(pairs=float(np.mean(v[0])), first=float(np.mean(v[1]))) for k, v in R.items()}
with open(os.path.join(ROOT, "output", "orders.json"), "w") as fh:
    json.dump(dict(states=len(states), **out), fh, indent=1)
print(json.dumps(out, indent=1))
