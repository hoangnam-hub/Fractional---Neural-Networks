"""Fixed set of labeled search states for study.py (Section 4.2): same simulated instances, labels and inputs as in the training of
the final network, but the search moves to the best flip or to a random candidate, so that no trained network takes part.

    python network_study/collect.py 0 25 ; python network_study/collect.py 1 25     ->  network_study/states_0.pt, states_1.pt

Arguments: part (0 or 1) and minutes. The two files of the paper (8,983 states, about 150 MB each) are too large for this repository. They were
collected in this way; the number of states depends on the speed of the computer.
"""

import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from poe.training import walk

if len(sys.argv) != 3 or not sys.argv[1].isdigit():
    sys.exit(__doc__)
part, minutes = int(sys.argv[1]), float(sys.argv[2])
torch.set_num_threads(1)
rng = np.random.default_rng(424200 + part)
torch.manual_seed(424200 + part)


def choose(X, C, g, cand):
    I, N = g.shape
    k = (torch.rand(I, N) * cand).argmax(1)
    return torch.where(torch.rand(I) < 0.5, k, g.argmax(1))


D, t0, count = {50: [], 100: []}, time.time(), 0
while time.time() - t0 < 60 * minutes:
    N = 50 if rng.random() < 0.6 else 100
    n = int(np.exp(rng.uniform(math.log(50), math.log(300))))
    out = [
        [v[valid] for v in (X, C, g, c)]
        for X, C, g, c, valid, _ in walk(rng, 4, N, n, bool(rng.random() < 0.5), 8, choose)
    ]
    count += 4
    d = [torch.cat(v) for v in zip(*out)]
    if len(d[0]):
        batch = torch.full(
            (len(d[0]),), count + 10**6 * part
        )  # states of the same batch stay in the same part of the split
        D[N].append([v.half() if v.is_floating_point() else v for v in d] + [batch])
torch.save(
    {N: [torch.cat([d[i] for d in v]) for i in range(5)] for N, v in D.items()}, os.path.join(HERE, f"states_{part}.pt")
)
print(f"{count} instances, states: { {N: sum(len(d[0]) for d in v) for N, v in D.items()} }, {time.time() - t0:.0f} s")
