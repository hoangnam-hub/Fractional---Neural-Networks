"""Stability of the labels around the threshold 2e-4 (Section 4.2).

    python network_study/labels.py PART SECONDS     ->  adds lines to output/labels_PART.jsonl

For new simulated states, a sample of flips with a gain close to the threshold (between 0.5 and 2 times the threshold) and a sample
of all the candidates are solved again in double precision, with ten times more iterations and a tolerance of 1e-7."""

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.search import GAIN, settle
from poe.training import TH, walk

torch.set_num_threads(1)
if len(sys.argv) != 3 or not sys.argv[1].isdigit():
    sys.exit(__doc__)
part, seconds = int(sys.argv[1]), float(sys.argv[2])
rng, t0 = np.random.default_rng(717000 + part), time.time()
torch.manual_seed(717000 + part)
os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)


def choose(X, C, g, cand):
    I, N = g.shape
    return torch.where(torch.rand(I) < 0.5, (torch.rand(I, N) * cand).argmax(1), g.argmax(1))


def accurate(data, sets, u, al):
    """values of the sets, settled in double precision with a tolerance of 1e-7"""
    Z, gam, th, p, _, pos = [v.double() if torch.is_tensor(v) and v.is_floating_point() else v for v in data]
    k = len(sets)
    u, al = u[:, None].double().expand(1, k, -1).clone(), al[:, None].double().expand(1, k, -1, -1).clone()
    return settle(Z, gam, th, p, sets[None], u, al, pos, iters=6000, rounds=2, tol=1e-7)[0][0].numpy()


while time.time() - t0 < seconds:
    N, r1 = 50 if rng.random() < 0.5 else 100, bool(rng.random() < 0.5)
    n = int(np.exp(rng.uniform(np.log(50), np.log(450))))
    j = int(rng.integers(6))
    for t, (X, C, g, cand, valid, (data, val, u, al, S)) in enumerate(walk(rng, 1, N, n, r1, j + 1, choose)):
        if t < j or not bool(valid[0]):
            continue
        g, c = g[0] / GAIN, torch.nonzero(cand[0])[:, 0].numpy()
        gain = g.numpy()[c]
        near = c[(gain > 1e-4) & (gain < 4e-4)]
        pick = [(int(k), "near") for k in rng.permutation(near)[:8]] + [(int(k), "all") for k in rng.permutation(c)[:8]]
        T = S[0][None].repeat(len(pick) + 1, 1)
        for q, (k, _) in enumerate(pick):
            T[q, k] = ~T[q, k]
        v = accurate(data, T, u, al)
        with open(os.path.join(ROOT, "output", f"labels_{part}.jsonl"), "a") as fh:
            for q, (k, kind) in enumerate(pick):
                fh.write(
                    json.dumps(dict(kind=kind, gain=float(g[k]), accurate=float(max(0.0, v[-1] - v[q])), N=N, n=n))
                    + "\n"
                )
print("done", part)
