"""What is gained by the moves that the search really tries? (Section 4.2, realized improvement on held-out states.)

    python network_study/moves.py collect PART SECONDS      ->  network_study/held_out_PART.pt
    python network_study/moves.py evaluate                  ->  output/moves.json

collect: states of new simulated ratio instances (seeds not used elsewhere), met by a search that moves to the best flip or to a
random candidate, so that no trained network takes part. Each state with at least one useful flip is stored with the problem.
evaluate: for each ranking and each state, the best value improvement of
  one     the first flip of the ranking
  four    the first four flips
  eight   the first eight flips (measure used for the training curves)
  moves   the moves of Algorithm 2: the first four flips and the blocks of the 2, 4, 8 and 16 first candidates
divided by the largest improvement of a single flip in this state (a block can exceed 1). The averages are weighted by this largest
improvement, i.e., they are ratios of mean improvements.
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
sys.path.insert(0, ROOT)
from poe.networks import load_network
from poe.search import GAIN, settle
from poe.training import TH, walk

torch.set_num_threads(1)


def collect(part, seconds):
    rng, t0, out, inst = np.random.default_rng(616000 + part), time.time(), [], 0
    torch.manual_seed(616000 + part)

    def choose(X, C, g, cand):
        I, N = g.shape
        return torch.where(torch.rand(I) < 0.5, (torch.rand(I, N) * cand).argmax(1), g.argmax(1))

    while time.time() - t0 < seconds:
        N, r1 = 50 if rng.random() < 0.5 else 100, bool(rng.random() < 0.5)
        n = int(np.exp(rng.uniform(np.log(50), np.log(450))))
        states = list(walk(rng, 1, N, n, r1, 8, choose))
        inst += 1
        for j in rng.choice(8, 3, replace=False):  # three states of each instance
            X, C, g, cand, valid, (data, val, u, al, S) = states[j]
            if bool(valid[0]) and float(g.max()) > TH:
                out.append(
                    dict(X=X, C=C, g=g, cand=cand, data=data, val=val, u=u, al=al, S=S, inst=inst + 10**6 * part)
                )
    torch.save(out, os.path.join(HERE, f"held_out_{part}.pt"))
    print(part, "instances", inst, "states", len(out))


@torch.no_grad()
def improvement(s, order):
    """best value improvement of the first 1, 4, 8 flips and of the moves of Algorithm 2 for one ranking of the candidates"""
    g = s["g"][0] / GAIN
    f = lambda m: float(g[order[:m]].max())
    S, T = s["S"][0], []
    for b in (2, 4, 8, 16):
        if b <= len(order) // 2:
            t = S.clone()
            t[order[:b]] = ~t[order[:b]]
            T.append(t)
    block = 0.0
    if T:
        Z, gam, th, p, _, pos = s["data"]
        T, k = torch.stack(T)[None], len(T)
        u, al = s["u"][:, None].expand(1, k, -1).clone(), s["al"][:, None].expand(1, k, -1, -1).clone()
        block = max(
            0.0,
            float(s["val"][0]) - float(settle(Z, gam, th, p, T, u, al, pos, iters=600, rounds=2, tol=3e-4)[0].min()),
        )
    return f(1), f(4), f(8), max(f(4), block)


def load_scores():
    """rankings to compare: the networks of network_study/runs, the final network, the simple rule and the random order"""
    files = sorted(glob.glob(os.path.join(HERE, "runs", "*_s?.pt")))
    nets = {os.path.basename(f)[:-3]: load_network(f) for f in files}
    nets["final"] = load_network(os.path.join(ROOT, "networks", "flipformer.pt"))
    scores = {k: (lambda s, net=net: net(s["X"], s["C"])[0]) for k, net in nets.items()}
    scores["rule"] = lambda s: -s["X"][0, :, 1]
    scores["random"] = lambda s: torch.rand(s["X"].shape[1], generator=torch.Generator().manual_seed(s["number"]))
    return scores


def shares(s):
    """for each ranking, the four improvements divided by the best improvement of a single flip"""
    global SCORES
    if "SCORES" not in globals():
        SCORES = load_scores()
    best, out = float(s["g"].max()) / GAIN, {}
    with torch.no_grad():
        for k, f in SCORES.items():
            order = f(s).masked_fill(~s["cand"][0], -1e9).argsort(descending=True)[: int(s["cand"].sum())]
            out[k] = [round(v / best, 5) for v in improvement(s, order)]
    return out


def evaluate():
    states = [
        s for f in sorted(glob.glob(os.path.join(HERE, "held_out_*.pt"))) for s in torch.load(f, weights_only=False)
    ]
    for i, s in enumerate(states):
        s["number"] = i
    torch.multiprocessing.set_sharing_strategy("file_system")
    with torch.multiprocessing.Pool(os.cpu_count()) as pool:
        R = pool.map(shares, states, chunksize=8)
    out = {k: [r[k] for r in R] for k in R[0]}
    group, gain = [s["inst"] for s in states], [round(float(s["g"].max()) / GAIN, 7) for s in states]
    with open(os.path.join(ROOT, "output", "moves.json"), "w") as fh:
        json.dump(dict(states=len(states), instances=len(set(group)), group=group, gain=gain, share=out), fh)
    for k, v in out.items():
        print(f"{k:28s}", " ".join(f"{x:.3f}" for x in np.average(v, 0, weights=gain)))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("collect", "evaluate"):
        sys.exit(__doc__)
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    collect(int(sys.argv[2]), float(sys.argv[3])) if sys.argv[1] == "collect" else evaluate()
