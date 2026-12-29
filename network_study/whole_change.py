"""Networks trained to predict all the changes between the current set and the best set at once (last experiment on the
architectures in Section 4.2).

    python network_study/whole_change.py collect PART MINUTES               ->  network_study/best_sets_PART.pt
    python network_study/whole_change.py train ARCH SEED UPDATES RATE       ->  network_study/runs/whole_change_ARCH.pt

collect: states of the search on simulated ratio instances. The label of a data point is 1 if it has a different role in the best set
found by the same search. The search is guided by the linear score. train: same loss as in study.py with these labels as gains. Paper: flip1 0
600 0.003 and linear 0 3000 0.1. The trained networks are evaluated by experiments/value20.py --moves 1,2,3,4,6,8,12,16.
"""

import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from poe.data import Instance, simulated_returns
from poe.networks import build, load_network
from poe.search import set_search
from poe.training import loss_terms

torch.set_num_threads(1)


def collect(part, minutes):
    rng, D, t0, count = np.random.default_rng(777000 + part), {}, time.time(), 0
    net = load_network(os.path.join(ROOT, "networks", "study", "linear.pt"))
    while time.time() - t0 < 60 * minutes:
        N, n = int(rng.choice([50, 75, 100, 125])), int(np.exp(rng.uniform(math.log(50), math.log(450))))
        r = 1.0 if rng.random() < 0.4 else float(np.exp(rng.uniform(math.log(0.005), math.log(0.7))))
        inst = Instance(simulated_returns(rng, N, n), r, 0.01 * float(np.exp(rng.uniform(-0.7, 0.7))))
        seen = []

        def score(X, C, cand, S, t):
            seen.append((X[0].half(), C[0].half(), cand.clone(), S.clone()))
            return net(X, C)[0]

        best = torch.tensor(set_search(inst, score, budget=160, seed=int(rng.integers(1 << 30)), scan=True)[4])
        count += 1
        if best.all():
            continue
        J = list(range(min(4, len(seen))))
        if len(seen) > 4:
            J += [int(j) for j in rng.choice(np.arange(4, len(seen)), min(4, len(seen) - 4), replace=False)]
        for j in J:
            X, C, c, S = seen[j]
            D.setdefault(N, []).append((X, C, S ^ best, c, torch.tensor(count + 10**6 * part)))
    out = {N: [torch.stack([d[i] for d in v]) for i in range(5)] for N, v in D.items()}
    torch.save(out, os.path.join(HERE, f"best_sets_{part}.pt"))
    print(count, "instances", {N: len(v) for N, v in D.items()}, "states")


def train(arch, seed, updates, rate):
    P = [torch.load(f) for f in sorted(glob.glob(os.path.join(HERE, "best_sets_*.pt")))]
    data = {}
    for N in sorted({n for q in P for n in q}):
        X, C, change, cand, inst = [torch.cat([q[N][i] for q in P if N in q]) for i in range(5)]
        k = inst % 5 != 0  # one fifth of the instances is kept for tests
        data[N] = [X.float()[k], C[k], (change.float() * cand.float())[k], cand[k]]
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), build(arch)
    P, sizes = list(net.parameters()), np.array([len(v[0]) for v in data.values()], float)
    opt, average = torch.optim.AdamW(P, rate, weight_decay=1e-2), [p.detach().clone() for p in P]
    for t in range(updates):
        f = t / updates
        for q in opt.param_groups:
            q["lr"] = rate * min(1.0, f / 0.02 + 0.05) * (0.5 * (1 + math.cos(math.pi * f)) + 0.02)
        N = int(rng.choice(list(data), p=sizes / sizes.sum()))
        i = torch.tensor(rng.integers(len(data[N][0]), size=48))
        X, C, g, c = [v[i] for v in data[N]]
        useful, ranking = loss_terms(net(X, C.float()), g, c)
        opt.zero_grad()
        (useful + 0.5 * ranking).backward()
        nn.utils.clip_grad_norm_(P, 1.0)
        opt.step()
        d = min(0.998, (1 + t) / (10 + t))
        for e, p in zip(average, P):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
    for p, e in zip(P, average):
        p.data.copy_(e)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    out = os.path.join(HERE, "runs", f"whole_change_{arch}.pt")
    torch.save(dict(arch=arch, model=net.state_dict(), upd=updates, lr=rate), out)
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 6) or sys.argv[1] not in ("collect", "train"):
        sys.exit(__doc__)
    if sys.argv[1] == "collect":
        collect(int(sys.argv[2]), float(sys.argv[3]))
    else:
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]))
