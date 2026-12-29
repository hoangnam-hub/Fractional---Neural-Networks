"""Training of FlipFormer (Algorithm 1 of the paper). Only simulated instances are used; the labels are computed by the solver.

    python experiments/train_flipformer.py --hours 4 --out my_network.pt          (final network: seed 0, 4 hours, RTX 5050)
    python experiments/train_flipformer.py --hours 0.1 --out test.pt              (short test, also without graphics card)

The networks of Table 10: --hours 2 --seed 1 (second training run); --hours 2 --no-angles; and for the small network
--hours 0.7 --device cpu --dim 64 --layers 3 --nmax 250 --Nmax 50 --lr 2e-3 --grad 12.
A run that stops continues from its last checkpoint (OUT.ckpt) when the same command is started again.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.search import FlipFormer
from poe.training import TH, loss_terms, walk

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hours", type=float, default=4.0)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="flipformer_new.pt")
ap.add_argument("--dim", type=int, default=96)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--no-angles", action="store_true")
ap.add_argument("--nmax", type=int, default=450, help="largest number of assets")
ap.add_argument("--Nmax", type=int, default=300, help="largest number of data points")
ap.add_argument("--inst", type=int, default=0, help="instances per batch (0: 160 on a graphics card, 6 on a processor)")
ap.add_argument("--steps", type=int, default=10, help="search steps per instance")
ap.add_argument("--grad", type=int, default=0, help="gradient steps per batch of instances (0: 32 or 8)")
ap.add_argument("--iters", type=int, default=600, help="iterations of the batched solver")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
dev = torch.device(a.device)
gpu = dev.type == "cuda"
if gpu:
    torch.backends.cuda.matmul.allow_tf32 = True
    print("graphics card:", torch.cuda.get_device_name(0), flush=True)
budget, per_batch, grad_steps = 3600 * a.hours, a.inst or (160 if gpu else 6), a.grad or (32 if gpu else 8)
batch_size, capacity = (128, 40000) if gpu else (48, 6000)

torch.manual_seed(a.seed)
net = FlipFormer(dim=a.dim, layers=a.layers, pairs=not a.no_angles).to(dev)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
average = {k: v.detach().clone() for k, v in net.state_dict().items()}  # moving average of the weights
used, states, hist, updates = 0.0, 0, [], 0
if os.path.exists(a.out + ".ckpt"):
    ck = torch.load(a.out + ".ckpt", map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"])
    opt.load_state_dict(ck["opt"])
    average, used, states, hist = ck["average"], ck["used"], ck["states"], ck["hist"]
    print(f"continuing: {used / 3600:.2f} h done, {states} states", flush=True)


def collect(rng, I, N, n, r1, steps, policy):
    """states of a search that moves to the flip preferred by the network with probability `policy`, otherwise to the best one"""

    def choose(X, C, g, cand):
        s = net(X, C).masked_fill(~cand, -1e9)
        return torch.where(torch.rand(len(g), device=dev) < policy, s.argmax(1), g.argmax(1))

    out = []
    for X, C, g, cand, valid, _ in walk(rng, I, N, n, r1, steps, choose, a.iters, dev):
        out.append([v[valid].half().cpu() if v.is_floating_point() else v[valid].cpu() for v in (X, C, g, cand)])
    return [torch.cat(v) for v in zip(*out)]


@torch.no_grad()
def validate(sets):
    """share of the best gain for the first flip and the best of the first eight flips: network, then simple rule"""
    m = FlipFormer(**net.cfg).to(dev)
    m.load_state_dict(average)
    m.eval()
    res = {}
    for N, (X, C, g, cand) in sets.items():
        s = torch.cat([m(x.to(dev).float(), c.to(dev).float()).cpu() for x, c in zip(X.split(256), C.split(256))])
        g = g.float()
        has = g.max(1).values > TH
        best = g.max(1).values.clamp_min(1e-9)
        f = lambda s, k: float((g.gather(1, s.masked_fill(~cand, -1e9).topk(k, 1).indices).max(1).values / best)[has].mean())
        rule = -X[..., 1].float()
        res[N] = [round(v, 3) for v in (f(s, 1), f(s, 8), f(rule, 1), f(rule, 8))]
    return res


def save(path, **extra):
    torch.save(dict(cfg=net.cfg, model=average, hist=hist, args=vars(a), states=states, **extra), path + ".tmp")
    os.replace(path + ".tmp", path)


net.eval()
torch.manual_seed(11)  # fixed validation states
rng = np.random.default_rng(987654321)
validation = {}
for N in (50, 100, 300) if gpu else (50,):
    few = max(2, (8 if gpu else 3) * 50 // N) if N > 100 else (8 if gpu else 3)
    sets = [collect(rng, few, N, n, r1, 8, 0.0) for n in ((100, 300) if gpu else (100,)) for r1 in (True, False)]
    validation[N] = [torch.cat(v) for v in zip(*sets)]
torch.manual_seed(a.seed + 13 + states)
rng, buffer = np.random.default_rng(1000 * a.seed + 7 + states), {}
start = last_save = last_print = time.time()
losses = []
while used + time.time() - start < budget:
    frac = (used + time.time() - start) / budget
    N = int(rng.choice([v for v in (50, 50, 75, 100, 100, 125, 150, 200, 300) if v <= a.Nmax]))
    n, r1 = int(np.exp(rng.uniform(math.log(50), math.log(a.nmax)))), bool(rng.random() < 0.5)
    I = max(2, int(per_batch * min(1.0, 50 * 200 / (N * n) * (1.0 if r1 else 0.6) * 2)))
    net.eval()
    try:
        D = collect(rng, I, N, n, r1, a.steps, 0.5)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        per_batch = max(4, per_batch // 2)
        print(f"memory full: {per_batch} instances per batch", flush=True)
        continue
    states += len(D[0])
    keep = min(capacity // 6, int(5e8 / (6 * N * N)))
    buffer[N] = [torch.cat([x, y])[-keep:] for x, y in zip(buffer[N], D)] if N in buffer else D
    net.train()
    for q in opt.param_groups:  # warm-up, then cosine decay
        q["lr"] = a.lr * min(1.0, frac / 0.02 + 0.05) * (0.5 * (1 + math.cos(math.pi * frac)) + 0.02)
    for _ in range(grad_steps):
        B = buffer[int(rng.choice(list(buffer)))]
        i = torch.randint(len(B[0]), (min(batch_size, len(B[0])),))
        X, C, g, cand = [v[i].to(dev) for v in B]
        useful, ranking = loss_terms(net(X.float(), C.float()), g.float(), cand)
        loss = useful + 0.5 * ranking
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        updates += 1
        d = min(0.998, (1 + updates) / (10 + updates))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                average[k].mul_(d).add_(v, alpha=1 - d)
    now = time.time()
    if now - last_save > 60:
        last_save = now
        save(a.out + ".ckpt", net=net.state_dict(), opt=opt.state_dict(), average=average, used=used + now - start)
    if now - last_print > max(30, budget / 60):
        last_print, v = now, validate(validation)
        hist.append(dict(h=(used + now - start) / 3600, states=states, loss=float(np.mean(losses[-200:])), val=v))
        save(a.out)
        print(f"{(used + now - start) / 60:6.1f} min | {states} states | loss {np.mean(losses[-200:]):.3f} | {v}", flush=True)
hist.append(dict(h=a.hours, states=states, loss=float(np.mean(losses[-200:])) if losses else 0.0, val=validate(validation)))
save(a.out)
print(
    f"finished: {states} states, validation {hist[-1]['val']} (network: first flip, first eight; rule: the same), saved in {a.out}"
)
