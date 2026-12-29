"""Training of the network that predicts the portfolio itself, used by the method NP (Section 4.1).

    python experiments/train_portfolio_network.py --out my_portfolio_network.pt          (network of the paper, processor)

The network is trained on simulated instances with up to 200 assets. The loss is the exact worst-case probability of failure of its own
outputs: no solved instance and no real data are used. The schedule is given in steps, and the batch of a step depends only on the seed and
on the index of the step. The run stops after --chunk-min minutes and continues when the same command is started again.
"""

import argparse, math, os, time
import sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poe.data import simulated_returns
from poe.evaluator import V_torch
from poe.model import build

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--axes", default="both")
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--steps", type=int, default=6400)
ap.add_argument("--chunk-min", type=float, default=600.0)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--cfg", default="48,4,4,16")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-max", type=int, default=200)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
CFG = dict(zip(("dim", "heads", "layers", "candidates"), map(int, a.cfg.split(","))))
CFG["axes"] = a.axes
BATCH, LR, N_RANGE, n_RANGE = 12, a.lr, (30, 60), (20, 60)
if a.axes == "mlp":  # fully connected baseline: one size only (50 x 50)
    CFG = dict(arch="mlp", N=50, n=50, hidden=512, depth=3, candidates=CFG["candidates"])
    N_RANGE, n_RANGE = (50, 50), (50, 50)
model = build(CFG)
opt = torch.optim.Adam(model.parameters(), lr=LR)
step, hist, elapsed0 = 0, [], 0.0
if os.path.exists(a.out):
    ck = torch.load(a.out, map_location="cpu")
    assert ck["cfg"] == CFG and ck["train"]["alpha"] == a.alpha and ck["train"]["steps"] == a.steps
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    step, hist, elapsed0 = ck["step"], ck["hist"], ck["elapsed"]


def batch(step):
    rng = np.random.default_rng([20261218, step] if a.seed == 0 else [20261218, a.seed, step])  # depends on seed and step only
    N, n, B = int(rng.integers(*N_RANGE, endpoint=True)), int(rng.integers(*n_RANGE, endpoint=True)), BATCH
    if a.n_max > n_RANGE[1] and a.axes != "mlp":  # wider instances: n log-uniform up to --n-max, smaller batches
        n = int(round(math.exp(rng.uniform(math.log(n_RANGE[0]), math.log(a.n_max)))))
        B = int(max(1, min(BATCH, 2.6e6 // (N * n * n))))  # cost of a step at most that of a batch of 12 at N = n = 60
    Xi = np.stack([simulated_returns(rng, N, n) for _ in range(B)])
    r = 10.0 ** rng.uniform(-2, 0, size=B)
    r[rng.random(B) < 0.15] = 1.0
    theta = Xi.std(axis=(1, 2)) * 10.0 ** rng.uniform(-1.5, -0.5, size=B)
    f = lambda v: torch.tensor(v, dtype=torch.float32)
    Xi = f(Xi)
    return Xi, Xi.mean(dim=1), f(r), f(theta)


def save():
    torch.save(
        dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            cfg=CFG,
            step=step,
            hist=hist,
            elapsed=elapsed0 + time.time() - t0,
            train=dict(
                alpha=a.alpha,
                steps=a.steps,
                threads=a.threads,
                protocol="steps",
                lr=a.lr,
                seed=a.seed,
                n_max=a.n_max,
            ),
        ),
        a.out,
    )


t0 = t_save = time.time()
while step < a.steps and time.time() - t0 < a.chunk_min * 60:
    frac = step / a.steps
    T = 0.3 * (1 - frac) + 0.02
    for g in opt.param_groups:
        g["lr"] = LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
    Xi, gam, r, th = batch(step)
    x = model(Xi, gam, r, th)
    V, loss = V_torch(x, Xi, gam, r, th)
    smooth = -T * torch.logsumexp(-loss / T, dim=1) + T * math.log(loss.shape[1])
    obj = smooth.mean() + a.alpha * loss.mean()
    opt.zero_grad()
    obj.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1
    hist.append((step, V.min(dim=1).values.mean().item()))
    if time.time() - t_save > 60:  # a checkpoint every minute, so that an interruption loses little
        save()
        t_save = time.time()
save()
h = np.array(hist[-200:])
print(
    f"{os.path.basename(a.out)}: step {step}/{a.steps} | {elapsed0 + time.time() - t0:.0f} s in total | weights {sum(p.numel() for p in model.parameters()):,}"
    f" | mean value of the best candidate, last 200 batches: {1 - h[:, 1].mean():.4f}" + (" | DONE" if step >= a.steps else "")
)
