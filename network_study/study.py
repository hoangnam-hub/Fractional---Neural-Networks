"""Architectures, losses and optimizers trained on the same fixed set of labeled search states (Section 4.2 of the paper).

    python network_study/study.py NAME ARCH OPTIMIZER RATE SEED UPDATES [LOSS]     ->  network_study/runs/NAME.pt

ARCH       linear, mlp, deepsets, nopairs, flip1, flip2, flip; with the ending _nodual the inputs given by the multipliers are removed
OPTIMIZER  sgd, rmsprop, adam, adamw, lbfgs, adam+lbfgs
LOSS       both (default: the loss of the paper), useful (first term only), ranking (second term only)

All the runs use the same training, validation and test states (split by instances), the same loss, and the same number of
gradients: 64 x UPDATES gradients of the loss of one state (mini-batches of 64 states; L-BFGS: batches of 1024 states, and every
evaluation of its line search is counted). Learning rate: warm-up and cosine decay. The states are made by collect.py.
"""

import sys, os, math, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from poe.networks import build
from poe.search import GAIN

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)
TH = 2e-4 * GAIN


def terms(o, g, c):
    imp = (g > TH).float()
    l1 = (
        F.binary_cross_entropy_with_logits(o, imp, reduction="none", pos_weight=torch.tensor(3.0)) * c
    ).sum() / c.sum().clamp_min(1)
    has = g.max(1).values > TH
    l2 = o.new_zeros(())
    if has.any():
        l2 = (
            -((g / g.sum(1, keepdim=True).clamp_min(1e-9)) * F.log_softmax(o.masked_fill(~c, -1e9), 1).clamp_min(-50))
            .sum(1)[has]
            .mean()
        )
    return l1, l2


WEIGHTS = {"both": (1.0, 0.5), "useful": (1.0, 0.0), "ranking": (0.0, 0.5)}


def loss_fn(o, g, c, kind="both"):
    a, b = terms(o, g, c)
    w = WEIGHTS[kind]
    return w[0] * a + w[1] * b


def load():
    P = [torch.load(os.path.join(HERE, f"states_{i}.pt")) for i in (0, 1)]
    tr, va, te = {}, {}, {}
    for N in (50, 100):
        D = [torch.cat([q[N][i] for q in P]) for i in range(5)]
        ids = D[4].unique()
        g = np.random.default_rng(5)
        perm = ids[torch.tensor(g.permutation(len(ids)))]
        t = torch.isin(D[4], perm[: len(ids) // 5])
        a = torch.isin(D[4], perm[len(ids) // 5 : 3 * len(ids) // 10])
        D = [v.float() if v.dtype == torch.float16 else v for v in D]
        tr[N] = [v[~t & ~a] for v in D[:4]]
        va[N] = [v[a] for v in D[:4]]
        te[N] = [v[t] for v in D[:4]]
    return tr, va, te


@torch.no_grad()
def evaluate(net, te):
    net.eval()
    r = {}
    allv = [[], [], []]
    L = []
    for N, (X, C, g, c) in te.items():
        o = torch.cat([net(x, k) for x, k in zip(X.split(128), C.split(128))])
        L.append((float(loss_fn(o, g, c)), len(X)))
        has = g.max(1).values > TH
        s = o.masked_fill(~c, -1e9)
        m = g.max(1).values.clamp_min(1e-9)
        for q, k in enumerate((1, 4, 8)):
            allv[q].append((g.gather(1, s.topk(k, 1).indices).max(1).values / m)[has])
    net.train()
    w = sum(b for _, b in L)
    return dict(
        loss=sum(a * b for a, b in L) / w,
        **{f"top{k}": float(torch.cat(v).mean()) for k, v in zip((1, 4, 8), allv)},
        n=int(sum(len(v) for v in allv[0])),
    )


if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    name, arch, optn, lr, seed, updates = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        float(sys.argv[4]),
        int(sys.argv[5]),
        int(sys.argv[6]),
    )
    kind = sys.argv[7] if len(sys.argv) > 7 else "both"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = load()
    net = build(arch)
    BUD = 64 * updates
    P = [p for p in net.parameters()]
    sz = {N: len(v[0]) for N, v in tr.items()}
    w = np.array([sz[50], sz[100]], float)
    w /= w.sum()

    def batch(B):
        N = int(rng.choice([50, 100], p=w))
        i = torch.tensor(rng.integers(sz[N], size=min(B, sz[N])))
        return [v[i] for v in tr[N]]

    def grad(b):
        l = loss_fn(net(b[0], b[1]), b[2], b[3], kind)
        l.backward()
        return l

    mk = {
        "sgd": lambda: torch.optim.SGD(P, lr, momentum=0.9, nesterov=True),
        "rmsprop": lambda: torch.optim.RMSprop(P, lr),
        "adam": lambda: torch.optim.Adam(P, lr),
        "adamw": lambda: torch.optim.AdamW(P, lr, weight_decay=1e-2),
        "lbfgs": lambda: torch.optim.LBFGS(P, lr, max_iter=20, history_size=20, line_search_fn="strong_wolfe"),
    }
    adam_share = {"adam+lbfgs": 0.7}.get(optn, 1.0)
    opt = mk["adam" if optn == "adam+lbfgs" else optn]()
    hist = []
    sec = [0.0]
    spent = 0
    ev = 0
    ng = [0]
    second = False
    nxt = 0.0
    tail = []
    ema = [p.detach().clone() for p in P]
    steps = 0
    while spent < BUD:
        t = time.time()
        f = spent / BUD
        if optn == "adam+lbfgs" and f >= adam_share and not second:
            second = True
            [p.data.copy_(e) for p, e in zip(P, ema)]
            opt = mk_l = torch.optim.LBFGS(P, 1.0, max_iter=20, history_size=20, line_search_fn="strong_wolfe")
        if isinstance(opt, torch.optim.LBFGS):  # a large batch, kept for the 20 inner iterations
            B = [batch(64) for _ in range(16)]

            def closure():
                opt.zero_grad()
                tot = 0.0
                for b in B:
                    l = loss_fn(net(b[0], b[1]), b[2], b[3], kind) / len(B)
                    l.backward()
                    tot = tot + l.detach()
                ng[0] += 16
                return tot

            opt.param_groups[0]["max_eval"] = max(1, min(25, (BUD // 64 - ng[0]) // 16))
            opt.step(closure)
            [e.copy_(p.detach()) for e, p in zip(ema, P)]
        else:
            h = lr * min(1.0, f / 0.02 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(1, f / adam_share))) + 0.02)
            for q in opt.param_groups:
                q["lr"] = h
            opt.zero_grad()
            grad(batch(64))
            nn.utils.clip_grad_norm_(P, 1.0)
            opt.step()
            ng[0] += 1
            steps += 1
            d = min(0.998, (1 + steps) / (10 + steps))
            for e, p in zip(ema, P):
                e.mul_(d).add_(p.detach(), alpha=1 - d)
        spent = 64 * ng[0]
        sec[0] += time.time() - t
        if spent >= nxt:
            keep = [p.detach().clone() for p in P]
            [p.data.copy_(e) for p, e in zip(P, ema)]
            hist.append(dict(t=spent, sec=sec[0], grads=ng[0], **evaluate(net, va)))
            [p.data.copy_(k) for p, k in zip(P, keep)]
            nxt += BUD / 12
    [p.data.copy_(e) for p, e in zip(P, ema)]
    res = evaluate(net, te)
    val = evaluate(net, va)
    hist.append(dict(t=spent, grads=ng[0], **val))
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    torch.save(
        dict(
            arch=arch,
            loss=kind,
            opt=optn,
            lr=lr,
            seed=seed,
            updates=updates,
            seconds=sec[0],
            weights=sum(p.numel() for p in P),
            model=net.state_dict(),
            hist=hist,
            res=res,
            val=val,
            train_states=sz,
        ),
        os.path.join(HERE, "runs", f"{name}.pt"),
    )
    print(
        name,
        sum(p.numel() for p in P),
        ng[0],
        round(sec[0]),
        "test",
        {k: round(v, 4) for k, v in res.items()},
        "val",
        {k: round(v, 4) for k, v in val.items()},
        flush=True,
    )
