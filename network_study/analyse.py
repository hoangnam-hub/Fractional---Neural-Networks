"""Simple rule, random order and final network on the test states of study.py, and importance of the inputs by permutation (Figure 6d).

python network_study/analyse.py output/analysis.json        (needs network_study/states_0.pt and states_1.pt)
"""

import sys, os, json, numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study import load, evaluate, TH, terms
from poe.networks import load_network

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    sys.exit(__doc__)
os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
torch.set_num_threads(1)
tr, va, te = load()
net = load_network(os.path.join(ROOT, "networks", "flipformer.pt"))


class Fix(torch.nn.Module):
    def __init__(s, f):
        super().__init__()
        s.f = f

    def forward(s, X, C):
        return s.f(X, C)


R = {"rule": evaluate(Fix(lambda X, C: -X[..., 1]), te)}
g = torch.Generator().manual_seed(1)
q = [evaluate(Fix(lambda X, C: torch.rand(X.shape[:2], generator=g)), te) for _ in range(20)]
R["random"] = {k: float(np.mean([a[k] for a in q])) for k in q[0]}
R["final"] = evaluate(net, te)
print(R)
use = tot = 0
st = 0
for N, (X, C, gn, c) in {
    **{("tr", N): v for N, v in tr.items()},
    **{("va", N): v for N, v in va.items()},
    **{("te", N): v for N, v in te.items()},
}.items():
    has = c.any(1)
    use += float((((gn > TH) & c).sum(1)[has] / c.sum(1)[has]).sum())
    tot += int(has.sum())
    st += len(X)
R["useful"] = use / tot
R["states"] = st
R["cand_share"] = float(np.mean([float(v[3].float().mean()) for v in tr.values()]))
G = {
    "Primal solution (margins)": [0, 1, 2, 7],
    "Dual solution (multipliers)": [3, 5, 8],
    "Current set": [4, 9],
    "Instance (length, $\\log r$, $\\log N$)": [6, 10, 11],
    "Angles between data points": "pairs",
}


def perm(kind, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for N, (X, C, gn, c) in te.items():
        X, C = X.clone(), C.clone()
        B, M, F = X.shape
        if kind == "pairs":
            p = torch.rand(B, M, generator=g).argsort(1)
            i = torch.arange(B)[:, None, None]
            C = C[i, p[:, :, None], p[:, None, :]]
        else:
            w = [f for f in kind if f in (9, 10, 11)]
            l = [f for f in kind if f not in w]
            if l:
                p = torch.rand(B, M, generator=g).argsort(1)
                X[..., l] = torch.gather(X[..., l], 1, p[..., None].expand(B, M, len(l)))
            if w:
                X[..., w] = X[torch.randperm(B, generator=g)][..., w]
        out[N] = [X, C, gn, c]
    return out


R["perm"] = {
    k: {m: [evaluate(net, perm(v, s))[m] for s in range(5)] for m in ("loss", "top1", "top8")} for k, v in G.items()
}
names = [
    "margin",
    "distance to the threshold",
    "hinge loss",
    "multiplier",
    "given up",
    "candidate",
    "length",
    "rank",
    "total force",
    "share given up",
    "log r",
    "log N",
]
R["single"] = {names[f]: float(np.mean([evaluate(net, perm([f], s))["top1"] for s in range(3)])) for f in range(12)}
json.dump(R, open(sys.argv[1], "w"), indent=1)
print(json.dumps(R["perm"], indent=0)[:1500])
print(R["single"], R["useful"], R["states"])
