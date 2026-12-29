"""Networks that rank the data points: FlipFormer (in poe/search.py) and the simpler networks of Section 4.2."""

import torch
import torch.nn as nn

from .search import FlipFormer

DUAL_INPUTS = (3, 5, 8)  # multiplier, candidate or not, total force in the direction of the data point


class PointNet(nn.Module):
    """depth = 0: linear score of the 12 inputs. Otherwise a perceptron on each data point alone (context=False), or Deep Sets,
    in which the mean of all the data points is added in each block (context=True)."""

    def __init__(self, inputs=12, dim=96, depth=3, context=False):
        super().__init__()
        self.ctx, self.depth = context, depth
        if depth == 0:
            self.out = nn.Linear(inputs, 1)
            return
        self.inp = nn.Sequential(nn.Linear(inputs, dim), nn.GELU(), nn.Linear(dim, dim))
        block = lambda: nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.l = nn.ModuleList(block() for _ in range(depth))
        mean = lambda: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.c = nn.ModuleList(mean() for _ in range(depth)) if context else None
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, X, C):
        if self.depth == 0:
            return self.out(X)[..., 0]
        x = self.inp(X)
        for i in range(self.depth):
            if self.ctx:
                x = x + self.c[i](x).mean(1, keepdim=True)
            x = x + self.l[i](x)
        return self.out(x)[..., 0]


class WithoutInputs(nn.Module):
    """the same network with some of the point inputs set to zero"""

    def __init__(self, net, removed):
        super().__init__()
        self.net, self.removed = net, list(removed)

    def forward(self, X, C):
        X = X.clone()
        X[..., self.removed] = 0.0
        return self.net(X, C)


def build(arch):
    if arch.endswith("_nodual"):
        return WithoutInputs(build(arch[: -len("_nodual")]), DUAL_INPUTS)
    if arch == "linear":
        return PointNet(depth=0)
    if arch == "mlp":
        return PointNet(depth=6, dim=112)
    if arch == "deepsets":
        return PointNet(depth=5, dim=112, context=True)
    if arch == "flip":
        return FlipFormer()  # 4 blocks, 4 heads, dimension 96, angle bias
    if arch == "nopairs":
        return FlipFormer(pairs=False)
    if arch == "flip1":
        return FlipFormer(layers=1)
    if arch == "flip2":
        return FlipFormer(layers=2)
    raise ValueError(arch)


def load_network(path):
    """network of a file: FlipFormer with its dimensions ("cfg") or a network of the study ("arch")"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build(ck["arch"]) if "arch" in ck else FlipFormer(**ck["cfg"])
    net.load_state_dict(ck["model"])
    return net.eval()
