"""Network that predicts the portfolio itself, used by the method NP (neural proposal) of the paper.

Attention over data points and over assets (two axes).

Input: the N x n grid of data (one token per pair of a data point and an asset) and two global numbers.
Output: M candidate portfolios in the simplex (softmax over the assets).
The network has no positional encoding: its output does not depend on the order of the data points,
and permuting the assets permutes the output accordingly. The same weights apply to any N and any n.
"""

import torch
import torch.nn as nn


class AxialBlock(nn.Module):
    """One block. axes = "both" (default, the network used by NP): attention among the assets of each data point,
    then among the data points of each asset. Variants:
    "assets" / "points": attention along that axis only; "pool": no attention, the attention along an axis is
    replaced by a linear map of the token and of the average of the tokens along that axis."""

    def __init__(self, dim, heads, mlp_ratio=2, axes="both"):
        super().__init__()
        assert axes in ("both", "assets", "points", "pool")
        self.axes = axes
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        if axes in ("both", "assets"):
            self.attn_assets = nn.MultiheadAttention(dim, heads, batch_first=True)
        if axes in ("both", "points"):
            self.attn_points = nn.MultiheadAttention(dim, heads, batch_first=True)
        if axes == "pool":
            self.pool_assets, self.pool_points = nn.Linear(2 * dim, dim), nn.Linear(2 * dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, H):  # H: [B, N, n, D]
        B, N, n, D = H.shape
        if self.axes in ("both", "assets"):
            h = self.n1(H).reshape(B * N, n, D)  # attention across assets, for each data point
            H = H + self.attn_assets(h, h, h, need_weights=False)[0].reshape(B, N, n, D)
        elif self.axes == "pool":
            h = self.n1(H)
            H = H + self.pool_assets(torch.cat([h, h.mean(dim=2, keepdim=True).expand_as(h)], dim=-1))
        if self.axes in ("both", "points"):
            h = (
                self.n2(H).transpose(1, 2).reshape(B * n, N, D)
            )  # attention across data points, for each asset
            H = H + self.attn_points(h, h, h, need_weights=False)[0].reshape(B, n, N, D).transpose(1, 2)
        elif self.axes == "pool":
            h = self.n2(H)
            H = H + self.pool_points(torch.cat([h, h.mean(dim=1, keepdim=True).expand_as(h)], dim=-1))
        return H + self.mlp(self.n3(H))


class PoEFormer(nn.Module):
    def __init__(self, dim=48, heads=4, layers=3, candidates=8, axes="both"):
        super().__init__()
        self.axes = axes
        self.embed = nn.Linear(4, dim)
        self.blocks = nn.ModuleList([AxialBlock(dim, heads, axes=axes) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        if axes == "pool":
            self.asset_pool = nn.Linear(2 * dim, dim)
        else:
            self.asset_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, candidates))
        self.candidates = candidates

    @staticmethod
    def features(Xi, gamma, r, theta):
        """Scale-free token features. Xi [B,N,n], gamma [B,n], r [B], theta [B]."""
        s = Xi.std(dim=(1, 2), keepdim=True).clamp_min(1e-12)  # [B,1,1]
        cp = (r / (1 + r))[:, None, None]
        z1 = (Xi - cp * gamma[:, None, :]) / s  # margin coefficients
        g = (gamma[:, None, :] / s).expand_as(Xi)
        rr = r[:, None, None].expand_as(Xi)
        th = torch.log(theta[:, None, None] / s).expand_as(Xi)
        return torch.stack([z1, g, rr, th], dim=-1)  # [B,N,n,4]

    def forward(self, Xi, gamma, r, theta):
        H = self.embed(self.features(Xi, gamma, r, theta))
        for blk in self.blocks:
            H = blk(H)
        A = self.norm(H).mean(dim=1)  # pool over data points -> [B, n, D]
        if self.axes == "pool":
            A = A + self.asset_pool(torch.cat([A, A.mean(dim=1, keepdim=True).expand_as(A)], dim=-1))
        else:
            A = A + self.asset_attn(A, A, A, need_weights=False)[0]
        logits = self.head(A)  # [B, n, M]
        return torch.softmax(logits, dim=1).transpose(1, 2)  # [B, M, n], each row in the simplex


class MLPNet(nn.Module):
    """Fully connected baseline for the architecture comparison. It works for one size (N, n) only and has no
    symmetry: its input is the flattened array of the same features as PoE-Former."""

    def __init__(self, N=50, n=50, hidden=512, depth=3, candidates=16, arch="mlp"):
        super().__init__()
        self.N, self.n, self.candidates = N, n, candidates
        dims = [N * n + n + 2] + [hidden] * depth
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.GELU()]
        self.body = nn.Sequential(*layers, nn.Linear(hidden, candidates * n))

    def forward(self, Xi, gamma, r, theta):
        F = PoEFormer.features(Xi, gamma, r, theta)  # [B, N, n, 4]
        B = F.shape[0]
        inp = torch.cat([F[..., 0].reshape(B, -1), F[:, 0, :, 1], F[:, 0, 0, 2:4]], dim=1)
        return torch.softmax(self.body(inp).reshape(B, self.candidates, self.n), dim=2)


def build(cfg):
    """Network of a checkpoint: PoE-Former (any variant) or the fully connected baseline."""
    return MLPNet(**cfg) if cfg.get("arch") == "mlp" else PoEFormer(**cfg)
