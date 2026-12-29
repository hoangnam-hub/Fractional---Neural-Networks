"""Numerical checks of Section 3.3: the minimizer of the expected loss orders the flips by (pi, q) (proposition "What the loss teaches"), and
the formula of the gradient of the loss of one state. The example of Figure 2 is also checked.

python checks/check_ranking_loss.py"""

import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poe.example import POINTS, solve_example
from poe.training import TH, loss_terms

rng = np.random.default_rng(0)
om = 3.0
bad = 0
pairs = 0
mg = 0
sg = lambda x: 1 / (1 + np.exp(-x))
for t in range(400):
    K = int(rng.integers(2, 12))
    k1, k2 = np.exp(rng.uniform(-3, 3, 2))
    pi = rng.uniform(0.02, 0.98, K)
    q = rng.dirichlet(np.ones(K) * 0.5) * rng.uniform(0.1, 1)
    if t % 2:
        q = np.sort(q)[np.argsort(np.argsort(pi))]  # both criteria in the same order
    f = lambda e: k1 * np.sum(om * pi * np.logaddexp(0, -e) + (1 - pi) * np.logaddexp(0, e)) + k2 * (
        q.sum() * np.logaddexp.reduce(e) - q @ e
    )
    g = lambda e: k1 * ((1 - pi) * sg(e) - om * pi * (1 - sg(e))) + k2 * (
        q.sum() * np.exp(e - np.logaddexp.reduce(e)) - q
    )
    r = minimize(f, rng.normal(size=K), jac=g, method="BFGS", options=dict(gtol=1e-10))
    e = r.x
    mg = max(mg, abs(g(e)).max())
    for i in range(K):
        for j in range(K):
            if i != j and pi[i] >= pi[j] and q[i] >= q[j]:
                pairs += 1
                bad += e[i] <= e[j] - 1e-7
print("ordered pairs", pairs, "violations", bad, "largest gradient", mg)

pi, q = np.array([0.9, 0.5]), np.array([0.405, 0.495])  # the example of Section 3.3, in which the two criteria disagree
for k1, k2 in ((1, 0.01), (0.01, 1)):
    f = lambda e: k1 * np.sum(om * pi * np.logaddexp(0, -e) + (1 - pi) * np.logaddexp(0, e)) + k2 * (
        q.sum() * np.logaddexp.reduce(e) - q @ e
    )
    e = minimize(f, np.zeros(2), method="BFGS").x
    print(f"example with weights {k1} and {k2}: scores {e[0]:.2f} and {e[1]:.2f}")

worst = 0.0  # gradient of the loss of one state: automatic differentiation of the loss of the programs against the formula of the paper
gen = torch.Generator().manual_seed(0)
for t in range(200):
    o = (3 * torch.randn(1, 30, generator=gen, dtype=torch.float64)).requires_grad_()
    c = torch.rand(1, 30, generator=gen) < 0.7
    gain = (torch.rand(1, 30, generator=gen, dtype=torch.float64) * 5 * TH - 3 * TH).clamp_min(0) * c * (t % 5 > 0)
    l1, l2 = loss_terms(o, gain, c)
    (l1 + 0.5 * l2).backward()
    y, s = (gain > TH).double(), torch.sigmoid(o)
    formula = ((1 - y) * s - om * y * (1 - s)) / c.sum()
    if gain.max() > TH:
        formula = formula + 0.5 * (o.masked_fill(~c, -1e9).softmax(1) - gain / gain.sum())
    worst = max(worst, float((o.grad - formula * c).detach().abs().max()))
print(f"gradient of the loss: largest difference between the formula and automatic differentiation {worst:.1e}")

for name, (x, v) in zip(("all points kept", "optimal decision"), solve_example()):
    print(
        f"example of Figure 2, {name}: worst-case value {v:.4f}, {int((POINTS @ x <= 0).sum())} failures on the data points"
    )
