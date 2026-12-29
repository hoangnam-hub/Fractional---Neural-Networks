"""Supply planning with random yields, written as the same model.
A buyer spends the budget B on n suppliers: x_i >= 0 units at unit cost c_i, sum_i c_i x_i = B.  Supplier i delivers the random fraction xi_i of x_i.
max over x of the worst-case probability that the delivery xi'x meets the demand D.  On the budget set D = tau*c'x with tau = D/B, so the event is
xi'x >= tau*c'x, that is z'x >= 0 with z = xi - tau*c: the set form applies with the cone R^n_+."""

import numpy as np


class SupplyInst:
    free = False
    r = 0.01  # no counterpart of r: same convention as for classification

    def __init__(self, name, Y, c, tau, theta):
        self.name, self.Y, self.c, self.tau, self.theta = name, Y, c, tau, theta
        self.N, self.n = Y.shape
        self.Xi = Y - tau * c
        self.p = np.full(self.N, 1.0 / self.N)
        self.gamma = np.zeros(self.n)

    def Zs(self):
        return [self.Xi]

    def start(self):
        return np.full(self.n, 1.0 / self.n)


def yields(rng, N, n, regions=6):
    """N periods of yields in [0,1]: a usual yield per supplier, own noise, and disruptions that hit whole regions"""
    reg = rng.integers(0, regions, n)
    base = rng.uniform(0.75, 0.98, n)
    own = rng.uniform(0.03, 0.15, n)
    q = rng.uniform(0.05, 0.25, regions)
    hit = rng.random((N, regions)) < q
    sev = rng.uniform(0.3, 0.9, (N, regions))
    expo = rng.uniform(0.4, 1.0, n)
    Y = base + own * rng.normal(size=(N, n)) - hit[:, reg] * sev[:, reg] * expo
    cost = (
        1.0 + 1.0 * (base - 0.75) / 0.23 * rng.uniform(0.2, 1.0, n) * 0.3 + 0.1 * rng.random(n)
    )  # reliable suppliers tend to be more expensive
    return np.clip(Y, 0, 1), cost


def make_supply(n, N, tau, theta, seed):
    rng = np.random.default_rng([77, n, N, seed])
    Y, c = yields(rng, N, n)
    return SupplyInst(f"supply_n{n}_N{N}_tau{tau:g}_s{seed}", Y, c, tau, theta)
