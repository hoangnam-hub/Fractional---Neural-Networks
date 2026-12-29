"""Safety-first portfolio (Roy 1952): maximize the worst-case probability that the return x'xi reaches a target t.  On the simplex the event is
z'x >= 0 with z = xi - t*1: the set form applies with the cone R^n_+.  Same real returns as for the reward-to-risk ratio.
"""

import numpy as np
from .data import benchmark_instance


class TargetInst:
    free = False
    r = 0.01

    def __init__(self, name, Y, t, theta):
        self.name, self.t, self.theta = name, t, theta
        self.N, self.n = Y.shape
        self.Xi = Y - t
        self.p = np.full(self.N, 1.0 / self.N)
        self.gamma = np.zeros(self.n)

    def Zs(self):
        return [self.Xi]

    def start(self):
        return np.full(self.n, 1.0 / self.n)


def make_target(R, n, N, t, theta, seed):
    return TargetInst(
        f"target_n{n}_N{N}_t{t:g}_s{seed}", benchmark_instance(R, n, N, 0.1, theta, seed).Xi, t, theta
    )  # the stocks and months of the ratio instances
