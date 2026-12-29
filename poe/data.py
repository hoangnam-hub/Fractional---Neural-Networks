"""Data points and instances of the reward-to-risk ratio problem (Section 2.1 of the paper).

    decision  x in the simplex,   reward  x'xi,   risk  |x'(xi - gamma)|,   gamma = mean of the N data points,
    success:  reward >= r * risk.
For 0 < r < 1 this is  x'xi >= max( r/(1+r) * gamma'x , -r/(1-r) * gamma'x ),  i.e. two linear inequalities.
For r = 1 it is  x'(xi - gamma/2) >= 0  together with the deterministic condition gamma'x >= 0.
The ambiguity set is the Wasserstein ball of order 1 (Euclidean norm) of radius theta around the empirical distribution.
"""

from dataclasses import dataclass
import csv
import numpy as np


def load_returns(path):
    """Monthly returns as an array [months, stocks] in decimals (0.0639 for 6.39%)."""
    rows = list(csv.reader(open(path, newline="", encoding="utf-8", errors="replace")))
    tickers = rows[1][1:]
    body = [
        r for r in rows[4:] if r and r[0].strip()
    ]  # after the header: tickers, an empty row, 10-year averages
    dates = [r[0] for r in body]
    R = np.array([[float(c.replace("%", "")) / 100.0 for c in r[1:]] for r in body])
    return R, dates, tickers


@dataclass
class Instance:
    Xi: np.ndarray  # [N, n] data points (returns)
    r: float  # threshold on the ratio, 0 < r <= 1
    theta: float  # Wasserstein radius
    name: str = ""

    def __post_init__(self):
        assert 0 < self.r <= 1, "this implementation covers 0 < r <= 1"
        self.N, self.n = self.Xi.shape
        self.p = np.full(self.N, 1.0 / self.N)
        self.gamma = self.Xi.mean(axis=0)

    @property
    def cp(self):
        return self.r / (1.0 + self.r)

    @property
    def cm(self):
        return self.r / (1.0 - self.r) if self.r < 1 else np.inf

    def Zs(self):
        """Transformed data points: margin_k(x) = min_j Zs[j][k] @ x  (plus gamma'x >= 0 when r = 1)."""
        Z1 = self.Xi - self.cp * self.gamma
        if self.r < 1:
            return [Z1, self.Xi + self.cm * self.gamma]
        return [Z1]

    def margins(self, x):
        m = self.gamma @ x
        if self.r < 1:
            tau = max(self.cp * m, -self.cm * m)
        else:
            tau = 0.5 * m if m >= 0 else np.inf
        return self.Xi @ x - tau


def benchmark_instance(R, n, N, r, theta, seed):
    """n stocks drawn at random (seeded), the first N months as data points."""
    cols = np.sort(np.random.default_rng(seed).choice(R.shape[1], size=n, replace=False))
    return Instance(R[:N, cols].copy(), r, theta, name=f"n{n}_N{N}_r{r}_s{seed}")


def simulated_returns(rng, N, n):
    """Returns simulated from a random factor model with heavy tails (training data; no real data used).

    xi = alpha + B f + e.  Ranges are generic monthly-equity magnitudes and are randomised per instance.
    """
    k = int(rng.integers(1, 4))  # number of factors
    alpha = rng.normal(rng.uniform(0.0, 0.015), rng.uniform(0.003, 0.012), size=n)
    B = rng.normal(1.0, rng.uniform(0.2, 0.5), size=(n, k)) * np.concatenate(
        [[1.0], rng.uniform(0.2, 0.7, k - 1)]
    )
    fvol = rng.uniform(0.025, 0.06) * np.concatenate([[1.0], rng.uniform(0.3, 0.8, k - 1)])
    dof = rng.uniform(3.0, 8.0)
    f = rng.standard_t(dof, size=(N, k)) * np.sqrt((dof - 2) / dof) * fvol
    evol = rng.uniform(0.03, 0.10, size=n)
    e = rng.standard_t(dof, size=(N, n)) * np.sqrt((dof - 2) / dof) * evol
    return alpha + f @ B.T + e
