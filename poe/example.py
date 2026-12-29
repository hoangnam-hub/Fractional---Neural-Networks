"""The example with two components and 12 data points of Figure 2 (K = R^2, b = 0, equal weights, radius 0.08)."""

import numpy as np

from .search import V_fail

POINTS = np.array(
    [[1.9, -0.3], [0.8, -0.2], [1.3, 0.6], [1.5, 0.5], [0.8, 0.2], [1.4, 0.2], [0.7, 1.4], [1.1, -0.4], [0.9, -0.3]]
    + [[-2.6, 1.3], [-1.5, 0.7], [-1.9, 1.3]]
)
P, THETA = np.full(12, 1 / 12), 0.08


def solve_example():
    """(decision if all the data points are kept, its value), (optimal decision, its value), as unit vectors"""
    angle = np.linspace(0, 2 * np.pi, 72001)[:-1]
    D = np.stack([np.cos(angle), np.sin(angle)], 1)
    failure = np.array([V_fail(x, [POINTS], P, THETA)[0] for x in D[::20]])
    k = 20 * int(failure.argmin())  # exhaustive search over the directions, then a finer grid around the best one
    near = D[np.arange(k - 40, k + 41) % len(D)]
    best = min(near, key=lambda x: V_fail(x, [POINTS], P, THETA)[0])

    def convex(x):  # P(S) for the empty set S, minimized over the length of u in the direction x (piecewise linear)
        m = POINTS @ x
        lengths = np.concatenate([[0.0], 1 / m[m > 0]])
        return min(THETA * s + P @ np.maximum(1 - s * m, 0) for s in lengths)

    keep = D[::20][int(np.argmin([convex(x) for x in D[::20]]))]
    return [(x, 1 - V_fail(x, [POINTS], P, THETA)[0]) for x in (keep, best)]
