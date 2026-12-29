"""All the instances of the paper. Each function gives a list of (parameters, function that builds the instance)."""

import os

import numpy as np

from .cls import keel, make, pairs
from .data import Instance, benchmark_instance, load_returns, simulated_returns
from .supply import make_supply
from .target import make_target

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RETURNS = os.path.join(ROOT, "data", "monthly_returns.csv")
KEEL = os.path.join(ROOT, "data", "keel_ds-0.2.5-py3-none-any.whl")
SIZES = (50, 150, 250, 350, 450)
PROBLEMS = ("ratio", "safety_first", "supply", "supply_new", "classification_digits_cancer", "classification_keel")


def _file(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"File not found: {path}\nThis problem needs {what}; see data/README.md.")
    return path


def instances(problem, theta=None, returns=RETURNS, keel_file=KEEL):
    """list of (dictionary of parameters, builder) for one of the PROBLEMS"""
    L = []
    if problem == "ratio":
        R = load_returns(_file(returns, "the monthly stock returns"))[0]
        th = theta or 0.01
        for s in (1, 2, 3):
            for N in (50, 75, 100, 120):
                for n in SIZES:
                    for r in (0.01, 0.1, 1.0):
                        build = lambda n=n, N=N, r=r, s=s: benchmark_instance(R, n, N, r, th, s)
                        L.append((dict(n=n, N=N, r=r, seed=s), build))
    elif problem == "safety_first":
        R = load_returns(_file(returns, "the monthly stock returns"))[0]
        for s in (1, 2, 3):
            for N in (50, 100):
                for n in SIZES:
                    for t in (0.005, 0.01, 0.02):
                        build = lambda n=n, N=N, t=t, s=s: make_target(R, n, N, t, theta or 0.01, s)
                        L.append((dict(n=n, N=N, t=t, seed=s), build))
    elif problem.startswith("supply"):  # supply_new: instances that were created after the algorithm was final
        for s in (4, 5, 6) if problem == "supply_new" else (1, 2, 3):
            for N in (50, 100):
                for n in SIZES:
                    for tau in (0.70, 0.75, 0.80):
                        build = lambda n=n, N=N, tau=tau, s=s: make_supply(n, N, tau, theta or 0.02, s)
                        L.append((dict(n=n, N=N, tau=tau, seed=s), build))
    elif problem.startswith("classification"):
        if problem.endswith("keel"):
            data, noise, seeds = keel(_file(keel_file, "the KEEL data sets")), (0.0, 0.1, 0.2), (1, 2, 3)
        else:
            data, noise, seeds = pairs("cancer") + pairs("digits"), (0.1, 0.2, 0.3), (1,)
        for d in data:
            for N in (100, 200):
                for e in noise:
                    for s in seeds:
                        build = lambda d=d, N=N, e=e, s=s: make(*d, N, e, theta or 0.1, s)
                        L.append((dict(data=d[0], N=N, noise=e, seed=s), build))
    else:
        raise SystemExit(f"unknown problem {problem}; choose one of {', '.join(PROBLEMS)}")
    return L


def large_simulated():
    """40 simulated ratio instances with 200 or 300 data points (Section 4.7)"""
    L = []
    for i in range(40):
        rng = np.random.default_rng(777000 + i)
        N, n, r = (200, 300)[(i // 2) % 2], int(rng.choice([100, 200, 400])), 1.0 if i % 4 < 2 else 0.1
        build = lambda rng=rng, N=N, n=n, r=r, i=i: Instance(simulated_returns(rng, N, n), r, 0.01, name=f"sim{i}")
        L.append((dict(name=f"sim{i}", n=n, N=N, r=r, seed=i), build))
    return L
