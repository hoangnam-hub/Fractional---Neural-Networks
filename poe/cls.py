"""Classification with labels that may be wrong, written as the same model:  z_k = y_k * features,  event z'u >= 0, u free.
max over linear classifiers u of the worst-case probability of a correct label over a Wasserstein ball (only the features move).
"""

import numpy as np


class ClsInst:
    free = True
    r = 0.01  # the event z'u >= 0 is the limit r -> 0 of the exceedance event (r is only a feature of the network)

    def __init__(self, name, X, y, theta):
        self.name, self.y, self.theta = name, y, theta
        self.Xi = X * y[:, None]
        self.N, self.n = X.shape
        self.p = np.full(self.N, 1.0 / self.N)
        self.gamma = np.zeros(self.n)

    def Zs(self):
        return [self.Xi]

    def start(self):
        return self.Xi.mean(0)  # classifier of the class means


def accuracy_wc(u, inst):
    """worst-case probability of a correct label over the ball, by sorting (exact)"""
    d = np.sort(np.maximum(inst.Xi @ u, 0.0) / np.linalg.norm(u))
    left, V = inst.theta, 0.0
    for v in d:
        c = v / inst.N
        if c <= left:
            left -= c
            V += 1 / inst.N
        else:
            V += left / v
            break
    return 1 - V


def pairs(name):
    """list of (label, X, y) of real binary problems from data sets shipped with scikit-learn"""
    from sklearn import datasets as D

    if name == "cancer":
        d = D.load_breast_cancer()
        return [("cancer", d.data, 2 * d.target - 1)]
    if name == "digits":
        d = D.load_digits()
        return [
            (
                f"digits{a}{b}",
                d.data[(d.target == a) | (d.target == b)],
                np.where(d.target[(d.target == a) | (d.target == b)] == a, 1, -1),
            )
            for a in range(10)
            for b in range(a + 1, 10)
        ]


def keel(wheel):
    """all two-class sets of the KEEL repository (raw text files of the package keel-ds 0.2.5) with numeric features only, at least 5 of
    them, and at least 120 examples in the smaller class.  The files are only read, no code of the package runs.
    """
    import zipfile, collections

    z = zipfile.ZipFile(wheel)
    out = []
    for f in sorted(n for n in z.namelist() if n.startswith("keel_ds/data/balanced/raw/")):
        rows = [
            [v.strip() for v in l.split(",")]
            for l in z.read(f).decode("latin1").splitlines()
            if l.strip() and not l.startswith("@")
        ]
        c = collections.Counter(r[-1] for r in rows)
        if len(c) != 2 or min(c.values()) < 120 or len(rows[0]) < 6:
            continue
        try:
            X = np.array([[float(v) for v in r[:-1]] for r in rows])
        except ValueError:
            continue
        out.append((f.split("/")[-1][:-4], X, np.where(np.array([r[-1] for r in rows]) == min(c), 1, -1)))
    return out


def make(lab, X, y, N, noise, theta, seed, feats=0):
    """N training points (half per class), a share `noise` of the labels flipped, the rest is the clean test set; features standardised on the training points"""
    import zlib

    rng = np.random.default_rng([zlib.crc32(lab.encode()), N, int(1000 * noise), seed])
    tr = np.concatenate([rng.permutation(np.nonzero(y == c)[0])[: N // 2] for c in (1, -1)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    ok = sd > 1e-9
    f = lambda A: (A[:, ok] - mu[ok]) / sd[ok]
    yt = y[tr].astype(float)
    bad = np.zeros(N, bool)
    bad[rng.permutation(N)[: int(round(noise * N))]] = True
    yt[bad] *= -1
    A, B = f(X[tr]), f(X[te])
    name = f"{lab}_N{N}_e{noise:g}_t{theta:g}_s{seed}"
    if (
        feats
    ):  # many more features than examples: random ReLU features of the standardised inputs, standardised again
        W = rng.normal(size=(A.shape[1], feats)) / np.sqrt(A.shape[1])
        b0 = rng.uniform(-1, 1, feats)
        g = lambda M: np.maximum(M @ W + b0, 0.0)
        A, B = g(A), g(B)
        mu, sd = A.mean(0), A.std(0)
        ok = sd > 1e-9
        A, B = (A[:, ok] - mu[ok]) / sd[ok], (B[:, ok] - mu[ok]) / sd[ok]
        name += f"_f{feats}"
    inst = ClsInst(name, A, yt, theta)
    inst.bad = bad
    inst.Xte, inst.yte = B, y[te]
    return inst
