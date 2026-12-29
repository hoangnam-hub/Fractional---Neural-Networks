"""Draws Figure 2 and Figures 6 to 8 of the paper from the stored results.

python tables/make_figures.py           ->  output/Figure_2a.pdf ... Figure_8.pdf
"""

import json
import os
import sys
import zlib

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.cls import make, pairs
from poe.example import POINTS, solve_example

RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)
INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, GREEN, YELLOW, GREY, ORANGE = "#2a78d6", "#1baf7a", "#eda100", "#8a8984", "#eb6834"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.edgecolor": "#898781",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
    }
)


def read(path):
    with open(os.path.join(RES, path)) as fh:
        return [json.loads(line) for line in fh]


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=SOFT, width=0.6, length=3)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# Figure 2: why some data points must be given up
t = np.linspace(-1, 2, 301)
fig, ax = plt.subplots(figsize=(2.05, 2.25), constrained_layout=True)
ax.plot(t, np.maximum(1 - t, 0), color=GREEN, lw=1.5, ls=(0, (5, 2)), label="hinge loss (kept)")
ax.plot(t, np.ones_like(t), color=ORANGE, lw=1.5, ls=(0, (1, 1.2)), label="constant 1 (given up)")
ax.plot(t, np.minimum(1, np.maximum(1 - t, 0)), color=BLUE, lw=2.4, label="ramp loss", zorder=1)
ax.set_xlim(-1, 2)
ax.set_ylim(-0.05, 2.75)
ax.set_xticks([-1, 0, 1, 2])
ax.set_yticks([0, 1, 2])
ax.set_xlabel("Margin", color=SOFT)
ax.set_ylabel("Loss", color=SOFT)
ax.set_title("(a) Three losses", fontsize=9, color=INK)
ax.legend(frameon=False, loc="upper right", fontsize=8, handlelength=2.2, borderaxespad=0.1)
clean(ax)
save(fig, "Figure_2a")
panels = (("Figure_2b", "(b) All points kept"), ("Figure_2c", "(c) Three points given up"))
for (name, title), (x, v) in zip(panels, solve_example()):
    fig, ax = plt.subplots(figsize=(2.15, 2.25), constrained_layout=True)
    lost = POINTS @ x <= 0
    side = np.array([-x[1], x[0]]) * 9
    corners = np.array([side, -side, -side - 9 * x, side - 9 * x])
    ax.fill(corners[:, 0], corners[:, 1], color="#ecebe5", lw=0, zorder=0)
    ax.plot([side[0], -side[0]], [side[1], -side[1]], color=GREY, lw=1.0, zorder=1)
    ax.scatter(*POINTS[~lost].T, s=22, color=BLUE, zorder=3, linewidths=0)
    ax.scatter(*POINTS[lost].T, s=30, color=ORANGE, marker="x", zorder=3, linewidths=1.6)
    ax.annotate(
        "", xy=x, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=0, shrinkB=0), zorder=2
    )
    ax.text(
        0.97, 0.03, f"worst case: {v:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK
    )
    ax.set_xlim(-2.9, 2.3)
    ax.set_ylim(-1.55, 2.2)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-1, 0, 1, 2])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9, color=INK)
    clean(ax)
    save(fig, name)

# Figures 6a, 6b and 6c: training of the final network
hist = torch.load(os.path.join(ROOT, "networks/flipformer.pt"), map_location="cpu", weights_only=False)["hist"]
fig, ax = plt.subplots(figsize=(1.62, 1.95), constrained_layout=True)
ax.plot([h["h"] for h in hist], [h["loss"] for h in hist], color=BLUE, lw=1.5)
ax.set_title("(a) Training loss", fontsize=9, color=INK)
ax.set_xlabel("Time (hours)", color=SOFT)
ax.set_xlim(0, 4.05)
ax.set_ylim(1.8, 3.4)
ax.grid(axis="y", color=GRID, lw=0.6)
clean(ax)
save(fig, "Figure_6a")
titles = ("(b) First flip (%)", "(c) First eight flips (%)")
for i, (name, title) in enumerate(zip(("Figure_6b", "Figure_6c"), titles)):
    fig, ax = plt.subplots(figsize=(1.62, 1.95), constrained_layout=True)
    for N, color, marker in ((50, BLUE, "o"), (100, GREEN, "s"), (300, YELLOW, "^")):
        x, y = [h["h"] for h in hist], [100 * h["val"][N][i] for h in hist]
        ax.plot(x, y, color=color, lw=1.5, label=f"$N={N}$", marker=marker, ms=3.6, markevery=[-1], clip_on=False)
        ax.axhline(100 * hist[-1]["val"][N][i + 2], color=color, lw=1.0, ls=(0, (4, 2)))  # simple rule
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("Time (hours)", color=SOFT)
    ax.set_xlim(0, 4.05)
    ax.set_ylim(0, 101)
    ax.grid(axis="y", color=GRID, lw=0.6)
    clean(ax)
    if i:
        ax.legend(frameon=False, loc="lower right", handlelength=1.5, fontsize=8, borderaxespad=0.1, labelspacing=0.3)
    save(fig, name)

# Figure 6d: importance of the features
with open(os.path.join(RES, "network_study/analysis.json")) as fh:
    study = json.load(fh)
labels = ["Margins", "Multipliers", "Current set", "Instance", "Angles"]
loss = [100 * (study["final"]["top1"] - np.mean(p["top1"])) for p in study["perm"].values()]
order = np.argsort(loss)
fig, ax = plt.subplots(figsize=(1.95, 1.95), constrained_layout=True)
ax.barh(range(5), [loss[i] for i in order], color=BLUE, height=0.58)
ax.set_yticks(range(5), [labels[i] for i in order])
for j, i in enumerate(order):
    ax.text(loss[i], j, f" {loss[i]:.1f}", va="center", fontsize=8.5, color=INK)
ax.set_xlim(0, 1.35 * max(loss))
ax.set_title("(d) Shuffled features", fontsize=9, color=INK)
ax.set_xlabel("Decrease (points)", color=SOFT)
clean(ax)
ax.tick_params(axis="y", length=0, colors=INK)
save(fig, "Figure_6d")

# Figures 7a and 7b: value against the number of sets
runs = {q: read(f"ratio/{q}.jsonl") for q in ("net", "linear", "rule", "random", "NP")}
styles = {
    "net": ("Network", BLUE, "-"),
    "linear": ("Linear score", ORANGE, (0, (1, 1))),
    "rule": ("Simple rule", GREEN, (0, (6, 2))),
    "random": ("Random order", YELLOW, (0, (2, 1.6))),
    "NP": ("NP", GREY, "-."),
}
sets = range(4, 201)
for N, name, title in ((50, "Figure_7a", "(a) Value, $N=50$"), (120, "Figure_7b", "(b) Value, $N=120$")):
    fig, ax = plt.subplots(figsize=(2.3, 2.3), constrained_layout=True)
    for q in ("net", "rule", "random"):
        label, color, line = styles[q]
        traces = [e["trace"] for e in runs[q] if e["N"] == N]
        y = [np.mean([1 - min(v for s, v in t if s <= b) for t in traces]) for b in sets]
        ax.plot(sets, y, color=color, ls=line, lw=1.6, label=label, zorder=5 - list(styles).index(q))
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("Number of sets settled", color=SOFT)
    ax.set_ylabel("Mean worst-case value", color=SOFT)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlim(0, 203)
    clean(ax)
    if N == 120:  # one legend for the three panels
        handles = [plt.Line2D([], [], color=c, ls=s, lw=1.6, label=t) for t, c, s in styles.values()]
        ax.legend(handles=handles, frameon=False, loc="lower right", handlelength=2.6, fontsize=8)
    save(fig, name)

# Figure 7c: share of the instances on which a method is within 0.001 of the best value found by the five methods
best = {}
for L in runs.values():
    for e in L:
        best[e["name"]] = max(best.get(e["name"], 0), e["value"])


def time_to_target(e):
    if "times" in e:
        points = [(t, 1 - v) for t, (_, v) in zip(e["times"], e["trace"])] + e["stages"]
    else:
        points = e["trace"] + [(e["time"], e["value"])]
    return min((t for t, v in points if v >= best[e["name"]] - 0.001 - 1e-9), default=np.inf)


fig, ax = plt.subplots(figsize=(2.3, 2.3), constrained_layout=True)
grid = np.geomspace(0.1, 40, 300)
for q, (label, color, line) in styles.items():
    t = np.array([time_to_target(e) for e in runs[q]])
    y = [100 * np.mean(t <= g) for g in grid]
    ax.plot(grid, y, color=color, ls=line, lw=1.6, label=label, zorder=5 - list(styles).index(q))
ax.set_xscale("log")
ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
ax.set_xlim(0.1, 40)
ax.set_ylim(0, 101)
ax.set_title("(c) Close to the best value", fontsize=9, color=INK)
ax.set_xlabel("Time (seconds)", color=SOFT)
ax.set_ylabel("Instances (%)", color=SOFT)
ax.grid(axis="y", color=GRID, lw=0.6)
clean(ax)
save(fig, "Figure_7c")

# Figure 8: digits 3 and 8, N = 100, 20 % of the labels reversed: which images are given up?
e = next(e for e in read("classification_digits_cancer.jsonl") if e["name"].startswith("digits38_N100_e0.2_"))
label, X, y = next(t for t in pairs("digits") if t[0] == "digits38")
inst = make(label, X, y, 100, 0.2, 0.1, 1)
given_up = inst.Xi @ np.array(e["net"]["u"]) < 0
rng = np.random.default_rng([zlib.crc32(b"digits38"), 100, 200, 1])  # the same images as in make()
train = np.concatenate([rng.permutation(np.nonzero(y == c)[0])[:50] for c in (1, -1)])
shown = np.where(inst.y > 0, 3, 8)
assert ((np.where(y[train] > 0, 3, 8) != shown) == inst.bad).all()
kinds = (
    ("wrong label, given up", given_up & inst.bad, BLUE, "-"),
    ("wrong label, kept", ~given_up & inst.bad, GREY, ":"),
    ("right label, given up", given_up & ~inst.bad, "#eb6834", "--"),
)
items = [(k, kind) for kind in kinds for k in np.nonzero(kind[1])[0]]
columns = 11
lines = int(np.ceil(len(items) / columns))
height = 0.78 * lines + 0.3
plt.rcParams["font.size"] = 8
fig, axes = plt.subplots(lines, columns, figsize=(6.4, height))
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
for (k, (_, _, color, line)), ax in zip(items, axes.ravel()):
    ax.imshow(X[train[k]].reshape(8, 8), cmap="gray_r", interpolation="nearest")
    ax.set_title(f"\u201c{shown[k]}\u201d", fontsize=8, pad=2)
    for s in ax.spines.values():
        s.set(visible=True, color=color, linewidth=1.8, linestyle=line)
handles = [plt.Line2D([], [], color=c, ls=s, lw=1.8, label=t) for t, mask, c, s in kinds if mask.any()]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.3 / height + 0.02, wspace=0.18, hspace=0.4)
save(fig, "Figure_8")
print(f"Figures 2a to 2c, 6a to 6d, 7a to 7c and 8 written to {OUT}")
