"""Rebuilds Tables 8 to 17 and every number of Section 4 of the paper from the stored results.

    python tables/make_tables.py            ->  output/table_08.tex ... table_17.tex and output/numbers.tex

The tables are LaTeX rows; numbers.tex defines one macro for each number that is cited in the text.
Tables 1 to 7 of the paper contain no result. Nothing is solved here: the run takes a few seconds.
"""

import csv
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.example import solve_example

RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)
TIE = 1e-4  # two values are counted as equal if they differ by at most 1e-4
number = {}  # name of the macro -> number, as printed in the text


# ---------------------------------------------------------------- tools
def read(path, part=None):
    """records of a result file, by name of the instance (part: only the records of this part)"""
    with open(os.path.join(RES, path)) as fh:
        return {e["name"]: e for e in map(json.loads, fh) if part is None or e["part"] == part}


def write_table(k, lines):
    with open(os.path.join(OUT, f"table_{k:02d}.tex" if isinstance(k, int) else f"table_{k}.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def after(run, sets):
    """certified value of the best decision after a number of sets"""
    return 1 - min((v for s, v in run["trace"] if s <= sets), default=run["trace"][0][1])


def wtl(d):
    """numbers of instances with a positive, zero and negative difference"""
    d = np.asarray(d, float)
    return int((d > TIE).sum()), int((abs(d) <= TIE).sum()), int((d < -TIE).sum())


def bold_max(values, ties=True):
    """values as printed, the largest in bold (ties: also the values that are printed in the same way)"""
    text = [f"{v:.4f}" for v in values]
    top = max(values)
    return [r"\textbf{%s}" % t if v == top or (ties and t == f"{top:.4f}") else t for v, t in zip(values, text)]


def sets_needed(curve, value):
    """smallest number of sets after which the mean value reaches the given value (None: not within 200)"""
    return next((b for b in range(1, 201) if curve[b] >= value), None)


def p_text(d, digits=(4, 2)):
    p = wilcoxon(d).pvalue
    return "<10^{-4}" if p < 1e-4 else f"={p:.{digits[0]}f}" if p < 0.01 else f"={p:.{digits[1]}f}"


def slash(t):
    return "/".join(map(str, t))


def show(b):
    return "$>200$" if b is None else str(b)


def thousands(v):
    return f"{v:,}".replace(",", "{,}")


# ---------------------------------------------------------------- reward-to-risk ratio: Tables 11, 12 and 13
ORDERS = ("net", "rule", "random")
ratio = {q: read(f"ratio/{q}.jsonl") for q in ORDERS}
single = {q: read(f"ratio/single_flips_{q}.jsonl") for q in ORDERS}
names = sorted(ratio["net"])
assert len(names) == 180 and all(set(ratio[q]) == set(single[q]) == set(names) for q in ORDERS)
size = {k: (ratio["net"][k]["n"], ratio["net"][k]["N"]) for k in names}
value = {q: {k: ratio[q][k]["value"] for k in names} for q in ORDERS}
with open(os.path.join(RES, "ratio/descents.csv")) as fh:
    descents = {r["name"]: r for r in csv.DictReader(fh)}
for m in ("SR", "CR", "NP"):
    value[m] = {k: float(descents[k][m]) for k in names}
exact = read("exact/bisection.jsonl")
value["EXACT"] = {k: e["certified"] for k, e in exact.items()}


def mean(m, S):
    return float(np.mean([value[m][k] for k in S]))


def against(a, b, S):
    return wtl([value[a][k] - value[b][k] for k in S])


def with_n(n):
    return [k for k in names if size[k][0] == n]


def with_N(N):
    return [k for k in names if size[k][1] == N]


rows = []
groups = [(f"$N={N}$", with_N(N)) for N in (50, 75, 100, 120)] + [None]
groups += [(f"$n={n}$", with_n(n)) for n in (50, 150, 250, 350, 450)] + [None, ("All", names)]
for g in groups:
    if g is None:
        rows.append(r"\midrule")
        continue
    label, S = g
    cells = bold_max([mean(m, S) for m in ("SR", "CR", "NP", "net")])
    cells += [slash(against("net", m, S)) for m in ("SR", "CR", "NP")]
    rows.append(f"{label} & {len(S)} & " + " & ".join(cells) + r" \\")
write_table(11, rows)

rows = []
linear_search = read("ratio/linear.jsonl")
variants = [
    ("Network, with blocks", ratio["net"], True),
    ("Linear score, with blocks", linear_search, True),
    ("Rule, with blocks", ratio["rule"], True),
    ("Random, with blocks", ratio["random"], True),
    None,
    ("Network, single flips", single["net"], False),
    ("Rule, single flips", single["rule"], False),
    ("Random, single flips", single["random"], False),
]
for v in variants:
    if v is None:
        rows.append(r"\midrule")
        continue
    label, D, timed = v  # only the versions with blocks were timed together
    cells = [f"{np.mean([after(D[k], b) for k in names]):.4f}" for b in (10, 20, 40, 80, 200)]
    cells.append(f"{np.mean([D[k]['value'] for k in names]):.4f}")
    cells.append(f"{np.mean([D[k]['time'] for k in names]):.1f}" if timed else "--")
    cells.append("--" if D is ratio["net"] else slash(wtl([value["net"][k] - D[k]["value"] for k in names])))
    rows.append(f"{label} & " + " & ".join(cells) + r" \\")
write_table(12, rows)


def mean_curve(runs, S):
    return {b: float(np.mean([after(runs[k], b) for k in S])) for b in range(1, 201)}


def after20(S, q="rule"):
    return wtl([after(ratio["net"][k], 20) - after(ratio[q][k], 20) for k in S])


rows = []
groups = [(f"$n={n}$", with_n(n)) for n in (50, 150, 250, 350, 450)] + [None]
groups += [(f"$N={N}$", with_N(N)) for N in (50, 75, 100, 120)] + [None, ("All", names)]
for g in groups:
    if g is None:
        rows.append(r"\midrule")
        continue
    label, S = g
    c = {q: mean_curve(ratio[q], S) for q in ORDERS}
    cells = bold_max([c[q][20] for q in ORDERS])
    cells += [show(sets_needed(c[q], c["net"][20])) for q in ("rule", "random")] + [slash(after20(S))]
    rows.append(f"{label} & {len(S)} & " + " & ".join(cells) + r" \\")
write_table(13, rows)

for m, s in (("SR", "SR"), ("CR", "CGS"), ("NP", "NGS"), ("rule", "RULE"), ("random", "RAND"), ("net", "NSS")):
    number[f"SVMean{s}"] = f"{mean(m, names):.4f}"
    if m in ("NP", "rule"):
        number[f"SV{s}W"], number[f"SV{s}T"], number[f"SV{s}L"] = against("net", m, names)
        d = np.array([value["net"][k] - value[m][k] for k in names])
        p = wilcoxon(d[abs(d) > TIE]).pvalue
        number[f"SV{s}P"] = "$<10^{-4}$" if p < 1e-4 else "$<10^{-3}$" if f"{p:.3f}" == "0.000" else f"{p:.3f}"
number["SVnInst"] = len(names)
number["SVTime"] = f"{np.mean([ratio['net'][k]['time'] for k in names]):.1f}"
number["SVTimeMax"] = f"{max(ratio['net'][k]['time'] for k in names):.0f}"
number["SVNgsTime"] = f"{np.mean([float(descents[k]['NP_time']) for k in names]):.1f}"
assert max(ratio["net"][k]["gap"] for k in names) <= 1.05e-4  # flip gap of the certificates (rounded: 1e-4)
curve = {q: mean_curve(ratio[q], names) for q in ORDERS}
for q, s in zip(ORDERS, ("Net", "Rule", "Rand")):
    number[f"SV{s}Tw"] = f"{curve[q][20]:.4f}"
number["SVRuleReach"] = sets_needed(curve["rule"], curve["net"][20])
number["SVRandReach"] = sets_needed(curve["random"], curve["net"][20])
many = [k for k in names if size[k][0] >= 350]
number["SVTwManyNum"], number["SVTwManyW"] = len(many), after20(many)[0]

# time needed to come close to the best value found by the five methods, and values at the time of NP
proposal = read("ratio/NP.jsonl")
timed = {"net": ratio["net"], "linear": linear_search, "rule": ratio["rule"], "random": ratio["random"], "NP": proposal}


def history(e):
    """(seconds, best value so far) of a run, with the results of Steps 3 to 5"""
    if "times" not in e:  # NP
        return e["trace"] + [(e["time"], e["value"])]
    return [(t, 1 - v) for t, (_, v) in zip(e["times"], e["trace"])] + e["stages"]


best = {k: max(D[k]["value"] for D in timed.values()) for k in names}
TARGET = 0.001


def time_to_target(e, k):
    return min((t for t, v in history(e) if v >= best[k] - TARGET - 1e-9), default=np.inf)


reach = {q: np.array([time_to_target(D[k], k) for k in names]) for q, D in timed.items()}
for q, s in (("net", "Net"), ("linear", "Lin"), ("rule", "Rule"), ("random", "Rand"), ("NP", "NP")):
    number[f"NRReach{s}"] = f"{100 * np.mean(np.isfinite(reach[q])):.0f}"
    number[f"NRMed{s}"] = f"{np.median(reach[q]):.1f}" if np.isfinite(np.median(reach[q])) else "never"
faster = (reach["net"] < reach["rule"]).sum(), (reach["net"] > reach["rule"]).sum()
number["NRFastW"], number["NRFastL"] = map(int, faster)


def value_at(e, seconds):
    return max((v for t, v in history(e) if t <= seconds), default=0.0)


for q, s in (("net", "Net"), ("linear", "Lin")):
    d = [value_at(timed[q][k], proposal[k]["time"]) - proposal[k]["value"] for k in names]
    number[f"NRNP{s}W"], number[f"NRNP{s}T"], number[f"NRNP{s}L"] = wtl(d)
    number[f"NRNP{s}V"] = f"{np.mean([value_at(timed[q][k], proposal[k]['time']) for k in names]):.4f}"
for seconds, s in ((1, "One"), (2, "Two"), (5, "Five")):  # the versions of NSS at equal times
    at = {q: np.array([value_at(timed[q][k], seconds) for k in names]) for q in ("net", "linear", "rule")}
    for q, t in (("linear", "Lin"), ("rule", "Rule")):
        number[f"NRAt{s}{t}W"], number[f"NRAt{s}{t}T"], number[f"NRAt{s}{t}L"] = wtl(list(at["net"] - at[q]))
    number[f"NRAt{s}P"] = f"{wilcoxon(at['net'] - at['linear']).pvalue:.3f}"
    number[f"NRAt{s}D"] = f"{at['net'].mean() - at['linear'].mean():+.4f}"
d = [value["net"][k] - linear_search[k]["value"] for k in names]
number["NRLinEndW"], number["NRLinEndT"], number["NRLinEndL"] = wtl(d)
number["NRLinEndP"], number["NRMeanLin"] = (
    f"{wilcoxon(d).pvalue:.2f}",
    f"{np.mean([e['value'] for e in linear_search.values()]):.4f}",
)

# instances with the same assets are not independent: averages over the 12 instances with the same n and seed
worst_p = 0.0
for m in ("SR", "CR", "NP"):
    group = {}
    for k in names:
        group.setdefault((size[k][0], ratio["net"][k]["seed"]), []).append(value["net"][k] - value[m][k])
    g = np.array([np.mean(v) for v in group.values()])
    assert len(g) == 15 and not (g < -TIE).any()
    number[f"NRGrp{m}"], worst_p = int((g > TIE).sum()), max(worst_p, wilcoxon(g).pvalue)
assert worst_p < 2e-4
number["NRGrpP"] = "2\\cdot10^{-4}"
moved = [e for e in ratio["net"].values() if e["moved"]]
number["SYMovRatio"] = len(moved)
number["SYGainRatio"] = f"{max(e['value'] - e['pre_value'] for e in moved):.3f}"
number["NCgiven"] = f"{100 * np.mean([e['given_up'] / e['N'] for e in ratio['net'].values()]):.0f}"
with open(os.path.join(RES, "ratio/other_radii.jsonl")) as fh:
    radii = [json.loads(line) for line in fh]
for theta, s in (("0.005", "Lo"), ("0.02", "Hi")):  # other radii, 30 instances each
    a, b = ({e["name"]: e for e in radii if e["theta"] == float(theta) and e["order"] == q} for q in ("net", "rule"))
    assert len(a) == 30 and set(a) == set(b)
    w = wtl([after(a[k], 20) - after(b[k], 20) for k in sorted(a)])
    number[f"SYRad{s}W"], number[f"SYRad{s}L"] = w[0], w[2]

# ---------------------------------------------------------------- comparison with the bisection method: Table 16
rows = []
for N, s in ((50, "Na"), (100, "Nb")):
    for n in (50, 150, 250, 350, 450, None):
        S = [k for k in exact if size[k][1] == N and n in (None, size[k][0])]
        a, b = mean("EXACT", S), mean("net", S)
        d = f"{b - a:+.4f}".replace("-0.0000", "0.0000").replace("+0.0000", "0.0000").replace("-", "$-$")
        ta, tb = bold_max([a, b])
        cells = [str(N if n == 50 else ""), str(n or "All"), ta, str(sum(exact[k]["proven"] for k in S))]
        cells += [f"{np.mean([exact[k]['time'] for k in S]):.0f}", tb]
        cells += [f"{np.mean([ratio['net'][k]['time'] for k in S]):.1f}", d, slash(against("net", "EXACT", S))]
        rows.append(" & ".join(cells) + r" \\")
    if N == 50:
        rows.append(r"\midrule")
    number[f"SVEx{s}W"], number[f"SVEx{s}T"], number[f"SVEx{s}L"] = against("net", "EXACT", S)
    number[f"SVExVal{s}"], number[f"SVNssVal{s}"] = f"{a:.4f}", f"{b:.4f}"
    number[f"SVExTime{s}"] = f"{np.mean([exact[k]['time'] for k in S]) / 60:.0f}"
    number[f"SVExProven{s}"] = sum(exact[k]["proven"] for k in S)
    number[f"SVNssTime{s}"] = f"{np.mean([ratio['net'][k]['time'] for k in S]):.1f}"
    number[f"SVExWorst{s}"] = f"{max(value['EXACT'][k] - value['net'][k] for k in S):.4f}"
    assert not any(exact[k]["proven"] and exact[k]["upper"] < value["net"][k] - 1e-6 for k in S)
write_table(16, rows)

# ---------------------------------------------------------------- mixed-integer model without bisection: Table 17
one = read("exact/one_shot.jsonl")
assert len(one) == 30 and all(one[k]["upper"] >= value["net"][k] - 1e-9 for k in one)


def average(S, f):
    return np.mean([f(k) for k in S])


rows = []
for N, s in ((50, "A"), (100, "B")):
    for r in (0.01, 0.1, 1.0):
        S = [k for k in one if one[k]["N"] == N and one[k]["r"] == r]
        cells = [str(N if r == 0.01 else ""), f"${r:g}$", f"{mean('EXACT', S):.4f}"]
        cells += [str(sum(exact[k]["proven"] for k in S)), f"{average(S, lambda k: exact[k]['time']) / 60:.1f}"]
        cells += [f"{average(S, lambda k: one[k]['value']):.4f}", str(sum(one[k]["proven"] for k in S))]
        cells += [f"{average(S, lambda k: one[k]['time']) / 60:.1f}", f"{average(S, lambda k: one[k]['upper']):.4f}"]
        cells += [f"{mean('net', S):.4f}", slash(wtl([value["net"][k] - one[k]["value"] for k in S]))]
        rows.append(" & ".join(cells) + r" \\")
    if N == 50:
        rows.append(r"\midrule")
    S = [k for k in one if one[k]["N"] == N]
    d = np.array([value["net"][k] - one[k]["value"] for k in S])
    number[f"SOS{s}W"], number[f"SOS{s}T"], number[f"SOS{s}L"] = wtl(d)
    number[f"SOS{s}Bis"] = sum(exact[k]["proven"] for k in S)
    number[f"SOS{s}Worst"] = f"{max(0, -d.min()):.4f}"
    proven = [k for k in S if one[k]["proven"]]
    number[f"SOS{s}Proven"] = len(proven)
    gap = [one[k]["upper"] - value["net"][k] for k in S if not one[k]["proven"]]
    number[f"SOS{s}GapLo"], number[f"SOS{s}GapHi"] = f"{min(gap):.2f}", f"{max(gap):.2f}"
    if proven:
        gap = [one[k]["upper"] - value["net"][k] for k in proven]
        number["SOSGapMean"], number["SOSGapMax"] = f"{np.mean(gap):.4f}", f"{max(gap):.4f}"
        number["SOSTime"] = f"{average(proven, lambda k: one[k]['time']) / 60:.1f}"
        number["SOSBisTime"] = f"{average(proven, lambda k: exact[k]['time']) / 60:.1f}"
write_table(17, rows)

# ---------------------------------------------------------------- three other problems: Tables 14 and 15
digits = read("classification_digits_cancer.jsonl")
keel = read("classification_keel.jsonl")
problems = {
    "T": ("Safety-first portfolio", read("safety_first.jsonl")),
    "S": ("Supply planning", read("supply.jsonl")),
    "U": ("Supply planning, new instances", read("supply_new.jsonl")),  # solved after the algorithm was final
    "C": ("Classification, wrong labels", {**digits, **keel}),
}
assert [len(p[1]) for p in problems.values()] == [90, 90, 90, 546]
for s, name in (("T", "safety_first"), ("S", "supply")):
    # multi-start procedure: the best of four runs, with their total time (at least the time of Steps 1 to 4)
    more = [read(f"multistart_{name}.jsonl", part) for part in ("second", "third", "fourth")]
    for k, e in problems[s][1].items():
        runs = [e["MS"]] + [m[k] for m in more]
        e["MS"] = dict(value=max(r["value"] for r in runs), time=sum(r["time"] for r in runs))
        assert e["MS"]["time"] >= e["net"]["time"] - e["net"]["cert_time"], k
rows13, rows14 = [], []
for s, (label, E) in problems.items():
    L = list(E.values())
    c = {q: {b: float(np.mean([after(e[q], b) for e in L])) for b in range(1, 201)} for q in ORDERS}
    for b in (10, 20):
        w = {q: wtl([after(e["net"], b) - after(e[q], b) for e in L]) for q in ("rule", "random")}
        cells = [label if b == 10 else "", str(len(L) if b == 10 else ""), str(b)]
        cells += bold_max([c[q][b] for q in ORDERS], ties=False)
        cells += [show(sets_needed(c[q], c["net"][b])) for q in ("rule", "random")]
        cells += [slash(w["rule"]), slash(w["random"])]
        rows13.append(" & ".join(cells) + r" \\")
    number[f"SX{s}RuleTwW"], number[f"SX{s}RuleTwL"] = w["rule"][0], w["rule"][2]
    number[f"SX{s}RandTwW"], number[f"SX{s}RandTwL"] = w["random"][0], w["random"][2]
    number[f"SX{s}RandTwP"] = p_text([after(e["net"], 20) - after(e["random"], 20) for e in L])
    methods = ("HINGE", "CCP", "MS")
    w = {m: wtl([e["net"]["value"] - e[m]["value"] for e in L]) for m in methods}
    cells = bold_max([np.mean([e[m]["value"] for e in L]) for m in methods + ("net",)])
    rows14.append(f"{label} & " + " & ".join(cells + [slash(w[m]) for m in methods]) + r" \\")
    number[f"SX{s}MsW"], number[f"SX{s}MsT"], number[f"SX{s}MsL"] = w["MS"]
    number[f"SX{s}TimeMs"] = f"{np.mean([e['MS']['time'] for e in L]):.1f}"
    number[f"SX{s}Time"] = f"{np.mean([e['net']['time'] for e in L]):.1f}"
    if s != "C":  # instances with the same data are averaged over the level t or D/B
        group = {}
        for e in L:
            group.setdefault((e["n"], e["N"], e["seed"]), []).append(after(e["net"], 20) - after(e["rule"], 20))
        g = np.array([np.mean(v) for v in group.values()])
        number[f"SX{s}GrpW"], number[f"SX{s}GrpL"] = int((g > 1e-6).sum()), int((g < -1e-6).sum())
        number[f"SX{s}GrpP"] = p_text(g)
write_table(14, rows13)
write_table(15, rows14)
every = [e for s, (_, E) in problems.items() if s != "U" for e in E.values()]
w = wtl([after(e["net"], 20) - after(e["rule"], 20) for e in every])
number["SXATwW"], number["SXATwT"], number["SXATwL"] = w

# certificates in double precision (Step 5) of all the results of Neural Set Search on the four problems
cert = [e["net"] for _, E in problems.values() for e in E.values()] + list(ratio["net"].values())
cert += [e for e in radii if e["order"] == "net"]
number["NRCertNum"] = thousands(len(cert))
certificates = [
    json.loads(line) for line in open(os.path.join(RES, "certificates.jsonl"))
]  # computed by check_certificates.py
assert len(certificates) == len(cert) and not any(e["better"] for e in certificates)
assert max(abs(e["value"] - e["stored_value"]) for e in certificates) < 1e-12


def power(v):
    m, x = f"{v:.1e}".split("e")
    return f"{m}\\cdot10^{{{int(x)}}}"


rows = []
for key, label in (
    ("ratio", "Reward-to-risk ratio"),
    ("ratio, other radii", "Reward-to-risk ratio, other radii"),
    ("safety_first", "Safety-first portfolio"),
    ("supply", "Supply planning"),
    ("supply_new", "Supply planning, new instances"),
    ("classification_digits_cancer", "Classification, digits and cancer data"),
    ("classification_keel", "Classification, KEEL data"),
    (None, "All"),
):
    L = [e for e in certificates if key in (None, e["benchmark"])]
    cells = [
        label,
        thousands(len(L)),
        f"{100 * max(e['violation'] for e in L):.1f}",
        f"{np.mean([e['solved'] for e in L]):.0f}",
    ]
    cells += [
        f"${power(max(e['gap'] for e in L))}$",
        f"${power(min(e['margin'] for e in L))}$",
        str(sum(e["moves"] > 0 for e in L)),
    ]
    rows += ([r"\midrule"] if key is None else []) + [" & ".join(cells) + r" \\"]
write_table("B1", rows)
number["NRCertGap"] = power(max(e["gap"] for e in certificates))
number["NRCertMargin"] = power(min(e["margin"] for e in certificates))
number["NRCertViol"] = f"{100 * max(e['cert_violation'] for e in cert):.1f}"
number["NRCertSolved"] = f"{np.mean([e['cert_solved'] for e in cert]):.0f}"
number["NRCertMoves"] = sum(e["cert_moves"] > 0 for e in cert)
number["NRCertGain"] = f"{1e4 * max(e['value'] - e.get('before_step5', e['value']) for e in cert):.1f}\\cdot10^{{-4}}"
with open(os.path.join(RES, "ratio/endpoint.json")) as fh:
    endpoint = json.load(fh)
number["NREndNum"], number["NREndNeg"] = endpoint["instances"], endpoint["with_negative_mean"]
number["NREndShare"] = f"{100 * endpoint['share_of_negative_means']:.1f}"
with open(
    os.path.join(RES, "network_study/network_time.json")
) as fh:  # time of the forward passes, 60 instances with seed 1
    share = [(100 * e["network"], e["search"]) for e in json.load(fh)]
number["NRShare"] = f"{sum(a for a, _ in share) / sum(b for _, b in share):.1f}"
number["NRShareLo"], number["NRShareHi"] = (f"{f(a / b for a, b in share):.1f}" for f in (min, max))
number["NRTimeRule"] = f"{np.mean([ratio['rule'][k]['time'] for k in names]):.1f}"

L = list(problems["C"][1].values())
number["SWnAll"] = len(L)
g = {}
for e in L:  # one value per data set
    g.setdefault(e["data"], []).append(after(e["net"], 20) - after(e["rule"], 20))
g = np.array([np.mean(g[d]) for d in sorted(g)])
number["SWASets"] = len(g)
number["SWASetTwW"], number["SWASetTwL"] = int((g > 1e-6).sum()), int((g < -1e-6).sum())
number["SWASetTwP"] = p_text(g)
for s, E in (("D", digits), ("E", keel)):
    noisy = [e for e in E.values() if e["bad"] > 0]
    hit = sum(e["net"]["hit"] for e in noisy)
    number[f"SW{s}recall"] = f"{100 * hit / sum(e['bad'] for e in noisy):.0f}"
    number[f"SW{s}prec"] = f"{100 * hit / sum(e['net']['given_up'] for e in noisy):.0f}"
for theta, s in (("0.1", "Lo"), ("0.5", "Hi")):  # 512 random features
    H = read(f"classification_many_features_theta{theta}.jsonl").values()
    assert len(H) == 45
    w = wtl([e["net"]["value"] - e["ms"]["value"] for e in H])
    number[f"SZHd{s}W"], number[f"SZHd{s}T"], number[f"SZHd{s}L"] = w
large = read("large_simulated.jsonl").values()
for N, s in ((200, "TwoH"), (300, "ThreeH")):
    w = wtl([after(e["net"], 20) - after(e["rule"], 20) for e in large if e["N"] == N])
    number[f"SN{s}W"], number[f"SN{s}L"] = w[0], w[2]

# ---------------------------------------------------------------- study of the network: Tables 8, 9 and 10
with open(os.path.join(RES, "network_study/runs.json")) as fh:
    runs = json.load(fh)
with open(os.path.join(RES, "network_study/analysis.json")) as fh:
    study = json.load(fh)


def spread(values, digits, scale=1):
    v = scale * np.array(values, float)
    return f"{np.mean(v):.{digits}f} $\\pm$ {np.std(v, ddof=1):.{digits}f}"


with open(os.path.join(RES, "network_study/value20.json")) as fh:
    VALUE20 = json.load(fh)  # value of the search after 20 sets: network -> instance -> value


def value20(name):
    return VALUE20[name]


with open(os.path.join(RES, "network_study/moves.json")) as fh:
    moves = json.load(fh)  # held-out states: improvement by the first 1, 4, 8 flips and by the moves of Algorithm 2
number["NRMovStates"], number["NRMovInst"] = moves["states"], moves["instances"]


def realized(name, column=3):
    return float(np.average(np.array(moves["share"][name])[:, column], weights=moves["gain"]))


rows = []
for q, label, macro in (("random", "Random order", "SVRandTw"), ("rule", "Simple rule", "SVRuleTw")):
    a = study[q]
    cells = [
        label,
        "--",
        "--",
        f"{100 * a['top1']:.1f}",
        f"{100 * a['top8']:.1f}",
        f"{100 * realized(q):.1f}",
        number[macro],
    ]
    rows.append(" & ".join(cells) + r" \\")
    number["NRMov" + ("Rand" if q == "random" else "Rule")] = f"{100 * realized(q):.0f}"
architectures = [
    None,
    ("linear", "Linear score"),
    ("mlp", "MLP on each token"),
    ("deepsets", "Deep Sets"),
    ("flip1", "\\Net{} with 1 block"),
    ("flip2", "\\Net{} with 2 blocks"),
    ("nopairs", "\\Net{} without angles, 4 blocks"),
    ("flip", "\\Net, 4 blocks"),
    None,
    ("flip_useful", "\\Net, first term of the loss only"),
    ("flip_ranking", "\\Net, second term of the loss only"),
    ("flip_nodual", "\\Net{} without the dual features"),
    ("linear_nodual", "Linear score without the dual features"),
]
search20 = {}  # value of the search after 20 sets: [seed][instance]
for v in architectures:
    if v is None:
        rows.append(r"\midrule")
        continue
    a, label = v
    R = [next(e for e in runs if e["name"] in (f"arch_{a}_s{seed}", f"{a}_s{seed}")) for seed in (0, 1, 2)]
    res = {k: [e["res"][k] for e in R] for k in ("loss", "top1", "top8")}
    search20[a] = np.array([[value20(f"{a}_s{seed}")[k] for k in names] for seed in (0, 1, 2)])
    m = [realized(e["name"]) for e in R]
    cells = [
        label,
        thousands(R[0]["weights"]),
        spread(res["loss"], 2) if a not in ("flip_useful", "flip_ranking") else "--",
    ]
    cells += [
        spread(res["top1"], 1, 100),
        spread(res["top8"], 1, 100),
        spread(m, 1, 100),
        spread(search20[a].mean(1), 4),
    ]
    rows.append(" & ".join(cells) + r" \\")
    s = "NC" + a.replace("1", "One").replace("2", "Two").replace("_", "")
    number[s + "W"], number[s + "Loss"] = thousands(R[0]["weights"]), f"{np.mean(res['loss']):.2f}"
    number[s + "Top"], number[s + "Eight"] = (f"{100 * np.mean(res[k]):.1f}" for k in ("top1", "top8"))
    number[s + "Mov"], number[s + "Tw"] = f"{100 * np.mean(m):.0f}", f"{search20[a].mean():.4f}"
write_table(8, rows)

# FlipFormer against the linear score: three training seeds each, the 15 groups of instances with the same assets are drawn again
group = {}
for i, k in enumerate(names):
    group.setdefault((size[k][0], ratio["net"][k]["seed"]), []).append(i)
group = list(group.values())
rng = np.random.default_rng(0)
draws = []
for _ in range(10000):
    i = np.concatenate([group[g] for g in rng.integers(len(group), size=len(group))])
    s1, s2 = rng.integers(3, size=3), rng.integers(3, size=3)
    draws.append(search20["flip"][s1][:, i].mean() - search20["linear"][s2][:, i].mean())
number["NRDiff"] = f"{search20['flip'].mean() - search20['linear'].mean():+.4f}".replace("-", "$-$").replace("+", "")
number["NRDiffLo"], number["NRDiffHi"] = (
    f"{v:+.4f}".replace("-", "$-$").replace("+", "") for v in np.quantile(draws, (0.025, 0.975))
)
gain = np.array(moves["gain"])
share = {
    a: np.mean([np.array(moves["share"][f"arch_{a}_s{seed}"]) for seed in (0, 1, 2)], 0) for a in ("flip", "linear")
}
d = (share["flip"][:, 3] - share["linear"][:, 3]) * gain  # difference of the improvements of one step, by instance
d = np.array([d[np.array(moves["group"]) == g].mean() for g in sorted(set(moves["group"]))])
number["NRStepW"], number["NRStepL"] = int((d > 1e-5).sum()), int((d < -1e-5).sum())
p = wilcoxon(d).pvalue
assert p < 1e-4
for column, q in ((0, "One"), (1, "Four"), (2, "All")):
    for a, t in (("flip", "Net"), ("linear", "Lin")):
        number[f"NRMov{t}{q}"] = f"{100 * np.mean([realized(f'arch_{a}_s{seed}', column) for seed in (0, 1, 2)]):.0f}"
with open(os.path.join(RES, "network_study/orders.json")) as fh:
    orders = json.load(fh)
for k, q in (("different terms", "Terms"), ("first term, two seeds", "First"), ("second term, two seeds", "Second")):
    number[f"NROrd{q}"], number[f"NROrdTop{q}"] = f"{100 * orders[k]['pairs']:.0f}", f"{100 * orders[k]['first']:.0f}"
labels = [json.loads(line) for line in open(os.path.join(RES, "network_study/labels.jsonl"))]
key = lambda e: (e["gain"], e["accurate"], e["N"], e["n"])  # the two samples are drawn from the same states
first = {key(e) for e in labels if e["kind"] == "all"}
number["NRLabBoth"] = sum(e["kind"] == "near" and key(e) in first for e in labels)
for kind, q in (("near", "Near"), ("all", "All")):
    L = [e for e in labels if e["kind"] == kind]
    number[f"NRLab{q}Num"] = thousands(len(L))
    number[f"NRLab{q}Chg"] = int(sum((e["gain"] > 2e-4) != (e["accurate"] > 2e-4) for e in L))
    number[f"NRLab{q}"] = (
        f"{100 * np.mean([(e['gain'] > 2e-4) != (e['accurate'] > 2e-4) for e in L]):.{1 if kind == 'all' else 0}f}"
    )

rows = []
algorithms = [
    ("sgd", "SGD with Nesterov momentum"),
    ("rmsprop", "RMSProp"),
    ("adam", "Adam"),
    ("adamw", "AdamW"),
    ("lbfgs", "L-BFGS"),
    ("adam+lbfgs", "Adam (70\\% of the time), then L-BFGS"),
]
rate = {1e-3: "10^{-3}", 3e-3: "3\\cdot10^{-3}", 3e-4: "3\\cdot10^{-4}"}
for o, label in algorithms:
    R = [e for e in runs if e["arch"] == "flip" and e["opt"] == o]
    # the learning rate with the smallest validation loss, for the first seed
    lr = min((e["val"]["loss"], e["lr"]) for e in R if e["seed"] == 0)[1]
    R = [e for e in R if e["lr"] == lr]
    cells = [
        label,
        "line search" if o == "lbfgs" else f"${rate.get(lr, lr)}$",
        spread([e["res"]["loss"] for e in R], 2),
    ]
    cells += [spread([e["res"][k] for e in R], 1, 100) for k in ("top1", "top8")]
    rows.append(" & ".join(cells) + r" \\")
write_table(9, rows)

final = {k: after(ratio["net"][k], 20) for k in names}
rule = np.array([after(ratio["rule"][k], 20) for k in names])
N_of = np.array([size[k][1] for k in names])
networks = [
    ("Final network", "4 h, GPU, $N\\le300$", final, None),
    ("Second training run", "2 h, GPU, $N\\le300$", value20("second_run"), "Seed"),
    ("Without the angles", "2 h, GPU, $N\\le300$", value20("no_angles"), "Nop"),
    ("Small network", "42 min, CPU, $N=50$", value20("small"), "Small"),
]
rows = []
for label, training, v, s in networks:
    d = np.array([v[k] for k in names]) - rule
    cells = [label, training, f"{np.mean(list(v.values())):.4f}"]
    cells += [slash(wtl(d[N_of == N])) for N in (50, 75, 100, 120)] + [slash(wtl(d))]
    rows.append(" & ".join(cells) + r" \\")
    if s:
        number[f"SN{s}P"] = f"{wilcoxon([v[k] - final[k] for k in names]).pvalue:.2f}"
write_table(10, rows)

d = search20["flip"][0] - search20["linear"][0]  # first seed
number["NClinRatW"], number["NClinRatT"], number["NClinRatL"] = wtl(d)
number["NClinRatP"] = f"{wilcoxon(d).pvalue:.2f}"
for s, q, name in (("T", "Tar", "safety_first"), ("S", "Sup", "supply"), ("C", "Lab", "classification")):
    other = read(f"network_study/linear_{name}.jsonl")
    E = problems[s][1]
    assert set(E) == set(other)
    d = [after(E[k]["net"], 20) - after(other[k], 20) for k in sorted(E)]
    number[f"NClin{q}P"] = f"{wilcoxon(d).pvalue:.2f}"
for a, s in (("flip1", "Net"), ("linear", "Lin")):
    E = read(f"network_study/whole_change_{a}.jsonl")
    number[f"NCwhole{s}"] = f"{np.mean([after(e, 20) for e in E.values()]):.4f}"
number["NCruleTopT"], number["NCruleEightT"] = (f"{100 * study['rule'][k]:.1f}" for k in ("top1", "top8"))
number["NCuseful"], number["NCstates"] = f"{100 * study['useful']:.0f}", thousands(study["states"])
for k, q in zip(study["perm"], ("Prim", "Dual", "Set", "Inst", "Ang")):
    number[f"NCperm{q}"] = f"{100 * (study['final']['top1'] - np.mean(study['perm'][k]['top1'])):.1f}"

ck = torch.load(os.path.join(ROOT, "networks/flipformer.pt"), map_location="cpu", weights_only=False)
number["SVWeights"] = thousands(sum(v.numel() for v in ck["model"].values()))
with open(os.path.join(RES, "network_study/training.json")) as fh:
    training = json.load(fh)
g, updates = training["gradient"], training["updates"]["flipformer"]
number["NCupdates"], number["NCreuse"] = (
    thousands(updates),
    f"{128 * updates / ck['states']:.1f}",
)  # mini-batches of 128 states
number["NClossA"], number["NClossB"] = (f"{ck['hist'][i]['loss']:.1f}" for i in (0, -1))
number["NCgainLo"], number["NCgainHi"] = (f"{training['best_gain'][q]:.{d}f}" for q, d in (("0.05", 4), ("0.95", 3)))
for q, N in zip("ABC", (50, 100, 300)):
    number[f"NClat{q}"] = f"{training['latency'][str(N)]:.0f}"
number["NCflipsM"] = 50 * ck["states"] // 10**6  # at least 50 flips in each labeled state
with open(os.path.join(ROOT, "networks/portfolio_network.pt"), "rb") as fh:
    number["NRNPweights"] = thousands(
        sum(v.numel() for v in torch.load(fh, map_location="cpu", weights_only=False)["model"].values())
    )
number["NCgradRatio"] = f"{g['queries, keys, values'] / g['angle bias']:.0f}"
for s, k in (("Bias", "angle bias"), ("Att", "queries, keys, values")):
    m, e = f"{g[k]:.1e}".split("e")
    number[f"NCgrad{s}"] = f"{m}\\cdot10^{{{int(e)}}}"
    for t, o, lr in (
        ("SGD", "sgd", 0.1),
        ("AW", "adamw", 0.003),
    ):  # the learning rates of Table 9, mean over the three seeds
        moved = [v[k] for v in training["change"].values() if v["opt"] == o and v["lr"] == lr]
        assert len(moved) == 3
        number[f"NCmove{t}{s}"] = f"{100 * np.mean(moved):.0f}"
number["SVStates"], number["SVDim"], number["SVLayers"] = thousands(ck["states"]), ck["cfg"]["dim"], ck["cfg"]["layers"]
last = ck["hist"][-1]["val"]  # validation states of the training, for each number of data points
for N, q in ((50, "A"), (100, "B"), (300, "C")):
    for i, t in enumerate(("FinTop", "FinEight", "RuleTop", "RuleEight")):
        number[f"NC{t}{q}"] = f"{100 * last[N][i]:.0f}"
small = torch.load(os.path.join(ROOT, "networks/flipformer_small.pt"), map_location="cpu", weights_only=False)
number["SNSmallWeights"] = thousands(sum(v.numel() for v in small["model"].values()))

for (_, v), s in zip(solve_example(), ("Keep", "Best")):  # example of Figure 2
    number[f"SToy{s}"] = f"{v:.3f}"

with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
    fh.writelines("\\newcommand{\\%s}{%s}\n" % kv for kv in number.items())
print(f"11 tables and {len(number)} numbers written to {OUT}")
