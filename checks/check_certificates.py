"""Certificates of all the results of Neural Set Search with FlipFormer, computed again from the stored decisions (Table B.1 of the paper).

    python checks/check_certificates.py --part 0/2 ; python checks/check_certificates.py --part 1/2
    python checks/check_certificates.py --centers

Needs data/monthly_returns.csv and the KEEL file (data/README.md). One line per result is added to output/certificates_PART.jsonl; the lines
of the paper are in results/certificates.jsonl. --centers: for every stored decision, also those of the other orders, the set of the
failures S(x) = {k : margin <= 0} is compared with the set of the strictly negative margins. The two sets differ only if a margin is zero.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poe.certificate import certify, failures
from poe.instances import KEEL, RETURNS, instances

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--returns", default=RETURNS)
ap.add_argument("--keel", default=KEEL)
ap.add_argument("--part", default="0/1")
ap.add_argument("--centers", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)


def read(path):
    with open(os.path.join(ROOT, "results", path + ".jsonl")) as fh:
        return [json.loads(line) for line in fh]


def results():
    """(benchmark, order, instance, stored result) for all the stored decisions"""
    for order in ("net", "rule", "random", "linear"):
        stored = {e["name"]: e for e in read(f"ratio/{order}")}
        for _, build in instances("ratio", returns=a.returns):
            inst = build()
            yield "ratio", order, inst, stored[inst.name]
    radii = read("ratio/other_radii")
    for theta in (0.005, 0.02):
        for _, build in instances("ratio", theta=theta, returns=a.returns):
            inst = build()
            for e in radii:
                if e["name"] == inst.name and e["theta"] == theta:
                    yield "ratio, other radii", e["order"], inst, e
    for problem in ("safety_first", "supply", "supply_new", "classification_digits_cancer", "classification_keel"):
        stored = {e["name"]: e for e in read(problem)}
        for _, build in instances(problem, returns=a.returns, keel_file=a.keel):
            inst = build()
            for order in ("net", "rule", "random"):
                yield problem, order, inst, stored[inst.name][order]


if a.centers:
    count, changed, smallest = 0, 0, np.inf
    for problem, order, inst, e in results():
        S, margin = failures(inst, e.get("x") or e["u"])
        count, changed = count + 1, changed + int((S != (margin < 0)).any())
        smallest = min(smallest, np.abs(margin).min())
    print(
        f"{count} decisions, {changed} with a changed set, smallest margin relative to the lengths of x and z_k: {smallest:.1e}"
    )
    sys.exit()
i, m = map(int, a.part.split("/"))
os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
k = -1
with open(os.path.join(ROOT, "output", f"certificates_{i}.jsonl"), "w") as fh:
    for problem, order, inst, e in results():
        if order != "net":
            continue
        k += 1
        if k % m != i:
            continue
        x = np.array(e.get("x") or e["u"])
        c = certify(inst, x)
        line = dict(benchmark=problem, name=inst.name, theta=inst.theta, N=inst.N, value=c["value"], stored_value=e["value"])
        line.update(gap=c["gap"], stored_gap=e["gap"], solved=c["solved"], violation=c["violation"], margin=c["margin"])
        line.update(given_up=int(c["S"].sum()), better=c["better"] is not None, moves=e.get("cert_moves", 0))
        fh.write(json.dumps(line) + "\n")
        fh.flush()
print(f"part {a.part}: done")
