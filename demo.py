"""Neural Set Search on one simulated instance of the reward-to-risk ratio: 200 assets, 100 months. No data file is needed.

python demo.py"""

import numpy as np
import torch

from poe.data import Instance, simulated_returns
from poe.nss import load_network, neural_set_search

torch.set_num_threads(1)
inst = Instance(simulated_returns(np.random.default_rng(7), 100, 200), r=0.1, theta=0.01, name="demo")
network = load_network("networks/flipformer.pt")
print("Which data points should be given up? One simulated instance with 100 data points and 200 assets.\n")
print("order of the candidates   value after 20 sets   final value   given up   flip gap   seconds")
for name, order in (("network (FlipFormer)", network), ("simple rule", "rule"), ("random", "random")):
    r = neural_set_search(inst, order)
    after20 = 1 - min(v for sets, v in r["trace"] if sets <= 20)
    print(f"{name:24s}  {after20:19.4f}   {r['value']:11.4f}   {r['given_up']:8d}   {r['gap']:8.1e}   {r['time']:7.1f}")
print(
    "\nvalue: exact worst-case probability of success of the decision. flip gap: no decision that fails on the same data points,"
)
print("up to one, is better by more than this number.")
