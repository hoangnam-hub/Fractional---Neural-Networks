# Neural Set Search

Code, trained networks and results of the paper

> H. N. Nguyen, *Neural Set Search: a neural-based solver with local certificates for distributionally robust optimization*, 2026.

The release **v1.0** is the version used in the paper.

The paper maximizes the worst-case probability of success of a decision over a Wasserstein ball. The problem is reformulated exactly as a
search over the set of data points to give up. An attention network, **FlipFormer**, ranks the data points to give up or to take back, and convex
optimization evaluates every proposal. The decision that is returned has an exact value and a certificate: no decision that fails on the same
data points, up to one, is better by more than a computed gap.

## Quick start

The programs were tested with Python 3.13. No graphics card and no commercial solver are needed for the search.

    git clone https://github.com/hoangnam-hub/Fractional---Neural-Networks.git
    cd Fractional---Neural-Networks
    pip install -r requirements.txt
    python demo.py                      # solves one simulated instance with three orders of the candidates (about one minute)
    python tables/make_tables.py        # rebuilds Tables 8 to 17 and B.1 and all the numbers of Section 4 from the stored results
    python tables/make_figures.py       # rebuilds Figure 2 and Figures 6 to 8

The last two commands write to the folder `output/`. They solve nothing and take a few seconds.

Use in your own program:

```python
import numpy as np
from poe.data import Instance
from poe.nss import load_network, neural_set_search

returns = np.loadtxt("my_returns.csv", delimiter=",")            # N rows (data points), n columns (assets)
inst = Instance(returns, r=0.1, theta=0.01)                      # threshold of the reward-to-risk ratio, radius of the ball
result = neural_set_search(inst, load_network("networks/flipformer.pt"))
print(result["value"], result["gap"], result["x"])               # exact worst-case probability of success, flip gap, portfolio
```

## Content

| Folder | Content |
|---|---|
| `poe/` | the library: instances (`data.py`, `target.py`, `supply.py`, `cls.py`, `instances.py`), batched solver (`batch.py`), search and FlipFormer (`search.py`), certificate in double precision (`certificate.py`), complete algorithm (`nss.py`), other methods (`dca.py`, `model.py`, `exact.py`), training (`training.py`) |
| `experiments/` | the programs that produce the results, see below |
| `network_study/` | the study of the network (Section 4.2) |
| `networks/` | weights of the trained networks (for the study of Section 4.2: one training seed of each network) |
| `results/` | stored results of all the runs, one JSON line per instance |
| `tables/` | tables, numbers and figures of the paper from the stored results |
| `checks/` | numerical checks of the theorems, and of the stored values |
| `data/` | description of the data, see `data/README.md` |

## Repeating the experiments

`--compare` prints the difference from the stored value. Values are reproduced exactly on the same type of computer, and up to about 1e-4 on
others. Times depend on the computer. `--limit 3` runs only three instances. The problems `ratio` and `safety_first` need the monthly stock
returns, and `classification_keel` needs the KEEL file (`data/README.md`).

| Paper | Command |
|---|---|
| Neural Set Search | `python experiments/run_nss.py --problem supply --order net --compare` (also `--order rule`, `random`; `--single-flips`; `--theta`; `--problem supply_new` for the instances created after the algorithm was final) |
| Search with the linear score | `python experiments/run_nss.py --problem ratio --network networks/study/linear.pt --compare` |
| SR, CR, NP | `python experiments/descents.py --method NP --compare` |
| Hinge, CCP, Multi-start | `python experiments/references.py --problem supply --compare` |
| Classification with 512 random features | `python experiments/many_features.py --theta 0.1 --compare` |
| 200 and 300 data points | `python experiments/large_simulated.py --compare` |
| EXACT | `python experiments/exact_bisection.py` (Gurobi) |
| ONE-SHOT | `python experiments/exact_one_shot.py` (Gurobi) |
| Training of FlipFormer | `python experiments/train_flipformer.py --hours 4 --out my_network.pt` |
| Training of the network of NP | `python experiments/train_portfolio_network.py --out my_portfolio_network.pt` |
| Study of the network | `network_study/collect.py`, `study.py`, `moves.py`, `orders.py`, `labels.py`, `analyse.py`, `gradients.py`; `experiments/value20.py` |

`python checks/check_theory.py` and `check_ranking_loss.py` test the statements of the paper on small random instances, `check_results.py` computes the
stored values and certificates again, `check_certificates.py` computes the 1,056 certificates of Table B.1, and `network_time.py` measures the share of the time that is spent in the network.

## Result files

Each line of a file in `results/` is one instance. The main fields are `value` (exact worst-case probability of success), `gap` (flip gap of the
certificate), `x` or `u` (decision), `given_up` (number of data points given up), `trace` (number of sets settled, best value of Phi so far; the worst-case value is one
minus Phi), `times` (seconds of the entries of `trace`) and `time` (seconds of the complete algorithm). For the three problems other than the
reward-to-risk ratio, the results of the three orders are in the fields `net`, `rule` and `random`, and those of the classical methods in `HINGE`,
`CCP` and `MS`. `results/certificates.jsonl` holds the certificates of the paper by benchmark. `results/exact/` holds the runs of the two exact methods with Gurobi 13.0.2.

The instances were generated for this paper, and all the methods are our own implementations. The values are not meant to be compared with those of
other studies.

## Use of an AI tool

The programs were written with the assistance of Claude (Anthropic), as declared in the paper.

## Licence and citation

The code is available under the MIT licence (`LICENSE`). To cite it, see `CITATION.cff`.
