# ModCut++

Code for the paper *ModCut++: Certified Two-Way Modularity Partitioning with an Improved Additive Guarantee* by Seongsik Hwang, Woungjae Choo and Junghoon Kim.

ModCut++ splits a network into at most two parts of high modularity and returns an upper bound on the modularity of every such split.

## Contents

| Path | Purpose |
|---|---|
| `modcut/certificate.py` | Exact rational certificate for the additive error 0.15118, the error 0.15174 of outward rotation and the constants of Appendices A and C |
| `modcut/core.py`, `modcut/kernels.c` | Relaxation, upper bound, rounding, leaf alignment and node moves |
| `experiments/benchmark.py` | Independent check of the upper bounds and modularity values of the 15 real networks (EQ1, Table V) |
| `experiments/large_networks.py` | Large networks with early stopping (EQ3, Table VII) |
| `experiments/congress.py` | Voting networks of the United States Congress (EQ4, Figure 2) |
| `results/` | Output of the three experiments on an Apple M4 Pro |

The numbers printed in Tables V and VI and in the synthetic study (Appendix D) come from another implementation, which is not part of this repository. `experiments/benchmark.py` recomputes the upper bounds and modularity values of Table V with the code given here.

## Certificate

Needs only Python 3.9 or later, without any packages:

    python -m modcut.certificate

## Upper bounds

`verified_bound` in `modcut/core.py` checks the bound with a Cholesky factorisation that accounts for all rounding errors, so it is an upper bound on every two-way partition. It is used for the 15 real networks and the voting networks. The five largest networks are too big for this. For them `upper_bound` adds an allowance for the error of the Lanczos method, which in exact arithmetic is too small with probability at most 10^-6 per network.

## Experiments

These need a C compiler and the packages in `requirements.txt`. The C code is compiled on first use.

    pip install -r requirements.txt

**Benchmark.** Put the `.gml` files of the [Newman collection](https://websites.umich.edu/~mejn/netdata/) and `email-Eu-core`, `ca-GrQc`, `ca-HepTh` and `facebook_combined` (`.txt.gz`) from [SNAP](https://snap.stanford.edu/data/) into a folder, then run

    python experiments/benchmark.py DATA_DIR

**Large networks.** Download `email-Enron`, `soc-Epinions1`, `com-dblp.ungraph`, `com-amazon.ungraph` and `com-youtube.ungraph` (`.txt.gz`) from [SNAP](https://snap.stanford.edu/data/) into a folder, then run

    python experiments/large_networks.py DATA_DIR email-Enron soc-Epinions1

**Congress.** Download `HSall_votes.csv` and `HSall_members.csv` from [Voteview](https://voteview.com/data) into a folder, then run

    python experiments/congress.py DATA_DIR

Voteview also lists the positions of the President with the votes of a chamber. The script removes them.

Modularity values can differ slightly between processors and compilers because the kernels use single-precision arithmetic, and running times vary between runs.
