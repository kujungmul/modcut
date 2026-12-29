# ModCut++

Code for the paper *ModCut++: Certified Two-Way Modularity Partitioning with an Improved Additive Guarantee* by Seongsik Hwang, Woungjae Choo and Junghoon Kim.

ModCut++ splits a network into at most two parts of high modularity and returns an upper bound on the modularity of every such split.

## Contents

| Path | Purpose |
|---|---|
| `modcut/certificate.py` | Exact rational certificate for the additive error 0.15118 and the constants of Appendix A |
| `modcut/core.py`, `modcut/kernels.c` | Relaxation, upper bound, rounding, leaf alignment and node moves |
| `experiments/large_networks.py` | Large networks with early stopping (EQ3, Table VII) |
| `experiments/congress.py` | Voting networks of the United States Congress (EQ4, Figure 2) |
| `results/` | Output of the two experiments on an Apple M4 Pro |

This repository covers the certificate and the experiments listed above. It does not contain the code of the benchmark on the 15 smaller networks (Tables V and VI) or of the synthetic study (Appendix D), which used a separate implementation.

## Certificate

Needs only Python 3.9 or later, without any packages:

    python -m modcut.certificate

## Experiments

These need a C compiler and the packages in `requirements.txt`. The C code is compiled on first use.

    pip install -r requirements.txt

**Large networks.** Download `email-Enron`, `soc-Epinions1`, `com-dblp.ungraph`, `com-amazon.ungraph` and `com-youtube.ungraph` (`.txt.gz`) from [SNAP](https://snap.stanford.edu/data/) into a folder, then run

    python experiments/large_networks.py DATA_DIR email-Enron soc-Epinions1

**Congress.** Download `HSall_votes.csv` and `HSall_members.csv` from [Voteview](https://voteview.com/data) into a folder, then run

    python experiments/congress.py DATA_DIR

Modularity values can differ slightly between processors and compilers because the kernels use single-precision arithmetic, and running times vary between runs.
