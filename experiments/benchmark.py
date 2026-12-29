"""EQ1: independent check of the benchmark on the 15 real networks (Table V).

Usage:  python experiments/benchmark.py DATA_DIR [NAME ...]
where DATA_DIR holds the .gml files from https://websites.umich.edu/~mejn/netdata/ and the
SNAP edge lists email-Eu-core, ca-GrQc, ca-HepTh and facebook_combined (.txt.gz).

The relaxation is solved until the dual gap is below 1e-7. The largest eigenvalue in the upper
bound is computed with a dense solver, or for AS-2006 with Lanczos and the allowance of
Appendix E, so that the reported U does not rely on an unconverged Ritz value. KMM16 and
ModCut++ are reported as mean and standard deviation over disjoint blocks of 32 candidates.
"""
import json
import math
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from large_networks import louvain, spectral  # noqa: E402
from modcut.core import Relaxation, from_edges, load_snap, single_candidate, upper_bound  # noqa: E402

FILES = {"Karate": "karate", "Dolphins": "dolphins", "Les Miserables": "lesmis", "Pol. Books": "polbooks", "Adjnoun": "adjnoun",
         "Football": "football", "C. elegans": "celegansneural", "Netscience": "netscience", "Email-Eu-core": "email-Eu-core",
         "Pol. Blogs": "polblogs", "Facebook": "facebook_combined", "ca-GrQc": "ca-GrQc", "Power grid": "power",
         "ca-HepTh": "ca-HepTh", "AS-2006": "as-22july06"}
DENSE_LIMIT, SWEEP_LIMIT = 9000, 20000


def load(data, stem):
    gml = data / f"{stem}.gml"
    if not gml.exists():
        return load_snap(data / f"{stem}.txt.gz")
    pairs = re.findall(r"source\s+(\d+)\s+target\s+(\d+)", gml.read_text(encoding="latin-1"))
    return from_edges(np.array(pairs, dtype=np.int64))


def dense_bounds(graph, value, beta):
    """The uniform bound S + n lambda^+ and the degree-weighted bound of Appendix E."""
    W = graph.A.toarray() / graph.vol - np.outer(graph.p, graph.p)
    b, r, last = beta * graph.p, 1 / np.sqrt(graph.p), [graph.n - 1, graph.n - 1]
    from scipy.linalg import eigh
    uniform = eigh(W / 2 - np.diag(b), eigvals_only=True, subset_by_index=last)[0]
    weighted = eigh((W / 2) * np.outer(r, r) - np.diag(beta), eigvals_only=True, subset_by_index=last)[0]
    return value + graph.n * max(uniform, 0), value + max(weighted, 0)


def solve(graph):
    relaxation = Relaxation(graph, math.ceil(math.sqrt(2 * graph.n)) + 1)
    step = 50
    while True:
        relaxation.run(step)
        value, beta = relaxation.dual()
        if graph.n <= 1500:
            gap = dense_bounds(graph, value, beta)[1] - value
        else:
            gap = upper_bound(graph, value, beta, 300, relaxation.rng)[0] - value
        if gap <= 1e-7 or relaxation.sweeps >= SWEEP_LIMIT:
            return relaxation, value, beta
        step = min(2 * step, 400)


def run(data, name):
    graph = load(data, FILES[name])
    relaxation, value, beta = solve(graph)
    if graph.n <= DENSE_LIMIT:
        uniform, bound = dense_bounds(graph, value, beta)
    else:
        uniform, bound = None, upper_bound(graph, value, beta, 3000, relaxation.rng)[1]
    blocks = 64 if graph.n <= 5000 else 16
    draw = {rule: [single_candidate(relaxation, rule, 1 + c + (10**6 if rule else 0)) for c in range(32 * blocks)] for rule in (False, True)}
    plain = np.array([q[0] for q in draw[False]]).reshape(blocks, 32).max(1)
    mixed = np.array([[q[2] for q in draw[False][32 * b:32 * b + 16]] + [q[2] for q in draw[True][32 * b:32 * b + 16]] for b in range(blocks)]).max(1)
    runs = [louvain(graph, seed, best=True)[0] for seed in range(32)]
    return dict(network=name, n=graph.n, m=graph.m, sweeps=relaxation.sweeps, S=value, U=float(bound), U_uniform=uniform,
                spectral=spectral(graph, best=True)[0], louvain_first=runs[0], louvain_mean=float(np.mean(runs)), louvain_best5=max(runs[:5]),
                louvain_best32=max(runs), kmm16_mean=float(plain.mean()), kmm16_std=float(plain.std(ddof=1)),
                modcut_mean=float(mixed.mean()), modcut_std=float(mixed.std(ddof=1)), modcut_min=float(mixed.min()), modcut_max=float(mixed.max()))


def main():
    data = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:] or FILES:
        r = run(data, name)
        (ROOT / "results" / f"benchmark_{FILES[name]}.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
        print(f"{name:15s} sweeps {r['sweeps']:5d} U-S {r['U'] - r['S']:.1e} U {r['U']:.5f} spectral {r['spectral']:.5f} louvain {r['louvain_first']:.5f}/"
              f"{r['louvain_best5']:.5f}/{r['louvain_best32']:.5f} kmm16 {r['kmm16_mean']:.5f} modcut++ {r['modcut_mean']:.5f} +- {r['modcut_std']:.5f}", flush=True)


if __name__ == "__main__":
    main()
