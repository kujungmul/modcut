"""EQ3: ModCut++ on large networks with early stopping, and two baselines.

Usage:  python experiments/large_networks.py DATA_DIR NAME [NAME ...]
where DATA_DIR/NAME.txt.gz is an edge list from https://snap.stanford.edu/data/.
"""
import json
import pathlib
import random
import sys
import time

import igraph
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modcut.core import Relaxation, load_snap, round_solution, upper_bound  # noqa: E402

RANK, TOLERANCE, LOUVAIN_RUNS = 64, 5e-4, 5


def leading_signs(matvec, n, **options):
    operator = LinearOperator((n, n), matvec=lambda v: matvec(v.ravel()), dtype=float)
    return np.where(eigsh(operator, 1, which="LA", **options)[1][:, 0] >= 0, 1, -1).astype(np.int8)


def merge_communities(B, vol, total):
    """Split the communities (weights B, volumes vol) into two groups of high modularity."""
    k = len(vol)
    if k <= 22:  # exact
        W = B.toarray() / total - np.outer(vol, vol) / total**2
        splits = (np.array([1] + [1 if z >> b & 1 else -1 for b in range(k - 1)]) for z in range(1 << (k - 1)))
        return max(splits, key=lambda x: x @ W @ x).astype(np.int8)
    x = leading_signs(lambda v: B @ v - vol * (vol @ v) / total, k)
    off, m = B - sp.diags(B.diagonal()), total / 2
    field, side, changed = off @ x.astype(float), vol @ x, True
    while changed:  # greedy flips of whole communities
        changed = False
        for i in range(k):
            if -x[i] * field[i] / m + (vol[i] * x[i] * side - vol[i] ** 2) / (2 * m**2) > 1e-13:
                row = off.getrow(i)
                field[row.indices] -= 2 * x[i] * row.data
                side -= 2 * vol[i] * x[i]
                x[i] = -x[i]
                changed = True
    return x


def louvain(graph, seed, best=False):
    """Louvain communities merged into two groups, followed by node moves."""
    random.seed(seed)
    start = time.time()
    upper = sp.triu(graph.A).tocoo()
    label = np.array(igraph.Graph(n=graph.n, edges=np.c_[upper.row, upper.col]).community_multilevel().membership)
    member = sp.csr_matrix((np.ones(graph.n), (np.arange(graph.n), label)), (graph.n, label.max() + 1))
    x = merge_communities((member.T @ graph.A @ member).tocsr(), np.asarray(member.T @ graph.deg).ravel(), graph.vol)
    return graph.refine(x[label].copy(), best), time.time() - start


def spectral(graph, best=False):
    """Leading eigenvector of the modularity matrix, followed by node moves."""
    start = time.time()
    s = leading_signs(lambda v: graph.A @ v - graph.deg * (graph.deg @ v) / graph.vol, graph.n, tol=1e-6)
    return graph.refine(s, best), time.time() - start


def modcut(graph):
    begin = time.time()
    relaxation = Relaxation(graph, RANK)
    for sweeps in (10, 10, 20, 40, 80, 160, 320):
        relaxation.run(sweeps)
        value, beta = relaxation.dual()
        if upper_bound(graph, value, beta, 300, relaxation.rng)[0] - value < TOLERANCE:
            break
    solved = time.time()
    _, bound = upper_bound(graph, value, beta, 3000, relaxation.rng)
    bound_seconds, start = time.time() - solved, time.time()
    q, _, _ = round_solution(relaxation)
    return dict(Q=q, S=value, U=bound, gap=bound - q, sweeps=relaxation.sweeps, seconds_sweeps=relaxation.seconds,
                seconds_stopping_test=solved - begin - relaxation.seconds, seconds_bound=bound_seconds,
                seconds_rounding=time.time() - start, seconds_total=time.time() - begin)


def main():
    data = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:]:
        graph = load_snap(data / f"{name}.txt.gz")
        runs = [louvain(graph, seed) for seed in range(LOUVAIN_RUNS)]
        q, seconds = spectral(graph)
        result = dict(network=name, n=graph.n, m=graph.m, modcut=modcut(graph), spectral=dict(Q=q, seconds=seconds),
                      louvain=dict(Q_best=max(r[0] for r in runs), Q_mean=float(np.mean([r[0] for r in runs])),
                                   seconds_mean=float(np.mean([r[1] for r in runs]))))
        (ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
        r = result["modcut"]
        print(f"{name}: n={graph.n} m={graph.m} U={r['U']:.4f} spectral={q:.4f} louvain={result['louvain']['Q_best']:.4f} "
              f"modcut++={r['Q']:.4f} gap={r['gap']:.4f} time={r['seconds_total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
