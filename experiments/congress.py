"""EQ4: modularity of the voting networks of the United States Congress.

Usage:  python experiments/congress.py DATA_DIR
where DATA_DIR holds HSall_votes.csv and HSall_members.csv from https://voteview.com/data.
Nodes are the members of one chamber in one Congress. Voteview also lists the positions of the
President among the votes of a chamber; these records are removed first. The weight of an edge is the share of
common roll calls on which the two members voted alike.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modcut.core import Graph, Relaxation, round_solution, verified_bound  # noqa: E402

FIRST, LAST = 80, 118


def agreement_network(votes):
    """Drop roll calls with a minority below 2.5% and members with fewer than 25 votes."""
    table = votes.pivot_table(index="icpsr", columns="rollnumber", values="x", aggfunc="first").fillna(0)
    X = table.values.astype(np.float64)
    yes, no = (X > 0).sum(0), (X < 0).sum(0)
    X = X[:, np.minimum(yes, no) >= 0.025 * np.maximum(yes + no, 1)]
    keep = (X != 0).sum(1) >= 25
    X = X[keep]
    cast = (X != 0).astype(float)
    shared = cast @ cast.T
    A = np.where(shared > 0, (X @ X.T + shared) / 2 / np.maximum(shared, 1), 0)
    np.fill_diagonal(A, 0)
    return Graph(sp.csr_matrix(A)), table.index[keep]


def solve(graph):
    """Relaxation with a dense eigenvalue solver and a verified upper bound."""
    relaxation = Relaxation(graph, min(graph.n, 32))
    W, r = graph.A.toarray() / graph.vol - np.outer(graph.p, graph.p), 1 / np.sqrt(graph.p)
    for _ in range(40):
        relaxation.run(50)
        value, beta = relaxation.dual()
        excess = np.linalg.eigvalsh((W / 2) * np.outer(r, r) - np.diag(beta))[-1]
        if excess < 1e-6:
            break
    q, labels, _ = round_solution(relaxation, best=True)
    return q, verified_bound(graph, value, beta, value + max(excess, 0)), labels


def main():
    data = pathlib.Path(sys.argv[1])
    votes = pd.read_csv(data / "HSall_votes.csv", usecols=["congress", "chamber", "rollnumber", "icpsr", "cast_code"])
    members = pd.read_csv(data / "HSall_members.csv", usecols=["congress", "chamber", "icpsr", "party_code"])
    votes = votes[votes.congress.between(FIRST, LAST)]
    votes["x"] = np.where(votes.cast_code.between(1, 3), 1, np.where(votes.cast_code.between(4, 6), -1, 0))
    results = []
    for (congress, chamber), group in votes[votes.x != 0].groupby(["congress", "chamber"]):
        rows = members[(members.congress == congress) & (members.chamber == chamber)].drop_duplicates("icpsr")
        graph, ids = agreement_network(group[group.icpsr.isin(rows.icpsr)])
        q, bound, labels = solve(graph)
        party = rows.set_index("icpsr").party_code.reindex(ids).to_numpy()
        largest = pd.Series(party).value_counts().index[:2]
        s = np.where(party == largest[0], 1, -1).astype(np.int8)
        same = (labels == s)[np.isin(party, largest)].mean()
        results.append(dict(congress=int(congress), chamber=str(chamber), n=graph.n, Q=q, U=float(bound),
                            Q_party=graph.modularity(s), agreement_with_party=float(max(same, 1 - same))))
    (ROOT / "results" / "congress.json").write_text(json.dumps(results, indent=1) + "\n")
    gaps = np.array([r["U"] - r["Q"] for r in results])
    print(f"{len(results)} networks, largest gap {gaps.max():.5f}, gap below 1e-4 on {(gaps < 1e-4).sum()}")


if __name__ == "__main__":
    main()
