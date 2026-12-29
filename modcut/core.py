"""ModCut++ for large networks: relaxation, upper bound and rounding."""
import ctypes
import gzip
import math
import pathlib
import subprocess
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from scipy.linalg import eigvalsh_tridiagonal, get_lapack_funcs

TAU = 109 / 400
UNIT = 2.0**-53  # unit roundoff of double precision
HERE = pathlib.Path(__file__).resolve().parent


def _load_kernels():
    source, library = HERE / "kernels.c", HERE / "kernels.so"
    if not library.exists() or library.stat().st_mtime < source.stat().st_mtime:
        flags = ["-O3", "-march=native", "-ffast-math", "-shared", "-fPIC"]
        subprocess.run(["cc", *flags, "-o", str(library), str(source), "-lm"], check=True)
    lib = ctypes.CDLL(str(library))
    for name in ("dual", "refine", "candidate", "modularity"):
        getattr(lib, name).restype = ctypes.c_double
    return lib


_lib = _load_kernels()
_int, _double = ctypes.c_int64, ctypes.c_double


def _ptr(array):
    return None if array is None else array.ctypes.data_as(ctypes.c_void_p)


class Graph:
    """Undirected graph given by a symmetric sparse adjacency matrix without self-loops."""

    def __init__(self, adjacency):
        a = adjacency.tocsr()
        a.sort_indices()
        self.A = a.astype(np.float64)
        self.n, self.m = a.shape[0], a.nnz // 2
        self.indptr, self.indices = a.indptr.astype(np.int64), a.indices.astype(np.int32)
        self.weight = None if np.all(a.data == 1) else a.data.astype(np.float32)
        if self.weight is not None:
            self.A.data = self.weight.astype(np.float64)
        self.deg = np.asarray(self.A.sum(1)).ravel()
        self.vol = self.deg.sum()
        self.p = self.deg / self.vol

    def _args(self):
        return (_int(self.n), _ptr(self.indptr), _ptr(self.indices), _ptr(self.weight), _ptr(self.deg), _double(self.vol))

    def modularity(self, s):
        return _lib.modularity(*self._args(), _ptr(s))

    def refine(self, s, best=False):
        """Improve the labels s in place by single-node moves and return the modularity."""
        return _lib.refine(*self._args(), _ptr(s), ctypes.c_int(best))


def from_edges(edges):
    """Largest connected component of the simple undirected graph with the given edges."""
    _, edges = np.unique(edges, return_inverse=True)
    edges = edges.reshape(-1, 2)
    edges = edges[edges[:, 0] != edges[:, 1]]
    n = edges.max() + 1
    a = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (n, n)).tocsr()
    a = a + a.T
    a.data[:] = 1
    _, label = csgraph.connected_components(a, False)
    keep = np.flatnonzero(label == np.bincount(label).argmax())
    return Graph(a[keep][:, keep])


def load_snap(path):
    """Read an edge list in SNAP format, optionally gzipped."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return from_edges(np.loadtxt(handle, dtype=np.int64, comments="#"))


class Relaxation:
    """Low-rank coordinate ascent for the semidefinite relaxation (step 1)."""

    def __init__(self, graph, rank, seed=0):
        self.graph, self.rank = graph, rank
        self.rng = np.random.default_rng(seed)
        F = self.rng.normal(size=(graph.n, rank)).astype(np.float32)
        self.F = np.ascontiguousarray(F / np.linalg.norm(F, axis=1)[:, None])
        self.mean = (graph.p @ self.F).astype(np.float64)
        self.order = self.rng.permutation(graph.n).astype(np.int32)
        self.sweeps, self.seconds = 0, 0.0

    def run(self, sweeps):
        start = time.time()
        for _ in range(sweeps):
            _lib.sweep(*self.graph._args(), _int(self.rank), _ptr(self.F), _ptr(self.mean), _ptr(self.order))
        self.seconds += time.time() - start
        self.sweeps += sweeps

    def dual(self):
        """Return S(X) and the dual variables beta_i / p_i."""
        beta = np.zeros(self.graph.n)
        value = _lib.dual(*self.graph._args(), _int(self.rank), _ptr(self.F), _ptr(self.mean), _ptr(beta))
        return value, beta


def lanczos_max(matvec, n, steps, rng):
    """Largest Ritz value after the given number of Lanczos steps from a random start."""
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    u, b, diagonal, off = np.zeros(n), 0.0, [], []
    for _ in range(steps):
        w = matvec(v) - b * u
        a = w @ v
        w -= a * v
        b = np.linalg.norm(w)
        diagonal.append(a)
        off.append(b)
        if b < 1e-14:
            break
        u, v = v, w / b
    last = len(diagonal) - 1
    return eigvalsh_tridiagonal(np.array(diagonal), np.array(off[:-1]), select="i", select_range=(last, last))[0]


def relative_error(n, steps, failure):
    """Relative error eps of the largest Ritz value that is exceeded with probability at most
    failure. It solves 2 sqrt(2n/pi) sqrt((1-eps)/eps) exp(-2 (steps-1) sqrt(eps)) = failure
    (Appendix E) by bisection, since the left side decreases from infinity to 0 on (0, 1)."""
    lo, hi = 0.0, 1.0
    while True:
        eps = (lo + hi) / 2
        if eps in (lo, hi):
            return hi
        log = math.log(2 * math.sqrt(2 * n / math.pi) / failure) + 0.5 * math.log((1 - eps) / eps)
        if log > 2 * (steps - 1) * math.sqrt(eps):
            lo = eps
        else:
            hi = eps


def upper_bound(graph, value, beta, steps, rng, failure=1e-6):
    """Degree-weighted dual bound (Appendix E).

    Returns (estimate, bound). The estimate uses the Ritz value itself and only serves as a
    stopping test. The bound adds the allowance for the Lanczos error and is a valid upper
    bound with probability at least 1 - failure. This statement is about exact arithmetic; the
    returned value also contains rounding_allowance, but the effect of rounding on the Lanczos
    process itself is not analysed. See verified_bound for a bound without these caveats."""
    root = np.sqrt(graph.p)
    scale = sp.diags(1 / np.sqrt(graph.deg))
    normalised = (scale @ graph.A @ scale).tocsr()
    shift = 1.0 + beta.max()  # makes the matrix positive semidefinite

    def matvec(x):
        return 0.5 * (normalised @ x) - 0.5 * root * (root @ x) - beta * x + shift * x

    ritz = lanczos_max(matvec, graph.n, steps, rng)
    eps = relative_error(graph.n, steps, failure)
    bound = value + max(ritz / (1 - eps) - shift, 0) if eps < 1 else math.inf
    return value + max(ritz - shift, 0), bound + rounding_allowance(graph, beta)


def rounding_allowance(graph, beta):
    """Bound on the rounding errors in sum_i beta_i and in the entries of the scaled matrix."""
    return 4 * (graph.n + 20) * UNIT * (2 + float(np.abs(beta) @ graph.p))


def verified_bound(graph, value, beta, estimate):
    """Upper bound on the modularity of every two-way partition, verified in double precision.

    For every beta and every t >= 0, S(X) <= sum_i beta_i + t holds for all feasible X as soon as
    H = t I - P^(-1/2) (W/2 - Diag(beta)) P^(-1/2) is positive semidefinite (Appendix E). This is
    verified by a Cholesky factorisation: by Rump (BIT Numerical Mathematics 46, 2006), H is
    positive semidefinite if the factorisation of H - c I runs to completion in floating-point
    arithmetic, where c is a multiple of n * UNIT * trace(H) that covers all rounding errors.
    The value estimate - value is the first guess for t, which is increased until this succeeds."""
    n, root = graph.n, np.sqrt(graph.p)
    potrf = get_lapack_funcs("potrf", dtype=np.float64)
    t, slack = max(estimate - value, 0.0), 1e-9
    while True:
        H = np.outer(root, 0.5 * root).T
        coo = graph.A.tocoo()
        H[coo.row, coo.col] -= 0.5 * coo.data / graph.vol / (root[coo.row] * root[coo.col])
        diagonal = H.diagonal() + beta + t + slack
        c = 4 * (n + 2) * UNIT * float(np.abs(diagonal).sum())
        H = np.asfortranarray(H)
        H[np.arange(n), np.arange(n)] = diagonal - c
        if diagonal.min() > c and potrf(H, lower=1, overwrite_a=1, clean=0)[1] == 0:
            return value + t + slack + rounding_allowance(graph, beta)
        slack *= 2


def single_candidate(relaxation, clipped, seed, tau=TAU):
    """One candidate from its own seed: modularity after step 2, step 3 and step 4."""
    graph, s = relaxation.graph, np.zeros(relaxation.graph.n, np.int8)
    values = []
    for align in (0, 1):
        _lib.set_seed(ctypes.c_uint64(seed))
        values.append(_lib.candidate(*graph._args(), _int(relaxation.rank), _ptr(relaxation.F), ctypes.c_int(clipped), _double(tau), ctypes.c_int(align), _ptr(s)))
    return values[0], values[1], graph.refine(s, best=True)


def round_solution(relaxation, candidates=32, tau=TAU, seed=1, best=False):
    """Steps 2-4: half hyperplane and half clipped candidates, leaf alignment and node moves.

    Returns the best modularity, its labels, and a list of (rule, modularity) per candidate."""
    graph = relaxation.graph
    _lib.set_seed(ctypes.c_uint64(seed))
    top, labels, values = -1.0, None, []
    for c in range(candidates):
        s = np.zeros(graph.n, np.int8)
        clipped = c >= candidates // 2
        _lib.candidate(*graph._args(), _int(relaxation.rank), _ptr(relaxation.F), ctypes.c_int(clipped), _double(tau), ctypes.c_int(1), _ptr(s))
        q = graph.refine(s, best)
        values.append(("clipped" if clipped else "hyperplane", q))
        if q > top:
            top, labels = q, s
    return top, labels, values
