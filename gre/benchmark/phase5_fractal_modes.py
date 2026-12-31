"""Phase-5 runner: CTQW spectral modes on fractal graphs.

Preregistered question
----------------------
Do the long-time (Cesaro) CTQW return/localisation statistics of the
corrected Sierpinski IFS graphs and of the acyclic Vicsek fractal tree differ
from degree-matched random graphs, and does the decay exponent of the
spectral observable ``I(G)`` order the families as their spectral dimension
``d_s`` predicts?

Primary operator
----------------
The Hermitian normalised Laplacian

    L_norm = I - D^{-1/2} A D^{-1/2},

of size ``N x N`` (CT-Lnorm).  For a Hamiltonian ``H`` the Cesaro limit of
the CTQW transition probability is

    p_bar(v | x) = sum_k <v|Pi_k|x><x|Pi_k|v>
                 = sum_k (Pi_k o Pi_k)[v, x],

with ``Pi_k`` the projector on the eigenspace of ``H`` for eigenvalue
``lambda_k`` (eigenspaces are grouped with a tolerance) and ``o`` the
entrywise (Hadamard) product.  The scalar observable is

    I(G) = (1 / N) * ||p_bar||_F^2,

the same definition used by the earlier CTQW runners.

Degeneracy breaking
-------------------
Pure ``L_norm`` is invariant under a large symmetry group, so its spectrum is
highly degenerate.  Eigenspace projectors are therefore ambiguous unless the
degeneracies are lifted by an infinitesimal perturbation

    H(eps) = L_norm + eps * diag(eta_v),    eta_v ~ U[-1, 1].

The smallest gap between *distinct* eigenvalues of ``L_norm`` (grouped with
tolerance ``1e-10``) is ``Delta_min(G)``.  For every positive ``eps`` the
eigenspace grouping tolerance is lowered to ``1e-12`` and the actual
splitting inside each originally degenerate cluster is required to exceed
``1e-12``.  The primary perturbation is ``eps = 1e-7`` and every graph
(fractal, square grid and each null) must satisfy ``eps < 0.01 * Delta_min``
for the primary verdict to be eligible; larger ``eps`` values are reported
but never enter the primary verdict.

Families
--------
* Vicsek tree ``f = 3`` (acyclic): ``N = 4**g`` for ``g = 2, 3, 4``
  (``N = 16, 64, 256``; ``N = 4`` is deliberately excluded).  Spectral
  dimension ``d_s = 2 ln 4 / ln 12 ~ 1.116``.
* Sierpinski IFS gasket: levels ``L2-L5`` (``N = 15, 42, 123, 366``),
  ``d_s ~ 1.365``.
* Open square lattice: ``4x4, 8x8, 16x16`` (``N = 16, 64, 256``),
  ``d_s = 2``.

Null controls
-------------
* Vicsek (a tree with ``|E| = N - 1``): exactly 30 degree-matched random
  trees, sampled exactly and uniformly *without rejection* through the
  Pruefer bijection (a uniformly random permutation of the multiset in which
  vertex ``i`` appears ``d_i - 1`` times, decoded to a labelled tree).
* Sierpinski: 30 simple connected degree-matched graphs from the
  configuration model / Maslov-Sneppen with deterministic connection retries.

Metrics
-------
Intra-family contrasts use ``R = I(N_max) / I(N_min)`` with an exact
one-sided empirical p-value, and Benjamini-Hochberg FDR over exactly the two
primary tests at ``eps = 1e-7``:

1. Sierpinski IFS versus configuration-model nulls.
2. Vicsek tree versus Pruefer tree nulls.

Between-family comparisons always use the exponent ``alpha`` of the fit
``ln I = alpha ln N + c`` (with ``alpha <= 0``; a less negative ``alpha``
means slower decay), never a raw ratio ``R``.

Diagnostic blocks
-----------------
* Block A (CT-Lcomb): ``L = D - A`` at ``eps = 1e-7`` on the same families
  and nulls, to expose the sensitivity of the result to degree-1 leaves.
* Block B (finite-time ``T_5%``): exact closed-form time average of
  ``|exp(-i t H)_{v x}|^2``,

      (1/T) int_0^T |exp(-i t H)_{v x}|^2 dt
          = sum_{j,k} c_j c_k
            (exp(-i (lambda_j - lambda_k) T) - 1) / (-i (lambda_j - lambda_k) T),

  with ``c_j = <v|phi_j><phi_j|x>``.  ``T_5%`` is the first time after which
  the exact time-averaged column stays within 5 % total variation of its
  Cesaro limit; its scaling against ``1 / Delta_min`` is checked.  Block B
  is independent of the primary verdict.

Usage::

    python -m gre.benchmark.phase5_fractal_modes

The complete machine-readable result is written to
``out/phase5_fractal_modes.json``.
"""

from __future__ import annotations

import heapq
import json
import math
import platform
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import gre
from gre.core.graph import GraphModel
from gre.fractals.registry import FractalRegistry

OUT_DIR = Path(__file__).resolve().parents[2] / "out"
OUTPUT_NAME = "phase5_fractal_modes.json"

SEED = 42
TOL_GROUP = 1e-10
TOL_SPLIT = 1e-12
DELTA_MARGIN = 0.01
FDR_THRESHOLD = 0.05

EPSILONS: Tuple[float, ...] = (0.0, 1e-8, 1e-7, 1e-6)
PRIMARY_EPS = 1e-7
K_ETA = 5
ETA_SEEDS: Tuple[int, ...] = tuple(SEED + k for k in range(K_ETA))
M_NULLS = 30

VICSEK_LEVELS: Tuple[int, ...] = (2, 3, 4)
SIERPINSKI_LEVELS: Tuple[int, ...] = (2, 3, 4, 5)
GRID_SIDES: Tuple[int, ...] = (4, 8, 16)

VICSEK_F = 3
VICSEK_SPECTRAL_DIMENSION = 2.0 * math.log(4.0) / math.log(12.0)
SIERPINSKI_SPECTRAL_DIMENSION = 2.0 * math.log(3.0) / math.log(5.0)
GRID_SPECTRAL_DIMENSION = 2.0

T5_THRESHOLD = 0.05
T5_POINTS = 200
T5_SOURCE_VERTEX = 0
T5_TMAX_FACTOR = 1000.0

FAMILY_ORDER = ("vicsek", "sierpinski", "square_grid")
PRIMARY_TESTS = (
    ("sierpinski", "sierpinski_vs_configuration_model"),
    ("vicsek", "vicsek_vs_prufer_trees"),
)

VERDICT_STATES = (
    "inconclusive",
    "symmetry_artifact",
    "supported_fractal_modes",
    "exact_symmetry_peak",
)

# Spectral dimensions reported alongside the families (not fitted).
SPECTRAL_DIMENSIONS = {
    "vicsek": VICSEK_SPECTRAL_DIMENSION,
    "sierpinski": SIERPINSKI_SPECTRAL_DIMENSION,
    "square_grid": GRID_SPECTRAL_DIMENSION,
}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _graph_from_edges(edges: Iterable[Tuple[int, int]], n: int) -> GraphModel:
    adjacency = np.zeros((n, n), dtype=float)
    for u, v in edges:
        if u == v:
            raise ValueError("self-loops are not allowed")
        if adjacency[u, v] > 0:
            raise ValueError("multi-edges are not allowed")
        adjacency[u, v] = adjacency[v, u] = 1.0
    return GraphModel(adjacency=adjacency, laplacian=None, eigenpairs={})


def _vicsek_subdivide_and_saturate(
    edges: Sequence[Tuple[int, int]], n: int, f: int
) -> Tuple[List[Tuple[int, int]], int]:
    """One generation of the Vicsek ``V_f`` edge operation.

    Every old edge ``u-v`` is replaced by the path ``u-p-q-v`` with two new
    degree-2 vertices, and every old vertex receives ``f - deg(v)`` new
    pendant leaves so that it becomes ``f``-saturated.  The result is a tree
    with ``N -> (f + 1) * N`` vertices.
    """
    adjacency = [set() for _ in range(n)]
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)

    new_edges: List[Tuple[int, int]] = []
    nxt = n
    for u, v in edges:
        p, q = nxt, nxt + 1
        nxt += 2
        new_edges.extend(((u, p), (p, q), (q, v)))

    for v in range(n):
        missing = f - len(adjacency[v])
        if missing < 0:
            raise ValueError("Vicsek operation requires max degree <= f")
        for _ in range(missing):
            new_edges.append((v, nxt))
            nxt += 1
    return new_edges, nxt


def vicsek_tree(level: int, f: int = VICSEK_F) -> GraphModel:
    """Acyclic generalized Vicsek fractal ``V_{f, level}``.

    ``V_{f,1}`` is the star ``K_{1,f}`` and each further generation applies
    the Vicsek edge operation, so ``N = (f + 1) ** level``, ``|E| = N - 1``
    and the diameter is ``3 ** level - 1``.  Level 1 (``N = 4`` for
    ``f = 3``) is intentionally not part of the Phase-5 ladder.
    """
    if not isinstance(level, int) or level < 1:
        raise ValueError("Vicsek level must be a positive integer")
    if f < 2:
        raise ValueError("Vicsek coordination number must be at least 2")

    n = f + 1
    edges: List[Tuple[int, int]] = [(0, i) for i in range(1, f + 1)]
    for _ in range(2, level + 1):
        edges, n = _vicsek_subdivide_and_saturate(edges, n, f)
    return _graph_from_edges(edges, n)


def sierpinski_graph(level: int) -> GraphModel:
    """Corrected Sierpinski IFS gasket graph at ``level``."""
    geometry = FractalRegistry.create("sierpinski", level=level, route="ifs")
    return GraphModel.from_geometry(geometry)


def square_grid(side: int) -> GraphModel:
    """Open ``side x side`` square lattice with periodic-free boundaries."""
    if not isinstance(side, int) or side < 2:
        raise ValueError("grid side must be an integer >= 2")
    n = side * side
    edges: List[Tuple[int, int]] = []
    for row in range(side):
        for col in range(side):
            node = row * side + col
            if row + 1 < side:
                edges.append((node, node + side))
            if col + 1 < side:
                edges.append((node, node + 1))
    return _graph_from_edges(edges, n)


def degree_sequence(graph: GraphModel) -> List[int]:
    """Sorted integer degree sequence."""
    return sorted(int(round(d)) for d in graph.degree)


def _is_connected(adjacency: np.ndarray) -> bool:
    n = adjacency.shape[0]
    if n == 0:
        return False
    seen = np.zeros(n, dtype=bool)
    stack = [0]
    seen[0] = True
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adjacency[u] > 0):
            if not seen[v]:
                seen[v] = True
                stack.append(int(v))
    return bool(seen.all())


def graph_diameter(graph: GraphModel) -> int:
    """Unweighted diameter by BFS from every vertex."""
    adjacency = graph.adjacency
    n = adjacency.shape[0]
    diameter = 0
    for source in range(n):
        distance = np.full(n, -1, dtype=int)
        distance[source] = 0
        queue = [source]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in np.flatnonzero(adjacency[u] > 0):
                if distance[v] < 0:
                    distance[v] = distance[u] + 1
                    queue.append(int(v))
        if np.any(distance < 0):
            raise ValueError("graph is disconnected")
        diameter = max(diameter, int(distance.max()))
    return diameter


# ---------------------------------------------------------------------------
# Null models
# ---------------------------------------------------------------------------

def pruefer_sequence(degrees: Sequence[int], seed: int) -> np.ndarray:
    """Uniform random Pruefer sequence with the requested degree multiset.

    A labelled tree on ``n`` vertices with degrees ``d_i`` corresponds
    bijectively to a Pruefer sequence in which ``i`` appears exactly
    ``d_i - 1`` times.  A uniformly random permutation of that multiset
    therefore samples a degree-matched labelled tree exactly and uniformly,
    without rejection.
    """
    degree = np.asarray(degrees, dtype=int)
    if degree.ndim != 1 or degree.size == 0:
        raise ValueError("degrees must be a non-empty vector")
    if np.any(degree < 1):
        raise ValueError("every tree vertex needs degree >= 1")
    n = degree.size
    if int(degree.sum()) != 2 * (n - 1):
        raise ValueError("a tree degree sequence must sum to 2(n - 1)")

    multiset = np.repeat(np.arange(n, dtype=int), degree - 1)
    if multiset.size != n - 2:
        raise ValueError("Pruefer multiset must have length n - 2")
    rng = np.random.default_rng(int(seed))
    return rng.permutation(multiset)


def pruefer_tree(degrees: Sequence[int], seed: int) -> GraphModel:
    """Degree-matched random tree decoded from a random Pruefer sequence."""
    sequence = pruefer_sequence(degrees, seed)
    degree = np.asarray(degrees, dtype=int)
    n = degree.size

    remaining = np.ones(n, dtype=int)
    for value in sequence:
        remaining[int(value)] += 1

    leaves = [int(i) for i in range(n) if remaining[i] == 1]
    heapq.heapify(leaves)
    edges: List[Tuple[int, int]] = []
    for value in sequence:
        leaf = heapq.heappop(leaves)
        other = int(value)
        edges.append((leaf, other))
        remaining[leaf] -= 1
        remaining[other] -= 1
        if remaining[other] == 1:
            heapq.heappush(leaves, other)
    u = heapq.heappop(leaves)
    v = heapq.heappop(leaves)
    edges.append((u, v))

    if len(edges) != n - 1:
        raise RuntimeError("Pruefer decoding did not produce a tree")
    return _graph_from_edges(edges, n)


def configuration_null(
    degrees: Sequence[int],
    seed: int,
    max_attempts: int = 200000,
) -> Tuple[GraphModel, int]:
    """Simple connected configuration-model graph with the given degrees.

    Random stub pairings are retried deterministically until the graph is
    simple and connected.  This is the Maslov-Sneppen style control used for
    the Sierpinski family; it is never used for the acyclic Vicsek family.
    """
    degree = np.asarray(degrees, dtype=int)
    n = degree.size
    if np.any(degree < 0):
        raise ValueError("negative degree")
    if int(degree.sum()) % 2:
        raise ValueError("degree sum must be even")
    stubs = np.repeat(np.arange(n), degree)
    for attempt in range(max_attempts):
        rng = np.random.default_rng([int(seed), int(attempt)])
        paired = stubs[rng.permutation(stubs.size)].reshape(-1, 2)
        adjacency = np.zeros((n, n), dtype=float)
        simple = True
        for u, v in paired:
            if u == v or adjacency[u, v] > 0:
                simple = False
                break
            adjacency[u, v] = adjacency[v, u] = 1.0
        if not simple or not _is_connected(adjacency):
            continue
        graph = GraphModel(adjacency=adjacency, laplacian=None, eigenpairs={})
        if degree_sequence(graph) != sorted(int(d) for d in degree):
            raise RuntimeError("configuration model changed the degree sequence")
        return graph, attempt + 1
    raise RuntimeError(
        f"no simple connected graph for seed {seed} after {max_attempts} attempts"
    )


# ---------------------------------------------------------------------------
# Laplacians and spectral helpers
# ---------------------------------------------------------------------------

def normalized_laplacian(graph: GraphModel) -> np.ndarray:
    """``L_norm = I - D^{-1/2} A D^{-1/2}`` (Hermitian, ``N x N``)."""
    adjacency = np.asarray(graph.adjacency, dtype=float)
    degree = np.asarray(graph.degree, dtype=float)
    if np.any(degree <= 0):
        raise ValueError("normalized Laplacian needs positive degrees")
    inv_sqrt = 1.0 / np.sqrt(degree)
    return np.eye(adjacency.shape[0]) - (inv_sqrt[:, None] * adjacency) * inv_sqrt[None, :]


def combinatorial_laplacian(graph: GraphModel) -> np.ndarray:
    """``L = D - A`` (CT-Lcomb, diagnostic only)."""
    adjacency = np.asarray(graph.adjacency, dtype=float)
    degree = np.asarray(graph.degree, dtype=float)
    return np.diag(degree) - adjacency


def _group_slices(values: np.ndarray, tol: float) -> List[slice]:
    """Slices of consecutive entries of an ascending array within ``tol``."""
    values = np.asarray(values, dtype=float)
    groups: List[slice] = []
    start = 0
    for k in range(1, len(values) + 1):
        if k == len(values) or values[k] - values[start] > tol:
            groups.append(slice(start, k))
            start = k
    return groups


def _group_representatives(values: np.ndarray, groups: Sequence[slice]) -> np.ndarray:
    return np.asarray([float(np.mean(values[g])) for g in groups], dtype=float)


def delta_min(
    eigenvalues: np.ndarray,
    tol: float = TOL_GROUP,
) -> float:
    """Smallest gap between distinct eigenvalues, grouped at ``tol``.

    Repeated eigenvalues (an internal gap ``<= tol``) define one level; the
    returned value is the smallest gap between consecutive *distinct* levels.
    """
    values = np.sort(np.asarray(eigenvalues, dtype=float))
    if values.size < 2:
        return float("inf")
    groups = _group_slices(values, tol)
    representatives = _group_representatives(values, groups)
    if representatives.size < 2:
        return float("inf")
    return float(np.min(np.diff(representatives)))


def _sorted_eigh(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    symmetric = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    order = np.argsort(eigenvalues)
    return eigenvalues[order], eigenvectors[:, order]


def cesaro_pbar(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tol: float = TOL_GROUP,
) -> np.ndarray:
    """Cesaro-limit CTQW transition matrix ``p_bar[v, x]``.

    ``p_bar = sum_k P_k o P_k`` (entrywise square) with ``P_k`` the spectral
    projector of the ``k``-th eigenspace (eigenvalues grouped at ``tol``).

    Legacy estimator: retained only for the preregistered Phase-5 record.
    The public metric since 0.6.0 is
    :func:`gre.metrics.time_window.metric_I_time_window`, which uses no
    eigenvalue grouping.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvectors = np.asarray(eigenvectors, dtype=float)
    n = eigenvalues.size
    groups = _group_slices(eigenvalues, tol)
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    if len(groups) == n:
        # Every eigenvalue is resolved: p_bar = (V * V) @ (V * V)^T.
        squared = eigenvectors * eigenvectors
        return squared @ squared.T
    pbar = np.zeros((n, n), dtype=float)
    for group in groups:
        basis = eigenvectors[:, group]
        projector = basis @ basis.T
        pbar += projector * projector
    return pbar


def metric_I_from_eigh(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tol: float = TOL_GROUP,
) -> Tuple[float, np.ndarray]:
    """Return ``(I, p_bar)`` with ``I = ||p_bar||_F^2 / N``."""
    pbar = cesaro_pbar(eigenvalues, eigenvectors, tol=tol)
    n = pbar.shape[0]
    return float(np.sum(pbar * pbar) / n), pbar


def metric_I(hamiltonian: np.ndarray, tol: float = TOL_GROUP) -> float:
    """Convenience wrapper computing ``I`` from a dense Hamiltonian."""
    eigenvalues, eigenvectors = _sorted_eigh(hamiltonian)
    value, _ = metric_I_from_eigh(eigenvalues, eigenvectors, tol=tol)
    return value


def eta_vector(n: int, seed: int) -> np.ndarray:
    """Deterministic ``eta_v ~ U[-1, 1]`` vector of length ``n``."""
    return np.random.default_rng(int(seed)).uniform(-1.0, 1.0, size=int(n))


def within_cluster_min_gap(
    unperturbed_sorted: np.ndarray,
    groups: Sequence[slice],
    perturbed_sorted: np.ndarray,
) -> float:
    """Smallest gap *inside* an originally degenerate cluster.

    The unperturbed spectrum is separated into clusters at ``TOL_GROUP``; a
    cluster of size one needs no splitting.  For a cluster of size ``m > 1``
    the ``m`` perturbed eigenvalues are contiguous at the same sorted indices
    (valid because ``eps << Delta_min``), and the smallest adjacent gap
    inside that block is returned.  ``inf`` means no degeneracy had to be
    split.
    """
    worst = float("inf")
    for group in groups:
        if group.stop - group.start > 1:
            block = perturbed_sorted[group]
            worst = min(worst, float(np.min(np.diff(block))))
    return worst


def evaluate_hamiltonian(
    hamiltonian: np.ndarray,
    epsilons: Sequence[float],
    eta_seeds: Sequence[int],
    group_tol: float = TOL_GROUP,
    split_tol: float = TOL_SPLIT,
) -> dict:
    """Spectral observable for every ``eps`` on a fixed base Hamiltonian.

    For ``eps = 0`` the metric uses the ``group_tol`` eigenspace grouping.
    For ``eps > 0`` the metric uses the lowered ``split_tol`` grouping and is
    averaged over the same ``K = len(eta_seeds)`` perturbation seeds.
    """
    eigenvalues, eigenvectors = _sorted_eigh(hamiltonian)
    n = eigenvalues.size
    groups = _group_slices(eigenvalues, group_tol)
    minimum_gap = delta_min(eigenvalues, tol=group_tol)
    result = {
        "n": int(n),
        "delta_min": float(minimum_gap),
        "n_eigengroups": int(len(groups)),
        "n_degenerate_groups": int(
            sum(1 for g in groups if g.stop - g.start > 1)
        ),
        "metrics": {},
    }

    for eps in epsilons:
        eps = float(eps)
        if eps < 0:
            raise ValueError("eps must be non-negative")
        key = _eps_key(eps)
        if eps == 0.0:
            value, _ = metric_I_from_eigh(
                eigenvalues, eigenvectors, tol=group_tol
            )
            result["metrics"][key] = {
                "I": float(value),
                "I_values": [float(value)],
                "I_std": 0.0,
                "eps_over_delta_min": None,
                "margin_ok": None,
                "min_split_gap": None,
                "splitting_ok": None,
            }
            continue

        values: List[float] = []
        split_gaps: List[float] = []
        for seed in eta_seeds:
            perturbation = eps * np.diag(eta_vector(n, seed))
            perturbed = hamiltonian + perturbation
            values_p, vectors_p = _sorted_eigh(perturbed)
            value, _ = metric_I_from_eigh(
                values_p, vectors_p, tol=split_tol
            )
            values.append(float(value))
            split_gaps.append(
                within_cluster_min_gap(eigenvalues, groups, values_p)
            )

        minimum_split = float(min(split_gaps)) if split_gaps else float("inf")
        margin_ok = bool(eps < DELTA_MARGIN * minimum_gap) if minimum_gap > 0 else True
        result["metrics"][key] = {
            "I": float(np.mean(values)),
            "I_values": [float(v) for v in values],
            "I_std": float(np.std(values)),
            "eps_over_delta_min": (
                float(eps / minimum_gap) if minimum_gap > 0 else None
            ),
            "margin_ok": margin_ok,
            "min_split_gap": minimum_split,
            "splitting_ok": bool(minimum_split > split_tol),
            "split_gaps": [float(g) for g in split_gaps],
        }
    return result


def _eps_key(eps: float) -> str:
    return f"{float(eps):g}"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def empirical_p_value(null_values: Sequence[float], observed: float) -> float:
    """One-sided exact empirical p-value with the observation included."""
    values = np.asarray(null_values, dtype=float)
    count = int(np.sum(values >= observed))
    return float((1 + count) / (values.size + 1))


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted p-values (q-values)."""
    p_values = np.asarray(p_values, dtype=float)
    m = p_values.size
    if m == 0:
        return []
    order = np.argsort(p_values)
    q_values = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m, 0, -1):
        index = int(order[rank - 1])
        running = min(running, p_values[index] * m / rank)
        q_values[index] = min(1.0, max(0.0, running))
    return [float(value) for value in q_values]


def fit_log_power(
    sizes: Sequence[int],
    values: Sequence[float],
) -> dict:
    """Least-squares fit ``ln I = alpha ln N + c``."""
    n = np.asarray(sizes, dtype=float)
    y = np.asarray(values, dtype=float)
    if n.size < 2:
        return {
            "alpha": None,
            "intercept": None,
            "r2": None,
            "sizes": [int(v) for v in sizes],
            "I": [float(v) for v in values],
        }
    x = np.log(n)
    log_y = np.log(y)
    alpha, intercept = np.polyfit(x, log_y, 1)
    fitted = alpha * x + intercept
    ss_res = float(np.sum((log_y - fitted) ** 2))
    ss_tot = float(np.sum((log_y - log_y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "alpha": float(alpha),
        "intercept": float(intercept),
        "r2": float(r2),
        "sizes": [int(v) for v in sizes],
        "I": [float(v) for v in values],
    }


def _family_series(entries: Dict[str, dict], eps_key: str) -> Tuple[List[int], List[float]]:
    ordered = sorted(entries.values(), key=lambda entry: entry["n"])
    sizes = [int(entry["n"]) for entry in ordered]
    values = [float(entry["metrics"][eps_key]["I"]) for entry in ordered]
    return sizes, values


def _ratio(values: Sequence[float]) -> float:
    low = float(values[0])
    high = float(values[-1])
    if low == 0.0:
        raise ZeroDivisionError("lowest-size I vanished")
    return high / low


# ---------------------------------------------------------------------------
# Block B: exact finite-time convergence
# ---------------------------------------------------------------------------

def time_averaged_column(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    time: float,
    source: int = T5_SOURCE_VERTEX,
) -> np.ndarray:
    """Exact ``(1/T) int_0^T |exp(-i t H)_{v, x}|^2 dt`` for all ``v``.

    Uses the closed form

        (exp(-i (lambda_j - lambda_k) T) - 1) / (-i (lambda_j - lambda_k) T)

    and the limit ``1`` when ``lambda_j == lambda_k``.  The returned column
    sums to one and converges to ``p_bar[:, source]`` as ``T -> inf``.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvectors = np.asarray(eigenvectors, dtype=float)
    n = eigenvalues.size
    source_row = eigenvectors[int(source), :]

    differences = eigenvalues[:, None] - eigenvalues[None, :]
    exponent = -1j * differences * float(time)
    factor = np.empty_like(exponent)
    small = np.abs(exponent) < 1e-8
    factor[~small] = np.expm1(exponent[~small]) / exponent[~small]
    factor[small] = 1.0

    weights = (source_row[:, None] * source_row[None, :]) * factor
    intermediate = weights @ eigenvectors.T
    column = np.real(np.sum(eigenvectors * intermediate.T, axis=1))

    if n > 0 and abs(float(column.sum()) - 1.0) > 1e-6:
        raise RuntimeError("time-averaged column is not normalised")
    return column


def t5_percent(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    pbar: np.ndarray,
    delta: float,
    source: int = T5_SOURCE_VERTEX,
    threshold: float = T5_THRESHOLD,
    n_points: int = T5_POINTS,
    tmax_factor: float = T5_TMAX_FACTOR,
) -> dict:
    """First time after which the exact time-averaged column is stable."""
    target = pbar[:, int(source)]
    if delta <= 0 or not np.isfinite(delta):
        t_max = 1.0
    else:
        t_max = float(tmax_factor / delta)
    t_min = min(1e-2, t_max)
    if t_max <= t_min:
        times = np.asarray([t_max])
    else:
        times = np.logspace(np.log10(t_min), np.log10(t_max), int(n_points))

    tv_values: List[float] = []
    for time_value in times:
        column = time_averaged_column(
            eigenvalues, eigenvectors, float(time_value), source=source
        )
        tv_values.append(0.5 * float(np.sum(np.abs(column - target))))
    tv = np.asarray(tv_values, dtype=float)

    within = tv <= threshold
    bad = np.flatnonzero(~within)
    if bad.size == 0:
        t5 = float(times[0])
        attained = True
    elif int(bad[-1]) + 1 < times.size:
        t5 = float(times[int(bad[-1]) + 1])
        attained = True
    else:
        t5 = None
        attained = False

    return {
        "source_vertex": int(source),
        "threshold": float(threshold),
        "n_time_points": int(times.size),
        "t_min": float(times[0]),
        "t_max": float(times[-1]),
        "T5": t5,
        "T5_times_delta_min": (float(t5 * delta) if t5 is not None else None),
        "attained": bool(attained),
        "tv_at_tmax": float(tv[-1]),
        "tv_min": float(tv.min()),
        "delta_min": float(delta),
    }


def classify_phase5(
    gate_violations: Sequence[dict],
    sierpinski_p: float,
    sierpinski_q: float,
    vicsek_q: float,
    alpha_order_ok: bool,
) -> Tuple[str, str]:
    """Strictly disjoint Phase-5 verdict, evaluated in the preregistered order.

    The returned ``(verdict, reason)`` pair is one of

    * ``("inconclusive", "gate_violation")`` -- some graph violates
      ``eps < 0.01 * Delta_min`` or its real splitting is ``<= 1e-12``.
    * ``("symmetry_artifact", ...)`` -- Sierpinski loses significance against
      its null (``p >= 0.05``).
    * ``("supported_fractal_modes", ...)`` -- both primary BH-FDR tests pass
      and ``alpha_Vicsek > alpha_Sierpinski > alpha_square_grid <= 0``.
    * ``("exact_symmetry_peak", ...)`` -- Sierpinski passes ``p < 0.05`` but
      Vicsek fails its BH test or the monotone alpha order fails; the peak is
      attributed to the exact symmetry of the clean spectrum.
    """
    if gate_violations:
        return "inconclusive", "gate_violation"
    if sierpinski_p >= FDR_THRESHOLD:
        return "symmetry_artifact", "sierpinski_not_significant_vs_null"
    both_primary = (
        sierpinski_q < FDR_THRESHOLD and vicsek_q < FDR_THRESHOLD
    )
    if both_primary and alpha_order_ok:
        return (
            "supported_fractal_modes",
            "both_primary_significant_and_alpha_order",
        )
    if sierpinski_p < FDR_THRESHOLD:
        return "exact_symmetry_peak", "vicsek_or_alpha_order_failed"
    return "inconclusive", "unreachable"  # pragma: no cover


def _scaling_fit(pairs: Sequence[Tuple[float, Optional[float]]]) -> dict:
    usable = [(float(d), float(t)) for d, t in pairs if t is not None and d > 0]
    if len(usable) < 2:
        return {"n": len(usable), "slope": None, "intercept": None, "r2": None}
    x = np.log([1.0 / d for d, _ in usable])
    y = np.log([t for _, t in usable])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    pearson = float(np.corrcoef(x, y)[0, 1]) if x.size > 1 else None
    return {
        "n": len(usable),
        "x": "ln(1/delta_min)",
        "y": "ln(T5)",
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "pearson": pearson,
        "points": [
            {"delta_min": d, "T5": t, "T5_times_delta_min": t * d}
            for d, t in usable
        ],
    }


# ---------------------------------------------------------------------------
# Experiment assembly
# ---------------------------------------------------------------------------

def _build_family_graphs(
    vicsek_levels: Sequence[int],
    sierpinski_levels: Sequence[int],
    grid_sides: Sequence[int],
) -> Dict[str, Dict[str, GraphModel]]:
    families: Dict[str, Dict[str, GraphModel]] = {
        "vicsek": {},
        "sierpinski": {},
        "square_grid": {},
    }
    for level in vicsek_levels:
        families["vicsek"][str(int(level))] = vicsek_tree(int(level))
    for level in sierpinski_levels:
        families["sierpinski"][str(int(level))] = sierpinski_graph(int(level))
    for side in grid_sides:
        families["square_grid"][str(int(side))] = square_grid(int(side))
    return families


def _build_null_graphs(
    family_graphs: Dict[str, Dict[str, GraphModel]],
    n_nulls: int,
    seed: int,
) -> Tuple[Dict[str, Dict[str, List[GraphModel]]], Dict[str, Dict[str, List[int]]]]:
    """Build the 30 degree-matched nulls for Vicsek and Sierpinski."""
    nulls: Dict[str, Dict[str, List[GraphModel]]] = {
        "vicsek": {},
        "sierpinski": {},
    }
    null_seeds: Dict[str, Dict[str, List[int]]] = {
        "vicsek": {},
        "sierpinski": {},
    }

    for level, reference in family_graphs["vicsek"].items():
        degrees = degree_sequence(reference)
        seeds: List[int] = []
        graphs: List[GraphModel] = []
        for index in range(n_nulls):
            null_seed = int(seed) + 1000 * int(level) + index
            graph = pruefer_tree(degrees, null_seed)
            if not _is_connected(graph.adjacency):
                raise RuntimeError("Pruefer null is disconnected")
            if degree_sequence(graph) != degrees:
                raise RuntimeError("Pruefer null changed the degree sequence")
            seeds.append(null_seed)
            graphs.append(graph)
        nulls["vicsek"][level] = graphs
        null_seeds["vicsek"][level] = seeds

    for level, reference in family_graphs["sierpinski"].items():
        degrees = degree_sequence(reference)
        seeds = []
        graphs = []
        for index in range(n_nulls):
            null_seed = int(seed) + 1000 * int(level) + index
            graph, _ = configuration_null(degrees, null_seed)
            seeds.append(null_seed)
            graphs.append(graph)
        nulls["sierpinski"][level] = graphs
        null_seeds["sierpinski"][level] = seeds

    return nulls, null_seeds


def run_phase5(
    vicsek_levels: Sequence[int] = VICSEK_LEVELS,
    sierpinski_levels: Sequence[int] = SIERPINSKI_LEVELS,
    grid_sides: Sequence[int] = GRID_SIDES,
    n_nulls: int = M_NULLS,
    epsilons: Sequence[float] = EPSILONS,
    eta_seeds: Sequence[int] = ETA_SEEDS,
    seed: int = SEED,
    block_b: bool = True,
    t5_points: int = T5_POINTS,
) -> dict:
    """Run the complete preregistered Phase-5 experiment."""
    started = time.time()
    epsilons = tuple(float(eps) for eps in epsilons)
    eta_seeds = tuple(int(s) for s in eta_seeds)
    primary_key = _eps_key(PRIMARY_EPS)
    if primary_key not in {_eps_key(eps) for eps in epsilons}:
        raise ValueError("the primary epsilon 1e-7 must be in epsilons")

    family_graphs = _build_family_graphs(
        vicsek_levels, sierpinski_levels, grid_sides
    )
    nulls, null_seeds = _build_null_graphs(family_graphs, n_nulls, seed)

    # -- Main family graphs -------------------------------------------------
    families: Dict[str, Dict[str, dict]] = {name: {} for name in FAMILY_ORDER}
    for name in FAMILY_ORDER:
        for level, graph in family_graphs[name].items():
            entry = evaluate_hamiltonian(
                normalized_laplacian(graph), epsilons, eta_seeds
            )
            entry.update(
                {
                    "level": level,
                    "n": int(graph.adjacency.shape[0]),
                    "edges": int(round(graph.adjacency.sum() / 2.0)),
                    "degree_sequence": degree_sequence(graph),
                    "diameter": graph_diameter(graph),
                }
            )
            if block_b:
                eigenvalues, eigenvectors = _sorted_eigh(
                    normalized_laplacian(graph)
                )
                pbar = cesaro_pbar(eigenvalues, eigenvectors, tol=TOL_GROUP)
                entry["finite_time"] = t5_percent(
                    eigenvalues,
                    eigenvectors,
                    pbar,
                    entry["delta_min"],
                    n_points=t5_points,
                )
            families[name][level] = entry

    # -- Null graphs --------------------------------------------------------
    null_entries: Dict[str, Dict[str, List[dict]]] = {
        "vicsek": {},
        "sierpinski": {},
    }
    for name in ("vicsek", "sierpinski"):
        for level, graphs in nulls[name].items():
            entries: List[dict] = []
            for index, graph in enumerate(graphs):
                entry = evaluate_hamiltonian(
                    normalized_laplacian(graph), epsilons, eta_seeds
                )
                entry.update(
                    {
                        "level": level,
                        "n": int(graph.adjacency.shape[0]),
                        "index": int(index),
                        "seed": int(null_seeds[name][level][index]),
                        "degree_sequence": degree_sequence(graph),
                    }
                )
                entries.append(entry)
            null_entries[name][level] = entries

    # -- Family summaries and intra-family tests ---------------------------
    summaries: Dict[str, Dict[str, dict]] = {}
    for name in FAMILY_ORDER:
        summaries[name] = {}
        for eps in epsilons:
            key = _eps_key(eps)
            sizes, values = _family_series(families[name], key)
            fit = fit_log_power(sizes, values)
            entry = {
                "epsilon": float(eps),
                "sizes": sizes,
                "I": values,
                "R": _ratio(values),
                "fit": fit,
                "null": None,
            }
            if name in null_entries:
                null_series: Dict[str, List[float]] = {}
                for level in families[name]:
                    null_series[level] = [
                        float(item["metrics"][key]["I"])
                        for item in null_entries[name][level]
                    ]
                levels = sorted(null_series, key=lambda lv: families[name][lv]["n"])
                low_level, high_level = levels[0], levels[-1]
                null_ratios = [
                    null_series[high_level][i] / null_series[low_level][i]
                    for i in range(n_nulls)
                ]
                observed = entry["R"]
                null_alphas = []
                for i in range(n_nulls):
                    alpha_i = fit_log_power(
                        sizes,
                        [null_series[level][i] for level in levels],
                    )["alpha"]
                    if alpha_i is not None:
                        null_alphas.append(float(alpha_i))
                entry["null"] = {
                    "generator": (
                        "pruefer_tree" if name == "vicsek"
                        else "configuration_model"
                    ),
                    "n": int(n_nulls),
                    "R_values": [float(v) for v in null_ratios],
                    "R_mean": float(np.mean(null_ratios)),
                    "R_median": float(np.median(null_ratios)),
                    "p_value": empirical_p_value(null_ratios, observed),
                    "alpha_values": null_alphas,
                    "alpha_mean": (
                        float(np.mean(null_alphas)) if null_alphas else None
                    ),
                    "low_level": low_level,
                    "high_level": high_level,
                }
            summaries[name][key] = entry

    # BH-FDR over the two primary contrasts at every epsilon.  Only the
    # primary epsilon enters the verdict; the other rows are descriptive.
    for eps in epsilons:
        key = _eps_key(eps)
        p_values_eps = [
            float(summaries[family][key]["null"]["p_value"])
            for family, _ in PRIMARY_TESTS
        ]
        q_values_eps = benjamini_hochberg(p_values_eps)
        for (family, _), q_value in zip(PRIMARY_TESTS, q_values_eps):
            summaries[family][key]["null"]["q_bh"] = float(q_value)
            summaries[family][key]["null"]["significant_bh"] = bool(
                q_value < FDR_THRESHOLD
            )

    # -- Primary tests and BH-FDR ------------------------------------------
    primary_tests: Dict[str, dict] = {}
    primary_p_values: List[float] = []
    for family, label in PRIMARY_TESTS:
        summary = summaries[family][primary_key]
        p_value = float(summary["null"]["p_value"])
        primary_p_values.append(p_value)
        primary_tests[label] = {
            "family": family,
            "null_generator": summary["null"]["generator"],
            "epsilon": float(PRIMARY_EPS),
            "R": float(summary["R"]),
            "R_null_mean": float(summary["null"]["R_mean"]),
            "R_null_median": float(summary["null"]["R_median"]),
            "p_value": p_value,
            "n_null": int(summary["null"]["n"]),
            "alpha": float(summary["fit"]["alpha"]),
            "alpha_null_mean": summary["null"]["alpha_mean"],
        }
    q_values = benjamini_hochberg(primary_p_values)
    for (family, label), q_value in zip(PRIMARY_TESTS, q_values):
        primary_tests[label]["q_bh"] = float(q_value)
        primary_tests[label]["significant_bh"] = bool(q_value < FDR_THRESHOLD)
        primary_tests[label]["significant_raw"] = bool(
            primary_tests[label]["p_value"] < FDR_THRESHOLD
        )

    # -- Alpha ordering -----------------------------------------------------
    alphas = {
        name: summaries[name][primary_key]["fit"]["alpha"] for name in FAMILY_ORDER
    }
    alpha_order_ok = bool(
        alphas["vicsek"] is not None
        and alphas["sierpinski"] is not None
        and alphas["square_grid"] is not None
        and alphas["vicsek"] <= 0.0
        and alphas["sierpinski"] <= 0.0
        and alphas["square_grid"] <= 0.0
        and alphas["vicsek"] > alphas["sierpinski"] > alphas["square_grid"]
    )

    # -- Gate: eps < 0.01 Delta_min and real splitting at primary eps ------
    gate_violations: List[dict] = []

    def check_gate(
        label: str,
        family: str,
        level: str,
        entry: dict,
    ) -> None:
        metric = entry["metrics"][primary_key]
        if metric["margin_ok"] is False:
            gate_violations.append(
                {
                    "kind": "delta_min_margin",
                    "graph": label,
                    "family": family,
                    "level": level,
                    "n": int(entry["n"]),
                    "delta_min": float(entry["delta_min"]),
                    "eps_over_delta_min": metric["eps_over_delta_min"],
                }
            )
        if metric["splitting_ok"] is False:
            gate_violations.append(
                {
                    "kind": "splitting",
                    "graph": label,
                    "family": family,
                    "level": level,
                    "n": int(entry["n"]),
                    "min_split_gap": metric["min_split_gap"],
                }
            )

    for name in FAMILY_ORDER:
        for level, entry in families[name].items():
            check_gate(
                f"{name}:{level}", name, level, entry
            )
    for name in ("vicsek", "sierpinski"):
        for level, entries in null_entries[name].items():
            for entry in entries:
                check_gate(
                    f"{name}_null:{level}:{entry['index']}",
                    name,
                    level,
                    entry,
                )

    # -- Verdict (ordered, strictly disjoint states) -----------------------
    sierpinski_significant = bool(
        primary_tests["sierpinski_vs_configuration_model"]["p_value"]
        < FDR_THRESHOLD
    )
    vicsek_bh_significant = bool(
        primary_tests["vicsek_vs_prufer_trees"]["significant_bh"]
    )
    sierpinski_bh_significant = bool(
        primary_tests["sierpinski_vs_configuration_model"]["significant_bh"]
    )
    both_primary_significant = bool(
        sierpinski_bh_significant and vicsek_bh_significant
    )

    verdict, verdict_reason = classify_phase5(
        gate_violations,
        primary_tests["sierpinski_vs_configuration_model"]["p_value"],
        primary_tests["sierpinski_vs_configuration_model"]["q_bh"],
        primary_tests["vicsek_vs_prufer_trees"]["q_bh"],
        alpha_order_ok,
    )

    # -- Block A: CT-Lcomb diagnostic at the primary epsilon ---------------
    block_a: Dict[str, dict] = {}
    block_a_families: Dict[str, Dict[str, List[dict]]] = {
        "vicsek": {},
        "sierpinski": {},
    }
    for name in FAMILY_ORDER:
        series: Dict[str, float] = {}
        for level, graph in family_graphs[name].items():
            entry = evaluate_hamiltonian(
                combinatorial_laplacian(graph),
                (PRIMARY_EPS,),
                eta_seeds,
            )
            series[level] = float(entry["metrics"][primary_key]["I"])
        sizes = [families[name][lv]["n"] for lv in sorted(series, key=lambda lv: families[name][lv]["n"])]
        values = [series[lv] for lv in sorted(series, key=lambda lv: families[name][lv]["n"])]
        fit = fit_log_power(sizes, values)
        entry = {
            "sizes": sizes,
            "I": values,
            "R": _ratio(values),
            "fit": fit,
            "null": None,
        }
        if name in block_a_families:
            for level, graph in family_graphs[name].items():
                graphs = nulls[name][level]
                block_a_families[name][level] = [
                    evaluate_hamiltonian(
                        combinatorial_laplacian(null_graph),
                        (PRIMARY_EPS,),
                        eta_seeds,
                    )
                    for null_graph in graphs
                ]
            levels = sorted(series, key=lambda lv: families[name][lv]["n"])
            low_level, high_level = levels[0], levels[-1]
            null_ratios = []
            for i in range(n_nulls):
                low_i = block_a_families[name][low_level][i]["metrics"][primary_key]["I"]
                high_i = block_a_families[name][high_level][i]["metrics"][primary_key]["I"]
                null_ratios.append(float(high_i / low_i))
            null_alphas = []
            for i in range(n_nulls):
                alpha_i = fit_log_power(
                    sizes,
                    [
                        block_a_families[name][level][i]["metrics"][primary_key]["I"]
                        for level in levels
                    ],
                )["alpha"]
                if alpha_i is not None:
                    null_alphas.append(float(alpha_i))
            entry["null"] = {
                "generator": (
                    "pruefer_tree" if name == "vicsek"
                    else "configuration_model"
                ),
                "n": int(n_nulls),
                "R_values": null_ratios,
                "R_mean": float(np.mean(null_ratios)),
                "p_value": empirical_p_value(null_ratios, entry["R"]),
                "alpha_values": null_alphas,
                "alpha_mean": (
                    float(np.mean(null_alphas)) if null_alphas else None
                ),
            }
        block_a[name] = entry

    # Block A significance ordering (diagnostic, not a verdict input).
    block_a_p = [
        block_a[name]["null"]["p_value"]
        for name in ("sierpinski", "vicsek")
    ]
    block_a_q = benjamini_hochberg(block_a_p)
    for name, q_value in zip(("sierpinski", "vicsek"), block_a_q):
        block_a[name]["null"]["q_bh"] = float(q_value)
        block_a[name]["null"]["significant_bh"] = bool(
            q_value < FDR_THRESHOLD
        )
    block_a_alpha = {
        name: block_a[name]["fit"]["alpha"] for name in FAMILY_ORDER
    }
    block_a_alpha_order_ok = bool(
        all(value is not None and value <= 0.0 for value in block_a_alpha.values())
        and block_a_alpha["vicsek"] > block_a_alpha["sierpinski"]
        > block_a_alpha["square_grid"]
    )

    # -- Block B: finite-time convergence scaling --------------------------
    block_b_payload: dict = {
        "operator": "ctqw_lnorm",
        "epsilon": 0.0,
        "source_vertex": int(T5_SOURCE_VERTEX),
        "threshold": float(T5_THRESHOLD),
        "graphs": [],
    }
    scaling_pairs: List[Tuple[float, Optional[float]]] = []
    per_family_pairs: Dict[str, List[Tuple[float, Optional[float]]]] = {
        name: [] for name in FAMILY_ORDER
    }
    if block_b:
        for name in FAMILY_ORDER:
            for level, entry in families[name].items():
                finite = entry.get("finite_time")
                if finite is None:
                    continue
                block_b_payload["graphs"].append(
                    {
                        "family": name,
                        "level": level,
                        "n": int(entry["n"]),
                        "delta_min": float(entry["delta_min"]),
                        "T5": finite["T5"],
                        "T5_times_delta_min": finite["T5_times_delta_min"],
                        "tv_at_tmax": finite["tv_at_tmax"],
                        "attained": finite["attained"],
                        "t_max": finite["t_max"],
                    }
                )
                pair = (float(entry["delta_min"]), finite["T5"])
                scaling_pairs.append(pair)
                per_family_pairs[name].append(pair)
        block_b_payload["scaling_fit"] = _scaling_fit(scaling_pairs)
        block_b_payload["per_family_scaling_fit"] = {
            name: _scaling_fit(pairs) for name, pairs in per_family_pairs.items()
        }
        overall_fit = block_b_payload["scaling_fit"]
        if (
            overall_fit["slope"] is None
            or overall_fit["r2"] is None
            or overall_fit["r2"] < 0.5
        ):
            scaling_class = "inconclusive"
        elif abs(overall_fit["slope"] - 1.0) <= 0.35:
            scaling_class = "inverse_delta_min"
        elif overall_fit["slope"] < 0.65:
            scaling_class = "sublinear_in_delta_min"
        else:
            scaling_class = "superlinear_in_delta_min"
        block_b_payload["observed_scaling"] = scaling_class
        block_b_payload["conclusion"] = scaling_class

    elapsed = time.time() - started
    payload = {
        "schema_version": "5.0",
        "phase": 5,
        "name": "fractal_spectral_modes_ctqw",
        "target_release": "0.5.0",
        "seed": int(seed),
        "execution": "classical_simulation",
        "hardware_device": "none",
        "gre_version": gre.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": round(elapsed, 2),
        "config": {
            "primary_operator": "ctqw_lnorm",
            "diagnostic_operator": "ctqw_lcomb",
            "epsilons": [float(eps) for eps in epsilons],
            "primary_epsilon": float(PRIMARY_EPS),
            "k_eta": int(len(eta_seeds)),
            "eta_seeds": [int(s) for s in eta_seeds],
            "n_nulls": int(n_nulls),
            "tol_group": float(TOL_GROUP),
            "tol_split": float(TOL_SPLIT),
            "delta_margin": float(DELTA_MARGIN),
            "fdr_threshold": float(FDR_THRESHOLD),
            "vicsek_levels": [int(v) for v in vicsek_levels],
            "sierpinski_levels": [int(v) for v in sierpinski_levels],
            "grid_sides": [int(v) for v in grid_sides],
            "spectral_dimensions": dict(SPECTRAL_DIMENSIONS),
            "t5_threshold": float(T5_THRESHOLD),
            "t5_source_vertex": int(T5_SOURCE_VERTEX),
            "t5_points": int(t5_points),
        },
        "families": families,
        "nulls": null_entries,
        "null_seeds": null_seeds,
        "summaries": summaries,
        "primary_tests": {
            "epsilon": float(PRIMARY_EPS),
            "m": len(PRIMARY_TESTS),
            "tests": primary_tests,
            "p_values": primary_p_values,
            "q_values": [float(q) for q in q_values],
        },
        "alpha_ordering": {
            "epsilon": float(PRIMARY_EPS),
            "alpha": alphas,
            "order_ok": alpha_order_ok,
            "criterion": "alpha_vicsek > alpha_sierpinski > alpha_square_grid <= 0",
        },
        "gate": {
            "epsilon": float(PRIMARY_EPS),
            "rule": "eps < 0.01 * Delta_min and min_split_gap > 1e-12",
            "passed": not gate_violations,
            "violations": gate_violations,
        },
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "verdict_components": {
            "gate_passed": not gate_violations,
            "sierpinski_significant_raw": sierpinski_significant,
            "sierpinski_significant_bh": sierpinski_bh_significant,
            "vicsek_significant_bh": vicsek_bh_significant,
            "both_primary_significant_bh": both_primary_significant,
            "alpha_order_ok": alpha_order_ok,
        },
        "block_a_ctqw_lcomb": {
            "operator": "ctqw_lcomb",
            "epsilon": float(PRIMARY_EPS),
            "families": block_a,
            "alpha": block_a_alpha,
            "alpha_order_ok": block_a_alpha_order_ok,
            "sensitivity": {
                "vicsek_R_lnorm": float(summaries["vicsek"][primary_key]["R"]),
                "vicsek_R_lcomb": float(block_a["vicsek"]["R"]),
                "vicsek_alpha_lnorm": float(
                    summaries["vicsek"][primary_key]["fit"]["alpha"]
                ),
                "vicsek_alpha_lcomb": float(block_a["vicsek"]["fit"]["alpha"]),
                "sierpinski_R_lnorm": float(
                    summaries["sierpinski"][primary_key]["R"]
                ),
                "sierpinski_R_lcomb": float(block_a["sierpinski"]["R"]),
            },
        },
        "block_b_finite_time": block_b_payload,
    }
    return payload


# ---------------------------------------------------------------------------
# JSON serialisation and CLI
# ---------------------------------------------------------------------------

def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_phase5()
    path = OUT_DIR / OUTPUT_NAME
    path.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )

    print(f"verdict: {payload['verdict']} ({payload['verdict_reason']})")
    print(f"gate passed: {not payload['gate']['violations']}")
    for label, entry in payload["primary_tests"]["tests"].items():
        print(
            f"{label}: R={entry['R']:.6g} "
            f"(null mean {entry['R_null_mean']:.6g}), "
            f"p={entry['p_value']:.4g}, q={entry['q_bh']:.4g}"
        )
    print(
        "alpha: "
        + ", ".join(
            f"{name}={payload['alpha_ordering']['alpha'][name]:.6g}"
            for name in FAMILY_ORDER
        )
    )
    block_b = payload["block_b_finite_time"]
    fit = block_b.get("scaling_fit", {})
    print(
        "block B T5 scaling: "
        f"slope={fit.get('slope')}, r2={fit.get('r2')}, "
        f"conclusion={block_b.get('conclusion')}"
    )
    print(f"wrote {path}")
    return payload


if __name__ == "__main__":
    main()
