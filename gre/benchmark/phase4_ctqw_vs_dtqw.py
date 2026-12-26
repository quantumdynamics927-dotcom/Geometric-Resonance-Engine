"""Phase-4 runner: CTQW versus DTQW on Sierpinski IFS graphs.

The preregistered question is whether the continuous-time walk (CTQW) and
the coined discrete-time walk (DTQW) localise more strongly on the corrected
Sierpinski IFS graphs than on degree-matched random graphs and on a cycle of
the same size.

For a Hamiltonian ``H`` (CTQW) the long-time Cesaro limit of the transition
probability is

    p_bar_CT(v | x) = sum_k |<v| Pi_k |x>|^2,

where ``Pi_k`` projects onto the eigenspace of ``H`` with eigenvalue
``lambda_k``.  For the DTQW on the exact ``2|E|`` arc register we use the
uniform incoherent initial coin state ``rho_0(x) = M_x / deg(x)`` and the
long-time limit

    p_bar_DT(v | x) = (1 / deg(x)) sum_j Tr(M_x Q_j M_v Q_j),

with ``Q_j`` the spectral projector of the walk unitary ``U = S C`` for the
eigenphase cluster ``j``.

Usage::

    python -m gre.benchmark.phase4_ctqw_vs_dtqw

The complete machine-readable result is written to
``out/phase4_ctqw_vs_dtqw.json``.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg

import gre
from gre.core.graph import GraphModel
from gre.fractals.registry import FractalRegistry
from gre.simulation.arc_walk import _coin_block, build_arc_operator

OUT_DIR = Path(__file__).resolve().parents[2] / "out"
OUTPUT_NAME = "phase4_ctqw_vs_dtqw.json"

SEED = 42
TOL = 1e-10
TOL_STABILITY = (1e-9, 1e-11)
M_CONFIGS = 30
N_BOOTSTRAP = 10000
LEVELS = (2, 3, 4, 5)
RATIO_LEVELS = (2, 5)
CONVERGENCE_LEVELS = (2, 3, 4, 5)
CONVERGENCE_TOLERANCE = 0.02
N_WINDOW_SAMPLES = 401
CYCLE_MARGIN = 1.5
FDR_THRESHOLD = 0.05

PRIMARY_MODELS = ("ctqw_lnorm", "dtqw_hadamard")
MODEL_KEYS = (
    "ctqw_lnorm",
    "ctqw_lcomb",
    "dtqw_hadamard",
    "dtqw_grover",
)


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------

def sierpinski_graph(level: int) -> GraphModel:
    """Corrected Sierpinski IFS gasket graph at ``level``."""
    geometry = FractalRegistry.create("sierpinski", level=level, route="ifs")
    return GraphModel.from_geometry(geometry)


def cycle_graph(n: int) -> GraphModel:
    """Simple cycle ``C_n``."""
    if n < 3:
        raise ValueError("a cycle needs at least three vertices")
    adj = np.zeros((n, n), dtype=float)
    for i in range(n):
        j = (i + 1) % n
        adj[i, j] = adj[j, i] = 1.0
    return GraphModel(adjacency=adj, laplacian=None, eigenpairs={})


def degree_sequence(graph: GraphModel) -> List[int]:
    """Sorted integer degree sequence."""
    return sorted(int(round(d)) for d in graph.degree)


def _is_connected(adj: np.ndarray) -> bool:
    n = adj.shape[0]
    if n == 0:
        return False
    seen = np.zeros(n, dtype=bool)
    stack = [0]
    seen[0] = True
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u] > 0):
            if not seen[v]:
                seen[v] = True
                stack.append(int(v))
    return bool(seen.all())


def graph_diameter(graph: GraphModel) -> int:
    """Unweighted graph diameter (BFS from every vertex)."""
    adj = graph.adjacency
    n = adj.shape[0]
    diameter = 0
    for source in range(n):
        dist = np.full(n, -1, dtype=int)
        dist[source] = 0
        queue = [source]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in np.flatnonzero(adj[u] > 0):
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    queue.append(int(v))
        if np.any(dist < 0):
            raise ValueError("graph is disconnected")
        diameter = max(diameter, int(dist.max()))
    return diameter


def configuration_null(
    degrees: Sequence[int],
    seed: int,
    max_attempts: int = 200000,
) -> Tuple[GraphModel, int]:
    """Simple connected graph with exactly the degree multiset ``degrees``.

    The pairing uses the configuration model.  A deterministic retry with
    seed ``[seed, attempt]`` is used whenever a loop, a multi-edge or a
    disconnected graph appears.  The returned graph is guaranteed simple,
    connected and with the requested degree multiset.
    """
    deg = np.asarray(degrees, dtype=int)
    n = deg.size
    if np.any(deg < 0):
        raise ValueError("negative degree")
    if deg.sum() % 2:
        raise ValueError("degree sum must be even")
    stubs = np.repeat(np.arange(n), deg)
    for attempt in range(max_attempts):
        rng = np.random.default_rng([int(seed), int(attempt)])
        paired = stubs[rng.permutation(stubs.size)].reshape(-1, 2)
        adj = np.zeros((n, n), dtype=float)
        simple = True
        for u, v in paired:
            if u == v or adj[u, v] > 0:
                simple = False
                break
            adj[u, v] = adj[v, u] = 1.0
        if not simple or not _is_connected(adj):
            continue
        graph = GraphModel(adjacency=adj, laplacian=None, eigenpairs={})
        if degree_sequence(graph) != sorted(int(d) for d in deg):
            raise RuntimeError("configuration model changed the degree sequence")
        return graph, attempt + 1
    raise RuntimeError(
        f"no simple connected graph found for seed {seed} "
        f"after {max_attempts} attempts"
    )


# ---------------------------------------------------------------------------
# Laplacians and spectral projectors
# ---------------------------------------------------------------------------

def normalized_laplacian(graph: GraphModel) -> np.ndarray:
    """``L_norm = I - D^{-1/2} A D^{-1/2}``."""
    adj = np.asarray(graph.adjacency, dtype=float)
    deg = np.asarray(graph.degree, dtype=float)
    if np.any(deg <= 0):
        raise ValueError("normalized Laplacian needs positive degrees")
    inv_sqrt = 1.0 / np.sqrt(deg)
    return np.eye(adj.shape[0]) - (inv_sqrt[:, None] * adj) * inv_sqrt[None, :]


def combinatorial_laplacian(graph: GraphModel) -> np.ndarray:
    """``L = D - A``."""
    adj = np.asarray(graph.adjacency, dtype=float)
    deg = np.asarray(graph.degree, dtype=float)
    return np.diag(deg) - adj


def _group_sorted(values: np.ndarray, tol: float) -> List[np.ndarray]:
    """Group ascending values that lie within ``tol`` of the group start."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ordered = values[order]
    groups: List[np.ndarray] = []
    start = 0
    for k in range(1, len(ordered) + 1):
        if k == len(ordered) or ordered[k] - ordered[start] > tol:
            groups.append(order[start:k])
            start = k
    return groups


def _group_phases(phases: np.ndarray, tol: float) -> List[np.ndarray]:
    """Group eigenphases on the circle ``[0, 2*pi)``."""
    phases = np.asarray(phases, dtype=float)
    order = np.argsort(phases)
    ordered = phases[order]
    groups: List[np.ndarray] = []
    start = 0
    for k in range(1, len(ordered) + 1):
        if k == len(ordered) or ordered[k] - ordered[start] > tol:
            groups.append(order[start:k])
            start = k
    if len(groups) > 1:
        wrapped_gap = ordered[0] + 2.0 * np.pi - ordered[-1]
        if wrapped_gap <= tol:
            groups[-1] = np.concatenate([groups[-1], groups[0]])
            groups.pop(0)
    return groups


def ctqw_cesaro_pbar(laplacian: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Cesaro-limit CTQW transition probability matrix ``p_bar[v, x]``."""
    matrix = np.asarray(laplacian, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    pbar = np.zeros_like(eigenvectors)
    for group in _group_sorted(eigenvalues, tol):
        basis = eigenvectors[:, group]
        projector = basis @ basis.T
        pbar += projector * projector
    return pbar


def _circular_mean(phases: np.ndarray) -> float:
    return float(np.angle(np.mean(np.exp(1j * np.asarray(phases)))))


def unitary_spectral_decomposition(
    unitary: np.ndarray,
    tol: float = TOL,
    exact: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[slice]]:
    """Orthonormal eigenbasis grouped by eigenphase clusters.

    Returns ``(Z, theta, slices)`` with ``U ~= Z diag(exp(i*theta)) Z^H``.
    With ``exact=True`` a complex Schur decomposition is used, so ``Z`` is
    unitary to machine precision.  Otherwise a general eigendecomposition is
    followed by QR orthonormalisation inside every degenerate cluster.
    """
    unitary = np.asarray(unitary)
    m = unitary.shape[0]
    if m == 0:
        return unitary, np.empty(0), []
    if exact:
        schur, vectors = scipy.linalg.schur(
            unitary, output="complex", check_finite=False
        )
        phases = np.angle(np.diag(schur))
        groups = _group_phases(phases, tol)
        eigenbasis = vectors
    else:
        eigenvalues, eigenvectors = np.linalg.eig(unitary)
        phases = np.angle(eigenvalues)
        groups = _group_phases(phases, tol)
        eigenbasis = eigenvectors

    z = np.empty((m, m), dtype=complex)
    theta = np.empty(m, dtype=float)
    slices: List[slice] = []
    position = 0
    for group in groups:
        columns = eigenbasis[:, group]
        if len(group) == 1:
            basis = columns / max(np.linalg.norm(columns), 1e-300)
        else:
            basis, _ = np.linalg.qr(columns)
        phase = _circular_mean(phases[group])
        size = len(group)
        z[:, position:position + size] = basis
        theta[position:position + size] = phase
        slices.append(slice(position, position + size))
        position += size
    return z, theta, slices


def _arc_coin_blocks(op) -> Dict[int, np.ndarray]:
    """Coin block per degree, matching :func:`build_arc_operator`."""
    degrees = sorted({int(d) for d in op.degree})
    return {degree: _coin_block(op.coin, degree, None) for degree in degrees}


def _apply_arc_unitary(
    op,
    matrix: np.ndarray,
    blocks: Optional[Dict[int, np.ndarray]] = None,
) -> np.ndarray:
    """Apply ``U = S C`` without forming a dense ``2|E|`` product.

    The coin is block-diagonal and the shift is a permutation, so one step
    costs ``O(2|E| * max(deg)^2)`` instead of a dense matrix multiplication.
    """
    if op.coin not in ("hadamard", "grover"):
        return np.asarray(op.U @ matrix)
    if blocks is None:
        blocks = _arc_coin_blocks(op)
    coined = np.empty_like(matrix)
    for node, arcs in enumerate(op.node_arcs):
        coined[arcs, :] = blocks[len(arcs)] @ matrix[arcs, :]
    shifted = np.empty_like(matrix)
    shifted[op.reverse, :] = coined
    return shifted


def _arc_second_moment(
    z: np.ndarray, slices: Sequence[slice]
) -> np.ndarray:
    """``S[a, b] = sum_j |Q_j[a, b]|^2`` for the spectral projectors."""
    m = z.shape[0]
    second = np.zeros((m, m), dtype=float)
    singletons: List[np.ndarray] = []
    for block in slices:
        size = block.stop - block.start
        if size == 1:
            singletons.append(np.abs(z[:, block.start]) ** 2)
        else:
            basis = z[:, block]
            projector = basis @ basis.conj().T
            second += np.abs(projector) ** 2
    if singletons:
        weights = np.column_stack(singletons)
        second += weights @ weights.T
    return second


def _aggregate_arc_matrix(matrix: np.ndarray, op) -> np.ndarray:
    """Vertex probabilities from an arc-space matrix.

    ``p[v, x] = (1 / deg(x)) sum_{a in out(v), b in out(x)} matrix[a, b]``.
    The aggregation only sums the ``2|E|`` outgoing arc columns/rows, so it
    never forms a dense ``N x 2|E|`` product.
    """
    columns = np.empty((op.dimension, op.n), dtype=float)
    for x, arcs in enumerate(op.node_arcs):
        columns[:, x] = matrix[:, arcs].sum(axis=1)
    raw = np.empty((op.n, op.n), dtype=float)
    for v, arcs in enumerate(op.node_arcs):
        raw[v, :] = columns[arcs, :].sum(axis=0)
    return raw / np.asarray(op.degree, dtype=float)[None, :]


def dtqw_cesaro_pbar(
    op,
    tol: float = TOL,
    exact: bool = False,
) -> Tuple[np.ndarray, dict]:
    """Cesaro-limit DTQW vertex probabilities for the uniform arc coin."""
    z, theta, slices = unitary_spectral_decomposition(
        op.U, tol=tol, exact=exact
    )
    second = _arc_second_moment(z, slices)
    pbar = _aggregate_arc_matrix(second, op)
    decomposition = {"z": z, "theta": theta, "slices": slices}
    return pbar, decomposition


def arc_initial_density(op, node: int) -> np.ndarray:
    """Uniform incoherent coin state ``M_x / deg(x)`` on the arc register."""
    density = np.zeros(op.dimension, dtype=float)
    arcs = op.node_arcs[node]
    if not arcs:
        raise ValueError("initial node has no outgoing arcs")
    density[np.asarray(arcs, dtype=int)] = 1.0 / len(arcs)
    return density


def observables(pbar: np.ndarray) -> Dict[str, float]:
    """Primary ``I(G)`` and secondary mean return probability."""
    values = np.asarray(pbar, dtype=float)
    n = values.shape[0]
    return {
        "I": float(np.sum(values * values) / n),
        "p_ret": float(np.mean(np.diag(values))),
        "p_min": float(values.min()),
        "p_max": float(values.max()),
        "uniform_I": float(1.0 / n),
    }


# ---------------------------------------------------------------------------
# Finite-time convergence
# ---------------------------------------------------------------------------

def _window_diagnostics(
    pbar: np.ndarray,
    samples,
    diameter: int,
) -> dict:
    """Summarise an iterable of finite-time probability matrices."""
    n = pbar.shape[0]
    I_cesaro = float(np.sum(pbar * pbar) / n)
    p_average = np.zeros_like(pbar)
    tv_samples: List[float] = []
    rel_I_samples: List[float] = []
    count = 0
    for p in samples:
        p_average += p
        count += 1
        tv_samples.append(
            0.5 * float(np.mean(np.sum(np.abs(p - pbar), axis=0)))
        )
        rel_I_samples.append(
            abs(float(np.sum(p * p) / n) - I_cesaro)
            / max(I_cesaro, 1e-300)
        )
    if count == 0:
        raise ValueError("empty convergence window")
    p_average /= count
    tv_average = 0.5 * float(
        np.mean(np.sum(np.abs(p_average - pbar), axis=0))
    )
    rel_I_average = abs(
        float(np.sum(p_average * p_average) / n) - I_cesaro
    ) / max(I_cesaro, 1e-300)
    return {
        "window": [2 * diameter, 10 * diameter],
        "n_samples": count,
        "tv_time_averaged": tv_average,
        "rel_I_time_averaged": rel_I_average,
        "tv_sample_mean": float(np.mean(tv_samples)),
        "tv_sample_max": float(np.max(tv_samples)),
        "rel_I_sample_mean": float(np.mean(rel_I_samples)),
        "rel_I_sample_max": float(np.max(rel_I_samples)),
        "passes": bool(tv_average < CONVERGENCE_TOLERANCE),
    }


def _ctqw_window_samples(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    times: np.ndarray,
):
    for time_value in times:
        propagator = (
            eigenvectors * np.exp(-1j * eigenvalues * time_value)
        ) @ eigenvectors.T
        yield np.abs(propagator) ** 2


def ctqw_window(
    laplacian: np.ndarray,
    pbar: np.ndarray,
    diameter: int,
    n_samples: int = N_WINDOW_SAMPLES,
) -> dict:
    """Dense-grid finite-time convergence of a CTQW to the Cesaro limit."""
    matrix = 0.5 * (np.asarray(laplacian) + np.asarray(laplacian).T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    t0, t1 = 2 * diameter, 10 * diameter
    times = np.linspace(t0, t1, n_samples)
    samples = _ctqw_window_samples(eigenvalues, eigenvectors, times)
    return _window_diagnostics(pbar, samples, diameter)


def _dtqw_window_samples(
    op,
    z: np.ndarray,
    theta: np.ndarray,
    diameter: int,
    n_samples: int,
    exact: bool,
):
    t0, t1 = 2 * diameter, 10 * diameter
    if exact:
        # Exact discrete window average over every integer time in
        # [2*diam, 10*diam].  The arc unitary is applied through its
        # block-coin/permutation structure, which is far cheaper than a
        # dense matrix product.
        m = z.shape[0]
        blocks = _arc_coin_blocks(op)
        propagator = np.eye(m, dtype=complex)
        for time_value in range(t1 + 1):
            if time_value > 0:
                propagator = _apply_arc_unitary(op, propagator, blocks)
            if time_value >= t0:
                yield _aggregate_arc_matrix(np.abs(propagator) ** 2, op)
        return
    times = np.unique(
        np.round(np.linspace(t0, t1, n_samples)).astype(int)
    )
    for time_value in times:
        propagator = (
            z * np.exp(1j * theta * time_value)
        ) @ z.conj().T
        yield _aggregate_arc_matrix(np.abs(propagator) ** 2, op)


def dtqw_window(
    op,
    pbar: np.ndarray,
    decomposition: dict,
    diameter: int,
    n_samples: int = N_WINDOW_SAMPLES,
    exact: bool = True,
) -> dict:
    """Finite-time convergence of a DTQW to the Cesaro limit."""
    samples = _dtqw_window_samples(
        op,
        decomposition["z"],
        decomposition["theta"],
        diameter,
        n_samples,
        exact,
    )
    return _window_diagnostics(pbar, samples, diameter)


# ---------------------------------------------------------------------------
# Per-graph analysis
# ---------------------------------------------------------------------------

def analyze_graph(
    graph: GraphModel,
    diameter: int,
    tol: float = TOL,
    convergence: bool = False,
    exact: bool = False,
) -> dict:
    """Compute both observables for all four models on one graph."""
    n = graph.adjacency.shape[0]
    n_edges = int(round(graph.adjacency.sum() / 2.0))
    result = {
        "n": n,
        "edges": n_edges,
        "degree_sequence": degree_sequence(graph),
        "diameter": int(diameter),
        "models": {},
    }

    laplacians = {
        "ctqw_lnorm": normalized_laplacian(graph),
        "ctqw_lcomb": combinatorial_laplacian(graph),
    }
    for key, laplacian in laplacians.items():
        pbar = ctqw_cesaro_pbar(laplacian, tol=tol)
        entry = observables(pbar)
        if convergence:
            entry["convergence"] = ctqw_window(
                laplacian, pbar, diameter
            )
        result["models"][key] = entry

    for coin, key in (("hadamard", "dtqw_hadamard"), ("grover", "dtqw_grover")):
        op = build_arc_operator(graph, coin=coin, dense=True)
        pbar, decomposition = dtqw_cesaro_pbar(
            op, tol=tol, exact=exact
        )
        entry = observables(pbar)
        entry["arc_dimension"] = op.dimension
        if convergence:
            entry["convergence"] = dtqw_window(
                op, pbar, decomposition, diameter
            )
        result["models"][key] = entry

    return result


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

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


def bootstrap_null_ci(
    null_values: Sequence[float],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    """Percentile bootstrap 95 % CI of the null mean and median."""
    values = np.asarray(null_values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    resampled = values[draws]
    means = resampled.mean(axis=1)
    medians = np.median(resampled, axis=1)
    mean_ci = np.percentile(means, [2.5, 97.5])
    median_ci = np.percentile(medians, [2.5, 97.5])
    return {
        "n_resamples": int(n_bootstrap),
        "seed": int(seed),
        "null_mean": float(values.mean()),
        "null_median": float(np.median(values)),
        "null_min": float(values.min()),
        "null_max": float(values.max()),
        "ci95_mean": [float(mean_ci[0]), float(mean_ci[1])],
        "ci95_median": [float(median_ci[0]), float(median_ci[1])],
    }


def empirical_p_value(null_values: Sequence[float], observed: float) -> float:
    """One-sided exact empirical p-value with the observed value included."""
    values = np.asarray(null_values, dtype=float)
    count = int(np.sum(values >= observed))
    return float((1 + count) / (values.size + 1))


def _ratio(high: float, low: float) -> float:
    return float(high / low)


def _alpha(ratio: float, n_high: int, n_low: int) -> float:
    return float(np.log(ratio) / np.log(n_high / n_low))


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------

def run_phase4(
    levels: Sequence[int] = LEVELS,
    ratio_levels: Sequence[int] = RATIO_LEVELS,
    n_configs: int = M_CONFIGS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
    tol: float = TOL,
    convergence_levels: Sequence[int] = CONVERGENCE_LEVELS,
    exact_levels: Sequence[int] = (5,),
    tol_check_levels: Sequence[int] = RATIO_LEVELS,
) -> dict:
    """Run the complete preregistered Phase-4 experiment."""
    started = time.time()
    levels = list(levels)
    ratio_low, ratio_high = int(ratio_levels[0]), int(ratio_levels[1])
    if ratio_low not in levels or ratio_high not in levels:
        raise ValueError("ratio levels must be present in levels")
    convergence_levels = set(int(level) for level in convergence_levels)
    exact_levels = set(int(level) for level in exact_levels)
    tol_check_levels = set(int(level) for level in tol_check_levels)

    graphs: Dict[str, dict] = {
        "sierpinski": {},
        "cycle": {},
        "configuration": {},
    }
    config_seeds: Dict[int, List[int]] = {}

    def add_graph(kind: str, level: int, name: str, graph: GraphModel,
                  convergence: bool = False, exact: bool = False,
                  extra: Optional[dict] = None) -> None:
        diameter = graph_diameter(graph)
        entry = analyze_graph(
            graph,
            diameter,
            tol=tol,
            convergence=convergence,
            exact=exact,
        )
        if extra:
            entry.update(extra)
        if name == "sierpinski":
            graphs[kind][str(level)] = entry
        elif name == "cycle":
            graphs[kind][str(level)] = entry
        else:
            graphs[kind].setdefault(str(level), []).append(entry)

    for level in levels:
        sierpinski = sierpinski_graph(level)
        add_graph(
            "sierpinski",
            level,
            "sierpinski",
            sierpinski,
            convergence=level in convergence_levels,
            exact=level in exact_levels,
        )

        cycle = cycle_graph(sierpinski.adjacency.shape[0])
        add_graph("cycle", level, "cycle", cycle)

        reference_degrees = degree_sequence(sierpinski)
        config_seeds[level] = []
        for index in range(n_configs):
            config_seed = seed + 1000 * level + index
            config_seeds[level].append(config_seed)
            null_graph, attempts = configuration_null(
                reference_degrees, config_seed
            )
            add_graph(
                "configuration",
                level,
                "configuration",
                null_graph,
                extra={
                    "config_index": index,
                    "config_seed": config_seed,
                    "attempts": attempts,
                },
            )

    # -- Primary ratio and null distribution --------------------------------
    n_low = graphs["sierpinski"][str(ratio_low)]["n"]
    n_high = graphs["sierpinski"][str(ratio_high)]["n"]

    primary: Dict[str, dict] = {}
    for model in MODEL_KEYS:
        I_sierp_low = graphs["sierpinski"][str(ratio_low)]["models"][model]["I"]
        I_sierp_high = graphs["sierpinski"][str(ratio_high)]["models"][model]["I"]
        ratio_sierpinski = _ratio(I_sierp_high, I_sierp_low)

        I_cycle_low = graphs["cycle"][str(ratio_low)]["models"][model]["I"]
        I_cycle_high = graphs["cycle"][str(ratio_high)]["models"][model]["I"]
        ratio_cycle = _ratio(I_cycle_high, I_cycle_low)

        null_ratios = []
        null_alphas = []
        for index in range(n_configs):
            low_entry = graphs["configuration"][str(ratio_low)][index]
            high_entry = graphs["configuration"][str(ratio_high)][index]
            value = _ratio(
                high_entry["models"][model]["I"],
                low_entry["models"][model]["I"],
            )
            null_ratios.append(value)
            null_alphas.append(_alpha(value, n_high, n_low))

        p_value = empirical_p_value(null_ratios, ratio_sierpinski)
        bootstrap = bootstrap_null_ci(
            null_ratios, n_bootstrap=n_bootstrap, seed=seed
        )
        above_ci = ratio_sierpinski > bootstrap["ci95_mean"][1]
        cycle_margin = ratio_sierpinski > CYCLE_MARGIN * ratio_cycle

        entry = {
            "I_sierpinski_low": float(I_sierp_low),
            "I_sierpinski_high": float(I_sierp_high),
            "R_sierpinski": ratio_sierpinski,
            "alpha": _alpha(ratio_sierpinski, n_high, n_low),
            "I_cycle_low": float(I_cycle_low),
            "I_cycle_high": float(I_cycle_high),
            "R_cycle": ratio_cycle,
            "null_R": null_ratios,
            "null_alpha": null_alphas,
            "null_alpha_mean": float(np.mean(null_alphas)),
            "p_value": p_value,
            "bootstrap": bootstrap,
            "above_null_ci": bool(above_ci),
            "cycle_margin": bool(cycle_margin),
            "cycle_margin_factor": float(CYCLE_MARGIN),
            "convergence_ok": bool(
                all(
                    graphs["sierpinski"][str(level)]["models"][model]
                    .get("convergence", {}).get("passes", False)
                    for level in levels
                    if level in convergence_levels
                )
            ),
        }
        primary[model] = entry

    # -- BH-FDR over the two primary contrasts ------------------------------
    p_primary = [primary[model]["p_value"] for model in PRIMARY_MODELS]
    q_primary = benjamini_hochberg(p_primary)
    for model, q_value in zip(PRIMARY_MODELS, q_primary):
        primary[model]["p_bh_fdr"] = float(q_value)
    for model in MODEL_KEYS:
        if "p_bh_fdr" not in primary[model]:
            primary[model]["p_bh_fdr"] = None

    for model in MODEL_KEYS:
        entry = primary[model]
        significant = (
            entry["p_bh_fdr"] is not None
            and entry["p_bh_fdr"] < FDR_THRESHOLD
        )
        if model not in PRIMARY_MODELS:
            significant = entry["p_value"] < FDR_THRESHOLD
        entry["significant"] = bool(significant)
        entry["passes_statistical"] = bool(
            significant
            and entry["above_null_ci"]
            and entry["cycle_margin"]
        )
        entry["passes_all"] = bool(
            entry["passes_statistical"] and entry["convergence_ok"]
        )
        entry["passes"] = entry["passes_all"]

    # -- Tolerance stability for the primary models ------------------------
    tol_stability: Dict[str, dict] = {}
    for model in PRIMARY_MODELS:
        reference = {}
        for level in sorted(tol_check_levels):
            reference[level] = graphs["sierpinski"][str(level)]["models"][
                model
            ]["I"]
        reference_ratio = _ratio(reference[ratio_high], reference[ratio_low])
        checks = {}
        stable = True
        for candidate in TOL_STABILITY:
            values = {}
            for level in sorted(tol_check_levels):
                graph = sierpinski_graph(level)
                if model.startswith("ctqw"):
                    if model == "ctqw_lnorm":
                        matrix = normalized_laplacian(graph)
                    else:
                        matrix = combinatorial_laplacian(graph)
                    pbar = ctqw_cesaro_pbar(matrix, tol=candidate)
                else:
                    op = build_arc_operator(graph, coin="hadamard", dense=True)
                    pbar, _ = dtqw_cesaro_pbar(
                        op, tol=candidate, exact=level in exact_levels
                    )
                values[level] = observables(pbar)["I"]
            ratio_value = _ratio(values[ratio_high], values[ratio_low])
            deviations = [
                abs(values[level] - reference[level])
                / max(abs(reference[level]), 1e-300)
                for level in sorted(tol_check_levels)
            ]
            ratio_deviation = abs(ratio_value - reference_ratio) / max(
                abs(reference_ratio), 1e-300
            )
            finite = bool(
                all(np.isfinite(v) for v in values.values())
                and np.isfinite(ratio_value)
            )
            stable = stable and finite and max(deviations) <= 1e-6 \
                and ratio_deviation <= 1e-6
            checks[str(candidate)] = {
                "I": {str(k): float(v) for k, v in values.items()},
                "R": float(ratio_value),
                "max_I_relative_deviation": float(max(deviations)),
                "R_relative_deviation": float(ratio_deviation),
                "finite": finite,
                "stable": bool(finite and max(deviations) <= 1e-6
                               and ratio_deviation <= 1e-6),
            }
        tol_stability[model] = {
            "reference_tol": float(tol),
            "checks": checks,
            "stable": bool(stable),
        }

    # -- Verdict ------------------------------------------------------------
    ct_norm = primary["ctqw_lnorm"]
    dt_hadamard = primary["dtqw_hadamard"]
    ct_comb = primary["ctqw_lcomb"]

    ct_not_above_null = bool(
        (ct_norm["R_sierpinski"] <= ct_norm["bootstrap"]["ci95_mean"][1])
        or (ct_norm["p_value"] >= FDR_THRESHOLD)
    )
    tol_ok = bool(
        tol_stability["ctqw_lnorm"]["stable"]
        and tol_stability["dtqw_hadamard"]["stable"]
    )
    combinatorial_agrees = bool(
        ct_comb["passes_statistical"] == ct_norm["passes_statistical"]
    )
    combinatorial_agrees_strict = bool(
        ct_comb["passes_all"] == ct_norm["passes_all"]
    )

    def classify(ct_passes: bool, dt_passes: bool, comb_passes: bool) -> str:
        if ct_passes and dt_passes and comb_passes and tol_ok:
            return "supported_geometry"
        if (
            dt_passes
            and not ct_passes
            and ct_not_above_null
            and tol_ok
        ):
            return "supported_coin_only"
        return "inconclusive"

    # The preregistered statistical verdict uses the statistical criteria
    # (BH-FDR, null-CI margin, cycle margin) plus L = D - A and tol
    # stability.  The finite-time convergence check is reported separately;
    # ``verdict_including_convergence`` additionally requires every primary
    # model to meet the 2 % window criterion.
    verdict = classify(
        ct_norm["passes_statistical"],
        dt_hadamard["passes_statistical"],
        ct_comb["passes_statistical"],
    )
    verdict_including_convergence = classify(
        ct_norm["passes_all"],
        dt_hadamard["passes_all"],
        ct_comb["passes_all"],
    )

    elapsed = time.time() - started
    payload = {
        "schema_version": "4.0",
        "phase": 4,
        "name": "ctqw_vs_dtqw_sierpinski_ifs",
        "seed": int(seed),
        "execution": "classical_simulation",
        "hardware_device": "none",
        "gre_version": gre.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": round(elapsed, 2),
        "config": {
            "levels": levels,
            "ratio_levels": [ratio_low, ratio_high],
            "ratio_label": f"R_{ratio_high}_{ratio_low}",
            "n_configs": int(n_configs),
            "n_bootstrap": int(n_bootstrap),
            "tol": float(tol),
            "tol_stability": [float(t) for t in TOL_STABILITY],
            "convergence_levels": sorted(convergence_levels),
            "convergence_tolerance": float(CONVERGENCE_TOLERANCE),
            "n_window_samples": int(N_WINDOW_SAMPLES),
            "cycle_margin_factor": float(CYCLE_MARGIN),
            "fdr_threshold": float(FDR_THRESHOLD),
            "config_seeds": {
                str(level): values for level, values in config_seeds.items()
            },
            "primary_models": list(PRIMARY_MODELS),
            "model_keys": list(MODEL_KEYS),
        },
        "graphs": graphs,
        "primary": primary,
        "nulls": {
            "n_configs": int(n_configs),
            "statistic": "ratio of I(G) at the high and low levels",
            "bootstrap_statistic": "mean of the 30 null ratios",
            "fdr_contrasts": list(PRIMARY_MODELS),
        },
        "tolerance_stability": tol_stability,
        "checks": {
            "ctqw_not_above_null": ct_not_above_null,
            "combinatorial_laplacian_agrees": combinatorial_agrees,
            "combinatorial_laplacian_agrees_strict": (
                combinatorial_agrees_strict
            ),
            "tolerance_stable": tol_ok,
            "convergence_within_2pct": {
                model: primary[model]["convergence_ok"]
                for model in PRIMARY_MODELS
            },
        },
        "verdict": verdict,
        "verdict_including_convergence": verdict_including_convergence,
    }
    return payload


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
    return value


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_phase4()
    path = OUT_DIR / OUTPUT_NAME
    path.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )
    print(f"verdict: {payload['verdict']}")
    print(
        "verdict including convergence: "
        f"{payload['verdict_including_convergence']}"
    )
    for model in MODEL_KEYS:
        entry = payload["primary"][model]
        print(
            f"{model}: R={entry['R_sierpinski']:.6g} "
            f"(cycle {entry['R_cycle']:.6g}), "
            f"p={entry['p_value']:.4g}, q={entry['p_bh_fdr']}, "
            f"CI={entry['bootstrap']['ci95_mean']}, "
            f"conv={entry['convergence_ok']}, "
            f"passes={entry['passes_statistical']}"
        )
    print(f"wrote {path}")
    return payload


if __name__ == "__main__":
    main()
