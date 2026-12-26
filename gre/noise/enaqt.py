"""Exact density-matrix dephasing and ENAQT-style transport metrics.

Everything here is a local classical simulation on CPU.  The density matrix
has dimension ``N * D`` (position x coin); for the small graphs used here
(``N = 9`` and ``N = 27``) it is a few hundred rows, so the exact channel is
cheap.

Dephasing model
---------------
The channel is dephasing in the *position* basis:

    Lambda_p(rho)[i,c ; j,c'] = rho[i,c ; j,c']            if i == j
                              = (1 - p) rho[i,c ; j,c']    if i != j

with ``p`` in ``[0, 1]``.  ``p = 0`` is the unitary walk; ``p = 1`` removes
every inter-position coherence (the classical transport limit).  Coin
coherences inside a node are untouched, as in standard site-basis dephasing.

Metrics
-------
``transfer_fidelity``
    ``max_{0 <= t <= T} sum_c rho_t[target, c ; target, c]`` — the largest
    probability of finding the walker at the target site over the run.
``h_inf``
    Operational single-shot min-entropy at the final step ``T``:
    ``H_inf = -log2(max_v P_T(v))`` where ``P_T`` is the position
    distribution.  Estimator declared explicitly: final-step readout, position
    basis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.graph import GraphModel
from ..simulation.quantum_walk import QuantumWalkSimulator
from ..simulation.arc_walk import (
    ArcOperator,
    _coin_block as _arc_coin_block,
    build_arc_operator,
)


@dataclass
class ENAQTResult:
    """Metrics of one dephased walk run."""

    transfer_fidelity: float
    h_inf: float
    probabilities: np.ndarray
    target: int
    p_phi: float
    steps: int


def dephase_position(
    rho: np.ndarray, n: int, coin_dim: int, p: float
) -> np.ndarray:
    """Apply position-basis dephasing with strength ``p`` in ``[0, 1]``."""
    if p <= 0.0:
        return rho
    if p >= 1.0:
        scale_off = 0.0
    else:
        scale_off = 1.0 - p
    r4 = rho.reshape(n, coin_dim, n, coin_dim)
    out = r4.copy()
    # Multiply all inter-position blocks by (1-p); diagonal blocks unchanged.
    for i in range(n):
        for j in range(n):
            if i != j:
                out[i, :, j, :] *= scale_off
    return out.reshape(n * coin_dim, n * coin_dim)


def _position_distribution(
    rho: np.ndarray, n: int, coin_dim: int
) -> np.ndarray:
    diag = np.diagonal(rho).reshape(n, coin_dim)
    probs = np.real(np.sum(diag, axis=1))
    probs = np.clip(probs, 0.0, None)
    total = float(np.sum(probs))
    if total > 1e-15:
        probs = probs / total
    else:
        probs = np.ones(n) / n
    return probs


def simulate_dephased_walk(
    graph: GraphModel,
    coin: str = "grover",
    custom_coins: Optional[list] = None,
    steps: int = 20,
    initial_node: int = 0,
    p_phi: float = 0.0,
    target: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    basis: str = "position",
) -> ENAQTResult:
    """Exact density-matrix walk with a dephasing channel after every step.

    Args:
        graph: Graph to walk on.
        coin: Coin name (see ``QuantumWalkSimulator._coin_block``).
        custom_coins: Optional explicit per-node coin blocks.
        steps: Number of walk steps.
        initial_node: Starting node.
        p_phi: Dephasing strength in ``[0, 1]``.
        target: Target node for transfer fidelity (default ``n // 2``).
        rng: Generator used for Haar coins.
        basis: ``"position"`` (default) or ``"full"`` (dephase every
            off-diagonal element of the density matrix).

    Returns:
        ENAQTResult with transfer fidelity, min-entropy and final
        position distribution.
    """
    if not (0.0 <= p_phi <= 1.0):
        raise ValueError("p_phi must lie in [0, 1]")
    sim = QuantumWalkSimulator(graph)
    n = sim.n
    blocks, D = sim._coin_blocks(coin, custom_coins=custom_coins, rng=rng)
    perm = sim._coined_permutation(D)
    # Sparse so that high-degree patches remain cheap; a dense 432x432
    # sandwich would cost O(nD^3) per step.
    U = sim._coined_unitary(blocks, perm, D, dense=False)
    nD = n * D

    # Initial pure state.
    psi0 = np.zeros(nD, dtype=complex)
    d0 = blocks[initial_node].shape[0]
    psi0[initial_node * D: initial_node * D + d0] = 1.0 / np.sqrt(d0)
    rho = np.outer(psi0, np.conj(psi0))

    target = n // 2 if target is None else int(target)
    max_transfer = 0.0
    hermitian_u = U.getH()
    for _ in range(steps):
        rho = np.asarray(U @ rho @ hermitian_u)
        if basis == "position":
            rho = dephase_position(rho, n, D, p_phi)
        elif basis == "full":
            if p_phi > 0:
                diag = np.diag(np.diag(rho))
                rho = (1.0 - p_phi) * rho + p_phi * diag
        else:
            raise ValueError(f"Unknown dephasing basis: {basis}")
        probs = _position_distribution(rho, n, D)
        max_transfer = max(max_transfer, float(probs[target]))

    final_probs = _position_distribution(rho, n, D)
    h_inf = float(-np.log2(max(float(np.max(final_probs)), 1e-300)))
    return ENAQTResult(
        transfer_fidelity=max_transfer,
        h_inf=h_inf,
        probabilities=final_probs,
        target=target,
        p_phi=float(p_phi),
        steps=int(steps),
    )


def _arc_position_distribution(
    op: ArcOperator, rho: np.ndarray
) -> np.ndarray:
    """Position distribution from an arc-space density matrix."""
    probs = np.zeros(op.n, dtype=float)
    diag = np.real(np.diagonal(rho))
    for i, indices in enumerate(op.node_arcs):
        if indices:
            probs[i] = float(np.sum(diag[indices]))
    probs = np.clip(probs, 0.0, None)
    total = float(np.sum(probs))
    if total > 1e-15:
        probs = probs / total
    else:
        probs = np.ones(op.n) / op.n
    return probs


def simulate_arc_dephased_walk(
    graph: GraphModel,
    coin: str = "grover",
    custom_coins: Optional[list] = None,
    steps: int = 20,
    initial_node: int = 0,
    p_phi: float = 0.0,
    target: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    operator: Optional[ArcOperator] = None,
    basis: str = "position",
) -> ENAQTResult:
    """Exact dephased walk on the ``2|E|`` arc subspace (no padding).

    The unitary step is the exact arc operator from
    :mod:`gre.simulation.arc_walk`.  Position-basis dephasing acts as

        rho -> (1-p) rho + p * sum_x Pi_x rho Pi_x,

    where ``Pi_x`` projects onto the outgoing arcs of node ``x``.  This keeps
    coin coherences at a node and removes all inter-node coherences, so
    ``p = 1`` is the classical position-transport limit.
    """
    if not (0.0 <= p_phi <= 1.0):
        raise ValueError("p_phi must lie in [0, 1]")
    op = operator or build_arc_operator(
        graph,
        coin=coin,
        custom_coins=custom_coins,
        rng=rng,
        dense=True,
    )
    u = np.asarray(op.U)
    u_dag = u.conj().T

    m = op.dimension
    node_of_arc = np.empty(m, dtype=int)
    for i, indices in enumerate(op.node_arcs):
        node_of_arc[indices] = i

    psi0 = np.zeros(m, dtype=complex)
    start_arcs = op.node_arcs[initial_node]
    if not start_arcs:
        raise ValueError("Initial node has no outgoing arcs")
    psi0[start_arcs] = 1.0 / np.sqrt(len(start_arcs))
    rho = np.outer(psi0, np.conj(psi0))

    target = op.n // 2 if target is None else int(target)
    max_transfer = 0.0
    inter_node = node_of_arc[:, None] != node_of_arc[None, :]
    for _ in range(steps):
        rho = u @ rho @ u_dag
        if p_phi > 0:
            if basis == "position":
                rho = rho.copy()
                rho[inter_node] *= (1.0 - p_phi)
            elif basis == "full":
                diag = np.diag(np.diag(rho))
                rho = (1.0 - p_phi) * rho + p_phi * diag
            else:
                raise ValueError(f"Unknown dephasing basis: {basis}")
        probs = _arc_position_distribution(op, rho)
        max_transfer = max(max_transfer, float(probs[target]))

    final_probs = _arc_position_distribution(op, rho)
    h_inf = float(-np.log2(max(float(np.max(final_probs)), 1e-300)))
    return ENAQTResult(
        transfer_fidelity=max_transfer,
        h_inf=h_inf,
        probabilities=final_probs,
        target=target,
        p_phi=float(p_phi),
        steps=int(steps),
    )

def induced_subgraph(graph: GraphModel, nodes: Sequence[int]) -> GraphModel:
    """Induced subgraph on ``nodes`` (renumbered 0..k-1)."""
    nodes = np.asarray(nodes, dtype=int)
    adjacency = np.asarray(graph.adjacency)[np.ix_(nodes, nodes)].copy()
    return GraphModel(adjacency=adjacency, laplacian=None)


def configuration_model(
    degree_sequence: Sequence[int],
    rng: np.random.Generator,
    max_tries: int = 200,
) -> GraphModel:
    """Simple-graph configuration model matched to a degree sequence.

    Stubs are paired at random and self-loops / duplicate edges are rejected.
    If a clean pairing is not found within ``max_tries`` the best partial
    pairing is returned (recorded degree sequence may then differ slightly).
    """
    degrees = [int(d) for d in degree_sequence]
    if sum(degrees) % 2:
        # Add one stub to the lowest positive-degree node to make it even.
        idx = int(np.argmin([d if d > 0 else 10**9 for d in degrees]))
        degrees[idx] += 1
    n = len(degrees)
    best = None
    best_bad = 10**9
    for _ in range(max_tries):
        stubs = []
        for node, degree in enumerate(degrees):
            stubs.extend([node] * degree)
        order = rng.permutation(len(stubs))
        stubs = [stubs[k] for k in order]
        adjacency = np.zeros((n, n), dtype=float)
        bad = 0
        for k in range(0, len(stubs) - 1, 2):
            u, v = stubs[k], stubs[k + 1]
            if u == v or adjacency[u, v] > 0:
                bad += 1
                continue
            adjacency[u, v] = 1.0
            adjacency[v, u] = 1.0
        if bad < best_bad:
            best_bad = bad
            best = adjacency
        if bad == 0:
            break
    return GraphModel(adjacency=best, laplacian=None)


def triangular_lattice(n: int) -> GraphModel:
    """Connected triangular-lattice patch with exactly ``n`` nodes.

    Nodes are grown ring by ring around the origin on the triangular lattice
    (six neighbours per interior node); the first ``n`` nodes are kept.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    coords: Dict[tuple, int] = {(0, 0): 0}
    order = [(0, 0)]
    radius = 1
    while len(order) < n:
        for x in range(-radius, radius + 1):
            for y in range(-radius, radius + 1):
                if max(abs(x), abs(y), abs(x + y)) != radius:
                    continue
                key = (x, y)
                if key not in coords:
                    coords[key] = len(order)
                    order.append(key)
        radius += 1
        if radius > 4 * n + 10:
            break
    kept = order[:n]
    index = {key: k for k, key in enumerate(kept)}
    adjacency = np.zeros((n, n), dtype=float)
    neighbours = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
    for key in kept:
        x, y = key
        for dx, dy in neighbours:
            other = (x + dx, y + dy)
            if other in index:
                adjacency[index[key], index[other]] = 1.0
    return GraphModel(adjacency=adjacency, laplacian=None)


def triangular_lattice_random(
    n: int, rng: np.random.Generator
) -> GraphModel:
    """Random connected triangular-lattice patch with ``n`` nodes.

    A larger deterministic patch is grown, then a random connected subset of
    ``n`` nodes is selected by randomised BFS.  Different seeds therefore
    produce genuinely different finite patches (same lattice family).
    """
    if n <= 2:
        return triangular_lattice(n)
    base = triangular_lattice(max(2 * n, n + 12))
    m = base.adjacency.shape[0]
    neighbours = base.adjacency_list()
    start = int(rng.integers(m))
    seen = [start]
    visited = {start}
    frontier = [start]
    while frontier and len(seen) < n:
        pick = int(rng.integers(len(frontier)))
        node = frontier.pop(pick)
        order = list(neighbours[node])
        rng.shuffle(order)
        for other in order:
            if other not in visited:
                visited.add(other)
                seen.append(other)
                frontier.append(other)
                if len(seen) >= n:
                    break
    if len(seen) < n:
        return triangular_lattice(n)
    return induced_subgraph(base, seen)


def _haar_blocks(
    graph: GraphModel, rng: np.random.Generator
) -> List[np.ndarray]:
    sim = QuantumWalkSimulator(graph)
    degrees = np.asarray(sim.degree, dtype=int)
    return [sim._haar_unitary(max(int(d), 1), rng) for d in degrees]


def p_value_grid(
    n_points: int = 11, low: float = 0.0, high: float = 1.0
) -> np.ndarray:
    """Even grid of dephasing strengths including both endpoints."""
    return np.linspace(low, high, n_points)


def _peak_improvement(
    fidelities: np.ndarray, p_values: np.ndarray
) -> dict:
    """Non-monotone peak statistics for one fidelity curve."""
    endpoint = max(float(fidelities[0]), float(fidelities[-1]))
    idx = int(np.argmax(fidelities))
    peak = float(fidelities[idx])
    interior = 0 < idx < len(p_values) - 1
    if endpoint > 1e-15:
        improvement = peak / endpoint
    elif peak > 1e-15:
        improvement = float("inf")
    else:
        improvement = 1.0  # identically zero: no enhancement to claim
    return {
        "peak": peak,
        "endpoint_max": endpoint,
        "improvement": improvement,
        "argmax_index": idx,
        "argmax_p": float(p_values[idx]),
        "interior": bool(interior),
        "non_monotone_peak": bool(interior and improvement >= 1.05),
    }


def run_enaqt_sweep(
    graphs: Dict[str, GraphModel],
    coins: Sequence[str],
    p_values: Optional[np.ndarray] = None,
    steps: int = 20,
    initial_node: int = 0,
    target: Optional[int] = None,
    haar_trials: int = 30,
    seed: int = 42,
    use_arc: bool = True,
) -> Dict[str, dict]:
    """Run the dephasing sweep for named graphs and coins.

    With ``use_arc=True`` (default) every evolution uses the exact
    ``2|E|`` arc-space operator (no padding states).  The 30 Haar-random
    coins are generated from ``SeedSequence(seed).spawn`` so the whole sweep
    is reproducible.
    """
    if p_values is None:
        p_values = p_value_grid()
    seed_seq = np.random.SeedSequence(seed)
    haar_seeds = seed_seq.spawn(max(int(haar_trials), 1))

    results: Dict[str, dict] = {}
    for graph_name, graph in graphs.items():
        sim = QuantumWalkSimulator(graph)
        n = sim.n
        graph_result = {
            "n": int(n),
            "degree_sequence": [int(d) for d in np.asarray(sim.degree)],
            "coins": {},
        }
        for coin in coins:
            if coin == "haar":
                trials = []
                for trial, subseed in enumerate(haar_seeds[:haar_trials]):
                    rng = np.random.default_rng(subseed)
                    if use_arc:
                        op = build_arc_operator(
                            graph, coin="haar", rng=rng, dense=True
                        )
                        blocks = None
                    else:
                        op = None
                        blocks = _haar_blocks(graph, rng)
                    fids = []
                    h_infs = []
                    for p in p_values:
                        if use_arc:
                            res = simulate_arc_dephased_walk(
                                graph,
                                operator=op,
                                steps=steps,
                                initial_node=initial_node,
                                p_phi=float(p),
                                target=target,
                                basis="position",
                            )
                        else:
                            res = simulate_dephased_walk(
                                graph,
                                custom_coins=blocks,
                                steps=steps,
                                initial_node=initial_node,
                                p_phi=float(p),
                                target=target,
                                basis="position",
                            )
                        fids.append(res.transfer_fidelity)
                        h_infs.append(res.h_inf)
                    trials.append(
                        {
                            "trial": trial,
                            "fidelity": fids,
                            "h_inf": h_infs,
                            "peak": _peak_improvement(
                                np.asarray(fids), p_values
                            ),
                        }
                    )
                fids_arr = np.asarray([t["fidelity"] for t in trials])
                h_arr = np.asarray([t["h_inf"] for t in trials])
                improvement = np.asarray(
                    [t["peak"]["improvement"] for t in trials]
                )
                graph_result["coins"][coin] = {
                    "trials": trials,
                    "fidelity_mean": fids_arr.mean(axis=0).tolist(),
                    "fidelity_std": fids_arr.std(axis=0, ddof=1).tolist()
                    if len(trials) > 1
                    else [0.0] * len(p_values),
                    "h_inf_mean": h_arr.mean(axis=0).tolist(),
                    "h_inf_std": h_arr.std(axis=0, ddof=1).tolist()
                    if len(trials) > 1
                    else [0.0] * len(p_values),
                    "improvement_mean": float(improvement.mean()),
                    "improvement_ci95": [
                        float(np.percentile(improvement, 2.5)),
                        float(np.percentile(improvement, 97.5)),
                    ],
                    "peak_fraction": float(
                        np.mean(
                            [t["peak"]["non_monotone_peak"] for t in trials]
                        )
                    ),
                }
            else:
                op = (
                    build_arc_operator(graph, coin=coin, dense=True)
                    if use_arc else None
                )
                fids = []
                h_infs = []
                for p in p_values:
                    if use_arc:
                        res = simulate_arc_dephased_walk(
                            graph,
                            operator=op,
                            steps=steps,
                            initial_node=initial_node,
                            p_phi=float(p),
                            target=target,
                            basis="position",
                        )
                    else:
                        res = simulate_dephased_walk(
                            graph,
                            coin=coin,
                            steps=steps,
                            initial_node=initial_node,
                            p_phi=float(p),
                            target=target,
                            basis="position",
                        )
                    fids.append(res.transfer_fidelity)
                    h_infs.append(res.h_inf)
                graph_result["coins"][coin] = {
                    "fidelity": fids,
                    "h_inf": h_infs,
                    "peak": _peak_improvement(np.asarray(fids), p_values),
                    "coin_kind": op.coin_kind if op is not None else None,
                    "arc_dimension": op.dimension if op is not None else None,
                }
        results[graph_name] = graph_result

    return {
        "p_values": [float(p) for p in p_values],
        "steps": int(steps),
        "initial_node": int(initial_node),
        "seed": int(seed),
        "haar_trials": int(haar_trials),
        "use_arc_space": bool(use_arc),
        "padding_states": 0 if use_arc else None,
        "graphs": results,
    }
