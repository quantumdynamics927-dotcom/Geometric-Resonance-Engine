"""Coined walk on the exact directed-edge (arc) subspace.

The padded ``N * max(degree)`` register used by
:class:`~gre.simulation.quantum_walk.QuantumWalkSimulator` is convenient but
contains ``N*D - 2|E|`` immobile padding states.  This module builds the walk
operator directly on the ``2|E|`` directed arcs of the graph:

* arcs are enumerated as ``(i, j)`` for every directed edge ``i -> j``;
* the flip-flop shift is the permutation ``S|i,j> = |j,i>`` (an involution);
* the coin is block-diagonal, with a ``deg(i) x deg(i)`` unitary acting on the
  outgoing arcs of each node.

The resulting operator is exactly unitary on a space with **no padding**.  The
real Grover coin is the dense diffusion matrix

    G_d = (2/d) J_d - I_d,

and the metallic coins are pure phase coins ``diag(exp(i*Delta*k))``; this is
reported through ``ArcOperator.coin_kind``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse

from ..core.graph import GraphModel


@dataclass
class ArcOperator:
    """Exact coined-walk operator on the ``2|E|`` directed arcs."""

    U: object  # ndarray or scipy.sparse matrix
    arcs: List[Tuple[int, int]]
    node_arcs: List[List[int]]
    reverse: np.ndarray
    n: int
    coin: str
    coin_kind: str
    degree: np.ndarray
    peierls_phases: Optional[np.ndarray] = None
    flux: Optional[float] = None
    cycle_kind: Optional[str] = None
    cycle_count: Optional[int] = None

    @property
    def dimension(self) -> int:
        return len(self.arcs)

    @property
    def is_dense(self) -> bool:
        return isinstance(self.U, np.ndarray)


def grover_coin(d: int) -> np.ndarray:
    """Real Grover diffusion coin ``G_d = (2/d) J_d - I_d`` (dense)."""
    d = max(int(d), 1)
    return (2.0 / d) * np.ones((d, d), dtype=complex) - np.eye(
        d, dtype=complex
    )


def metallic_coin(d: int, delta: float) -> np.ndarray:
    """Pure phase coin ``diag(1, e^{i*Delta}, ..., e^{i*Delta*(d-1)})``."""
    d = max(int(d), 1)
    return np.diag(np.exp(1j * delta * np.arange(d))).astype(complex)


def _coin_kind(coin: str) -> str:
    return "phase_only" if coin in ("golden", "silver", "bronze", "identity") \
        else "mixing"


def _coin_block(
    coin: str,
    d: int,
    rng: Optional[np.random.Generator],
) -> np.ndarray:
    d = max(int(d), 1)
    if coin == "grover":
        return grover_coin(d)
    if coin == "hadamard":
        if d == 1:
            return np.ones((1, 1), dtype=complex)
        if d & (d - 1) == 0:
            h2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
            m = np.ones((1, 1), dtype=complex)
            for _ in range(int(np.log2(d))):
                m = np.kron(m, h2)
            return m
        a = np.arange(d)
        return np.exp(2j * np.pi * np.outer(a, a) / d) / np.sqrt(d)
    if coin == "fourier":
        a = np.arange(d)
        return np.exp(2j * np.pi * np.outer(a, a) / d) / np.sqrt(d)
    if coin in ("golden", "silver", "bronze"):
        from ..quantum.angles import (
            GOLDEN_ANGLE,
            SILVER_ANGLE,
            BRONZE_ANGLE,
        )

        if coin == "golden":
            delta = GOLDEN_ANGLE
        elif coin == "silver":
            delta = SILVER_ANGLE
        else:
            delta = BRONZE_ANGLE
        return metallic_coin(d, delta)
    if coin == "identity":
        return np.eye(d, dtype=complex)
    if coin == "haar":
        if rng is None:
            rng = np.random.default_rng(42)
        if d <= 1:
            return np.ones((1, 1), dtype=complex)
        z = (
            rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        ) / np.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diag(r)
        phases = diag / (np.abs(diag) + 1e-15)
        return q * phases
    raise ValueError(f"Unknown coin type: {coin}")


def build_arc_operator(
    graph: GraphModel,
    coin: str = "grover",
    custom_coins: Optional[Sequence[np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    dense: bool = True,
) -> ArcOperator:
    """Build ``U = S · C`` on the ``2|E|`` directed arcs.

    Args:
        graph: Graph to walk on.
        coin: Coin name.
        custom_coins: Optional one matrix per node (must be ``deg(i)`` square).
        rng: Generator for Haar coins.
        dense: Return a dense ndarray (True) or a CSR matrix (False).
    """
    n = graph.adjacency.shape[0]
    neighbours = graph.adjacency_list()
    node_arcs: List[List[int]] = [[] for _ in range(n)]
    arcs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in neighbours[i]:
            a = len(arcs)
            arcs.append((int(i), int(j)))
            node_arcs[i].append(a)
    m = len(arcs)
    if m == 0:
        raise ValueError("Graph has no edges; arc walk is undefined")

    index = {arc: k for k, arc in enumerate(arcs)}
    reverse = np.empty(m, dtype=int)
    for a, (i, j) in enumerate(arcs):
        reverse[a] = index[(j, i)]

    # Flip-flop shift: S|a> = |reverse(a)>.
    shift = scipy.sparse.csr_matrix(
        (
            np.ones(m, dtype=complex),
            (reverse, np.arange(m)),
        ),
        shape=(m, m),
    )

    # Block-diagonal coin on the outgoing arcs of each node.
    degrees = np.asarray(graph.degree, dtype=int)
    rows, cols, data = [], [], []
    blocks = []
    for i in range(n):
        d = len(node_arcs[i])
        if d == 0:
            blocks.append(np.ones((1, 1), dtype=complex))
            continue
        if custom_coins is not None:
            block = np.asarray(custom_coins[i], dtype=complex)
            if block.shape != (d, d):
                raise ValueError(
                    f"coin for node {i} must be {d}x{d}, got {block.shape}"
                )
        else:
            block = _coin_block(coin, d, rng)
        blocks.append(block)
        rr, cc = np.meshgrid(node_arcs[i], node_arcs[i], indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        data.append(block.ravel())

    coin_op = scipy.sparse.csr_matrix(
        (
            np.concatenate(data),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(m, m),
    )
    u = shift @ coin_op
    return ArcOperator(
        U=u.toarray() if dense else u,
        arcs=arcs,
        node_arcs=node_arcs,
        reverse=reverse,
        n=n,
        coin=coin,
        coin_kind=_coin_kind(coin),
        degree=degrees,
    )


def arc_position_probabilities(
    op: ArcOperator, psi: np.ndarray
) -> np.ndarray:
    """Position probabilities obtained by tracing out the arc register."""
    probs = np.zeros(op.n, dtype=float)
    for i, indices in enumerate(op.node_arcs):
        if indices:
            probs[i] = float(np.sum(np.abs(psi[indices]) ** 2))
    return probs


def arc_walk(
    op: ArcOperator,
    steps: int,
    initial_node: int = 0,
) -> dict:
    """Iterate the exact arc-space walk and return position probabilities."""
    m = op.dimension
    psi = np.zeros(m, dtype=complex)
    indices = op.node_arcs[initial_node]
    if not indices:
        raise ValueError("Initial node has no outgoing arcs")
    psi[indices] = 1.0 / np.sqrt(len(indices))
    history = [psi.copy()]
    u = op.U
    for _ in range(steps):
        psi = u @ psi
        history.append(psi.copy())
    history = np.array(history)
    probs_history = np.array(
        [arc_position_probabilities(op, state) for state in history]
    )
    final = probs_history[-1]
    total = np.sum(final)
    if total > 1e-15:
        final = final / total
    return {
        "probabilities": final,
        "probability_history": probs_history,
        "state_history": history,
    }


def unitary_chi_bar(
    u: np.ndarray,
    node_arcs: List[List[int]],
    n: int,
    degeneracy_tol: float = 1e-8,
    coin_kind: str = "mixing",
    dimension: Optional[int] = None,
) -> dict:
    """Chi descriptors of an arbitrary unitary on the arc space.

    This is the reusable core of :func:`arc_chi_bar`; it allows the audit to
    analyse words such as ``U0 @ U1`` without rebuilding an
    :class:`ArcOperator`.
    """
    u = u.toarray() if scipy.sparse.issparse(u) else np.asarray(u)
    eigvals, eigvecs = np.linalg.eig(u)
    phases = np.angle(eigvals)
    order = np.argsort(phases)
    phases = phases[order]
    eigvecs = eigvecs[:, order]

    groups: List[List[int]] = []
    if len(phases):
        current = [0]
        for k in range(1, len(phases)):
            if phases[k] - phases[current[-1]] <= degeneracy_tol:
                current.append(k)
            else:
                groups.append(current)
                current = [k]
        if len(groups) >= 1 and (
            2 * np.pi - (phases[current[-1]] - phases[0])
        ) <= degeneracy_tol:
            groups[0] = current + groups[0]
        else:
            groups.append(current)

    chi = np.zeros(n, dtype=float)
    for group in groups:
        basis = eigvecs[:, group]
        q, _ = np.linalg.qr(basis)
        weights = np.sum(np.abs(q) ** 2, axis=1)
        for i, indices in enumerate(node_arcs):
            if not indices:
                continue
            w = float(np.sum(weights[indices]))
            chi[i] += w ** 2

    degree = np.array(
        [len(indices) for indices in node_arcs], dtype=float
    )
    chi_norm = np.divide(chi, np.maximum(degree, 1.0) ** 2)

    gaps = np.diff(phases)
    gaps = np.concatenate([gaps, [2 * np.pi - (phases[-1] - phases[0])]])
    degeneracy_fraction = float(np.mean(gaps < 1e-9))

    return {
        "chi_x": chi,
        "chi_bar": float(np.mean(chi)),
        "chi_x_norm": chi_norm,
        "chi_bar_norm": float(np.mean(chi_norm)),
        "n_eigenspaces": len(groups),
        "degeneracy_fraction": degeneracy_fraction,
        "dimension": int(dimension if dimension is not None else u.shape[0]),
        "coin_kind": coin_kind,
    }


def arc_chi_bar(
    op: ArcOperator,
    degeneracy_tol: float = 1e-8,
) -> dict:
    """Basis-invariant return ``chi_x = sum_E (Tr(Pi_x P_E))^2`` on arcs.

    ``Pi_x`` projects onto the outgoing arcs of node ``x``.  For a rank-one
    position projector this reduces to the usual ``sum_E <x|P_E|x>^2``.
    Eigenspaces are grouped when their eigenphases differ by less than
    ``degeneracy_tol``; each group is orthonormalised before forming the
    projector so the result is independent of the eigenvector basis.
    ``chi_bar_norm`` divides each ``chi_x`` by ``deg(x)^2`` and lies in
    ``[0, 1]``.
    """
    return unitary_chi_bar(
        op.U,
        op.node_arcs,
        op.n,
        degeneracy_tol=degeneracy_tol,
        coin_kind=op.coin_kind,
        dimension=op.dimension,
    )


def arc_chi_bar_for_graph(
    graph: GraphModel,
    coin: str = "grover",
    custom_coins: Optional[Sequence[np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    degeneracy_tol: float = 1e-8,
) -> dict:
    """Convenience wrapper: build the arc operator and compute chi."""
    op = build_arc_operator(
        graph, coin=coin, custom_coins=custom_coins, rng=rng, dense=True
    )
    return arc_chi_bar(op, degeneracy_tol=degeneracy_tol)


# ---------------------------------------------------------------------------
# Peierls / Aharonov-Bohm flux on the arc shift
# ---------------------------------------------------------------------------

def find_triangles(graph: GraphModel) -> List[Tuple[int, int, int]]:
    """Enumerate 3-cycles (triangles) once, with sorted vertex labels."""
    n = graph.adjacency.shape[0]
    neighbours = [set() for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if graph.adjacency[i, j] > 0:
                neighbours[i].add(j)
    triangles: List[Tuple[int, int, int]] = []
    for u in range(n):
        for v in neighbours[u]:
            if v <= u:
                continue
            for w in neighbours[u] & neighbours[v]:
                if w > v:
                    triangles.append((u, v, w))
    return triangles


def _edge_index(graph: GraphModel):
    n = graph.adjacency.shape[0]
    edges: List[Tuple[int, int]] = []
    index = {}
    for i in range(n):
        for j in range(i + 1, n):
            if graph.adjacency[i, j] > 0:
                index[(i, j)] = len(edges)
                edges.append((i, j))
    return edges, index


def _fundamental_cycles(graph: GraphModel):
    """Return a fundamental cycle basis as signed edge incidence rows."""
    n = graph.adjacency.shape[0]
    edges, index = _edge_index(graph)
    neighbours = graph.adjacency_list()
    parent = [-1] * n
    depth = [0] * n
    tree_edges = set()
    seen = [False] * n
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            node = stack.pop()
            for other in neighbours[node]:
                if not seen[other]:
                    seen[other] = True
                    parent[other] = node
                    depth[other] = depth[node] + 1
                    tree_edges.add((min(node, other), max(node, other)))
                    stack.append(other)
    rows = []
    for (u, v) in edges:
        if (u, v) in tree_edges:
            continue
        # Tree path u -> LCA -> v.
        path_u = []
        path_v = []
        a, b = u, v
        while depth[a] > depth[b]:
            path_u.append((a, parent[a]))
            a = parent[a]
        while depth[b] > depth[a]:
            path_v.append((b, parent[b]))
            b = parent[b]
        while a != b:
            path_u.append((a, parent[a]))
            path_v.append((b, parent[b]))
            a = parent[a]
            b = parent[b]
        cycle = path_u + [(y, x) for (x, y) in reversed(path_v)]
        row = np.zeros(len(edges), dtype=float)
        for x, y in cycle:
            key = (min(x, y), max(x, y))
            e = index[key]
            row[e] += 1.0 if (x, y) == key else -1.0
        # Include the non-tree closing edge itself.
        row[index[(u, v)]] += 1.0
        rows.append(row)
    return rows, edges, index


def peierls_edge_phases(
    graph: GraphModel,
    flux: float = np.pi / 2,
    cycle_kind: str = "triangles",
) -> Tuple[np.ndarray, str, int]:
    """Solve ``A phi = flux`` for a consistent edge-phase assignment.

    ``cycle_kind='triangles'`` assigns flux ``flux`` to every 3-cycle using
    its sorted-vertex orientation.  If the graph has no triangles (or the
    triangle system is inconsistent), a fundamental-cycle basis is used.
    Returns ``(phases, used_cycle_kind, n_cycles)``.
    """
    edges, index = _edge_index(graph)
    rows = []
    used_kind = cycle_kind
    if cycle_kind == "triangles":
        triangles = find_triangles(graph)
        for (a, b, c) in triangles:
            row = np.zeros(len(edges), dtype=float)
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                e = index[key]
                row[e] += 1.0 if (u, v) == key else -1.0
            rows.append(row)
        if not rows:
            used_kind = "fundamental"
    if used_kind == "fundamental" or not rows:
        rows, edges, index = _fundamental_cycles(graph)
        used_kind = "fundamental"
    if not rows:
        return np.zeros(len(edges), dtype=float), used_kind, 0
    matrix = np.vstack(rows)
    solution, _, _, _ = np.linalg.lstsq(
        matrix, np.full(matrix.shape[0], float(flux)), rcond=None
    )
    residual = np.linalg.norm(matrix @ solution - float(flux))
    if residual > 1e-8 and used_kind == "triangles":
        rows, edges, index = _fundamental_cycles(graph)
        used_kind = "fundamental"
        matrix = np.vstack(rows)
        solution, _, _, _ = np.linalg.lstsq(
            matrix, np.full(matrix.shape[0], float(flux)), rcond=None
        )
    return solution, used_kind, int(matrix.shape[0])


def build_peierls_operator(
    graph: GraphModel,
    coin: str = "grover",
    flux: float = np.pi / 2,
    custom_coins: Optional[Sequence[np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
    dense: bool = True,
    cycle_kind: str = "triangles",
) -> ArcOperator:
    """Build ``U = S(phi) · C`` with Peierls phases on the flip-flop shift.

    ``S(phi)|u->v> = exp(i phi_{u->v}) |v->u>``, with
    ``phi_{v->u} = -phi_{u->v}``.  The edge phases solve a constant-flux
    condition on every triangle (or on a fundamental cycle basis when the
    graph has no triangles).  The resulting shift and ``U`` are exactly
    unitary.
    """
    n = graph.adjacency.shape[0]
    neighbours = graph.adjacency_list()
    node_arcs: List[List[int]] = [[] for _ in range(n)]
    arcs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in neighbours[i]:
            a = len(arcs)
            arcs.append((int(i), int(j)))
            node_arcs[i].append(a)
    m = len(arcs)
    index = {arc: k for k, arc in enumerate(arcs)}
    reverse = np.empty(m, dtype=int)
    for a, (i, j) in enumerate(arcs):
        reverse[a] = index[(j, i)]

    edge_phases, used_kind, cycle_count = peierls_edge_phases(
        graph, flux=flux, cycle_kind=cycle_kind
    )
    _, edge_index = _edge_index(graph)
    arc_phases = np.zeros(m, dtype=float)
    for a, (i, j) in enumerate(arcs):
        key = (min(i, j), max(i, j))
        phase = edge_phases[edge_index[key]]
        arc_phases[a] = phase if i < j else -phase

    shift = scipy.sparse.csr_matrix(
        (
            np.exp(1j * arc_phases),
            (reverse, np.arange(m)),
        ),
        shape=(m, m),
    )

    degrees = np.asarray(graph.degree, dtype=int)
    rows, cols, data = [], [], []
    for i in range(n):
        d = len(node_arcs[i])
        if d == 0:
            continue
        if custom_coins is not None:
            block = np.asarray(custom_coins[i], dtype=complex)
        else:
            block = _coin_block(coin, d, rng)
        rr, cc = np.meshgrid(node_arcs[i], node_arcs[i], indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        data.append(block.ravel())
    coin_op = scipy.sparse.csr_matrix(
        (
            np.concatenate(data),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(m, m),
    )
    u = shift @ coin_op
    return ArcOperator(
        U=u.toarray() if dense else u,
        arcs=arcs,
        node_arcs=node_arcs,
        reverse=reverse,
        n=n,
        coin=coin,
        coin_kind=_coin_kind(coin),
        degree=degrees,
        peierls_phases=arc_phases,
        flux=float(flux),
        cycle_kind=used_kind,
        cycle_count=cycle_count,
    )
