"""Phase-3 experiments: Peierls/Aharonov-Bohm flux and IFS multifractality.

Both experiments use the exact ``2|E|`` arc-space operator from
:mod:`gre.simulation.arc_walk`.  Everything is local classical CPU
simulation, deterministic seed 42.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from ..compiler.decimation import sierpinski_ifs_graph
from ..core.graph import GraphModel
from ..fractals.registry import FractalRegistry
from ..noise.enaqt import configuration_model, triangular_lattice
from ..simulation.arc_walk import (
    ArcOperator,
    build_arc_operator,
    build_peierls_operator,
)

SQRT3 = np.sqrt(3.0)
UNIT_TRIANGLE = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, SQRT3 / 2.0]])
IFS_TRANSLATIONS = np.array(
    [[0.0, 0.0], [0.5, 0.0], [0.25, SQRT3 / 4.0]]
)


# ---------------------------------------------------------------------------
# Peierls / Aharonov-Bohm
# ---------------------------------------------------------------------------

def gap_ratio(unitary: np.ndarray) -> float:
    """Mean adjacent-gap ratio ``<r>`` of a unitary operator."""
    values = np.linalg.eigvals(unitary)
    phases = np.sort(np.angle(values))
    spacings = np.diff(phases)
    spacings = np.concatenate(
        [spacings, [2 * np.pi - (phases[-1] - phases[0])]]
    )
    spacings = spacings[spacings > 1e-12]
    if len(spacings) < 3:
        return 0.0
    numerators = np.minimum(spacings[:-2], spacings[1:-1])
    denominators = np.maximum(spacings[:-2], spacings[1:-1])
    return float(np.mean(numerators / denominators))


def loschmidt_echo(
    u0: np.ndarray,
    u1: np.ndarray,
    n_pairs: int = 100,
    message_length: int = 8,
    seed: int = 42,
) -> dict:
    """Mean Loschmidt echo for one-bit message pairs.

    Each message selects ``u1`` for a 1 bit and ``u0`` for a 0 bit.  A pair
    differs in exactly one bit.  The echo is
    ``|<psi0|U(m')^dagger U(m)|psi0>|^2``.
    """
    rng = np.random.default_rng(seed)
    m = u0.shape[0]
    psi0 = np.ones(m, dtype=complex) / np.sqrt(m)
    echoes = []
    collisions = 0
    for _ in range(n_pairs):
        bits = rng.integers(0, 2, size=message_length)
        partner = bits.copy()
        flip = int(rng.integers(0, message_length))
        partner[flip] ^= 1

        def evolve(sequence):
            psi = psi0.copy()
            for bit in sequence:
                psi = (u1 if bit else u0) @ psi
            return psi

        a = evolve(bits)
        b = evolve(partner)
        echo = float(abs(np.vdot(a, b)) ** 2)
        echoes.append(echo)
        if echo >= 1.0 - 1e-9:
            collisions += 1
    return {
        "mean_loschmidt": float(np.mean(echoes)),
        "median_loschmidt": float(np.median(echoes)),
        "min_loschmidt": float(np.min(echoes)),
        "collisions": int(collisions),
        "n_pairs": int(n_pairs),
        "message_length": int(message_length),
    }


def _random_3_regular(n: int, seed: int) -> GraphModel:
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(200):
        graph = configuration_model([3] * n, rng)
        degree = np.asarray(graph.degree, dtype=int)
        if np.all(degree == 3):
            return graph
        best = graph
    return best


def peierls_experiment(
    level: int = 5,
    flux: float = np.pi / 2,
    coins: Sequence[str] = ("grover", "hadamard"),
    n_pairs: int = 100,
    message_length: int = 8,
    seed: int = 42,
    control_n: int = 486,
    control_pairs: Optional[int] = None,
) -> dict:
    """Run the Peierls/Aharonov-Bohm experiment and null controls."""
    sierpinski = sierpinski_ifs_graph(level)
    n_edges = int(sierpinski.adjacency.sum() / 2)
    random_graph = _random_3_regular(control_n, seed + 1)
    results = {
        "experiment": "peierls_aharonov_bohm",
        "level": int(level),
        "n": int(sierpinski.adjacency.shape[0]),
        "edges": n_edges,
        "arc_dimension": 2 * n_edges,
        "flux": float(flux),
        "coins": {},
        "controls": {},
    }

    for coin in coins:
        started = time.time()
        u0 = build_peierls_operator(
            sierpinski, coin=coin, flux=0.0, dense=True
        )
        u1 = build_peierls_operator(
            sierpinski, coin=coin, flux=flux, dense=True
        )
        r_peierls = gap_ratio(u1.U @ u0.U)
        echo_peierls = loschmidt_echo(
            u0.U, u1.U, n_pairs=n_pairs,
            message_length=message_length, seed=seed,
        )
        # Same graph, zero flux: u0 = u1 = u(0).
        zeros = build_peierls_operator(
            sierpinski, coin=coin, flux=0.0, dense=True
        )
        r_zero = gap_ratio(zeros.U @ zeros.U)
        echo_zero = loschmidt_echo(
            zeros.U, zeros.U, n_pairs=n_pairs,
            message_length=message_length, seed=seed,
        )
        drop = 1.0 - (
            echo_peierls["mean_loschmidt"]
            / max(echo_zero["mean_loschmidt"], 1e-15)
        )
        if (
            r_peierls >= 0.57
            and drop >= 0.50
            and echo_peierls["collisions"] == 0
        ):
            verdict = "supported"
        elif r_peierls < 0.53 or drop < 0.15:
            verdict = "refuted"
        else:
            verdict = "inconclusive"
        results["coins"][coin] = {
            "r_peierls": float(r_peierls),
            "r_zero": float(r_zero),
            "loschmidt_peierls": echo_peierls,
            "loschmidt_zero": echo_zero,
            "loschmidt_drop_fraction": float(drop),
            "verdict": verdict,
            "cycle_kind": u1.cycle_kind,
            "cycle_count": u1.cycle_count,
            "unitarity_deviation": float(
                np.max(np.abs(u1.U @ u1.U.conj().T - np.eye(u1.dimension)))
            ),
            "seconds": round(time.time() - started, 2),
        }

    # Random 3-regular control with the same flux.
    control = {}
    for coin in coins:
        u0 = build_peierls_operator(
            random_graph,
            coin=coin,
            flux=0.0,
            dense=True,
            cycle_kind="fundamental",
        )
        u1 = build_peierls_operator(
            random_graph,
            coin=coin,
            flux=flux,
            dense=True,
            cycle_kind="fundamental",
        )
        r_control = gap_ratio(u1.U @ u0.U)
        echo_control = loschmidt_echo(
            u0.U,
            u1.U,
            n_pairs=(
                control_pairs
                if control_pairs is not None
                else min(n_pairs, 50)
            ),
            message_length=message_length,
            seed=seed,
        )
        control[coin] = {
            "r_peierls": float(r_control),
            "loschmidt": echo_control,
            "cycle_kind": u1.cycle_kind,
            "cycle_count": u1.cycle_count,
            "n": int(random_graph.adjacency.shape[0]),
            "edges": int(random_graph.adjacency.sum() / 2),
            "arc_dimension": int(u1.dimension),
        }
    results["controls"]["random_3_regular_flux"] = control

    verdicts = [results["coins"][coin]["verdict"] for coin in coins]
    if all(v == "supported" for v in verdicts):
        overall = "supported"
    elif all(v == "refuted" for v in verdicts):
        overall = "refuted"
    else:
        overall = "inconclusive"
    results["overall_verdict"] = overall
    return results


# ---------------------------------------------------------------------------
# IFS multifractality
# ---------------------------------------------------------------------------

def _inside_unit_triangle(point: np.ndarray, tol: float = 1e-7) -> bool:
    a, b, c = UNIT_TRIANGLE
    v0 = b - a
    v1 = c - a
    v2 = point - a
    denom = v0[0] * v1[1] - v0[1] * v1[0]
    if abs(denom) < 1e-15:
        return False
    u = (v2[0] * v1[1] - v2[1] * v1[0]) / denom
    v = (v0[0] * v2[1] - v0[1] * v2[0]) / denom
    return u >= -tol and v >= -tol and (u + v) <= 1.0 + tol


def ifs_cell_index(point: Sequence[float], k: int) -> int:
    """Base-3 IFS address of a point at depth ``k``."""
    p = np.asarray(point, dtype=float)
    digits = []
    for _ in range(k):
        chosen = None
        q_chosen = None
        for i in range(3):
            q = 2.0 * (p - IFS_TRANSLATIONS[i])
            if _inside_unit_triangle(q):
                chosen = i
                q_chosen = q
                break
        if chosen is None:
            best_distance = np.inf
            for i in range(3):
                q = 2.0 * (p - IFS_TRANSLATIONS[i])
                distance = np.min(
                    np.linalg.norm(UNIT_TRIANGLE - q, axis=1)
                )
                if distance < best_distance:
                    best_distance = distance
                    chosen = i
                    q_chosen = q
        digits.append(chosen)
        p = q_chosen
    index = 0
    for digit in digits:
        index = index * 3 + digit
    return index


def sierpinski_arc_cells(
    graph: GraphModel, geometry_positions: Sequence[Sequence[float]], k: int
) -> np.ndarray:
    """Cell index (0..3^k-1) for each directed arc, by source node."""
    node_cells = np.array(
        [ifs_cell_index(position, k) for position in geometry_positions],
        dtype=int,
    )
    n_arcs = 0
    neighbours = graph.adjacency_list()
    arc_cells = []
    for i in range(graph.adjacency.shape[0]):
        for _ in neighbours[i]:
            arc_cells.append(node_cells[i])
    return np.asarray(arc_cells, dtype=int)


def balanced_arc_cells(n_arcs: int, k: int) -> np.ndarray:
    """Balanced contiguous partition of arcs into ``3^k`` cells."""
    n_cells = 3 ** k
    return (np.arange(n_arcs) * n_cells) // max(n_arcs, 1)


def cell_masses(amplitudes: np.ndarray, cells: np.ndarray, n_cells: int):
    weights = np.abs(amplitudes) ** 2
    masses = np.zeros(n_cells, dtype=float)
    np.add.at(masses, cells, weights)
    total = np.sum(masses)
    if total > 1e-15:
        masses = masses / total
    return masses


def renyi_fit(
    masses_by_k: Sequence[np.ndarray],
) -> dict:
    """Fit D1/D2 from cell masses at depths k = 1..K."""
    x = np.array([(k + 1) * np.log(3.0) for k in range(len(masses_by_k))])
    entropy = []
    log_z2 = []
    for masses in masses_by_k:
        p = masses[masses > 1e-15]
        entropy.append(float(-np.sum(p * np.log(p))))
        log_z2.append(float(np.log(np.sum(masses ** 2))))
    slope1, intercept1, r1, _, _ = stats.linregress(x, entropy)
    slope2, intercept2, r2, _, _ = stats.linregress(x, log_z2)
    d1 = float(slope1)
    d2 = float(-slope2)
    return {
        "D1": d1,
        "D2": d2,
        "delta_D": float(d1 - d2),
        "R2_D1": float(r1 ** 2),
        "R2_D2": float(r2 ** 2),
        "R2_min": float(min(r1 ** 2, r2 ** 2)),
        "entropy_by_k": entropy,
        "log_z2_by_k": log_z2,
    }


def _eigenstates(unitary: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(unitary)
    norms = np.linalg.norm(vectors, axis=0)
    vectors = vectors / np.maximum(norms, 1e-15)
    return vectors


def multifractal_distribution(
    unitary: np.ndarray,
    cell_assignments: Dict[int, np.ndarray],
    max_k: int = 4,
    permutation_seed: Optional[int] = None,
) -> dict:
    """D1/D2 distribution over all eigenstates of ``unitary``."""
    vectors = _eigenstates(unitary)
    n_states = vectors.shape[1]
    m = vectors.shape[0]
    if permutation_seed is not None:
        rng = np.random.default_rng(permutation_seed)
        permutation = rng.permutation(m)
        vectors = vectors[permutation, :]

    d1 = np.zeros(n_states)
    d2 = np.zeros(n_states)
    delta = np.zeros(n_states)
    r2 = np.zeros(n_states)
    for state in range(n_states):
        masses = []
        for k in range(1, max_k + 1):
            cells = cell_assignments[k]
            masses.append(
                cell_masses(vectors[:, state], cells, 3 ** k)
            )
        fit = renyi_fit(masses)
        d1[state] = fit["D1"]
        d2[state] = fit["D2"]
        delta[state] = fit["delta_D"]
        r2[state] = fit["R2_min"]
    return {
        "D1": d1,
        "D2": d2,
        "delta_D": delta,
        "R2": r2,
        "n_states": int(n_states),
        "median_D1": float(np.median(d1)),
        "median_D2": float(np.median(d2)),
        "median_delta_D": float(np.median(delta)),
        "median_R2": float(np.median(r2)),
    }


def bootstrap_median_ci(
    values: np.ndarray, n_resamples: int = 1000, seed: int = 42
) -> List[float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return [0.0, 0.0]
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = np.median(values[idx])
    return [
        float(np.percentile(samples, 2.5)),
        float(np.percentile(samples, 97.5)),
    ]


def multifractal_experiment(
    level: int = 5,
    coins: Sequence[str] = ("hadamard", "grover"),
    max_k: int = 4,
    seed: int = 42,
    triangular_n: int = 262,
) -> dict:
    """Run the IFS multifractality experiment and both null controls."""
    geometry = FractalRegistry.create(
        "sierpinski", level=level, route="ifs"
    )
    graph = GraphModel.from_geometry(geometry)
    positions = [node.position for node in geometry.nodes]
    n_edges = int(graph.adjacency.sum() / 2)
    m = 2 * n_edges
    cells = {
        k: sierpinski_arc_cells(graph, positions, k)
        for k in range(1, max_k + 1)
    }

    results = {
        "experiment": "ifs_multifractality",
        "level": int(level),
        "n": int(graph.adjacency.shape[0]),
        "edges": n_edges,
        "arc_dimension": m,
        "coins": {},
        "controls": {},
    }

    # Control graphs with 2|E| ~ 1458.
    config_graph = configuration_model(
        graph.degree.astype(int), np.random.default_rng(seed + 2)
    )
    triangular_graph = triangular_lattice(triangular_n)
    control_graphs = {
        "configuration_model": config_graph,
        "triangular_lattice": triangular_graph,
    }
    control_cells = {
        name: {
            k: balanced_arc_cells(
                2 * int(g.adjacency.sum() / 2), k
            )
            for k in range(1, max_k + 1)
        }
        for name, g in control_graphs.items()
    }

    for coin in coins:
        started = time.time()
        u = build_arc_operator(graph, coin=coin, dense=True).U
        main = multifractal_distribution(u, cells, max_k=max_k)

        permutation = multifractal_distribution(
            u, cells, max_k=max_k, permutation_seed=seed
        )

        control_results = {}
        for name, control_graph in control_graphs.items():
            control_u = build_arc_operator(
                control_graph, coin=coin, dense=True
            ).U
            control_results[name] = multifractal_distribution(
                control_u, control_cells[name], max_k=max_k
            )

        comparisons = {}
        for name, control in [
            ("permutation", permutation),
            *control_results.items(),
        ]:
            p_value = float(
                stats.mannwhitneyu(
                    main["delta_D"],
                    control["delta_D"],
                    alternative="two-sided",
                ).pvalue
            )
            comparisons[name] = {
                "median_delta_D": control["median_delta_D"],
                "median_D1": control["median_D1"],
                "median_D2": control["median_D2"],
                "median_R2": control["median_R2"],
                "ci95_delta_D": bootstrap_median_ci(
                    control["delta_D"], seed=seed
                ),
                "p_raw": p_value,
            }

        ci_main = bootstrap_median_ci(main["delta_D"], seed=seed)
        results["coins"][coin] = {
            "main": {
                "median_D1": main["median_D1"],
                "median_D2": main["median_D2"],
                "median_delta_D": main["median_delta_D"],
                "median_R2": main["median_R2"],
                "ci95_delta_D": ci_main,
                "n_states": main["n_states"],
            },
            "comparisons": comparisons,
            "seconds": round(time.time() - started, 2),
        }

    # BH-FDR across all (coin, null) comparisons.
    entries = []
    for coin in coins:
        for name, comp in results["coins"][coin]["comparisons"].items():
            entries.append((coin, name, comp["p_raw"]))
    p_values = np.array([entry[2] for entry in entries])
    order = np.argsort(p_values)
    m_tests = len(p_values)
    adjusted = np.empty(m_tests)
    running = 1.0
    for rank in range(m_tests - 1, -1, -1):
        idx = order[rank]
        value = p_values[idx] * m_tests / (rank + 1)
        running = min(running, value)
        adjusted[idx] = min(running, 1.0)
    for (coin, name, _), p_bh in zip(entries, adjusted):
        results["coins"][coin]["comparisons"][name]["p_bh"] = float(p_bh)

    # Verdict per coin.
    for coin in coins:
        main = results["coins"][coin]["main"]
        comparisons = results["coins"][coin]["comparisons"]
        ci_main = main["ci95_delta_D"]
        no_overlap = all(
            ci_main[0] > comp["ci95_delta_D"][1]
            or ci_main[1] < comp["ci95_delta_D"][0]
            for comp in comparisons.values()
        )
        significant = all(
            comp["p_bh"] < 1e-3 for comp in comparisons.values()
        )
        range_ok = (
            0.15 <= main["median_D2"] < main["median_D1"] <= 0.85
        )
        if (
            main["median_delta_D"] >= 0.10
            and range_ok
            and main["median_R2"] >= 0.98
            and no_overlap
            and significant
        ):
            verdict = "supported"
        elif main["median_delta_D"] < 0.05 or not no_overlap:
            verdict = "refuted"
        else:
            verdict = "inconclusive"
        results["coins"][coin]["verdict"] = verdict

    verdicts = [results["coins"][coin]["verdict"] for coin in coins]
    if all(v == "supported" for v in verdicts):
        overall = "supported"
    elif all(v == "refuted" for v in verdicts):
        overall = "refuted"
    else:
        overall = "inconclusive"
    results["overall_verdict"] = overall
    return results
