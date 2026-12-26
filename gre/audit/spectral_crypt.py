"""A priori spectral audit for quantum-walk hash-style (QWHF) pipelines.

The audit is deliberately *classical and local*: it builds the exact
flip-flop walk operator on the ``2|E|`` directed-edge subspace, computes
spectral descriptors **before** any message is hashed, and then checks
whether those descriptors predict empirical degradation on a controlled
message sample.

Pydantic models are versioned with ``schema_version = "1.0"``.
"""

from __future__ import annotations

import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg
import scipy.sparse
from pydantic import BaseModel, Field

from ..core.graph import GraphModel
from ..fractals.registry import FractalRegistry
from ..noise.enaqt import configuration_model
from ..simulation.arc_walk import (
    ArcOperator,
    _coin_block,
    arc_position_probabilities,
    build_arc_operator,
    grover_coin,
    unitary_chi_bar,
)

SCHEMA_VERSION = "1.0"
DEGENERACY_TOL = 1e-9
EXACT_DIAG_CAP = 500  # 2|E| <= 500


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class GraphSpec(BaseModel):
    name: str
    family: str
    n: int
    edges: int
    arc_dimension: int
    degree_sequence: List[int]
    is_control: bool = False


class CoinSpec(BaseModel):
    name: str
    family: str
    kind: str  # "mixing" | "phase_only"
    params: Dict[str, float] = Field(default_factory=dict)
    seed: Optional[int] = None


class RejectedCoin(BaseModel):
    coin: CoinSpec
    config_id: str
    reason: str = "REJECT_PHASE_ONLY"


class SpectralDescriptor(BaseModel):
    label: str
    chi_bar_norm: float
    degeneracy_fraction: float
    dimension: int


class InitialStateSensitivity(BaseModel):
    localized_vs_uniform_tv: float
    steps: int


class FastDescriptor(BaseModel):
    """O(nnz) descriptors that avoid full diagonalisation."""

    commutator_norm: float
    short_step_spread: float
    mean_entropy: float
    mean_participation_ratio: float
    steps: int
    n_states: int
    dimension: int


class EmpiricalMetrics(BaseModel):
    n_pairs: int
    message_length: int
    mean_tv: float
    avalanche_drop: float
    raw_collision_rate: float
    mean_h_inf: float
    max_h_inf: float
    entropy_drop: float
    degradation: float


class ConfigResult(BaseModel):
    config_id: str
    graph: GraphSpec
    coin0: CoinSpec
    coin1: CoinSpec
    spectral: Dict[str, SpectralDescriptor]
    initial_state_sensitivity: InitialStateSensitivity
    fast: Optional[FastDescriptor] = None
    empirical: Optional[EmpiricalMetrics] = None
    degradation: Optional[float] = None
    descriptor_only: bool = False
    notes: List[str] = Field(default_factory=list)


class CorrelationResult(BaseModel):
    descriptor: str
    rho: float
    p_raw: float
    p_bh: float
    significant: bool
    direction: str


class AuditReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    status: str = "experimental"
    seed: int
    execution: str = "classical_simulation"
    hardware_device: str = "none"
    entropy_estimator: str = "spatial_min_entropy_not_90B"
    measurement_clean: bool = True
    is_fallback: bool = False
    message_length: int
    n_pairs: int
    exact_diagonalization_cap: int
    graphs: List[GraphSpec]
    configs: List[ConfigResult]
    rejected: List[RejectedCoin]
    correlations: List[CorrelationResult]
    best_descriptor: Optional[str] = None
    best_rho: Optional[float] = None
    best_p_bh: Optional[float] = None
    alternation_effect: str = ""
    verdict: str = "inconclusive"
    verdict_reason: str = ""
    weak_configs: List[str] = Field(default_factory=list)
    strong_configs: List[str] = Field(default_factory=list)
    fast_detection_top10_overlap: float = 0.0
    controls_summary: Dict[str, Any] = Field(default_factory=dict)
    timings_seconds: Dict[str, float] = Field(default_factory=dict)
    valid_config_count: int = 0
    rejected_identical_count: int = 0
    fast_analysis: Dict[str, Any] = Field(default_factory=dict)
    fast_timings_seconds: Dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def cycle_graph(n: int) -> GraphModel:
    adjacency = np.zeros((n, n), dtype=float)
    for i in range(n):
        adjacency[i, (i + 1) % n] = 1.0
        adjacency[(i + 1) % n, i] = 1.0
    return GraphModel(adjacency=adjacency, laplacian=None)


def hanoi_graph(level: int) -> GraphModel:
    geometry = FractalRegistry.create(
        "sierpinski", level=level, route="hanoi"
    )
    return GraphModel.from_geometry(geometry)


def sierpinski_graph(level: int) -> GraphModel:
    geometry = FractalRegistry.create(
        "sierpinski", level=level, route="ifs"
    )
    return GraphModel.from_geometry(geometry)


def random_3_regular(n: int, seed: int) -> GraphModel:
    """Simple connected random 3-regular graph (configuration model)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(200):
        graph = configuration_model([3] * n, rng)
        degree = np.asarray(graph.degree, dtype=int)
        if np.all(degree == 3) and _is_connected(graph):
            return graph
        best = graph
    return best


def _is_connected(graph: GraphModel) -> bool:
    n = graph.adjacency.shape[0]
    if n == 0:
        return False
    neighbours = graph.adjacency_list()
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for other in neighbours[node]:
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return len(seen) == n


def build_audit_graphs(seed: int = 42) -> Dict[str, Tuple[GraphModel, bool]]:
    """Return ``{name: (graph, is_control)}`` for the audit."""
    return {
        "cycle_9": (cycle_graph(9), True),
        "cycle_16": (cycle_graph(16), True),
        "hanoi_9": (hanoi_graph(2), False),
        "hanoi_27": (hanoi_graph(3), False),
        "sierpinski_15": (sierpinski_graph(2), False),
        "sierpinski_42": (sierpinski_graph(3), False),
        "random3reg_16": (random_3_regular(16, seed + 11), True),
        "sierpinski_123": (sierpinski_graph(4), False),
    }


def graph_spec(name: str, graph: GraphModel, is_control: bool) -> GraphSpec:
    edges = int(graph.adjacency.sum() / 2)
    return GraphSpec(
        name=name,
        family=name.rsplit("_", 1)[0],
        n=int(graph.adjacency.shape[0]),
        edges=edges,
        arc_dimension=2 * edges,
        degree_sequence=sorted(int(d) for d in graph.degree),
        is_control=is_control,
    )


# ---------------------------------------------------------------------------
# Coin construction
# ---------------------------------------------------------------------------

def _blocks_for(
    graph: GraphModel,
    family: str,
    params: Dict[str, float],
    rng: Optional[np.random.Generator],
) -> List[np.ndarray]:
    degree = np.asarray(graph.degree, dtype=int)
    if family == "rotation":
        theta = float(params.get("theta", 0.0))
        return [
            scipy.linalg.expm(
                1j * theta * grover_coin(max(int(d), 1))
            )
            for d in degree
        ]
    if family == "haar":
        return [
            _coin_block("haar", max(int(d), 1), rng) for d in degree
        ]
    if family in ("hadamard", "grover", "golden", "silver", "bronze"):
        return [
            _coin_block(family, max(int(d), 1), rng) for d in degree
        ]
    raise ValueError(f"Unknown coin family: {family}")


def _classify_blocks(blocks: Sequence[np.ndarray]) -> str:
    """Return ``phase_only`` if every block is diagonal, else ``mixing``."""
    for block in blocks:
        if block.size <= 1:
            continue
        off_diagonal = block - np.diag(np.diag(block))
        if np.max(np.abs(off_diagonal)) > 1e-10:
            return "mixing"
    return "phase_only"


def _coin_spec(
    name: str,
    family: str,
    kind: str,
    params: Optional[Dict[str, float]] = None,
    seed: Optional[int] = None,
) -> CoinSpec:
    return CoinSpec(
        name=name,
        family=family,
        kind=kind,
        params=params or {},
        seed=seed,
    )


def _named_coin_pairs() -> List[Tuple[CoinSpec, CoinSpec]]:
    return [
        (
            _coin_spec("hadamard_0", "hadamard", "mixing"),
            _coin_spec("hadamard_1", "hadamard", "mixing"),
        ),
        (
            _coin_spec("grover_0", "grover", "mixing"),
            _coin_spec("grover_1", "grover", "mixing"),
        ),
        (
            _coin_spec("hadamard_0", "hadamard", "mixing"),
            _coin_spec("grover_1", "grover", "mixing"),
        ),
        (
            _coin_spec("grover_0", "grover", "mixing"),
            _coin_spec("hadamard_1", "hadamard", "mixing"),
        ),
        (
            _coin_spec(
                "rotation_0", "rotation", "mixing", {"theta": 0.3}
            ),
            _coin_spec(
                "rotation_1", "rotation", "mixing", {"theta": 2.1}
            ),
        ),
        (
            _coin_spec(
                "rotation_0", "rotation", "mixing", {"theta": 0.7}
            ),
            _coin_spec(
                "rotation_1", "rotation", "mixing", {"theta": 1.3}
            ),
        ),
    ]


def _haar_coin_pairs(
    n_pairs: int, seed: int
) -> List[Tuple[CoinSpec, CoinSpec]]:
    seeds = np.random.SeedSequence(seed).spawn(2 * n_pairs)
    pairs = []
    for k in range(n_pairs):
        seed0 = int(seeds[2 * k].generate_state(1)[0])
        seed1 = int(seeds[2 * k + 1].generate_state(1)[0])
        pairs.append(
            (
                _coin_spec(
                    f"haar_{2*k}",
                    "haar",
                    "mixing",
                    seed=seed0,
                ),
                _coin_spec(
                    f"haar_{2*k+1}",
                    "haar",
                    "mixing",
                    seed=seed1,
                ),
            )
        )
    return pairs


def _build_operator(
    graph: GraphModel, coin: CoinSpec, dense: bool = True
) -> Tuple[ArcOperator, str]:
    rng = (
        np.random.default_rng(coin.seed)
        if coin.seed is not None else None
    )
    blocks = _blocks_for(graph, coin.family, coin.params, rng)
    kind = _classify_blocks(blocks)
    op = build_arc_operator(
        graph,
        coin=coin.family,
        custom_coins=blocks,
        dense=dense,
    )
    op.coin_kind = kind
    return op, kind


# ---------------------------------------------------------------------------
# A priori spectral descriptors
# ---------------------------------------------------------------------------

def _initial_state(op: ArcOperator, kind: str) -> np.ndarray:
    state = np.zeros(op.dimension, dtype=complex)
    if kind == "uniform":
        state[:] = 1.0 / np.sqrt(op.dimension)
    else:
        indices = op.node_arcs[0]
        state[indices] = 1.0 / np.sqrt(len(indices))
    return state


def _position_probs(op: ArcOperator, state: np.ndarray) -> np.ndarray:
    probs = np.zeros(op.n, dtype=float)
    weights = np.abs(state) ** 2
    for i, indices in enumerate(op.node_arcs):
        if indices:
            probs[i] = float(np.sum(weights[indices]))
    total = np.sum(probs)
    if total > 1e-15:
        probs = probs / total
    return probs


def initial_state_sensitivity(
    op: ArcOperator, steps: int = 4
) -> float:
    localized = _initial_state(op, "localized")
    uniform = _initial_state(op, "uniform")
    for _ in range(steps):
        localized = op.U @ localized
        uniform = op.U @ uniform
    p_local = _position_probs(op, localized)
    p_uniform = _position_probs(op, uniform)
    return float(0.5 * np.sum(np.abs(p_local - p_uniform)))


def fast_descriptors(
    op0: ArcOperator,
    op1: ArcOperator,
    seed: int = 42,
    n_states: int = 16,
    steps: int = 5,
) -> FastDescriptor:
    """Compute two O(nnz) descriptors without diagonalisation.

    ``commutator_norm`` measures non-commutativity of the two per-bit
    operators.  ``short_step_spread`` applies the alternating word
    ``U0 U1 U0 U1 U0`` to sampled arc-basis states and measures the mean
    spatial entropy and participation ratio (normalised to ``[0, 1]``).
    """
    u0, u1 = op0.U, op1.U
    m = op0.dimension
    difference = u0 @ u1 - u1 @ u0
    if scipy.sparse.issparse(difference):
        frobenius = np.sqrt(np.sum(np.abs(difference.data) ** 2))
    else:
        frobenius = float(np.linalg.norm(difference))
    commutator_norm = float(frobenius / np.sqrt(max(m, 1)))

    rng = np.random.default_rng(seed)
    n_states = min(int(n_states), m)
    arcs = rng.choice(m, size=n_states, replace=False)
    entropies = []
    participation = []
    n = op0.n
    for arc in arcs:
        psi = np.zeros(m, dtype=complex)
        psi[int(arc)] = 1.0
        for k in range(steps):
            psi = (u0 if k % 2 == 0 else u1) @ psi
        probs = arc_position_probabilities(op0, psi)
        total = float(np.sum(probs))
        if total > 1e-15:
            probs = probs / total
        p = probs[probs > 1e-15]
        entropies.append(float(-np.sum(p * np.log2(p))))
        participation.append(
            float(1.0 / np.sum(probs ** 2)) if np.sum(probs ** 2) > 0
            else 0.0
        )
    mean_entropy = float(np.mean(entropies)) if entropies else 0.0
    mean_participation = (
        float(np.mean(participation)) if participation else 0.0
    )
    log_n = float(np.log2(n)) if n > 1 else 1.0
    spread = 0.5 * (mean_entropy / log_n) + 0.5 * (
        mean_participation / max(n, 1)
    )
    return FastDescriptor(
        commutator_norm=commutator_norm,
        short_step_spread=float(spread),
        mean_entropy=mean_entropy,
        mean_participation_ratio=mean_participation,
        steps=int(steps),
        n_states=int(n_states),
        dimension=int(m),
    )



def spectral_descriptors(
    op0: ArcOperator,
    op1: ArcOperator,
) -> Dict[str, SpectralDescriptor]:
    unitaries = {
        "U0": op0.U,
        "U1": op1.U,
        "U0U1": op0.U @ op1.U,
        "U1U0": op1.U @ op0.U,
    }
    result = {}
    for label, unitary in unitaries.items():
        descriptor = unitary_chi_bar(
            unitary,
            op0.node_arcs,
            op0.n,
            degeneracy_tol=DEGENERACY_TOL,
        )
        result[label] = SpectralDescriptor(
            label=label,
            chi_bar_norm=descriptor["chi_bar_norm"],
            degeneracy_fraction=descriptor["degeneracy_fraction"],
            dimension=descriptor["dimension"],
        )
    return result


# ---------------------------------------------------------------------------
# Empirical message validation
# ---------------------------------------------------------------------------

def empirical_metrics(
    op0: ArcOperator,
    op1: ArcOperator,
    message_length: int,
    n_pairs: int,
    rng: np.random.Generator,
) -> EmpiricalMetrics:
    """Simulate 1-bit message pairs and measure avalanche/collision/entropy."""
    messages = rng.integers(0, 2, size=(n_pairs, message_length))
    partners = messages.copy()
    flip_positions = rng.integers(0, message_length, size=n_pairs)
    partners[np.arange(n_pairs), flip_positions] ^= 1
    all_messages = np.vstack([messages, partners])

    m = op0.dimension
    states = np.zeros((m, 2 * n_pairs), dtype=complex)
    start = op0.node_arcs[0]
    states[start, :] = 1.0 / np.sqrt(len(start))

    u0, u1 = op0.U, op1.U
    for k in range(message_length):
        bits = all_messages[:, k]
        mask0 = bits == 0
        if np.any(mask0):
            states[:, mask0] = u0 @ states[:, mask0]
        if np.any(~mask0):
            states[:, ~mask0] = u1 @ states[:, ~mask0]

    probabilities = np.abs(states) ** 2
    n = op0.n
    node_probs = np.zeros((n, 2 * n_pairs), dtype=float)
    for i, indices in enumerate(op0.node_arcs):
        if indices:
            node_probs[i] = np.sum(probabilities[indices], axis=0)
    totals = np.sum(node_probs, axis=0, keepdims=True)
    node_probs = node_probs / np.maximum(totals, 1e-15)

    tv = 0.5 * np.sum(
        np.abs(node_probs[:, :n_pairs] - node_probs[:, n_pairs:]),
        axis=0,
    )
    mean_tv = float(np.mean(tv))
    collision = float(np.mean(tv < 1e-9))
    max_probs = np.max(node_probs, axis=0)
    h_inf = -np.log2(np.maximum(max_probs, 1e-300))
    mean_h_inf = float(np.mean(h_inf))
    max_h_inf = float(np.log2(n)) if n > 1 else 0.0
    avalanche_drop = float(1.0 - mean_tv)
    entropy_drop = (
        float(1.0 - mean_h_inf / max_h_inf) if max_h_inf > 0 else 0.0
    )
    degradation = float(
        np.mean([avalanche_drop, entropy_drop, collision])
    )
    return EmpiricalMetrics(
        n_pairs=n_pairs,
        message_length=message_length,
        mean_tv=mean_tv,
        avalanche_drop=avalanche_drop,
        raw_collision_rate=collision,
        mean_h_inf=mean_h_inf,
        max_h_inf=max_h_inf,
        entropy_drop=entropy_drop,
        degradation=degradation,
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for i in range(m - 1, -1, -1):
        value = ranked[i] * m / (i + 1)
        running = min(running, value)
        adjusted[order[i]] = min(running, 1.0)
    return adjusted


def _spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    import warnings

    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return 0.0, 1.0
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spearmanr(x, y)
    if not np.isfinite(result.statistic):
        return 0.0, 1.0
    return float(result.statistic), float(result.pvalue)


def bootstrap_abs_rho(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap 95 % CI for ``|Spearman rho|`` (1000 resamples)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 4:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        rho, _ = _spearman(x[idx], y[idx])
        if np.isfinite(rho):
            samples.append(abs(rho))
    if not samples:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    return {
        "mean": float(np.mean(samples)),
        "ci95": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "n": int(len(samples)),
    }


def stratified_spearman(
    configs: Sequence[ConfigResult],
    values: Sequence[float],
    degradations: Sequence[float],
) -> dict:
    """Spearman rho per graph and the sample-size-weighted mean."""
    groups: Dict[str, List[int]] = {}
    for index, config in enumerate(configs):
        groups.setdefault(config.graph.name, []).append(index)
    per_graph = {}
    weighted_sum = 0.0
    weight_total = 0
    for graph_name, indices in groups.items():
        if len(indices) < 3:
            continue
        x = [values[i] for i in indices]
        y = [degradations[i] for i in indices]
        rho, p_value = _spearman(x, y)
        per_graph[graph_name] = {
            "rho": float(rho),
            "p_raw": float(p_value),
            "n": len(indices),
        }
        weighted_sum += rho * len(indices)
        weight_total += len(indices)
    return {
        "per_graph": per_graph,
        "weighted_mean_rho": (
            float(weighted_sum / weight_total) if weight_total else 0.0
        ),
        "total_n": int(weight_total),
    }


def top10_overlap(
    descriptor_values: Sequence[float],
    degradations: Sequence[float],
    rho: float,
) -> float:
    """Fraction of empirical top-10 configurations in descriptor top-10."""
    if len(descriptor_values) < 10:
        return 0.0
    descriptor_rank = _rank(descriptor_values)
    empirical_rank = _rank(degradations)
    if rho < 0:
        descriptor_rank = -descriptor_rank
    desc_top = set(np.argsort(-descriptor_rank)[:10].tolist())
    emp_top = set(np.argsort(-empirical_rank)[:10].tolist())
    return float(len(desc_top & emp_top) / len(desc_top))


def _descriptor_vectors(
    configs: Sequence[ConfigResult],
) -> Dict[str, List[float]]:
    vectors: Dict[str, List[float]] = {
        "chi_U0": [],
        "chi_U1": [],
        "chi_U0U1": [],
        "chi_U1U0": [],
        "deg_U0": [],
        "deg_U1": [],
        "deg_U0U1": [],
        "deg_U1U0": [],
        "chi_static_mean": [],
        "chi_word_mean": [],
        "deg_static_mean": [],
        "deg_word_mean": [],
        "chi_word_max": [],
        "deg_word_max": [],
        "initial_state_sensitivity": [],
    }
    for config in configs:
        spectral = config.spectral
        chi = {
            key: spectral[key].chi_bar_norm
            for key in ("U0", "U1", "U0U1", "U1U0")
        }
        deg = {
            key: spectral[key].degeneracy_fraction
            for key in ("U0", "U1", "U0U1", "U1U0")
        }
        vectors["chi_U0"].append(chi["U0"])
        vectors["chi_U1"].append(chi["U1"])
        vectors["chi_U0U1"].append(chi["U0U1"])
        vectors["chi_U1U0"].append(chi["U1U0"])
        vectors["deg_U0"].append(deg["U0"])
        vectors["deg_U1"].append(deg["U1"])
        vectors["deg_U0U1"].append(deg["U0U1"])
        vectors["deg_U1U0"].append(deg["U1U0"])
        vectors["chi_static_mean"].append(
            0.5 * (chi["U0"] + chi["U1"])
        )
        vectors["chi_word_mean"].append(
            0.5 * (chi["U0U1"] + chi["U1U0"])
        )
        vectors["deg_static_mean"].append(
            0.5 * (deg["U0"] + deg["U1"])
        )
        vectors["deg_word_mean"].append(
            0.5 * (deg["U0U1"] + deg["U1U0"])
        )
        vectors["chi_word_max"].append(
            max(chi["U0U1"], chi["U1U0"])
        )
        vectors["deg_word_max"].append(
            max(deg["U0U1"], deg["U1U0"])
        )
        vectors["initial_state_sensitivity"].append(
            config.initial_state_sensitivity.localized_vs_uniform_tv
        )
    return vectors


def _rank(values: Sequence[float]) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(values))


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def run_spectral_audit(
    seed: int = 42,
    n_pairs: int = 1000,
    message_length: int = 16,
    haar_coin_pairs: int = 15,
    empirical_graph_names: Optional[Sequence[str]] = None,
    descriptor_only_graph_names: Optional[Sequence[str]] = None,
    compute_slow_descriptors: bool = True,
) -> AuditReport:
    """Run the complete a priori audit.

    Empirical graphs are deliberately small (``2|E| <= 162``) so 1000
    message pairs fit comfortably in the CPU budget.  ``sierpinski_123``
    (``2|E| = 486``) is included as a descriptor-only graph to exercise the
    exact-diagonalisation cap of 500 without paying the message cost.
    """
    started = time.time()
    graphs = build_audit_graphs(seed=seed)
    graph_specs = {
        name: graph_spec(name, graph, is_control)
        for name, (graph, is_control) in graphs.items()
    }

    if empirical_graph_names is None:
        empirical_graph_names = [
            "cycle_16",
            "hanoi_9",
            "hanoi_27",
            "sierpinski_15",
            "sierpinski_42",
            "random3reg_16",
        ]
    if descriptor_only_graph_names is None:
        descriptor_only_graph_names = ["sierpinski_123"]

    coin_pairs = _named_coin_pairs()
    coin_pairs.extend(_haar_coin_pairs(haar_coin_pairs, seed))

    configs: List[ConfigResult] = []
    rejected: List[RejectedCoin] = []
    rejected_identical_count = 0
    fast_total_seconds = 0.0

    t0 = time.time()
    for graph_name in list(empirical_graph_names) + list(
        descriptor_only_graph_names
    ):
        graph, is_control = graphs[graph_name]
        descriptor_only = graph_name in descriptor_only_graph_names
        for coin0, coin1 in coin_pairs:
            config_id = f"{graph_name}|{coin0.name}|{coin1.name}"
            fast_started = time.perf_counter()
            # Sparse fast path first: reject phase-only / identical coins
            # before paying for dense spectral descriptors.
            op0_sparse, kind0 = _build_operator(
                graph, coin0, dense=False
            )
            op1_sparse, kind1 = _build_operator(
                graph, coin1, dense=False
            )
            if kind0 == "phase_only" or kind1 == "phase_only":
                rejected.append(
                    RejectedCoin(
                        coin=coin0 if kind0 == "phase_only" else coin1,
                        config_id=config_id,
                        reason="REJECT_PHASE_ONLY",
                    )
                )
                fast_total_seconds += time.perf_counter() - fast_started
                continue
            difference = op0_sparse.U - op1_sparse.U
            if scipy.sparse.issparse(difference):
                identity_gap = float(
                    np.sqrt(np.sum(np.abs(difference.data) ** 2))
                )
            else:
                identity_gap = float(np.linalg.norm(difference))
            if identity_gap < 1e-12:
                rejected.append(
                    RejectedCoin(
                        coin=coin1,
                        config_id=config_id,
                        reason="REJECT_IDENTICAL_COINS",
                    )
                )
                rejected_identical_count += 1
                fast_total_seconds += time.perf_counter() - fast_started
                continue
            # Exact diagonalisation cap; descriptor-only / cap guard.
            if op0_sparse.dimension > EXACT_DIAG_CAP:
                rejected.append(
                    RejectedCoin(
                        coin=coin0,
                        config_id=config_id,
                        reason="REJECT_EXACT_DIAG_CAP_EXCEEDED",
                    )
                )
                fast_total_seconds += time.perf_counter() - fast_started
                continue

            fast = fast_descriptors(
                op0_sparse, op1_sparse, seed=seed
            )
            fast_total_seconds += time.perf_counter() - fast_started

            if compute_slow_descriptors:
                op0, _ = _build_operator(graph, coin0, dense=True)
                op1, _ = _build_operator(graph, coin1, dense=True)
                spectral = spectral_descriptors(op0, op1)
                sensitivity = InitialStateSensitivity(
                    localized_vs_uniform_tv=initial_state_sensitivity(
                        op0, 4
                    ),
                    steps=4,
                )
            else:
                spectral = {}
                sensitivity = InitialStateSensitivity(
                    localized_vs_uniform_tv=0.0, steps=0
                )
            config = ConfigResult(
                config_id=config_id,
                graph=graph_specs[graph_name],
                coin0=coin0,
                coin1=coin1,
                spectral=spectral,
                initial_state_sensitivity=sensitivity,
                fast=fast,
                descriptor_only=descriptor_only,
                notes=(
                    ["descriptor_only_2E_486"]
                    if descriptor_only else []
                ),
            )
            configs.append(config)
    descriptor_time = time.time() - t0

    # Rejection probe: purely diagonal / metallic coins must be rejected
    # before any message simulation (they do not mix).
    for graph_name in empirical_graph_names:
        graph, _ = graphs[graph_name]
        probe = CoinSpec(
            name="golden_phase_only",
            family="golden",
            kind="phase_only",
        )
        _, kind = _build_operator(graph, probe)
        if kind == "phase_only":
            rejected.append(
                RejectedCoin(
                    coin=probe,
                    config_id=f"{graph_name}|golden_phase_only",
                    reason="REJECT_PHASE_ONLY",
                )
            )

    # Empirical validation on the non-descriptor-only configs.
    t0 = time.time()
    for config in configs:
        if config.descriptor_only:
            continue
        graph, _ = graphs[config.graph.name]
        op0, _ = _build_operator(graph, config.coin0)
        op1, _ = _build_operator(graph, config.coin1)
        rng = np.random.default_rng(
            seed + 1 + (zlib.crc32(config.config_id.encode()) % 100000)
        )
        metrics = empirical_metrics(
            op0, op1, message_length, n_pairs, rng
        )
        config.empirical = metrics
        config.degradation = metrics.degradation
    empirical_time = time.time() - t0

    empirical_configs = [c for c in configs if c.empirical is not None]
    degradations = [c.degradation for c in empirical_configs]
    correlations: List[CorrelationResult] = []
    best = None
    alternation_effect = "skipped (fast-only run)"
    slow_top10_overlap = 0.0
    if compute_slow_descriptors:
        vectors = _descriptor_vectors(empirical_configs)
        raw_p = []
        for name, values in vectors.items():
            rho, p_value = _spearman(values, degradations)
            raw_p.append((name, rho, p_value))
        adjusted = bh_fdr([p for _, _, p in raw_p])
        for (name, rho, p_value), p_bh in zip(raw_p, adjusted):
            significant = bool(abs(rho) >= 0.65 and p_bh < 0.01)
            correlations.append(
                CorrelationResult(
                    descriptor=name,
                    rho=rho,
                    p_raw=float(p_value),
                    p_bh=float(p_bh),
                    significant=significant,
                    direction="positive" if rho >= 0 else "negative",
                )
            )

        significant = [c for c in correlations if c.significant]
        if significant:
            best = max(significant, key=lambda c: abs(c.rho))
        else:
            best = max(
                correlations, key=lambda c: abs(c.rho)
            ) if correlations else None

        # Alternation effect: do word descriptors retain the static signal?
        static_best = max(
            (
                c for c in correlations
                if c.descriptor.startswith(("chi_static", "deg_static"))
            ),
            key=lambda c: abs(c.rho),
            default=None,
        )
        word_best = max(
            (
                c for c in correlations
                if c.descriptor.startswith(("chi_word", "deg_word"))
            ),
            key=lambda c: abs(c.rho),
            default=None,
        )
        if static_best and word_best:
            if abs(word_best.rho) >= 0.65 and abs(static_best.rho) >= 0.65:
                alternation_effect = (
                    "word descriptors retain the signal "
                    f"(static |rho|={abs(static_best.rho):.3f}, "
                    f"word |rho|={abs(word_best.rho):.3f})"
                )
            elif abs(static_best.rho) >= 0.65:
                alternation_effect = (
                    "alternation removes the static-degeneracy signal "
                    f"(static |rho|={abs(static_best.rho):.3f}, "
                    f"word |rho|={abs(word_best.rho):.3f})"
                )
            else:
                alternation_effect = (
                    "no strong static signal to preserve "
                    f"(static |rho|={abs(static_best.rho):.3f}, "
                    f"word |rho|={abs(word_best.rho):.3f})"
                )
        else:
            alternation_effect = "insufficient descriptors"

        # Slow descriptor top-10 overlap, for reference only.
        if best is not None and empirical_configs:
            descriptor_values = vectors[best.descriptor]
            descriptor_rank = _rank(descriptor_values)
            empirical_rank = _rank(degradations)
            if best.rho < 0:
                descriptor_rank = -descriptor_rank
            desc_top = set(
                np.argsort(-descriptor_rank)[:10].tolist()
            )
            emp_top = set(np.argsort(-empirical_rank)[:10].tolist())
            if desc_top:
                slow_top10_overlap = len(desc_top & emp_top) / len(
                    desc_top
                )

    # Weak / strong configurations by empirical degradation.
    ordered = sorted(
        empirical_configs,
        key=lambda c: c.degradation,
        reverse=True,
    )
    weak = [c.config_id for c in ordered[:5]]
    strong = [c.config_id for c in ordered[-5:]]

    # ------------------------------------------------------------------
    # Phase 2b: fast O(nnz) descriptors on the U0 != U1 subset
    # ------------------------------------------------------------------
    fast_descriptor_values = {
        "commutator_norm": [
            c.fast.commutator_norm for c in empirical_configs
        ],
        "short_step_spread": [
            c.fast.short_step_spread for c in empirical_configs
        ],
    }
    fast_rows = {}
    raw_fast_p = []
    for name, values in fast_descriptor_values.items():
        rho, p_value = _spearman(values, degradations)
        raw_fast_p.append((name, rho, p_value))
    fast_adjusted = bh_fdr([p for _, _, p in raw_fast_p])
    for (name, rho, p_value), p_bh in zip(raw_fast_p, fast_adjusted):
        values = fast_descriptor_values[name]
        bootstrap = bootstrap_abs_rho(
            values, degradations, n_resamples=1000, seed=seed
        )
        stratified = stratified_spearman(
            empirical_configs, values, degradations
        )
        overlap = top10_overlap(values, degradations, rho)
        fast_rows[name] = {
            "rho": float(rho),
            "p_raw": float(p_value),
            "p_bh": float(p_bh),
            "direction": "positive" if rho >= 0 else "negative",
            "bootstrap_abs_rho": bootstrap,
            "stratified": stratified,
            "top10_overlap": float(overlap),
            "fast_seconds": float(fast_total_seconds),
            "empirical_seconds": float(empirical_time),
            "faster_than_empirical": bool(
                fast_total_seconds < empirical_time
            ),
        }
        fast_rows[name]["strict_supported"] = bool(
            bootstrap["ci95"][0] > 0.65
            and overlap >= 0.70
            and fast_total_seconds < empirical_time
        )

    if fast_rows:
        best_fast_name = max(
            fast_rows, key=lambda name: abs(fast_rows[name]["rho"])
        )
        best_fast = fast_rows[best_fast_name]
    else:
        best_fast_name = None
        best_fast = None

    # Bootstrap for the best slow descriptor as a reference.
    slow_best_bootstrap = None
    if best is not None:
        slow_best_bootstrap = bootstrap_abs_rho(
            vectors[best.descriptor], degradations, 1000, seed
        )

    fast_analysis = {
        "status": "experimental",
        "subset": "U0 != U1 (REJECT_IDENTICAL_COINS removed)",
        "valid_config_count": len(empirical_configs),
        "rejected_identical_count": int(rejected_identical_count),
        "descriptors": fast_rows,
        "best_fast_descriptor": best_fast_name,
        "best_fast_rho": best_fast["rho"] if best_fast else None,
        "best_fast_bootstrap_ci95": (
            best_fast["bootstrap_abs_rho"]["ci95"]
            if best_fast else None
        ),
        "best_fast_top10_overlap": (
            best_fast["top10_overlap"] if best_fast else None
        ),
        "fast_total_seconds": float(fast_total_seconds),
        "empirical_seconds": float(empirical_time),
        "fast_faster_than_empirical": bool(
            fast_total_seconds < empirical_time
        ),
        "slow_best_descriptor": best.descriptor if best else None,
        "slow_best_rho": best.rho if best else None,
        "slow_best_bootstrap_ci95": (
            slow_best_bootstrap["ci95"]
            if slow_best_bootstrap else None
        ),
        "strict_rule": (
            "supported only if a fast descriptor has bootstrap 95 % "
            "lower bound of |rho| > 0.65, top-10 overlap >= 0.70, and "
            "fast CPU time < empirical CPU time"
        ),
    }

    # Controls summary.
    controls_summary: Dict[str, Any] = {}
    for group_name, predicate in (
        (
            "cycles",
            lambda c: c.graph.name.startswith("cycle"),
        ),
        (
            "random_3_regular",
            lambda c: c.graph.name.startswith("random3reg"),
        ),
        (
            "haar_coins",
            lambda c: c.coin0.family == "haar"
            or c.coin1.family == "haar",
        ),
    ):
        group = [c for c in empirical_configs if predicate(c)]
        if group:
            controls_summary[group_name] = {
                "count": len(group),
                "mean_degradation": float(
                    np.mean([c.degradation for c in group])
                ),
                "mean_avalanche_drop": float(
                    np.mean([c.empirical.avalanche_drop for c in group])
                ),
                "mean_collision_rate": float(
                    np.mean(
                        [c.empirical.raw_collision_rate for c in group]
                    )
                ),
            }

    if best_fast is not None and best_fast["strict_supported"]:
        verdict = "supported"
        verdict_reason = (
            f"{best_fast_name} has bootstrap 95 % lower bound of |rho|="
            f"{best_fast['bootstrap_abs_rho']['ci95'][0]:.3f} > 0.65, "
            f"top-10 overlap={best_fast['top10_overlap']:.2f} >= 0.70, "
            f"and fast CPU {fast_total_seconds:.2f}s < empirical "
            f"{empirical_time:.2f}s."
        )
    elif best_fast is not None and abs(best_fast["rho"]) < 0.65:
        verdict = "refuted"
        verdict_reason = (
            f"best fast descriptor {best_fast_name} has |rho|="
            f"{abs(best_fast['rho']):.3f} < 0.65 on U0 != U1; the "
            "a priori auditor does not survive the confounder removal."
        )
    elif best_fast is not None:
        verdict = "inconclusive"
        verdict_reason = (
            f"best fast descriptor {best_fast_name} has |rho|="
            f"{abs(best_fast['rho']):.3f} but bootstrap 95 % lower "
            f"bound={best_fast['bootstrap_abs_rho']['ci95'][0]:.3f}, "
            f"top-10 overlap={best_fast['top10_overlap']:.2f}, "
            f"fast CPU={fast_total_seconds:.2f}s vs empirical "
            f"{empirical_time:.2f}s; the strict supported rule is not met."
        )
    else:
        verdict = "refuted"
        verdict_reason = "no valid fast-descriptor configurations."

    timings = {
        "descriptors_seconds": round(descriptor_time, 3),
        "empirical_seconds": round(empirical_time, 3),
        "fast_descriptors_seconds": round(fast_total_seconds, 3),
        "total_seconds": round(time.time() - started, 3),
    }
    return AuditReport(
        schema_version=SCHEMA_VERSION,
        status="experimental",
        seed=seed,
        message_length=message_length,
        n_pairs=n_pairs,
        exact_diagonalization_cap=EXACT_DIAG_CAP,
        graphs=[graph_specs[name] for name in graphs],
        configs=configs,
        rejected=rejected,
        correlations=correlations,
        best_descriptor=best.descriptor if best else None,
        best_rho=best.rho if best else None,
        best_p_bh=best.p_bh if best else None,
        alternation_effect=alternation_effect,
        verdict=verdict,
        verdict_reason=verdict_reason,
        weak_configs=weak,
        strong_configs=strong,
        fast_detection_top10_overlap=float(slow_top10_overlap),
        controls_summary=controls_summary,
        timings_seconds=timings,
        valid_config_count=len(empirical_configs),
        rejected_identical_count=int(rejected_identical_count),
        fast_analysis=fast_analysis,
        fast_timings_seconds={
            "fast_descriptors_seconds": round(fast_total_seconds, 3),
            "empirical_seconds": round(empirical_time, 3),
        },
    )
