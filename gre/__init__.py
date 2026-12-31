"""Geometric Resonance Engine — fractal geometry as physical-information architecture."""

__version__ = "0.6.0"

from gre.core.circuit import CircuitMeta, CircuitModel
from gre.core.geometry import Edge, GeometryMeta, GeometryModel, Node
from gre.core.graph import GraphModel
from gre.engine import GeometricResonanceEngine
from gre.fractals.registry import FractalRegistry
from gre.metrics.time_window import (
    VERDICT_EXACT_SYMMETRY_PEAK,
    VERDICT_SMALL_SEPARATOR_PLATEAU,
    VERDICT_STATES,
    default_window,
    metric_I_inf,
    metric_I_time_window,
    min_level_gap,
    pbar_time_window,
    window_kernel,
)
from gre.metrics.time_window import metric_I as time_window_metric_I
from gre.simulation.entropy import (
    conditional_entropy_region,
    shannon_entropy,
    topological_entropy,
    von_neumann_entropy,
)
from gre.simulation.quantum_walk import QuantumWalkSimulator, WalkResult

__all__ = [  # noqa: RUF022 - grouped intentionally
    "__version__",
    # Core
    "GeometryModel", "Node", "Edge", "GeometryMeta",
    "GraphModel",
    "CircuitModel", "CircuitMeta",
    # Fractals
    "FractalRegistry",
    # Simulation
    "QuantumWalkSimulator", "WalkResult",
    "shannon_entropy", "von_neumann_entropy",
    "topological_entropy", "conditional_entropy_region",
    # Engine
    "GeometricResonanceEngine",
    # Public time-window metric (0.6.0)
    "VERDICT_EXACT_SYMMETRY_PEAK",
    "VERDICT_SMALL_SEPARATOR_PLATEAU",
    "VERDICT_STATES",
    "default_window",
    "time_window_metric_I",
    "metric_I_time_window",
    "metric_I_inf",
    "min_level_gap",
    "pbar_time_window",
    "window_kernel",
]
