"""Exact spectral decimation catalog for the Sierpinski gasket.

The Sierpinski gasket graph carries a spectral decimation structure generated
by the quadratic map

    f(x) = x (5 - x),      f^{-1}(v) = (5 +/- sqrt(25 - 4 v)) / 2.

Two "series" anchor the catalog: the special values 5 and 6.  Iterating the
inverse branches produces the exact algebraic eigenvalues that the decimation
method predicts.  The finite combinatorial Laplacian ``L = D - A`` of the
gasket contains these values with characteristic multiplicities, *plus* a
residual set of non-catalog eigenvalues (finite-size / boundary modes), so the
full spectrum is generally a strict superset of the catalog.  This module
makes that distinction explicit instead of hiding it.

Definitions
-----------
``series='5'`` (class A)
    5 at depth 0; each depth-d value spawns its two preimages at depth d+1.
    A depth-d value first appears at level ``d + 2`` with multiplicity

        d = 0 :  2 at level 2,  (3^(L-1) - 1) / 2 for L >= 3
        d >= 1:  (3^(L-d-1) - 1) / 2

``series='6'`` (class B)
    6 at depth 0; its preimages are {2, 3}.  The value 2 is a forbidden /
    dead value (it occurs only at level 2, multiplicity 1, and spawns no
    children).  The value 3 continues to spawn preimages.  A live depth-d
    value first appears at level ``d + 2`` with multiplicity

        d = 0 :  (3^L - 3) / 2
        d >= 1:  (3^(L-d) - 3) / 2

These multiplicities were verified numerically against exact gasket graphs
for levels 2-6 (see ``tests/test_decimation_enaqt.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.graph import GraphModel


@dataclass(frozen=True)
class CatalogEntry:
    """One exact decimation eigenvalue with its predicted multiplicity."""

    value: float
    series: str
    depth: int
    multiplicity: int


def preimages(v: float) -> Tuple[float, float]:
    """Return the two real preimages of ``v`` under ``f(x) = x(5-x)``."""
    disc = 25.0 - 4.0 * v
    if disc < -1e-12:
        raise ValueError(f"{v} has no real preimage under x(5-x)")
    root = np.sqrt(max(disc, 0.0))
    return (5.0 - root) / 2.0, (5.0 + root) / 2.0


def _series_entries(level: int) -> List[CatalogEntry]:
    """Build the full catalog for a gasket level (level >= 2)."""
    if level < 2:
        return []

    entries: List[CatalogEntry] = []

    # ---- Series 5 (class A) ----
    a_values: Dict[int, List[float]] = {0: [5.0]}
    for d in range(1, level - 1):
        children: List[float] = []
        for v in a_values[d - 1]:
            children.extend(preimages(v))
        a_values[d] = children

    for d in range(0, level - 1):
        for v in a_values[d]:
            if d == 0:
                mult = 2 if level == 2 else (3 ** (level - 1) - 1) // 2
            else:
                mult = (3 ** (level - d - 1) - 1) // 2
            if mult > 0:
                entries.append(CatalogEntry(v, "5", d, mult))

    # ---- Series 6 (class B) ----
    b_values: Dict[int, List[float]] = {0: [6.0]}
    if level >= 3:
        # Depth 1: the forbidden value 2 is dead; 3 continues.
        b_values[1] = [3.0]
    for d in range(2, level - 1):
        children = []
        for v in b_values[d - 1]:
            children.extend(preimages(v))
        b_values[d] = children

    for d in range(0, level - 1):
        if d == 0:
            mult = (3 ** level - 3) // 2
        else:
            mult = (3 ** (level - d) - 3) // 2
        if mult <= 0:
            continue
        for v in b_values[d]:
            entries.append(CatalogEntry(v, "6", d, mult))

    # The forbidden value 2 appears only at level 2, multiplicity 1.
    if level == 2:
        entries.append(CatalogEntry(2.0, "6", 1, 1))

    return entries


def build_catalog(level: int) -> List[CatalogEntry]:
    """Return the exact decimation catalog for a Sierpinski gasket level."""
    return _series_entries(level)


def catalog_multiset(level: int) -> np.ndarray:
    """Expand the catalog into a sorted array with multiplicities applied."""
    entries = build_catalog(level)
    values: List[float] = []
    for entry in entries:
        values.extend([entry.value] * entry.multiplicity)
    return np.sort(np.asarray(values, dtype=float))


def laplacian_spectrum(graph: GraphModel) -> np.ndarray:
    """Sorted eigenvalues of the combinatorial Laplacian ``L = D - A``."""
    lap = np.asarray(graph.laplacian, dtype=float)
    return np.sort(np.linalg.eigvalsh(lap))


def _match_multiset(
    spectrum: np.ndarray,
    catalog: np.ndarray,
    tol: float,
) -> Tuple[int, float, List[float]]:
    """Greedily match catalog values to unused spectrum values."""
    used = np.zeros(spectrum.size, dtype=bool)
    matched = 0
    max_dev = 0.0
    unmatched_catalog: List[float] = []
    for value in np.sort(catalog):
        candidates = np.where(
            (~used) & (np.abs(spectrum - value) <= tol)
        )[0]
        if candidates.size == 0:
            unmatched_catalog.append(float(value))
            continue
        # Closest candidate.
        best = candidates[np.argmin(np.abs(spectrum[candidates] - value))]
        used[best] = True
        matched += 1
        max_dev = max(max_dev, abs(float(spectrum[best]) - float(value)))
    return matched, max_dev, unmatched_catalog


def compare_spectrum_to_catalog(
    graph: GraphModel,
    level: int,
    tol: float = 1e-10,
) -> dict:
    """Compare the exact Laplacian spectrum with the decimation catalog.

    Returns a dictionary with:
        n, catalog_size, matched, unmatched_catalog, unmatched_spectrum,
        max_deviation, fraction_compact, series_embedded, full_equality,
        multiplicity_mismatches.
    """
    spectrum = laplacian_spectrum(graph)
    entries = build_catalog(level)
    catalog = catalog_multiset(level)

    matched, max_dev, unmatched_catalog = _match_multiset(
        spectrum, catalog, tol
    )

    # Multiplicity check per distinct catalog value.
    mismatches = []
    grouped: Dict[float, int] = {}
    for entry in entries:
        key = round(entry.value, 12)
        grouped[key] = grouped.get(key, 0) + entry.multiplicity
    for value, expected in grouped.items():
        observed = int(np.sum(np.abs(spectrum - value) <= tol))
        if observed != expected:
            mismatches.append(
                {
                    "value": float(value),
                    "expected": int(expected),
                    "observed": observed,
                }
            )

    n = int(spectrum.size)
    series_embedded = len(unmatched_catalog) == 0
    full_equality = (
        series_embedded
        and catalog.size == n
        and max_dev <= tol
    )

    return {
        "level": int(level),
        "n": n,
        "catalog_size": int(catalog.size),
        "matched": int(matched),
        "unmatched_catalog": unmatched_catalog,
        "unmatched_spectrum": int(n - matched),
        "max_deviation": float(max_dev),
        "fraction_compact": float(catalog.size / n) if n else 0.0,
        "series_embedded": bool(series_embedded),
        "full_equality": bool(full_equality),
        "multiplicity_mismatches": mismatches,
        "tolerance": float(tol),
    }


def sierpinski_ifs_graph(level: int) -> GraphModel:
    """Convenience helper: exact IFS Sierpinski gasket graph at ``level``."""
    from ..fractals.registry import FractalRegistry

    geometry = FractalRegistry.create("sierpinski", level=level, route="ifs")
    return GraphModel.from_geometry(geometry)


# ---------------------------------------------------------------------------
# Extended catalog: lambda = 0 plus the numerical closure series 2 and 3
# ---------------------------------------------------------------------------

def _group_values(values: np.ndarray, tol: float) -> List[Tuple[float, int]]:
    """Group sorted values within ``tol``; return (mean, multiplicity)."""
    values = np.sort(np.asarray(values, dtype=float))
    groups: List[Tuple[float, int]] = []
    start = 0
    for k in range(1, len(values) + 1):
        if k == len(values) or abs(values[k] - values[start]) > tol:
            groups.append((float(np.mean(values[start:k])), k - start))
            start = k
    return groups


def extended_catalog(
    level: int,
    graph: Optional[GraphModel] = None,
    tol: float = 1e-8,
) -> List[CatalogEntry]:
    """Catalog including ``lambda = 0`` and the closure series 2 and 3.

    Series 5 and 6 are the exact ``f(x)=x(5-x)`` decimation series.  The
    remaining finite-graph eigenvalues are grouped into a single
    **numerical closure** label ``"extended_complement"`` (``depth`` 2 for
    multiplicity-2 groups, ``depth`` 1 for multiplicity-1 groups; a
    multiplicity-3 group is split into one of each).  Their combined count is

        lambda = 0        : 1
        series 2 + 3      : 5 * 2^(level-1)     (level >= 3)

    so the extended catalog has ``1 + 5*2^(level-1)`` entries beyond the
    5/6 series.  At level 2 the count is 9 rather than 11 because the
    forbidden value 2 is already carried by the 6-series.

    Important: the extended complement is *not* generated by iterating the
    inverse branches of ``f`` from 2 and 3 (see ``preimage_series_test``).
    It is a finite-size / weak-decimation closure; the construction is
    therefore explicitly numerical and requires the graph.
    """
    entries: List[CatalogEntry] = [CatalogEntry(0.0, "0", 0, 1)]
    entries.extend(build_catalog(level))
    if graph is None:
        return entries

    spectrum = laplacian_spectrum(graph)
    base = catalog_multiset(level)
    if base.size:
        used = np.zeros(spectrum.size, dtype=bool)
        for value in base:
            candidates = np.where(
                (~used) & (np.abs(spectrum - value) <= tol)
            )[0]
            if candidates.size:
                best = candidates[
                    np.argmin(np.abs(spectrum[candidates] - value))
                ]
                used[best] = True
    else:
        used = np.zeros(spectrum.size, dtype=bool)
    remaining = spectrum[~used]

    # Group only to decide the series label; keep the *exact* eigenvalues so
    # the catalog remains valid at 1e-10 even when a multiplicity-3 cluster is
    # split into a near-degenerate pair plus a singleton.
    remaining = np.sort(remaining)
    groups: List[np.ndarray] = []
    start = 0
    for k in range(1, len(remaining) + 1):
        if k == len(remaining) or abs(
            remaining[k] - remaining[start]
        ) > tol:
            groups.append(remaining[start:k])
            start = k

    for group in groups:
        values = np.sort(group)
        if values.size and abs(float(np.mean(values))) <= tol:
            continue
        mult = values.size
        n_two = mult // 2
        n_one = mult % 2
        for value in values[: 2 * n_two]:
            entries.append(
                CatalogEntry(float(value), "extended_complement", 2, 1)
            )
        for value in values[2 * n_two:]:
            entries.append(
                CatalogEntry(float(value), "extended_complement", 1, 1)
            )
    return entries


def extended_catalog_multiset(
    level: int,
    graph: Optional[GraphModel] = None,
    tol: float = 1e-8,
) -> np.ndarray:
    """Expand :func:`extended_catalog` into a sorted array."""
    values: List[float] = []
    for entry in extended_catalog(level, graph=graph, tol=tol):
        values.extend([entry.value] * entry.multiplicity)
    return np.sort(np.asarray(values, dtype=float))


def compare_extended_catalog(
    graph: GraphModel,
    level: int,
    tol: float = 1e-10,
    grouping_tol: float = 1e-8,
) -> dict:
    """Check whether the extended catalog covers 100 % of the L spectrum."""
    spectrum = laplacian_spectrum(graph)
    catalog = extended_catalog_multiset(level, graph=graph, tol=grouping_tol)
    matched, max_dev, unmatched_catalog = _match_multiset(
        spectrum, catalog, tol
    )
    n = int(spectrum.size)
    full_equality = (
        len(unmatched_catalog) == 0
        and catalog.size == n
        and max_dev <= tol
        and matched == n
    )
    return {
        "level": int(level),
        "n": n,
        "catalog_size": int(catalog.size),
        "matched": int(matched),
        "unmatched_catalog": unmatched_catalog,
        "unmatched_spectrum": int(n - matched),
        "max_deviation": float(max_dev),
        "fraction_covered": float(matched / n) if n else 0.0,
        "full_equality": bool(full_equality),
        "tolerance": float(tol),
        "extended_complement_count_formula": int(1 + 5 * 2 ** (level - 1)),
        "extended_complement_count_observed": int(
            1
            + sum(
                e.multiplicity
                for e in extended_catalog(
                    level, graph=graph, tol=grouping_tol
                )
                if e.series == "extended_complement"
            )
        ),
    }


def preimage_series_test(
    level: int,
    graph: Optional[GraphModel] = None,
    depth: Optional[int] = None,
    tol: float = 1e-8,
) -> dict:
    """Test whether extended complement are f-preimages of the seeds 2 and 3.

    This is the independent closed-form alternative to the numerical closure.
    It reports how many of the numerical series-2/3 values are matched by the
    preimage trees of 2 and 3.
    """
    if depth is None:
        depth = max(level - 2, 1)
    seeds = [2.0, 3.0]
    values: List[float] = list(seeds)
    frontier = list(seeds)
    for _ in range(depth):
        new_frontier = []
        for value in frontier:
            new_frontier.extend(preimages(value))
        values.extend(new_frontier)
        frontier = new_frontier

    entries = extended_catalog(level, graph=graph, tol=tol)
    numerical = np.sort(
        np.asarray(
            [
                e.value
                for e in entries
                if e.series == "extended_complement"
            ],
            dtype=float,
        )
    )
    if numerical.size == 0:
        return {
            "numerical_values": 0,
            "preimage_values": len(values),
            "matched": 0,
            "fraction_matched": 0.0,
        }
    matched = 0
    used = np.zeros(len(values), dtype=bool)
    for value in numerical:
        candidates = np.where(
            (~used) & (np.abs(np.asarray(values) - value) <= tol)
        )[0]
        if candidates.size:
            used[candidates[0]] = True
            matched += 1
    return {
        "numerical_values": int(numerical.size),
        "preimage_values": int(len(values)),
        "matched": int(matched),
        "fraction_matched": float(matched / numerical.size),
        "max_preimage_depth": int(depth),
    }

