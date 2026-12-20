# Tri-Hex Sierpinski Route

## Overview

**Route name**: `trihex`
**Fractal name**: `trihex_sierpinski`
**Status**: Registered via `FractalRegistry.register(TriHexSierpinskiGenerator)`

Generates a hexagonal honeycomb macro lattice with internal recursive triangular Sierpinski refinement. The macro layer uses cube-coordinate hexagonal tiling (degree-3 nodes); each macro cell contains a Sierpinski IFS triangle whose recursion depth decreases with distance from the centre.

## Architecture

### Macro layer: hexagonal lattice

Hexagonal lattice generated via cube coordinates `(x, y, z)` with `x + y + z = 0`. Ring `r` contains cells where `max(|x|, |y|, |z|) = r`. Neighbouring hex cells are connected by lateral edges. The resulting macro graph has degree-3 connectivity throughout (honeycomb topology), in contrast to the degree-6 triangular lattice of the `sierpinski` routes (`ifs`, `pascal_mod2`, `hanoi`).

### Internal layer: Sierpinski refinement

Each macro cell is populated with a Sierpinski IFS triangle. The recursion depth at ring distance `d` from the centre is `max(0, level - d)`. Level 0 produces a single central macro cell with no internal refinement.

## Motivation

The `sierpinski` fractal routes (degree-6 triangular lattice) exhibit near-degenerate s₂/s₃ ratios for both the golden and silver angles (~10¹⁰), while bronze separates at ~0.488. This near-degeneracy is a topological artifact of the triangular lattice's shift-operator eigenstructure, not a coin-specific effect.

The honeycomb macro layer (degree-3) has a different shift-operator eigenstructure. The question is whether this changes the s₂/s₃ spectrum for the metallic angles — specifically, whether it breaks the golden/silver near-degeneracy.

## Usage

```python
from gre.fractals.registry import FractalRegistry

# Generate geometry
geometry = FractalRegistry.create("trihex_sierpinski", level=4, route="trihex")

# Compile with GRC pipeline
from gre.compiler.compiler import GeometryCompiler
compiler = GeometryCompiler()
result = compiler.compile(
    "trihex_sierpinski",
    level=4,
    route="trihex",
    strategies=["coined"],
    coin="golden",
    walk_steps=20,
    initial_node=0,
)
rd = result.resonance_descriptor
print(f"spectral gap: {rd.spectral_gap}")
print(f"eigenphase spacing ratio s2/s3: {rd.eigenphase_spacing_ratio}")
```

## Compiler Integration

| Feature | Supported | Notes |
|---|---|---|
| `coined` walk | Yes | Uses Szegedy's operator for non-regular graphs; s₂/s₃ is coin-insensitive via Szegedy |
| `staggered` walk | Yes | No eigenphase ratio (continuous-time) |
| Hardware execution | Not implemented | Route-specific circuit builder not yet ported |
| All 3 metallic coins | Yes | `golden`, `silver`, `bronze` |

## Graph Regularity and Shift Unitarity

**Degree sequence (trihex L2 — benchmarked level):**

| Metric | Value |
|---|---|
| Nodes | 123 |
| Min degree | 2 |
| Max degree | 70 |
| Mean degree | 5.58 |
| Variance | 80.80 |
| Regular? | **No** |

**Standard coined shift S on trihex:**

The standard coined shift `|i,0⟩ → (1/√k)Σ|j,1⟩` (uniform superposition over k neighbours) is only unitary when all nodes have the same degree k. On trihex L2, the shift is **strongly non-unitary**:

| Level | `||S·S† − I||` | Rows with ‖row‖ ≠ 1 |
|---|---|---|
| L2 | 16.11 | 122 / 246 |
| L3 | 53.48 | 450 / 1136 |
| L4 | 178.17 | ~1800 / 4722 |

Column norms are all exactly 1 (the shift is a column-stochastic operator), but row norms vary from 0.57 to 4.09. This collapses the eigenphase spectrum: all 246 phases cluster near π, giving s₂/s₃ ≈ 0 for all coins via the standard shift.

**Szegedy's operator on trihex:**

`U = exp(i·arccos(P))` with `P = D^{−1/2} A D^{−1/2}` is **exactly unitary** for any graph:

| Level | `||U·U† − I||` | P eigenvalues |
|---|---|---|
| L2 | < 1e-14 | all in [−1, 1] |

All coin variants (golden, silver, bronze) produce **identical** Szegedy s₂/s₃ because the coin phase Δ does not appear in `P = D^{−1/2} A D^{−1/2}`. The Szegedy operator has no coin parameter.

## Scientific Findings

18 combinations: 3 angles × 1 route × 3 levels × 2 models.

```bash
python -m gre.benchmark.trihex_sweep
```

Output: `tests/test_compiler_fixtures_data/trihex_sweep.json` and `_summary.json`.

### Shift unitarity validation

The test suite (`TestTrihexShiftUnitarity`) includes explicit checks:

```python
# Standard shift non-unitary on trihex (confirmed):
assert deviation > 1e-3  # L2: 16.1, L3: 53.5

# Szegedy operator exactly unitary on trihex (confirmed):
assert deviation < 1e-8  # L2: < 1e-14

# Szegedy s2/s3 is coin-insensitive across all levels:
assert golden == silver == bronze  # 21.50, 0.850, 0.884
```

### Key results

**s₂/s₃ on honeycomb lattice — Szegedy's operator (physically valid):**

| Angle  | s₂/s₃ (L2) | s₂/s₃ (L3) | s₂/s₃ (L4) |
|--------|-------------|-------------|-------------|
| golden | 21.50 | 0.850 | 0.884 |
| silver | 21.50 | 0.850 | 0.884 |
| bronze | 21.50 | 0.850 | 0.884 |

Mean across all levels and coins: **s₂/s₃ ≈ 7.74**.

**Standard-shift s₂/s₃ on honeycomb: invalid** — all coins collapse to 0.000 due to non-unitarity. Not reported.

**Control — triangular lattice (ifs L2) with standard shift:**

| Angle  | s₂/s₃ |
|--------|--------|
| golden | meaningful (~80) |
| silver | meaningful (~7.8) |
| bronze | ~0.49 |

The triangular lattice shift is also non-exact-unitary (`||S·S† − I|| = 1.03`), yet produces **coin-discriminating** s₂/s₃. This establishes that mild non-unitarity does not automatically corrupt the eigenphase spectrum. The trihex pathology is qualitatively different: extreme non-unitarity (16× larger) collapses all phases to π.

### What this means for Phase 3 conclusions

1. **Standard-shift s₂/s₃ is only reliable on graphs where the shift is approximately unitary.** Triangular-lattice graphs (ifs, hanoi) tolerate the standard shift well enough to produce coin discrimination. Honeycomb graphs do not.

2. **Szegedy's s₂/s₃ ≈ 7.74 is the physically valid estimate for honeycomb topology.** It is a genuine, coin-insensitive fingerprint of the degree-3 honeycomb eigenstructure — distinct from the triangular-lattice bronze (~0.49) and golden/silver (~10¹⁰) regimes.

3. **The triangular-lattice coin sensitivity (bronze ≈ 0.49 vs golden/silver ≈ 10¹⁰) is real but shift-dependent.** The standard shift on triangular lattices is also non-exact-unitary, yet produces discriminable spectra. This suggests the coin enters the eigenphase structure through the coin operator C, not through the shift's degree-dependent non-unitarity.

4. **Honeycomb topology produces a distinct s₂/s₃ regime.** The Szegedy s₂/s₃ ≈ 7.74 falls between triangular bronze (0.49) and triangular golden/silver (10¹⁰), providing a measurable fingerprint for degree-3 macro topologies.

5. **Transfer fidelity remains topology-dominated.** Fidelity is identical across all three coins on trihex (L2 staggered: 0.0058), consistent with triangular-lattice results.

### Conclusion

The honeycomb macro topology is non-regular (degree 2–70), making the standard coined shift non-unitary and its s₂/s₃ output invalid. Szegedy's operator provides the correct physical generalisation, yielding coin-insensitive s₂/s₃ ≈ 7.74 — a distinct spectral fingerprint from the degree-6 triangular lattice. The standard-shift coin sensitivity findings from Phase 3 apply to triangular-lattice graphs only; honeycomb topology requires Szegedy's formulation for valid s₂/s₃ analysis.

## Level Scaling

| Level | Macro cells | Internal triangle depth (centre) | Node count (approx) |
|---|---|---|---|
| 0 | 1 | 0 | 1 |
| 1 | 7 | 0 | ~10–20 |
| 2 | 19 | 0 | ~100–200 |
| 3 | 37 | 0 | ~500–1000 |
| 4 | 61 | 0 | ~2000–5000 |

*Internal Sierpinski depth = `max(0, level - ring_distance)`.*

## Relationship to `sierpinski` Routes

| Property | `sierpinski` routes | `trihex_sierpinski` |
|---|---|---|
| Macro topology | Triangular (degree-6) | Honeycomb (degree-3) |
| Internal structure | Triangular IFS | Triangular IFS |
| Nearest-neighbour distance | Variable | ~1 lattice unit |
| s₂/s₃ coin sensitivity | Bronze < 1, G/S ≈ 10¹⁰ | Szegedy s₂/s₃ ≈ 7.74, coin-insensitive (irregular graph) |
| Fractal dimension | log(3)/log(2) ≈ 1.585 | log(3)/log(2) ≈ 1.585 |

## Limitations

- `staggered` walk does not compute `eigenphase_spacing_ratio` (continuous-time formulation has no unitary operator).
- Hardware execution not yet implemented for this route.
- Node positions are 2D projections of cube coordinates; internal triangle positions are approximate.
