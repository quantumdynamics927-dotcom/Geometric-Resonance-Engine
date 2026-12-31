# Geometric Resonance Engine

A classical CPU toolkit for quantum walks on fractal graphs and for
reproducible spectral experiments. It builds exact graph walk operators on
the directed-edge subspace, computes spectral diagnostics, and runs
falsifiable numerical checks with fixed seeds and saved reports.

The project is research software, not a production cryptographic library.
It does not claim a hardware advantage and it does not ship a physical-device
pipeline.

## What it is

- Exact coined walks on any graph, built on the `2|E|` directed arcs with no
  padding states (`gre.simulation.arc_walk`).
- A spectral-decimation catalog for the Sierpinski gasket and stable
  degeneracy/localization metrics.
- A small open-system simulator for position-basis dephasing and
  ENAQT-style transport checks.
- A versioned audit module (`gre.audit`, **experimental**) that compares
  a-priori spectral descriptors with empirical degradation.
- Reproducible experiment runners that write JSON and a self-contained
  Plotly report under `out/`.

## What it is not

- It is not a proof of quantum advantage.
- It is not a certified random-number generator. The metric
  `spatial_min_entropy_not_90B` is an internal diagnostic and is **not**
  NIST SP 800-90B.
- It is not a hardware control package. Everything here is local classical
  simulation.

## Install

```bash
pip install geometric-resonance-engine
```

Requires Python 3.10+, NumPy, SciPy, Pydantic, Plotly, and (for optional
circuit emission) Qiskit.

## Quick start

```python
import numpy as np
from gre.fractals.registry import FractalRegistry
from gre.core.graph import GraphModel
from gre.simulation.arc_walk import build_arc_operator, arc_chi_bar

geometry = FractalRegistry.create("sierpinski", level=2, route="ifs")
graph = GraphModel.from_geometry(geometry)

op = build_arc_operator(graph, coin="grover")
print("arc dimension:", op.dimension)          # exactly 2|E|
print("unitary:", np.allclose(op.U @ op.U.conj().T, np.eye(op.dimension)))

descriptor = arc_chi_bar(op)
print("chi_bar_norm:", descriptor["chi_bar_norm"])
```

## Experiments

```bash
python -m gre.benchmark.phase1
python -m gre.benchmark.phase2_audit
python -m gre.benchmark.phase3_peierls_multifractal
python -m gre.benchmark.phase4_ctqw_vs_dtqw
python -m gre.benchmark.phase5_fractal_modes
```

Outputs are written to `out/`:

- `gre_phase1_results.json` and `gre_phase1_report.html`
- `gre_phase2_audit_results.json` and `gre_phase2_audit_report.html`
- `gre_phase3_peierls_multifractal.json` and `gre_phase3_report.html`
- `phase4_ctqw_vs_dtqw.json`
- `phase5_fractal_modes.json`

All runners use seed 42, report `execution: "classical_simulation"` and
`hardware_device: "none"`, and keep the experiment verdicts in the JSON.

| Phase | Experiment | Verdict |
| --- | --- | --- |
| 1 | spectral decimation / ENAQT | decimation supported; ENAQT refuted |
| 2 | a-priori spectral audit | inconclusive |
| 3 | Peierls / IFS multifractality | Peierls refuted; multifractality inconclusive/refuted |
| 4 | CTQW vs DTQW Cesàro | `supported_geometry` (finite-window check inconclusive) |
| 5 | CTQW spectral modes vs degree-matched nulls | `exact_symmetry_peak` |

Corrected IFS Sierpiński node counts for `L2–L6`: **15 / 42 / 123 / 366 /
1095**.

### Public metric (0.6.0)

The public metric is `I(T1,T2)`, the exact uniform average of the CTQW
transition probability over the declared window `[T1,T2]`:

```
Pbar_ij = sum_{k,l} Re[w(E_k - E_l)] v_k(i) v_k(j) v_l(i) v_l(j)
w(D)    = (exp(-i D T2) - exp(-i D T1)) / (-i D (T2 - T1)),  w(0) = 1
I       = ||Pbar||_F^2 / N
```

Eigenvalues are not grouped and no tolerance is used. The default window is
`[10/sigma, 100/sigma]` for a diagonal disorder of strength `sigma`. For
large `N` the exact kernel is `O(N^4)`; `method="direct"` uses 2000 uniform
times and reports its standard error.

Measured ratios over the control ensemble (diagonal disorder, `sigma=1e-6`;
99 controls for gasket/tetra/K4/grid and 8B, 20 for 8C):

| Family | N | Disorder | Window | Ratio to control |
| --- | ---: | --- | --- | ---: |
| gasket2d L5 | 366 | diagonal | [1e7, 1e8] | 6.38 |
| tetra3d L4 | 514 | diagonal | [1e7, 1e8] | 10.62 |
| K4 tree | 514 | diagonal | [1e7, 1e8] | 65.67 |
| 8B block chains/trees (4 variants) | 496–501 | diagonal | [1e7, 1e8] | 5.31–39.04 |
| 8C mixed/alternating blocks (4 variants) | 246–1005 | diagonal | [1e7, 1e8] | 36.39–150.90 |
| square grid 16×32 | 512 | diagonal | [1e7, 1e8] | 1.02 |

Across the windows `[T, 10T]` with `T = 1e7 … 1e12`, the ratios stay in
5.95–6.38 (gasket), 8.56–10.62 (tetra), 5.31–39.04 (8B) and 1.02 (grid).
The infinite-window limit is reliable for every graph (smallest adjacent
gap 5.54e-12, above 1e-13). The corresponding verdict labels are
`exact_symmetry_peak` for gasket/tetra and `small_separator_plateau` for the
8B/8C block networks.

### Phase 4 — CTQW vs DTQW

Cesàro-limit ratio `R_5_2 = I(L5)/I(L2)` on the corrected IFS gasket, with
30 degree-matched connected null graphs per level:

| model | `R_5_2` Sierpiński | null mean |
| --- | ---: | ---: |
| CTQW, `L_norm` | 0.3912 | 0.0347 |
| CTQW, `L = D - A` | 0.4921 | 0.0320 |
| DTQW, Hadamard | 0.1510 | 0.0376 |

`p_BH_FDR = 0.0323` for both primary contrasts; the cycle margin
(`R_5_2 > 1.5 R_cycle`) and the `tol = 1e-9/1e-11` stability check pass.
Verdict: `supported_geometry`.

The finite-window convergence check on `[2*diam, 10*diam]` is
`inconclusive`: for DTQW-Hadamard at L5 (`N=366`, `2|E|=1458`, `diam=32`,
`10*diam=320`) the window ends below the spectral/Heisenberg time and the
window-averaged total-variation distance to Cesàro is about 25 %, above the
preregistered 2 %. CTQW-`L_norm` is marginal at about 3.7 %.

### Phase 5 — CTQW spectral modes

CT-Lnorm (`L_norm`, `N x N`) with `eps = 1e-7`, `K = 5` diagonal
perturbation seeds and 30 degree-matched nulls per fractal size. Vicsek is
the acyclic `f = 3` tree at `N = 16, 64, 256` with exact, rejection-free
Prüfer nulls. Sierpiński uses the corrected IFS ladder `N = 15, 42, 123,
366` with connected configuration-model nulls; the open square lattice
(`N = 16, 64, 256`) is the `d_s = 2` reference.

| family | `R = I(N_max)/I(N_min)` | null mean | `p` | `q_BH` | `alpha` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vicsek (`N=16 -> 256`) | 0.3106 | 0.3278 | 0.645 | 0.645 | -0.4218 |
| Sierpiński (`N=15 -> 366`) | 0.1991 | 0.0348 | 0.0323 | 0.0645 | -0.4985 |
| square grid (`N=16 -> 256`) | 0.0537 | — | — | — | -1.0548 |

The perturbation gate (`eps < 0.01 Delta_min` and real splitting above
`1e-12`) passes for every family and null at `eps = 1e-7`.

Sierpiński beats 30/30 nulls (p = 1/31 = 0.03226), but its q_BH over m = 2 is 0.06452 because Vicsek fails against the Prüfer trees: M = 30 sets an empirical floor of 1/31.

The monotone exponent order holds
(`-0.4218 > -0.4985 > -1.0548 <= 0`), but the primary verdict is
`exact_symmetry_peak` (Phase-5 legacy classifier). The independent CT-Lcomb block and the exact
finite-time `T_5%` scaling (slope `0.41`, `r^2 = 0.85`, sublinear in
`1/Delta_min`) are in the JSON and do not enter the verdict.

## Experimental status

`gre.audit` is **experimental**. Its spectral descriptors are useful for
ranking weak configurations, but the Phase-2b strict criterion is not met by
the current fast descriptors (the top-10 overlap is below 0.70). Do not treat
the audit as a cryptographic guarantee.

The padded `N * max(degree)` coined walk in
`gre.simulation.quantum_walk.QuantumWalkSimulator.coined_walk` is deprecated.
New code should use `gre.simulation.arc_walk`.

## License

AGPL-3.0-only, with an optional commercial license described in `LICENSING.md`.
