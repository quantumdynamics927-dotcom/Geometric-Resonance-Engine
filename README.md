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
python -m pip install -e ".[dev]"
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
python3.12 -m gre.benchmark.phase1
python3.12 -m gre.benchmark.phase2_audit
python3.12 -m gre.benchmark.phase3_peierls_multifractal
```

Outputs are written to `out/`:

- `gre_phase1_results.json` and `gre_phase1_report.html`
- `gre_phase2_audit_results.json` and `gre_phase2_audit_report.html`
- `gre_phase3_peierls_multifractal.json` and `gre_phase3_report.html`

All runners use seed 42, report `execution: "classical_simulation"` and
`hardware_device: "none"`, and keep the experiment verdicts in the JSON.

## Experimental status

`gre.audit` is **experimental**. Its spectral descriptors are useful for
ranking weak configurations, but the Phase-2b strict criterion is not met by
the current fast descriptors (the top-10 overlap is below 0.70). Do not treat
the audit as a cryptographic guarantee.

The padded `N * max(degree)` coined walk in
`gre.simulation.quantum_walk.QuantumWalkSimulator.coined_walk` is deprecated.
New code should use `gre.simulation.arc_walk`.

## License

From version 0.3.0 the project is licensed under **AGPL-3.0-only**.

A separate commercial license is available only for closed-source or
SaaS use that cannot comply with the AGPL. For research, open-source, and
AGPL-compatible use, the AGPL terms apply. Contact the maintainers through
the repository Issues page for commercial licensing.
