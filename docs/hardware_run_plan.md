# Hardware Run Plan: Manual Local Submission

## Overview

Staged circuits for manual submission to `aer_simulator` and `hardware`. Review `staged/hardware_run_plan/` before running any job submit commands.

After execution:
1. Copy results into `staged/hardware_run_plan/` manually
2. Add `staged_hardware` to `SOURCES` in `scripts/import_hardware_jobs.py`
3. Run `python scripts/import_hardware_jobs.py --source staged_hardware`
4. Run `python scripts/compute_lambda2_from_counts.py` to backfill λ₂
5. Re-run corpus bridge comparison

## Circuit Inventory

| Route | Level | Backend | Qubits | Depth | QASM File | Shot Count |
|---|---|---|---|---|---|---|
| hanoi | 4 | hardware_a | 128 | 11 | `hanoi-L4-hardware_a.qasm` | 8192 |
| hanoi | 4 | hardware_b | 128 | 11 | `hanoi-L4-hardware_b.qasm` | 8192 |
| hanoi | 5 | hardware_a | 256 | 11 | `hanoi-L5-hardware_a.qasm` | 8192 |
| hanoi | 5 | hardware_b | 256 | 11 | `hanoi-L5-hardware_b.qasm` | 8192 |
| pascal_mod2 | 4 | hardware_a | 128 | 11 | `pascal_mod2-L4-hardware_a.qasm` | 8192 |
| pascal_mod2 | 4 | hardware_b | 128 | 11 | `pascal_mod2-L4-hardware_b.qasm` | 8192 |
| pascal_mod2 | 5 | hardware_a | 256 | 11 | `pascal_mod2-L5-hardware_a.qasm` | 8192 |
| pascal_mod2 | 5 | hardware_b | 256 | 11 | `pascal_mod2-L5-hardware_b.qasm` | 8192 |
| rule90 | 4 | hardware_a | 32 | 11 | `rule90-L4-hardware_a.qasm` | 8192 |
| rule90 | 4 | hardware_b | 32 | 11 | `rule90-L4-hardware_b.qasm` | 8192 |
| rule90 | 5 | hardware_a | 64 | 11 | `rule90-L5-hardware_a.qasm` | 8192 |
| rule90 | 5 | hardware_b | 64 | 11 | `rule90-L5-hardware_b.qasm` | 8192 |

## Compiler Metadata (Expected Values)

| Route | Level | Graph Nodes | Graph Edges | Avg Degree | λ₂ (spectral gap) | λ₂/λ₃ spacing | Attractor Label |
|---|---|---|---|---|---|---|---|
| hanoi | 4 | 81 | ~195 | ~4.82 | **0.435** (outlier) | TBD | TBD |
| hanoi | 5 | 243 | TBD | TBD | TBD | TBD | TBD |
| pascal_mod2 | 4 | 83 | TBD | TBD | TBD | TBD | TBD |
| pascal_mod2 | 5 | 251 | TBD | TBD | TBD | TBD | TBD |
| rule90 | 4 | 81 | TBD | TBD | TBD | TBD | TBD |
| rule90 | 5 | 241 | TBD | TBD | TBD | TBD | TBD |

> **Note:** λ₂ and attractor values are compiler-predicted from the contraction-index graph. Hardware results will populate the "TBD" cells. The hanoi L4 λ₂=0.435 is a structural outlier (>12× corpus median). Flag it in any analysis writeup.

## Submission Commands

Submit one job at a time via a local Qiskit workflow:

```bash
# Example: hanoi L4 on aer_simulator
python -c "from qiskit import qasm3, transpile; from qiskit.providers.basic_provider import BasicProvider; qc = qasm3.load('staged/hardware_run_plan/hanoi-L4-hardware_a.qasm'); backend = BasicProvider().get_backend('basic_simulator'); print(backend.run(transpile(qc, backend), shots=8192).result().get_counts())"
```

The staged QASM files are backend-agnostic. Run them on `aer_simulator` when Aer is installed, or on `basic_simulator` for a local smoke test.

## Calibration Snapshots

| Backend | Calibration Snapshot ID |
|---|---|
| hardware_a | `cal-hardware-a-20260423` |
| hardware_b | `cal-hardware-b-20260305` |

Record the actual calibration snapshot ID from the job result's provenance after execution. These stubs are approximations based on last-known dates.

## Hypothesis

`sierpinski_depth_invariant`: The spectral gap (λ₂) and attractor signature of a fractal quantum walk are determined by the underlying graph topology (route), not the recursion depth (level). At same route, level 4 and level 5 circuits should produce statistically indistinguishable λ₂ and attractor outcomes. Different routes (hanoi, pascal_mod2, rule90) at the same level should produce measurably different signatures.

This is the "depth invariance" hypothesis: a test of whether the compiler's graph abstraction captures the physically relevant structure across recursion depths.
