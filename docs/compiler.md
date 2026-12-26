# Geometric Resonance Compiler

The compiler turns a fractal geometry into a graph, a walk result, spectral
descriptors, symmetry sectors, and (optionally) a circuit artifact.

```python
from gre.compiler.compiler import GeometryCompiler

compiler = GeometryCompiler()
result = compiler.compile(
    "sierpinski",
    level=3,
    route="ifs",
    strategies=["staggered"],
    emit_circuits=False,
)
print(result.resonance_descriptor.spectral_gap)
```

## Notes

- `sierpinski` route `ifs` levels 2-6 have 15 / 42 / 123 / 366 / 1095
  vertices.
- The padded `coined` walk is deprecated. For exact coined walks use
  `gre.simulation.arc_walk`, which acts on the `2|E|` directed arcs.
- `eigenphase_spacing_ratio` (`s2/s3`) is marked unstable when the eigenphase
  degeneracy fraction is positive. Do not interpret `s2/s3` without checking
  `degeneracy_fraction` / `eigenphase_stability`.
- `spatial_min_entropy_not_90B` is an internal diagnostic, not a NIST
  SP 800-90B estimator.
