# Trihex Sierpinski route

`trihex_sierpinski` combines a honeycomb macro layer with internal
Sierpinski refinement. It is available through
`FractalRegistry.create("trihex_sierpinski", level=..., route="trihex")`.

## Status

The route is provided for structural exploration. Earlier claims that a
particular metallic coin produces a stable near-Poisson spacing signature are
withdrawn: with the repaired unitary arc-space operator the phase-only
metallic coins are highly degenerate and `s2/s3` is not a stable coin
fingerprint.

Use `gre.simulation.arc_walk` for coined walks and inspect
`degeneracy_fraction` before interpreting any spacing ratio.
