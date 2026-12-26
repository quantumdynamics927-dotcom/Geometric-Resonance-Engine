# Changelog

## 0.4.0

### Added

- `gre.benchmark.phase4_ctqw_vs_dtqw`: preregistered CTQW vs DTQW comparison
  on the corrected Sierpinski IFS graphs (L2-L5), with 30 degree-matched
  connected configuration-model nulls per level, cycle controls, exact
  Cesàro limits, finite-window convergence checks, BH-FDR, and bootstrap CIs.
- `tests/test_phase4_ctqw_vs_dtqw.py`.

### Results

- Cesàro `R_5_2 = I(L5)/I(L2)`: CTQW-`L_norm` 0.3912 (null mean 0.0347);
  CTQW-`L = D - A` 0.4921 (0.0320); DTQW-Hadamard 0.1510 (0.0376).
- `p_BH_FDR = 0.0323` for both primary contrasts; verdict
  `supported_geometry`.
- The finite-window `[2*diam, 10*diam]` check is `inconclusive`:
  DTQW-Hadamard at L5 (`N=366`, `2|E|=1458`, `diam=32`, `10*diam=320`) does
  not reach the preregistered 2 % threshold (~25 % window-averaged total
  variation); CTQW-`L_norm` is marginal at ~3.7 %.

### Changed

- Version bumped to 0.4.0.

## 0.3.0

### Breaking changes

- **Sierpinski IFS vertex counts corrected.** The IFS deduplication key now
  uses the exact triangular lattice, so levels 2-6 contain
  **15 / 42 / 123 / 366 / 1095** vertices (previously 12 / 33 / 95 / 281 /
  833). Any stored result keyed to the old counts must be regenerated.
- **License changed to AGPL-3.0-only.** A separate commercial license is
  available for closed-source/SaaS use. See `LICENSE` and `README.md`.
- The padded `N * max(degree)` coined walk is deprecated. Use
  `gre.simulation.arc_walk` (exact `2|E|` directed-edge subspace).

### Added

- `gre.simulation.arc_walk`: exact flip-flop coined walk with no padding.
- `gre.audit`: versioned (`schema_version="1.0"`) spectral audit, marked
  **experimental**.
- Phase-3 experiments: Peierls/Aharonov-Bohm flux and IFS multifractality.
- Stable `chi_bar_norm`, degeneracy, and Loschmidt-echo diagnostics.

### Changed

- Bronze angle corrected to `pi*(5 - sqrt(13))/3` (~1.4603 rad), the n=3
  case of `Delta_n = (pi/n)*(n + 2 - sqrt(n^2 + 4))`. The old
  `2*pi*(1 - 1/(2 + cbrt(3)))` formula evaluated to about 4.458 rad and was
  withdrawn. The bronze mean is `(3 + sqrt(13)) / 2`.
- README rewritten in concise US English; invalid claims and hardware-run
  documentation removed.
- `out/` excluded from wheel and sdist builds.
- Phase-1 JSON now carries `schema_version="1.0"`.
