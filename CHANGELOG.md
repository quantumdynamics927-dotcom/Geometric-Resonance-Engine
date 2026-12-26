# Changelog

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
