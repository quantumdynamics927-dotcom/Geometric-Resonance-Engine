# Changelog

## 0.6.0 (2026-12-31)

### Breaking changes

- **Public metric replaced by `I(T1,T2)`.** It is the exact uniform time
  average of `|<i|exp(-iHt)|j>|^2` over the declared window `[T1,T2]`
  (`Pbar_ij` with the closed-form kernel `w(D)`), normalized as
  `||Pbar||_F^2 / N`. `sigma` is required (a missing or non-positive value
  raises `ValueError`) and the default window is `[100/sigma, 1000/sigma]`.
  Tolerance-based eigenvalue grouping is removed from the public path.
- **Complex Hermitian support.** `metric_I` uses `0.5*(H + H.conj().T)` and
  the exact kernel is the full complex
  `w(D) = exp(-i D tau) sinc(D Delta / 2)`; `Pbar` is not symmetrised.
  For a complex `H` at a finite window `Pbar_ij != Pbar_ji`; symmetry holds
  only at infinite time or for real eigenvectors. Real input reproduces the
  previous real result to machine precision.
- **Verdict labels changed.** `sierpinski_specific` is removed. The labels are
  now `exact_symmetry_peak` (peak tied to exact symmetry of the clean
  spectrum) and `small_separator_plateau` (plateau in block networks joined
  by 1-3 vertex cuts).

### Added

- `gre.metrics.time_window`: `window_kernel`, `pbar_time_window`,
  `metric_I_time_window`, `metric_I_inf`, `min_level_gap`, the default
  window helper and the two verdict labels. The exact kernel is `O(N^4)`;
  `method="direct"` uses 2000 uniform times and reports the standard error.
  `metric_I_inf` returns `(I_inf, min_gap)` and raises `RuntimeWarning` when
  the gap is below `1e-11`.
- `tests/test_time_window_metric.py`, including an exact-kernel versus
  direct-average comparison on a small graph, a Peierls-phase check and the
  mandatory-`sigma` / gap-warning tests.

### Changed

- Version bumped to 0.6.0.
- README reports the 20-realization medians and 95% CIs by family, in the
  declared window and in the infinite limit, together with the sparse-kernel
  truncation error (maximum relative error in `I` of 3.0e-6).

## 0.5.0 (2026-12-28)

### Added

- `gre.benchmark.phase5_fractal_modes`: preregistered CT-Lnorm spectral-mode
  comparison on the acyclic Vicsek `f = 3` tree (`N = 16, 64, 256`), the
  corrected Sierpinski IFS gasket (`N = 15, 42, 123, 366`) and the open
  square lattice (`N = 16, 64, 256`). Vicsek nulls use exact, rejection-free
  degree-matched Prüfer trees; Sierpiński nulls use the connected
  configuration model. Includes infinitesimal degeneracy breaking
  (`eps = 1e-7`, `K = 5` seeds), `Delta_min`/splitting gates, BH-FDR over
  the two primary tests, an independent CT-Lcomb block and an exact
  finite-time `T_5%` block.
- `tests/test_phase5_fractal_modes.py`.

### Results

- Gate passes at `eps = 1e-7` for every family and null.
- Vicsek vs Prüfer: `R = 0.3106`, `p = 0.645` (`q = 0.645`).
- Sierpiński vs configuration model: `R = 0.1991`, `p = 0.0323`
  (`q = 0.0645`).
- `alpha_Vicsek = -0.4218`, `alpha_Sierpinski = -0.4985`,
  `alpha_grid = -1.0548`; the preregistered order holds.
- Verdict: `sierpinski_specific` (Sierpiński significant, Vicsek not
  distinguishable from its degree-matched trees).
- Block B `T_5%` scales sublinearly in `1/Delta_min` (log-log slope 0.41,
  `r^2 = 0.85`); reported as a diagnostic, not part of the verdict.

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
