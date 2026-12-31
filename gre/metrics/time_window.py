"""Public time-window metric ``I(T1, T2)``.

GRE 0.6.0 replaces the tolerance-grouped Cesàro metric by an exact average
over a declared time window.  For a Hermitian Hamiltonian ``H`` with
eigenpairs ``(E_k, v_k)`` the uniform time average of the CTQW transition
probability is

    Pbar_ij = Re sum_{k,l} w(E_k - E_l) a_k conj(a_l),
    a_k     = v_k(i) conj(v_k(j)),

with the window kernel

    w(D) = (exp(-i D T2) - exp(-i D T1)) / (-i D (T2 - T1)),   w(0) = 1,

and the scalar

    I(T1, T2) = ||Pbar||_F^2 / n = (1/n) sum_{ij} Pbar_ij^2.

The kernel is the full complex ``w(D)``.  For a complex Hermitian ``H`` and a
finite window ``Pbar_ij != Pbar_ji`` in general; the average is symmetric only
in the infinite-time limit or when the eigenvectors are real.  No
symmetrisation is applied.  For real eigenvectors the result coincides with
the earlier real implementation.

No eigenvalues are grouped and no tolerance is used.  ``sigma`` is a required
argument (a missing or non-positive value raises ``ValueError``); the default
window is ``[100/sigma, 1000/sigma]``.  As ``T1 -> infinity`` the kernel tends
to ``delta_{D,0}`` and the metric tends to the resolved-mode value ``I_inf``.

For large graphs the exact kernel costs ``O(n^4)``; ``method="direct"`` uses
the sample average of ``|exp(-iHt)|^2`` over ``n_times`` uniform times and
reports its standard error (delta method).  ``method="auto"`` uses the exact
kernel for ``n <= 512`` and the direct average above that.
"""

from __future__ import annotations

import warnings

import numpy as np

VERDICT_EXACT_SYMMETRY_PEAK = "exact_symmetry_peak"
VERDICT_SMALL_SEPARATOR_PLATEAU = "small_separator_plateau"
VERDICT_STATES: tuple[str, str] = (
    VERDICT_EXACT_SYMMETRY_PEAK,
    VERDICT_SMALL_SEPARATOR_PLATEAU,
)

EXACT_MAX_N = 512
DEFAULT_N_TIMES = 2000
DEFAULT_SEED = 42


def default_window(sigma: float | None) -> tuple[float, float]:
    """Default declared window ``[100/sigma, 1000/sigma]``; ``sigma`` is required."""
    if sigma is None or sigma <= 0:
        raise ValueError("sigma is required and must be positive")
    return 100.0 / float(sigma), 1000.0 / float(sigma)


def _validate_sigma(sigma: float | None) -> None:
    if sigma is None or sigma <= 0:
        raise ValueError("sigma is required and must be positive")


def window_kernel(energies: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Full complex kernel ``w(D) = exp(-i D tau) sinc(D Delta / 2)``.

    ``tau = (t1 + t2) / 2`` and ``Delta = t2 - t1``; ``np.sinc`` uses
    ``sin(pi x)/(pi x)``.  ``w(0) = 1`` and ``w(-D) = conj(w(D))``.  Its real
    part is the symmetric kernel used for real eigenvectors; the imaginary
    part is needed when the eigenvectors are complex.
    """
    if t2 <= t1:
        raise ValueError("the window must satisfy t2 > t1")
    energies = np.asarray(energies, dtype=float)
    delta = float(t2 - t1)
    tau = 0.5 * float(t1 + t2)
    diff = energies[:, None] - energies[None, :]
    return np.exp(-1j * diff * tau) * np.sinc(diff * delta / (2.0 * np.pi))


def _exact_pbar(vectors: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Exact ``Pbar``; complex-safe, uses the full complex kernel and is not symmetrised."""
    n = vectors.shape[0]
    if np.iscomplexobj(vectors):
        pbar = np.empty((n, n), dtype=float)
        chunk = max(1, int(4_000_000 // max(n * n, 1)))
        conjugate = np.conj(vectors)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            # A[a, j, k] = v_k(i_a) conj(v_k(j))
            block = vectors[start:stop, None, :] * conjugate[None, :, :]
            # Pbar_ij = Re sum_kl w_kl A[j,k] conj(A[j,l])
            product = np.matmul(np.conj(block), kernel.T)
            pbar[start:stop] = np.real(np.sum(block * product, axis=2))
        return pbar

    pbar = np.empty((n, n), dtype=float)
    chunk = max(1, int(4_000_000 // max(n * n, 1)))
    real_kernel = np.real(kernel)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        # B[a, j, k] = v_k(i_a) v_k(j)
        block = vectors[None, :, :] * vectors[start:stop, None, :]
        product = np.matmul(block, real_kernel)
        pbar[start:stop] = np.sum(block * product, axis=2)
    return pbar


def _direct_pbar(
    vectors: np.ndarray,
    energies: np.ndarray,
    t1: float,
    t2: float,
    n_times: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    n = vectors.shape[0]
    rng = np.random.default_rng(int(seed))
    times = rng.uniform(float(t1), float(t2), size=int(n_times))
    adjoint = vectors.conj().T
    total = np.zeros((n, n), dtype=float)
    for t in times:
        phases = np.exp(-1j * energies * t)
        unitary = (vectors * phases) @ adjoint
        total += unitary.real * unitary.real + unitary.imag * unitary.imag
    pbar = total / times.size
    # Delta method for I = ||Pbar||^2/n.
    values = np.empty(times.size, dtype=float)
    for index, t in enumerate(times):
        phases = np.exp(-1j * energies * t)
        unitary = (vectors * phases) @ adjoint
        matrix = unitary.real * unitary.real + unitary.imag * unitary.imag
        values[index] = float(np.sum(pbar * matrix))
    standard_error = float((2.0 / n) * np.std(values, ddof=1) / np.sqrt(times.size))
    return pbar, standard_error


def pbar_time_window(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    t1: float,
    t2: float,
    method: str = "exact",
    n_times: int = DEFAULT_N_TIMES,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, dict]:
    """Return ``(Pbar, info)`` for the declared window."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvectors = np.asarray(eigenvectors)
    n = eigenvalues.size
    if eigenvectors.shape != (n, n):
        raise ValueError("eigenvectors must be n x n")
    if method == "auto":
        method = "exact" if n <= EXACT_MAX_N else "direct"
    if method == "exact":
        pbar = _exact_pbar(eigenvectors, window_kernel(eigenvalues, t1, t2))
        info = {
            "method": "exact",
            "n": int(n),
            "t1": float(t1),
            "t2": float(t2),
        }
    elif method == "direct":
        pbar, standard_error = _direct_pbar(
            eigenvectors, eigenvalues, t1, t2, n_times, seed
        )
        info = {
            "method": "direct",
            "n": int(n),
            "t1": float(t1),
            "t2": float(t2),
            "n_times": int(n_times),
            "seed": int(seed),
            "standard_error": standard_error,
        }
    else:
        raise ValueError("method must be 'exact', 'direct' or 'auto'")
    return pbar, info


def metric_I_time_window(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    sigma: float | None,
    t1: float | None = None,
    t2: float | None = None,
    method: str = "exact",
    n_times: int = DEFAULT_N_TIMES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, dict]:
    """Return ``(I, info)``; ``sigma`` is required (default window ``[100/sigma, 1000/sigma]``)."""
    _validate_sigma(sigma)
    if t1 is None or t2 is None:
        t1, t2 = default_window(sigma)
    pbar, info = pbar_time_window(
        eigenvalues, eigenvectors, t1, t2, method=method, n_times=n_times, seed=seed
    )
    value = float(np.sum(pbar * pbar) / pbar.shape[0])
    info["I"] = value
    return value, info


def metric_I(
    hamiltonian: np.ndarray,
    sigma: float | None,
    t1: float | None = None,
    t2: float | None = None,
    method: str = "auto",
    n_times: int = DEFAULT_N_TIMES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, dict]:
    """Convenience wrapper: diagonalise a Hermitian ``hamiltonian`` and return ``(I, info)``."""
    matrix = np.asarray(hamiltonian)
    matrix = 0.5 * (matrix + matrix.conj().T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)
    return metric_I_time_window(
        eigenvalues[order],
        eigenvectors[:, order],
        sigma=sigma,
        t1=t1,
        t2=t2,
        method=method,
        n_times=n_times,
        seed=seed,
    )


def metric_I_inf(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> tuple[float, float]:
    """Infinite-window limit ``(I_inf, gap)`` using ``|v|^2``.

    A ``RuntimeWarning`` is emitted when the smallest adjacent eigenvalue gap
    is below ``1e-11`` (the limit is then unreliable).
    """
    values = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(eigenvectors)
    squared = np.abs(vectors) ** 2
    p0 = squared @ squared.T
    value = float(np.sum(p0 * p0) / p0.shape[0])
    gap = min_level_gap(values)
    if gap < 1e-11:
        warnings.warn(
            f"minimum level gap {gap:.3e} is below 1e-11; infinite-window limit unreliable",
            RuntimeWarning,
            stacklevel=2,
        )
    return value, gap


def min_level_gap(eigenvalues: np.ndarray) -> float:
    """Smallest gap between adjacent eigenvalues (no grouping)."""
    values = np.sort(np.asarray(eigenvalues, dtype=float))
    if values.size < 2:
        return float("inf")
    return float(np.min(np.diff(values)))
