"""Tests for the public time-window metric introduced in 0.6.0."""

from __future__ import annotations

import numpy as np
import pytest

import gre
from gre.benchmark import phase5_fractal_modes as phase5
from gre.metrics import time_window


def cycle_hamiltonian(
    n: int = 6,
    sigma: float = 1e-2,
    seed: int = 7,
    phase: float = 0.0,
) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=complex)
    for i in range(n):
        j = (i + 1) % n
        adjacency[i, j] = np.exp(1j * phase)
        adjacency[j, i] = np.exp(-1j * phase)
    degree = np.abs(adjacency).sum(axis=1)
    inv = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n, dtype=complex) - (inv[:, None] * adjacency) * inv[None, :]
    eta = np.random.default_rng(seed).uniform(-1.0, 1.0, size=n)
    hamiltonian = 0.5 * (laplacian + laplacian.conj().T) + sigma * np.diag(eta)
    return hamiltonian


def eigh_sorted(hamiltonian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    order = np.argsort(eigenvalues)
    return eigenvalues[order], eigenvectors[:, order]


def test_default_window_is_one_hundred_over_sigma():
    assert time_window.default_window(1e-7) == pytest.approx((1e9, 1e10))
    assert time_window.default_window(1e-6) == pytest.approx((1e8, 1e9))
    with pytest.raises(ValueError):
        time_window.default_window(0.0)
    with pytest.raises(ValueError):
        time_window.default_window(None)


def test_sigma_is_mandatory():
    hamiltonian = cycle_hamiltonian()
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    with pytest.raises(ValueError):
        time_window.metric_I_time_window(eigenvalues, eigenvectors, sigma=None)
    with pytest.raises(ValueError):
        time_window.metric_I_time_window(eigenvalues, eigenvectors, sigma=-1.0)
    with pytest.raises(ValueError):
        time_window.metric_I(hamiltonian, sigma=None)


def test_complex_path_matches_real_path_for_real_data():
    hamiltonian = cycle_hamiltonian(phase=0.0)
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    kernel = time_window.window_kernel(eigenvalues, 1e3, 1e4)
    real = time_window._exact_pbar(eigenvectors, kernel)
    complex_result = time_window._exact_pbar(eigenvectors.astype(complex), kernel)
    assert np.allclose(real, complex_result, atol=1e-12)
    assert np.allclose(real, real.T, atol=1e-12)


def test_exact_kernel_matches_direct_time_average():
    hamiltonian = cycle_hamiltonian()
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    sigma = 1e-2

    exact, info_exact = time_window.metric_I_time_window(
        eigenvalues, eigenvectors, sigma=sigma, method="exact"
    )
    direct, info_direct = time_window.metric_I_time_window(
        eigenvalues,
        eigenvectors,
        sigma=sigma,
        method="direct",
        n_times=2000,
        seed=11,
    )

    assert info_exact["method"] == "exact"
    assert info_direct["method"] == "direct"
    assert info_direct["standard_error"] > 0.0
    assert abs(exact - direct) <= 3.0 * info_direct["standard_error"]
    assert exact > 0.0
    assert exact >= 1.0 / eigenvectors.shape[0] - 1e-9


def test_peierls_phase_exact_versus_direct_and_asymmetry():
    hamiltonian = cycle_hamiltonian(phase=0.4)
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    sigma = 1e-2
    t1, t2 = 1e4, 1e5

    exact, info_exact = time_window.metric_I_time_window(
        eigenvalues, eigenvectors, sigma=sigma, t1=t1, t2=t2, method="exact"
    )
    direct, info_direct = time_window.metric_I_time_window(
        eigenvalues,
        eigenvectors,
        sigma=sigma,
        t1=t1,
        t2=t2,
        method="direct",
        n_times=2000,
        seed=11,
    )
    assert info_exact["method"] == "exact"
    assert abs(exact - direct) <= 3.0 * info_direct["standard_error"]

    # La media temporal exacta es real y simétrica: con W simétrica,
    # Pbar_ji = Re conj(S_ij) = Pbar_ij.  La asimetría de Peierls aparece en
    # la probabilidad instantánea |U_ij(t)|^2, no en su promedio uniforme.
    t = 3.0
    instant = np.abs((eigenvectors * np.exp(-1j * eigenvalues * t)) @ eigenvectors.conj().T) ** 2
    assert np.max(np.abs(instant - instant.T)) > 1e-6

    pbar, _ = time_window.pbar_time_window(
        eigenvalues, eigenvectors, t1=t1, t2=t2, method="exact"
    )
    assert np.max(np.abs(pbar - pbar.T)) < 1e-10


def test_gap_warning_from_metric_inf():
    values = np.array([0.0, 1.0, 1.0 + 1e-12, 2.0])
    eigenvectors = np.eye(values.size)
    with pytest.warns(RuntimeWarning):
        value, gap = time_window.metric_I_inf(values, eigenvectors)
    assert gap == pytest.approx(1e-12, rel=1e-9)
    assert value > 0.0


def test_gasket_level_two_exact_versus_direct():
    graph = phase5.sierpinski_graph(2)
    hamiltonian = phase5.normalized_laplacian(graph)
    eta = np.random.default_rng(21).uniform(-1.0, 1.0, size=graph.adjacency.shape[0])
    hamiltonian = hamiltonian + 1e-2 * np.diag(eta)
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    sigma = 1e-2

    exact, _ = time_window.metric_I_time_window(
        eigenvalues, eigenvectors, sigma=sigma, method="exact"
    )
    direct, info_direct = time_window.metric_I_time_window(
        eigenvalues,
        eigenvectors,
        sigma=sigma,
        method="direct",
        n_times=2000,
        seed=23,
    )
    assert abs(exact - direct) <= 3.0 * info_direct["standard_error"]


def test_time_window_wrapper_and_infinite_limit():
    hamiltonian = cycle_hamiltonian()
    value, info = time_window.metric_I(hamiltonian, sigma=1e-2)
    assert info["t1"] == pytest.approx(1e4)
    assert info["t2"] == pytest.approx(1e5)
    assert info["method"] == "exact"
    assert value > 0.0

    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    limit, gap = time_window.metric_I_inf(eigenvalues, eigenvectors)
    assert limit > 0.0
    assert gap > 0.0
    assert gap == pytest.approx(time_window.min_level_gap(eigenvalues))


def test_public_exports_and_labels():
    assert gre.VERDICT_EXACT_SYMMETRY_PEAK == "exact_symmetry_peak"
    assert gre.VERDICT_SMALL_SEPARATOR_PLATEAU == "small_separator_plateau"
    assert gre.metric_I_time_window is time_window.metric_I_time_window
    assert "exact_symmetry_peak" in gre.VERDICT_STATES
    assert "small_separator_plateau" in gre.VERDICT_STATES
