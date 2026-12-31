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


def triangle_hamiltonian(
    phase: float = np.pi / 2,
    sigma: float = 0.03,
    seed: int = 7,
) -> np.ndarray:
    n = 3
    adjacency = np.zeros((n, n), dtype=complex)
    for i in range(n):
        j = (i + 1) % n
        adjacency[i, j] = np.exp(1j * phase)
        adjacency[j, i] = np.exp(-1j * phase)
    degree = np.abs(adjacency).sum(axis=1)
    inv = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n, dtype=complex) - (inv[:, None] * adjacency) * inv[None, :]
    eta = np.random.default_rng(seed).uniform(-1.0, 1.0, size=n)
    return 0.5 * (laplacian + laplacian.conj().T) + sigma * np.diag(eta)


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


def test_peierls_triangle_exact_versus_direct_both_senses_and_asymmetry():
    hamiltonian = triangle_hamiltonian(phase=np.pi / 2, sigma=0.03)
    eigenvalues, eigenvectors = eigh_sorted(hamiltonian)
    sigma = 0.03
    t1, t2 = 0.0, 5.0
    n_times = 20000

    pbar, info_exact = time_window.pbar_time_window(
        eigenvalues, eigenvectors, t1=t1, t2=t2, method="exact"
    )
    assert info_exact["method"] == "exact"

    rng = np.random.default_rng(3)
    times = rng.uniform(t1, t2, size=n_times)
    samples = np.empty((n_times, 3, 3), dtype=float)
    for index, t in enumerate(times):
        unitary = (eigenvectors * np.exp(-1j * eigenvalues * t)) @ eigenvectors.conj().T
        samples[index] = np.abs(unitary) ** 2
    direct = samples.mean(axis=0)
    standard_error = samples.std(axis=0, ddof=1) / np.sqrt(n_times)
    difference = samples - samples.transpose(0, 2, 1)
    asymmetry_error = difference.std(axis=0, ddof=1) / np.sqrt(n_times)

    # Elemento a elemento, en los dos sentidos.
    assert np.all(np.abs(pbar - direct) <= 4.0 * standard_error + 1e-12)
    assert np.all(np.abs(pbar.T - direct.T) <= 4.0 * standard_error.T + 1e-12)

    asymmetry = np.abs(pbar - pbar.T)
    index = np.unravel_index(np.argmax(asymmetry), asymmetry.shape)
    assert asymmetry[index] > 10.0 * asymmetry_error[index]

    # Reciprocidad: Pbar_ji en [T1,T2] = Pbar_ij en [-T2,-T1].
    reversed_window, _ = time_window.pbar_time_window(
        eigenvalues, eigenvectors, t1=-t2, t2=-t1, method="exact"
    )
    assert np.allclose(reversed_window.T, pbar, atol=1e-12)

    # Ventana larga: la asimetría se desvanece, pero no es exactamente cero.
    long_window, _ = time_window.pbar_time_window(
        eigenvalues, eigenvectors, t1=100.0 / sigma, t2=1000.0 / sigma, method="exact"
    )
    assert np.max(np.abs(long_window - long_window.T)) < 1e-4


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
