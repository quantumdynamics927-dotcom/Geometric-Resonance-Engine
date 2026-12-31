"""Tests for the public time-window metric introduced in 0.6.0."""

from __future__ import annotations

import numpy as np
import pytest

import gre
from gre.metrics import time_window


def cycle_hamiltonian(n: int = 6, sigma: float = 1e-2, seed: int = 7) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=float)
    for i in range(n):
        j = (i + 1) % n
        adjacency[i, j] = adjacency[j, i] = 1.0
    degree = adjacency.sum(axis=1)
    inv = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n) - (inv[:, None] * adjacency) * inv[None, :]
    eta = np.random.default_rng(seed).uniform(-1.0, 1.0, size=n)
    return 0.5 * (laplacian + laplacian.T) + sigma * np.diag(eta)


def test_default_window_is_ten_over_sigma():
    assert time_window.default_window(1e-7) == pytest.approx((1e8, 1e9))
    assert time_window.default_window(1e-6) == pytest.approx((1e7, 1e8))
    with pytest.raises(ValueError):
        time_window.default_window(0.0)


def test_exact_kernel_matches_direct_time_average():
    hamiltonian = cycle_hamiltonian()
    n = hamiltonian.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    t1, t2 = 1e3, 1e4

    exact, info_exact = time_window.metric_I_time_window(
        eigenvalues, eigenvectors, t1=t1, t2=t2, method="exact"
    )
    direct, info_direct = time_window.metric_I_time_window(
        eigenvalues,
        eigenvectors,
        t1=t1,
        t2=t2,
        method="direct",
        n_times=2000,
        seed=11,
    )

    assert info_exact["method"] == "exact"
    assert info_direct["method"] == "direct"
    assert info_direct["standard_error"] > 0.0
    assert abs(exact - direct) <= 3.0 * info_direct["standard_error"]
    assert exact > 0.0
    assert exact >= 1.0 / n - 1e-9


def test_time_window_wrapper_and_infinite_limit():
    hamiltonian = cycle_hamiltonian()
    value, info = time_window.metric_I(hamiltonian, sigma=1e-2)
    assert info["t1"] == pytest.approx(1e3)
    assert info["t2"] == pytest.approx(1e4)
    assert info["method"] == "exact"
    assert value > 0.0

    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    limit = time_window.metric_I_inf(eigenvalues, eigenvectors)
    assert limit > 0.0
    assert time_window.min_level_gap(eigenvalues) > 0.0


def test_public_exports_and_labels():
    assert gre.VERDICT_EXACT_SYMMETRY_PEAK == "exact_symmetry_peak"
    assert gre.VERDICT_SMALL_SEPARATOR_PLATEAU == "small_separator_plateau"
    assert gre.metric_I_time_window is time_window.metric_I_time_window
    assert "exact_symmetry_peak" in gre.VERDICT_STATES
    assert "small_separator_plateau" in gre.VERDICT_STATES
