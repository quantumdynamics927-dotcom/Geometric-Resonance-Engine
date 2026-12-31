"""Tests for the Phase-5 CTQW spectral-modes experiment."""

import json
from collections import Counter

import numpy as np
import pytest

import gre.benchmark.phase5_fractal_modes as phase5

# ---------------------------------------------------------------------------
# Family construction
# ---------------------------------------------------------------------------

class TestVicsekTree:
    @pytest.mark.parametrize("level", [2, 3, 4])
    def test_size_edges_and_degrees(self, level):
        graph = phase5.vicsek_tree(level)
        n = graph.adjacency.shape[0]
        f = phase5.VICSEK_F
        assert n == (f + 1) ** level
        assert int(round(graph.adjacency.sum() / 2.0)) == n - 1
        assert phase5._is_connected(graph.adjacency)
        # E = N - 1 plus connectivity means acyclic.
        counts = Counter(phase5.degree_sequence(graph))
        previous = (f + 1) ** (level - 1)
        assert counts[f] == previous
        assert counts[2] == 2 * (previous - 1)
        assert counts[1] == (f - 2) * previous + 2
        assert set(counts) <= {1, 2, f}

    @pytest.mark.parametrize("level", [2, 3])
    def test_diameter_formula(self, level):
        graph = phase5.vicsek_tree(level)
        assert phase5.graph_diameter(graph) == 3 ** level - 1

    def test_level_one_is_excluded_from_ladder(self):
        assert 1 not in phase5.VICSEK_LEVELS
        assert phase5.vicsek_tree(1).adjacency.shape[0] == 4

    @pytest.mark.parametrize("level", [0, -1])
    def test_invalid_level_rejected(self, level):
        with pytest.raises(ValueError):
            phase5.vicsek_tree(level)

    def test_generation_is_deterministic(self):
        first = phase5.vicsek_tree(3)
        second = phase5.vicsek_tree(3)
        assert np.array_equal(first.adjacency, second.adjacency)


class TestSierpinskiAndGrid:
    def test_sierpinski_sizes(self):
        expected = {2: 15, 3: 42, 4: 123, 5: 366}
        for level, n in expected.items():
            graph = phase5.sierpinski_graph(level)
            assert graph.adjacency.shape[0] == n

    @pytest.mark.parametrize("side", [4, 8, 16])
    def test_grid_size(self, side):
        graph = phase5.square_grid(side)
        assert graph.adjacency.shape[0] == side * side
        assert int(round(graph.adjacency.sum() / 2.0)) == 2 * side * (side - 1)

    def test_grid_boundary_degrees(self):
        graph = phase5.square_grid(4)
        degrees = graph.degree.reshape(4, 4)
        assert degrees[0, 0] == 2
        assert degrees[0, 1] == 3
        assert degrees[1, 1] == 4
        assert np.all(np.diag(graph.adjacency) == 0)
        assert phase5._is_connected(graph.adjacency)

    def test_grid_rejects_small_side(self):
        with pytest.raises(ValueError):
            phase5.square_grid(1)


# ---------------------------------------------------------------------------
# Pruefer null model
# ---------------------------------------------------------------------------

class TestPrueferNulls:
    def test_sequence_has_degree_multiplicities(self):
        degrees = phase5.degree_sequence(phase5.vicsek_tree(2))
        sequence = phase5.pruefer_sequence(degrees, 123)
        n = len(degrees)
        assert sequence.size == n - 2
        counts = Counter(int(value) for value in sequence)
        for vertex, degree in enumerate(degrees):
            assert counts.get(vertex, 0) == degree - 1

    @pytest.mark.parametrize("seed", [0, 1, 2, 42, 1042])
    def test_degree_matched_tree(self, seed):
        reference = phase5.vicsek_tree(2)
        degrees = phase5.degree_sequence(reference)
        graph = phase5.pruefer_tree(degrees, seed)
        n = graph.adjacency.shape[0]
        assert phase5.degree_sequence(graph) == degrees
        assert int(round(graph.adjacency.sum() / 2.0)) == n - 1
        assert phase5._is_connected(graph.adjacency)
        assert np.all(graph.adjacency == graph.adjacency.T)
        assert np.all(np.diag(graph.adjacency) == 0)

    def test_no_rejection_and_deterministic(self):
        degrees = phase5.degree_sequence(phase5.vicsek_tree(2))
        first = phase5.pruefer_tree(degrees, 7)
        second = phase5.pruefer_tree(degrees, 7)
        assert np.array_equal(first.adjacency, second.adjacency)
        assert not np.array_equal(
            first.adjacency, phase5.vicsek_tree(2).adjacency
        )

    def test_distinct_seeds_generate_varied_trees(self):
        degrees = phase5.degree_sequence(phase5.vicsek_tree(2))
        unique = {
            phase5.pruefer_tree(degrees, seed).adjacency.tobytes()
            for seed in range(40)
        }
        assert len(unique) > 20

    def test_invalid_degree_sequence_rejected(self):
        with pytest.raises(ValueError):
            phase5.pruefer_sequence([1, 1, 1], 0)

    def test_configuration_null_is_used_for_sierpinski(self):
        reference = phase5.sierpinski_graph(2)
        degrees = phase5.degree_sequence(reference)
        graph, attempts = phase5.configuration_null(degrees, 123)
        assert attempts >= 1
        assert phase5.degree_sequence(graph) == degrees
        assert phase5._is_connected(graph.adjacency)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------

class TestSpectralHelpers:
    def test_group_slices(self):
        values = np.asarray([0.0, 1e-11, 1.0, 1.0 + 1e-13, 2.0])
        groups = phase5._group_slices(values, 1e-10)
        assert [g.stop - g.start for g in groups] == [2, 2, 1]

    def test_delta_min_groups_tiny_gaps(self):
        assert phase5.delta_min([0.0, 0.0, 1.0, 1.0, 2.0]) == pytest.approx(1.0)
        value = phase5.delta_min([0.0, 1e-11, 1.0])
        assert value == pytest.approx(1.0, abs=1e-9)

    def test_cesaro_pbar_columns_sum_to_one(self):
        graph = phase5.vicsek_tree(2)
        eigenvalues, eigenvectors = phase5._sorted_eigh(
            phase5.normalized_laplacian(graph)
        )
        pbar = phase5.cesaro_pbar(eigenvalues, eigenvectors)
        assert np.all(pbar >= -1e-15)
        assert np.allclose(pbar.sum(axis=0), 1.0, atol=1e-10)

    def test_metric_equals_bruteforce_projectors(self):
        rng = np.random.default_rng(5)
        n = 7
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        spectrum = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.5, 2.0])
        hamiltonian = q @ np.diag(spectrum) @ q.T
        hamiltonian = 0.5 * (hamiltonian + hamiltonian.T)
        value = phase5.metric_I(hamiltonian)

        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        groups = phase5._group_slices(eigenvalues, phase5.TOL_GROUP)
        pbar = np.zeros((n, n))
        for group in groups:
            basis = eigenvectors[:, group]
            projector = basis @ basis.T
            pbar += projector * projector
        expected = float(np.sum(pbar * pbar) / n)
        assert value == pytest.approx(expected, rel=1e-12)
        assert value >= 1.0 / n - 1e-12

    def test_distinct_spectrum_fast_path_matches_grouped(self):
        rng = np.random.default_rng(9)
        n = 6
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        spectrum = np.array([0.0, 0.1, 0.4, 0.7, 1.1, 2.0])
        hamiltonian = q @ np.diag(spectrum) @ q.T
        hamiltonian = 0.5 * (hamiltonian + hamiltonian.T)
        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        fast, _ = phase5.metric_I_from_eigh(eigenvalues, eigenvectors)
        slow, _ = phase5.metric_I_from_eigh(
            eigenvalues, eigenvectors, tol=1e-14
        )
        assert fast == pytest.approx(slow, rel=1e-10)


class TestPerturbation:
    def test_primary_perturbation_is_perturbative_and_splits(self):
        graph = phase5.vicsek_tree(2)
        result = phase5.evaluate_hamiltonian(
            phase5.normalized_laplacian(graph),
            epsilons=(0.0, 1e-7),
            eta_seeds=(42, 43, 44),
        )
        metric = result["metrics"]["1e-07"]
        assert result["n_degenerate_groups"] > 0
        assert metric["margin_ok"] is True
        assert metric["eps_over_delta_min"] == pytest.approx(
            1e-7 / result["delta_min"]
        )
        assert metric["splitting_ok"] is True
        assert metric["min_split_gap"] > phase5.TOL_SPLIT
        assert len(metric["I_values"]) == 3
        assert metric["I"] == pytest.approx(np.mean(metric["I_values"]))

    def test_unperturbed_metric_has_no_splitting_fields(self):
        graph = phase5.vicsek_tree(2)
        result = phase5.evaluate_hamiltonian(
            phase5.normalized_laplacian(graph),
            epsilons=(0.0,),
            eta_seeds=(42,),
        )
        metric = result["metrics"]["0"]
        assert metric["margin_ok"] is None
        assert metric["splitting_ok"] is None

    def test_invalid_epsilon_rejected(self):
        graph = phase5.vicsek_tree(2)
        with pytest.raises(ValueError):
            phase5.evaluate_hamiltonian(
                phase5.normalized_laplacian(graph),
                epsilons=(-1e-8,),
                eta_seeds=(42,),
            )


# ---------------------------------------------------------------------------
# Block B: exact time average
# ---------------------------------------------------------------------------

class TestTimeAverage:
    def _small_hamiltonian(self):
        rng = np.random.default_rng(11)
        n = 6
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        spectrum = np.array([0.0, 0.0, 0.4, 0.9, 1.3, 2.0])
        hamiltonian = q @ np.diag(spectrum) @ q.T
        return 0.5 * (hamiltonian + hamiltonian.T)

    def test_column_sums_to_one(self):
        hamiltonian = self._small_hamiltonian()
        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        for time in (0.5, 10.0, 1000.0):
            column = phase5.time_averaged_column(
                eigenvalues, eigenvectors, time, source=0
            )
            assert column.sum() == pytest.approx(1.0, abs=1e-10)
            assert np.all(column >= -1e-12)

    def test_closed_form_matches_bruteforce(self):
        hamiltonian = self._small_hamiltonian()
        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        time = 7.0
        source = 1
        column = phase5.time_averaged_column(
            eigenvalues, eigenvectors, time, source=source
        )

        n = eigenvalues.size
        brute = np.zeros(n)
        row = eigenvectors[source, :]
        for v in range(n):
            total = 0.0
            for j in range(n):
                for k in range(n):
                    coefficient = (
                        eigenvectors[v, j] * row[j]
                        * eigenvectors[v, k] * row[k]
                    )
                    gap = eigenvalues[j] - eigenvalues[k]
                    if abs(gap) < 1e-12:
                        factor = 1.0
                    else:
                        factor = np.expm1(-1j * gap * time) / (
                            -1j * gap * time
                        )
                    total += coefficient * factor
            brute[v] = np.real(total)
        assert np.allclose(column, brute, atol=1e-12)

    def test_converges_to_cesaro_column(self):
        hamiltonian = self._small_hamiltonian()
        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        pbar = phase5.cesaro_pbar(eigenvalues, eigenvectors)
        target = pbar[:, 0]

        def deviation(time):
            column = phase5.time_averaged_column(
                eigenvalues, eigenvectors, time, source=0
            )
            return 0.5 * float(np.sum(np.abs(column - target)))

        assert deviation(1e5) < 1e-2
        assert deviation(1e6) < deviation(1e5)

    def test_t5_percent_is_finite(self):
        hamiltonian = self._small_hamiltonian()
        eigenvalues, eigenvectors = phase5._sorted_eigh(hamiltonian)
        pbar = phase5.cesaro_pbar(eigenvalues, eigenvectors)
        delta = phase5.delta_min(eigenvalues)
        result = phase5.t5_percent(
            eigenvalues, eigenvectors, pbar, delta, n_points=80
        )
        assert result["attained"] is True
        assert result["T5"] is not None
        assert result["T5"] > 0
        assert result["T5_times_delta_min"] == pytest.approx(
            result["T5"] * delta
        )
        assert result["tv_at_tmax"] <= result["threshold"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

class TestStatistics:
    def test_empirical_p_value(self):
        assert phase5.empirical_p_value([0.1, 0.2, 0.3], 0.25) == pytest.approx(0.5)
        assert phase5.empirical_p_value([0.1, 0.2, 0.3], 0.0) == pytest.approx(1.0)
        assert phase5.empirical_p_value([0.1, 0.2, 0.3], 1.0) == pytest.approx(0.25)

    def test_benjamini_hochberg(self):
        assert phase5.benjamini_hochberg([0.01, 0.04]) == pytest.approx(
            [0.02, 0.04]
        )
        adjusted = phase5.benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05])
        assert adjusted == pytest.approx([0.05] * 5)
        assert phase5.benjamini_hochberg([]) == []

    def test_fit_log_power_recovers_exponent(self):
        sizes = [16, 64, 256]
        alpha = -0.75
        values = [3.0 * n ** alpha for n in sizes]
        fit = phase5.fit_log_power(sizes, values)
        assert fit["alpha"] == pytest.approx(alpha, rel=1e-10)
        assert fit["r2"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

class TestVerdict:
    def test_gate_violation_has_priority(self):
        verdict, reason = phase5.classify_phase5(
            [{"kind": "delta_min_margin"}],
            sierpinski_p=0.001,
            sierpinski_q=0.002,
            vicsek_q=0.002,
            alpha_order_ok=True,
        )
        assert verdict == "inconclusive"
        assert reason == "gate_violation"

    def test_symmetry_artifact_when_sierpinski_loses_significance(self):
        verdict, _ = phase5.classify_phase5(
            [], sierpinski_p=0.05, sierpinski_q=0.05, vicsek_q=0.01,
            alpha_order_ok=True,
        )
        assert verdict == "symmetry_artifact"

    def test_supported_when_both_pass_and_alpha_orders(self):
        verdict, _ = phase5.classify_phase5(
            [], sierpinski_p=0.01, sierpinski_q=0.02, vicsek_q=0.03,
            alpha_order_ok=True,
        )
        assert verdict == "supported_fractal_modes"

    def test_exact_symmetry_peak_when_vicsek_fails(self):
        verdict, _ = phase5.classify_phase5(
            [], sierpinski_p=0.01, sierpinski_q=0.02, vicsek_q=0.6,
            alpha_order_ok=True,
        )
        assert verdict == "exact_symmetry_peak"

    def test_exact_symmetry_peak_when_alpha_order_fails(self):
        verdict, _ = phase5.classify_phase5(
            [], sierpinski_p=0.01, sierpinski_q=0.02, vicsek_q=0.03,
            alpha_order_ok=False,
        )
        assert verdict == "exact_symmetry_peak"

    def test_exact_symmetry_peak_on_bh_failure_with_raw_significance(self):
        verdict, _ = phase5.classify_phase5(
            [], sierpinski_p=0.03, sierpinski_q=0.06, vicsek_q=0.6,
            alpha_order_ok=True,
        )
        assert verdict == "exact_symmetry_peak"

    def test_all_four_states_are_disjoint(self):
        assert set(phase5.VERDICT_STATES) == {
            "inconclusive",
            "symmetry_artifact",
            "supported_fractal_modes",
            "exact_symmetry_peak",
        }


# ---------------------------------------------------------------------------
# End-to-end small run
# ---------------------------------------------------------------------------

class TestSmallPipeline:
    def test_pipeline_runs_and_is_serialisable(self):
        payload = phase5.run_phase5(
            vicsek_levels=(2, 3),
            sierpinski_levels=(2, 3),
            grid_sides=(4, 8),
            n_nulls=3,
            epsilons=(0.0, 1e-7),
            eta_seeds=(42, 43),
            block_b=True,
            t5_points=30,
        )
        assert payload["verdict"] in phase5.VERDICT_STATES
        assert payload["gate"]["passed"] is True
        assert payload["gate"]["violations"] == []
        assert payload["primary_tests"]["m"] == 2
        assert set(payload["primary_tests"]["tests"]) == {
            "sierpinski_vs_configuration_model",
            "vicsek_vs_prufer_trees",
        }
        for entry in payload["primary_tests"]["tests"].values():
            assert 0.0 <= entry["p_value"] <= 1.0
            assert 0.0 <= entry["q_bh"] <= 1.0
            assert np.isfinite(entry["R"])
            assert np.isfinite(entry["alpha"])

        assert payload["families"]["vicsek"]["2"]["n"] == 16
        assert payload["families"]["vicsek"]["3"]["n"] == 64
        assert payload["families"]["sierpinski"]["2"]["n"] == 15
        assert payload["families"]["square_grid"]["8"]["n"] == 64

        for family in phase5.FAMILY_ORDER:
            for eps in ("0", "1e-07"):
                summary = payload["summaries"][family][eps]
                assert summary["R"] > 0
                assert summary["fit"]["alpha"] is not None

        assert "block_a_ctqw_lcomb" in payload
        assert payload["block_a_ctqw_lcomb"]["epsilon"] == phase5.PRIMARY_EPS
        assert "block_b_finite_time" in payload
        assert payload["block_b_finite_time"]["graphs"]
        assert payload["alpha_ordering"]["alpha"]["vicsek"] is not None

        encoded = json.dumps(phase5._jsonable(payload))
        assert len(encoded) > 1000
        decoded = json.loads(encoded)
        assert decoded["phase"] == 5
        assert decoded["target_release"] == "0.5.0"

    def test_primary_epsilon_is_required(self):
        with pytest.raises(ValueError):
            phase5.run_phase5(
                vicsek_levels=(2,),
                sierpinski_levels=(2,),
                grid_sides=(4,),
                n_nulls=1,
                epsilons=(0.0,),
                eta_seeds=(42,),
                block_b=False,
            )
