"""Tests for the Phase-4 CTQW versus DTQW experiment."""

import numpy as np
import pytest

import gre.benchmark.phase4_ctqw_vs_dtqw as phase4
from gre.simulation.arc_walk import build_arc_operator


class TestProbabilityConservation:
    @pytest.mark.parametrize("level", [2, 3])
    def test_ctqw_columns_sum_to_one(self, level):
        graph = phase4.sierpinski_graph(level)
        for matrix in (
            phase4.normalized_laplacian(graph),
            phase4.combinatorial_laplacian(graph),
        ):
            pbar = phase4.ctqw_cesaro_pbar(matrix)
            assert np.all(pbar >= -1e-15)
            assert np.allclose(pbar.sum(axis=0), 1.0, atol=1e-10)

    def test_ctqw_cycle_columns_sum_to_one(self):
        graph = phase4.cycle_graph(7)
        pbar = phase4.ctqw_cesaro_pbar(
            phase4.normalized_laplacian(graph)
        )
        assert np.allclose(pbar.sum(axis=0), 1.0, atol=1e-10)

    @pytest.mark.parametrize("coin", ["hadamard", "grover"])
    def test_dtqw_columns_sum_to_one(self, coin):
        graph = phase4.sierpinski_graph(2)
        op = build_arc_operator(graph, coin=coin, dense=True)
        pbar, _ = phase4.dtqw_cesaro_pbar(op, exact=True)
        assert np.all(pbar >= -1e-15)
        assert np.allclose(pbar.sum(axis=0), 1.0, atol=1e-10)
        observables = phase4.observables(pbar)
        assert observables["I"] >= 1.0 / graph.adjacency.shape[0] - 1e-12
        assert 0.0 <= observables["p_ret"] <= 1.0

    def test_arc_second_moment_aggregation(self):
        graph = phase4.sierpinski_graph(2)
        op = build_arc_operator(graph, coin="hadamard", dense=True)
        rng = np.random.default_rng(3)
        matrix = np.abs(rng.standard_normal((op.dimension,) * 2)) ** 2
        fast = phase4._aggregate_arc_matrix(matrix, op)
        reference = np.zeros_like(fast)
        for x, x_arcs in enumerate(op.node_arcs):
            for v, v_arcs in enumerate(op.node_arcs):
                reference[v, x] = (
                    matrix[np.ix_(v_arcs, x_arcs)].sum() / op.degree[x]
                )
        assert np.allclose(fast, reference, atol=1e-12)


class TestUniformCoinInvariance:
    @pytest.mark.parametrize("coin", ["hadamard", "grover"])
    def test_rho0_invariant_under_local_rotation(self, coin):
        graph = phase4.sierpinski_graph(2)
        op = build_arc_operator(graph, coin=coin, dense=True)
        node = 0
        density = phase4.arc_initial_density(op, node)
        assert density.sum() == pytest.approx(1.0)
        assert np.count_nonzero(density) == len(op.node_arcs[node])

        arcs = np.asarray(op.node_arcs[node], dtype=int)
        rng = np.random.default_rng(11)
        z = rng.standard_normal((len(arcs), len(arcs))) + 1j * rng.standard_normal(
            (len(arcs), len(arcs))
        )
        local, _ = np.linalg.qr(z)
        rotated = local @ np.diag(density[arcs]) @ local.conj().T
        assert np.allclose(rotated, np.diag(density[arcs]), atol=1e-12)

    def test_rho0_matches_uniform_outgoing_arcs(self):
        graph = phase4.cycle_graph(6)
        op = build_arc_operator(graph, coin="hadamard", dense=True)
        for node in (0, 3):
            density = phase4.arc_initial_density(op, node)
            expected = np.zeros(op.dimension)
            expected[op.node_arcs[node]] = 1.0 / len(op.node_arcs[node])
            assert np.allclose(density, expected)


class TestConfigurationNulls:
    @pytest.mark.parametrize("level", [2, 3])
    def test_simple_connected_degree_matched(self, level):
        reference = phase4.sierpinski_graph(level)
        degrees = phase4.degree_sequence(reference)
        for index in range(3):
            seed = 42 + 1000 * level + index
            graph, attempts = phase4.configuration_null(degrees, seed)
            adjacency = graph.adjacency
            assert attempts >= 1
            assert np.allclose(adjacency, adjacency.T)
            assert np.all(np.diag(adjacency) == 0)
            assert set(np.unique(adjacency)) <= {0.0, 1.0}
            assert phase4._is_connected(adjacency)
            assert phase4.degree_sequence(graph) == degrees

    def test_generation_is_deterministic(self):
        degrees = phase4.degree_sequence(phase4.sierpinski_graph(2))
        first, first_attempts = phase4.configuration_null(degrees, 1042)
        second, second_attempts = phase4.configuration_null(degrees, 1042)
        assert first_attempts == second_attempts
        assert np.array_equal(first.adjacency, second.adjacency)

    def test_rejects_odd_degree_sum(self):
        with pytest.raises(ValueError):
            phase4.configuration_null([1, 2], 42)


class TestSmallPipeline:
    def test_pipeline_runs_at_small_levels(self):
        payload = phase4.run_phase4(
            levels=(2, 3),
            ratio_levels=(2, 3),
            n_configs=3,
            n_bootstrap=50,
            convergence_levels=(2, 3),
            exact_levels=(),
            tol_check_levels=(2, 3),
        )
        assert payload["verdict"] in (
            "supported_geometry",
            "supported_coin_only",
            "inconclusive",
        )
        assert payload["verdict_including_convergence"] in (
            "supported_geometry",
            "supported_coin_only",
            "inconclusive",
        )
        assert set(payload["primary"]) == set(phase4.MODEL_KEYS)

        for model, entry in payload["primary"].items():
            sierpinski = payload["graphs"]["sierpinski"]
            low = sierpinski["2"]["models"][model]["I"]
            high = sierpinski["3"]["models"][model]["I"]
            assert entry["I_sierpinski_low"] == pytest.approx(low)
            assert entry["I_sierpinski_high"] == pytest.approx(high)
            assert entry["R_sierpinski"] == pytest.approx(high / low)
            assert len(entry["null_R"]) == 3
            assert entry["p_value"] == pytest.approx(
                (1 + sum(value >= high / low for value in entry["null_R"]))
                / 4
            )
            low_ci, high_ci = entry["bootstrap"]["ci95_mean"]
            assert low_ci <= high_ci
            assert np.isfinite(entry["alpha"])
            assert "convergence" in sierpinski["2"]["models"][model]
            window = sierpinski["2"]["models"][model]["convergence"][
                "window"
            ]
            assert window == [
                2 * sierpinski["2"]["diameter"],
                10 * sierpinski["2"]["diameter"],
            ]

        for model in phase4.MODEL_KEYS:
            entry = payload["graphs"]["sierpinski"]["2"]["models"][model]
            assert np.isfinite(entry["I"])
            assert np.isfinite(entry["p_ret"])
            assert entry["I"] >= 1.0 / payload["graphs"]["sierpinski"]["2"]["n"]

        for level in ("2", "3"):
            configs = payload["graphs"]["configuration"][level]
            assert len(configs) == 3
            reference = payload["graphs"]["sierpinski"][level][
                "degree_sequence"
            ]
            for config in configs:
                assert config["degree_sequence"] == reference
                assert config["attempts"] >= 1
                for model in phase4.MODEL_KEYS:
                    assert np.isfinite(config["models"][model]["I"])
                    assert np.isfinite(config["models"][model]["p_ret"])

        for model in phase4.PRIMARY_MODELS:
            stability = payload["tolerance_stability"][model]
            assert set(stability["checks"]) == {"1e-09", "1e-11"}
            for check in stability["checks"].values():
                assert np.isfinite(check["R"])
                assert "stable" in check
