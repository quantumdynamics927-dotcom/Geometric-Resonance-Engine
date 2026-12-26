"""Fast regression tests for the phase-1 decimation / ENAQT work.

These tests deliberately use small graphs (levels 2-3, N = 9) so the whole
module runs in a few seconds.
"""

import numpy as np
import pytest
import scipy.sparse

from gre.compiler.decimation import (
    build_catalog,
    catalog_multiset,
    compare_extended_catalog,
    compare_spectrum_to_catalog,
    extended_catalog,
    preimage_series_test,
    preimages,
    sierpinski_ifs_graph,
)
from gre.compiler.resonance import eigenspace_chi
from gre.core.graph import GraphModel
from gre.fractals.registry import FractalRegistry
from gre.noise.enaqt import (
    configuration_model,
    dephase_position,
    run_enaqt_sweep,
    simulate_arc_dephased_walk,
    simulate_dephased_walk,
    triangular_lattice,
)
from gre.simulation.arc_walk import (
    arc_chi_bar,
    arc_chi_bar_for_graph,
    arc_walk,
    build_arc_operator,
    grover_coin,
)
from gre.simulation.quantum_walk import QuantumWalkSimulator


class TestSierpinskiGeneration:
    def test_ifs_vertex_counts(self):
        expected = {2: 15, 3: 42, 4: 123, 5: 366, 6: 1095}
        for level, count in expected.items():
            graph = sierpinski_ifs_graph(level)
            assert graph.adjacency.shape[0] == count

    def test_ifs_degree_range(self):
        graph = sierpinski_ifs_graph(3)
        degree = np.asarray(graph.degree, dtype=int)
        assert degree.min() == 2
        assert degree.max() == 4


class TestDecimationCatalog:
    @pytest.mark.parametrize("level", [2, 3, 4])
    def test_series_5_6_embedded_exactly(self, level):
        graph = sierpinski_ifs_graph(level)
        comparison = compare_spectrum_to_catalog(graph, level, tol=1e-10)
        assert comparison["series_embedded"] is True
        assert comparison["unmatched_catalog"] == []
        assert comparison["multiplicity_mismatches"] == []
        assert comparison["max_deviation"] <= 1e-10
        # The finite graph has extra non-catalog modes.
        assert comparison["full_equality"] is False
        assert comparison["unmatched_spectrum"] > 0

    def test_catalog_multiplicities_level4(self):
        entries = build_catalog(4)
        mult = {(round(e.value, 9), e.series): e.multiplicity for e in entries}
        # Series 5 seed and its depth-1 preimages.
        assert mult[(5.0, "5")] == 13
        a, b = preimages(5.0)
        assert mult[(round(a, 9), "5")] == 4
        assert mult[(round(b, 9), "5")] == 4
        # Series 6 seed and its live depth-1 child 3.
        assert mult[(6.0, "6")] == 39
        assert mult[(3.0, "6")] == 12

    def test_catalog_size_levels(self):
        sizes = {level: catalog_multiset(level).size for level in range(2, 7)}
        assert sizes == {2: 6, 3: 21, 4: 82, 5: 285, 6: 934}


class TestCoinedWalkIntegrity:
    @pytest.mark.parametrize("level", [2, 3])
    def test_coined_operator_unitary(self, level):
        graph = sierpinski_ifs_graph(level)
        sim = QuantumWalkSimulator(graph)
        U, _ = sim.build_coined_operator("hadamard")
        deviation = np.linalg.norm(U @ U.conj().T - np.eye(U.shape[0]))
        assert deviation <= 1e-10

    @pytest.mark.parametrize("level", [2, 3])
    def test_shift_is_unitary(self, level):
        graph = sierpinski_ifs_graph(level)
        sim = QuantumWalkSimulator(graph)
        shift = sim._build_coined_shift()
        if scipy.sparse.issparse(shift):
            product = shift @ shift.getH()
            assert product.nnz == product.shape[0]
            assert np.allclose(product.diagonal(), 1.0)
        else:
            deviation = np.linalg.norm(
                shift @ shift.conj().T - np.eye(shift.shape[0])
            )
            assert deviation <= 1e-10

    @pytest.mark.parametrize("coin", ["hadamard", "grover", "golden", "silver", "bronze"])
    def test_diagonalized_step_equals_iterated(self, coin):
        graph = sierpinski_ifs_graph(2)
        sim = QuantumWalkSimulator(graph)
        U, D = sim.build_coined_operator(coin)
        blocks, _ = sim._coin_blocks(coin)
        perm = sim._coined_permutation(D)

        rng = np.random.default_rng(7)
        state = rng.standard_normal(sim.n * D) + 1j * rng.standard_normal(
            sim.n * D
        )
        state /= np.linalg.norm(state)

        diagonalised = U @ state
        iterated = sim._apply_coin(state, blocks, D)[perm]
        assert np.linalg.norm(diagonalised - iterated) <= 1e-10

    def test_kronecker_order_is_position_tensor_coin(self):
        # On a 2-regular graph (a cycle) the position ⊗ coin ordering reduces
        # to kron(I_N, C) with the coin on the right.
        graph = GraphModel(
            adjacency=np.array(
                [
                    [0, 1, 0, 1],
                    [1, 0, 1, 0],
                    [0, 1, 0, 1],
                    [1, 0, 1, 0],
                ],
                dtype=float,
            ),
            laplacian=None,
        )
        sim = QuantumWalkSimulator(graph)
        coin = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        blocks, D = sim._coin_blocks("hadamard")
        assert D == 2
        rng = np.random.default_rng(3)
        state = rng.standard_normal(8) + 1j * rng.standard_normal(8)
        applied = sim._apply_coin(state, blocks, D)
        kron = np.kron(np.eye(sim.n), coin) @ state
        assert np.linalg.norm(applied - kron) <= 1e-12

    def test_degeneracy_metric_flags_metallic_coins(self):
        graph = sierpinski_ifs_graph(2)
        sim = QuantumWalkSimulator(graph)
        metallic = sim.coined_walk(steps=5, coin="golden")
        hadamard = sim.coined_walk(steps=5, coin="hadamard")
        assert metallic.eigenphase_degeneracy_fraction is not None
        assert metallic.eigenphase_degeneracy_fraction > 0.5
        assert metallic.eigenphase_spacing_ratio == 0.0
        assert hadamard.eigenphase_degeneracy_fraction < (
            metallic.eigenphase_degeneracy_fraction
        )


class TestChiBar:
    def test_chi_barra_saturates(self):
        chi4 = eigenspace_chi(sierpinski_ifs_graph(4))[1]
        chi6 = eigenspace_chi(sierpinski_ifs_graph(6))[1]
        ratio = chi6 / chi4
        assert ratio >= 0.40
        assert chi6 > 10 * (1.0 / 1095)  # far above the 1/N null scaling

    def test_chi_x_matches_explicit_projectors(self):
        graph = sierpinski_ifs_graph(3)
        chi, chi_bar = eigenspace_chi(graph, degeneracy_tol=1e-8)
        lap = np.asarray(graph.laplacian, dtype=float)
        evals, evecs = np.linalg.eigh(lap)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]

        total = 0.0
        start = 0
        for k in range(1, len(evals) + 1):
            if k == len(evals) or abs(evals[k] - evals[start]) > 1e-8:
                basis = evecs[:, start:k]
                projector = basis @ basis.conj().T
                total += np.sum(np.real(np.diag(projector)) ** 2)
                start = k
        assert np.isclose(np.sum(chi), total)
        assert np.isclose(chi_bar, total / graph.adjacency.shape[0])

    def test_null_control_decays(self):
        graph = sierpinski_ifs_graph(4)
        config = configuration_model(
            graph.degree.astype(int), np.random.default_rng(11)
        )
        _, chi_config = eigenspace_chi(config)
        _, chi_gasket = eigenspace_chi(graph)
        assert chi_gasket > 5 * chi_config


class TestDephasing:
    def test_p_zero_matches_unitary_walk(self):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        noisy = simulate_dephased_walk(
            graph, coin="grover", steps=8, p_phi=0.0
        )
        unitary = QuantumWalkSimulator(graph).coined_walk(
            steps=8, coin="grover"
        )
        assert np.max(np.abs(noisy.probabilities - unitary.probabilities)) < 1e-12

    def test_dephasing_kills_inter_position_coherence(self):
        rho = np.zeros((4, 4), dtype=complex)
        # 2 positions x 2 coin states; put coherence between positions.
        rho[0, 2] = rho[2, 0] = 1.0
        rho[0, 0] = rho[2, 2] = 0.5
        out = dephase_position(rho, n=2, coin_dim=2, p=1.0)
        assert out[0, 2] == 0.0
        assert out[2, 0] == 0.0
        assert out[0, 0] == 0.5  # intra-position population kept

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_min_entropy_bounds_and_trace(self, p):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        result = simulate_dephased_walk(
            graph, coin="grover", steps=6, p_phi=p
        )
        assert np.isclose(result.probabilities.sum(), 1.0)
        assert 0.0 <= result.h_inf <= np.log2(graph.adjacency.shape[0]) + 1e-9

    def test_haar_is_reproducible(self):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        rng_a = np.random.default_rng(123)
        rng_b = np.random.default_rng(123)
        sim = QuantumWalkSimulator(graph)
        blocks_a = [
            sim._haar_unitary(max(int(d), 1), rng_a)
            for d in np.asarray(sim.degree, dtype=int)
        ]
        blocks_b = [
            sim._haar_unitary(max(int(d), 1), rng_b)
            for d in np.asarray(sim.degree, dtype=int)
        ]
        for a, b in zip(blocks_a, blocks_b):
            assert np.allclose(a, b)

    def test_triangular_control_has_expected_size(self):
        lattice = triangular_lattice(9)
        assert lattice.adjacency.shape[0] == 9


class TestExtendedCatalog:
    @pytest.mark.parametrize("level", [2, 3, 4])
    def test_extended_catalog_covers_full_spectrum(self, level):
        graph = sierpinski_ifs_graph(level)
        result = compare_extended_catalog(graph, level, tol=1e-10)
        assert result["full_equality"] is True
        assert result["fraction_covered"] == 1.0
        assert result["unmatched_spectrum"] == 0
        assert result["matched"] == result["n"]
        assert result["max_deviation"] <= 1e-10

    def test_extended_complement_count_formula(self):
        for level in [3, 4, 5, 6]:
            graph = sierpinski_ifs_graph(level)
            result = compare_extended_catalog(graph, level, tol=1e-10)
            assert result["extended_complement_count_observed"] == (
                result["extended_complement_count_formula"]
            )
        # Level 2 is the documented exception (the forbidden value 2 is
        # already carried by the 6-series).
        graph = sierpinski_ifs_graph(2)
        result = compare_extended_catalog(graph, 2, tol=1e-10)
        assert result["extended_complement_count_observed"] == 9

    def test_extended_complement_is_not_f_preimages(self):
        graph = sierpinski_ifs_graph(3)
        result = preimage_series_test(3, graph)
        assert result["numerical_values"] > 0
        assert result["fraction_matched"] == 0.0

    def test_extended_catalog_includes_zero_once(self):
        entries = extended_catalog(3, sierpinski_ifs_graph(3))
        zeros = [e for e in entries if e.series == "0"]
        assert len(zeros) == 1
        assert zeros[0].value == 0.0
        assert zeros[0].multiplicity == 1


class TestGroverCoinAndArcSpace:
    def test_grover_matrix_is_real_diffusion(self):
        for d in [2, 3, 4]:
            coin = grover_coin(d)
            expected = (2.0 / d) * np.ones((d, d)) - np.eye(d)
            assert np.allclose(coin, expected)
            assert np.max(np.abs(coin @ coin.conj().T - np.eye(d))) <= 1e-12
        # d=2 Grover is the dense NOT matrix, not a diagonal phase.
        assert np.allclose(grover_coin(2), np.array([[0, 1], [1, 0]]))
        assert np.count_nonzero(np.abs(grover_coin(3)) > 1e-12) > 3

    @pytest.mark.parametrize("level", [2, 3])
    def test_arc_dimension_exact_no_padding(self, level):
        graph = sierpinski_ifs_graph(level)
        edges = int(graph.adjacency.sum() / 2)
        op = build_arc_operator(graph, coin="grover")
        assert op.dimension == 2 * edges
        assert op.dimension == sum(len(x) for x in op.node_arcs)

    @pytest.mark.parametrize("level", [2, 3])
    def test_arc_operator_unitary(self, level):
        graph = sierpinski_ifs_graph(level)
        op = build_arc_operator(graph, coin="grover")
        deviation = np.max(
            np.abs(op.U @ op.U.conj().T - np.eye(op.dimension))
        )
        assert deviation <= 1e-10

    def test_arc_chi_bar_finite_and_coin_dependent(self):
        graph = sierpinski_ifs_graph(3)
        grover = arc_chi_bar_for_graph(graph, coin="grover")
        hadamard = arc_chi_bar_for_graph(graph, coin="hadamard")
        assert grover["chi_bar"] > 0
        assert hadamard["chi_bar"] > 0
        assert grover["chi_bar"] != hadamard["chi_bar"]
        assert grover["dimension"] == 2 * int(graph.adjacency.sum() / 2)
        assert grover["coin_kind"] == "mixing"

    def test_arc_walk_probabilities_normalised(self):
        graph = sierpinski_ifs_graph(2)
        op = build_arc_operator(graph, coin="grover")
        result = arc_walk(op, steps=6, initial_node=0)
        assert np.isclose(result["probabilities"].sum(), 1.0)
        assert np.all(result["probabilities"] >= -1e-12)


class TestArcDephasing:
    def test_p_zero_matches_arc_walk(self):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        op = build_arc_operator(graph, coin="grover")
        noisy = simulate_arc_dephased_walk(
            graph, operator=op, steps=8, p_phi=0.0
        )
        clean = arc_walk(op, steps=8, initial_node=0)
        assert np.max(
            np.abs(noisy.probabilities - clean["probabilities"])
        ) < 1e-12

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_arc_min_entropy_and_trace(self, p):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        result = simulate_arc_dephased_walk(
            graph, coin="grover", steps=6, p_phi=p
        )
        assert np.isclose(result.probabilities.sum(), 1.0)
        assert 0.0 <= result.h_inf <= np.log2(9) + 1e-9

    def test_sweep_reports_arc_metadata(self):
        graph = GraphModel.from_geometry(
            FractalRegistry.create("sierpinski", level=2, route="hanoi")
        )
        sweep = run_enaqt_sweep(
            {"g": graph},
            coins=["grover"],
            p_values=np.array([0.0, 0.5, 1.0]),
            steps=4,
            haar_trials=2,
            seed=42,
            use_arc=True,
        )
        assert sweep["use_arc_space"] is True
        assert sweep["padding_states"] == 0
        coin_data = sweep["graphs"]["g"]["coins"]["grover"]
        assert coin_data["arc_dimension"] == 30
        assert coin_data["coin_kind"] == "mixing"


class TestNormalizedChi:
    def test_arc_chi_bar_norm_in_unit_interval(self):
        graph = sierpinski_ifs_graph(3)
        result = arc_chi_bar_for_graph(graph, coin="hadamard")
        assert np.all(result["chi_x_norm"] >= 0.0)
        assert np.all(result["chi_x_norm"] <= 1.0 + 1e-12)
        assert 0.0 <= result["chi_bar_norm"] <= 1.0 + 1e-12
        # Grover too.
        grover = arc_chi_bar_for_graph(graph, coin="grover")
        assert np.all(grover["chi_x_norm"] <= 1.0 + 1e-12)

    def test_resonance_normalization_helper(self):
        from gre.compiler.resonance import normalize_chi_by_degree

        chi = np.array([0.5, 2.0, 1.0])
        degree = np.array([2, 4, 1])
        normalized = normalize_chi_by_degree(chi, degree)
        assert np.allclose(normalized, [0.125, 0.125, 1.0])

    def test_extended_complement_label(self):
        entries = extended_catalog(3, sierpinski_ifs_graph(3))
        complement = [
            e for e in entries
            if e.series == "extended_complement"
        ]
        assert len(complement) > 0
        assert not any(
            e.series in ("2", "3") for e in entries
        )
