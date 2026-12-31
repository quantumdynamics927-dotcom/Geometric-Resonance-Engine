"""Tests for the Phase-3 Peierls and IFS multifractality experiments."""

from pathlib import Path

import numpy as np
import pytest

from gre.audit.peierls_multifractal import (
    balanced_arc_cells,
    build_peierls_operator,
    gap_ratio,
    loschmidt_echo,
    multifractal_distribution,
    multifractal_experiment,
    peierls_experiment,
    renyi_fit,
    sierpinski_arc_cells,
)
from gre.compiler.decimation import sierpinski_ifs_graph
from gre.core.graph import GraphModel
from gre.fractals.registry import FractalRegistry
from gre.simulation.arc_walk import build_arc_operator


class TestPeierlsOperator:
    @pytest.mark.parametrize("level", [2, 3])
    def test_unitarity_and_flux(self, level):
        graph = sierpinski_ifs_graph(level)
        op = build_peierls_operator(
            graph, coin="grover", flux=np.pi / 2, dense=True
        )
        deviation = np.max(
            np.abs(op.U @ op.U.conj().T - np.eye(op.dimension))
        )
        assert deviation <= 1e-12
        assert op.cycle_kind == "triangles"
        assert np.all(np.isfinite(op.peierls_phases))

    def test_zero_flux_is_standard_arc_operator(self):
        graph = sierpinski_ifs_graph(2)
        peierls = build_peierls_operator(
            graph, coin="hadamard", flux=0.0, dense=True
        )
        standard = build_arc_operator(graph, coin="hadamard", dense=True)
        assert np.allclose(peierls.U, standard.U)

    def test_gap_ratio_in_unit_interval(self):
        graph = sierpinski_ifs_graph(2)
        op = build_peierls_operator(graph, coin="grover", flux=np.pi / 2)
        value = gap_ratio(op.U)
        assert 0.0 <= value <= 1.0

    def test_loschmidt_identical_operators(self):
        graph = sierpinski_ifs_graph(2)
        op = build_peierls_operator(graph, coin="grover", flux=0.0)
        result = loschmidt_echo(
            op.U, op.U, n_pairs=10, message_length=4, seed=42
        )
        assert result["mean_loschmidt"] == pytest.approx(1.0, abs=1e-12)
        assert result["collisions"] == 10


class TestIFSCells:
    def test_cell_index_range(self):
        graph = sierpinski_ifs_graph(3)
        geometry = FractalRegistry.create(
            "sierpinski", level=3, route="ifs"
        )
        positions = [node.position for node in geometry.nodes]
        for k in (1, 2, 3):
            cells = sierpinski_arc_cells(graph, positions, k)
            assert len(cells) == 2 * int(graph.adjacency.sum() / 2)
            assert cells.min() >= 0
            assert cells.max() < 3 ** k

    def test_balanced_cells(self):
        cells = balanced_arc_cells(1458, 4)
        assert len(cells) == 1458
        assert cells.min() == 0
        assert cells.max() == 80

    def test_renyi_fit_uniform(self):
        masses = []
        for k in range(1, 5):
            n = 3 ** k
            masses.append(np.ones(n) / n)
        fit = renyi_fit(masses)
        assert fit["D1"] == pytest.approx(1.0, abs=1e-10)
        assert fit["D2"] == pytest.approx(1.0, abs=1e-10)
        assert abs(fit["delta_D"]) <= 1e-10
        assert fit["R2_min"] >= 0.999


class TestMultifractalDistribution:
    def test_small_distribution(self):
        graph = sierpinski_ifs_graph(3)
        geometry = FractalRegistry.create(
            "sierpinski", level=3, route="ifs"
        )
        positions = [node.position for node in geometry.nodes]
        cells = {
            k: sierpinski_arc_cells(graph, positions, k)
            for k in range(1, 4)
        }
        op = build_arc_operator(graph, coin="hadamard", dense=True)
        result = multifractal_distribution(op.U, cells, max_k=3)
        assert result["n_states"] == op.dimension
        assert len(result["delta_D"]) == op.dimension
        assert np.isfinite(result["median_D1"])
        assert np.isfinite(result["median_D2"])
        assert np.isfinite(result["median_delta_D"])


class TestSmallExperiments:
    def test_small_peierls_experiment(self):
        report = peierls_experiment(
            level=2,
            flux=np.pi / 2,
            coins=("grover", "hadamard"),
            n_pairs=5,
            message_length=4,
            seed=42,
            control_n=16,
            control_pairs=5,
        )
        assert report["overall_verdict"] in (
            "supported", "inconclusive", "refuted"
        )
        assert set(report["coins"]) == {"grover", "hadamard"}
        for coin in report["coins"].values():
            assert coin["unitarity_deviation"] <= 1e-12

    def test_small_multifractal_experiment(self):
        report = multifractal_experiment(
            level=3,
            coins=("hadamard",),
            max_k=2,
            seed=42,
            triangular_n=20,
        )
        assert report["overall_verdict"] in (
            "supported", "inconclusive", "refuted"
        )
        main = report["coins"]["hadamard"]["main"]
        assert np.isfinite(main["median_D1"])
        assert np.isfinite(main["median_D2"])
        assert np.isfinite(main["median_delta_D"])


class TestBuildConfig:
    def test_out_excluded_from_build(self):
        text = (
            Path(__file__).resolve().parents[1] / "pyproject.toml"
        ).read_text()
        assert '"out/**"' in text
        assert '"dist/**"' in text
        assert 'packages = ["gre"]' in text


class TestVersion030:
    def test_bronze_angle_corrected(self):
        from gre.quantum.angles import (
            BRONZE_ANGLE,
            BRONZE_NUMBER,
            GOLDEN_ANGLE,
            SILVER_ANGLE,
        )

        expected_bronze = (np.pi / 3) * (5 - np.sqrt(13))
        assert BRONZE_ANGLE == pytest.approx(expected_bronze)
        assert BRONZE_NUMBER == pytest.approx((3 + np.sqrt(13)) / 2)
        # The same n-dependent metallic-angle convention for n=1,2,3.
        assert GOLDEN_ANGLE == pytest.approx(np.pi * (3 - np.sqrt(5)))
        assert SILVER_ANGLE == pytest.approx(np.pi * (2 - np.sqrt(2)))
        for n, value in ((1, GOLDEN_ANGLE), (2, SILVER_ANGLE),
                         (3, BRONZE_ANGLE)):
            assert value == pytest.approx(
                (np.pi / n) * (n + 2 - np.sqrt(n ** 2 + 4))
            )
        old_formula = 2 * np.pi * (1 - 1 / (2 + 3 ** (1 / 3)))
        assert abs(old_formula - BRONZE_ANGLE) > 1.0

    def test_package_version_and_license(self):
        import gre

        assert gre.__version__ == "0.6.0"
        text = (
            Path(__file__).resolve().parents[1] / "pyproject.toml"
        ).read_text()
        assert "AGPL-3.0-only" in text
        assert "MIT License" not in text

    def test_readme_is_neutral(self):
        text = (
            Path(__file__).resolve().parents[1] / "README.md"
        ).read_text()
        assert "spatial_min_entropy_not_90B" in text
        assert "experimental" in text.lower()
