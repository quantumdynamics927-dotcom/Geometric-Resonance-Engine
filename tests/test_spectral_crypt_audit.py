"""Fast tests for the Phase-2 a priori spectral audit."""

import numpy as np
import pytest

from gre.audit.spectral_crypt import (
    SCHEMA_VERSION,
    AuditReport,
    CoinSpec,
    _blocks_for,
    _build_operator,
    _classify_blocks,
    bh_fdr,
    build_audit_graphs,
    cycle_graph,
    empirical_metrics,
    graph_spec,
    initial_state_sensitivity,
    run_spectral_audit,
    spectral_descriptors,
)
from gre.simulation.arc_walk import build_arc_operator


def _graph(name):
    return build_audit_graphs()[name][0]


class TestSchemaAndStatistics:
    def test_schema_version(self):
        assert SCHEMA_VERSION == "1.0"

    def test_audit_report_model_defaults(self):
        report = AuditReport(
            seed=42,
            message_length=8,
            n_pairs=10,
            exact_diagonalization_cap=500,
            graphs=[],
            configs=[],
            rejected=[],
            correlations=[],
        )
        assert report.schema_version == "1.0"
        assert report.execution == "classical_simulation"
        assert report.hardware_device == "none"
        assert report.entropy_estimator == "spatial_min_entropy_not_90B"
        assert report.measurement_clean is True
        assert report.is_fallback is False

    def test_bh_fdr_is_monotone_and_bounded(self):
        p = np.array([0.001, 0.02, 0.04, 0.5])
        q = bh_fdr(p)
        assert np.all(q >= p - 1e-15)
        assert np.all(q <= 1.0)
        assert np.all(np.diff(q) >= -1e-12)


class TestGraphsAndCoins:
    def test_cycle_graph_structure(self):
        graph = cycle_graph(9)
        assert graph.adjacency.shape == (9, 9)
        assert np.all(graph.degree == 2)
        assert np.all(np.diag(graph.adjacency) == 0)

    def test_graph_spec_matches_graph(self):
        graph = cycle_graph(9)
        spec = graph_spec("cycle_9", graph, True)
        assert spec.n == 9
        assert spec.edges == 9
        assert spec.arc_dimension == 18
        assert spec.is_control is True

    def test_phase_only_vs_mixing_classification(self):
        graph = _graph("cycle_9")
        golden = _blocks_for(graph, "golden", {}, None)
        hadamard = _blocks_for(graph, "hadamard", {}, None)
        assert _classify_blocks(golden) == "phase_only"
        assert _classify_blocks(hadamard) == "mixing"

    def test_build_operator_marks_phase_only(self):
        graph = _graph("cycle_9")
        op, kind = _build_operator(
            graph, CoinSpec(name="g", family="golden", kind="mixing")
        )
        assert kind == "phase_only"
        assert op.coin_kind == "phase_only"


class TestSpectralDescriptors:
    def test_descriptor_keys_and_bounds(self):
        graph = _graph("cycle_9")
        op0, _ = _build_operator(
            graph, CoinSpec(name="h0", family="hadamard", kind="mixing")
        )
        op1, _ = _build_operator(
            graph, CoinSpec(name="g1", family="grover", kind="mixing")
        )
        descriptors = spectral_descriptors(op0, op1)
        assert set(descriptors) == {"U0", "U1", "U0U1", "U1U0"}
        for descriptor in descriptors.values():
            assert 0.0 <= descriptor.chi_bar_norm <= 1.0 + 1e-12
            assert 0.0 <= descriptor.degeneracy_fraction <= 1.0 + 1e-12
            assert descriptor.dimension == op0.dimension

    def test_initial_state_sensitivity_bounds(self):
        graph = _graph("cycle_9")
        op, _ = _build_operator(
            graph, CoinSpec(name="h", family="hadamard", kind="mixing")
        )
        sensitivity = initial_state_sensitivity(op, steps=3)
        assert 0.0 <= sensitivity <= 1.0 + 1e-12


class TestEmpiricalValidation:
    def test_same_coin_is_weaker_than_mixed(self):
        graph = _graph("cycle_9")
        h0, _ = _build_operator(
            graph, CoinSpec(name="h0", family="hadamard", kind="mixing")
        )
        h1, _ = _build_operator(
            graph, CoinSpec(name="h1", family="hadamard", kind="mixing")
        )
        g1, _ = _build_operator(
            graph, CoinSpec(name="g1", family="grover", kind="mixing")
        )
        rng = np.random.default_rng(42)
        same = empirical_metrics(h0, h1, message_length=8, n_pairs=100, rng=rng)
        mixed = empirical_metrics(h0, g1, message_length=8, n_pairs=100, rng=rng)
        assert same.degradation > mixed.degradation
        assert same.raw_collision_rate > mixed.raw_collision_rate
        assert same.mean_tv == 0.0

    def test_empirical_metrics_ranges(self):
        graph = _graph("cycle_9")
        op0, _ = _build_operator(
            graph, CoinSpec(name="h", family="hadamard", kind="mixing")
        )
        op1, _ = _build_operator(
            graph, CoinSpec(name="g", family="grover", kind="mixing")
        )
        metrics = empirical_metrics(
            op0, op1, message_length=6, n_pairs=50,
            rng=np.random.default_rng(7),
        )
        assert 0.0 <= metrics.mean_tv <= 1.0
        assert 0.0 <= metrics.raw_collision_rate <= 1.0
        assert 0.0 <= metrics.mean_h_inf <= metrics.max_h_inf + 1e-9
        assert 0.0 <= metrics.degradation <= 1.0


class TestSmallAudit:
    def test_small_audit_report(self):
        report = run_spectral_audit(
            seed=42,
            n_pairs=50,
            message_length=8,
            haar_coin_pairs=1,
            empirical_graph_names=["cycle_9"],
            descriptor_only_graph_names=[],
        )
        assert report.schema_version == "1.0"
        assert report.verdict in ("supported", "inconclusive", "refuted")
        assert len(report.configs) > 0
        assert report.timings_seconds["empirical_seconds"] >= 0
        assert any(
            r.reason == "REJECT_PHASE_ONLY" for r in report.rejected
        )
        assert all(
            c.empirical is not None for c in report.configs
        )

    def test_descriptor_only_graph_is_not_empirical(self):
        report = run_spectral_audit(
            seed=42,
            n_pairs=20,
            message_length=4,
            haar_coin_pairs=1,
            empirical_graph_names=["cycle_9"],
            descriptor_only_graph_names=["sierpinski_123"],
        )
        descriptor_only = [c for c in report.configs if c.descriptor_only]
        assert descriptor_only
        assert all(c.empirical is None for c in descriptor_only)
        assert all(
            c.graph.arc_dimension == 486 for c in descriptor_only
        )


class TestPhase2bFastPath:
    def test_identical_coins_are_rejected(self):
        report = run_spectral_audit(
            seed=42,
            n_pairs=20,
            message_length=4,
            haar_coin_pairs=0,
            empirical_graph_names=["cycle_9"],
            descriptor_only_graph_names=[],
        )
        assert report.rejected_identical_count == 2
        reasons = [r.reason for r in report.rejected]
        assert reasons.count("REJECT_IDENTICAL_COINS") == 2

    def test_fast_descriptors_ranges(self):
        from gre.audit.spectral_crypt import fast_descriptors

        graph = _graph("cycle_9")
        op0, _ = _build_operator(
            graph,
            CoinSpec(name="h", family="hadamard", kind="mixing"),
            dense=False,
        )
        op1, _ = _build_operator(
            graph,
            CoinSpec(name="g", family="grover", kind="mixing"),
            dense=False,
        )
        fast = fast_descriptors(op0, op1, seed=42)
        assert fast.commutator_norm >= 0.0
        assert 0.0 <= fast.short_step_spread <= 1.0 + 1e-12
        assert fast.steps == 5
        assert fast.n_states == 16
        assert fast.dimension == op0.dimension

    def test_bootstrap_ci_for_strong_monotone_data(self):
        from gre.audit.spectral_crypt import bootstrap_abs_rho

        x = np.arange(20, dtype=float)
        y = x + 0.01 * np.sin(x)
        result = bootstrap_abs_rho(x, y, n_resamples=200, seed=42)
        assert result["ci95"][0] > 0.9
        assert result["ci95"][1] <= 1.0

    def test_fast_analysis_and_status(self):
        report = run_spectral_audit(
            seed=42,
            n_pairs=30,
            message_length=6,
            haar_coin_pairs=1,
            empirical_graph_names=["cycle_9"],
            descriptor_only_graph_names=[],
        )
        assert report.status == "experimental"
        assert report.valid_config_count == len(
            [c for c in report.configs if c.empirical is not None]
        )
        analysis = report.fast_analysis
        assert analysis["status"] == "experimental"
        assert set(analysis["descriptors"]) == {
            "commutator_norm",
            "short_step_spread",
        }
        for row in analysis["descriptors"].values():
            assert 0.0 <= row["bootstrap_abs_rho"]["ci95"][0] <= 1.0
            assert 0.0 <= row["bootstrap_abs_rho"]["ci95"][1] <= 1.0
            assert 0.0 <= row["top10_overlap"] <= 1.0
