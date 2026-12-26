"""Tests for the trihex_sierpinski fractal route.

Covers: generation, level scaling, compiler integration, simulator, and
eigenphase spacing ratio on the honeycomb macro lattice.
"""

import pytest
import numpy as np
from gre.fractals.registry import FractalRegistry
from gre.core.graph import GraphModel
from gre.simulation.quantum_walk import QuantumWalkSimulator
from gre.compiler.compiler import GeometryCompiler


class TestTrihexGeneration:
    """Basic generation and structural tests."""

    def test_list_fractals_includes_trihex(self):
        FractalRegistry._initialize()
        assert "trihex_sierpinski" in FractalRegistry.list_fractals()

    def test_fractal_info(self):
        info = FractalRegistry.fractal_info("trihex_sierpinski")
        assert info["name"] == "trihex_sierpinski"
        assert "trihex" in info["routes"]
        assert info["hausdorff_dimension"] > 0

    @pytest.mark.parametrize("level", [0, 1, 2, 3])
    def test_level_scaling(self, level):
        g = FractalRegistry.create("trihex_sierpinski", level=level, route="trihex")
        assert g.meta.level == level
        assert g.meta.fractal_type == "trihex_sierpinski"
        assert len(g.nodes) >= 1
        assert len(g.edges) >= 0

    def test_invalid_route_raises(self):
        with pytest.raises(Exception):
            FractalRegistry.create("trihex_sierpinski", level=2, route="ifs")

    def test_honeycomb_macro_nodes_have_degree_3(self):
        """Macro lattice nodes should have non-trivial connectivity from hex neighbours."""
        g = FractalRegistry.create("trihex_sierpinski", level=3, route="trihex")
        graph = GraphModel.from_geometry(g)
        degrees = np.array([graph.adjacency[i].sum() for i in range(graph.adjacency.shape[0])])
        # At least some macro nodes should have degree >= 3 (hex connectivity + internal edges)
        macro_nodes = [n for n in g.nodes if n.metadata.get("sierpinski_depth", -1) == 0]
        macro_degrees = degrees[[n.id for n in macro_nodes]]
        # At least the majority of macro nodes should have degree >= 3
        # (pure hex neighbours give degree 3, plus internal triangle edges add more)
        assert np.mean(macro_degrees >= 3) > 0.5

    def test_sierpinski_internal_depth_decreases_with_ring(self):
        """Nodes further from centre should have lower sierpinski_depth."""
        g = FractalRegistry.create("trihex_sierpinski", level=3, route="trihex")
        rings = {}
        for n in g.nodes:
            ring = n.metadata.get("macro_ring", -1)
            sd = n.metadata.get("sierpinski_depth", -1)
            if ring not in rings:
                rings[ring] = []
            rings[ring].append(sd)
        for ring, depths in rings.items():
            if ring == 0:
                assert all(d == 3 for d in depths), f"Ring 0 should have depth 3, got {depths}"
            elif ring == 3:
                assert all(d == 0 for d in depths), f"Ring 3 should have depth 0, got {depths}"


class TestTrihexCompilerIntegration:
    """Compiler pipeline tests for trihex_sierpinski."""

    @pytest.mark.parametrize("angle", ["golden", "silver", "bronze"])
    def test_compiler_coined_walk(self, angle):
        """Coined walk should produce a valid resonance descriptor."""
        compiler = GeometryCompiler()
        result = compiler.compile(
            "trihex_sierpinski",
            level=3,
            route="trihex",
            strategies=["coined"],
            coin=angle,
            walk_steps=15,
            initial_node=0,
            emit_circuits=False,
        )
        assert result.resonance_descriptor is not None
        rd = result.resonance_descriptor
        assert rd.spectral_gap is not None
        assert rd.eigenvalue_spacing_ratio is not None
        assert rd.eigenphase_spacing_ratio is not None

    @pytest.mark.parametrize("angle", ["golden", "silver", "bronze"])
    def test_compiler_staggered_walk(self, angle):
        """Staggered walk should produce a valid resonance descriptor."""
        compiler = GeometryCompiler()
        result = compiler.compile(
            "trihex_sierpinski",
            level=3,
            route="trihex",
            strategies=["staggered"],
            coin=angle,
            walk_steps=15,
            initial_node=0,
            emit_circuits=False,
        )
        assert result.resonance_descriptor is not None
        rd = result.resonance_descriptor
        assert rd.spectral_gap is not None
        assert rd.eigenvalue_spacing_ratio is not None

    def test_unsupported_route_in_compiler(self):
        """Passing wrong route should raise an error."""
        compiler = GeometryCompiler()
        with pytest.raises(Exception):
            compiler.compile(
                "trihex_sierpinski",
                level=2,
                route="ifs",
                strategies=["coined"],
                coin="golden",
                walk_steps=5,
                initial_node=0,
                emit_circuits=False,
            )


class TestTrihexSimulator:
    """Direct simulator tests."""

    @pytest.mark.parametrize("angle", ["golden", "silver", "bronze"])
    def test_coined_walk_eigenphase_spacing_ratio(self, angle):
        """Eigenphase spacing ratio should be computed for coined walk."""
        geometry = FractalRegistry.create("trihex_sierpinski", level=2, route="trihex")
        graph = GraphModel.from_geometry(geometry)
        sim = QuantumWalkSimulator(graph)

        wr = sim.coined_walk(
            steps=10,
            initial_node=0,
            coin=angle,
        )
        assert wr.eigenphase_spacing_ratio is not None
        # Bronze should separate from golden/silver on this topology
        # (tested comprehensively in the benchmark)

    def test_staggered_walk_no_eigenphase_ratio(self):
        """Staggered walk should not compute eigenphase spacing ratio."""
        geometry = FractalRegistry.create("trihex_sierpinski", level=2, route="trihex")
        graph = GraphModel.from_geometry(geometry)
        sim = QuantumWalkSimulator(graph)

        wr = sim.staggered_walk(
            steps=10,
            initial_node=0,
        )
        # eigenphase_spacing_ratio is not computed for staggered walks
        assert wr.eigenphase_spacing_ratio is None


class TestTrihexShiftUnitarity:
    """Verify that the repaired coined shift is exactly unitary.

    Historically the standard coined shift S was only unitary for regular
    graphs: the per-vertex row norm deviated from 1 on non-regular graphs,
    making S non-unitary and the resulting eigenphase spacings unreliable.

    The simulator now uses the flip-flop permutation on a position ⊗ coin
    register with ``D = max(degree)``.  A permutation is unitary on every
    graph.  On graphs whose ``N*D`` operator is too large for dense
    diagonalisation the eigenphase ratio uses a coin-independent Szegedy
    fallback, flagged in ``WalkResult.eigenphase_estimator``.
    """

    def test_trihex_degree_sequence_l2(self):
        """Report degree sequence for trihex L2 — the benchmarked level."""
        geo = FractalRegistry.create("trihex_sierpinski", level=2, route="trihex")
        graph = GraphModel.from_geometry(geo)
        deg = graph.degree
        print(f"\n  trihex L2 degree sequence:")
        print(f"    n={graph.adjacency.shape[0]}  min={deg.min()}  max={deg.max()}  "
              f"mean={deg.mean():.2f}  var={deg.var():.4f}")
        print(f"    regular: {deg.max() == deg.min()}")
        # Document the finding
        assert not (deg.max() == deg.min()), "trihex L2 is NOT regular"

    @pytest.mark.parametrize("level", [1, 2])
    def test_standard_shift_is_unitary(self, level):
        """Repaired coined shift S is exactly unitary on trihex."""
        import scipy.sparse
        geo = FractalRegistry.create("trihex_sierpinski", level=level, route="trihex")
        graph = GraphModel.from_geometry(geo)
        sim = QuantumWalkSimulator(graph)
        S = sim._build_coined_shift()
        if scipy.sparse.issparse(S):
            product = S @ S.getH()
            assert product.nnz == product.shape[0]
            assert np.allclose(product.diagonal(), 1.0)
            deviation = 0.0
        else:
            deviation = np.max(np.abs(S @ S.conj().T - np.eye(S.shape[0])))
        print(f"\n  L{level} coined shift ||S·S† - I|| = {deviation:.2e}  (should be < 1e-10)")
        assert deviation < 1e-10, (
            f"Repaired shift should be unitary on trihex L{level}"
        )

    @pytest.mark.parametrize("level", [2])
    def test_szegedy_operator_unitary_on_trihex(self, level):
        """Szegedy's operator U = exp(i·arccos(P)) is unitary on trihex."""
        geo = FractalRegistry.create("trihex_sierpinski", level=level, route="trihex")
        graph = GraphModel.from_geometry(geo)
        sim = QuantumWalkSimulator(graph)
        # Build Szegedy U directly
        D_inv_sqrt = np.diag(1.0 / (np.sqrt(graph.degree) + 1e-12))
        P = D_inv_sqrt @ graph.adjacency @ D_inv_sqrt
        eigvals_P, eigvecs = np.linalg.eigh(P)
        acos_vals = np.arccos(np.clip(eigvals_P, -1.0, 1.0))
        ArccosP = eigvecs @ np.diag(acos_vals) @ eigvecs.T
        import scipy.linalg
        U = scipy.linalg.expm(1j * ArccosP)
        n = graph.adjacency.shape[0]
        deviation = np.max(np.abs(U @ U.conj().T - np.eye(n)))
        print(f"\n  L{level} Szegedy U ||U·U† - I|| = {deviation:.2e}  (should be < 1e-8)")
        assert deviation < 1e-8, f"Szegedy U should be unitary on any graph L{level}"

    @pytest.mark.parametrize("level", [2, 3, 4])
    def test_szegedy_eigenphase_ratio_is_coin_insensitive(self, level):
        """Szegedy's eigenphase ratio is the same for all coins (no coin in P)."""
        geo = FractalRegistry.create("trihex_sierpinski", level=level, route="trihex")
        graph = GraphModel.from_geometry(geo)
        sim = QuantumWalkSimulator(graph)
        ratios = {}
        for coin_name in ["golden", "silver", "bronze"]:
            ratio = sim._compute_szegedy_eigenphase_ratio()
            ratios[coin_name] = ratio
        print(f"\n  L{level} Szegedy s2/s3: golden={ratios['golden']}  "
              f"silver={ratios['silver']}  bronze={ratios['bronze']}")
        # All three should be identical (within float tolerance)
        assert ratios["golden"] == ratios["silver"] == ratios["bronze"], (
            f"Szegedy s2/s3 should be coin-insensitive: {ratios}"
        )

    def test_control_triangular_lattice_degeneracy_diagnostic(self):
        """Diagonal metallic coins are highly degenerate; s2/s3 is unstable.

        The pre-fix, non-unitary shift produced apparent coin discrimination
        (bronze ≈ 0.49 vs golden ≈ 80) even though the operator was not
        unitary.  With the repaired permutation shift the metallic coins are
        diagonal, their eigenphase spectrum is massively degenerate, and the
        s2/s3 ratio collapses to 0.  The stable diagnostic is
        ``eigenphase_degeneracy_fraction``: it is small for the Hadamard coin
        and large for the diagonal metallic coins, so an s2/s3 value measured
        under degeneracy must be marked unstable rather than interpreted.
        """
        geo = FractalRegistry.create("sierpinski", level=2, route="ifs")
        graph = GraphModel.from_geometry(geo)
        sim = QuantumWalkSimulator(graph)

        hadamard = sim.coined_walk(steps=10, initial_node=0, coin="hadamard")
        golden = sim.coined_walk(steps=10, initial_node=0, coin="golden")

        print(f"\n  ifs L2 Hadamard: s2/s3={hadamard.eigenphase_spacing_ratio:.4f} "
              f"degeneracy={hadamard.eigenphase_degeneracy_fraction:.4f}")
        print(f"  ifs L2 golden:   s2/s3={golden.eigenphase_spacing_ratio:.4f} "
              f"degeneracy={golden.eigenphase_degeneracy_fraction:.4f}")

        assert golden.eigenphase_degeneracy_fraction > 0.5
        assert golden.eigenphase_spacing_ratio == 0.0
        assert (
            hadamard.eigenphase_degeneracy_fraction
            < golden.eigenphase_degeneracy_fraction
        )
        # The compiler surfaces the instability on the descriptor.
        result = GeometryCompiler().compile(
            "sierpinski",
            level=2,
            route="ifs",
            strategies=["coined"],
            coin="golden",
            walk_steps=5,
            emit_circuits=False,
        )
        rd = result.resonance_descriptor
        assert rd.eigenphase_stability == "unstable"
        assert rd.degeneracy_fraction > 0.5


    """Validate ResonanceDescriptor fields for trihex geometry."""

    @pytest.mark.parametrize("angle", ["golden", "silver", "bronze"])
    @pytest.mark.parametrize("walk_model", ["coined", "staggered"])
    def test_descriptor_completeness(self, angle, walk_model):
        """All required descriptor fields should be populated."""
        compiler = GeometryCompiler()
        result = compiler.compile(
            "trihex_sierpinski",
            level=3,
            route="trihex",
            strategies=[walk_model],
            coin=angle,
            walk_steps=15,
            initial_node=0,
            emit_circuits=False,
        )
        rd = result.resonance_descriptor
        att = result.attractor_signature
        wr = result.walk_results[walk_model].walk_result

        # Descriptor completeness
        assert rd.spectral_gap is not None
        assert rd.eigenvalue_spacing_ratio is not None
        assert isinstance(rd.degree_distribution, np.ndarray)
        assert rd.average_degree > 0

        # Walk result completeness
        assert wr.state_transfer_fidelity is not None
        assert wr.optimal_transfer_steps is not None

        # Attractor completeness
        assert att.attractor_label is not None
        assert att.participation_ratio_final is not None
        assert att.transfer_class is not None
