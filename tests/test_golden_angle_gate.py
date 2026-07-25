"""Tests for GoldenAngleRZGate and FractalGateLibrary golden-angle entry."""

from __future__ import annotations

import math
import numpy as np

import pytest

from gre.quantum import FractalGateLibrary, GoldenAngleRZGate
from gre.quantum.gates import SilverAngleRZGate, BronzeAngleRZGate, SILVER_ANGLE, BRONZE_ANGLE


# ── Constants ─────────────────────────────────────────────────────────────────
DELTA = (3 - math.sqrt(5)) * math.pi  # ≈ 2.39996 rad


# ══════════════════════════════════════════════════════════════════════════════
# GoldenAngleRZGate
# ══════════════════════════════════════════════════════════════════════════════

class TestGoldenAngleRZGate:
    """Unit tests for the GoldenAngleRZGate class."""

    def test_is_unitary(self):
        """The gate matrix must be unitary."""
        gate = GoldenAngleRZGate()
        U = gate.to_matrix()
        assert np.allclose(U @ U.conj().T, np.eye(2)), "Gate matrix is not unitary"

    def test_diagonal_form(self):
        """Gate must equal diag(1, exp(i·Δ))."""
        gate = GoldenAngleRZGate()
        U = gate.to_matrix()
        expected = np.array([[1, 0], [0, np.exp(1j * DELTA)]], dtype=complex)
        assert np.allclose(U, expected), "Gate matrix does not match diag(1, e^{iΔ})"

    def test_default_angle_is_canonical(self):
        """Default parameter must be the canonical golden angle Δ."""
        gate = GoldenAngleRZGate()
        assert np.isclose(gate.params[0], DELTA), "Default angle is not the canonical golden angle"

    def test_angle_override(self):
        """Passing an explicit angle must override the default."""
        custom = math.pi
        gate = GoldenAngleRZGate(custom)
        U = gate.to_matrix()
        expected = np.array([[1, 0], [0, np.exp(1j * math.pi)]], dtype=complex)
        assert np.allclose(U, expected)

    def test_single_qubit(self):
        """Gate must act on exactly one qubit."""
        gate = GoldenAngleRZGate()
        assert gate.num_qubits == 1

    def test_label_is_set(self):
        """Label must be a string (checked for absence of non-ASCII delta char)."""
        gate = GoldenAngleRZGate()
        label = gate.label
        assert isinstance(label, str)
        # Ensure the label does NOT contain the Unicode Δ character
        assert "Δ" not in label, "Label should not contain Unicode delta"

    def test_gate_has_definition(self):
        """Gate definition must produce a QuantumCircuit with one RZ gate."""
        gate = GoldenAngleRZGate()
        gate._define()
        defn = gate.definition
        assert defn.num_qubits == 1
        assert "rz" in defn.count_ops()


# ══════════════════════════════════════════════════════════════════════════════
# FractalGateLibrary — golden_angle catalog entry
# ══════════════════════════════════════════════════════════════════════════════

class TestFractalGateLibraryGoldenAngle:
    """Tests for the golden_angle entry in FractalGateLibrary."""

    def test_gates_catalog_contains_golden_angle(self):
        """GATES dict must contain a 'golden_angle' entry."""
        assert "golden_angle" in FractalGateLibrary.GATES

    def test_golden_angle_spec(self):
        """Spec must describe a 1-qubit, 0-parameter gate."""
        spec = FractalGateLibrary.get_gate("golden_angle")
        assert spec.num_qubits == 1
        assert spec.params == 0
        assert "golden" in spec.description.lower()

    def test_create_gate_returns_golden_angle_type(self):
        """create_gate('golden_angle') must return a GoldenAngleRZGate instance."""
        gate = FractalGateLibrary.create_gate("golden_angle")
        assert isinstance(gate, GoldenAngleRZGate)

    def test_create_gate_with_override(self):
        """create_gate accepts an optional angle parameter."""
        gate = FractalGateLibrary.create_gate("golden_angle", math.pi / 2)
        assert np.isclose(gate.params[0], math.pi / 2)

    def test_list_gates_includes_golden_angle(self):
        """list_gates() must include 'golden_angle'."""
        gates = FractalGateLibrary.list_gates()
        assert "golden_angle" in gates


# ══════════════════════════════════════════════════════════════════════════════
# build_golden_spiral_sequence
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildGoldenSpiralSequence:
    """Tests for the N-step spiral circuit builder."""

    def test_single_step_circuit(self):
        """A 1-step circuit must contain exactly one gate."""
        qc = FractalGateLibrary.build_metallic_spiral(1)
        assert qc.num_qubits == 1
        assert qc.depth() == 1

    def test_five_steps_five_gates(self):
        """A 5-step circuit must contain 5 golden_angle gates (rz after decompose)."""
        qc = FractalGateLibrary.build_metallic_spiral(5)
        ops = qc.count_ops()
        assert ops.get("golden_angle", 0) == 5
        # After decomposition, golden_angle becomes RZ
        assert qc.decompose().count_ops().get("rz", 0) == 5

    def test_theta_shape_validation(self):
        """Wrong-shape theta must raise ValueError."""
        with pytest.raises(ValueError, match="theta must have shape"):
            FractalGateLibrary.build_metallic_spiral(5, theta=np.zeros(3))

    def test_theta_applies_ry_before_each_step(self):
        """When theta is provided, each step must emit Ry then the gate."""
        theta = np.array([math.pi / 4] * 5)
        qc = FractalGateLibrary.build_metallic_spiral(5, theta=theta)
        ops = qc.count_ops()
        assert ops.get("ry", 0) == 5
        assert ops.get("golden_angle", 0) == 5
        # After decomposition, golden_angle becomes RZ
        assert qc.decompose().count_ops().get("rz", 0) == 5


# ══════════════════════════════════════════════════════════════════════════════
# golden_angle_state_vector
# ══════════════════════════════════════════════════════════════════════════════

class TestGoldenAngleStateVector:
    """Tests for the analytical Bloch-state vector helper."""

    def test_norm_is_one(self):
        """All state vectors must be normalised."""
        for n in [0, 1, 10, 100, 999]:
            sv = FractalGateLibrary.golden_angle_state_vector(n)
            assert np.isclose(np.linalg.norm(sv), 1.0), f"State vector {n} is not normalised"

    def test_index_zero_state(self):
        """n=0 must be at the north pole of the equal-area spiral."""
        sv = FractalGateLibrary.golden_angle_state_vector(0)
        # Equal-area placement: theta_0 = arccos(1 - 2*0.5/N_ref)
        # For N_ref=1000: theta ≈ 0.063 (near north pole)
        # First component should dominate — state is near |0⟩
        assert np.abs(sv[0]) > np.abs(sv[1]), "n=0 should be near north pole"
        assert np.isclose(np.linalg.norm(sv), 1.0)

    def test_wrapped_phase(self):
        """The accumulated phase at step n must equal n·Δ mod 2π (mod 2π equality)."""
        n = 10
        sv = FractalGateLibrary.golden_angle_state_vector(n)
        accumulated = n * DELTA
        wrapped = accumulated % (2 * math.pi)
        # np.angle returns principal value in (-π, π]; map it to [0, 2π)
        observed = np.angle(sv[1]) % (2 * math.pi)
        assert np.isclose(observed, wrapped, atol=1e-12), (
            f"Wrapped phase mismatch: expected {wrapped:.6f}, got {observed:.6f}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# SilverAngleRZGate
# ══════════════════════════════════════════════════════════════════════════════

class TestSilverAngleRZGate:
    """Unit tests for the SilverAngleRZGate class."""

    def test_is_unitary(self):
        gate = SilverAngleRZGate()
        U = gate.to_matrix()
        assert np.allclose(U @ U.conj().T, np.eye(2))

    def test_diagonal_form(self):
        gate = SilverAngleRZGate()
        U = gate.to_matrix()
        expected = np.array([[1, 0], [0, np.exp(1j * SILVER_ANGLE)]], dtype=complex)
        assert np.allclose(U, expected)

    def test_default_angle_matches_constant(self):
        gate = SilverAngleRZGate()
        assert np.isclose(gate.params[0], SILVER_ANGLE)

    def test_single_qubit(self):
        assert SilverAngleRZGate().num_qubits == 1

    def test_label_is_ascii(self):
        gate = SilverAngleRZGate()
        assert isinstance(gate.label, str)
        assert "Δ" not in gate.label  # no Unicode delta


class TestFractalGateLibrarySilverAngle:
    """Tests for the silver_angle entry in FractalGateLibrary."""

    def test_gates_catalog_contains_silver_angle(self):
        assert "silver_angle" in FractalGateLibrary.GATES

    def test_create_gate_silver_angle(self):
        gate = FractalGateLibrary.create_gate("silver_angle")
        assert isinstance(gate, SilverAngleRZGate)
        assert np.isclose(gate.params[0], SILVER_ANGLE)

    def test_create_gate_silver_with_override(self):
        gate = FractalGateLibrary.create_gate("silver_angle", math.pi)
        assert np.isclose(gate.params[0], math.pi)


# ══════════════════════════════════════════════════════════════════════════════
# BronzeAngleRZGate
# ══════════════════════════════════════════════════════════════════════════════

class TestBronzeAngleRZGate:
    """Unit tests for the BronzeAngleRZGate class."""

    def test_is_unitary(self):
        gate = BronzeAngleRZGate()
        U = gate.to_matrix()
        assert np.allclose(U @ U.conj().T, np.eye(2))

    def test_diagonal_form(self):
        gate = BronzeAngleRZGate()
        U = gate.to_matrix()
        expected = np.array([[1, 0], [0, np.exp(1j * BRONZE_ANGLE)]], dtype=complex)
        assert np.allclose(U, expected)

    def test_default_angle_matches_constant(self):
        gate = BronzeAngleRZGate()
        assert np.isclose(gate.params[0], BRONZE_ANGLE)

    def test_single_qubit(self):
        assert BronzeAngleRZGate().num_qubits == 1

    def test_label_is_ascii(self):
        gate = BronzeAngleRZGate()
        assert isinstance(gate.label, str)
        assert "Δ" not in gate.label


class TestFractalGateLibraryBronzeAngle:
    """Tests for the bronze_angle entry in FractalGateLibrary."""

    def test_gates_catalog_contains_bronze_angle(self):
        assert "bronze_angle" in FractalGateLibrary.GATES

    def test_create_gate_bronze_angle(self):
        gate = FractalGateLibrary.create_gate("bronze_angle")
        assert isinstance(gate, BronzeAngleRZGate)
        assert np.isclose(gate.params[0], BRONZE_ANGLE)

    def test_create_gate_bronze_with_override(self):
        gate = FractalGateLibrary.create_gate("bronze_angle", math.pi / 2)
        assert np.isclose(gate.params[0], math.pi / 2)


# ══════════════════════════════════════════════════════════════════════════════
# build_metallic_spiral — silver/bronze
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildMetallicSpiralSilverBronze:
    """Test silver and bronze spiral circuits."""

    def test_silver_spiral(self):
        qc = FractalGateLibrary.build_metallic_spiral(3, coin="silver")
        assert qc.num_qubits == 1
        assert qc.count_ops().get("golden_angle", 0) == 3

    def test_bronze_spiral(self):
        qc = FractalGateLibrary.build_metallic_spiral(4, coin="bronze")
        assert qc.num_qubits == 1
        assert qc.count_ops().get("golden_angle", 0) == 4

    def test_silver_spiral_decomposes_to_rz(self):
        qc = FractalGateLibrary.build_metallic_spiral(3, coin="silver")
        assert qc.decompose().count_ops().get("rz", 0) == 3

    def test_bronze_spiral_decomposes_to_rz(self):
        qc = FractalGateLibrary.build_metallic_spiral(4, coin="bronze")
        assert qc.decompose().count_ops().get("rz", 0) == 4


# ══════════════════════════════════════════════════════════════════════════════
# Compiler coin integration
# ══════════════════════════════════════════════════════════════════════════════

class TestCompilerCoinIntegration:
    """End-to-end: GeometryCompiler.compile() with metallic coins."""

    def test_compile_with_golden_coin(self):
        from gre.compiler.compiler import GeometryCompiler
        compiler = GeometryCompiler()
        # Just verify it runs without error and returns a valid result
        result = compiler.compile(
            "sierpinski", level=3, route="ifs",
            strategies=["coined"], coin="golden", emit_circuits=False
        )
        assert result.resonance_descriptor is not None

    def test_compile_with_silver_coin(self):
        from gre.compiler.compiler import GeometryCompiler
        compiler = GeometryCompiler()
        result = compiler.compile(
            "sierpinski", level=3, route="ifs",
            strategies=["coined"], coin="silver", emit_circuits=False
        )
        assert result.resonance_descriptor is not None

    def test_compile_with_bronze_coin(self):
        from gre.compiler.compiler import GeometryCompiler
        compiler = GeometryCompiler()
        result = compiler.compile(
            "sierpinski", level=3, route="ifs",
            strategies=["coined"], coin="bronze", emit_circuits=False
        )
        assert result.resonance_descriptor is not None

    def test_coin_does_not_affect_staggered(self):
        # Staggered walks don't use a coin — verify they still work
        from gre.compiler.compiler import GeometryCompiler
        compiler = GeometryCompiler()
        result = compiler.compile(
            "sierpinski", level=3, route="ifs",
            strategies=["staggered"], coin="golden", emit_circuits=False
        )
        assert result.resonance_descriptor is not None

