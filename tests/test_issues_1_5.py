"""Regression tests for GitHub issues #1-#5."""

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, Statevector  # noqa: E402


def _sierpinski_graph(level=2, route="ifs"):
    from gre.engine import GeometricResonanceEngine

    gre = GeometricResonanceEngine(level=level)
    return gre, gre.derive_graph(gre.generate("sierpinski", route=route))


# ---------------------------------------------------------------------------
# Issue #1: GeometricResonanceEngine.simulate must return a SimulationFacade
# ---------------------------------------------------------------------------

class TestIssue1SimulationFacade:
    def test_simulate_returns_simulation_facade(self):
        from gre.engine import GeometricResonanceEngine
        import gre.engine as engine_mod

        gre = GeometricResonanceEngine(level=3)
        sim = gre.simulate
        assert isinstance(sim, engine_mod.SimulationFacade)

    def test_simulate_exposes_documented_methods(self):
        from gre.engine import GeometricResonanceEngine

        sim = GeometricResonanceEngine(level=3).simulate
        for name in ("staggered_walk", "coined_walk", "wave_propagation"):
            assert callable(getattr(sim, name))

    def test_simulate_end_to_end(self):
        from gre.simulation.quantum_walk import WalkResult

        gre, graph = _sierpinski_graph(level=2)
        n = graph.adjacency.shape[0]
        for result in (
            gre.simulate.staggered_walk(graph, steps=5),
            gre.simulate.coined_walk(graph, steps=5),
            gre.simulate.wave_propagation(graph, initial_node=0, steps=5),
        ):
            assert isinstance(result, WalkResult)
            probs = np.asarray(result.probabilities)
            assert probs.shape == (n,)
            assert np.all(probs >= -1e-12)
            assert np.isclose(probs.sum(), 1.0)

    def test_compile_still_returns_compiler_facade(self):
        from gre.engine import GeometricResonanceEngine, CompilerFacade

        gre = GeometricResonanceEngine(level=2)
        assert isinstance(gre.compile, CompilerFacade)
        assert gre.compile("sierpinski", route="ifs") is not None


# ---------------------------------------------------------------------------
# Issue #2: QiskitCircuitEmitter._build_unitary_fallback
# ---------------------------------------------------------------------------

class TestIssue2UnitaryFallback:
    @staticmethod
    def _fallback(level, route="ifs"):
        from gre.compiler.compiler import GeometryCompiler
        from gre.compiler.emitters.qiskit_emitter import QiskitCircuitEmitter

        gre, _ = _sierpinski_graph(level=level, route=route)
        result = GeometryCompiler().compile(
            gre.generate("sierpinski", route=route)
        )
        return result, QiskitCircuitEmitter()._build_unitary_fallback(result)

    @staticmethod
    def _gate_matrix(qc):
        # Read the UnitaryGate matrix directly; Operator(qc) is impractically
        # slow for a dense 12-qubit unitary.
        ops = [inst.operation for inst in qc.data if inst.operation.name == "unitary"]
        assert len(ops) == 1
        return np.asarray(ops[0].to_matrix())

    @pytest.mark.parametrize("level,route", [(1, "ifs"), (2, "hanoi")])
    def test_fallback_builds_circuit_with_matching_dimension(self, level, route):
        result, qc = self._fallback(level, route)

        n = result.graph.adjacency.shape[0]
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == n
        mat = self._gate_matrix(qc)
        assert mat.shape == (2 ** qc.num_qubits, 2 ** qc.num_qubits)
        assert np.allclose(mat.conj().T @ mat, np.eye(mat.shape[0]))

    def test_fallback_operator_matches_gate_matrix_small_graph(self):
        _, qc = self._fallback(1)
        assert np.allclose(Operator(qc).data, self._gate_matrix(qc))

    @pytest.mark.parametrize("level,route", [(1, "ifs"), (2, "hanoi")])
    def test_fallback_matches_node_space_walk_unitary_on_one_hot_states(self, level, route):
        import scipy.linalg

        result, qc = self._fallback(level, route)
        adj = np.asarray(result.graph.adjacency)
        n = adj.shape[0]
        deg = np.diag(np.array(adj.sum(axis=1)).flatten())
        d_inv_sqrt = np.diag(1.0 / (np.sqrt(np.diag(deg)) + 1e-12))
        l_sym = np.eye(n) - d_inv_sqrt @ adj @ d_inv_sqrt
        walk = scipy.linalg.expm(-1j * np.pi / 2 * l_sym)

        op = self._gate_matrix(qc)
        one_hot = [1 << k for k in range(n)]
        assert np.allclose(op[np.ix_(one_hot, one_hot)], walk)
        # Non-one-hot basis states are left untouched.
        others = [i for i in range(2 ** n) if i not in one_hot]
        assert np.allclose(op[np.ix_(others, others)], np.eye(len(others)))
        assert np.allclose(op[np.ix_(others, one_hot)], 0)


# ---------------------------------------------------------------------------
# Issue #3: partial_swap_pi_4 must be the declared 2-qubit partial SWAP
# ---------------------------------------------------------------------------

PARTIAL_SWAP_PI_4 = np.array([
    [1, 0, 0, 0],
    [0, np.cos(np.pi / 4), np.sin(np.pi / 4), 0],
    [0, -np.sin(np.pi / 4), np.cos(np.pi / 4), 0],
    [0, 0, 0, 1],
], dtype=complex)


class TestIssue3PartialSwapGate:
    def test_spec_declares_two_qubits(self):
        from gre.quantum.gates import FractalGateLibrary

        spec = FractalGateLibrary.get_gate("partial_swap_pi_4")
        assert spec.num_qubits == 2
        assert np.allclose(spec.unitary, PARTIAL_SWAP_PI_4)

    def test_created_gate_is_two_qubit_and_matches_spec(self):
        from gre.quantum.gates import FractalGateLibrary

        spec = FractalGateLibrary.get_gate("partial_swap_pi_4")
        gate = FractalGateLibrary.create_gate("partial_swap_pi_4")
        assert gate.num_qubits == spec.num_qubits == 2
        assert np.allclose(Operator(gate).data, spec.unitary)

    def test_gate_appends_to_two_qubits(self):
        from gre.quantum.gates import FractalGateLibrary

        qc = QuantumCircuit(2)
        qc.append(FractalGateLibrary.create_gate("partial_swap_pi_4"), [0, 1])
        assert np.allclose(Operator(qc).data, PARTIAL_SWAP_PI_4)
        assert np.allclose(
            PARTIAL_SWAP_PI_4.conj().T @ PARTIAL_SWAP_PI_4, np.eye(4)
        )


# ---------------------------------------------------------------------------
# Issue #4: HardwareValidationRunner backends and Qiskit 2.x imports
# ---------------------------------------------------------------------------

class TestIssue4ValidationBackends:
    def test_module_level_qiskit_symbols_loaded(self):
        import gre.quantum.validation as v

        assert v.QuantumCircuit is not None
        assert v.Backend is not None
        assert v.Result is not None
        assert v.Statevector is not None

    @pytest.mark.parametrize("backend_name", ["REMOTE_QASM_SIMULATOR", "LOCAL_STATEVECTOR"])
    def test_get_backend_returns_runnable_backend(self, backend_name):
        from gre.quantum.validation import HardwareValidationRunner, ExecutionBackend

        backend = HardwareValidationRunner()._get_backend(
            getattr(ExecutionBackend, backend_name)
        )
        assert backend is not None
        qc = QuantumCircuit(1, 1)
        qc.x(0)
        qc.measure(0, 0)
        from qiskit import transpile

        counts = backend.run(transpile(qc, backend), shots=32).result().get_counts()
        assert counts == {"1": 32}

    def test_default_config_run_circuit(self):
        from gre.core.circuit import CircuitModel, CircuitMeta
        from gre.quantum.validation import HardwareValidationRunner, ValidationConfig

        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        model = CircuitModel(
            circuit=qc,
            metadata=CircuitMeta(
                qubit_count=2, gate_count=qc.size(), depth=qc.depth(),
                circuit_type="test", fractal_type="sierpinski", level=0,
            ),
            input_geometry="sierpinski",
            level=0,
        )
        runner = HardwareValidationRunner(ValidationConfig(shots=256))
        res = runner.run_circuit(model, experiment_id="issue4")
        assert sum(res.counts.values()) == 256
        assert set(res.counts) <= {"00", "11"}


# ---------------------------------------------------------------------------
# Issue #5: _conditional_partial_swap is a 0-controlled SWAP
# ---------------------------------------------------------------------------

def _conditional_swap_operator():
    from gre.quantum.walk_circuit import QuantumWalkCircuitBuilder

    qc = QuantumCircuit(3)
    QuantumWalkCircuitBuilder()._conditional_partial_swap(qc, 0, 1, 2)
    return Operator(qc).data


def _basis_image(op, i):
    col = op[:, i]
    j = int(np.argmax(np.abs(col)))
    assert np.isclose(np.abs(col[j]), 1.0)
    return j


class TestIssue5ConditionalSwap:
    def test_matches_zero_controlled_swap_on_all_basis_states(self):
        op = _conditional_swap_operator()
        for i in range(8):
            c, q1, q2 = i & 1, (i >> 1) & 1, (i >> 2) & 1
            if c == 0:
                expected = (q2 << 1) | (q1 << 2)  # swap
            else:
                expected = i  # identity
            assert _basis_image(op, i) == expected, (c, q1, q2)

    def test_control_one_is_identity_and_operator_is_unitary(self):
        op = _conditional_swap_operator()
        assert np.allclose(op.conj().T @ op, np.eye(8))
        for q1 in (0, 1):
            for q2 in (0, 1):
                i = 1 | (q1 << 1) | (q2 << 2)
                assert np.allclose(op[:, i], np.eye(8)[:, i])

    def test_equals_x_cswap_x_reference(self):
        ref = QuantumCircuit(3)
        ref.x(0)
        ref.cswap(0, 1, 2)
        ref.x(0)
        assert np.allclose(_conditional_swap_operator(), Operator(ref).data)

    def test_conserves_single_walker_excitation(self):
        op = _conditional_swap_operator()
        # Single excitation on position qubits, coin in |1>: must be unchanged.
        for pos in (1 << 1, 1 << 2):
            i = 1 | pos
            out = Statevector(op[:, i])
            assert np.isclose(abs(out.data[i]), 1.0)
