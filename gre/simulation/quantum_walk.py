"""Quantum walk simulation on fractal graphs."""

from dataclasses import dataclass
from typing import Optional, Tuple

import warnings

import numpy as np
import scipy.linalg
import scipy.sparse

from ..core.graph import GraphModel

_COINED_DEPRECATION_WARNED = False


@dataclass
class WalkResult:
    """Results from quantum walk simulation.

    Attributes:
        probabilities: Final probability distribution over nodes (normalized).
        position_entropy: Shannon entropy H = -Σ p log₂ p of position distribution.
        state_vector_history: (steps+1, N) complex amplitude array.
            Row i is the state vector after i steps.
        participation_ratio: PR = (Σ p_i)² / Σ p_i².
            = N for fully delocalized, → 1 for localized.
        state_transfer_fidelity: |⟨ψ₀|ψ_t⟩|² for specified source→target transfer.
            Computed from the walk's own state_vector_history (no extra walks).
        optimal_transfer_steps: Step count t at which |⟨ψ₀|ψ_t⟩|² is maximal.
        eigenstates: Complex eigenstates of the walk operator (if computed).
        eigenphase_spacing_ratio: Ratio s₂/s₃ of eigenphase spacings of the
            unitary walk operator.  Differentiates coin operators (metallic
            angles produce distinct spectral correlations).  None for staggered
            walks (no coin operator).
    """

    probabilities: np.ndarray
    position_entropy: float
    state_vector_history: np.ndarray
    participation_ratio: float
    state_transfer_fidelity: Optional[float] = None
    optimal_transfer_steps: Optional[int] = None
    eigenstates: Optional[np.ndarray] = None
    eigenphase_spacing_ratio: Optional[float] = None
    coin_dim: Optional[int] = None
    eigenphase_estimator: Optional[str] = None
    eigenphase_degeneracy_fraction: Optional[float] = None


class QuantumWalkSimulator:
    """Simulate quantum walks on graph structures.

    Supports both **coined** and **staggered** quantum walk models:

    - **Coined walk**: Hilbert space = |position⟩ ⊗ |coin⟩.
      A separate "coin" operator mixes the internal degree of freedom
      at each step before the shift operator moves the walker.
      For a graph with max degree d, the coin dimension is 2 (left/right)
      or more generally d.

    - **Staggered walk**: Uses graph coloring to define alternating
      shift operators. No extra coin dimension needed.
      More natural for regular graphs and fractal topologies with
      3-fold symmetry (like Sierpinski's IFS structure).

    The **staggered walk** is the default because Sierpinski's 3-fold
    contraction symmetry maps naturally to 3-color graph coloring.
    """

    def __init__(self, graph: GraphModel):
        """Initialize simulator with a graph structure.

        Args:
            graph: GraphModel derived from a fractal geometry.
        """
        self.graph = graph
        self.n = graph.adjacency.shape[0]
        self.adjacency = graph.adjacency
        self.degree = graph.degree
        self._szegedy_ratio_cache = None

    # Maximum dimension of a dense coined-walk operator that is diagonalised
    # for eigenphase diagnostics.  Above this, a coin-independent Szegedy
    # fallback is used (and flagged in WalkResult.eigenphase_estimator).
    EIGEN_DIM_CAP = 600

    # -------------------------------------------------------------------------
    # Coined quantum walk
    # -------------------------------------------------------------------------

    def coined_walk(
        self,
        steps: int,
        initial_node: int = 0,
        coin: str = "grover",
        custom_coins: Optional[list] = None,
        rng: Optional[np.random.Generator] = None,
        compute_eigenphase: bool = True,
    ) -> WalkResult:
        """Standard coined quantum walk on the graph (exactly unitary).

        .. deprecated::
           The padded ``N * max(degree)`` register is retained for backwards
           compatibility.  New code should use
           :mod:`gre.simulation.arc_walk`, which acts on the exact ``2|E|``
           directed-edge subspace and has no padding states.

        The walk lives on ``position ⊗ coin`` with coin dimension
        ``D = max(degree)``.  The shift is the flip-flop permutation on the
        directed edges: ``S|i,c> = |j,c'>`` where ``j`` is the ``c``-th
        neighbour of ``i`` and ``c'`` is the index of ``i`` in ``j``'s
        neighbour list.  Padding states (``c >= deg(i)``) are fixed by the
        shift.  Because ``S`` is a permutation it is exactly unitary on every
        graph, regular or not.

        The step operator is ``U = S · (⊕_i C_i)`` with ``C_i`` a
        ``deg(i) × deg(i)`` unitary coin.  With state index ``i*D + c`` the
        coin operator is the block-diagonal ``I_N ⊗ C`` (position ⊗ coin,
        coin rightmost).  The previous implementation used
        ``np.kron(H, I_N)`` (coin leftmost) while indexing states as
        ``i*2+c``, so the diagonalised operator and the iterated simulator
        disagreed by a permutation of the coin register.

        Args:
            steps: Number of walk steps to simulate.
            initial_node: Starting node index.
            coin: "hadamard", "grover", "fourier", "golden", "silver",
                "bronze", "identity" or "haar".
            custom_coins: Optional list of explicit per-node ``deg(i) ×
                deg(i)`` unitary coin matrices.  Takes precedence over
                ``coin``.
            rng: Generator used for ``coin="haar"`` (defaults to seed 42).

        Returns:
            WalkResult; ``state_vector_history`` has shape ``(steps+1, N*D)``
            and ``coin_dim`` records ``D``.
        """
        global _COINED_DEPRECATION_WARNED
        if not _COINED_DEPRECATION_WARNED:
            warnings.warn(
                "QuantumWalkSimulator.coined_walk (padded N*D register) is "
                "deprecated; use gre.simulation.arc_walk on the exact 2|E| "
                "subspace instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            _COINED_DEPRECATION_WARNED = True
        n = self.n
        blocks, D = self._coin_blocks(coin, custom_coins=custom_coins, rng=rng)
        perm = self._coined_permutation(D)
        nD = n * D

        # Initial state: uniform over the coin states of the start node.
        state = np.zeros(nD, dtype=complex)
        d0 = blocks[initial_node].shape[0]
        if d0 > 0:
            state[initial_node * D: initial_node * D + d0] = (
                1.0 / np.sqrt(d0)
            )

        history = [state.copy()]
        for _ in range(steps):
            state = self._apply_coin(state, blocks, D)
            # S is an involution, hence (Sψ)[t] = ψ[perm[t]].
            state = state[perm]
            history.append(state.copy())
        history = np.array(history)

        # Eigenphase diagnostics.  Dense diagonalisation is capped; above the
        # cap a coin-independent Szegedy ratio is recorded and flagged.
        estimator = None
        eigenphase_degeneracy_fraction = None
        eigenphase_spacing_ratio = None
        if not compute_eigenphase:
            estimator = "disabled"
        elif nD <= self.EIGEN_DIM_CAP:
            U = self._coined_unitary(blocks, perm, D, dense=True)
            eigenphase_spacing_ratio = self._compute_eigenphase_spacing_ratio(U)
            phases = np.sort(np.angle(np.linalg.eigvals(U)))
            eigenphase_degeneracy_fraction = self._phase_degeneracy_fraction(
                phases
            )
            estimator = "coined_unitary"
        else:
            eigenphase_spacing_ratio = self._compute_szegedy_eigenphase_ratio()
            estimator = "szegedy_fallback"

        final = history[-1]
        probs = self._position_probabilities(final, D)
        total = np.sum(probs)
        probs = probs / total if total > 1e-15 else np.ones(n) / n

        transfer_fid, optimal_steps = self._compute_transfer_fidelity(
            history, initial_node, n // 2, is_coined=True, coin_dim=D
        )

        return WalkResult(
            probabilities=probs,
            position_entropy=self._shannon_entropy(probs),
            state_vector_history=history,
            participation_ratio=self._participation_ratio(probs),
            state_transfer_fidelity=transfer_fid,
            optimal_transfer_steps=optimal_steps,
            eigenphase_spacing_ratio=eigenphase_spacing_ratio,
            coin_dim=D,
            eigenphase_estimator=estimator,
            eigenphase_degeneracy_fraction=eigenphase_degeneracy_fraction,
        )

    # ------------------------------------------------------------------
    # Coined-walk building blocks
    # ------------------------------------------------------------------

    @staticmethod
    def _metallic_delta(coin: str) -> float:
        """Return the phase increment of a metallic coin."""
        from ..quantum.angles import (
            GOLDEN_ANGLE,
            SILVER_ANGLE,
            BRONZE_ANGLE,
        )

        if coin == "golden":
            return GOLDEN_ANGLE
        if coin == "silver":
            return SILVER_ANGLE
        if coin == "bronze":
            return BRONZE_ANGLE
        raise ValueError(f"Unknown metallic coin: {coin}")

    @staticmethod
    def _dft(d: int) -> np.ndarray:
        """Unitary discrete Fourier transform of dimension ``d``."""
        a = np.arange(d)
        return np.exp(2j * np.pi * np.outer(a, a) / d) / np.sqrt(d)

    @staticmethod
    def _haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
        """Haar-random U(d) via QR of a complex Ginibre matrix."""
        if d <= 1:
            return np.ones((max(d, 1), max(d, 1)), dtype=complex)
        z = (
            rng.standard_normal((d, d))
            + 1j * rng.standard_normal((d, d))
        ) / np.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diag(r)
        phases = diag / (np.abs(diag) + 1e-15)
        return q * phases

    def _coin_block(
        self,
        coin: str,
        d: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Build the ``d × d`` unitary coin for one node."""
        d = max(int(d), 1)
        if coin == "hadamard":
            if d == 1:
                return np.ones((1, 1), dtype=complex)
            if d & (d - 1) == 0:  # power of two: real Hadamard tensor power
                h2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
                m = np.ones((1, 1), dtype=complex)
                for _ in range(int(np.log2(d))):
                    m = np.kron(m, h2)
                return m
            return self._dft(d)
        if coin == "grover":
            return (2.0 / d) * np.ones((d, d), dtype=complex) - np.eye(
                d, dtype=complex
            )
        if coin == "fourier":
            return self._dft(d)
        if coin in ("golden", "silver", "bronze"):
            delta = self._metallic_delta(coin)
            return np.diag(np.exp(1j * delta * np.arange(d))).astype(complex)
        if coin == "identity":
            return np.eye(d, dtype=complex)
        if coin == "haar":
            if rng is None:
                rng = np.random.default_rng(42)
            return self._haar_unitary(d, rng)
        raise ValueError(f"Unknown coin type: {coin}")

    def _coin_blocks(
        self,
        coin: str,
        custom_coins: Optional[list] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[list, int]:
        """Return one coin block per node and the register dimension D."""
        n = self.n
        degrees = np.asarray(self.degree, dtype=int)
        D = max(int(degrees.max()) if n else 1, 1)
        if custom_coins is not None:
            if len(custom_coins) != n:
                raise ValueError(
                    "custom_coins must provide one matrix per node"
                )
            blocks = []
            for i, m in enumerate(custom_coins):
                m = np.asarray(m, dtype=complex)
                d = max(int(degrees[i]), 1)
                if m.shape != (d, d):
                    raise ValueError(
                        f"coin for node {i} must be {d}x{d}, got {m.shape}"
                    )
                blocks.append(m)
            return blocks, D
        if rng is None:
            rng = np.random.default_rng(42)
        blocks = [
            self._coin_block(coin, int(degrees[i]), rng) for i in range(n)
        ]
        return blocks, D

    def _coined_permutation(self, D: int) -> np.ndarray:
        """Flip-flop permutation on the ``N*D`` coined-walk basis."""
        n = self.n
        neighbours = self.graph.adjacency_list()
        position = [
            {node: c for c, node in enumerate(neighbours[j])}
            for j in range(n)
        ]
        perm = np.arange(n * D, dtype=int)
        for i in range(n):
            for c, j in enumerate(neighbours[i]):
                perm[i * D + c] = j * D + position[j][i]
        return perm

    def _apply_coin(
        self, state: np.ndarray, blocks: list, D: int
    ) -> np.ndarray:
        """Apply the block-diagonal coin operator (identity on padding)."""
        out = state.copy()
        for i, m in enumerate(blocks):
            d = m.shape[0]
            out[i * D: i * D + d] = m @ state[i * D: i * D + d]
        return out

    def _coined_unitary(
        self,
        blocks: list,
        perm: np.ndarray,
        D: int,
        dense: bool = True,
    ):
        """Assemble ``U = S · C`` for a coined walk."""
        nD = len(perm)
        rows = np.arange(nD)
        shift = scipy.sparse.csr_matrix(
            (np.ones(nD, dtype=complex), (perm, rows)),
            shape=(nD, nD),
        )
        crow, ccol, cdata = [], [], []
        for i, m in enumerate(blocks):
            d = m.shape[0]
            rr, cc = np.meshgrid(
                i * D + np.arange(d), i * D + np.arange(d), indexing="ij"
            )
            crow.append(rr.ravel())
            ccol.append(cc.ravel())
            cdata.append(m.ravel())
            # Identity on the padding states of low-degree nodes keeps the
            # full N*D operator unitary.
            if d < D:
                pad = i * D + np.arange(d, D)
                crow.append(pad)
                ccol.append(pad)
                cdata.append(np.ones(D - d, dtype=complex))
        coin = scipy.sparse.csr_matrix(
            (np.concatenate(cdata), (np.concatenate(crow), np.concatenate(ccol))),
            shape=(nD, nD),
        )
        u = shift @ coin
        return u.toarray() if dense else u

    def build_coined_operator(
        self,
        coin: str = "grover",
        custom_coins: Optional[list] = None,
        rng: Optional[np.random.Generator] = None,
        dense: bool = True,
    ):
        """Public helper returning ``(U, D)`` for the coined walk."""
        blocks, D = self._coin_blocks(coin, custom_coins=custom_coins, rng=rng)
        perm = self._coined_permutation(D)
        return self._coined_unitary(blocks, perm, D, dense=dense), D

    def _build_coined_shift(self):
        """Build the unitary flip-flop shift matrix.

        Returns a dense array when ``N*D <= EIGEN_DIM_CAP`` and a sparse CSR
        matrix otherwise.
        """
        D = max(int(np.asarray(self.degree).max()) if self.n else 1, 1)
        perm = self._coined_permutation(D)
        nD = self.n * D
        shift = scipy.sparse.csr_matrix(
            (np.ones(nD, dtype=complex), (perm, np.arange(nD))),
            shape=(nD, nD),
        )
        return shift.toarray() if nD <= self.EIGEN_DIM_CAP else shift

    def _position_probabilities(
        self, state: np.ndarray, D: int
    ) -> np.ndarray:
        """Trace out the coin register."""
        n = self.n
        probs = np.empty(n, dtype=float)
        for i in range(n):
            block = state[i * D: i * D + D]
            probs[i] = float(np.sum(np.abs(block) ** 2))
        return probs

    # -------------------------------------------------------------------------
    # Staggered quantum walk
    # -------------------------------------------------------------------------

    def staggered_walk(
        self,
        steps: int,
        initial_node: int = 0
    ) -> WalkResult:
        """Staggered quantum walk using graph coloring.

        Uses the continuous-time quantum walk via the symmetric normalized Laplacian:
        U(t) = exp(-i * t * D^(-1/2) * A * D^(-1/2))

        This is always unitary regardless of graph coloring, unlike the
        discrete staggered model which requires careful handling of boundary nodes.
        The parameter t = pi/2 gives a natural "step" equivalent.

        Args:
            steps: Number of walk steps to simulate.
            initial_node: Starting node index.

        Returns:
            WalkResult with probability distribution and metrics.
        """
        n = self.n

        # Symmetric normalized Laplacian: L_sym = I - D^(-1/2) A D^(-1/2)
        # This is always symmetric and positive semi-definite.
        D_inv_sqrt = np.diag(1.0 / np.sqrt(self.degree))
        L_sym = np.eye(n) - D_inv_sqrt @ self.adjacency @ D_inv_sqrt

        # Walk operator: U = exp(-i * (pi/2) * L_sym)
        # Each application of U corresponds to one "step"
        theta = np.pi / 2
        U = scipy.linalg.expm(-1j * theta * L_sym)

        # Initial state
        state = np.zeros(n, dtype=complex)
        state[initial_node] = 1.0

        history = [state.copy()]
        for _ in range(steps):
            state = U @ state
            history.append(state.copy())

        history = np.array(history)

        # Final probabilities
        probs = np.abs(history[-1]) ** 2
        total = np.sum(probs)
        if total > 1e-15:
            probs = probs / total
        else:
            # Fully destructive interference: fall back to uniform
            probs = np.ones(n) / n

        # ---- State transfer fidelity from history ----
        transfer_fid, optimal_steps = self._compute_transfer_fidelity(
            history, initial_node, n // 2, is_coined=False
        )

        return WalkResult(
            probabilities=probs,
            position_entropy=self._shannon_entropy(probs),
            state_vector_history=history,
            participation_ratio=self._participation_ratio(probs),
            state_transfer_fidelity=transfer_fid,
            optimal_transfer_steps=optimal_steps,
            eigenstates=None,
            eigenphase_spacing_ratio=None,
        )

    def _compute_transfer_fidelity(
        self,
        history: np.ndarray,
        source: int,
        target: int,
        is_coined: bool,
        coin_dim: Optional[int] = None,
    ) -> tuple[Optional[float], Optional[int]]:
        """Scan state_vector_history for max probability of being at target.

        Uses _position_probability_history to get proper position probabilities
        for both coined and staggered walks, avoiding spurious amplification
        from non-unitary shift operators on irregular graphs.
        Returns (max_fidelity, optimal_step).
        """
        probs_history = self._position_probability_history(
            history, is_coined, coin_dim=coin_dim
        )
        max_fid = 0.0
        optimal_steps = None
        n = probs_history.shape[1]
        if target >= n:
            return (None, None)
        for step, probs in enumerate(probs_history):
            fid = float(probs[target])
            if fid > max_fid:
                max_fid = fid
                optimal_steps = step
        if optimal_steps is None:
            # The target exists but the walk never populates it (e.g. a
            # disconnected component).  A fidelity of zero is meaningful.
            return (0.0, 0)
        return (float(max_fid), optimal_steps)

    def _position_probability_history(
        self,
        history: np.ndarray,
        is_coined: bool,
        coin_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Extract position probability histories from state_vector_history.

        Returns (steps+1, n) array where row t is the position probability
        distribution at step t.
        """
        if is_coined:
            D = int(coin_dim) if coin_dim is not None else 2
            n = len(history[0]) // D
        else:
            D = None
            n = len(history[0])
        probs_history = []
        for state in history:
            if is_coined:
                probs = self._position_probabilities(state, D)
            else:
                probs = np.abs(state) ** 2
            total = np.sum(probs)
            if total > 1e-15:
                probs = probs / total
            probs_history.append(probs)
        return np.array(probs_history)

    def _compute_szegedy_eigenphase_ratio(self) -> Optional[float]:
        """Compute s₂/s₃ using Szegedy's walk operator.

        Szegedy's walk is unitary on any graph (regular or non-regular):
          U = exp(i * arccos(P))  where P = D^{-1/2} A D^{-1/2}

        This is the natural coined walk generalisation for non-regular graphs.
        Used as fallback when the standard shift is non-unitary (degree variance > 0).
        """
        try:
            if self._szegedy_ratio_cache is not None:
                return self._szegedy_ratio_cache
            A = self.adjacency
            D = np.diag(self.degree)
            D_inv_sqrt = np.diag(1.0 / (np.sqrt(self.degree) + 1e-12))
            P = D_inv_sqrt @ A @ D_inv_sqrt  # doubly-stochastic / page-rank matrix
            # Szegedy operator: U = exp(i * arccos(P))
            # arccos(P) via eigendecomposition of symmetric P
            eigvals_P, eigvecs = np.linalg.eigh(P)
            # arccos of eigenvalues; clamp for numerical stability
            acos_vals = np.arccos(np.clip(eigvals_P, -1.0, 1.0))
            ArccosP = eigvecs @ np.diag(acos_vals) @ eigvecs.T
            U = scipy.linalg.expm(1j * ArccosP)
            self._szegedy_ratio_cache = self._compute_eigenphase_spacing_ratio(U)
            return self._szegedy_ratio_cache
        except Exception:
            return None

    def _compute_eigenphase_spacing_ratio(self, U: np.ndarray) -> Optional[float]:
        """Compute s₂/s₃ from the unitary walk operator U.

        s_j = θ_{j+1} - θ_j are consecutive eigenphase spacings of U (in radians),
        sorted in ascending order.  Returns s₂/s₃ — a coin-sensitive ratio
        analogous to the Laplacian eigenvalue_spacing_ratio.
        Returns None if U cannot be diagonalized.
        """
        try:
            eigvals = np.linalg.eigvals(U)
            # Eigenvalues of a unitary lie on the unit circle
            phases = np.angle(eigvals)
            phases = np.sort(phases)
            # Compute consecutive spacings; wrap the circular gap at 2π
            wrapped = np.diff(phases)
            wrapped = np.where(wrapped < 0, wrapped + 2 * np.pi, wrapped)
            if len(wrapped) >= 3:
                return float(wrapped[1] / (wrapped[2] + 1e-12))
            return None
        except Exception:
            return None

    @staticmethod
    def _phase_degeneracy_fraction(
        phases: np.ndarray, tol: float = 1e-9
    ) -> float:
        """Fraction of consecutive sorted eigenphases closer than ``tol``."""
        phases = np.sort(np.asarray(phases, dtype=float))
        if phases.size < 2:
            return 0.0
        gaps = np.diff(phases)
        gaps = np.concatenate(
            [gaps, [2 * np.pi - (phases[-1] - phases[0])]]
        )
        return float(np.mean(gaps < tol))

    def _graph_coloring(self) -> np.ndarray:
        """Compute a proper graph coloring for staggered walk.

        Uses greedy 3-coloring with Dsatur (degree of saturation) ordering
        to maximize the chance of finding a valid 3-coloring for graphs
        that are 3-colorable (like Sierpinski).

        Returns:
            Array of shape (n,) with color values 0, 1, 2.
        """
        n = self.n
        adj_list = self.graph.adjacency_list()

        # Build adjacency sets for faster lookup
        neighbors = [set(adj_list[i]) for i in range(n)]

        # Greedy coloring with saturation ordering (Dsatur-inspired)
        colors = np.zeros(n, dtype=int) - 1  # -1 = uncolored
        available = [set(range(3)) for _ in range(n)]  # Available colors per node

        # Count colored neighbors and update available sets
        def update_available(node):
            used = {colors[nb] for nb in neighbors[node] if colors[nb] >= 0}
            available[node] = {c for c in range(3) if c not in used}

        # Initial: no nodes are colored, available = {0,1,2} for all
        for node in range(n):
            available[node] = {0, 1, 2}

        # Color nodes one by one
        colored_count = 0
        while colored_count < n:
            # Pick uncolored node with fewest available colors (Dsatur heuristic)
            # For ties, prefer higher degree
            candidates = [i for i in range(n) if colors[i] < 0]
            if not candidates:
                break

            best_node = None
            best_aval = 4  # > max colors
            best_degree = -1

            for node in candidates:
                if len(available[node]) < best_aval or (
                    len(available[node]) == best_aval
                    and len(neighbors[node]) > best_degree
                ):
                    best_node = node
                    best_aval = len(available[node])
                    best_degree = len(neighbors[node])

            # Assign smallest available color
            if best_node is not None and available[best_node]:
                chosen = min(available[best_node])
                colors[best_node] = chosen
                colored_count += 1

                # Update available sets for neighbors
                for nb in neighbors[best_node]:
                    available[nb].discard(chosen)
            else:
                # No available color (graph might not be 3-colorable)
                # Fall back to modulo coloring
                for node in candidates:
                    if colors[node] < 0:
                        colors[node] = node % 3
                break

        return colors

    def _build_staggered_shifts(
        self, colors: np.ndarray
    ) -> list:
        """Build staggered shift operators from coloring.

        For each color c, E_c is a reflection along edges of color c:
        E_c|i⟩ = Σ_{j: color[j]=next(c)} (A_ij / √deg) |j⟩

        Args:
            colors: Array of shape (n,) with color values.

        Returns:
            List of shift operator matrices, one per distinct color.
        """
        n = self.n
        distinct_colors = sorted(set(colors))
        m = len(distinct_colors)
        shifts = []

        for phase in range(m):
            c = distinct_colors[phase]
            next_c = distinct_colors[(phase + 1) % m]

            shift = np.zeros((n, n), dtype=complex)

            for i in range(n):
                if colors[i] != c:
                    continue

                # Find neighbors of color next_c
                neighbors_next = []
                for j in range(n):
                    if self.adjacency[i, j] > 0 and colors[j] == next_c:
                        neighbors_next.append(j)

                if not neighbors_next:
                    # No neighbor of next color: stay
                    shift[i, i] = 1.0
                else:
                    amp = 1.0 / np.sqrt(len(neighbors_next))
                    for j in neighbors_next:
                        shift[j, i] = amp

            shifts.append(shift)

        return shifts

    # -------------------------------------------------------------------------
    # State transfer fidelity
    # -------------------------------------------------------------------------

    def state_transfer_fidelity(
        self,
        source: int,
        target: int,
        steps: int = None
    ) -> float:
        """Measure quantum state transfer fidelity from source to target node.

        For optimal transfer, the walk exhibits periodic revival.
        For fractal graphs, the optimal steps often scale with the
        spectral gap and can exhibit 1/φ ≈ 0.618 behavior.

        Args:
            source: Source node index.
            target: Target node index.
            steps: If provided, measure at exactly these steps.
                   If None, scan up to 2*n steps and return maximum fidelity.

        Returns:
            Maximum |amplitude|² transfer fidelity observed.
        """
        if steps is not None:
            result = self.staggered_walk(steps=steps, initial_node=source)
            return float(abs(result.state_vector_history[-1][target]) ** 2)

        # Scan for optimal step count
        max_steps = self.n * 2
        max_fid = 0.0
        optimal_steps = 0

        for s in range(1, max_steps + 1):
            result = self.staggered_walk(steps=s, initial_node=source)
            fid = abs(result.state_vector_history[-1][target]) ** 2
            if fid > max_fid:
                max_fid = fid
                optimal_steps = s

        self._optimal_transfer_steps = optimal_steps
        return float(max_fid)

    # -------------------------------------------------------------------------
    # Entropy helpers
    # -------------------------------------------------------------------------

    def _shannon_entropy(self, probs: np.ndarray) -> float:
        """Compute Shannon entropy H = -Σ p log₂ p (in bits)."""
        p = probs[probs > 1e-15]
        return float(-np.sum(p * np.log2(p)))

    def _participation_ratio(self, probs: np.ndarray) -> float:
        """Participation ratio: PR = (Σ p_i)² / Σ p_i².

        = N for fully uniform (delocalized)
        → 1 for a single point (fully localized).
        """
        return float(np.sum(probs) ** 2 / np.sum(probs ** 2))

    def wave_propagation(
        self,
        initial_node: int,
        steps: int,
        damping: float = 0.0
    ) -> np.ndarray:
        """Simulate classical wave propagation (heat/diffusion) on the graph.

        Uses the graph Laplacian: d|ψ⟩/dt = -L|ψ⟩

        Args:
            initial_node: Source node for wave packet.
            steps: Number of diffusion steps.
            damping: Exponential damping coefficient.

        Returns:
            (steps+1, n) array of probability distributions over time.
        """
        n = self.n
        state = np.zeros(n)
        state[initial_node] = 1.0

        # Discrete-time diffusion: ψ(t+1) = (I - αL)ψ(t)
        alpha = 0.5 / np.max(self.degree) if np.max(self.degree) > 0 else 0.5
        diffusion_matrix = np.eye(n) - alpha * self.graph.laplacian

        history = [state.copy()]
        for _ in range(steps):
            state = diffusion_matrix @ state
            if damping > 0:
                state *= (1 - damping)
            history.append(state.copy())

        return np.array(history)
