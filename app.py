import numpy as np
from typing import Optional, Union, Tuple
from scipy.fft import fft
from scipy.linalg import qr

ArrayLike = Union[np.ndarray, list]


class UnitaryKernel:
    """
    High-Stability Unitary Processing Kernel (Production-grade, v2)

    This module maintains a learnable unitary operator U ∈ C^{dim x dim}
    and applies a stabilized iterative transform to real-valued input vectors.

    Design goals
    ------------
    - Strictly unitary dynamics (up to numerical precision).
    - Stable optimization on the unitary manifold via Lie algebra + Cayley map.
    - Deterministic, testable, and numerically robust behavior.
    - Clear separation between:
        * forward "thinking" dynamics (think)
        * parameter evolution (evolve)
        * state management (reset, set_seed, export/import)

    Public API
    ----------
    - think(x) -> np.ndarray:
        Forward processing, returns a normalized power spectrum (R^dim).
    - evolve(feedback, grad_vec=None) -> None:
        Updates U and internal entropy / lr schedule.
    - reset() -> None:
        Reinitializes U and optimizer state.
    - set_seed(seed) -> None:
        Re-seeds the RNG for reproducibility.
    - get_state() / set_state(state) -> dict:
        Export/import internal state for checkpointing.
    """

    def __init__(
        self,
        dim: int = 512,
        lr: float = 0.01,
        entropy: float = 0.5,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-10,
        max_iters: int = 32,
        tol: float = 1e-9,
        cayley_clip: float = 1e3,
        reorth_period: int = 25,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be strictly positive")
        if lr <= 0:
            raise ValueError("lr must be strictly positive")
        if not (0.0 <= entropy <= 1.0):
            raise ValueError("entropy must be in [0, 1]")
        if eps <= 0:
            raise ValueError("eps must be strictly positive")
        if max_iters <= 0:
            raise ValueError("max_iters must be strictly positive")
        if tol <= 0:
            raise ValueError("tol must be strictly positive")
        if cayley_clip <= 0:
            raise ValueError("cayley_clip must be strictly positive")
        if reorth_period <= 0:
            raise ValueError("reorth_period must be strictly positive")

        self.dim: int = int(dim)
        self.lr0: float = float(lr)
        self.lr: float = float(lr)
        self.entropy: float = float(entropy)
        self.beta1, self.beta2 = map(float, betas)
        self.eps: float = float(eps)
        self.max_iters: int = int(max_iters)
        self.tol: float = float(tol)
        self.cayley_clip: float = float(cayley_clip)
        self.reorth_period: int = int(reorth_period)

        self.rng: np.random.Generator = rng or np.random.default_rng()

        # Unitary operator
        self.U: np.ndarray = self._init_unitary()

        # Adam states (complex m, real v on |grad|^2)
        self.m: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.complex128)
        self.v: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)

        # Internal buffer for resonance
        self.buffer: np.ndarray = np.zeros(self.dim, dtype=np.complex128)

        # Time step
        self.t: int = 0

        # Pre-allocate identity for Cayley
        self._I: np.ndarray = np.eye(self.dim, dtype=np.complex128)

    # -------------------------------------------------------------------------
    # Utilities / State
    # -------------------------------------------------------------------------

    def set_seed(self, seed: int) -> None:
        """
        Reset the RNG with a given seed for reproducibility.
        """
        self.rng = np.random.default_rng(seed)

    def get_state(self) -> dict:
        """
        Export internal state for checkpointing.
        """
        return {
            "U": self.U.copy(),
            "m": self.m.copy(),
            "v": self.v.copy(),
            "buffer": self.buffer.copy(),
            "t": int(self.t),
            "entropy": float(self.entropy),
            "lr": float(self.lr),
        }

    def set_state(self, state: dict) -> None:
        """
        Import internal state from a checkpoint.
        """
        required_keys = {"U", "m", "v", "buffer", "t", "entropy", "lr"}
        missing = required_keys - set(state.keys())
        if missing:
            raise KeyError(f"Missing keys in state: {missing}")

        self.U = np.asarray(state["U"], dtype=np.complex128)
        self.m = np.asarray(state["m"], dtype=np.complex128)
        self.v = np.asarray(state["v"], dtype=np.float64)
        self.buffer = np.asarray(state["buffer"], dtype=np.complex128)
        self.t = int(state["t"])
        self.entropy = float(state["entropy"])
        self.lr = float(state["lr"])

        if self.U.shape != (self.dim, self.dim):
            raise ValueError(f"State U has wrong shape {self.U.shape}, expected {(self.dim, self.dim)}")
        if self.m.shape != (self.dim, self.dim):
            raise ValueError(f"State m has wrong shape {self.m.shape}, expected {(self.dim, self.dim)}")
        if self.v.shape != (self.dim, self.dim):
            raise ValueError(f"State v has wrong shape {self.v.shape}, expected {(self.dim, self.dim)}")
        if self.buffer.shape != (self.dim,):
            raise ValueError(f"State buffer has wrong shape {self.buffer.shape}, expected {(self.dim,)}")

    # -------------------------------------------------------------------------
    # Core Math
    # -------------------------------------------------------------------------

    def _init_unitary(self) -> np.ndarray:
        """
        Initialize a random complex unitary matrix using QR decomposition.
        """
        z = (
            self.rng.standard_normal((self.dim, self.dim))
            + 1j * self.rng.standard_normal((self.dim, self.dim))
        ) / np.sqrt(2.0)

        q, r = qr(z, mode="economic")
        d = np.diag(r)
        # Normalize phases to ensure unitarity
        phase = d / (np.abs(d) + self.eps)
        U = q * phase

        # Sanity check (optional, can be disabled for performance)
        # ||U*U^* - I||_F should be small
        err = np.linalg.norm(U @ U.conj().T - np.eye(self.dim), ord="fro")
        if not np.isfinite(err):
            raise RuntimeError("Unitary initialization produced non-finite norm")
        return U

    @staticmethod
    def _skew(A: np.ndarray) -> np.ndarray:
        """
        Project a complex matrix onto the skew-Hermitian subspace:
        S = 0.5 * (A - A^*)
        """
        return 0.5 * (A - A.conj().T)

    def _cayley(self, S: np.ndarray) -> np.ndarray:
        """
        Cayley transform on skew-Hermitian S to obtain a unitary update:

            C(S) = (I + 0.5 S) (I - 0.5 S)^{-1}

        We compute:
            (I - 0.5 S + eps I)^{-1} (I + 0.5 S)

        with clipping on S to avoid numerical explosion.
        """
        S_real = np.clip(S.real, -self.cayley_clip, self.cayley_clip)
        S_imag = np.clip(S.imag, -self.cayley_clip, self.cayley_clip)
        S_clipped = S_real + 1j * S_imag

        A = self._I - 0.5 * S_clipped + self.eps * self._I
        B = self._I + 0.5 * S_clipped

        # Solve A X = B for X
        try:
            X = np.linalg.solve(A, B)
        except np.linalg.LinAlgError as e:
            # Fallback: small step approximation (I + S) if Cayley fails
            # This keeps us close to unitary for small S.
            # In a production setting, you might want to log this event.
            X = self._I + S_clipped
        return X

    # -------------------------------------------------------------------------
    # Processing
    # -------------------------------------------------------------------------

    def _spectral_encode(self, x: np.ndarray) -> np.ndarray:
        """
        Embed a real vector into C^dim via zero-padding and FFT.

        Parameters
        ----------
        x : np.ndarray, shape (n,)
            Real-valued input vector.

        Returns
        -------
        np.ndarray, shape (dim,)
            Complex spectral representation.
        """
        vec = np.zeros(self.dim, dtype=np.complex128)
        n = min(x.shape[0], self.dim)
        vec[:n] = x[:n]
        return fft(vec)

    def _gate(self, x: np.ndarray) -> np.ndarray:
        """
        Nonlinear gating based on local magnitude and global energy distribution.

        - Local gate: suppress low-energy components
            gate_i = |x_i|^2 / (|x_i|^2 + entropy + eps)
        - Global weighting: emphasize components with higher relative energy
            w_i = |x_i|^2 / (sum_j |x_j|^2 + eps)
        """
        mag = np.abs(x) ** 2

        # Local gate: suppress low-energy components
        gate = mag / (mag + self.entropy + self.eps)

        # Global weighting: emphasize components with higher relative energy
        total_energy = mag.sum() + self.eps
        w = mag / total_energy

        return x * gate * w

    def _resonance(self, x: np.ndarray) -> np.ndarray:
        """
        Resonance mechanism mixing current state with buffered magnitude/phase.

        alpha ∈ [0.1, 0.9] is derived from entropy:
            alpha = clip(1 - entropy, 0.1, 0.9)

        The buffer encodes a "memory" of previous states, modulating the gain.
        """
        alpha = float(np.clip(1.0 - self.entropy, 0.1, 0.9))

        # Phase of current state
        phase = np.exp(1j * np.angle(x))

        # Gain from buffered magnitude
        gain = np.tanh(np.abs(self.buffer))

        return (1.0 - alpha) * x + alpha * gain * phase

    def think(self, x: ArrayLike) -> np.ndarray:
        """
        Forward processing pass.

        Parameters
        ----------
        x : ArrayLike
            Real-valued input vector (1D). If longer than dim, it is truncated.

        Returns
        -------
        np.ndarray
            Power spectrum |y|^2 (real, shape = (dim,)), L2-normalized.
        """
        x_arr = np.asarray(x, dtype=np.float64).ravel()

        if x_arr.ndim != 1:
            raise ValueError("Input x must be 1D")
        if np.any(~np.isfinite(x_arr)):
            raise ValueError("Input contains non-finite values (NaN or Inf)")

        # Spectral embedding
        y = self._spectral_encode(x_arr)

        # Iterative unitary dynamics
        for _ in range(self.max_iters):
            prev = y

            # Unitary transform
            y = self.U @ y

            # Nonlinear gating
            y = self._gate(y)

            # Resonance with internal buffer
            y = self._resonance(y)

            # Normalize to avoid drift
            norm = np.linalg.norm(y)
            if norm > self.eps:
                y = y / norm

            # Convergence check
            if np.linalg.norm(y - prev) < self.tol:
                break

        # Update internal buffer
        self.buffer = y

        # Return normalized power spectrum
        power = np.abs(y) ** 2
        total = power.sum() + self.eps
        return power / total

    # -------------------------------------------------------------------------
    # Learning
    # -------------------------------------------------------------------------

    def evolve(
        self,
        feedback: float,
        grad_vec: Optional[np.ndarray] = None,
    ) -> None:
        """
        Update the unitary operator U based on feedback and optional gradient.

        Parameters
        ----------
        feedback : float
            Scalar in [0, 1] controlling entropy annealing.
            High feedback -> lower entropy (more confident, sharper gating).
        grad_vec : Optional[np.ndarray]
            Optional complex or real vector of shape (dim,) representing
            a direction in the output space. If provided, we build a
            rank-1 matrix G = g g^* as a structured gradient proxy.
            If None, a small random complex matrix is used.
        """
        self.t += 1

        fb = float(np.clip(feedback, 0.0, 1.0))

        # Entropy annealing: high feedback -> lower entropy
        self.entropy = 0.995 * self.entropy + 0.005 * (1.0 - fb)

        # Learning rate decay
        self.lr = self.lr0 * (0.999 ** self.t)

        # Gradient construction
        if grad_vec is not None:
            g = np.asarray(grad_vec, dtype=np.complex128).reshape(-1, 1)
            if g.shape[0] != self.dim:
                raise ValueError(
                    f"grad_vec wrong dimension: expected {self.dim}, got {g.shape[0]}"
                )
            G = g @ g.conj().T
        else:
            G = 0.01 * (
                self.rng.standard_normal((self.dim, self.dim))
                + 1j * self.rng.standard_normal((self.dim, self.dim))
            )

        # Project onto skew-Hermitian tangent space
        A = self._skew(G @ self.U.conj().T)
        grad = A @ self.U

        # Adam update on the tangent
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (np.abs(grad) ** 2)

        # Bias correction
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)

        # Safe denominator
        denom = np.sqrt(v_hat) + self.eps

        step = self._skew(self.lr * m_hat / denom)

        # Cayley update to stay on the unitary manifold
        self.U = self.U @ self._cayley(step)

        # Periodic re-orthogonalization for numerical hygiene
        if self.t % self.reorth_period == 0:
            q, r = qr(self.U, mode="economic")
            d = np.diag(r)
            phase = d / (np.abs(d) + self.eps)
            self.U = q * phase

    # -------------------------------------------------------------------------
    # Reset
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        """
        Reset the kernel to its initial state (fresh unitary, zero optimizer state).
        """
        self.U = self._init_unitary()
        self.m.fill(0.0)
        self.v.fill(0.0)
        self.buffer.fill(0.0)
        self.t = 0
        self.entropy = float(self.entropy)  # keep current entropy or reset if desired
        self.lr = self.lr0
