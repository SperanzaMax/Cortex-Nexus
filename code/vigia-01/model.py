"""VIGÍA-01 Fast-weight delta-rule model (Section 4).

Architecture: embeddings + canonical delta fast-weight layer + readout.
Key hyperparameters fixed:
- eta = 1, beta = 1 (canonical delta rule, not learned)
- Stability penalty: L_stab = 0.1 * mean(relu(||kappa||^2 - 1.5))
- Init: N(0, 1/sqrt(64)) for embeddings/projections
"""

import numpy as np
from typing import Tuple, Optional, Dict


class FastWeightDeltaModel:
    """Fast-weight associative memory model."""

    def __init__(self, k_vocab: int = 512, v_vocab: int = 512, d: int = 64, rng_seed: int = None):
        """
        Args:
            k_vocab: Size of key vocabulary
            v_vocab: Size of value vocabulary
            d: Embedding dimension
            rng_seed: Random seed for reproducibility
        """
        self.k_vocab = k_vocab
        self.v_vocab = v_vocab
        self._d = d
        self.eta = 1.0  # Fixed
        self.beta = 1.0  # Fixed

        if rng_seed is not None:
            self.rng = np.random.default_rng(rng_seed)
        else:
            self.rng = np.random.default_rng()

        # Initialize embeddings and projections
        init_scale = 1.0 / np.sqrt(d)

        # Embeddings
        self.E_K = self.rng.normal(0, init_scale, (k_vocab, d)).astype(np.float32)
        self.E_V = self.rng.normal(0, init_scale, (v_vocab, d)).astype(np.float32)

        # Projections
        self.W_K = self.rng.normal(0, init_scale, (d, d)).astype(np.float32)
        self.W_V = self.rng.normal(0, init_scale, (d, d)).astype(np.float32)
        self.W_Q = self.rng.normal(0, init_scale, (d, d)).astype(np.float32)

        # Readout
        self.R = self.rng.normal(0, init_scale, (v_vocab, d)).astype(np.float32)

        # Fast-weight state (reset per sequence)
        self.S = np.zeros((d, d), dtype=np.float32)

        # For tracking stability
        self.kappa_norms = []
        self.last_kappa_squared_norm = 0.0

    @classmethod
    def from_weights(cls, npz_path: str, d: int = 64):
        """Load a model whose parameters are the JAX-trained weights (C1).

        Inference (streams v3/v4/v5) is numpy-only and always loads the
        ``weights_seed{S}.npz`` exported by ``train_jax.py``.
        """
        w = np.load(npz_path)
        m = cls(k_vocab=w['E_K'].shape[0], v_vocab=w['E_V'].shape[0], d=d, rng_seed=0)
        m.E_K = w['E_K'].astype(np.float32)
        m.E_V = w['E_V'].astype(np.float32)
        m.W_K = w['W_K'].astype(np.float32)
        m.W_V = w['W_V'].astype(np.float32)
        m.W_Q = w['W_Q'].astype(np.float32)
        m.R = w['R'].astype(np.float32)
        m.reset_state()
        return m

    def reset_state(self):
        """Reset fast-weight state for new sequence."""
        self.S = np.zeros((self._d, self._d), dtype=np.float32)
        self.kappa_norms = []

    def forward_write(self, k: int, v: int) -> Tuple[float, float]:
        """Execute a write step: (k, v) pair.

        Returns:
            (surprise_s, kappa_norm_sq) where:
            - surprise_s = ||v - S @ kappa||_2
            - kappa_norm_sq = ||kappa||^2 for stability tracking
        """
        # Get embeddings
        e_k = self.E_K[k]  # (d,)
        e_v = self.E_V[v]  # (d,)

        # Project
        kappa = self.W_K @ e_k  # (d,)
        nu = self.W_V @ e_v  # (d,)

        # Compute surprise BEFORE update
        pred = self.S @ kappa  # (d,)
        surprise = np.linalg.norm(nu - pred)  # scalar

        # Track kappa norm
        kappa_norm_sq = np.dot(kappa, kappa)
        self.kappa_norms.append(kappa_norm_sq)
        self.last_kappa_squared_norm = kappa_norm_sq

        # Update fast-weight (canonical delta rule, eta=1, beta=1)
        # S <- S + eta * beta * (nu - S @ kappa) @ kappa^T
        error = nu - pred  # (d,)
        update = np.outer(error, kappa)  # (d, d)
        self.S = self.S + self.eta * self.beta * update

        return float(surprise), float(kappa_norm_sq)

    def forward_query(self, q: int) -> np.ndarray:
        """Execute a query step: retrieve and predict value.

        Args:
            q: Key ID to query

        Returns:
            logits: (v_vocab,) array of query logits
        """
        # Get embedding
        e_q = self.E_K[q]  # (d,)

        # Project
        q_proj = self.W_Q @ e_q  # (d,)

        # Retrieve from fast-weight
        o = self.S @ q_proj  # (d,)

        # Compute logits
        logits = self.R @ o  # (v_vocab,)

        return logits

    def get_kappa_norm_distribution(self, n_samples: int = 1000) -> Dict:
        """Sample kappas from task distribution and analyze.

        Args:
            n_samples: Number of samples to draw

        Returns:
            Dict with mean(||kappa||^2), max, min, distribution info
        """
        kappas_sq = []
        for _ in range(n_samples):
            k = self.rng.integers(0, self.k_vocab)
            e_k = self.E_K[k]
            kappa = self.W_K @ e_k
            kappas_sq.append(np.dot(kappa, kappa))

        kappas_sq = np.array(kappas_sq)
        return {
            'mean': float(np.mean(kappas_sq)),
            'std': float(np.std(kappas_sq)),
            'max': float(np.max(kappas_sq)),
            'min': float(np.min(kappas_sq)),
            'frac_unstable': float(np.sum(kappas_sq >= 2.0) / len(kappas_sq))
        }

    def compute_stability_loss(self) -> float:
        """Compute L_stab = 0.1 * mean(relu(||kappa||^2 - 1.5)).

        Returns:
            Scalar loss value
        """
        if not self.kappa_norms:
            return 0.0

        kappas_sq = np.array(self.kappa_norms)
        penalty = np.maximum(kappas_sq - 1.5, 0.0)
        return 0.1 * float(np.mean(penalty))


def test_model():
    """Self-test for model.py (Section 3.1)."""
    print("Testing model.py...")

    # Test 1: Forward shapes and surprise >= 0
    model = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=42)
    model.reset_state()

    for step in range(5):
        k, v = 10 + step, 50 + step
        surprise, kappa_sq = model.forward_write(k, v)

        assert surprise >= 0, f"Step {step}: surprise < 0"
        assert kappa_sq >= 0, f"Step {step}: kappa_sq < 0"

        logits = model.forward_query(k)
        assert logits.shape == (512,), f"Step {step}: logits shape {logits.shape}"
        assert np.all(np.isfinite(logits)), f"Step {step}: non-finite logits"

    print("  ✓ Forward passes: shapes correct, surprise >= 0, logits finite")

    # Test 2: Determinism
    model1 = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=123)
    model2 = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=123)

    model1.reset_state()
    model2.reset_state()

    for step in range(3):
        k, v = 100 + step, 200 + step

        s1, kappa_sq1 = model1.forward_write(k, v)
        s2, kappa_sq2 = model2.forward_write(k, v)

        assert np.isclose(s1, s2, rtol=1e-6), f"Step {step}: surprise not deterministic"
        assert np.isclose(kappa_sq1, kappa_sq2, rtol=1e-6), f"Step {step}: kappa_sq not deterministic"

    print("  ✓ Determinism: same seed produces identical values")

    # Test 3: Kappa norm distribution
    model = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=456)
    dist = model.get_kappa_norm_distribution(n_samples=1000)

    assert 'mean' in dist and dist['mean'] > 0
    assert 'frac_unstable' in dist and 0 <= dist['frac_unstable'] <= 1

    print(f"  ✓ Kappa distribution: mean={dist['mean']:.3f}, frac_unstable={dist['frac_unstable']:.3f}")

    # Test 4: Stability loss
    model = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=789)
    model.reset_state()

    for _ in range(10):
        k, v = model.rng.integers(0, 512), model.rng.integers(0, 512)
        model.forward_write(k, v)

    loss = model.compute_stability_loss()
    assert loss >= 0, "Stability loss < 0"
    assert np.isfinite(loss), "Stability loss non-finite"

    print(f"  ✓ Stability loss: {loss:.6f} (valid, finite)")

    print("✓ model.py self-test PASSED\n")


if __name__ == '__main__':
    test_model()
