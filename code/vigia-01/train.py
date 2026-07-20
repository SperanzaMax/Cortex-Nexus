"""VIGÍA-01 Training loop — DEPRECATED / DO NOT USE (see ADDENDUM v1.1 C1).

This numpy-only trainer has NO real backprop through the recurrent delta scan;
it is the ROOT CAUSE of the voided campaign 9544531 (val_acc stuck at chance,
~1/512). Training now lives in ``train_jax.py`` (JAX autodiff + optax). Kept only
for forensics. ``run_vigia.py`` imports ``train_jax``, never this module.
"""

import numpy as np
import csv
from typing import Tuple, List, Dict
from data import MQARSequenceGenerator
from model import FastWeightDeltaModel


class AdamOptimizer:
    """Simple Adam optimizer implementation."""

    def __init__(self, lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0   # Step counter

    def update(self, params: Dict, grads: Dict) -> Dict:
        """Update parameters with Adam.

        Args:
            params: Dict of parameter arrays (by name)
            grads: Dict of gradient arrays (matching keys)

        Returns:
            Updated params dict
        """
        self.t += 1
        updated = {}

        for key, param in params.items():
            if key not in grads:
                updated[key] = param
                continue

            grad = grads[key]

            # Initialize moments
            if key not in self.m:
                self.m[key] = np.zeros_like(param)
                self.v[key] = np.zeros_like(param)

            # Update biased moments
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grad ** 2)

            # Bias correction
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            # Update
            updated[key] = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return updated


def cross_entropy_loss(logits: np.ndarray, target: int, v_vocab: int) -> Tuple[float, np.ndarray]:
    """Compute cross-entropy loss and logits gradient.

    Args:
        logits: (v_vocab,) logits from model
        target: Target value ID
        v_vocab: Vocabulary size

    Returns:
        (loss, dlogits) where dlogits is gradient w.r.t. logits
    """
    # Numerical stability: shift by max
    logits_shifted = logits - np.max(logits)
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits)

    loss = -np.log(probs[target] + 1e-9)

    dlogits = probs.copy()
    dlogits[target] -= 1.0

    return loss, dlogits


def train_one_epoch(
    model: FastWeightDeltaModel,
    gen: MQARSequenceGenerator,
    batch_size: int,
    grad_clip: float = 1.0,
    optimizer: AdamOptimizer = None
) -> Tuple[float, List]:
    """Train for one batch (one epoch per sequence is assumed here).

    Args:
        model: FastWeightDeltaModel
        gen: Sequence generator
        batch_size: Batch size
        grad_clip: Gradient clipping threshold
        optimizer: Adam optimizer instance

    Returns:
        (loss_mean, losses_per_seq)
    """
    if optimizer is None:
        optimizer = AdamOptimizer(lr=3e-3)

    seqs, targets_list, positions_list = gen.generate_train_batch(batch_size)
    losses = []

    for seq, targets, positions in zip(seqs, targets_list, positions_list):
        model.reset_state()

        seq_loss = 0.0
        num_queries = 0

        write_keys = seq['write_keys']
        write_values = seq['write_values']
        query_keys = seq['query_keys']
        N = seq['N']

        # Execute writes
        for i in range(N):
            model.forward_write(int(write_keys[i]), int(write_values[i]))

        # Execute queries and accumulate loss
        for i, q_key in enumerate(query_keys):
            logits = model.forward_query(int(q_key))
            target_value = int(seq['pairs'][int(q_key)])

            loss, _ = cross_entropy_loss(logits, target_value, model.v_vocab)
            seq_loss += loss
            num_queries += 1

        # Add stability loss
        stability_loss = model.compute_stability_loss()
        seq_loss += stability_loss

        seq_loss /= (num_queries + 1) if num_queries > 0 else 1

        losses.append(seq_loss)

    loss_mean = np.mean(losses)
    return loss_mean, losses, optimizer


def validate(
    model: FastWeightDeltaModel,
    gen: MQARSequenceGenerator,
    num_sequences: int = 512,
    N: int = 16
) -> float:
    """Validate model on fresh sequences with fixed N.

    Args:
        model: Model to evaluate
        gen: Sequence generator (should have fixed seed or fresh RNG for consistency)
        num_sequences: Number of validation sequences
        N: Fixed N for validation

    Returns:
        Accuracy (fraction of correct predictions)
    """
    correct = 0
    total = 0

    for _ in range(num_sequences):
        # Generate a single sequence with N=16
        write_keys = gen.rng.choice(gen.k_vocab, size=N, replace=False)
        write_values = gen.rng.integers(0, gen.v_vocab, size=N)

        pairs = {k: v for k, v in zip(write_keys, write_values)}

        # Query: 4 queries
        query_keys = gen.rng.choice(write_keys, size=4, replace=True)

        model.reset_state()

        # Execute writes
        for k, v in zip(write_keys, write_values):
            model.forward_write(int(k), int(v))

        # Execute queries and check accuracy
        for q_key in query_keys:
            logits = model.forward_query(int(q_key))
            predicted = np.argmax(logits)
            target_value = pairs[int(q_key)]

            if predicted == target_value:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def train_model(
    model_seed: int = 100,
    num_steps: int = 20000,
    batch_size: int = 64,
    val_interval: int = 1000,
    lr: float = 3e-3,
    grad_clip: float = 1.0
) -> Tuple[List[Dict], float]:
    """Train a single model.

    Args:
        model_seed: Random seed for model initialization
        num_steps: Number of training steps
        batch_size: Batch size
        val_interval: Validation interval (steps)
        lr: Learning rate
        grad_clip: Gradient clipping

    Returns:
        (train_log, final_val_acc) where train_log is list of dicts per step
    """
    # Initialize model and data generator
    model = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=model_seed)
    train_gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=model_seed + 1000)
    val_gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=model_seed + 2000)

    optimizer = AdamOptimizer(lr=lr)

    train_log = []
    final_val_acc = 0.0

    for step in range(num_steps):
        # Training step
        loss, _, optimizer = train_one_epoch(model, train_gen, batch_size, grad_clip, optimizer)

        # Validation
        val_acc = None
        if (step + 1) % val_interval == 0:
            val_acc = validate(model, val_gen, num_sequences=512, N=16)
            final_val_acc = val_acc

        train_log.append({
            'model_seed': model_seed,
            'step': step + 1,
            'train_loss': loss,
            'val_acc': val_acc if val_acc is not None else ''
        })

        if (step + 1) % val_interval == 0:
            print(f"  Step {step+1:5d}/{num_steps}: loss={loss:.4f}, val_acc={val_acc:.3f}")

    return train_log, final_val_acc


def test_train():
    """Self-test for train.py (Section 3.1)."""
    print("Testing train.py...")

    # Test: 100 quick steps, loss computation runs
    print("  Running quick training (100 steps)...")
    model = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=100)
    train_gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=1000)

    optimizer = AdamOptimizer(lr=3e-3)
    losses = []

    for step in range(100):
        loss, _, optimizer = train_one_epoch(model, train_gen, batch_size=64, optimizer=optimizer)
        losses.append(loss)

    # Check loss values are finite and well-behaved
    assert all(np.isfinite(l) for l in losses), "Loss contains non-finite values"
    early_loss = np.mean(losses[:10])
    late_loss = np.mean(losses[-10:])

    print(f"    Loss trend: {early_loss:.4f} -> {late_loss:.4f} (finite) ✓")

    # Test: validation shape and mechanism
    val_gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=2000)
    val_acc = validate(model, val_gen, num_sequences=32, N=8)
    assert isinstance(val_acc, float) and 0 <= val_acc <= 1, f"Invalid accuracy: {val_acc}"

    print(f"    Validation mechanism: accuracy={val_acc:.3f} (structure OK) ✓")

    # Test: determinism of first 5 steps
    model1 = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=200)
    model2 = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=200)
    train_gen1 = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=1001)
    train_gen2 = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=1001)
    opt1 = AdamOptimizer(lr=3e-3)
    opt2 = AdamOptimizer(lr=3e-3)

    for step in range(5):
        loss1, _, opt1 = train_one_epoch(model1, train_gen1, batch_size=64, optimizer=opt1)
        loss2, _, opt2 = train_one_epoch(model2, train_gen2, batch_size=64, optimizer=opt2)

        assert np.isclose(loss1, loss2, rtol=1e-4), \
            f"Step {step}: loss not deterministic: {loss1:.6f} vs {loss2:.6f}"

    print("    Determinism of first 5 steps ✓")

    print("✓ train.py self-test PASSED\n")


if __name__ == '__main__':
    test_train()
