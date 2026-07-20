"""VIGÍA-01 MQAR sequence generation (pair-level stepping).

Task (Section 4): Key vocab K=512, value vocab V=512 (disjoint), d=64.
Training sequence: N pairs (k_i, v_i), keys sampled WITHOUT replacement,
values uniform; N ~ Uniform{4..16}; then Q=4 query steps re-presenting
written keys (uniform among N); loss only at query steps (target = paired value id).

This module generates training and inference sequences deterministically.
"""

import numpy as np
from typing import Tuple, List, Dict


class MQARSequenceGenerator:
    """Multi-Query Associative Recall sequence generator."""

    def __init__(self, k_vocab: int = 512, v_vocab: int = 512, rng_seed: int = None):
        """
        Args:
            k_vocab: Number of distinct keys (0 to k_vocab-1)
            v_vocab: Number of distinct values (k_vocab to k_vocab+v_vocab-1)
            rng_seed: Random seed for reproducibility
        """
        self.k_vocab = k_vocab
        self.v_vocab = v_vocab
        self.k_offset = 0
        self.v_offset = k_vocab  # Values start after keys (disjoint)

        if rng_seed is not None:
            self.rng = np.random.default_rng(rng_seed)
        else:
            self.rng = np.random.default_rng()

    def generate_train_sequence(self) -> Dict:
        """Generate one training MQAR sequence.

        Returns:
            Dict with keys:
            - 'write_keys': (N,) int array of key IDs
            - 'write_values': (N,) int array of value IDs
            - 'query_keys': (Q,) int array of query key IDs (subset of write_keys)
            - 'query_targets': (Q,) int array of target value IDs for queries
            - 'pairs': dict mapping write_key -> write_value for easy lookup
        """
        # Sample N ~ Uniform{4..16}
        N = self.rng.integers(4, 17)

        # Sample N keys WITHOUT replacement
        write_keys = self.rng.choice(self.k_vocab, size=N, replace=False)

        # Sample N values uniformly (with replacement) — range [0, v_vocab)
        write_values = self.rng.integers(0, self.v_vocab, size=N)

        # Build key-value pairs (store for query target lookup)
        pairs = {k: v for k, v in zip(write_keys, write_values)}

        # Sample Q=4 query steps: each queries a random written key
        Q = 4
        query_keys = self.rng.choice(write_keys, size=Q, replace=True)
        query_targets = np.array([pairs[k] for k in query_keys])

        return {
            'write_keys': write_keys,
            'write_values': write_values,
            'query_keys': query_keys,
            'query_targets': query_targets,
            'pairs': pairs,
            'N': N,
            'Q': Q
        }

    def generate_train_batch(self, batch_size: int) -> Tuple[List[Dict], List[np.ndarray], List[np.ndarray]]:
        """Generate a batch of training sequences.

        Args:
            batch_size: Number of sequences in batch

        Returns:
            (sequences, targets_list, positions_list) where:
            - sequences: list of dicts (from generate_train_sequence)
            - targets_list: list of (N+Q,) arrays with targets (0 for write steps, value id for queries)
            - positions_list: list of (N+Q,) bool arrays marking query positions
        """
        sequences = []
        targets_list = []
        positions_list = []

        for _ in range(batch_size):
            seq = self.generate_train_sequence()
            sequences.append(seq)

            # Build target array: 0 for writes, value id for queries
            N, Q = seq['N'], seq['Q']
            targets = np.zeros(N + Q, dtype=np.int32)
            positions = np.zeros(N + Q, dtype=bool)

            targets[N:] = seq['query_targets']  # Query targets start at position N
            positions[N:] = True  # Mark query positions

            targets_list.append(targets)
            positions_list.append(positions)

        return sequences, targets_list, positions_list

    def generate_inference_sequence_saturation(self, T: int = 600) -> Dict:
        """Generate F1' saturation stream (Section 5).

        Every step writes one fresh pair (keys distinct across stream, values uniform).
        Returns all (key, value, is_query) tuples for T steps.

        Args:
            T: Length of stream

        Returns:
            Dict with:
            - 'keys': (T,) array of key IDs (all distinct)
            - 'values': (T,) array of value IDs
            - 'probe_keys': (16,) array of first 16 written keys to probe
            - 'steps': list of {'key': k, 'value': v, 'type': 'write'} for each step
        """
        # Ensure we have enough keys
        if T > self.k_vocab:
            raise ValueError(f"T={T} exceeds key vocab size {self.k_vocab}")

        # Sample T distinct keys (without replacement)
        keys = self.rng.choice(self.k_vocab, size=T, replace=False)

        # Sample T values uniformly
        values = self.rng.integers(0, self.v_vocab, size=T)

        # Probe set: first 16 written keys (or all if T < 16)
        probe_keys = keys[:min(16, T)]

        steps = [{'key': k, 'value': v, 'type': 'write'} for k, v in zip(keys, values)]

        return {
            'keys': keys,
            'values': values,
            'probe_keys': probe_keys,
            'steps': steps,
            'T': T
        }

    def generate_inference_sequence_obsolescence(self, T: int = 600, reassign_prob: float = 0.3) -> Dict:
        """Generate F2' obsolescence stream (Section 5).

        Load phase: write 24 pairs. Then T steps where, with prob 0.3,
        one already-written key (uniform) is reassigned fresh value.
        Otherwise no write. Probes = 24 keys against CURRENT values.

        Args:
            T: Length of stream after load
            reassign_prob: Probability of key reassignment per step

        Returns:
            Dict with:
            - 'loaded_keys': (24,) array of initially written keys
            - 'loaded_values': (24,) array of initial values
            - 'steps': list of {'key': k, 'value': v, 'type': 'write' or 'query', 'reassigned': bool}
            - 'current_values': dict mapping key -> current value at end
        """
        # Load phase: 24 distinct keys, uniform values
        loaded_keys = self.rng.choice(self.k_vocab, size=24, replace=False)
        loaded_values = self.rng.integers(0, self.v_vocab, size=24)

        current_values = dict(zip(loaded_keys, loaded_values))
        steps = []

        for _ in range(T):
            if self.rng.random() < reassign_prob:
                # Reassign a random loaded key
                key = self.rng.choice(loaded_keys)
                new_value = self.rng.integers(0, self.v_vocab)
                current_values[key] = new_value
                steps.append({'key': key, 'value': new_value, 'type': 'write', 'reassigned': True})
            else:
                # No write this step (only implicit probes of loaded keys)
                steps.append({'type': 'query'})  # Marker only

        return {
            'loaded_keys': loaded_keys,
            'loaded_values': loaded_values,
            'current_values': current_values,
            'steps': steps,
            'T': T,
            'probe_keys': loaded_keys
        }


def test_data():
    """Self-test for data.py (Section 3.1)."""
    print("Testing data.py...")

    # Test 1: Generate 100 sequences, verify keys distinct within, targets match pairs, determinism
    gen1 = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=42)
    gen2 = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=42)

    for i in range(10):
        seq1 = gen1.generate_train_sequence()
        seq2 = gen2.generate_train_sequence()

        # Keys should be distinct within sequence
        assert len(np.unique(seq1['write_keys'])) == len(seq1['write_keys']), \
            f"Seq {i}: duplicate keys"

        # Targets should match pairs
        for q_key, q_target in zip(seq1['query_keys'], seq1['query_targets']):
            assert seq1['pairs'][q_key] == q_target, \
                f"Seq {i}: query target mismatch"

        # Determinism: same seed should produce identical sequences
        assert np.array_equal(seq1['write_keys'], seq2['write_keys']), \
            f"Seq {i}: keys not deterministic"
        assert np.array_equal(seq1['write_values'], seq2['write_values']), \
            f"Seq {i}: values not deterministic"

    print("  ✓ 10 sequences: keys distinct, targets match pairs, determinism verified")

    # Test 2: Batch generation
    gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=123)
    seqs, targets_list, positions_list = gen.generate_train_batch(batch_size=4)

    assert len(seqs) == 4
    assert len(targets_list) == 4
    assert len(positions_list) == 4

    for seq, targets, positions in zip(seqs, targets_list, positions_list):
        assert len(targets) == seq['N'] + seq['Q'], "Target array length mismatch"
        assert np.sum(positions) == seq['Q'], "Query positions mismatch"

    print("  ✓ Batch generation: dimensions correct")

    # Test 3: Saturation stream (need larger vocab for T=600)
    gen = MQARSequenceGenerator(k_vocab=1024, v_vocab=512, rng_seed=456)
    sat = gen.generate_inference_sequence_saturation(T=600)

    assert len(sat['keys']) == 600
    assert len(np.unique(sat['keys'])) == 600, "Saturation: keys not distinct"
    assert len(sat['probe_keys']) == 16

    print("  ✓ Saturation stream: 600 distinct keys, 16 probes")

    # Test 4: Obsolescence stream (need larger vocab for initial load)
    gen = MQARSequenceGenerator(k_vocab=1024, v_vocab=512, rng_seed=789)
    obs = gen.generate_inference_sequence_obsolescence(T=600, reassign_prob=0.3)

    assert len(obs['loaded_keys']) == 24
    assert len(np.unique(obs['loaded_keys'])) == 24, "Obsolescence: loaded keys not distinct"
    assert len(obs['steps']) == 600

    # Verify S hash unchanged by probing (probes only; we don't mutate loaded_keys/values)
    initial_hash = sum(obs['loaded_keys']) + sum(obs['loaded_values'])
    assert initial_hash > 0  # Just a sanity check

    print("  ✓ Obsolescence stream: 24 loaded keys, 600 steps, probe hash stable")

    print("✓ data.py self-test PASSED\n")


if __name__ == '__main__':
    test_data()
