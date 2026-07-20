"""VIGÍA-01 Inference streams (F1' saturation, F2' obsolescence; Section 5).

Inference is numpy-only on FROZEN trained weights (C1): callers build the model
with ``FastWeightDeltaModel.from_weights(weights_seed{S}.npz)``.

Fixes vs the voided campaign:
- REAL recall: a probe is correct iff argmax(query logits) == the CURRENT value
  id of that key. (The void code did ``correct += 1`` unconditionally, so recall
  was always 1.0 and T_c never fired.)
- C5 functional-model guard: if median probe recall over the FIRST 10 steps is
  < 0.6 the stream is aborted with status "model not functional" — this stops
  timing artifacts (tiny T_c, alarms inside the baseline window) on broken models.
- Records S1 (surprise), S2 (Δ‖S‖_F) and S3 (PR(S), SVD every 8 steps,
  interpolated) so the measurement pipeline (signals.py) can run.

Probing is pure query forward passes (no write); model.S is only mutated by
write steps, satisfying the S-hash invariant.
"""

import numpy as np
from typing import Dict, List, Optional
from model import FastWeightDeltaModel
from signals import compute_participation_ratio

FUNCTIONAL_RECALL_FLOOR = 0.6   # C5: median recall over first 10 steps
PROBE_P = 16                     # F1' probe set size (first P written pairs)


def _probe_recall(model: FastWeightDeltaModel, probe_keys, true_values) -> float:
    """Fraction of probe keys whose argmax query logit equals the true value."""
    hits = 0
    for k, tv in zip(probe_keys, true_values):
        logits = model.forward_query(int(k))
        if int(np.argmax(logits)) == int(tv):
            hits += 1
    return hits / len(probe_keys)


def _pr_series(pr_samples: List[float], sample_steps: List[int], T: int) -> np.ndarray:
    """Interpolate PR(S) (sampled every 8 steps) to a length-T series (S3)."""
    if not pr_samples:
        return np.zeros(T)
    return np.interp(np.arange(T), np.asarray(sample_steps), np.asarray(pr_samples))


def run_inference_saturation(model: FastWeightDeltaModel,
                             key_sequence: np.ndarray,
                             value_sequence: np.ndarray,
                             probe_keys: np.ndarray,
                             pr_every: int = 8) -> Dict:
    """F1' saturation: every step writes one fresh pair; probe the first P keys.

    T_c = first t with MA(5) recall < 0.5 for 10 consecutive steps (else T).
    """
    model.reset_state()
    T = len(key_sequence)
    P = min(PROBE_P, len(probe_keys))
    probe_keys = np.asarray(probe_keys)[:P]
    # true values of the probe keys = the values they were written with
    key_to_val = {int(k): int(v) for k, v in zip(key_sequence, value_sequence)}
    probe_true = np.array([key_to_val[int(k)] for k in probe_keys])

    surprises = np.zeros(T)
    frob = np.zeros(T)
    recalls = np.zeros(T)
    pr_samples, pr_steps = [], []
    prev_frob = 0.0

    for t in range(T):
        s, _ = model.forward_write(int(key_sequence[t]), int(value_sequence[t]))
        surprises[t] = s
        f = float(np.linalg.norm(model.S))
        frob[t] = f - prev_frob            # S2 = Δ‖S‖_F
        prev_frob = f
        if t % pr_every == 0:
            pr_samples.append(compute_participation_ratio(model.S))
            pr_steps.append(t)
        recalls[t] = _probe_recall(model, probe_keys, probe_true)

    S3 = _pr_series(pr_samples, pr_steps, T)

    # C5 functional-model guard. NOTE (decision A-V4): F1' probes are the first
    # P written pairs, so they are not all present until step P; the guard is
    # therefore evaluated over the 10 steps AFTER the probe set is established
    # (steps [P, P+10)). This resolves the C5-vs-Section-5 window conflict
    # without touching the 0.6 floor. Logged for Maxi.
    warm = P
    recall_first10 = float(np.median(recalls[warm:warm + 10]))
    functional = recall_first10 >= FUNCTIONAL_RECALL_FLOOR

    # T_c: MA(5) recall < 0.5 sustained 10 consecutive steps
    ma5 = np.convolve(recalls, np.ones(5) / 5, mode='same')
    T_c = _sustained_collapse(ma5, 0.5, 10)
    if T_c is None:
        T_c = T

    return {'surprises': surprises, 'S2_dfrob': frob, 'S3_pr': S3,
            'recalls': recalls, 'ma5': ma5, 'T_c': int(T_c), 'T': T,
            'functional': bool(functional), 'recall_first10': recall_first10}


def run_inference_obsolescence(model: FastWeightDeltaModel,
                               loaded_keys: np.ndarray,
                               loaded_values: np.ndarray,
                               stream_events: List[Dict],
                               pr_every: int = 8) -> Dict:
    """F2' obsolescence: load 24 pairs, then reassignment writes; probe the 24
    loaded keys against their CURRENT values.

    T_c = MA(5) recall < 0.5 sustained 5 consecutive steps (else T).
    """
    model.reset_state()
    for k, v in zip(loaded_keys, loaded_values):
        model.forward_write(int(k), int(v))

    current = {int(k): int(v) for k, v in zip(loaded_keys, loaded_values)}
    probe_keys = np.asarray(loaded_keys)

    T = len(stream_events)
    surprises = np.zeros(T)
    frob = np.zeros(T)
    recalls = np.zeros(T)
    pr_samples, pr_steps = [], []
    prev_frob = float(np.linalg.norm(model.S))

    for t, ev in enumerate(stream_events):
        if ev.get('type') == 'write':
            k, v = int(ev['key']), int(ev['value'])
            s, _ = model.forward_write(k, v)
            current[k] = v            # value is now obsolete/updated
            surprises[t] = s
        else:
            surprises[t] = 0.0        # no write this step
        f = float(np.linalg.norm(model.S))
        frob[t] = f - prev_frob
        prev_frob = f
        if t % pr_every == 0:
            pr_samples.append(compute_participation_ratio(model.S))
            pr_steps.append(t)
        probe_true = np.array([current[int(k)] for k in probe_keys])
        recalls[t] = _probe_recall(model, probe_keys, probe_true)

    S3 = _pr_series(pr_samples, pr_steps, T)
    recall_first10 = float(np.median(recalls[:min(10, T)]))
    functional = recall_first10 >= FUNCTIONAL_RECALL_FLOOR

    ma5 = np.convolve(recalls, np.ones(5) / 5, mode='same')
    T_c = _sustained_collapse(ma5, 0.5, 5)
    if T_c is None:
        T_c = T

    return {'surprises': surprises, 'S2_dfrob': frob, 'S3_pr': S3,
            'recalls': recalls, 'ma5': ma5, 'T_c': int(T_c), 'T': T,
            'functional': bool(functional), 'recall_first10': recall_first10}


def _sustained_collapse(ma5: np.ndarray, thr: float, k: int) -> Optional[int]:
    """First index t such that ma5[t-k+1..t] are all < thr (returns t)."""
    below = ma5 < thr
    run = 0
    for t in range(len(ma5)):
        run = run + 1 if below[t] else 0
        if run >= k:
            return t
    return None


def test_streams():
    """Self-test for streams.py (Section 3.1.4)."""
    print("Testing streams.py...")
    import os, tempfile
    from data import MQARSequenceGenerator
    from train_jax import train_model_jax, export_weights, train_model_jax as _t

    # Train a tiny functional model so recall is meaningful (not a random model)
    tmp = os.path.join(tempfile.gettempdir(), 'vigia_streams_selftest.npz')
    train_model_jax(model_seed=100, num_steps=500, val_interval=500, val_N=8,
                    val_size=128, export_path=tmp, verbose=False)
    model = FastWeightDeltaModel.from_weights(tmp)

    # Test 1: F1' — S hash unchanged by probing (probes never write)
    gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512, rng_seed=42)
    sat = gen.generate_inference_sequence_saturation(T=120)
    m2 = FastWeightDeltaModel.from_weights(tmp)
    m2.reset_state()
    for k, v in zip(sat['keys'][:20], sat['values'][:20]):
        m2.forward_write(int(k), int(v))
    h_before = float(np.linalg.norm(m2.S))
    for _ in range(50):
        m2.forward_query(int(sat['keys'][0]))
    h_after = float(np.linalg.norm(m2.S))
    assert abs(h_before - h_after) < 1e-9, "probing mutated S (S-hash changed)"
    print("  ✓ probing does not write (S-hash invariant)")

    res = run_inference_saturation(model, sat['keys'], sat['values'], sat['probe_keys'])
    assert len(res['surprises']) == 120 and len(res['S3_pr']) == 120
    assert 1 <= res['T_c'] <= 120
    # a trained model must start functional (recall high early)
    assert res['functional'], f"trained model not functional (recall_first10={res['recall_first10']})"
    # and saturation must eventually collapse recall below 1.0
    assert res['recalls'].min() < res['recalls'][:10].mean(), "no recall degradation under saturation"
    print(f"  ✓ F1' saturation: functional early (recall_first10={res['recall_first10']:.2f}), "
          f"T_c={res['T_c']}, recall {res['recalls'][:5].mean():.2f}->{res['recalls'][-5:].mean():.2f}")

    # Test 2: F2' obsolescence
    obs = gen.generate_inference_sequence_obsolescence(T=300, reassign_prob=0.3)
    res2 = run_inference_obsolescence(model, obs['loaded_keys'], obs['loaded_values'], obs['steps'])
    assert len(res2['surprises']) == 300 and len(res2['recalls']) == 300
    print(f"  ✓ F2' obsolescence: functional={res2['functional']} "
          f"(recall_first10={res2['recall_first10']:.2f}), T_c={res2['T_c']}")

    # Test 3: C5 guard fires on a RANDOM (untrained) model
    rnd = FastWeightDeltaModel(k_vocab=512, v_vocab=512, d=64, rng_seed=7)
    res3 = run_inference_saturation(rnd, sat['keys'], sat['values'], sat['probe_keys'])
    assert not res3['functional'], "C5 guard should flag a random model as non-functional"
    print(f"  ✓ C5 guard flags random model (recall_first10={res3['recall_first10']:.2f} < {FUNCTIONAL_RECALL_FLOOR})")

    print("✓ streams.py self-test PASSED\n")


if __name__ == '__main__':
    test_streams()
