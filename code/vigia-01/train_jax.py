"""VIGÍA-01 Training with JAX autodiff (C1 — critical fix, ADDENDUM v1.1).

Root cause of the void campaign (commit 9544531): the numpy-only ``train.py``
had no real backprop, so val_acc stayed at chance (~1/512). ADDENDUM v1.1 C1
moves *training* to JAX autodiff; inference streams stay numpy-only and load the
exported weights.

Design (C1):
- Params are a pytree (``ModelParams``).
- Per-sequence forward uses ``lax.scan`` carrying the fast-weight state S.
- Loss = cross-entropy at query steps + L_stab (Section 4).
- Gradients via ``jax.grad`` (``value_and_grad``); optimiser ``optax.adam(3e-3)``
  with global-norm clip 1.0.
- Trained weights are exported to ``weights_seed{S}.npz``; every inference
  stream loads the ``.npz`` and runs in numpy (``model.FastWeightDeltaModel``).

Self-test 3.1.3 is a HARD assert (C1.1): after 500 steps at N=8, val_acc > 0.30
or ``sys.exit(2)``.

Determinism (R0.5): numpy ``default_rng(seed)`` drives data; ``jax.random.PRNGKey``
drives init. eta = beta = 1 fixed; the write rule is NOT learned.
"""

import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import optax
from typing import NamedTuple, Tuple, List, Dict

jax.config.update("jax_enable_x64", False)

D = 64
K_VOCAB = 512
V_VOCAB = 512
N_MAX = 16          # max pairs per training sequence (N ~ U{4..16})
Q = 4              # query steps per sequence
ETA_BETA = 1.0     # canonical delta rule, fixed, NOT learned


class ModelParams(NamedTuple):
    E_K: jnp.ndarray  # (K, d)
    E_V: jnp.ndarray  # (V, d)
    W_K: jnp.ndarray  # (d, d)
    W_V: jnp.ndarray  # (d, d)
    W_Q: jnp.ndarray  # (d, d)
    R: jnp.ndarray    # (V, d)


def init_params(key, k_vocab=K_VOCAB, v_vocab=V_VOCAB, d=D) -> ModelParams:
    scale = 1.0 / jnp.sqrt(d)
    ks = jax.random.split(key, 6)
    return ModelParams(
        E_K=jax.random.normal(ks[0], (k_vocab, d)) * scale,
        E_V=jax.random.normal(ks[1], (v_vocab, d)) * scale,
        W_K=jax.random.normal(ks[2], (d, d)) * scale,
        W_V=jax.random.normal(ks[3], (d, d)) * scale,
        W_Q=jax.random.normal(ks[4], (d, d)) * scale,
        R=jax.random.normal(ks[5], (v_vocab, d)) * scale,
    )


def _seq_loss(params: ModelParams, wk, wv, wm, qk, qt):
    """Loss for ONE sequence.

    wk, wv, wm: (N_MAX,) write keys / values / mask (1 real, 0 pad)
    qk, qt:     (Q,) query keys / target value ids
    """
    def write_step(S, x):
        k, v, m = x
        kap = params.W_K @ params.E_K[k]
        nu = params.W_V @ params.E_V[v]
        err = nu - S @ kap
        S_new = S + m * ETA_BETA * jnp.outer(err, kap)      # masked write
        ksq = jnp.dot(kap, kap) * m                          # 0 for pad steps
        return S_new, ksq

    S0 = jnp.zeros((D, D))
    S, ksq = lax.scan(write_step, S0, (wk, wv, wm))

    def query_ce(qk_i, qt_i):
        o = S @ (params.W_Q @ params.E_K[qk_i])
        logits = params.R @ o
        return optax.softmax_cross_entropy_with_integer_labels(logits, qt_i)

    ce = jnp.mean(jax.vmap(query_ce)(qk, qt))
    # L_stab = 0.1 * mean over REAL writes of relu(||kappa||^2 - 1.5)
    stab = 0.1 * jnp.sum(jnp.maximum(ksq - 1.5, 0.0)) / jnp.maximum(jnp.sum(wm), 1.0)
    return ce + stab


def _batch_loss(params, WK, WV, WM, QK, QT):
    return jnp.mean(jax.vmap(_seq_loss, in_axes=(None, 0, 0, 0, 0, 0))(
        params, WK, WV, WM, QK, QT))


def _seq_acc(params: ModelParams, wk, wv, wm, qk, qt):
    def write_step(S, x):
        k, v, m = x
        kap = params.W_K @ params.E_K[k]
        nu = params.W_V @ params.E_V[v]
        err = nu - S @ kap
        return S + m * ETA_BETA * jnp.outer(err, kap), 0.0
    S0 = jnp.zeros((D, D))
    S, _ = lax.scan(write_step, S0, (wk, wv, wm))

    def query_hit(qk_i, qt_i):
        o = S @ (params.W_Q @ params.E_K[qk_i])
        logits = params.R @ o
        return (jnp.argmax(logits) == qt_i).astype(jnp.float32)
    return jnp.mean(jax.vmap(query_hit)(qk, qt))


def _batch_acc(params, WK, WV, WM, QK, QT):
    return jnp.mean(jax.vmap(_seq_acc, in_axes=(None, 0, 0, 0, 0, 0))(
        params, WK, WV, WM, QK, QT))


# ---- numpy data generation (vectorised, deterministic) ----------------------

def make_batch(rng: np.random.Generator, batch_size: int, n_fixed=None):
    """Build a padded training batch as numpy int32/float32 arrays.

    n_fixed: if given, every sequence uses exactly N=n_fixed writes (used for
    validation). Otherwise N ~ U{4..16} per sequence.
    """
    if n_fixed is None:
        Ns = rng.integers(4, N_MAX + 1, size=batch_size)
    else:
        Ns = np.full(batch_size, n_fixed, dtype=int)
    # distinct keys per row via argsort of random noise
    keys = np.argsort(rng.random((batch_size, K_VOCAB)), axis=1)[:, :N_MAX].astype(np.int32)
    vals = rng.integers(0, V_VOCAB, size=(batch_size, N_MAX)).astype(np.int32)
    mask = (np.arange(N_MAX)[None, :] < Ns[:, None]).astype(np.float32)
    # query positions in [0, N)
    qpos = np.floor(rng.random((batch_size, Q)) * Ns[:, None]).astype(int)
    qk = np.take_along_axis(keys, qpos, axis=1).astype(np.int32)
    qt = np.take_along_axis(vals, qpos, axis=1).astype(np.int32)
    return keys, vals, mask, qk, qt


def _validate(params, rng: np.random.Generator, n_val: int, val_N: int):
    WK, WV, WM, QK, QT = make_batch(rng, n_val, n_fixed=val_N)
    return float(_batch_acc(params,
                            jnp.asarray(WK), jnp.asarray(WV), jnp.asarray(WM),
                            jnp.asarray(QK), jnp.asarray(QT)))


def export_weights(params: ModelParams, path: str):
    np.savez(path,
             E_K=np.asarray(params.E_K), E_V=np.asarray(params.E_V),
             W_K=np.asarray(params.W_K), W_V=np.asarray(params.W_V),
             W_Q=np.asarray(params.W_Q), R=np.asarray(params.R))


def train_model_jax(model_seed: int = 100,
                    num_steps: int = 20000,
                    batch_size: int = 64,
                    val_interval: int = 1000,
                    val_N: int = 16,
                    val_size: int = 512,
                    export_path: str = None,
                    verbose: bool = True) -> Tuple[List[Dict], float]:
    """Train one model seed. Returns (train_log, final_val_acc)."""
    key = jax.random.PRNGKey(model_seed)
    params = init_params(key)
    data_rng = np.random.default_rng(model_seed + 1000)
    val_rng = np.random.default_rng(model_seed + 2000)

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-3))
    opt_state = optimizer.init(params)

    @jax.jit
    def update(params, opt_state, WK, WV, WM, QK, QT):
        loss, grads = jax.value_and_grad(_batch_loss)(params, WK, WV, WM, QK, QT)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    train_log = []
    final_val_acc = 0.0
    for step in range(num_steps):
        WK, WV, WM, QK, QT = make_batch(data_rng, batch_size)
        params, opt_state, loss = update(
            params, opt_state,
            jnp.asarray(WK), jnp.asarray(WV), jnp.asarray(WM),
            jnp.asarray(QK), jnp.asarray(QT))
        val_acc = ''
        if (step + 1) % val_interval == 0:
            va = _validate(params, np.random.default_rng(model_seed + 2000),
                           val_size, val_N)
            final_val_acc = va
            val_acc = va
            if verbose:
                print(f"  seed {model_seed} step {step+1:6d}/{num_steps}: "
                      f"loss={float(loss):.4f} val_acc(N={val_N})={va:.3f}")
        train_log.append({'model_seed': model_seed, 'step': step + 1,
                          'train_loss': float(loss), 'val_acc': val_acc})

    if export_path:
        export_weights(params, export_path)
    return train_log, final_val_acc


def selftest_train():
    """Self-test 3.1.3 (C1.1 HARD assert): 500 steps at N=8, val_acc > 0.30."""
    print("Testing train_jax.py (self-test 3.1.3, HARD assert)...")
    # loss must decrease over the first window and determinism of first 10 steps
    log_a, _ = train_model_jax(model_seed=100, num_steps=10, val_interval=1000,
                               verbose=False)
    log_b, _ = train_model_jax(model_seed=100, num_steps=10, val_interval=1000,
                               verbose=False)
    for a, b in zip(log_a, log_b):
        assert abs(a['train_loss'] - b['train_loss']) < 1e-9, \
            "R0.5 violation: first-10-step losses not deterministic"
    print("  ✓ determinism of first 10 steps (R0.5)")

    log, va = train_model_jax(model_seed=100, num_steps=500, val_interval=500,
                              val_N=8, val_size=256, verbose=True)
    assert log[0]['train_loss'] > log[-1]['train_loss'], "loss did not decrease"
    print(f"  ✓ loss decreased ({log[0]['train_loss']:.3f} -> {log[-1]['train_loss']:.3f})")
    if not (va > 0.30):
        print(f"  ✗ HARD ASSERT FAILED (C1.1): val_acc(N=8)@500 = {va:.3f} <= 0.30")
        sys.exit(2)
    print(f"  ✓ HARD assert (C1.1): val_acc(N=8)@500 = {va:.3f} > 0.30")
    print("✓ train_jax.py self-test PASSED\n")


if __name__ == '__main__':
    selftest_train()
