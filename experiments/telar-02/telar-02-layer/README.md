# WS-D — the real layer (extends experiments/telar-01)

**Do not start until Gate G4 (WS-A detector calibration) is resolved** — WS-D assumes a working
calibrated detector.

This workstream is (a) an instrumentation patch on the existing `experiments/telar-01` harness and
(b) an evaluation ladder. It is NOT a rebuild — reuse telar-01's DeltaNet/Titans/linear-attention
training and its chunked CPU checkpoints.

## Instrumentation
In the recurrent eval pass of the DeltaNet-style layer
(`S_t = S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`, per-token learned beta_t), log the
pre-write residual `s_t = ||v_t - S_{t-1} k_t||` per layer per token. Log the analogous residual
for Titans (before its momentum/forget update) and for linear attention (beta == 0, the built-in
negative control). Instrument the recurrent/eval formulation only; do not touch chunk-parallel training.

## Protocol
Train at N_train=32 pairs/seq, d_model=128, 2 layers, telar-01 hyperparameters, 3 seeds per
architecture. Evaluate frozen checkpoints on MQAR with N_eval in {16,32,64,128,256}; per sequence
log the surprise stream and per-query correctness. Calibrate D-1 per model on N_eval=32.

## Predictions (frozen in prereg)
- PD1: Spearman(mean surprise, recall error) > 0.7 for DeltaNet and Titans.
- PD2: in >= 70% of N_eval=64 sequences the alarm fires before the first recall failure, FPR<=10% at N_eval=32.
- PD3: at equal overload, Titans' surprise grows slower than DeltaNet's (per-seed sign test).

## Chunking
chunks <= 4 min wall-clock; checkpoint = harness-native + {run_id, step, rng_state, config_hash,
git_commit}; `queue.json` lists tasks; `python run_next.py` until the queue is empty. Estimated
hours-days of chunked CPU (the telar-01 regime).

## Reuse pointers
- telar-01 code currently lives at `~/Documentos/Nuevo Transformer/files/`
  (telar_mqar.py, telar_analysis.py) and on branch `experiment/telar-01`.
- Keep its framework (JAX or numpy) as-is.
