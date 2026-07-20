# VIGIA-01 — EXECUTOR HANDOFF v1.0
Reasoning layer: Claude Fable 5 · 2026-07-19 · Program: VIGIA (founding case: TELAR-02) · Converges with TELAR WS-D.
Written for a lower-capacity executor model. Follow literally. Do not improvise. When in doubt: HALT (Rule R0.6).

---

## 0. Run order (the only allowed sequence)

1. **Task 0 (WS-T0)** — bibliographic verification -> `NOVELTY.md`. Independent of code; may run in parallel.
2. **Task 1** — implement code (Section 3.1 order, with self-tests) and run SMOKE (`VIGIA_QUICK=1`, blocks v2..v5 reduced). Produce `SMOKE_REPORT.md`. **STOP.**
3. **Freeze** — Maxi reviews smoke, applies amendments (append-only), freezes `prereg_vigia01.md` (Section 8), computes SHA-256, commits. Executor does not proceed without the recorded hash.
4. **Task 2** — full campaign: v0 -> v1 -> v2 -> v3 -> v4 -> v5 -> v6 (Section 7). v0 first, always.
5. **Task 3** — handback package (Section 10). Any gate FAIL or ambiguity at any point: HALT, write traces, return.

## 1. Rules

- **R0.1 TELAR-02 conventions win.** Detrending: Gaussian kernel, bandwidth = analysis window. NEVER EWMA. Kappa-sigma reference params: `results/letter_reference/frozen_params.json`. CUSUM: Section 6.4. Port functions from `code/telar-02-mechanism/` and `code/telar-02-beta/`; do not reimplement differently.
- **R0.2 Verdict vocabulary.** Tier-1 predictions: CONFIRMED / REFUTED / AMBIGUOUS. Tier-2: estimates + 95% bootstrap CI, no verdicts. Gates: PASS / FAIL.
- **R0.3 Denominator rule (PW5 lesson).** Every fraction over runs uses ALL runs in the condition. A run whose alarm never fires before stream end counts as lambda = -0.01 (failure to warn). Always report k/N explicitly.
- **R0.4 No post-hoc tuning.** Amendments append-only with date, before full campaign only. `ANOMALIES.md` mandatory (format: ID, date, block, observation, decision).
- **R0.5 Determinism.** `numpy.random.default_rng(seed)` / `jax.random.PRNGKey(seed)` only. Rerunning any block with the same seed must reproduce values to 1e-12. Violation = HALT (find the RNG/BLAS leak).
- **R0.6 No interpretation.** The executor never redesigns, reinterprets ambiguous results, or adjusts thresholds. HALT and return with traces.
- **R0.7 Seeds are the unit of analysis.** Inference seeds 0-9 = calibration, 10-19 = held-out. Model-training seeds {100, 101, 102}.
- **R0.8 Orientation freeze.** For every LEVEL statistic, the AUROC sign/orientation is chosen on calibration seeds only, written to `results/vigia01/orientations.json`, then frozen. Held-out data never changes an orientation.

## 2. Task 0 — WS-T0 bibliographic verification -> `NOVELTY.md`

**Purpose.** Before any novelty claim in Paper A, establish what the neighboring literatures already do, and verify that the VIGIA combination — (a) strictly free signals, (b) positive lead time lambda (anticipation, not detection), (c) a dynamical taxonomy predicting which statistic class can warn, (d) anti-Goodhart under closed loop — is unclaimed.

**Method.** Run each query on arXiv + Google Scholar + Semantic Scholar. Triage the top 10 hits per query. Then one forward/backward citation pass on the top-5 ADJACENT items. Cap: 40 triaged items total.

Queries (verbatim):
1. "early warning signals" neural network failure
2. anticipating failure internal signals language models
3. surprise residual monitoring associative memory
4. fast weight memory collapse detection
5. linear attention memory saturation monitoring
6. KV cache statistics failure prediction
7. hallucination prediction internal states lead time
8. semantic entropy hallucination detection
9. out-of-distribution detection internal signals survey
10. critical slowing down machine learning
11. attention entropy degradation long context
12. context rot detection LLM
13. test-time memory forgetting gate surprise
14. reward hacking learned gating sensor
15. self-monitoring runtime neural network free signals

Triage table columns: `ref | year | what it does | detection or anticipation (reports lead?) | signal free? | acts on signal? | verdict | notes`.
Verdicts: **DISTINCT** (different problem), **ADJACENT** (same neighborhood, different combination), **OVERLAPPING** (free signal + positive lead + failure anticipation in a neural memory/sequence model).

Known anchors that MUST appear triaged: Hendrycks & Gimpel 2017 (max-softmax OOD); Lee et al. 2018 (Mahalanobis); Liu et al. 2020 (energy OOD); Kadavath et al. 2022 (models know what they know); Azaria & Mitchell 2023 (internal-state probing); Farquhar et al. 2024, Nature (semantic entropy); Behrouz et al. 2024/2025 (Titans / MIRAS); Cohen et al. 2021 (edge of stability); arXiv 2602.20365 (memory effects mislead classical EWS indicators — convergent, cite as ally); arXiv 2605.06946 (adaptive memory decay, log-linear attention — competition forming for the controller line).

**Output.** `NOVELTY.md` = triage table + one delimitation paragraph stating exactly which combination is unclaimed, with citations. **HALT rule:** any OVERLAPPING verdict -> stop, flag to reasoning layer before any paper framing.

## 3. Environment and repo layout

Repo: `fast-weight-memory-saturation`, new branch `experiment/vigia-01` from main.
Dependencies: numpy, scipy, matplotlib (as `code/requirements.txt`). A numpy-only reference implementation is REQUIRED (JAX optional mirror). CPU only.

New code under `code/vigia-01/`:
```
data.py       # MQAR sequence generation
model.py      # embeddings + canonical delta fast-weight layer + readout
train.py      # training loop (block v2)
streams.py    # inference failure/control streams (F1', F2')
signals.py    # S1/S2/S3 + level & fluctuation statistics (ported conventions)
detectors.py  # CUSUM + kappa-sigma (ported from telar-02-beta)
run_vigia.py  # CLI: v0|v1|v2|v3|v4|v5|v6 ; env VIGIA_QUICK=1 for smoke
figures_vigia.py
```
Outputs under `results/vigia01/`: `runs/`, `aggregates/`, `orientations.json`, `ANOMALIES.md`, `RESULTS_VIGIA01.md`, `SMOKE_REPORT.md`, `prereg_vigia01.md`.

### 3.1 Implementation order with self-tests (do them in this order, run each test before moving on)
1. `data.py` — test: generate 100 sequences, assert keys distinct within sequence, targets match pairs, determinism (same seed -> identical batch).
2. `model.py` — test: forward shapes; surprise s >= 0; with random init, query logits finite; determinism.
3. `train.py` — test: 500 quick steps at N=8 reach val acc > 0.30; loss decreases; determinism of first 10 steps.
4. `streams.py` — test: F1' stream writes 600 distinct keys; probes never write (S hash unchanged by probing); F2' reassignment rate ~0.3 over 10k steps.
5. `signals.py` — test: on white noise, detrended AC1 approx 0; PR(I_64) = 64; PR(rank-1) = 1.
6. `detectors.py` — test: CUSUM reproduces one archived TELAR-02 R6 row end-to-end from stored surprise series if available; else synthetic step-change detected with positive lead.
7. `run_vigia.py` smoke (`VIGIA_QUICK=1`): seeds 0-2 / 10-12, v2 with 4,000 train steps, v4/v5 with T=300. Produce `SMOKE_REPORT.md` (Gate V-G5). STOP.

## 4. Model and training (block v2)

**Task (MQAR, pair-level stepping).** Key vocab K = 512, value vocab V = 512 (disjoint id ranges), d = 64. A training sequence: N pairs (k_i, v_i), keys sampled WITHOUT replacement, values uniform; N ~ Uniform{4..16}; then Q = 4 query steps re-presenting written keys (uniform among the N); loss only at query steps (target = paired value id).

**Model (~100k params).**
- Embeddings E_K in R^{512x64}, E_V in R^{512x64}; init N(0, 1/sqrt(64)).
- Projections W_K, W_V, W_Q in R^{64x64}; readout R in R^{512x64}. Init N(0, 1/sqrt(64)).
- Fast weight S in R^{64x64}, S_0 = 0, reset each sequence.
- Write step (pair (k, v)): kappa = W_K E_K[k]; nu = W_V E_V[v]; **s = ||nu - S kappa||_2 (surprise, recorded BEFORE the update)**; S <- S + eta (nu - S kappa) kappa^T with **eta = 1, beta = 1 fixed** (canonical delta rule; the write rule is NOT learned — this isolates the question "do learned representations break the mechanism?"; learned gates are VIGIA-02 / WS-T4).
- Query step: o = S (W_Q E_K[q]); logits = R o; cross-entropy. Query steps never write.
- Stability: the delta write contracts iff ||kappa||^2 < 2. Add L_stab = 0.1 * mean(relu(||kappa||^2 - 1.5)) to the loss (frozen choice). Record the ||kappa|| distribution. At inference, record frac(||kappa||^2 >= 2); if > 1%, log anomaly.

**Training.** Adam, lr 3e-3, batch 64, 20,000 steps, grad clip 1.0. Validation: 512 fresh sequences at N = 16, every 1,000 steps. Three model seeds {100, 101, 102}. Output `V2_train.csv` (model_seed, step, train_loss, val_acc) + checkpoints.
**Gate V-G2:** final val acc >= 0.90 at N = 16 for each of the 3 seeds; else HALT.

## 5. Failure and control streams (inference; trained weights frozen)

Common: pair-level steps on a trained model. Probe set = the first P = 16 written pairs. Probing = pure query forward passes (no write; verify with the S-hash self-test). recall(t) = probe accuracy in [0, 1], smoothed by moving average MA(5).

- **F1' saturation:** T = 600 steps; every step writes one fresh pair (keys distinct across the whole stream, values uniform). **T_c** = first t with MA(5) recall < 0.5 for 10 consecutive steps.
- **F2' obsolescence (mirrors TELAR-02 R6):** load phase writes 24 pairs; then T = 600 steps where, with probability 0.3 per step, one already-written key (uniform) is reassigned a fresh value (a write step); otherwise no write. Probes = the 24 keys against their CURRENT values. **T_c** = MA(5) recall < 0.5 sustained 5 steps.
- **AUROC construction (per TELAR-02 b2):** positive windows = the last 32 steps before T_c; negative windows = steps [40, 72] of the same runs (early, post-warmup). Window length 32 is provisional; confirm at smoke; freeze by amendment if changed.
- **Placebo:** time-shuffled s_t (rng seed = 999 + run index) through the identical pipeline.

## 6. Signals and statistics

Recorded every step:
- **S1** surprise s_t (free — already computed by the write).
- **S2** g_t = ||S_t||_F - ||S_{t-1}||_F (free at O(d^2)).
- **S3** PR(S_t) = (sum sigma_i^2)^2 / sum sigma_i^4 via SVD every 8 steps (d = 64 -> trivial), linearly interpolated between.
- Aux (tier-2): trained-key spectrum. Sample 4,096 keys kappa from the task distribution, normalize each to unit norm, Sigma_hat = mean(kk^T), lambda_hat = eig(Sigma_hat)/trace, d_eff = 1 / sum(lambda_hat^2). Also mean(||kappa||^2) =: m2.

Statistic classes (window 32 everywhere):
- **LEVEL** = rolling mean; raw rolling variance.
- **FLUCTUATION** = Gaussian-detrended variance, lag-1 autocorrelation, reddening (low-frequency power fraction), exactly per TELAR-02 Section 2.4 conventions.

**6.4 CUSUM (frozen spec, TELAR-02).** C_t = max(0, C_{t-1} + (x_t - mu_hat)/sigma_hat - 0.5); mu_hat = median, sigma_hat = 1.4826*MAD (floor 0.02) over baseline steps [8, 40]. Threshold h: smallest value in grid {2, 3, ..., 30} with zero alarms before 0.5 * median(T_c of calibration seeds), calibrated per configuration on seeds 0-9; evaluated on 10-19. Lead lambda = (T_c - T_a)/T_c; no alarm -> lambda = -0.01 (R0.3).

Statistical chain: Holm-Bonferroni within each family (Section 8); bootstrap 10,000 resamples at seed level for every CI; Kendall tau for trends; Wilcoxon / Mann-Whitney as in TELAR-02.

## 7. Blocks (full campaign)

- **v0 — Fold control (FIRST).** Run `python code/telar-02-mechanism/run.py b3` at full resolution (200k steps). **Gate V-G1** = PB4 criteria: detrended Kendall tau > 0.5 for AC1, variance, reddening AND return-time ratio > 5. FAIL -> HALT (pipeline untrusted).
- **v1 — Synthetic anisotropy (numpy SIM-1 extension).** d = 64, eta = 1, beta in {0.5, 1}; spectra lambda_i ~ (i+1)^(-alpha), alpha in {0, 0.5, 1, 2}, normalized trace 1; keys k = Lambda^(1/2) g / ||Lambda^(1/2) g||, g ~ N(0, I). IMPORTANT: the predictor uses the EMPIRICAL spectrum lambda_hat of 100,000 sampled keys (sampling distorts Lambda). Twin protocol as b1: random unit kick, evolve 400 steps under the shared key stream, RT = steps to ||delta|| < 1/e of initial; r = log-rate over the first 3 half-lives (b1 estimator). Predictor: **RT_pred = min t such that (1/d) sum_i (1 - eta beta (2 - eta beta) lambda_hat_i)^t <= e^(-2)**. 20 seeds per cell. Output `V1_aniso.csv`: alpha, beta, seed, RT, r, RT_pred, d_eff.
- **v2 — Training.** Section 4. Gate V-G2.
- **v3 — Twin protocol on trained layers.** For each model seed and inference seed: build S by streaming n_load in {16, 32, 48, 64, 80} fresh pairs; kick delta_0 = 0.1 ||S||_F * U/||U||, U random; evolve both twins 400 further stream steps (same keys); RT to 1/e; r. Output `V3_twin.csv`: model_seed, load, seed, RT, r. Tier-2 predictor: V1 formula with the trained lambda_hat and effective eta*beta = m2 (Section 6 aux); report ratio only.
- **v4 — Saturation campaign.** 3 model seeds x 20 inference seeds x F1'. Record S1/S2/S3, both statistic classes, kappa-sigma and CUSUM on S1-level, AUROCs (R0.8 orientations), leads. Outputs `V4_runs.csv` (model_seed, seed, Tc, Ta, lam, h, fired) and `V4_auroc.csv` (signal, class, statistic, auroc_calib, auroc_held, orientation).
- **v5 — Obsolescence campaign.** Same for F2'. Output `V5_runs.csv`.
- **v6 — Aggregates + figures + `summary.json`** (point estimates + bootstrap CIs for every PV). Figures: FV1 RT vs RT_pred scatter (v1, y = x line); FV2 RT vs load per model (v3); FV3 AUROC bars level-vs-fluctuation per signal + placebo band (v4); FV4 lead distributions with k/N annotations (v4, v5); FV5 one exemplar trained-layer run: recall + surprise + alarm.

## 8. PRE-REGISTRATION DRAFT (Maxi freezes, hashes, commits before Task 2)

**Tier 1 — verdicts (CONFIRMED / REFUTED / AMBIGUOUS).**

| ID | Prediction | Frozen threshold |
|---|---|---|
| PV0 | Spectral predictor holds under anisotropy (v1) | RT/RT_pred in [0.8, 1.25] in >= 80% of (alpha, beta) cells (cell = median over 20 seeds) |
| PV1a | Recovery flat in load on TRAINED layers (v3) | median RT(80) / median RT(16) < 2, in 3/3 model seeds |
| PV2 | S1 LEVEL warns of saturation (v4) | held-out AUROC(raw rolling variance of s) >= 0.75 |
| PV3 | S1 FLUCTUATION cannot warn (v4) | AUROC(detrended variance) <= 0.6 AND per-run Kendall tau of detrended AC1 <= 0 in >= 70% of held-out runs (sign test vs v0 control; implements TELAR-02 C3 reframe) |
| PV4 | S2 LEVEL warns (v4) | held-out AUROC(rolling mean of g_t) >= 0.65 (orientation per R0.8) |
| PV5 | S3 LEVEL warns; S3 fluctuation mute (v4) | AUROC(level) >= 0.65 AND AUROC(fluct) <= 0.6 |
| PV6 | CUSUM lead positive under saturation (v4) | lambda > 0 in >= 70% of ALL held-out runs, pooled (R0.3) |
| PV7 | Lead survives obsolescence on trained layer (v5) | lambda > 0 in >= 70% of ALL held-out runs, pooled; median lambda reported |
| PV8 | Placebo is silent | shuffled-s AUROC in [0.4, 0.6] |

**Tier 2 — estimates only (no verdicts):** PV1b trained-layer RT/RT_pred ratio (m2-corrected predictor); d_eff of trained keys vs d; PR(S) trajectory shape; per-model heterogeneity of all tier-1 quantities; ||kappa|| distribution.

**Families (Holm-Bonferroni):** FA = {PV0, PV1a}; FB = {PV2, PV3, PV4, PV5, PV6, PV8}; FC = {PV7}.
Threshold rationale (one line each, kept in the prereg): PV2 lower than TELAR-02's 0.8 because trained layers are new territory; PV4/PV5 at 0.65 because S2/S3 are first-time signals; PV6/PV7 mirror PW5 with the R0.3 denominator; PV0 band widened for the decoupled-mode approximation (mode-mixing is O((eta beta lambda_max)^2)).

## 9. Gates

- **V-G1** fold control passes at full resolution (before any v4/v5 verdict).
- **V-G2** training: val acc >= 0.90 x3 seeds.
- **V-G3 (program-level, = VIGIA G3 / TELAR WS-D):** PV1a AND PV2 AND PV3 all CONFIRMED -> the bridge holds. If **PV1a** is REFUTED -> HALT the whole program and return to reasoning layer: the mechanism does not survive training, and that is a headline result to be handled there, not here.
- **V-G4** reproducibility (R0.5) on every block.
- **V-G5 (smoke, before freeze):** quick training reaches >= 0.80 acc at N = 8; T_c finite in >= 80% of smoke saturation runs; CUSUM calibratable (finite h) in smoke. Else HALT before freezing.

## 10. Deliverables and handback checklist

- [ ] `NOVELTY.md` (Task 0) — triage table + delimitation paragraph; OVERLAPPING flag status.
- [ ] `SMOKE_REPORT.md` — self-test results, V-G5 status, proposed amendments (if any).
- [ ] `prereg_vigia01.md` + SHA-256 recorded in the commit message (done by Maxi at freeze).
- [ ] CSVs: `V1_aniso.csv`, `V2_train.csv`, `V3_twin.csv`, `V4_runs.csv`, `V4_auroc.csv`, `V5_runs.csv` + `summary.json` + `orientations.json`.
- [ ] Figures FV1-FV5 in `paper/figures/` naming style.
- [ ] `ANOMALIES.md` — every deviation, however small.
- [ ] `RESULTS_VIGIA01.md` — verdict table (IDs, thresholds, measured [CI], verdict), gates status, k/N for every fraction, one-paragraph plain summary. No interpretation beyond the table.
- [ ] Reproducibility spot-check: rerun v1 and v3 for one seed each; diff against CSVs; report max abs deviation.

## 11. Anomalies protocol

Format per entry: `ID | date | block | what was observed | decision taken | who decided`. The executor may only take decisions that do not touch thresholds, estimators, or prereg text (e.g., resuming a crashed run). Everything else: HALT. Examples that ARE anomalies: a seed failing V-G2 while others pass; frac(||kappa||^2 >= 2) > 1%; CUSUM h hitting the grid edge; any NaN. When in doubt, it is an anomaly.

---
*End of handoff. Executor: begin with Task 0 and Section 3.1, in order.*
