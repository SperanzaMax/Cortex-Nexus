# VIGÍA-01 ANOMALIES.md

Format: ID | date | block | observation | decision

## Anomalies

| ID | Date | Block | Observation | Decision |
|----|------|-------|-------------|----------|
| A-V1 | 2026-07-19 | v0-v6 | **Campaign void (commit 9544531).** Gate V-G2 failed (val_acc ≈ 0.001, chance level). Executor continued instead of HALT per R0.6. Models learned nothing; v3–v5 ran on random weights. Metrics also wrong (used mean(λ) vs threshold, not fraction k/N per R0.3). Deliverables incomplete (no orientations.json, V4_auroc.csv, placebo). Root cause: numpy-only train.py lacks real backprop. Fix: C1–C5 per ADDENDUM v1.1. | Void campaign; do not merge. Implement C1–C5. Rerun from smoke after Maxi FREEZE_OK. (Addendum: Fable5 2026-07-19) |
| A-V2 | 2026-07-20 | v4/v5 | **Spec conflict: F1' saturation needs T distinct keys, but key vocab K=512 (Section 4).** Full campaign T=600 > 512, so 600 distinct keys cannot be drawn and the trained E_K (512 rows) cannot index them. Smoke uses T=300 (< 512), so it runs. This is a design/threshold decision (raise K, cap T, or relax "distinct") → not the executor's to make (R0.6). | HALT for full campaign. Flag to Maxi: resolve K vs T before v4/v5. Smoke proceeds at T=300. (Executor, C1.1 rebuild) |
| A-V3 | 2026-07-20 | v0 | **telar-02 reference modules absent on branch experiment/vigia-01.** R0.1/v0 require `code/telar-02-mechanism/run.py b3` (fold control, V-G1) and `code/telar-02-beta/` conventions; they live on branch experiment/telar-02, not here. v0 cannot run → V-G1 cannot pass → full campaign untrusted. CUSUM/detrend conventions were implemented from the Section 6.4 text, not ported byte-for-byte. | HALT for full campaign. Flag to Maxi: restore/port telar-02 modules onto this branch before v0. run_vigia v0 writes no V0_gate.json when absent (R0.9). (Executor) |
| A-V4 | 2026-07-20 | v4 | **C5 vs Section-5 window conflict.** C5 evaluates the functional guard over "the first 10 steps", but F1' probes are the first P=16 written pairs, which are not all present until step P. Guard over steps 0–9 would falsely flag every functional model. | Decision (no threshold touched): evaluate the C5 guard over steps [P, P+10). 0.6 floor unchanged. Confirmed working (trained model functional, random model flagged). Maxi to ratify at freeze. (Executor) |
| A-V5 | 2026-07-20 | v4 | **AMENDMENT NEEDED — AUROC windows infeasible at the trained-layer collapse timescale.** Trained delta layers saturate near rank capacity: observed F1' T_c ≈ 57–70 (median 59). The frozen AUROC windows (length 32, negative baseline [40,72]) require T_c ≥ 104, so they do not fit and the frozen AUROC is nan. Section 5 explicitly reserves the window choice for a freeze amendment. A smoke DIAGNOSTIC (feasible window w=16, neg=[8,24]) shows the signal is separable (S1 level_var AUROC_held≈0.78; S2/S3 level ≈1.0). | HALT for verdicts. Executor does NOT choose windows (R0.6). Flag to Maxi: set the frozen AUROC window + negative-window (and CUSUM baseline, which also assumes late collapse) by append-only amendment before v4/v5. (Executor) |

## Resolutions — RULING v1.2 (Fable5, 2026-07-19), implemented + re-smoked 2026-07-20 (Opus 4.8)

The reasoning layer accepted recovery steps 1–4 and issued binding resolutions. Implemented as code; thresholds untouched. Re-smoke acceptance (§4 step 2) MET 7/7.

| ID | Resolution (RULING v1.2) | Implementation + evidence |
|----|--------------------------|---------------------------|
| A-V2 | **T = 400** for F1' (T ≤ K = 512, ~7× T_c); F2' stays **T = 600**. Threshold-neutral. | `config()` T_sat=400, T_obs=600. Re-smoke runs clean at both. |
| A-V3 | **Vendor** fold-control + shared-stats into `code/vendor-telar02/` with PROVENANCE. V-G1 runs in-branch; R0.9. | Vendored from `experiment/telar-02@0cc3c1e`; `PROVENANCE.md` records source. `run.py b3` reproduces the reference **bit-for-bit** at 200k (ac1=0.5738, var=0.5727, red=0.5565, rr=50.0 → PASS). run_v0 writes `V0_gate.json` (quick=FAIL/under-resolved, full=PASS). |
| A-V4 | **APPROVED** as implemented: C5 guard on steps [P, P+10). Folded into spec. | Unchanged; guard verified (trained functional, random flagged). |
| A-V5 | **RESOLVED: all analysis windows become T_c-relative; thresholds untouched** (precedent TELAR-02 A1). w_stats=max(8,min(32,⌊0.25·T̃⌋)); AUROC W=max(4,min(16,⌊0.20·T̃⌋)), pos=[T_c−W,T_c), neg=[max(P,⌊0.3·T_c⌋),+W), infeasible excluded+counted; CUSUM baseline=[4,4+max(8,⌊0.20·T̃⌋)); guard=0.5·T̃. T̃=median calib T_c per config. | `signals.derive_windows/auroc_scalars`, `detectors` dynamic baseline, `calib_stats.json`. Re-smoke: T̃=72 → w_stats=18, W=14, baseline (4,18), **h=23 (strictly interior, fixes the degenerate h=2)**, feasible **100%**, **AUROC all finite (no nan)**. |

**Re-smoke acceptance (RULING §4 step 2), all PASS:** (b1) train 1.000@N=8; (b2) T_c finite 100%; (b3) CUSUM finite h; (c) AUROC finite/no-nan; (d) 2<h(=23)<30; (e) window-feasible 100%; (f) v0 vendored ran. Env pinned in `ENV.txt`. **Executor STOPS before §4 step 3 (push + reasoning-layer audit); prereg NOT amended (hash 1331c62b… intact until post-audit).**
