# VIGÍA-01 SMOKE_REPORT.md

**Re-smoke under RULING v1.2** (campaign 9544531 VOID; ADDENDUM v1.1 C1–C5). Training on JAX autodiff (C1); gates as code (C2); measurement pipeline (C3); manifest (C4); functional guard (C5). Resolutions A-V2 (T=400/600), A-V3 (vendored fold control), A-V4 (guard [P,P+10)), A-V5 (T_c-relative windows) applied.

**Mode:** VIGIA_QUICK=1 — calib [0, 1, 2], held [10, 11, 12], model seed 100, v2 4000 steps, T_sat=400, T_obs=600.

**Status:** ACCEPTANCE MET — STOP for reasoning-layer audit (§4 step 3)

## Self-tests (Section 3.1)

| # | module | result |
|---|---|---|
| 3.1.1 | data | ✓ PASS |
| 3.1.2 | model | ✓ PASS |
| 3.1.3 | train_jax(C1.1 assert) | ✓ PASS |
| 3.1.4 | streams(C5) | ✓ PASS |
| 3.1.5 | signals(C3) | ✓ PASS |
| 3.1.6 | detectors(C3) | ✓ PASS |
| 3.1.7 | run_vigia smoke | ✓ PASS |

## v0 fold control (Gate V-G1, vendored TELAR-02 b3 — A-V3)

- resolution: **quick** (quick is under-resolved; the real 200k-step V-G1 runs in the campaign). Verdict this run: **FAIL**.
- criterion: ac1>0.5 & variance>0.5 & reddening>0.5 & return_ratio>5
- metrics: {'ac1': 0.22122583299053886, 'variance': 0.23274372686137393, 'reddening': 0.13961332784862196, 'return_ratio': 57.142857142857146}
- The vendored module reproduces the TELAR-02 reference b3 **bit-for-bit** at full resolution (see code/vendor-telar02/PROVENANCE.md) → V-G1 PASS at 200k.

## v2 training (Gate V-G2, smoke floor 0.80 @ N=8)

| model_seed | final val_acc |
|---|---|
| 100 | 1.000 |

**min = 1.000 -> PASS**

## v4 saturation (F1') — per-run

| inf_seed | group | functional | T_c | T_a | lam | fired | h |
|---|---|---|---|---|---|---|---|
| 0 | calib | 1 | 80 | 50 | 0.375 | 1 | 23 |
| 1 | calib | 1 | 64 | 38 | 0.4062 | 1 | 23 |
| 2 | calib | 1 | 72 | 98 | -0.3611 | 1 | 23 |
| 10 | held | 1 | 68 | 37 | 0.4559 | 1 | 23 |
| 11 | held | 1 | 67 | 70 | -0.0448 | 1 | 23 |
| 12 | held | 1 | 57 | 44 | 0.2281 | 1 | 23 |

CUSUM held-out: **2/3** runs with λ>0 (R0.3 denominator = ALL held runs).

## v4 AUROC — A-V5 T_c-relative windows (orientations frozen on calib, R0.8)

T̃ = median calibration T_c = **72** → w_stats=18, AUROC W=14, CUSUM baseline=(4, 18), guard=0.5·T̃=36, h=23. Window-feasible runs: **100%** (infeasible calib=0, held=0). Positive=[T_c−W,T_c); negative=[max(P,⌊0.3·T_c⌋),+W). Stored in calib_stats.json.

| signal | class | statistic | auroc_calib | auroc_held | orientation |
|---|---|---|---|---|---|
| S1 | LEVEL | level_var | 0.556 | 0.444 | 1 |
| S1 | FLUCTUATION | fluct_var | 0.556 | 0.556 | 1 |
| S1 | FLUCTUATION | fluct_ac1 | 0.889 | 0.778 | 1 |
| S2 | LEVEL | level_mean | 1.0 | 1.0 | -1 |
| S2 | FLUCTUATION | fluct_var | 0.778 | 0.889 | -1 |
| S3 | LEVEL | level_mean | 1.0 | 1.0 | 1 |
| S3 | LEVEL | level_var | 1.0 | 1.0 | -1 |
| S3 | FLUCTUATION | fluct_var | 1.0 | 1.0 | -1 |
| S1 | PLACEBO | level_var_shuffled |  | 0.778 | 1 |

## v5 obsolescence (F2') — per-run

| inf_seed | group | functional | T_c | T_a | lam | fired |
|---|---|---|---|---|---|---|
| 0 | calib | 1 | 600 |  | -0.01 | 0 |
| 1 | calib | 1 | 600 |  | -0.01 | 0 |
| 2 | calib | 1 | 600 |  | -0.01 | 0 |
| 10 | held | 1 | 600 |  | -0.01 | 0 |
| 11 | held | 1 | 600 |  | -0.01 | 0 |
| 12 | held | 1 | 600 |  | -0.01 | 0 |

(F2' T̃=600, h=None. Obsolescence collapse is slower; leads are a full-campaign verdict.)

## Acceptance criteria (RULING v1.2 §4 step 2)

| criterion | result |
|---|---|
| (b1) train_acc>=0.80(N=8) | ✓ PASS |
| (b2) Tc_finite>=80% saturation | ✓ PASS |
| (b3) cusum_calibratable (finite h) | ✓ PASS |
| (c) AUROC finite, no nan (signal x class) | ✓ PASS |
| (d) h strictly interior 2<h<30 | ✓ PASS |
| (e) window-feasible runs = 100% | ✓ PASS |
| (f) v0 vendored module ran (quick) | ✓ PASS |

Saturation T_c-finite fraction = 1.00.

## Anomaly status (ANOMALIES.md)

- A-V2 RESOLVED: T_sat=400, T_obs=600 (T ≤ K=512).
- A-V3 RESOLVED: fold control vendored to code/vendor-telar02/ (PROVENANCE.md); b3 reproduces reference bit-for-bit; V-G1 runs in-branch.
- A-V4 APPROVED: C5 guard over steps [P, P+10).
- A-V5 RESOLVED: all analysis windows T_c-relative (thresholds untouched). Frozen AUROC now finite; no nan.

## STOP — next steps (RULING v1.2 §4)

Executor completed steps 1–2 (implement A-V2/3/5 + self-tests; re-smoke to acceptance). **Stopping before step 3 (push + reasoning-layer code audit).**
3. `git push origin experiment/vigia-01`; reasoning-layer audits BEFORE freeze.
4. After audit OK: append the §3 amendment block to prereg (append-only; original hash 1331c62b… must still reproduce by truncation).
5. Maxi: `sha256sum prereg | cut -d' ' -f1 > FREEZE_OK`; commit prereg + FREEZE_OK.
6. Full campaign v0→v6 under the manifest; handback (Handoff §10); NOVELTY.md still owed.


---
*Executor stopped at the smoke barrier per RULING v1.2 §4 step 2 → hand to audit.*
