# VIGÍA-01 SMOKE_REPORT.md

**Recovery run under ADDENDUM v1.1** (campaign 9544531 VOID). Training rebuilt on JAX autodiff (C1); gates enforced as code (C2); measurement pipeline implemented (C3); manifest (C4) + functional guard (C5).

**Mode:** VIGIA_QUICK=1 — calib seeds [0, 1, 2], held [10, 11, 12], model seed 100, v2 4000 steps, T=300.

**Status:** READY FOR MAXI REVIEW (STOP)

## Self-tests (Section 3.1)

| # | module | result |
|---|--------|--------|
| 3.1.1 | data | ✓ PASS |
| 3.1.2 | model | ✓ PASS |
| 3.1.3 | train_jax(C1.1 assert) | ✓ PASS |
| 3.1.4 | streams(C5) | ✓ PASS |
| 3.1.5 | signals(C3) | ✓ PASS |
| 3.1.6 | detectors(C3) | ✓ PASS |

## v2 training (Gate V-G2, smoke floor 0.80 @ N=8)

| model_seed | final val_acc |
|---|---|
| 100 | 1.000 |

**min = 1.000 -> PASS**

## v4 saturation (F1') — per-run

| seed | group | func | T_c | T_a | λ | fired | h |
|---|---|---|---|---|---|---|---|
| 0 | calib | 1 | 70 | 37 | 0.4714 | 1 | 2 |
| 1 | calib | 1 | 57 | 33 | 0.4211 | 1 | 2 |
| 2 | calib | 1 | 66 | 38 | 0.4242 | 1 | 2 |
| 10 | held | 1 | 58 | 39 | 0.3276 | 1 | 2 |
| 11 | held | 1 | 60 | 64 | -0.0667 | 1 | 2 |
| 12 | held | 1 | 57 | 29 | 0.4912 | 1 | 2 |

CUSUM held-out: 2/3 runs with λ>0 (R0.3 denominator = ALL held runs).

## v4 AUROC (orientations frozen on calib, R0.8)

Observed saturation T_c across seeds: min=57, median=59, max=70. Frozen windows (32 + neg[40,72]) require T_c>=104 -> **INFEASIBLE at this collapse timescale**.

`auroc_calib`/`auroc_held` use the FROZEN estimator (nan when infeasible). `auroc_diag_held` is a SMOKE DIAGNOSTIC with a feasible window (w=16, neg=[8,24]) — it demonstrates the pipeline separates signal and INFORMS the window amendment; it is NOT a verdict.

| signal | class | statistic | AUROC calib | AUROC held | AUROC diag(held) | orient |
|---|---|---|---|---|---|---|
| S1 | LEVEL | level_var | nan | nan | 0.778 | 1 |
| S1 | FLUCTUATION | fluct_var | nan | nan | 0.778 | 1 |
| S1 | FLUCTUATION | fluct_ac1 | nan | nan | 0.667 | 1 |
| S2 | LEVEL | level_mean | nan | nan | 1.0 | 1 |
| S2 | FLUCTUATION | fluct_var | nan | nan | 1.0 | 1 |
| S3 | LEVEL | level_mean | nan | nan | 1.0 | 1 |
| S3 | LEVEL | level_var | nan | nan | 1.0 | 1 |
| S3 | FLUCTUATION | fluct_var | nan | nan | 1.0 | 1 |
| S1 | PLACEBO | level_var_shuffled |  | nan | 0.778 | 1 |

## v5 obsolescence (F2') — per-run

| seed | group | func | T_c | T_a | λ | fired |
|---|---|---|---|---|---|---|
| 0 | calib | 1 | 300 |  | -0.01 | 0 |
| 1 | calib | 1 | 300 |  | -0.01 | 0 |
| 2 | calib | 1 | 300 |  | -0.01 | 0 |
| 10 | held | 1 | 300 |  | -0.01 | 0 |
| 11 | held | 1 | 300 |  | -0.01 | 0 |
| 12 | held | 1 | 300 |  | -0.01 | 0 |

## Gate V-G5

| check | result |
|---|---|
| train_acc>=0.80(N=8) | ✓ PASS |
| Tc_finite>=80%_saturation | ✓ PASS |
| cusum_calibratable(finite_h) | ✓ PASS |

Saturation T_c-finite fraction = 1.00. CUSUM h (calib) = 2.

## Deviations / decisions logged (see ANOMALIES.md)

- A-V2: F1' saturation needs T distinct keys but K=512; T=600 (full) exceeds the key vocab. Smoke uses T=300 (< 512). Maxi must resolve for v4/v5.

- A-V3: telar-02 modules absent on this branch -> v0 fold control (V-G1) cannot run here; blocks full campaign until restored.

- A-V4: C5 functional guard for F1' evaluated over steps [P, P+10) because the probe set (first P written pairs) is not complete until step P.

- A-V5 (AMENDMENT NEEDED): trained delta layers saturate near rank capacity (T_c≈59), so the frozen AUROC windows (len 32, negative [40,72]) do not fit (need T_c>=104). The FROZEN AUROC is therefore nan. Section 5 reserves the window choice for a freeze amendment; the diagnostic column (feasible window) shows the signal IS separable. Maxi must set the frozen window/negative-window before v4/v5 verdicts.

## STOP — next steps (Maxi)

1. Review smoke; confirm/append amendments to ANOMALIES.md (append-only).
2. Resolve A-V2/A-V3 before any full campaign.
3. Freeze prereg; create `results/vigia01/FREEZE_OK` = sha256(prereg).
4. Only then does FULL mode allow v0->v6 (freeze barrier enforced in code).


---
*Executor stopped at the smoke barrier per ADDENDUM v1.1 Section 5 step 4.*
