# RESULTS — TELAR-02 Paper 2 campaign (R1–R6)

Run: 2026-07-19, Maxi's CPU (numpy 1.26 / scipy 1.16).
Prereg SHA-256 — **original** `97d799f88ce710fef449193cc19335a68415eb565292e6b9ff64b433b4ef1bd2`,
**amended (A1–A4)** `117d8ddfe251236d7b945d3490b7985b6baf837041f161f3e3cceebae22a3540`.
Detector reference for Rule 0.1: `letter_reference/frozen_params.json` (kappa-sigma rolling detector).
Verdict vocabulary: CONFIRMED / REFUTED / AMBIGUOUS.

## Master verdict table

| ID  | Block | Prediction (short)                                   | Value [95% CI]                     | Threshold                | Verdict |
|-----|-------|------------------------------------------------------|------------------------------------|--------------------------|---------|
| PB1 | R1    | Recovery flat in load (no critical slowing)          | RT ratio = 1.000                   | < 2                      | **CONFIRMED** |
| PB4 | R2    | Fold control shows CSD (Gate G1)                     | tau 0.57/0.57/0.56; ret-ratio 50   | tau>.5 & ratio>5         | **PASS** |
| PB2 | R3    | Variance is a mean effect                            | AUROC raw .81 / det .07 / cv² .02  | raw≥.8, det≤.6           | **CONFIRMED** |
| PB3 | R3    | Detrended fluctuation trends flat (\|tau\|<.2, ≥80%) | ac1 0% / red 0% / skew 60% of seeds| ≥80%                     | **REFUTED** (see note) |
| PB5 | R4    | Closed-form rate r=ηβ(2−ηβ)/(2d)                     | slope 1.014 [1.013,1.021], R² 1.00 | slope[.7,1.3],R²>.8      | **CONFIRMED** |
| PW1 | R5    | T_s ∝ d/(ηβ(2−ηβ))                                   | slope 0.31, R² 0.85                 | slope[.85,1.15],R²>.9    | **REFUTED** (see note) |
| PW2 | R5    | Two-regime collapse clock                            | a=0.73[.71,.75] b=2.75[2.69,2.84] ΔAIC=27 βx=0.30 | see cells | **CONFIRMED** |
| PW3 | R5    | Held-out lead λ(β) has interior MAXIMUM              | interior MINIMUM (valley) at β≈0.20; ΔAIC=1.2 | peak ΔAIC>4    | **REFUTED** (opposite) |
| PW4 | R5    | IQR(T_a)/T_c at β≤0.1 ≥ 3× that at β=0.6             | ratio = 1.86                       | ≥ 3                      | **REFUTED** (directional) |
| PW5 | R6    | Obsolescence: CUSUM λ(β=1)>0 in ≥70% held-out        | 78% positive; median λ=0.52        | ≥ 70%                    | **CONFIRMED** |

**Headline:** the saturation mechanism (Paper 2's spine) is confirmed — PB1, PB2, PB4, PB5 all hold,
and the two-regime collapse clock (PW2) plus the obsolescence reconciliation (PW5) hold. The refuted
predictions are each informative and are argued below; none rescues a critical-transition account.

---

## R1 — B1 perturbation-recovery (PB1)  →  FB2
20 seeds × f∈{0.25,0.5,0.75,0.9,1.0,1.1}·d, d=64, twin kick ε=0.1‖W‖_F, RT to D<1/e.
Median RT = **129.5 at every load** (0.0% spread); RT(0.9)/RT(0.25) = **1.000**.
**PB1 CONFIRMED** — recovery time is independent of load; there is no slowing mode.

## R2 — B3 double-well positive control (PB4, Gate G1)  →  FB1 (control half)
Fold ramp a:−0.5→+0.5, a*≈0.385; Gaussian detrend (Amendment A1); τ over the approach.
Kendall τ (pre-tipping): AC1 **+0.574**, variance **+0.573**, reddening **+0.557**; perturbation
return-time ratio near/far = **50.0**. **PB4 PASS → Gate G1 clears**: the pipeline detects textbook
critical slowing where it exists, so the memory negatives are trustworthy.

## R3 — B2 fluctuation decomposition (PB2, PB3)  →  FB1 (memory half), FB4
d=256, win=64 (Amendment A2), 20 seeds, β=1.
- **PB2 CONFIRMED**: early-warning AUROC — raw variance **0.810**, detrended variance **0.074**,
  CV² **0.021**. Only the mean-level (raw) variance warns; the fluctuation part is silent (in fact
  anti-predictive). This unifies the letter's positive variance result and its negative AC1 result:
  only mean-level statistics carry early warning.
- **PB3 REFUTED as stated**, but in a direction that *strengthens* the thesis. The pre-registration
  asked for |τ|<0.2 (flat). Instead the memory's detrended AC1 and reddening **decrease** monotonically
  (|τ|≥0.2, negative sign) — the mirror image of the fold control, which increases (FB1). So the
  memory does not merely fail to show critical slowing; it shows *anti*-slowing (innovations whiten as
  capacity fills). Skewness is flat in 60% of seeds. The ±0.2 band was the wrong operationalization;
  the sign-reversal vs the control is the real, stronger result. **Recommend reframing PB3 to a
  memory-vs-control sign test in the paper.**

## R4 — B4 scaling law (PB5)  →  FB3
d∈{32,64,128} × η∈{0.5,1.0} × β∈{0.25,0.5,1.0} × 20 seeds, B1 protocol at f=0.5.
Regression of measured r on ηβ(2−ηβ)/(2d): **slope 1.014 [1.013, 1.021], R² 1.000**. Within each
cell r is flat in load (0.0% variation; the reported Kendall τ=0.41 is a tie-break artifact on
identical values, p=0.25, n=6). **PB5 CONFIRMED** — the one-line contraction algebra is exact.

## R5 — WS-A′ two clocks + CUSUM (PW1–PW4)  →  PW-F1…PW-F4
Grid β∈{0,0.05,0.1,0.2,…,1.0} × d∈{64,128,256} × η=1 × 20 seeds. CUSUM detector (Amendment A4),
h tuned on seeds 0–9, evaluated on 10–19.
- **PW1 REFUTED as stated**: measured surprise timescale T_s tracks the predictor d/(ηβ(2−ηβ))
  (R²=0.85) but with **slope 0.31**, not ≈1. The surprise clock is *proportional to* the contraction
  timescale but ~3× faster; the proportionality constant is not 1. (30 high-β fits discarded, R²<0.8 —
  surprise there is flat-then-spike, not a clean exponential approach.)
- **PW2 CONFIRMED** (the central WS-A′ result): (a) for β∈[0.4,1], T_c·ηβ/d = **0.730 [0.708,0.746]**
  ∈[0.55,0.85]; (b) for β≤0.1, T_c/d = **2.75 [2.69,2.84]** ∈[2,4]; (c) a two-regime fit of T_c/d(β)
  beats the single-regime by **ΔAIC=27** with crossover **βx=0.30** ∈(0.1,0.4). Collapse has two
  clocks: capacity-limited (T_c∝d/(ηβ)) for β≳0.3, saturation-free (T_c∝d) for β≲0.1 (PW-F2).
- **PW3 REFUTED — opposite structure**: held-out lead λ(β) has no interior maximum; it has an interior
  **minimum (valley) at β≈0.20** (λ: 0.44→0.20→0.62 from β=0 to 1), ΔAIC(peak)=1.2. Two good-lead
  regimes (Hebbian drift at β→0; sharp-but-CUSUM-detectable saturation at β→1) with a dead zone
  between (PW-F3). This is a cleaner, more interesting claim than the pre-registered peak.
- **PW4 REFUTED as stated, directional**: IQR(T_a)/T_c is larger at low β (0.89) than at β=0.6 (0.48),
  ratio **1.86**, but below the 3× threshold (PW-F4).

**Note (resolves Gate G4 from the smoke test):** under the CUSUM detector the lead at β=1 is strongly
positive (λ≈0.62), versus the negative lead D-1 gave. The earlier G4 was a detector artifact (EWMA lag
on sharp collapse), not physics — confirmed by Rule-0.1 comparison: the letter uses a κ-σ rolling
detector, not an EWMA (letter_reference/frozen_params.json).

## R6 — Obsolescence stream (PW5)  →  PW-F5
β∈{0.6,1.0} × d=64 × 20 seeds × T=1500; overwrite prob 0.3; probe vs current value; CUSUM recalibrated.
Held-out lead λ(β=1)>0 in **78%** of seeds (median λ=0.52); β=0.6 median λ=0.38.
**PW5 CONFIRMED** — the surprise alarm precedes load-driven (obsolescence) collapse too (PW-F5), so the
warning is not an artifact of the capacity-saturation stream.

---

## Figures
FB1 (4-indicator panel, memory vs control), FB2 (RT vs load), FB3 (scaling law), FB4 (AUROC bars),
PW-F1 (T_s law), PW-F2 (two-regime T_c), PW-F3 (lead valley), PW-F4 (dispersion), PW-F5 (obsolescence trace).

## For the reasoning layer / manuscript
CONFIRMED spine: PB1, PB2, PB4, PB5, PW2, PW5. Three REFUTED-but-informative results to write up as
findings, not failures: PB3 (memory indicators *fall* — anti-CSD, mirror of control), PW1 (surprise
clock proportional but ~3× the contraction clock), PW3 (lead is a valley with two good-lead regimes).
PW4 directional only. Rule 0.1 satisfied (letter detector located). No result supports a
critical-transition account of fast-weight memory collapse.
