# TELAR-02 PRE-REGISTRATION (freeze before running the full campaign)

Copy this file verbatim, compute its SHA-256, commit, THEN run. Any later change is
an append-only Amendment (A1, A2, ...) with date and reason — never edit in place.

## Predictions (Handoff Section 11, thresholds frozen)

### WS-A — beta frontier
- **PA1**: Spearman rho(contrast C, beta) > 0.8
- **PA2**: hinge fit of held-out median lead L(beta) beats linear by dAIC > 4; report beta_c with 1000-resample bootstrap CI. If graded (dAIC <= 4) -> verdict "graded, not threshold" (Gate G3, continue).
- **PA3**: within-run Spearman(s_t, 1 - R(t)) > 0.5 at every beta, including 0.

### WS-B — mechanism
- **PB1**: median RT(f=0.9) / median RT(f=0.25) < 2 (no critical slowing).
- **PB2**: early-warning AUROC — raw variance >= 0.8; detrended variance and CV^2 <= 0.6.
- **PB3**: detrended s_t Kendall tau of AC1, skewness, reddening each within (-0.2, +0.2) in >= 80% of seeds.
- **PB4** (Gate G1): double-well control shows Kendall tau > 0.5 for AC1 and variance and reddening pre-tipping, AND perturbation return-time ratio (near-fold / far) > 5.
- **PB5**: regress measured per-step norm-recovery rate r on eta*beta*(2-eta*beta)/(2d): slope in [0.7, 1.3], R^2 > 0.8, and r flat in load (Kendall tau(r, f) in (-0.2, 0.2)).

### WS-C — controller (primary objective: Recency-AUC; secondary: Uniform-AUC)
- **PC1**: alarm-triggered DECAY and BANK each beat their period-matched twin (paired Wilcoxon, Holm-corrected p < 0.05).
- **PC2**: C-BANK improves Recency-AUC >= +20% vs BASE.
- **PC3**: C-DECAY improves Recency-AUC AND reduces Uniform-AUC vs BASE (both directions significant).

### WS-D — real layer
- **PD1**: Spearman(mean surprise, recall error) > 0.7 for DeltaNet and Titans.
- **PD2**: in >= 70% of N_eval=64 sequences the calibrated alarm fires before the first recall failure, with FPR <= 10% on N_eval=32.
- **PD3**: at equal overload, Titans' surprise grows more slowly than DeltaNet's (per-seed sign test, directional).

## Analysis plan
Handoff Section 7 verbatim: nonparametric tests only (Wilcoxon paired, Mann-Whitney unpaired,
Kendall tau trends, Spearman correlations); Holm-Bonferroni within each family (PA*, PB*, PC*, PD*);
effect size + 95% bootstrap CI (10,000 seed-level resamples) for every test; 20 seeds (WS-A/B/C)
or 3 per architecture (WS-D) as the unit of analysis. Verdicts: CONFIRMED / REFUTED / AMBIGUOUS only.
No post-hoc tuning; exploratory analyses live in EXPLORATORY.md.

## Gates (Handoff Section 8)
- G1: PB4 fails -> HALT WS-B interpretation, debug indicators against the control, rerun.
- G2: PB1 or PB5 REFUTED -> HALT after WS-A/B, return to reasoning layer (theory is wrong/incomplete).
- G3: PA2 "graded, not threshold" -> CONTINUE, reframe as graded frontier.
- G4: WS-A calibration fails even at beta=1 (median L <= 0 or FPR > 30%) -> HALT before WS-C/WS-D;
      check divergence between D-1 and the letter's detector first; return to reasoning layer with traces.
- G5: PD2 fails -> CONTINUE, document the failure mode.
- G6: any run irreproducible from its manifest -> HALT that workstream, find the RNG/BLAS leak.

## Amendments
(none yet)

---

# AMENDMENTS (append-only)

## A1 — 2026-07-19 — Detrend method
The EWS detrend is a **Gaussian kernel** with bandwidth = analysis window. **Never EWMA.**
Reason: EWMA alpha=0.1 (letter convention) removes the long-range fluctuations that critical
slowing produces, so the double-well control failed PB4 (tau~0.15). Gaussian detrend recovers the
control (PB4 PASS) without manufacturing the memory result. Applies to WS-B2/B3.

## A2 — 2026-07-19 — B2 canonical config
WS-B2 runs at **d=256, window=64** (Tc~d leaves no pre-collapse span at d=64/win=64). Robustness
appendix keeps d=64, win=16.

## A3 — 2026-07-19 — WS-A direction reversal, Gate G4
Under detector D-1 (EWMA alpha=0.1, hold 5) the beta frontier reverses PA1's predicted direction and
fires Gate G4: at beta=0 (slow drift, Tc~215) the fixed threshold trips early (large lead); at beta=1
(sharp saturation, Tc~66) the sluggish EWMA crosses AFTER Tc (negative lead). This is a result about
detector/collapse timescale matching, not a code bug. **D-1's smoke verdicts are frozen and not
reinterpreted.** WS-A is reframed as WS-A' (Amendment A4). Rule 0.1: the letter's detector is a
kappa-sigma rolling-window detector (letter_reference/frozen_params.json: e.g. var wf=1/3 kappa=3 L=5),
NOT an EWMA — divergence from D-1 noted.

## A4 — 2026-07-19 — WS-A' ("two clocks") + CUSUM, and R6 obsolescence stream
New pre-registered predictions PW1-PW5 (VM_RUN_SPEC R5/R6), thresholds frozen:
- PW1: T_s vs d/(eta*beta*(2-eta*beta)): slope in [0.85,1.15], R^2>0.9.
- PW2: (a) beta in [0.4,1]: Tc*eta*beta/d in [0.55,0.85] after subtracting probe-mean; (b) beta<=0.1:
  Tc/d in [2,4]; (c) two-regime fit beats single by dAIC>4, crossover beta_x in (0.1,0.4).
- PW3: held-out lead lambda(beta) has an INTERIOR MAXIMUM (peak fit beats both monotone by dAIC>4);
  report beta* with bootstrap CI.
- PW4: IQR(T_a)/Tc at beta<=0.1 is >= 3x that at beta=0.6.
- PW5: on the OBSOLESCENCE stream (prob 0.3 overwrite an existing key with a fresh value, else new
  pair; probe M=24 uniform keys vs their current value; collapse = MA<0.5 for 5 steps), the CUSUM
  lead lambda(beta=1) > 0 in >= 70% of held-out seeds.
Detector for WS-A'/R6 ONLY: CUSUM C_t = max(0, C_{t-1} + (s_t-mu)/sigma - 0.5), mu=median, sigma=
1.4826*MAD (floor 0.02); baseline steps 3..ceil(0.25*T_s_pred) clipped to [8, 0.1*Tc_pred];
T_s_pred=d/(eta*beta*(2-eta*beta)), Tc_pred=min(0.69d/(eta*beta), 3d/eta); threshold h tuned once per
(beta,d) on seeds 0-9 (min h with zero alarms before 0.5*Tc_pred), frozen, evaluated on seeds 10-19.
