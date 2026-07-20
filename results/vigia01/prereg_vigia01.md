# VIGÍA-01 Frozen Preregistration (Section 8)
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

