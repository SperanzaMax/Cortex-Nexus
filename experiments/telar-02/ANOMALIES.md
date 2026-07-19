# ANOMALIES & DEVIATIONS — TELAR-02

Deviations from the handoff spec, and things the executor could not resolve without the
reasoning layer. Recorded per Rules 0.1 and 6. **These are from the local SMOKE TEST
(reduced seeds/steps) run on 2026-07-18, not the full VM campaign.**

---

## A1 — EWS detrend method (WS-B2/B3)
**Deviation.** The handoff's B2 detrend is "subtract EWMA alpha=0.1". Applied to the
double-well control (B3), that EWMA is too fast (effective window ~10 steps): it removes
the long-range fluctuations that critical slowing produces, so the control FAILED PB4
(Kendall tau ~0.15). Switching to the standard EWS **Gaussian-kernel detrend**
(`gaussian_detrend`, bandwidth = analysis window) recovered the control: at full resolution
tau_ac1=0.57, tau_var=0.57, tau_red=0.56, return-ratio=50 -> **PB4 PASS, Gate G1 clears**.
The same Gaussian detrend keeps the memory's detrended variance low (AUROC ~0.04), so it
does not manufacture the memory result. **The letter/handoff convention (EWMA 0.1) should be
amended to Gaussian detrend, or PB2 re-run both ways for the record.**

## A2 — B2 dimensionality (WS-B2)
**Deviation.** SIM-1 collapse is fast: Tc ~ d (~67 for d=64), so with win=64 there is no
pre-collapse span for windowed EWS. To keep the handoff's win=64 we ran B2 at **d=256**
(Tc ~ 260), giving room for baseline and near-collapse windows. Alternative would be win<64
at d=64. Flag for the reasoning layer: fix win/d convention in the amendment.

## A3 — WS-A DIRECTION REVERSAL + Gate G4 (the big one)
**Result, not a bug.** In the smoke test the beta frontier came out **opposite** to the
handoff's PA1/PA2 hypothesis, and fired **Gate G4**. Traces (seed 10, threshold from D-1):

| beta | Tc   | collapse shape | detector D-1 (alpha=0.1, hold 5) | lead L = Tc - Ta |
|------|------|----------------|----------------------------------|------------------|
| 0.0  | 215  | slow drift     | fires early (Ta~60)              | **+155** (large) |
| 1.0  | 66   | sharp saturation | EWMA lags, fires Ta~99          | **-33** (misses) |

Mechanism: at beta=0 (Hebbian) surprise drifts up from step 1 with no restoring force, so a
fixed threshold trips early (large but arguably ill-calibrated lead — T1b said the baseline is
not flat). At beta=1 (delta) self-correction keeps surprise flat and collapse is sharp; the
only surprise rise is a brief bump at Tc that the sluggish EWMA(0.1)+5-hold detector crosses
AFTER Tc -> negative lead. So under D-1 as specified, **PA1 rho is negative and PA2's healthy
regime is at LOW beta, not high** — the reverse of the pre-registration.

**This is Gate G4 (calibration fails at beta=1).** Per the handoff, WS-C/WS-D are HALTED for
interpretation until resolved. **Do NOT retune the detector to rescue PA2 (post-hoc tuning is
forbidden).** The required next step is with the reasoning layer:
1. Compare D-1 against the **letter's actual detector** (Rule 0.1 — the letter wins). The
   published letter found variance transfers as early warning; its detector time-constants may
   differ from D-1's alpha=0.1/hold-5 and may be matched to sharp collapse.
2. Decide whether the finding is (a) a real refutation of "self-correction manufactures
   detectability", or (b) an artifact of a detector too slow for sharp saturation — itself a
   publishable result about detector/collapse timescale matching.

## A4 — WS-C is gated
WS-C code runs and is committed, but its numbers are **not to be interpreted** until G4 is
resolved (it assumes a working calibrated detector). Smoke output is noisy and expected to be.
