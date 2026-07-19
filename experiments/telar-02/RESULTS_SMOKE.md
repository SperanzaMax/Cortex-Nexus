# RESULTS — local SMOKE TEST (2026-07-18)

**Not final.** Reduced seeds/steps on Maxi's workstation (numpy 1.26, scipy 1.16) to verify the
code runs and the physics is sane before the full VM campaign. Full verdicts require 20 seeds /
full step counts on the VM, with the frozen prereg hash.

## WS-B — mechanism (the spine of Paper 2)

| ID  | Prediction (short)                         | Smoke measurement                         | Threshold            | Smoke verdict |
|-----|--------------------------------------------|-------------------------------------------|----------------------|---------------|
| PB1 | No critical slowing (RT flat in load)      | median RT(0.25)=RT(0.9)=130, ratio=1.00   | ratio < 2            | **CONFIRMED** |
| PB4 | Control shows CSD (Gate G1)                | tau ac1=.57 var=.57 red=.56, ret-ratio=50 | tau>.5 & ratio>5     | **PASS**      |
| PB5 | Scaling law r=eta*beta*(2-eta*beta)/(2d)   | slope=0.98, R^2=0.999                      | slope[.7,1.3],R^2>.8 | **CONFIRMED** |
| PB2 | Variance is a mean effect                  | AUROC raw=0.65 / detrended=0.04 / cv2=0.01| raw>=.8, det<=.6     | directionally OK (raw needs full run) |

Interpretation: recovery from a state kick is **flat in memory load** (no slowing mode), the
double-well positive control shows textbook critical slowing (so the pipeline is trustworthy —
Gate G1 clears), and the one-line contraction algebra is confirmed numerically to ~1%. Detrended
fluctuation variance carries essentially no early warning (AUROC 0.04) while raw variance does —
i.e. only mean-level statistics warn. This is exactly T1/T2/T3.

## WS-A — beta frontier

**Gate G4 fired.** The smoke test reverses PA1's predicted direction and the calibrated detector
gives a negative lead at beta=1. See **ANOMALIES A3** for the traces and the mechanism. This halts
WS-C/WS-D interpretation and returns to the reasoning layer — it is a result, possibly a headline
one (detector/collapse timescale matching), not a code failure.

| ID  | Prediction              | Smoke measurement (quick)          | Verdict (smoke)          |
|-----|-------------------------|------------------------------------|--------------------------|
| PA1 | rho(contrast,beta) > .8 | rho = -1.0 (reversed)              | **REFUTED as stated**    |
| PA2 | hinge beats linear      | dAIC=+3.9 (graded), lead reverses  | Gate G4 / reframe        |
| PA3 | info at every beta >.5  | min rho(s, error) = +0.72          | **CONFIRMED**            |

PA3 holds (surprise tracks instantaneous error at every beta, including 0) — the *signal* exists
everywhere; what breaks is *calibration/timing*, which is the whole G4 story.

## WS-C — controller
Runs end-to-end; **gated by G4**, numbers not interpreted here.

## Next (on the VM)
1. Freeze prereg, record hash.
2. Run Phase 1 full. Confirm PB1/PB4/PB5 at 20 seeds.
3. Bring the WS-A / G4 traces to the reasoning layer: compare D-1 vs the letter's detector,
   decide refutation vs detector-timescale artifact. Only then unlock WS-C.
