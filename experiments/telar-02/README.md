# TELAR-02 — executor package

Program: Cortex-Nexus / TELAR line. Follows the published letter
(Speranza 2026, Zenodo 10.5281/zenodo.21385806).

Tests whether fast-weight memory collapse is **capacity saturation, not a critical
transition** (WS-A/B, Paper 2) and whether acting on the surprise alarm buys performance
(WS-C/D, Paper 3). Everything below is numpy-only except WS-D (extends `experiments/telar-01`).

## Layout
```
shared/           sim_core.py  detector.py  indicators.py  stats_utils.py  manifest.py
telar-02-beta/        run.py        # WS-A  (beta frontier)
telar-02-mechanism/   run.py        # WS-B  (B1 recovery, B2 fluctuations, B3 control, B4 scaling)
telar-02-controller/  run.py        # WS-C  (closed-loop policies)  [gated by G4]
telar-02-layer/       README.md     # WS-D  (real DeltaNet/Titans layer — extends telar-01)
prereg_telar02.md   ANOMALIES.md   RESULTS_SMOKE.md   requirements.txt   run_all.py
```

## Setup (VM)
```bash
python3 -m pip install -r requirements.txt      # numpy, scipy, matplotlib
```

## FREEZE THE PRE-REGISTRATION FIRST (mandatory)
```bash
sha256sum prereg_telar02.md          # record this hash
git add prereg_telar02.md && git commit -m "TELAR-02: freeze pre-registration"
```

## Run order (Handoff Section 12)
```bash
# Phase 1 — WS-B control FIRST (Gate G1), then A and B
python telar-02-mechanism/run.py b3     # positive control — must PASS before trusting B1/B2
python telar-02-mechanism/run.py b1     # perturbation recovery  (PB1)
python telar-02-mechanism/run.py b2     # fluctuation decomposition (PB2/PB3)
python telar-02-mechanism/run.py b4     # scaling law (PB5)
python telar-02-beta/run.py             # WS-A beta frontier (PA1-PA3)  <-- watch for Gate G4

# Phase 2 — WS-C  (ONLY if Gate G4 did not fire)
python telar-02-controller/run.py

# everything at once:
python run_all.py
```
Add `--quick` to any runner for a reduced smoke test (fewer seeds/steps). **Quick mode is
NOT valid for verdicts** — B3 in particular needs full resolution (200k steps) to pass PB4.

## Status from the local smoke test (see RESULTS_SMOKE.md + ANOMALIES.md)
- **PB1 CONFIRMED**, **PB4 PASS (G1 clears)**, **PB5 CONFIRMED** — the saturation mechanism
  (Paper 2's spine) holds: recovery is flat in load, the closed-form rate r=eta*beta*(2-eta*beta)/(2d)
  fits with slope 0.98 / R^2 0.999, and the double-well control shows textbook CSD.
- **WS-A fires Gate G4** and reverses PA1's direction — a real finding for the reasoning layer,
  NOT to be patched by retuning the detector. See ANOMALIES A3.
- **WS-C is gated** by G4.

## Return package to the reasoning layer
The four `RESULTS.md` (one per WS), `ANOMALIES.md`, `EXPLORATORY.md` (if any), all figure PNGs,
all CSVs/JSONs under each `runs/`, and the frozen prereg + its hash.
