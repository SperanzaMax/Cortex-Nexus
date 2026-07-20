# PROVENANCE — vendored TELAR-02 fold-control + shared stats

Vendored to satisfy VIGÍA-01 RULING v1.2 §A-V3 (v0 fold control / Gate V-G1 must
run IN branch `experiment/vigia-01`; R0.9: no artifact, no gate).

- **Source repo:** Cortex-Nexus (this repository)
- **Source branch:** `experiment/telar-02`
- **Source commit:** `0cc3c1e7c6f374103c4ebf412cdf099f58622530`
  ("TELAR-02: full Paper 2 campaign R1-R6 (results + figures + WS-A' + obsolescence)")
- **Vendored:** 2026-07-20

## Files copied (verbatim, unmodified)

From `experiments/telar-02/shared/` → `code/vendor-telar02/shared/`:
- `sim_core.py`, `indicators.py`, `stats_utils.py`  (b3 closure)
- `fastsim.py`, `manifest.py`, `detector.py`        (rest of the shared set, for completeness)

From `experiments/telar-02/telar-02-mechanism/` → `code/vendor-telar02/telar-02-mechanism/`:
- `run.py`  (WS-B mechanism runner; `run.py b3` is the double-well positive control = Gate G1 = VIGÍA V-G1)

Reference kept for the reproducibility spot-check:
- `telar-02-mechanism/reference/b3_reference.json` = the archived b3 output at
  commit `0cc3c1e` (`experiments/telar-02/telar-02-mechanism/runs/b3.json`).

## Verification (2026-07-20, .venv-vigia)

`python code/vendor-telar02/telar-02-mechanism/run.py b3` at full resolution
(n=200k, win=2000) reproduces the reference **bit-for-bit**:
`ac1=0.5737538578615822, variance=0.5726969094829409, reddening=0.556504460322158,
return_ratio=50.00781372089389` → PB4 **PASS** (all detrended Kendall tau > 0.5 AND
return-time ratio > 5). Quick mode (`--quick`, n=40k) is under-resolved and does
NOT pass the tau threshold — this is expected; V-G1 is a full-resolution gate.

## Gate V-G1 (used by run_vigia.py run_v0)

PASS iff `ac1 > 0.5 AND variance > 0.5 AND reddening > 0.5 AND return_ratio > 5`.
run_v0 runs `run.py b3` (quick in smoke, full in the campaign), parses the emitted
`runs/b3.json`, and writes `results/vigia01/V0_gate.json`. No JSON → no gate.
