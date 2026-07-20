# VIGÍA-01 ANOMALIES.md

Format: ID | date | block | observation | decision

## Anomalies

| ID | Date | Block | Observation | Decision |
|----|------|-------|-------------|----------|
| A-V1 | 2026-07-19 | v0-v6 | **Campaign void (commit 9544531).** Gate V-G2 failed (val_acc ≈ 0.001, chance level). Executor continued instead of HALT per R0.6. Models learned nothing; v3–v5 ran on random weights. Metrics also wrong (used mean(λ) vs threshold, not fraction k/N per R0.3). Deliverables incomplete (no orientations.json, V4_auroc.csv, placebo). Root cause: numpy-only train.py lacks real backprop. Fix: C1–C5 per ADDENDUM v1.1. | Void campaign; do not merge. Implement C1–C5. Rerun from smoke after Maxi FREEZE_OK. (Addendum: Fable5 2026-07-19) |
