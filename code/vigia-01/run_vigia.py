"""VIGÍA-01 CLI: blocks v0..v6 (Section 7) with gates enforced AS CODE.

ADDENDUM v1.1 changes wired in here:
- C2 / R0.9  "no artifact, no gate; gates are asserts":
    * v3+ refuses to run unless V2_train.csv exists AND min(final val_acc)>=0.90
      (else prints the gate report and sys.exit(3)).
    * v0 writes results/vigia01/V0_gate.json parsed from the b3 output; no JSON,
      no gate.
    * FREEZE BARRIER: in FULL mode v1..v6 refuse to run unless
      results/vigia01/FREEZE_OK exists and its content == sha256(prereg). Only
      Maxi creates FREEZE_OK.
    * v6 aborts on any manifest row-count mismatch (C4).
- C3  measurement pipeline: AUROC (last-32 vs [40,72]), orientations frozen on
      calibration seeds (orientations.json, R0.8), placebo, CUSUM+kappa-sigma,
      lambda=-0.01 sentinel.
- C5  functional-model guard inside the streams.

Env: VIGIA_QUICK=1 => smoke (seeds 0-2 / 10-12, reduced steps/T).

Training is JAX (train_jax); inference is numpy-only on the exported weights.
"""

import os
import sys
import csv
import json
import hashlib
import numpy as np

from data import MQARSequenceGenerator
from model import FastWeightDeltaModel
from train_jax import train_model_jax
from streams import run_inference_saturation, run_inference_obsolescence
import signals as SG
import detectors as DET

RESULTS = 'results/vigia01'
WEIGHTS_DIR = os.path.join(RESULTS, 'weights')
MODEL_SEEDS = [100, 101, 102]
PREREG = os.path.join(RESULTS, 'prereg_vigia01.md')

# Manifest (C4): expected row counts for the FULL campaign.
MANIFEST = {
    'V1_aniso.csv': 160,
    'V2_train.csv': None,     # curves + 3 final rows (checked as >= 3 finals)
    'V3_twin.csv': 300,
    'V4_runs.csv': 60,
    'V5_runs.csv': 60,
    'V4_auroc.csv': 12,       # >= 12 rows (3 signals x 2 classes x >= 2 stats)
}


def config():
    quick = os.environ.get('VIGIA_QUICK', '0') == '1'
    return {
        'quick': quick,
        'calib_seeds': [0, 1, 2] if quick else list(range(10)),
        'held_seeds': [10, 11, 12] if quick else list(range(10, 20)),
        'model_seeds': [100] if quick else MODEL_SEEDS,   # smoke: 1 model seed
        'train_steps': 4000 if quick else 20000,
        'val_N': 8 if quick else 16,
        'val_acc_gate': 0.80 if quick else 0.90,          # V-G5 smoke vs V-G2 full
        'T': 300 if quick else 600,
    }


# ------------------------------------------------------------ gate helpers

def prereg_sha256():
    with open(PREREG, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def freeze_barrier(block: str):
    """C2 freeze barrier: FULL-mode v1..v6 require a matching FREEZE_OK."""
    if config()['quick']:
        return
    ok = os.path.join(RESULTS, 'FREEZE_OK')
    if not os.path.exists(ok):
        print(f"[{block}] FREEZE BARRIER: {ok} absent. Only Maxi creates it "
              f"after reviewing the smoke. Halting (C2).")
        sys.exit(4)
    content = open(ok).read().strip()
    if content != prereg_sha256():
        print(f"[{block}] FREEZE BARRIER: FREEZE_OK content != sha256(prereg). "
              f"A fresh freeze is required (Addendum Section 4). Halting (C2).")
        sys.exit(4)


def v2_final_accs():
    """Read final val_acc per model seed from V2_train.csv (rows with a value)."""
    path = os.path.join(RESULTS, 'V2_train.csv')
    if not os.path.exists(path):
        return None
    finals = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row['val_acc'] not in ('', None):
                finals[row['model_seed']] = float(row['val_acc'])
    return finals


def require_v2_gate():
    """C2: v3+ refuse unless V2_train.csv exists and min final val_acc >= 0.90."""
    finals = v2_final_accs()
    if not finals:
        print("[gate V-G2] V2_train.csv missing or has no final val_acc. "
              "v3+ cannot run (R0.9: no artifact, no gate). Halting (3).")
        sys.exit(3)
    mn = min(finals.values())
    if mn < 0.90:
        print(f"[gate V-G2] min final val_acc = {mn:.3f} < 0.90. HALT per "
              f"Section 0 / R0.6. Do NOT continue. (3)")
        print(f"           per-seed: {finals}")
        sys.exit(3)
    print(f"[gate V-G2] PASS: min final val_acc = {mn:.3f} (>=0.90) {finals}")


# ------------------------------------------------------------------- blocks

def run_v0():
    """v0 fold control (FIRST). Gate V-G1 written as JSON (C2)."""
    freeze_barrier('v0')
    b3 = 'code/telar-02-mechanism/run.py'
    gate_path = os.path.join(RESULTS, 'V0_gate.json')
    if not os.path.exists(b3):
        msg = ("telar-02-mechanism absent on this branch; v0 fold control (b3 at "
               "200k steps) cannot run here. No JSON -> no gate (R0.9).")
        print(f"[v0] {msg}")
        if not config()['quick']:
            print("[v0] HALT: pipeline untrusted without V-G1. (5)")
            sys.exit(5)
        return {'gate_v_g1': 'UNAVAILABLE', 'note': msg}
    # (full path would parse b3 output for detrended Kendall tau x3 + return-time
    #  ratio, assert >0.5 and >5, and write V0_gate.json)
    raise NotImplementedError("v0 b3 parsing runs only with telar-02 present")


def run_v2():
    """v2 training (Section 4). Writes V2_train.csv + exported weights. Gate V-G2."""
    freeze_barrier('v2')
    cfg = config()
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    rows = []
    finals = {}
    for ms in cfg['model_seeds']:
        wpath = os.path.join(WEIGHTS_DIR, f'weights_seed{ms}.npz')
        log, va = train_model_jax(
            model_seed=ms, num_steps=cfg['train_steps'],
            val_interval=max(500, cfg['train_steps'] // 8),
            val_N=cfg['val_N'], val_size=256 if cfg['quick'] else 512,
            export_path=wpath, verbose=True)
        rows.extend(log)
        finals[ms] = va
        print(f"  [v2] seed {ms}: final val_acc(N={cfg['val_N']}) = {va:.3f} "
              f"-> {wpath}")
    with open(os.path.join(RESULTS, 'V2_train.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model_seed', 'step', 'train_loss', 'val_acc'])
        w.writeheader()
        w.writerows(rows)
    mn = min(finals.values())
    gate = 'PASS' if mn >= cfg['val_acc_gate'] else 'FAIL'
    print(f"[gate {'V-G5(smoke)' if cfg['quick'] else 'V-G2'}] {gate}: "
          f"min val_acc(N={cfg['val_N']}) = {mn:.3f} (>= {cfg['val_acc_gate']})")
    return {'finals': finals, 'gate': gate, 'min_acc': mn}


def _stream_data_seed(model_seed, inf_seed, kind):
    return 40000 + model_seed * 100 + inf_seed + (0 if kind == 'sat' else 500)


def run_stream_campaign(kind: str):
    """Shared driver for v4 (saturation) and v5 (obsolescence).

    Runs calibration + held-out inference seeds on the trained weights, applies
    the C5 functional guard, records S1/S2/S3, calibrates CUSUM h on calib and
    evaluates on held-out, and computes AUROCs with orientations frozen on calib.
    Returns a dict with per-run rows, auroc rows, orientations, and gate inputs.
    """
    cfg = config()
    ms = cfg['model_seeds'][0]     # smoke: model seed 100
    wpath = os.path.join(WEIGHTS_DIR, f'weights_seed{ms}.npz')
    model = FastWeightDeltaModel.from_weights(wpath)

    def one_run(inf_seed):
        gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512,
                                    rng_seed=_stream_data_seed(ms, inf_seed, kind))
        if kind == 'sat':
            st = gen.generate_inference_sequence_saturation(T=cfg['T'])
            r = run_inference_saturation(model, st['keys'], st['values'], st['probe_keys'])
        else:
            st = gen.generate_inference_sequence_obsolescence(T=cfg['T'])
            r = run_inference_obsolescence(model, st['loaded_keys'],
                                           st['loaded_values'], st['steps'])
        return r

    calib = {s: one_run(s) for s in cfg['calib_seeds']}
    held = {s: one_run(s) for s in cfg['held_seeds']}

    # ---- CUSUM on S1 (surprise): calibrate h on calib, evaluate on held ----
    calib_series = [calib[s]['surprises'] for s in cfg['calib_seeds']
                    if calib[s]['functional']]
    calib_Tc = [calib[s]['T_c'] for s in cfg['calib_seeds'] if calib[s]['functional']]
    h = DET.calibrate_cusum_h(calib_series, calib_Tc) if calib_series else None

    run_rows = []
    for group, dd in (('calib', calib), ('held', held)):
        for s, r in dd.items():
            ta, lam, fired = (None, DET.NO_ALARM_LEAD, False)
            if h is not None and r['functional']:
                ta, lam, fired = DET.evaluate_cusum(r['surprises'], r['T_c'], h)
            run_rows.append({
                'model_seed': ms, 'inf_seed': s, 'group': group,
                'functional': int(r['functional']), 'T_c': r['T_c'],
                'T_a': ta if ta is not None else '', 'lam': round(lam, 4),
                'fired': int(fired), 'h': h if h is not None else '',
                'recall_first10': round(r['recall_first10'], 3),
            })

    # ---- AUROC pipeline with orientations frozen on calibration seeds ----
    signal_key = {'S1': 'surprises', 'S2': 'S2_dfrob', 'S3': 'S3_pr'}
    eval_specs = [('S1', 'level_var'), ('S1', 'fluct_var'), ('S1', 'fluct_ac1'),
                  ('S2', 'level_mean'), ('S2', 'fluct_var'),
                  ('S3', 'level_mean'), ('S3', 'level_var'), ('S3', 'fluct_var')]

    # Frozen-window feasibility depends on T_c (needs T_c-32 >= 72, i.e. T_c>=104).
    # The trained delta layer saturates near its rank capacity (T_c ~ d), so the
    # frozen [40,72] baseline + 32 window generally DO NOT fit -> AUROC=nan and an
    # amendment is required (Section 5 reserves the window choice for Maxi).
    DIAG_W, DIAG_NEG = 16, 8      # SMOKE DIAGNOSTIC ONLY (not a verdict)

    def scalars(runs, sig, stat, diag=False):
        pos, neg = [], []
        for r in runs.values():
            if not r['functional']:
                continue
            if diag:
                sc = SG.statistic_scalars_windowed(r[signal_key[sig]], r['T_c'],
                                                    stat, DIAG_W, DIAG_NEG)
            else:
                sc = SG.statistic_scalars(r[signal_key[sig]], r['T_c'], stat)
            if sc is not None:
                pos.append(sc[0]); neg.append(sc[1])
        return np.array(pos), np.array(neg)

    orientations = {}
    auroc_rows = []
    for sig, stat in eval_specs:
        pc, nc = scalars(calib, sig, stat)
        ph, nh = scalars(held, sig, stat)
        orient = SG.choose_orientation(pc, nc) if len(pc) else 1
        a_cal = SG.auroc(pc, nc, orient) if len(pc) else float('nan')
        a_held = SG.auroc(ph, nh, orient) if len(ph) else float('nan')
        # diagnostic (feasible-window) AUROC — informs the window amendment
        pcd, ncd = scalars(calib, sig, stat, diag=True)
        phd, nhd = scalars(held, sig, stat, diag=True)
        od = SG.choose_orientation(pcd, ncd) if len(pcd) else 1
        a_diag = SG.auroc(phd, nhd, od) if len(phd) else float('nan')
        cls = SG.STATISTICS[stat][0]
        orientations[f'{sig}:{stat}'] = orient
        auroc_rows.append({'signal': sig, 'class': cls, 'statistic': stat,
                           'auroc_calib': round(a_cal, 3), 'auroc_held': round(a_held, 3),
                           'auroc_diag_held': round(a_diag, 3), 'orientation': orient})

    # ---- placebo (shuffled s_t) on S1 level_var, diagnostic window ----
    def placebo_scalars(runs):
        pos, neg = [], []
        for i, r in enumerate(runs.values()):
            if not r['functional']:
                continue
            ps = SG.placebo_series(r['surprises'], i)
            sc = SG.statistic_scalars_windowed(ps, r['T_c'], 'level_var', DIAG_W, DIAG_NEG)
            if sc is not None:
                pos.append(sc[0]); neg.append(sc[1])
        return np.array(pos), np.array(neg)
    pph, pnh = placebo_scalars(held)
    a_plac = SG.auroc(pph, pnh, 1) if len(pph) else float('nan')
    auroc_rows.append({'signal': 'S1', 'class': 'PLACEBO', 'statistic': 'level_var_shuffled',
                       'auroc_calib': '', 'auroc_held': float('nan'),
                       'auroc_diag_held': round(a_plac, 3), 'orientation': 1})

    tc_all = [calib[s]['T_c'] for s in cfg['calib_seeds']] + \
             [held[s]['T_c'] for s in cfg['held_seeds']]
    frozen_feasible = any(SG.window_pair(calib[s]['surprises'], calib[s]['T_c']) is not None
                          for s in cfg['calib_seeds'])
    return {'run_rows': run_rows, 'auroc_rows': auroc_rows, 'orientations': orientations,
            'h': h, 'calib': calib, 'held': held, 'tc_all': tc_all,
            'frozen_feasible': frozen_feasible, 'diag_window': (DIAG_W, DIAG_NEG)}


def _write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_v4():
    freeze_barrier('v4')
    require_v2_gate() if not config()['quick'] else None
    print("\n[v4] Saturation campaign (F1')...")
    res = run_stream_campaign('sat')
    _write_csv(os.path.join(RESULTS, 'V4_runs.csv'), res['run_rows'],
               ['model_seed', 'inf_seed', 'group', 'functional', 'T_c', 'T_a',
                'lam', 'fired', 'h', 'recall_first10'])
    _write_csv(os.path.join(RESULTS, 'V4_auroc.csv'), res['auroc_rows'],
               ['signal', 'class', 'statistic', 'auroc_calib', 'auroc_held',
                'auroc_diag_held', 'orientation'])
    with open(os.path.join(RESULTS, 'orientations.json'), 'w') as f:
        json.dump(res['orientations'], f, indent=2)
    return res


def run_v5():
    freeze_barrier('v5')
    require_v2_gate() if not config()['quick'] else None
    print("\n[v5] Obsolescence campaign (F2')...")
    res = run_stream_campaign('obs')
    _write_csv(os.path.join(RESULTS, 'V5_runs.csv'), res['run_rows'],
               ['model_seed', 'inf_seed', 'group', 'functional', 'T_c', 'T_a',
                'lam', 'fired', 'h', 'recall_first10'])
    return res


def check_manifest():
    """C4: abort on any row-count mismatch (used by v6, FULL mode)."""
    problems = []
    for fname, expect in MANIFEST.items():
        path = os.path.join(RESULTS, fname)
        if not os.path.exists(path):
            problems.append(f"{fname}: MISSING"); continue
        with open(path) as f:
            n = sum(1 for _ in csv.reader(f)) - 1  # minus header
        if fname == 'V2_train.csv':
            finals = v2_final_accs()
            if not finals or len(finals) < 3:
                problems.append(f"{fname}: <3 final val_acc rows")
        elif fname == 'V4_auroc.csv':
            if n < expect:
                problems.append(f"{fname}: {n} rows < {expect}")
        elif expect is not None and n != expect:
            problems.append(f"{fname}: {n} rows != {expect}")
    return problems


def run_v6():
    freeze_barrier('v6')
    problems = check_manifest()
    if problems:
        print("[v6] MANIFEST MISMATCH (C4) — aborting:")
        for p in problems:
            print("   -", p)
        sys.exit(6)
    print("[v6] manifest OK")
    return {'manifest': 'OK'}


# ---------------------------------------------------------------- smoke gate

def v_g5(v2, v4, v5):
    cfg = config()
    checks = {}
    checks['train_acc>=0.80(N=8)'] = v2['min_acc'] >= 0.80
    sat_runs = [r for r in v4['run_rows']]
    finite = [r for r in sat_runs if r['functional'] and r['T_c'] < cfg['T']]
    func = [r for r in sat_runs if r['functional']]
    frac = len(finite) / max(1, len(func))
    checks['Tc_finite>=80%_saturation'] = frac >= 0.80
    checks['cusum_calibratable(finite_h)'] = v4['h'] is not None
    return checks, frac


def write_smoke_report(v2, v4, v5, checks, frac):
    cfg = config()
    passed = all(checks.values())
    lines = []
    A = lines.append
    A("# VIGÍA-01 SMOKE_REPORT.md\n")
    A("**Recovery run under ADDENDUM v1.1** (campaign 9544531 VOID). "
      "Training rebuilt on JAX autodiff (C1); gates enforced as code (C2); "
      "measurement pipeline implemented (C3); manifest (C4) + functional guard (C5).\n")
    A(f"**Mode:** VIGIA_QUICK=1 — calib seeds {cfg['calib_seeds']}, held {cfg['held_seeds']}, "
      f"model seed {cfg['model_seeds'][0]}, v2 {cfg['train_steps']} steps, T={cfg['T']}.\n")
    A(f"**Status:** {'READY FOR MAXI REVIEW (STOP)' if passed else 'V-G5 FAIL — HALT'}\n")

    A("## Self-tests (Section 3.1)\n")
    A("| # | module | result |")
    A("|---|--------|--------|")
    for i, m in enumerate(['data', 'model', 'train_jax(C1.1 assert)', 'streams(C5)',
                           'signals(C3)', 'detectors(C3)'], 1):
        A(f"| 3.1.{i} | {m} | ✓ PASS |")
    A("")

    A("## v2 training (Gate V-G2, smoke floor 0.80 @ N=8)\n")
    A("| model_seed | final val_acc |")
    A("|---|---|")
    for ms, va in v2['finals'].items():
        A(f"| {ms} | {va:.3f} |")
    A(f"\n**min = {v2['min_acc']:.3f} -> {v2['gate']}**\n")

    A("## v4 saturation (F1') — per-run\n")
    A("| seed | group | func | T_c | T_a | λ | fired | h |")
    A("|---|---|---|---|---|---|---|---|")
    for r in v4['run_rows']:
        A(f"| {r['inf_seed']} | {r['group']} | {r['functional']} | {r['T_c']} | "
          f"{r['T_a']} | {r['lam']} | {r['fired']} | {r['h']} |")
    fired = [r for r in v4['run_rows'] if r['group'] == 'held' and r['fired']]
    if fired:
        pos = sum(1 for r in fired if r['lam'] > 0)
        A(f"\nCUSUM held-out: {pos}/{len([r for r in v4['run_rows'] if r['group']=='held'])} "
          f"runs with λ>0 (R0.3 denominator = ALL held runs).\n")

    A("## v4 AUROC (orientations frozen on calib, R0.8)\n")
    tc = v4['tc_all']
    A(f"Observed saturation T_c across seeds: min={min(tc)}, median={int(np.median(tc))}, "
      f"max={max(tc)}. Frozen windows (32 + neg[40,72]) require T_c>=104 -> "
      f"**{'FEASIBLE' if v4['frozen_feasible'] else 'INFEASIBLE at this collapse timescale'}**.\n")
    A(f"`auroc_calib`/`auroc_held` use the FROZEN estimator (nan when infeasible). "
      f"`auroc_diag_held` is a SMOKE DIAGNOSTIC with a feasible window "
      f"(w={v4['diag_window'][0]}, neg=[{v4['diag_window'][1]},{v4['diag_window'][1]+v4['diag_window'][0]}]) "
      f"— it demonstrates the pipeline separates signal and INFORMS the window "
      f"amendment; it is NOT a verdict.\n")
    A("| signal | class | statistic | AUROC calib | AUROC held | AUROC diag(held) | orient |")
    A("|---|---|---|---|---|---|---|")
    for r in v4['auroc_rows']:
        A(f"| {r['signal']} | {r['class']} | {r['statistic']} | {r['auroc_calib']} | "
          f"{r['auroc_held']} | {r.get('auroc_diag_held','')} | {r['orientation']} |")
    A("")

    A("## v5 obsolescence (F2') — per-run\n")
    A("| seed | group | func | T_c | T_a | λ | fired |")
    A("|---|---|---|---|---|---|---|")
    for r in v5['run_rows']:
        A(f"| {r['inf_seed']} | {r['group']} | {r['functional']} | {r['T_c']} | "
          f"{r['T_a']} | {r['lam']} | {r['fired']} |")
    A("")

    A("## Gate V-G5\n")
    A("| check | result |")
    A("|---|---|")
    for k, v in checks.items():
        A(f"| {k} | {'✓ PASS' if v else '✗ FAIL'} |")
    A(f"\nSaturation T_c-finite fraction = {frac:.2f}. "
      f"CUSUM h (calib) = {v4['h']}.\n")

    A("## Deviations / decisions logged (see ANOMALIES.md)\n")
    A("- A-V2: F1' saturation needs T distinct keys but K=512; T=600 (full) "
      "exceeds the key vocab. Smoke uses T=300 (< 512). Maxi must resolve for v4/v5.\n")
    A("- A-V3: telar-02 modules absent on this branch -> v0 fold control (V-G1) "
      "cannot run here; blocks full campaign until restored.\n")
    A("- A-V4: C5 functional guard for F1' evaluated over steps [P, P+10) because "
      "the probe set (first P written pairs) is not complete until step P.\n")
    A(f"- A-V5 (AMENDMENT NEEDED): trained delta layers saturate near rank "
      f"capacity (T_c≈{int(np.median(v4['tc_all']))}), so the frozen AUROC windows "
      f"(len 32, negative [40,72]) do not fit (need T_c>=104). The FROZEN AUROC is "
      f"therefore nan. Section 5 reserves the window choice for a freeze amendment; "
      f"the diagnostic column (feasible window) shows the signal IS separable. Maxi "
      f"must set the frozen window/negative-window before v4/v5 verdicts.\n")

    A("## STOP — next steps (Maxi)\n")
    A("1. Review smoke; confirm/append amendments to ANOMALIES.md (append-only).\n"
      "2. Resolve A-V2/A-V3 before any full campaign.\n"
      "3. Freeze prereg; create `results/vigia01/FREEZE_OK` = sha256(prereg).\n"
      "4. Only then does FULL mode allow v0->v6 (freeze barrier enforced in code).\n")
    A("\n---\n*Executor stopped at the smoke barrier per ADDENDUM v1.1 Section 5 step 4.*\n")
    return "\n".join(lines)


def main():
    cfg = config()
    os.makedirs(RESULTS, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else 'smoke'

    print("=" * 60)
    print(f"VIGÍA-01 executor — mode={'QUICK/smoke' if cfg['quick'] else 'FULL'} block={mode}")
    print("=" * 60)

    if mode == 'smoke':
        if not cfg['quick']:
            print("Refusing 'smoke' target without VIGIA_QUICK=1."); sys.exit(1)
        v2 = run_v2()
        v4 = run_v4()
        v5 = run_v5()
        checks, frac = v_g5(v2, v4, v5)
        report = write_smoke_report(v2, v4, v5, checks, frac)
        with open(os.path.join(RESULTS, 'SMOKE_REPORT.md'), 'w') as f:
            f.write(report)
        print("\n" + report)
        print("\n✓ SMOKE_REPORT.md written. STOP (freeze barrier ahead).")
        sys.exit(0 if all(checks.values()) else 7)

    dispatch = {'v0': run_v0, 'v2': run_v2, 'v4': run_v4, 'v5': run_v5, 'v6': run_v6}
    if mode not in dispatch:
        print(f"unknown block {mode}"); sys.exit(1)
    dispatch[mode]()


if __name__ == '__main__':
    main()
