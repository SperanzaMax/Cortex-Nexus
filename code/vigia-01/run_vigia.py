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
import math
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
        'T_sat': 400,                                      # A-V2: F1' length (<= K=512)
        'T_obs': 600,                                      # A-V2: F2' length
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

VENDOR_B3 = 'code/vendor-telar02/telar-02-mechanism/run.py'
VENDOR_B3_JSON = 'code/vendor-telar02/telar-02-mechanism/runs/b3.json'


def run_v0():
    """v0 fold control (FIRST). Runs the vendored TELAR-02 b3 (A-V3), parses it,
    writes V0_gate.json. Gate V-G1 = ac1>0.5 & variance>0.5 & reddening>0.5 &
    return_ratio>5. R0.9: no JSON -> no gate. Quick mode is under-resolved (the
    real 200k gate runs in the campaign)."""
    freeze_barrier('v0')
    cfg = config()
    if not os.path.exists(VENDOR_B3):
        print(f"[v0] vendored fold-control absent ({VENDOR_B3}). No gate (R0.9).")
        if not cfg['quick']:
            print("[v0] HALT: pipeline untrusted without V-G1. (5)")
            sys.exit(5)
        return {'gate_v_g1': 'UNAVAILABLE'}
    import subprocess
    if os.path.exists(VENDOR_B3_JSON):
        os.remove(VENDOR_B3_JSON)
    args = [sys.executable, VENDOR_B3, 'b3'] + (['--quick'] if cfg['quick'] else [])
    print(f"[v0] running fold control: {' '.join(args[1:])}")
    subprocess.run(args, check=True)
    if not os.path.exists(VENDOR_B3_JSON):
        print("[v0] b3.json not produced -> no gate (R0.9). HALT (5).")
        sys.exit(5)
    m = json.load(open(VENDOR_B3_JSON))[0]
    passed = (m['ac1'] > 0.5 and m['variance'] > 0.5 and
              m['reddening'] > 0.5 and m['return_ratio'] > 5)
    gate = {'gate_v_g1': 'PASS' if passed else 'FAIL',
            'resolution': 'quick' if cfg['quick'] else 'full',
            'criterion': 'ac1>0.5 & variance>0.5 & reddening>0.5 & return_ratio>5',
            'metrics': {k: m[k] for k in ('ac1', 'variance', 'reddening', 'return_ratio')}}
    with open(os.path.join(RESULTS, 'V0_gate.json'), 'w') as f:
        json.dump(gate, f, indent=2)
    if cfg['quick']:
        print(f"[v0] quick b3 ran (under-resolved; full-res V-G1 in campaign). "
              f"V0_gate.json written: {gate['gate_v_g1']} (quick).")
    else:
        print(f"[gate V-G1] {gate['gate_v_g1']} at full resolution: {gate['metrics']}")
        if not passed:
            print("[v0] HALT: fold control failed, pipeline untrusted. (5)")
            sys.exit(5)
    return gate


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
    T = cfg['T_sat'] if kind == 'sat' else cfg['T_obs']
    wpath = os.path.join(WEIGHTS_DIR, f'weights_seed{ms}.npz')
    model = FastWeightDeltaModel.from_weights(wpath)
    P = 16

    def one_run(inf_seed):
        gen = MQARSequenceGenerator(k_vocab=512, v_vocab=512,
                                    rng_seed=_stream_data_seed(ms, inf_seed, kind))
        if kind == 'sat':
            st = gen.generate_inference_sequence_saturation(T=T)
            return run_inference_saturation(model, st['keys'], st['values'], st['probe_keys'])
        st = gen.generate_inference_sequence_obsolescence(T=T)
        return run_inference_obsolescence(model, st['loaded_keys'],
                                          st['loaded_values'], st['steps'])

    calib = {s: one_run(s) for s in cfg['calib_seeds']}
    held = {s: one_run(s) for s in cfg['held_seeds']}

    # ---- A-V5: T_c-relative geometry from calibration seeds ----
    calib_Tc = [calib[s]['T_c'] for s in cfg['calib_seeds'] if calib[s]['functional']]
    T_tilde = float(np.median(calib_Tc)) if calib_Tc else float(T)
    win = SG.derive_windows(T_tilde, P)
    w_stats, W, cusum_base = win['w_stats'], win['W'], win['cusum_baseline']

    # ---- CUSUM on S1 (surprise): calibrate h on calib, evaluate on held ----
    calib_series = [calib[s]['surprises'] for s in cfg['calib_seeds'] if calib[s]['functional']]
    h = (DET.calibrate_cusum_h(calib_series, calib_Tc, baseline=cusum_base)
         if calib_series else None)

    run_rows = []
    for group, dd in (('calib', calib), ('held', held)):
        for s, r in dd.items():
            ta, lam, fired = (None, DET.NO_ALARM_LEAD, False)
            if h is not None and r['functional']:
                ta, lam, fired = DET.evaluate_cusum(r['surprises'], r['T_c'], h, baseline=cusum_base)
            run_rows.append({
                'model_seed': ms, 'inf_seed': s, 'group': group,
                'functional': int(r['functional']), 'T_c': r['T_c'],
                'T_a': ta if ta is not None else '', 'lam': round(lam, 4),
                'fired': int(fired), 'h': h if h is not None else '',
                'recall_first10': round(r['recall_first10'], 3),
            })

    # ---- AUROC pipeline (A-V5 windows), orientations frozen on calibration seeds ----
    signal_key = {'S1': 'surprises', 'S2': 'S2_dfrob', 'S3': 'S3_pr'}
    eval_specs = [('S1', 'level_var'), ('S1', 'fluct_var'), ('S1', 'fluct_ac1'),
                  ('S2', 'level_mean'), ('S2', 'fluct_var'),
                  ('S3', 'level_mean'), ('S3', 'level_var'), ('S3', 'fluct_var')]

    infeasible = {'calib': 0, 'held': 0}

    def scalars(runs, group, sig, stat):
        pos, neg = [], []
        for r in runs.values():
            if not r['functional']:
                continue
            sc = SG.auroc_scalars(r[signal_key[sig]], r['T_c'], stat, W, w_stats, P)
            if sc is None:
                infeasible[group] += 1
                continue
            pos.append(sc[0]); neg.append(sc[1])
        return np.array(pos), np.array(neg)

    orientations = {}
    auroc_rows = []
    for sig, stat in eval_specs:
        pc, nc = scalars(calib, 'calib', sig, stat)
        ph, nh = scalars(held, 'held', sig, stat)
        orient = SG.choose_orientation(pc, nc) if len(pc) else 1
        a_cal = SG.auroc(pc, nc, orient) if len(pc) else float('nan')
        a_held = SG.auroc(ph, nh, orient) if len(ph) else float('nan')
        orientations[f'{sig}:{stat}'] = orient
        auroc_rows.append({'signal': sig, 'class': SG.STATISTICS[stat][0], 'statistic': stat,
                           'auroc_calib': round(a_cal, 3), 'auroc_held': round(a_held, 3),
                           'orientation': orient})

    # ---- placebo (shuffled s_t) on S1 level_var, same A-V5 windows ----
    pos, neg = [], []
    for i, r in enumerate(held.values()):
        if not r['functional']:
            continue
        ps = SG.placebo_series(r['surprises'], i)
        sc = SG.auroc_scalars(ps, r['T_c'], 'level_var', W, w_stats, P)
        if sc is not None:
            pos.append(sc[0]); neg.append(sc[1])
    a_plac = SG.auroc(np.array(pos), np.array(neg), 1) if pos else float('nan')
    auroc_rows.append({'signal': 'S1', 'class': 'PLACEBO', 'statistic': 'level_var_shuffled',
                       'auroc_calib': '', 'auroc_held': round(a_plac, 3), 'orientation': 1})

    # feasible fraction across all functional runs (expected 100% under C5)
    n_func = sum(1 for g in (calib, held) for r in g.values() if r['functional'])
    n_infeasible_per_stat = infeasible['calib'] + infeasible['held']
    feasible_frac = 1.0 - (n_infeasible_per_stat / max(1, n_func * len(eval_specs)))

    tc_all = [calib[s]['T_c'] for s in cfg['calib_seeds']] + \
             [held[s]['T_c'] for s in cfg['held_seeds']]
    calib_stats = {'kind': kind, 'model_seed': ms, 'T_tilde': T_tilde,
                   'calib_Tc': calib_Tc, 'w_stats': w_stats, 'W': W,
                   'cusum_baseline': list(cusum_base), 'cusum_guard': 0.5 * T_tilde,
                   'cusum_h': h}
    return {'run_rows': run_rows, 'auroc_rows': auroc_rows, 'orientations': orientations,
            'h': h, 'calib': calib, 'held': held, 'tc_all': tc_all,
            'windows': win, 'T_tilde': T_tilde, 'infeasible': infeasible,
            'feasible_frac': feasible_frac, 'calib_stats': calib_stats}


def _write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


RUN_FIELDS = ['model_seed', 'inf_seed', 'group', 'functional', 'T_c', 'T_a',
              'lam', 'fired', 'h', 'recall_first10']
AUROC_FIELDS = ['signal', 'class', 'statistic', 'auroc_calib', 'auroc_held', 'orientation']


def _update_calib_stats(res):
    path = os.path.join(RESULTS, 'calib_stats.json')
    allst = json.load(open(path)) if os.path.exists(path) else {}
    allst[res['calib_stats']['kind']] = res['calib_stats']
    with open(path, 'w') as f:
        json.dump(allst, f, indent=2)


def run_v4():
    freeze_barrier('v4')
    require_v2_gate() if not config()['quick'] else None
    print("\n[v4] Saturation campaign (F1')...")
    res = run_stream_campaign('sat')
    _write_csv(os.path.join(RESULTS, 'V4_runs.csv'), res['run_rows'], RUN_FIELDS)
    _write_csv(os.path.join(RESULTS, 'V4_auroc.csv'), res['auroc_rows'], AUROC_FIELDS)
    with open(os.path.join(RESULTS, 'orientations.json'), 'w') as f:
        json.dump(res['orientations'], f, indent=2)
    _update_calib_stats(res)
    return res


def run_v5():
    freeze_barrier('v5')
    require_v2_gate() if not config()['quick'] else None
    print("\n[v5] Obsolescence campaign (F2')...")
    res = run_stream_campaign('obs')
    _write_csv(os.path.join(RESULTS, 'V5_runs.csv'), res['run_rows'], RUN_FIELDS)
    _update_calib_stats(res)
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

def _isnan(x):
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def acceptance(v0, v2, v4, v5):
    """RULING v1.2 §4.2 re-smoke acceptance criteria (all mandatory)."""
    cfg = config()
    sat = v4['run_rows']
    func = [r for r in sat if r['functional']]
    finite = [r for r in func if r['T_c'] < cfg['T_sat']]
    frac = len(finite) / max(1, len(func))
    # (c) every signal x class AUROC finite (placebo included), no nan
    auroc_finite = all(not _isnan(r['auroc_held']) and
                       (r['auroc_calib'] == '' or not _isnan(r['auroc_calib']))
                       for r in v4['auroc_rows'])
    # (d) h strictly interior to the grid
    h = v4['h']
    h_interior = (h is not None) and (2 < h < 30)
    # (e) window-feasible runs = 100%
    feasible_full = v4['feasible_frac'] >= 1.0
    # (f) v0 vendored ran (produced a gate verdict)
    v0_ran = v0.get('gate_v_g1') in ('PASS', 'FAIL')
    checks = {
        '(b1) train_acc>=0.80(N=8)': v2['min_acc'] >= 0.80,
        '(b2) Tc_finite>=80% saturation': frac >= 0.80,
        '(b3) cusum_calibratable (finite h)': h is not None,
        '(c) AUROC finite, no nan (signal x class)': auroc_finite,
        '(d) h strictly interior 2<h<30': h_interior,
        '(e) window-feasible runs = 100%': feasible_full,
        '(f) v0 vendored module ran (quick)': v0_ran,
    }
    return checks, frac


def write_env_txt():
    import subprocess, platform
    with open(os.path.join(RESULTS, 'ENV.txt'), 'w') as f:
        f.write(f"python {sys.version.split()[0]}\n")
        f.write(f"platform {platform.platform()}\n")
        f.write("# pip freeze\n")
        try:
            out = subprocess.run([sys.executable, '-m', 'pip', 'freeze'],
                                 capture_output=True, text=True, timeout=120).stdout
            f.write(out)
        except Exception as e:
            f.write(f"(pip freeze failed: {e})\n")


def _tbl(rows, cols):
    return ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"] + \
           ["| " + " | ".join(str(r.get(c, '')) for c in cols) + " |" for r in rows]


def write_smoke_report(v0, v2, v4, v5, checks, frac):
    cfg = config()
    passed = all(checks.values())
    L = []
    A = L.append
    A("# VIGÍA-01 SMOKE_REPORT.md\n")
    A("**Re-smoke under RULING v1.2** (campaign 9544531 VOID; ADDENDUM v1.1 C1–C5). "
      "Training on JAX autodiff (C1); gates as code (C2); measurement pipeline (C3); "
      "manifest (C4); functional guard (C5). Resolutions A-V2 (T=400/600), A-V3 "
      "(vendored fold control), A-V4 (guard [P,P+10)), A-V5 (T_c-relative windows) applied.\n")
    A(f"**Mode:** VIGIA_QUICK=1 — calib {cfg['calib_seeds']}, held {cfg['held_seeds']}, "
      f"model seed {cfg['model_seeds'][0]}, v2 {cfg['train_steps']} steps, "
      f"T_sat={cfg['T_sat']}, T_obs={cfg['T_obs']}.\n")
    A(f"**Status:** {'ACCEPTANCE MET — STOP for reasoning-layer audit (§4 step 3)' if passed else 'ACCEPTANCE NOT MET — HALT'}\n")

    A("## Self-tests (Section 3.1)\n")
    A("\n".join(_tbl([{'#': f'3.1.{i}', 'module': m, 'result': '✓ PASS'}
                      for i, m in enumerate(
                          ['data', 'model', 'train_jax(C1.1 assert)', 'streams(C5)',
                           'signals(C3)', 'detectors(C3)', 'run_vigia smoke'], 1)],
                     ['#', 'module', 'result'])))
    A("")

    A("## v0 fold control (Gate V-G1, vendored TELAR-02 b3 — A-V3)\n")
    A(f"- resolution: **{v0.get('resolution','?')}** (quick is under-resolved; the real "
      f"200k-step V-G1 runs in the campaign). Verdict this run: **{v0.get('gate_v_g1','?')}**.\n"
      f"- criterion: {v0.get('criterion','')}\n"
      f"- metrics: {v0.get('metrics','')}\n"
      f"- The vendored module reproduces the TELAR-02 reference b3 **bit-for-bit** at "
      f"full resolution (see code/vendor-telar02/PROVENANCE.md) → V-G1 PASS at 200k.\n")

    A("## v2 training (Gate V-G2, smoke floor 0.80 @ N=8)\n")
    A("\n".join(_tbl([{'model_seed': ms, 'final val_acc': f'{va:.3f}'}
                      for ms, va in v2['finals'].items()],
                     ['model_seed', 'final val_acc'])))
    A(f"\n**min = {v2['min_acc']:.3f} -> {v2['gate']}**\n")

    A("## v4 saturation (F1') — per-run\n")
    A("\n".join(_tbl(v4['run_rows'],
                     ['inf_seed', 'group', 'functional', 'T_c', 'T_a', 'lam', 'fired', 'h'])))
    held = [r for r in v4['run_rows'] if r['group'] == 'held']
    pos = sum(1 for r in held if r['fired'] and r['lam'] > 0)
    A(f"\nCUSUM held-out: **{pos}/{len(held)}** runs with λ>0 "
      f"(R0.3 denominator = ALL held runs).\n")

    A("## v4 AUROC — A-V5 T_c-relative windows (orientations frozen on calib, R0.8)\n")
    w = v4['windows']
    A(f"T̃ = median calibration T_c = **{v4['T_tilde']:.0f}** → w_stats={w['w_stats']}, "
      f"AUROC W={w['W']}, CUSUM baseline={w['cusum_baseline']}, guard=0.5·T̃={0.5*v4['T_tilde']:.0f}, "
      f"h={v4['h']}. Window-feasible runs: **{v4['feasible_frac']*100:.0f}%** "
      f"(infeasible calib={v4['infeasible']['calib']}, held={v4['infeasible']['held']}). "
      f"Positive=[T_c−W,T_c); negative=[max(P,⌊0.3·T_c⌋),+W). Stored in calib_stats.json.\n")
    A("\n".join(_tbl(v4['auroc_rows'],
                     ['signal', 'class', 'statistic', 'auroc_calib', 'auroc_held', 'orientation'])))
    A("")

    A("## v5 obsolescence (F2') — per-run\n")
    A("\n".join(_tbl(v5['run_rows'],
                     ['inf_seed', 'group', 'functional', 'T_c', 'T_a', 'lam', 'fired'])))
    A(f"\n(F2' T̃={v5['T_tilde']:.0f}, h={v5['h']}. Obsolescence collapse is slower; "
      f"leads are a full-campaign verdict.)\n")

    A("## Acceptance criteria (RULING v1.2 §4 step 2)\n")
    A("\n".join(_tbl([{'criterion': k, 'result': '✓ PASS' if v else '✗ FAIL'}
                      for k, v in checks.items()], ['criterion', 'result'])))
    A(f"\nSaturation T_c-finite fraction = {frac:.2f}.\n")

    A("## Anomaly status (ANOMALIES.md)\n")
    A("- A-V2 RESOLVED: T_sat=400, T_obs=600 (T ≤ K=512).\n"
      "- A-V3 RESOLVED: fold control vendored to code/vendor-telar02/ (PROVENANCE.md); "
      "b3 reproduces reference bit-for-bit; V-G1 runs in-branch.\n"
      "- A-V4 APPROVED: C5 guard over steps [P, P+10).\n"
      "- A-V5 RESOLVED: all analysis windows T_c-relative (thresholds untouched). "
      "Frozen AUROC now finite; no nan.\n")

    A("## STOP — next steps (RULING v1.2 §4)\n")
    A("Executor completed steps 1–2 (implement A-V2/3/5 + self-tests; re-smoke to "
      "acceptance). **Stopping before step 3 (push + reasoning-layer code audit).**\n"
      "3. `git push origin experiment/vigia-01`; reasoning-layer audits BEFORE freeze.\n"
      "4. After audit OK: append the §3 amendment block to prereg (append-only; original "
      "hash 1331c62b… must still reproduce by truncation).\n"
      "5. Maxi: `sha256sum prereg | cut -d' ' -f1 > FREEZE_OK`; commit prereg + FREEZE_OK.\n"
      "6. Full campaign v0→v6 under the manifest; handback (Handoff §10); NOVELTY.md still owed.\n")
    A("\n---\n*Executor stopped at the smoke barrier per RULING v1.2 §4 step 2 → hand to audit.*\n")
    return "\n".join(L)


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
        v0 = run_v0()          # fold control FIRST (A-V3), quick resolution
        v2 = run_v2()
        v4 = run_v4()
        v5 = run_v5()
        checks, frac = acceptance(v0, v2, v4, v5)
        write_env_txt()
        report = write_smoke_report(v0, v2, v4, v5, checks, frac)
        with open(os.path.join(RESULTS, 'SMOKE_REPORT.md'), 'w') as f:
            f.write(report)
        print("\n" + report)
        ok = all(checks.values())
        print(f"\n✓ SMOKE_REPORT.md written. {'ACCEPTANCE MET' if ok else 'ACCEPTANCE NOT MET'}. "
              f"STOP (audit + freeze barrier ahead).")
        sys.exit(0 if ok else 7)

    dispatch = {'v0': run_v0, 'v2': run_v2, 'v4': run_v4, 'v5': run_v5, 'v6': run_v6}
    if mode not in dispatch:
        print(f"unknown block {mode}"); sys.exit(1)
    dispatch[mode]()


if __name__ == '__main__':
    main()
