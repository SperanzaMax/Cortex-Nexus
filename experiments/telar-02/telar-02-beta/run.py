"""
WS-A -- the beta frontier: self-correction is what makes surprise informative.
Grid: beta in {0.0..1.0} (11) x eta in {0.5,1.0} x 20 seeds x SIM-1 defaults.

Predictions (frozen, Handoff Section 3):
  PA1  contrast C = mean(s in 50 steps pre-Tc)/mean(s in baseline) rises with beta;
       Spearman rho(C, beta) > 0.8
  PA2  a calibration threshold beta_c exists: hinge fit of median lead L(beta) beats
       linear by dAIC > 4
  PA3  within-run Spearman(s_t, 1-R(t)) > 0.5 at every beta (info present even at beta=0)

Usage: python run.py [--quick]
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
from sim_core import SIM1, collapse_time  # noqa
from detector import calibrate_threshold, run_detector  # noqa
from stats_utils import spearman_ci, fit_linear, fit_hinge, aic  # noqa

RUNS = os.path.join(os.path.dirname(__file__), 'runs')
os.makedirs(RUNS, exist_ok=True)
QUICK = '--quick' in sys.argv
N_SEEDS = 6 if QUICK else 20
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0] if QUICK else [round(0.1 * i, 1) for i in range(11)]
ETAS = [1.0] if QUICK else [0.5, 1.0]
D, SIGMA, T = 64, 0.05, 2000


def one_run(d, eta, beta, sigma, seed):
    sim = SIM1(d=d, eta=eta, beta=beta, sigma=sigma, seed=seed)
    s, r = sim.run(T)
    s = np.asarray(s); r = np.asarray(r)
    Tc = collapse_time(r) or len(s)
    base_end = int(np.ceil(0.25 * d))
    base_mean = float(np.mean(s[5:base_end])) if base_end > 6 else float(np.mean(s[:base_end]))
    pre = s[max(0, Tc - 50):Tc]
    contrast = float(np.mean(pre) / (base_mean + 1e-12))
    # PA3 within-run info: surprise vs instantaneous probe error
    rho_info, _, _ = spearman_ci(s[:Tc], 1 - r[:Tc], n_boot=200, seed=seed)
    return s, r, Tc, contrast, base_mean, rho_info


def main():
    rows = []
    for eta in ETAS:
        for beta in BETAS:
            # calibrate threshold on seeds 0..half using their baseline, eval on the rest
            cal_seeds = list(range(N_SEEDS // 2))
            eval_seeds = list(range(N_SEEDS // 2, N_SEEDS))
            thr_list = []
            cache = {}
            for seed in range(N_SEEDS):
                s, r, Tc, C, bmean, rho_info = one_run(D, eta, beta, SIGMA, seed)
                cache[seed] = (s, r, Tc, C, rho_info)
                if seed in cal_seeds:
                    _, _, thr = calibrate_threshold(s, D)
                    thr_list.append(thr)
            threshold = float(np.median(thr_list))
            for seed in range(N_SEEDS):
                s, r, Tc, C, rho_info = cache[seed]
                Ta = run_detector(s, threshold)
                lead = (Tc - Ta) if (Ta is not None) else None
                # false alarm: alarm while stored load < 0.5 d  (i.e., before d/2 items)
                fp = bool(Ta is not None and Ta < 0.5 * D)
                rows.append(dict(eta=eta, beta=beta, seed=seed, Tc=Tc, Ta=Ta,
                                 lead=lead, contrast=C, rho_info=rho_info,
                                 held_out=(seed in eval_seeds), false_pos=fp))
    with open(os.path.join(RUNS, 'beta_frontier.json'), 'w') as f:
        json.dump(rows, f, indent=2)

    # ---- verdicts ----
    betas = sorted(set(r['beta'] for r in rows))
    Cs = [np.mean([r['contrast'] for r in rows if r['beta'] == b]) for b in betas]
    rho_C, p_C, ci_C = spearman_ci(betas, Cs, n_boot=2000)
    print(f"[A] PA1 contrast-vs-beta Spearman rho={rho_C:+.3f} CI{tuple(round(x,2) for x in ci_C)} "
          f"-> {'CONFIRMED' if rho_C > 0.8 else 'CHECK'}")

    # PA2 hinge vs linear on held-out median lead
    lead_by_beta = []
    for b in betas:
        leads = [r['lead'] for r in rows if r['beta'] == b and r['held_out'] and r['lead'] is not None]
        lead_by_beta.append(np.median(leads) if leads else 0.0)
    x = np.array(betas); y = np.array(lead_by_beta, float)
    _, rss_lin = fit_linear(x, y)
    rss_hin, bp, _ = fit_hinge(x, y)
    d_aic = aic(rss_lin, len(x), 2) - aic(rss_hin, len(x), 4)
    print(f"[A] PA2 dAIC(hinge-linear)={d_aic:+.2f} breakpoint~{bp} "
          f"-> {'THRESHOLD' if d_aic > 4 else 'graded (G3)'}")

    # PA3 info present at every beta
    worst = min(np.mean([r['rho_info'] for r in rows if r['beta'] == b]) for b in betas)
    print(f"[A] PA3 min over beta of Spearman(s, error) = {worst:+.3f} "
          f"-> {'CONFIRMED' if worst > 0.5 else 'CHECK'}")
    print(f"[A] median lead by beta: " +
          "  ".join(f"b{b}={l:.0f}" for b, l in zip(betas, lead_by_beta)))


if __name__ == '__main__':
    main()
