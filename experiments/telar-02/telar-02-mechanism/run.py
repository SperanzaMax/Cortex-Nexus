"""
WS-B — mechanism: saturation vs criticality.
  B1  perturbation-recovery twin protocol   (PB1: RT ratio < 2)
  B2  fluctuation decomposition             (PB2/PB3)
  B3  double-well positive control (Gate G1) (PB4)  -- RUN FIRST
  B4  quantitative scaling law              (PB5: slope in [0.7,1.3], R^2>0.8)

Usage:
  python run.py b3           # positive control (do this first, Gate G1)
  python run.py b1
  python run.py b2
  python run.py b4
  python run.py all
  python run.py all --quick  # reduced seeds/steps for a smoke test
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
from sim_core import SIM1, collapse_time, SIM1_DEFAULTS  # noqa
from indicators import windowed_indicators, double_well, a_star  # noqa
from stats_utils import kendall_tau, auroc  # noqa

RUNS = os.path.join(os.path.dirname(__file__), 'runs')
os.makedirs(RUNS, exist_ok=True)
QUICK = '--quick' in sys.argv
N_SEEDS = 5 if QUICK else 20


# ---------- helpers ----------
def _resample_norm(centers, y, npts=100):
    """Resample indicator y(center) onto a common [0,1] normalized-time grid (for FB1)."""
    c = np.asarray(centers, float)
    c = (c - c.min()) / (c.max() - c.min() + 1e-12)
    grid = np.linspace(0, 1, npts)
    return np.interp(grid, c, np.asarray(y, float)).tolist()


def build_memory(d, eta, beta, sigma, n_steps, seed):
    """Run SIM1 to n_steps, return its W and the rng (positioned)."""
    sim = SIM1(d=d, eta=eta, beta=beta, sigma=sigma, seed=seed)
    sim.run(n_steps)
    return sim


def evolve_pair(WA, WB, d, eta, beta, sigma, stream_rng, n_steps):
    """Feed identical stream to two memories, return D(t) normalized to initial diff."""
    d0 = np.linalg.norm(WB - WA)
    if d0 < 1e-15:
        return np.array([0.0])
    D = np.empty(n_steps)
    for t in range(n_steps):
        k = stream_rng.standard_normal(d); k /= np.linalg.norm(k)
        v = stream_rng.standard_normal(d); v /= np.linalg.norm(v)
        if sigma > 0:
            v = v + sigma * stream_rng.standard_normal(d) / np.sqrt(d)
            v /= np.linalg.norm(v)
        WA += eta * np.outer(v - beta * (WA @ k), k)
        WB += eta * np.outer(v - beta * (WB @ k), k)
        D[t] = np.linalg.norm(WB - WA) / d0
    return D


def recovery_metrics(D):
    """RT = steps until D<1/e; r = per-step decay rate from log D (first 3 half-lives)."""
    below = np.where(D < 1.0 / np.e)[0]
    RT = int(below[0]) + 1 if len(below) else len(D)
    horizon = min(len(D), max(5, 3 * RT))
    seg = D[:horizon]
    seg = seg[seg > 1e-9]
    if len(seg) >= 3:
        r = float(-np.polyfit(np.arange(len(seg)), np.log(seg), 1)[0])
    else:
        r = np.nan
    return RT, r


# ---------- B1 ----------
def run_b1():
    print("[B1] perturbation-recovery twin protocol")
    d, eta, beta, sigma = 64, 1.0, 1.0, 0.05
    loads = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1]
    rows = []
    for f in loads:
        n_load = int(f * d)
        for seed in range(N_SEEDS):
            sim = build_memory(d, eta, beta, sigma, n_load, seed)
            WA = sim.W.copy()
            Delta = np.random.default_rng(1000 + seed).standard_normal((d, d))
            Delta /= np.linalg.norm(Delta)
            eps = 0.1 * np.linalg.norm(WA)
            WB = WA + eps * Delta
            stream_rng = np.random.default_rng(5000 + seed)  # shared future stream
            D = evolve_pair(WA.copy(), WB.copy(), d, eta, beta, sigma, stream_rng, 400)
            RT, r = recovery_metrics(D)
            rows.append(dict(load=f, seed=seed, RT=RT, r=r))
    _save('b1', rows)
    # PB1 verdict
    RT_low = np.median([x['RT'] for x in rows if x['load'] == 0.25])
    RT_high = np.median([x['RT'] for x in rows if x['load'] == 0.9])
    ratio = RT_high / max(RT_low, 1e-9)
    print(f"[B1] median RT load0.25={RT_low:.1f}  load0.9={RT_high:.1f}  ratio={ratio:.3f}")
    print(f"[B1] PB1 (ratio<2 => no critical slowing): "
          f"{'CONFIRMED' if ratio < 2 else 'REFUTED'}")
    return ratio


# ---------- B3 positive control ----------
def run_b3():
    print("[B3] double-well positive control (Gate G1)")
    n = 40000 if QUICK else 200000
    win = 400 if QUICK else 2000
    taus = dict(ac1=[], variance=[], reddening=[], skew=[])
    traj = dict(ac1=[], variance=[], reddening=[], skew=[])   # normalized-time trajectories (FB1)
    ret_ratios = []
    for seed in range(max(3, N_SEEDS // 2)):
        xs, a_tr = double_well(n_steps=n, seed=seed)
        fold_idx = int(np.searchsorted(a_tr, a_star()))
        pre = xs[:fold_idx]
        # Gaussian detrend (correct EWS detrend); bandwidth >> corr time, << ramp scale
        ind = windowed_indicators(pre, win=win, detrend='gaussian', bandwidth=win)
        centers = ind['center']
        # Kendall tau over the APPROACH to the fold (standard EWS: the basin nearing the
        # transition, here a in [0, a*]); the far-from-fold flat region only dilutes tau.
        a_at = a_tr[np.clip(centers, 0, len(a_tr) - 1)]
        approach = a_at > 0.0
        for key in ('ac1', 'variance', 'reddening', 'skew'):
            c_use = centers[approach]
            y_use = ind[key][approach]
            if len(c_use) > 3:
                tau, _ = kendall_tau(c_use, y_use)
                taus[key].append(tau)
                traj[key].append(_resample_norm(c_use, y_use))
        # perturbation return-time: near fold vs far
        rt_far = _return_time(a_tr[fold_idx] - 0.35, seed)
        rt_near = _return_time(a_tr[fold_idx] - 0.02, seed)
        ret_ratios.append(rt_near / max(rt_far, 1e-9))
    res = {k: float(np.median(v)) for k, v in taus.items()}
    rr = float(np.median(ret_ratios))
    _save('b3_traj', {k: np.mean(v, axis=0).tolist() for k, v in traj.items() if v})
    print(f"[B3] median Kendall tau  ac1={res['ac1']:+.3f}  var={res['variance']:+.3f}  "
          f"red={res['reddening']:+.3f}   return-ratio(near/far)={rr:.2f}")
    ok = (res['ac1'] > 0.5 and res['variance'] > 0.5 and res['reddening'] > 0.5 and rr > 5)
    print(f"[B3] PB4 (control shows CSD, Gate G1): {'PASS' if ok else 'FAIL -> HALT WS-B'}")
    _save('b3', [dict(**res, return_ratio=rr)])
    return ok


def _return_time(a_fixed, seed, dt=0.01, sigma=0.05, n=4000):
    """Kick a fixed-tilt double well, measure steps to return to the well minimum band."""
    rng = np.random.default_rng(7000 + seed)
    # left-well fixed point ~ solve -x^3+x+a=0 near x<0
    roots = np.roots([-1, 0, 1, a_fixed])
    real = sorted([r.real for r in roots if abs(r.imag) < 1e-6])
    x_star = real[0] if real else -1.0
    x = x_star + 0.3  # kick
    sq = np.sqrt(dt)
    for t in range(n):
        x = x + dt * (-x ** 3 + x + a_fixed) + sigma * sq * rng.standard_normal()
        if abs(x - x_star) < 0.3 / np.e:
            return t + 1
    return n


# ---------- B2 ----------
def run_b2():
    print("[B2] fluctuation decomposition")
    # NOTE (ANOMALIES): SIM-1 collapse is fast (Tc ~ d ~ 67 for d=64), so win=64 leaves
    # no pre-collapse span. We use a larger d so the pre-collapse span >> window, keeping
    # the handoff's win=64. This is the faithful way to give windowed EWS room to breathe.
    d, eta, beta, sigma = 256, 1.0, 1.0, 0.05
    win = 64
    T = 1200 if QUICK else 2500
    raw_scores, det_scores, cv2_scores, labels = [], [], [], []
    tau_det = dict(ac1=[], skew=[], reddening=[])
    traj = dict(variance=[], ac1=[], reddening=[], skew=[])   # detrended memory trajectories (FB1)
    for seed in range(N_SEEDS):
        sim = SIM1(d=d, eta=eta, beta=beta, sigma=sigma, seed=seed)
        s, r = sim.run(T)
        Tc = collapse_time(r) or len(s)
        if Tc < 3 * win:      # need room for baseline + near-collapse windows
            continue
        raw = windowed_indicators(s, win=win, detrend=False)
        det = windowed_indicators(s, win=win, detrend='gaussian', bandwidth=win)
        base_hi = int(0.4 * Tc)
        pos_lo = Tc - 100
        for i, c in enumerate(raw['center']):
            if pos_lo <= c < Tc:
                lab = 1
            elif win <= c <= base_hi:
                lab = 0
            else:
                continue
            raw_scores.append(raw['variance'][i])
            det_scores.append(det['variance'][i])
            cv2_scores.append(det['cv2'][i])
            labels.append(lab)
        pre = det['center'] < Tc
        for key in ('ac1', 'skew', 'reddening'):
            if pre.sum() > 3:
                tau, _ = kendall_tau(det['center'][pre], det[key][pre])
                tau_det[key].append(tau)
        if pre.sum() > 5:
            for key in ('variance', 'ac1', 'reddening', 'skew'):
                traj[key].append(_resample_norm(det['center'][pre], det[key][pre]))
    if len(set(labels)) < 2:
        print("[B2] WARNING: could not form both classes; increase T or d")
        return
    au_raw = auroc(raw_scores, labels)
    au_det = auroc(det_scores, labels)
    au_cv2 = auroc(cv2_scores, labels)
    print(f"[B2] AUROC raw-var={au_raw:.3f}  detrended-var={au_det:.3f}  cv2={au_cv2:.3f}")
    print(f"[B2] PB2 (raw>=.8, detrended<=.6): "
          f"{'CONFIRMED' if au_raw >= 0.8 and au_det <= 0.6 and au_cv2 <= 0.6 else 'CHECK'}")
    fracs = {}
    for key in ('ac1', 'skew', 'reddening'):
        arr = np.abs(tau_det[key])
        fracs[key] = float(np.mean(arr < 0.2)) if len(arr) else np.nan
        print(f"[B2] detrended {key}: frac |tau|<0.2 = {fracs[key]:.2f}")
    _save('b2', [dict(auroc_raw=au_raw, auroc_det=au_det, auroc_cv2=au_cv2, **{f'frac_{k}': v for k, v in fracs.items()})])
    _save('b2_traj', {k: np.mean(v, axis=0).tolist() for k, v in traj.items() if v})


# ---------- B4 scaling law ----------
def run_b4():
    print("[B4] quantitative scaling law  r = eta*beta*(2-eta*beta)/(2d)")
    ds = [32, 64, 128]
    etas = [0.5, 1.0]
    betas = [0.25, 0.5, 1.0]
    sigma = 0.05
    xs, ys = [], []
    rows = []
    for d in ds:
        for eta in etas:
            for beta in betas:
                rs = []
                for seed in range(N_SEEDS):
                    n_load = int(0.5 * d)
                    sim = build_memory(d, eta, beta, sigma, n_load, seed)
                    WA = sim.W.copy()
                    Delta = np.random.default_rng(1000 + seed).standard_normal((d, d))
                    Delta /= np.linalg.norm(Delta)
                    eps = 0.1 * np.linalg.norm(WA)
                    WB = WA + eps * Delta
                    stream_rng = np.random.default_rng(5000 + seed)
                    D = evolve_pair(WA.copy(), WB.copy(), d, eta, beta, sigma, stream_rng, 400)
                    _, r = recovery_metrics(D)
                    if np.isfinite(r):
                        rs.append(r)
                pred = eta * beta * (2 - eta * beta) / (2 * d)
                meas = float(np.median(rs))
                xs.append(pred); ys.append(meas)
                rows.append(dict(d=d, eta=eta, beta=beta, pred=pred, measured=meas))
    xs = np.asarray(xs); ys = np.asarray(ys)
    A = np.vstack([xs, np.ones_like(xs)]).T
    (slope, intercept), *_ = np.linalg.lstsq(A, ys, rcond=None)
    ss_res = np.sum((ys - A @ [slope, intercept]) ** 2)
    ss_tot = np.sum((ys - ys.mean()) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-30)
    print(f"[B4] slope={slope:.3f}  R^2={r2:.3f}  (PB5: slope in [0.7,1.3], R^2>0.8)")
    print(f"[B4] PB5: {'CONFIRMED' if 0.7 <= slope <= 1.3 and r2 > 0.8 else 'CHECK'}")
    _save('b4', rows + [dict(slope=float(slope), r2=float(r2))])
    return slope, r2


def _save(name, rows):
    with open(os.path.join(RUNS, f'{name}.json'), 'w') as f:
        json.dump(rows, f, indent=2)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'all'
    if cmd in ('b3', 'all'):
        run_b3()
    if cmd in ('b1', 'all'):
        run_b1()
    if cmd in ('b2', 'all'):
        run_b2()
    if cmd in ('b4', 'all'):
        run_b4()
