"""
R6 -- PW5: reconciliation with load-driven collapse via the OBSOLESCENCE stream.

Stream (Amendment A4, defined here): each step, with prob 0.3 pick a uniformly random
ALREADY-written key and assign it a NEW fresh unit value; else (0.7) write a new pair.
Delta-rule write throughout.
Probe/collapse: each step probe M=24 already-written keys sampled uniformly, against their
CURRENT (most recent) value; collapse = moving average of recall < 0.5 sustained 5 steps.

Config: beta in {0.6, 1.0} x d=64 x 20 seeds x T=1500. Same CUSUM as R5 (recalibrated here).
PW5: CUSUM lead lambda(beta=1) > 0 in >= 70% of held-out seeds.

Usage: python obsolescence.py [--quick]
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))

RUNS = os.path.join(os.path.dirname(__file__), 'runs')
os.makedirs(RUNS, exist_ok=True)
QUICK = '--quick' in sys.argv
N_SEEDS = 8 if QUICK else 20
CALIB = list(range(N_SEEDS // 2))
HELD = list(range(N_SEEDS // 2, N_SEEDS))
ETA, D, SIGMA, T = 1.0, 64, 0.05, (700 if QUICK else 1500)
P_OVERWRITE = 0.3
M_PROBE = 24


def _unit(rng, d):
    x = rng.standard_normal(d); return x / np.linalg.norm(x)


def run_obsolescence(beta, seed):
    rng = np.random.default_rng(1000 + seed)
    W = np.zeros((D, D))
    keys = []                 # all distinct keys ever written (as array rows)
    cur_val = {}              # key_index -> current value
    Kmat = np.zeros((D, T + 5)); nkeys = 0
    s_hist = np.empty(T); r_hist = np.empty(T)
    below = 0; Tc = None
    for t in range(T):
        if nkeys > 0 and rng.random() < P_OVERWRITE:
            j = int(rng.integers(0, nkeys))         # overwrite existing key
            k = Kmat[:, j]
        else:
            k = _unit(rng, D)
            j = nkeys; Kmat[:, j] = k; nkeys += 1
        v = _unit(rng, D)
        if SIGMA > 0:
            v = v + SIGMA * rng.standard_normal(D) / np.sqrt(D); v /= np.linalg.norm(v)
        pred = W @ k
        s_hist[t] = np.linalg.norm(v - pred)
        W += ETA * np.outer(v - beta * pred, k)
        cur_val[j] = v
        # probe M random already-written keys vs their CURRENT value
        m = min(M_PROBE, nkeys)
        idx = rng.integers(0, nkeys, m)
        Pk = W @ Kmat[:, idx]                        # d x m
        Vv = np.stack([cur_val[int(i)] for i in idx], axis=1)
        num = np.einsum('ij,ij->j', Pk, Vv)
        den = np.linalg.norm(Pk, axis=0) * np.linalg.norm(Vv, axis=0) + 1e-12
        r_hist[t] = float(np.mean(num / den))
        # collapse: MA(5) < 0.5 sustained 5 steps
        if Tc is None and t >= 8:
            ma = np.mean(r_hist[t - 4:t + 1])
            if ma < 0.5:
                below += 1
                if below >= 5:
                    Tc = t - 8
            else:
                below = 0
    return s_hist, r_hist, Tc


def cusum(s, mu, sigma):
    sigma = max(sigma, 0.02)
    C = np.zeros(len(s))
    for t in range(1, len(s)):
        C[t] = max(0.0, C[t - 1] + (s[t] - mu) / sigma - 0.5)
    return C


def baseline(s, d, beta):
    tcp = min(0.69 * d / (ETA * beta), 3 * d / ETA)
    b_end = int(max(9, min(0.1 * tcp, 0.25 * d / (ETA * beta * (2 - ETA * beta)))))
    seg = s[3:b_end] if b_end > 6 else s[3:12]
    mu = float(np.median(seg)); sig = float(1.4826 * np.median(np.abs(seg - mu)))
    return mu, max(sig, 0.02), 0.5 * tcp


def main():
    rows = []
    trace_saved = False
    for beta in [0.6, 1.0]:
        runs = {}
        streams = {}
        for seed in range(N_SEEDS):
            s, r, Tc = run_obsolescence(beta, seed)
            if Tc is None:
                Tc = len(s)
            mu, sig, half_tcp = baseline(s, D, beta)
            runs[seed] = dict(Tc=int(Tc), C=cusum(s, mu, sig), half_tcp=half_tcp)
            streams[seed] = (s, r)
        # calibrate h on CALIB: zero alarms before 0.5*Tc_pred
        em = []
        for seed in CALIB:
            C = runs[seed]['C']; cut = int(min(runs[seed]['half_tcp'], len(C)))
            em.append(float(np.max(C[:cut])) if cut > 1 else 0.0)
        h = max(em) * 1.001 + 1e-6
        for seed in HELD:
            R = runs[seed]; C = R['C']; Tc = R['Tc']
            above = np.where(C > h)[0]
            Ta = int(above[0]) if len(above) else None
            lam = ((Tc - Ta) / Tc) if (Ta is not None and Tc > 0) else None
            rows.append(dict(beta=beta, seed=seed, Tc=Tc, Ta=Ta, lam=lam, h=h))
            if beta == 1.0 and Ta is not None and not trace_saved:
                s, r = streams[seed]
                with open(os.path.join(RUNS, 'obsolescence_trace.json'), 'w') as f:
                    json.dump(dict(beta=beta, seed=seed, Ta=Ta, Tc=Tc,
                                   s=s.tolist(), r=r.tolist()), f)
                trace_saved = True
    with open(os.path.join(RUNS, 'obsolescence.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    # PW5
    b1 = [r['lam'] for r in rows if r['beta'] == 1.0 and r['lam'] is not None]
    frac_pos = np.mean([x > 0 for x in b1]) if b1 else 0.0
    print("\n===== R6 / PW5 =====")
    for beta in [0.6, 1.0]:
        lv = [r['lam'] for r in rows if r['beta'] == beta and r['lam'] is not None]
        print(f"beta={beta}: median lambda={np.median(lv) if lv else float('nan'):+.3f} "
              f"(n_held={len([r for r in rows if r['beta']==beta])}, detected={len(lv)})")
    print(f"PW5 frac(lambda>0) at beta=1 held-out = {frac_pos:.2f} -> "
          f"{'CONFIRMED' if frac_pos >= 0.7 else 'CHECK'}")


if __name__ == '__main__':
    main()
