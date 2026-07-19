"""
R5 -- WS-A' "two clocks": the surprise timescale T_s and the collapse timescale T_c,
read with a CUSUM detector (replaces D-1 only here). Predictions PW1-PW4 (Amendment A4).

Usage: python wsa_prime.py [--quick]
"""
import sys, os, json
import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
from fastsim import fast_run, probe_mean_time            # noqa
from stats_utils import aic                               # noqa

RUNS = os.path.join(os.path.dirname(__file__), 'runs')
os.makedirs(RUNS, exist_ok=True)
QUICK = '--quick' in sys.argv
ETA = 1.0
BETAS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0] if QUICK else \
        [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DS = [64, 128] if QUICK else [64, 128, 256]
N_SEEDS = 8 if QUICK else 20
CALIB = list(range(N_SEEDS // 2))
HELD = list(range(N_SEEDS // 2, N_SEEDS))


def Ts_pred(d, eta, beta):
    denom = eta * beta * (2 - eta * beta)
    return d / denom if denom > 1e-9 else 1e9


def Tc_pred(d, eta, beta):
    if beta <= 1e-9:
        return 3 * d / eta
    return min(0.69 * d / (eta * beta), 3 * d / eta)


def fit_Ts(s, Tc, d, eta, beta):
    """Fit s_bar(t) = s_eq - (s_eq - s0) exp(-t/T_s) on Gaussian-smoothed surprise. Return (T_s, R2)."""
    horizon = int(Tc) if Tc else len(s)
    horizon = max(15, min(horizon, len(s)))
    seg = s[:horizon].astype(float)
    # smooth
    from scipy.ndimage import uniform_filter1d
    ys = uniform_filter1d(seg, max(3, horizon // 30))
    tt = np.arange(len(ys), dtype=float)

    def model(t, s_eq, s0, T_s):
        return s_eq - (s_eq - s0) * np.exp(-t / np.maximum(T_s, 1e-3))
    p0 = [float(ys[-1]), float(ys[0]), max(2.0, Ts_pred(d, eta, beta) if beta > 0 else horizon / 3)]
    try:
        popt, _ = curve_fit(model, tt, ys, p0=p0, maxfev=8000,
                            bounds=([0.1, 0.0, 1.0], [10.0, 10.0, 5 * horizon + 10]))
        pred = model(tt, *popt)
        ss_res = np.sum((ys - pred) ** 2)
        ss_tot = np.sum((ys - ys.mean()) ** 2) + 1e-12
        r2 = 1 - ss_res / ss_tot
        return float(popt[2]), float(r2)
    except Exception:
        return np.nan, 0.0


def cusum(s, mu, sigma):
    sigma = max(sigma, 0.02)
    C = np.zeros(len(s))
    for t in range(1, len(s)):
        C[t] = max(0.0, C[t - 1] + (s[t] - mu) / sigma - 0.5)
    return C


def baseline_mu_sigma(s, d, eta, beta):
    tsp = Ts_pred(d, eta, beta)
    tcp = Tc_pred(d, eta, beta)
    b_end = np.clip(int(np.ceil(0.25 * tsp)), 8, max(9.0, 0.1 * tcp))
    b_end = int(max(9, b_end))                    # floor: >=6 baseline samples (ANOMALIES)
    seg = s[3:b_end]
    if len(seg) < 3:
        seg = s[3:12]
    mu = float(np.median(seg))
    sig = float(1.4826 * np.median(np.abs(seg - mu)))
    return mu, max(sig, 0.02)


def main():
    rows = []
    for d in DS:
        for beta in BETAS:
            tcp = Tc_pred(d, eta if False else ETA, beta)
            half_tcp = 0.5 * tcp
            T_cap = int(8 * d)
            runs = {}
            for seed in range(N_SEEDS):
                s, r, Tc = fast_run(d, ETA, beta, 0.05, seed, T_cap)
                if Tc is None:
                    Tc = len(s)
                T_s, r2 = fit_Ts(s, Tc, d, ETA, beta)
                mu, sig = baseline_mu_sigma(s, d, ETA, beta)
                C = cusum(s, mu, sig)
                runs[seed] = dict(s_len=len(s), Tc=int(Tc), T_s=T_s, r2=r2, C=C)
            # calibrate h on CALIB seeds: min h with zero alarms before 0.5*Tc_pred
            early_max = []
            for seed in CALIB:
                C = runs[seed]['C']
                cut = int(min(half_tcp, len(C)))
                early_max.append(float(np.max(C[:cut])) if cut > 1 else 0.0)
            h = max(early_max) * 1.001 + 1e-6
            # evaluate held-out
            for seed in HELD:
                R = runs[seed]
                C = R['C']; Tc = R['Tc']
                above = np.where(C > h)[0]
                Ta = int(above[0]) if len(above) else None
                lam = ((Tc - Ta) / Tc) if (Ta is not None and Tc > 0) else None
                fa = bool(Ta is not None and Ta < half_tcp)
                rows.append(dict(d=d, beta=beta, seed=seed, Tc=Tc, Ta=Ta, lam=lam,
                                 T_s=R['T_s'], r2=R['r2'], fa=fa, h=h,
                                 Tc_pred=tcp, Ts_pred=Ts_pred(d, ETA, beta)))
    _save(rows)
    verdicts(rows)


def _save(rows):
    ser = [{k: v for k, v in r.items()} for r in rows]
    with open(os.path.join(RUNS, 'wsa_prime.json'), 'w') as f:
        json.dump(ser, f, indent=2)


# ---------- verdicts ----------
def verdicts(rows):
    import numpy as np
    print("\n===== R5 / WS-A' verdicts =====")
    # PW1: T_s vs d/(eta*beta*(2-eta*beta)), beta>0, only well-fit runs (R2>=0.8)
    xs, ys = [], []
    n_disc = 0
    for d in DS:
        for beta in BETAS:
            if beta <= 1e-9:
                continue
            tsv = [r['T_s'] for r in rows if r['d'] == d and r['beta'] == beta
                   and r['r2'] >= 0.8 and np.isfinite(r['T_s'])]
            n_disc += sum(1 for r in rows if r['d'] == d and r['beta'] == beta and r['r2'] < 0.8)
            if len(tsv) >= 2:
                xs.append(Ts_pred(d, ETA, beta)); ys.append(np.median(tsv))
    xs = np.array(xs); ys = np.array(ys)
    if len(xs) >= 3:
        A = np.vstack([xs, np.ones_like(xs)]).T
        (slope, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
        r2 = 1 - np.sum((ys - A @ [slope, b]) ** 2) / (np.sum((ys - ys.mean()) ** 2) + 1e-12)
        pw1 = 'CONFIRMED' if (0.85 <= slope <= 1.15 and r2 > 0.9) else 'CHECK'
        print(f"PW1 T_s law: slope={slope:.3f} R^2={r2:.3f} (discarded R2<0.8: {n_disc}) -> {pw1}")

    # PW2: two-regime Tc law
    tbar = {d: probe_mean_time(d) for d in DS}
    # (a) beta in [0.4,1]
    a_vals = []
    for r in rows:
        if 0.4 <= r['beta'] <= 1.0:
            a_vals.append((r['Tc'] - tbar[r['d']]) * ETA * r['beta'] / r['d'])
    a_med = float(np.median(a_vals)) if a_vals else np.nan
    # (b) beta<=0.1
    b_vals = [r['Tc'] / r['d'] for r in rows if r['beta'] <= 0.1]
    b_med = float(np.median(b_vals)) if b_vals else np.nan
    # (c) two-regime vs single on Tc/d vs beta (median per beta, pooled d)
    betas_pos = sorted(set(r['beta'] for r in rows))
    tc_over_d = np.array([np.median([r['Tc'] / r['d'] for r in rows if r['beta'] == bb]) for bb in betas_pos])
    bx, daic = two_regime_aic(np.array(betas_pos), tc_over_d)
    pw2a = '[0.55,0.85]:' + ('OK' if 0.55 <= a_med <= 0.85 else 'CHECK')
    pw2b = '[2,4]:' + ('OK' if 2 <= b_med <= 4 else 'CHECK')
    pw2c = f'dAIC={daic:.1f} bx={bx:.2f}:' + ('OK' if daic > 4 and 0.1 < bx < 0.4 else 'CHECK')
    print(f"PW2 (a) Tc*eta*b/d={a_med:.3f} {pw2a} | (b) Tc/d(b<=.1)={b_med:.2f} {pw2b} | (c) {pw2c}")

    # PW3: lambda(beta) interior maximum (pooled held-out over d)
    lam_beta = []
    for bb in betas_pos:
        lv = [r['lam'] for r in rows if r['beta'] == bb and r['lam'] is not None]
        lam_beta.append(np.median(lv) if lv else np.nan)
    lam_beta = np.array(lam_beta)
    bstar, daic3, interior = peak_vs_monotone(np.array(betas_pos), lam_beta)
    pw3 = 'CONFIRMED' if (daic3 > 4 and interior) else 'CHECK'
    print(f"PW3 lambda(beta) peak: beta*={bstar:.2f} dAIC={daic3:.1f} interior={interior} -> {pw3}")
    print("    lambda by beta: " + " ".join(f"{bb:.2f}:{lv:+.2f}" for bb, lv in zip(betas_pos, lam_beta)))

    # PW4: IQR(Ta)/Tc ratio  beta<=0.1 vs beta=0.6
    def iqr_over_tc(bsel):
        tas = [r['Ta'] for r in rows if r['beta'] == bsel and r['Ta'] is not None]
        tcs = [r['Tc'] for r in rows if r['beta'] == bsel]
        if len(tas) < 3:
            return np.nan
        return (np.percentile(tas, 75) - np.percentile(tas, 25)) / (np.median(tcs) + 1e-9)
    lo = np.nanmax([iqr_over_tc(b) for b in betas_pos if b <= 0.1])
    ref = iqr_over_tc(0.6)
    ratio = lo / ref if (ref and ref > 1e-9) else np.nan
    pw4 = 'CONFIRMED' if ratio >= 3 else 'CHECK'
    print(f"PW4 IQR(Ta)/Tc  b<=0.1={lo:.3f}  b=0.6={ref:.3f}  ratio={ratio:.2f} -> {pw4}")


def two_regime_aic(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rss1 = np.sum((y - A @ coef) ** 2)
    best = (np.inf, None)
    for bx in x[1:-1]:
        h = np.maximum(0.0, x - bx)
        A2 = np.vstack([np.ones_like(x), x, h]).T
        c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
        rss2 = np.sum((y - A2 @ c2) ** 2)
        if rss2 < best[0]:
            best = (rss2, bx)
    daic = aic(rss1, len(x), 2) - aic(best[0], len(x), 4)
    return (best[1] if best[1] is not None else np.nan), daic


def peak_vs_monotone(x, y):
    mask = np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4:
        return np.nan, 0.0, False
    # quadratic
    cq = np.polyfit(x, y, 2)
    rss_q = np.sum((y - np.polyval(cq, x)) ** 2)
    # linear
    cl = np.polyfit(x, y, 1)
    rss_l = np.sum((y - np.polyval(cl, x)) ** 2)
    daic = aic(rss_l, len(x), 2) - aic(rss_q, len(x), 3)
    vertex = -cq[1] / (2 * cq[0]) if abs(cq[0]) > 1e-9 else np.nan
    interior = bool(cq[0] < 0 and x.min() < vertex < x.max())
    bstar = float(x[np.nanargmax(y)])
    return bstar, daic, interior


if __name__ == '__main__':
    main()
