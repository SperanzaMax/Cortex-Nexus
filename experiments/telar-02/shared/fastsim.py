"""Vectorized SIM-1 inner loop (fast recall) for the heavy WS-A' / R6 grids.
Returns surprise and recall streams; supports early stop after collapse."""
import numpy as np


def _unit(rng, d):
    x = rng.standard_normal(d)
    return x / np.linalg.norm(x)


def fast_run(d, eta, beta, sigma, seed, T, probe_n=None, stop_after_collapse=30):
    if probe_n is None:
        probe_n = int(np.ceil(d / 2))
    rng = np.random.default_rng(seed)
    W = np.zeros((d, d))
    Kmat = np.zeros((d, probe_n))
    Vmat = np.zeros((d, probe_n))
    p = 0
    s_hist = np.empty(T)
    r_hist = np.empty(T)
    Vnorm = np.ones(probe_n)
    below = 0
    Tc = None
    used = T
    for t in range(T):
        k = _unit(rng, d)
        v = _unit(rng, d)
        if sigma > 0:
            v = v + sigma * rng.standard_normal(d) / np.sqrt(d)
            v /= np.linalg.norm(v)
        pred = W @ k
        s_hist[t] = np.linalg.norm(v - pred)
        W += eta * np.outer(v - beta * pred, k)
        if p < probe_n:
            Kmat[:, p] = k
            Vmat[:, p] = v
            Vnorm[p] = np.linalg.norm(v)
            p += 1
        # vectorized recall over stored probes
        P = W @ Kmat[:, :p]                       # d x p
        num = np.einsum('ij,ij->j', P, Vmat[:, :p])
        den = np.linalg.norm(P, axis=0) * Vnorm[:p] + 1e-12
        r = float(np.mean(num / den))
        r_hist[t] = r
        if Tc is None:
            if r < 0.5:
                below += 1
                if below >= 10:
                    Tc = t - 8              # 1-indexed-ish first step of the run
            else:
                below = 0
        elif t >= Tc + stop_after_collapse:
            used = t + 1
            break
    return s_hist[:used], r_hist[:used], Tc


def probe_mean_time(d):
    """Mean write-time index of the probe set (first ceil(d/2) steps)."""
    pn = int(np.ceil(d / 2))
    return (pn + 1) / 2.0
