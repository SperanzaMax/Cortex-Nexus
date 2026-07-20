"""
Early-warning indicators (Handoff WS-B2/B3).
Sliding-window statistics on a scalar stream, raw and detrended.
"""
import numpy as np
from scipy import stats


def ewma_detrend(x, alpha=0.1):
    x = np.asarray(x, float)
    e = np.empty_like(x)
    e[0] = x[0]
    for i in range(1, len(x)):
        e[i] = e[i - 1] + alpha * (x[i] - e[i - 1])
    return x - e


def gaussian_detrend(x, bandwidth):
    """Remove slow trend with a Gaussian kernel of s.d. `bandwidth`, keep fluctuations.
    This is the standard EWS detrend (Dakos/Scheffer): bandwidth must be >> fluctuation
    correlation time but << the timescale of the approach to the transition. A fast EWMA
    (alpha=0.1) removes the very long-range correlations that critical slowing produces,
    so it is the wrong tool for detecting CSD -- use this instead."""
    x = np.asarray(x, float)
    n = len(x)
    half = int(max(1, round(3 * bandwidth)))
    t = np.arange(-half, half + 1)
    kern = np.exp(-0.5 * (t / bandwidth) ** 2)
    kern /= kern.sum()
    trend = np.convolve(x, kern, mode='same')
    return x - trend


def _lag1_ac(w):
    if np.std(w) < 1e-12:
        return 0.0
    return float(np.corrcoef(w[:-1], w[1:])[0, 1])


def _reddening(w):
    """Low-frequency power ratio: power in lowest quartile of periodogram / total."""
    w = w - np.mean(w)
    ps = np.abs(np.fft.rfft(w)) ** 2
    if ps.sum() < 1e-30:
        return 0.0
    q = max(1, len(ps) // 4)
    return float(ps[:q].sum() / ps.sum())


def windowed_indicators(x, win=64, detrend=False, alpha=0.1, bandwidth=None, stride=None):
    """Return dict of arrays: variance, cv2, ac1, skew, reddening, centers.
    detrend=False       -> raw series
    detrend='ewma'/True -> subtract fast EWMA (letter convention, alpha)
    detrend='gaussian'  -> subtract slow Gaussian trend (bandwidth s.d.); the correct
                           EWS detrend for detecting critical slowing. If bandwidth is
                           None it defaults to the analysis window `win`."""
    x = np.asarray(x, float)
    if detrend == 'gaussian':
        series = gaussian_detrend(x, bandwidth if bandwidth else win)
    elif detrend:  # True or 'ewma'
        series = ewma_detrend(x, alpha)
    else:
        series = x
    out = dict(variance=[], cv2=[], ac1=[], skew=[], reddening=[], center=[])
    if stride is None:
        stride = max(1, (len(series) - win) // 500)  # cap ~500 windows for tractability
    for start in range(0, len(series) - win + 1, stride):
        w = series[start:start + win]
        wr = x[start:start + win]  # raw for mean in cv2
        var = float(np.var(w))
        mean = float(np.mean(wr))
        out['variance'].append(var)
        out['cv2'].append(var / (mean ** 2 + 1e-12))
        out['ac1'].append(_lag1_ac(w))
        out['skew'].append(float(stats.skew(w)) if np.std(w) > 1e-12 else 0.0)
        out['reddening'].append(_reddening(w))
        out['center'].append(start + win // 2)
    return {k: np.asarray(v) for k, v in out.items()}


def double_well(n_steps=200000, dt=0.01, sigma=0.05, a0=-0.5, a1=0.5, seed=0):
    """
    Overdamped double-well with ramped tilt (Handoff B3).
        x_{t+1} = x_t + dt(-x^3 + x + a_t) + sigma*sqrt(dt)*xi
    Fold at a* = 2/(3 sqrt 3) ~= 0.385.
    Returns (x_trace, a_trace).
    """
    rng = np.random.default_rng(seed)
    x = -1.0  # start in left well
    xs = np.empty(n_steps)
    a_trace = np.linspace(a0, a1, n_steps)
    sq = np.sqrt(dt)
    for i in range(n_steps):
        a = a_trace[i]
        x = x + dt * (-x ** 3 + x + a) + sigma * sq * rng.standard_normal()
        xs[i] = x
    return xs, a_trace


def a_star():
    return 2.0 / (3.0 * np.sqrt(3.0))
