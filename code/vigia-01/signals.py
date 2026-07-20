"""VIGÍA-01 Signals S1/S2/S3 and the measurement pipeline (Sections 6, 5; C3).

S1 = surprise s_t                              (free, from the write)
S2 = ‖S_t‖_F − ‖S_{t-1}‖_F                     (free, O(d^2))
S3 = PR(S_t) = (Σσ_i²)² / Σσ_i⁴  via SVD       (free at d=64)

Statistic classes (window = 32 everywhere, Section 6):
  LEVEL       — rolling mean; raw rolling variance
  FLUCTUATION — Gaussian-detrended variance, lag-1 autocorrelation, reddening
                (R0.1: Gaussian kernel, bandwidth = window; NEVER EWMA)

Measurement pipeline (C3, windows under A-V5 = T_c-relative):
  derive_windows()   — w_stats, AUROC W, CUSUM baseline from T̃ = median calib T_c.
  auroc_scalars()    — positive = [T_c−W, T_c); negative = [max(P,⌊0.3·T_c⌋), +W);
                       returns None (infeasible) if the windows would cross.
  auroc()            — rank AUROC of positive-vs-negative window scalars.
  choose_orientation — sign chosen on CALIBRATION seeds only (R0.8), frozen.
  placebo_series()   — time-shuffled s_t (rng seed = 999 + run index).
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

WINDOW = 32
NEG_WINDOW = (40, 72)     # early, post-warmup baseline window (Section 5)


# ---------------------------------------------------------------- primitives

def compute_participation_ratio(S: np.ndarray) -> float:
    """PR(S) = (Σσ_i²)² / Σσ_i⁴."""
    sigma = np.linalg.svd(S, compute_uv=False)
    ssq = sigma ** 2
    denom = np.sum(ssq ** 2)
    if denom == 0:
        return 0.0
    return float(np.sum(ssq) ** 2 / denom)


def gaussian_detrend(x: np.ndarray, bandwidth: int = WINDOW) -> np.ndarray:
    """Detrend by subtracting a Gaussian-kernel-smoothed trend (R0.1).

    Kernel std = bandwidth / 3 so the effective support ≈ the analysis window.
    Edges use reflect padding. This is a symmetric Gaussian smoother — NOT EWMA.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return x - np.mean(x)
    sigma = max(bandwidth / 3.0, 1.0)
    half = int(np.ceil(3 * sigma))
    t = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, half, mode='reflect')
    trend = np.convolve(padded, kernel, mode='valid')
    return x - trend


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    x = x - np.mean(x)
    denom = np.sum(x * x)
    if denom == 0:
        return 0.0
    return float(np.sum(x[:-1] * x[1:]) / denom)


def reddening(x: np.ndarray) -> float:
    """Low-frequency power fraction: power in the lowest quartile of |FFT|²."""
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return 0.0
    x = x - np.mean(x)
    p = np.abs(np.fft.rfft(x)) ** 2
    if p.sum() == 0:
        return 0.0
    cut = max(1, len(p) // 4)
    return float(p[:cut].sum() / p.sum())


# ---------------------------------------------------- per-window statistics
# Each takes (segment, bandwidth); bandwidth is the Gaussian detrend bandwidth
# (= w_stats under A-V5) and is ignored by LEVEL statistics.

def _level_mean(w, bw): return float(np.mean(w))
def _level_var(w, bw):  return float(np.var(w))
def _fluct_var(w, bw):  return float(np.var(gaussian_detrend(w, bw)))
def _fluct_ac1(w, bw):  return lag1_autocorr(gaussian_detrend(w, bw))
def _fluct_red(w, bw):  return reddening(gaussian_detrend(w, bw))

# statistic name -> (class, callable)
STATISTICS = {
    'level_mean': ('LEVEL', _level_mean),
    'level_var':  ('LEVEL', _level_var),
    'fluct_var':  ('FLUCTUATION', _fluct_var),
    'fluct_ac1':  ('FLUCTUATION', _fluct_ac1),
    'fluct_red':  ('FLUCTUATION', _fluct_red),
}


def derive_windows(T_tilde: float, P: int = 16) -> Dict[str, object]:
    """A-V5 T_c-relative window geometry from T_tilde = median calibration T_c.

    w_stats = max(8, min(32, floor(0.25*T_tilde)))   (stats window + detrend bw)
    W       = max(4, min(16, floor(0.20*T_tilde)))   (AUROC segment length)
    CUSUM baseline = [4, 4 + max(8, floor(0.20*T_tilde)))
    All PV thresholds are untouched (only estimator geometry scales).
    """
    w_stats = max(8, min(32, int(np.floor(0.25 * T_tilde))))
    W = max(4, min(16, int(np.floor(0.20 * T_tilde))))
    base_len = max(8, int(np.floor(0.20 * T_tilde)))
    return {'w_stats': int(w_stats), 'W': int(W),
            'cusum_baseline': (4, 4 + int(base_len))}


def auroc_scalars(series: np.ndarray, T_c: int, stat: str,
                  W: int, w_stats: int, P: int = 16) -> Optional[Tuple[float, float]]:
    """(positive_scalar, negative_scalar) under A-V5 geometry, or None if the run
    is INFEASIBLE.

    positive = [T_c - W, T_c);  negative = [n0, n0 + W), n0 = max(P, floor(0.3*T_c)).
    Infeasible iff n0 + W > T_c - W (windows would overlap/cross).
    """
    series = np.asarray(series, dtype=float)
    n0 = max(P, int(np.floor(0.3 * T_c)))
    if n0 + W > T_c - W:
        return None
    if T_c > len(series) or T_c - W < 0:
        return None
    pos = series[T_c - W:T_c]
    neg = series[n0:n0 + W]
    if len(pos) < W or len(neg) < W:
        return None
    _, fn = STATISTICS[stat]
    return fn(pos, w_stats), fn(neg, w_stats)


def auroc(pos_vals: np.ndarray, neg_vals: np.ndarray, orientation: int = 1) -> float:
    """Rank AUROC that positive (pre-collapse) > negative (baseline) windows.

    orientation ∈ {+1, -1}: multiply values by the frozen sign before ranking
    (R0.8). Returns 0.5 if either group is empty.
    """
    pos = orientation * np.asarray(pos_vals, dtype=float)
    neg = orientation * np.asarray(neg_vals, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv)) + 1.0
    # tie-correct via average ranks
    order = np.argsort(allv)
    sorted_v = allv[order]
    avg = ranks.astype(float)
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            r = np.mean(np.arange(i + 1, j + 2))
            avg[order[i:j + 1]] = r
        i = j + 1
    r_pos = avg[:len(pos)].sum()
    n1, n2 = len(pos), len(neg)
    u = r_pos - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n2))


def choose_orientation(pos_calib: np.ndarray, neg_calib: np.ndarray) -> int:
    """Freeze the AUROC orientation on CALIBRATION seeds only (R0.8)."""
    return 1 if auroc(pos_calib, neg_calib, 1) >= 0.5 else -1


def placebo_series(surprise: np.ndarray, run_index: int) -> np.ndarray:
    """Time-shuffled s_t through the identical pipeline (rng = 999 + run)."""
    rng = np.random.default_rng(999 + run_index)
    return rng.permutation(np.asarray(surprise, dtype=float))


def test_signals():
    """Self-test for signals.py (Section 3.1.5)."""
    print("Testing signals.py...")
    rng = np.random.default_rng(0)

    # PR of identity_64 == 64; PR of a rank-1 matrix == 1
    assert abs(compute_participation_ratio(np.eye(64)) - 64) < 1e-6
    u = rng.standard_normal(64); v = rng.standard_normal(64)
    assert abs(compute_participation_ratio(np.outer(u, v)) - 1.0) < 1e-6
    print("  ✓ PR(I_64)=64, PR(rank-1)=1")

    # On white noise detrended AC1 ≈ 0
    white = rng.standard_normal(4000)
    ac1 = lag1_autocorr(gaussian_detrend(white))
    assert abs(ac1) < 0.1, f"detrended AC1 on white noise = {ac1}"
    print(f"  ✓ detrended AC1 on white noise ≈ 0 ({ac1:+.3f})")

    # Gaussian detrend removes a linear trend (not EWMA-biased)
    trend = np.linspace(0, 10, 500) + 0.01 * rng.standard_normal(500)
    d = gaussian_detrend(trend)
    assert abs(np.mean(d)) < 0.2 and np.std(d) < np.std(trend)
    print("  ✓ Gaussian detrend removes slow trend")

    # AUROC monotonicity + orientation
    a = auroc(np.array([3, 4, 5, 6.]), np.array([0, 1, 2.]))
    assert a > 0.9, a
    a_flip = auroc(np.array([3, 4, 5, 6.]), np.array([0, 1, 2.]), orientation=-1)
    assert abs(a + a_flip - 1.0) < 1e-9
    o = choose_orientation(np.array([0, 1, 2.]), np.array([3, 4, 5, 6.]))
    assert o == -1
    print("  ✓ AUROC ranks + orientation freeze (R0.8)")

    # Placebo shuffles but preserves the multiset
    s = rng.standard_normal(300)
    p = placebo_series(s, 7)
    assert np.allclose(np.sort(p), np.sort(s)) and not np.allclose(p, s)
    print("  ✓ placebo shuffles s_t deterministically (seed 999+run)")

    print("✓ signals.py self-test PASSED\n")


if __name__ == '__main__':
    test_signals()
