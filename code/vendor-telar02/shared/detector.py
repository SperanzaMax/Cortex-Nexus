"""
Detector D-1 (Handoff Section 2, normative-if-absent).
Burn-in 1-5, baseline 6..ceil(0.25 d) -> (mu_b, sigma_b).
EWMA alpha=0.1, alarm when EWMA > mu_b + 4 sigma_b for 5 consecutive steps.
Cooldown 64 before re-arm.
"""
import numpy as np


def calibrate_threshold(s_hist, d, burnin=5, k_sigma=4.0):
    """Fit (mu_b, sigma_b, threshold) from the baseline window."""
    base_end = int(np.ceil(0.25 * d))
    base = np.asarray(s_hist[burnin:base_end])
    if len(base) < 2:
        base = np.asarray(s_hist[:max(2, base_end)])
    mu_b = float(np.mean(base))
    sig_b = float(np.std(base))
    return mu_b, sig_b, mu_b + k_sigma * sig_b


def run_detector(s_hist, threshold, alpha=0.1, hold=5, mu_init=None):
    """
    Return first alarm step (1-indexed) or None.
    EWMA over s_hist; alarm when EWMA > threshold for `hold` consecutive steps.
    """
    ewma = float(s_hist[0]) if mu_init is None else float(mu_init)
    above = 0
    for i, s in enumerate(s_hist):
        ewma = ewma + alpha * (s - ewma)
        if ewma > threshold:
            above += 1
            if above >= hold:
                return i + 1  # 1-indexed
        else:
            above = 0
    return None


def detector_all_alarms(s_hist, threshold, alpha=0.1, hold=5, cooldown=64):
    """All alarm steps (for WS-C periodic-matching). 1-indexed."""
    ewma = float(s_hist[0])
    above = 0
    alarms = []
    cool = 0
    for i, s in enumerate(s_hist):
        ewma = ewma + alpha * (s - ewma)
        if cool > 0:
            cool -= 1
            continue
        if ewma > threshold:
            above += 1
            if above >= hold:
                alarms.append(i + 1)
                cool = cooldown
                above = 0
        else:
            above = 0
    return alarms
