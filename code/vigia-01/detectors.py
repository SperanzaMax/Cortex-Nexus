"""VIGÍA-01 detectors: CUSUM + kappa-sigma (Section 6.4, frozen TELAR-02 spec; C3).

CUSUM (6.4):
  C_t = max(0, C_{t-1} + (x_t - mu)/sigma - 0.5)
  mu  = median, sigma = 1.4826 * MAD (floor 0.02), over baseline steps [8, 40].
  threshold h: smallest value in the grid {2, 3, ..., 30} with ZERO alarms
  before 0.5 * median(T_c of calibration seeds). Calibrated on calib seeds,
  evaluated on held-out seeds.
  lead  lambda = (T_c - T_a)/T_c;  no alarm -> lambda = -0.01  (R0.3 sentinel).

kappa-sigma: alarm when x_t exceeds mu + kappa*sigma (baseline mu/sigma); a
simple LEVEL companion to CUSUM. Same lead convention.

NOTE (R0.1): TELAR-02 reference modules are not present on this branch, so these
conventions are implemented from the handoff Section 6.4 text rather than ported
byte-for-byte. Logged as an anomaly for Maxi.
"""

import numpy as np
from typing import List, Tuple, Optional

BASELINE = (8, 40)
CUSUM_GRID = list(range(2, 31))
NO_ALARM_LEAD = -0.01     # R0.3


def baseline_stats(series: np.ndarray, baseline=BASELINE) -> Tuple[float, float]:
    b = np.asarray(series, dtype=float)[baseline[0]:baseline[1]]
    if len(b) == 0:
        return 0.0, 0.02
    mu = float(np.median(b))
    mad = float(np.median(np.abs(b - mu)))
    sigma = max(0.02, 1.4826 * mad)
    return mu, sigma


def cusum_curve(series: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    x = np.asarray(series, dtype=float)
    C = np.zeros(len(x))
    for t in range(len(x)):
        prev = C[t - 1] if t > 0 else 0.0
        C[t] = max(0.0, prev + (x[t] - mu) / sigma - 0.5)
    return C


def first_alarm(curve: np.ndarray, h: float) -> Optional[int]:
    idx = np.argmax(curve > h)
    if curve[idx] > h:
        return int(idx)
    return None


def lead(T_c: int, T_a: Optional[int]) -> float:
    if T_a is None or T_c <= 0:
        return NO_ALARM_LEAD
    return (T_c - T_a) / T_c


def calibrate_cusum_h(calib_series: List[np.ndarray],
                      calib_Tc: List[int],
                      grid=CUSUM_GRID,
                      baseline=BASELINE) -> Optional[int]:
    """Smallest h in the grid with zero alarms before 0.5*median(T_c) (= 0.5*T_tilde),
    across all calibration series. Returns None if no grid value achieves it
    (grid-edge anomaly per Section 11). ``baseline`` is the A-V5 T_c-relative
    CUSUM baseline window.
    """
    if not calib_series:
        return None
    guard = 0.5 * float(np.median(calib_Tc))
    curves = []
    for s in calib_series:
        mu, sigma = baseline_stats(s, baseline)
        curves.append(cusum_curve(s, mu, sigma))
    for h in grid:
        ok = True
        for c in curves:
            ta = first_alarm(c, h)
            if ta is not None and ta < guard:
                ok = False
                break
        if ok:
            return int(h)
    return None


def evaluate_cusum(series: np.ndarray, T_c: int, h: float,
                   baseline=BASELINE) -> Tuple[Optional[int], float, bool]:
    """Run CUSUM on one held-out series with a frozen h. Returns (T_a, lam, fired)."""
    mu, sigma = baseline_stats(series, baseline)
    c = cusum_curve(series, mu, sigma)
    ta = first_alarm(c, h)
    return ta, lead(T_c, ta), (ta is not None)


def kappa_sigma_alarm(series: np.ndarray, kappa: float = 4.0) -> Optional[int]:
    mu, sigma = baseline_stats(series)
    x = np.asarray(series, dtype=float)
    idx = np.argmax(x > mu + kappa * sigma)
    if len(x) and x[idx] > mu + kappa * sigma:
        return int(idx)
    return None


def test_detectors():
    """Self-test for detectors.py (Section 3.1.6)."""
    print("Testing detectors.py...")
    rng = np.random.default_rng(0)

    # Synthetic step-change: flat baseline then a ramp -> positive lead.
    T_c = 90
    series = np.concatenate([rng.normal(0, 0.3, 60), np.linspace(0, 6, 40)])
    calib = [np.concatenate([rng.normal(0, 0.3, 60), np.linspace(0, 6, 40)])
             for _ in range(3)]
    h = calibrate_cusum_h(calib, [T_c] * 3)
    assert h is not None, "CUSUM not calibratable on clean step-change"
    ta, lam, fired = evaluate_cusum(series, T_c, h)
    assert fired and lam > 0, f"expected positive lead, got T_a={ta} lam={lam}"
    print(f"  ✓ step-change detected: h={h}, T_a={ta}, lead={lam:+.3f} (>0)")

    # No-alarm case -> sentinel -0.01 (R0.3)
    flat = rng.normal(0, 0.3, 120)
    ta2, lam2, fired2 = evaluate_cusum(flat, 100, h=30)
    assert not fired2 and lam2 == NO_ALARM_LEAD
    print(f"  ✓ no-alarm sentinel lambda={lam2} (R0.3)")

    # Determinism (R0.5)
    mu, sigma = baseline_stats(series)
    assert np.allclose(cusum_curve(series, mu, sigma), cusum_curve(series, mu, sigma))
    print("  ✓ CUSUM deterministic")

    # kappa-sigma fires on the ramp
    assert kappa_sigma_alarm(series) is not None
    print("  ✓ kappa-sigma fires on ramp")

    print("✓ detectors.py self-test PASSED\n")


if __name__ == '__main__':
    test_detectors()
