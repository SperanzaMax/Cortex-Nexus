"""
SIM-1 — Canonical simulator for TELAR-02.
Linear fast-weight associative memory (delta rule).
Normative where the letter is silent (Handoff Section 2).

State W in R^{d x d}. Stream of (k_t, v_t), unit-sphere keys/values.
    s_t = || v_t - W_{t-1} k_t ||        (surprise, pre-write)
    W_t = W_{t-1} + eta (v_t - beta W_{t-1} k_t) k_t^T
"""
import numpy as np

SIM1_DEFAULTS = dict(d=64, eta=1.0, beta=1.0, sigma=0.05, T=2000)


class SIM1:
    def __init__(self, d=64, eta=1.0, beta=1.0, sigma=0.05, seed=0):
        self.d = int(d)
        self.eta = float(eta)
        self.beta = float(beta)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((self.d, self.d))
        self.t = 0
        self.probe_n = int(np.ceil(self.d / 2))
        self.probes_k = []      # first probe_n keys
        self.probes_v = []      # first probe_n values
        self.s_hist = []        # surprise per step
        self.r_hist = []        # recall per step

    def _unit(self):
        x = self.rng.standard_normal(self.d)
        return x / np.linalg.norm(x)

    def _noisy_value(self):
        v = self._unit()
        if self.sigma > 0:
            xi = self.rng.standard_normal(self.d) / np.sqrt(self.d)
            v = v + self.sigma * xi
            v = v / np.linalg.norm(v)
        return v

    def step(self):
        """Advance one step. Returns (surprise, recall)."""
        k = self._unit()
        v = self._noisy_value()
        pred = self.W @ k
        s = float(np.linalg.norm(v - pred))
        # write
        self.W += self.eta * np.outer(v - self.beta * pred, k)
        self.t += 1
        # store probe (first probe_n)
        if len(self.probes_k) < self.probe_n:
            self.probes_k.append(k.copy())
            self.probes_v.append(v.copy())
        # recall over probe set
        r = self._recall()
        self.s_hist.append(s)
        self.r_hist.append(r)
        return s, r

    def _recall(self):
        if not self.probes_k:
            return 1.0
        acc = 0.0
        for ki, vi in zip(self.probes_k, self.probes_v):
            pk = self.W @ ki
            denom = (np.linalg.norm(pk) * np.linalg.norm(vi)) + 1e-12
            acc += float(np.dot(pk, vi) / denom)
        return acc / len(self.probes_k)

    def run(self, T):
        for _ in range(T):
            self.step()
        return np.asarray(self.s_hist), np.asarray(self.r_hist)


def collapse_time(r_hist, thresh=0.5, consec=10):
    """T_c = first t where recall < thresh for `consec` consecutive steps.
    Returns 1-indexed step, or None."""
    r = np.asarray(r_hist)
    run = 0
    for i, val in enumerate(r):
        if val < thresh:
            run += 1
            if run >= consec:
                return i - consec + 2  # 1-indexed first step of the run
        else:
            run = 0
    return None
