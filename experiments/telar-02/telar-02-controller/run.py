"""
WS-C -- from detector to controller (Handoff Section 5).
GATED BY G4: do not interpret these results until WS-A's detector calibration
(Gate G4) is resolved with the reasoning layer. The code runs regardless so the
pipeline is ready once the detector is settled.

Arms: BASE, C-DECAY, C-BANK, C-ETA, C-ORACLE, PERIODIC-DECAY, PERIODIC-BANK.
Objectives: Recency-AUC (primary), Uniform-AUC (secondary).

Usage: python run.py [--quick]
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
from sim_core import SIM1  # noqa
from detector import calibrate_threshold  # noqa
from stats_utils import wilcoxon_paired, holm_bonferroni  # noqa

RUNS = os.path.join(os.path.dirname(__file__), 'runs')
os.makedirs(RUNS, exist_ok=True)
QUICK = '--quick' in sys.argv
N_SEEDS = 5 if QUICK else 20
D, ETA, BETA, SIGMA = 64, 1.0, 1.0, 0.05
T = 800 if QUICK else 2000


class Memory:
    """Streaming fast-weight memory with intervention hooks and banking."""
    def __init__(self, d, eta, beta, sigma, seed):
        self.d, self.eta, self.beta, self.sigma = d, eta, beta, sigma
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((d, d))
        self.banks = []
        self.recent = []   # list of (k, v) recent pairs for recency query
        self.past = []      # all (k, v) for uniform query

    def _unit(self):
        x = self.rng.standard_normal(self.d); return x / np.linalg.norm(x)

    def write(self, k, v):
        pred = self.W @ k
        s = float(np.linalg.norm(v - pred))
        self.W += self.eta * np.outer(v - self.beta * pred, k)
        return s

    def gen(self):
        k = self._unit(); v = self._unit()
        if self.sigma > 0:
            v = v + self.sigma * self.rng.standard_normal(self.d) / np.sqrt(self.d)
            v /= np.linalg.norm(v)
        return k, v

    def _read(self, k):
        best = self.W @ k
        for B in self.banks:
            cand = B @ k
            if np.linalg.norm(cand) > np.linalg.norm(best):
                best = cand
        return best

    def recency_score(self, m):
        if len(self.recent) == 0:
            return 0.0
        pairs = self.recent[-m:]
        acc = 0.0
        for k, v in pairs:
            pk = self._read(k)
            acc += float(np.dot(pk, v) / ((np.linalg.norm(pk) * np.linalg.norm(v)) + 1e-12))
        return acc / len(pairs)

    def uniform_score(self, n):
        if len(self.past) == 0:
            return 0.0
        idx = self.rng.integers(0, len(self.past), min(n, len(self.past)))
        acc = 0.0
        for i in idx:
            k, v = self.past[i]
            pk = self._read(k)
            acc += float(np.dot(pk, v) / ((np.linalg.norm(pk) * np.linalg.norm(v)) + 1e-12))
        return acc / len(idx)


def simulate(arm, seed, threshold=None, oracle_step=None, periodic=None):
    m = Memory(D, ETA, BETA, SIGMA, seed)
    ewma, above, cool = None, 0, 0
    rec_scores, uni_scores = [], []
    for t in range(1, T + 1):
        k, v = m.gen()
        s = m.write(k, v)
        m.recent.append((k, v)); m.past.append((k, v))
        if len(m.recent) > D:
            m.recent.pop(0)
        # detector
        fire = False
        if threshold is not None:
            ewma = s if ewma is None else ewma + 0.1 * (s - ewma)
            if cool > 0:
                cool -= 1
            elif ewma > threshold:
                above += 1
                if above >= 5:
                    fire = True; above = 0; cool = 64
            else:
                above = 0
        if arm == 'C-ORACLE' and oracle_step is not None and t == oracle_step:
            fire = True
        if periodic is not None and t % periodic == 0:
            fire = True
        # act
        if fire:
            if arm in ('C-DECAY', 'PERIODIC-DECAY', 'C-ORACLE'):
                m.W *= (1 - 0.2)
            elif arm in ('C-BANK', 'PERIODIC-BANK'):
                m.banks.append(m.W.copy()); m.W = np.zeros((D, D))
            elif arm == 'C-ETA':
                m.eta = max(0.125, m.eta / 2)
        if t % 10 == 0:
            rec_scores.append(m.recency_score(D // 4))
            uni_scores.append(m.uniform_score(32))
    return float(np.mean(rec_scores)), float(np.mean(uni_scores))


def main():
    # calibrate threshold from BASE runs' baseline
    thr = np.median([calibrate_threshold(
        np.asarray(SIM1(d=D, eta=ETA, beta=BETA, sigma=SIGMA, seed=s).run(200)[0]), D)[2]
        for s in range(N_SEEDS)])
    # measure median inter-alarm interval for periodic matching
    period = 40  # default; refined below from triggered arm
    results = {a: dict(rec=[], uni=[]) for a in
               ['BASE', 'C-DECAY', 'C-BANK', 'C-ETA', 'C-ORACLE',
                'PERIODIC-DECAY', 'PERIODIC-BANK']}
    for seed in range(N_SEEDS):
        for arm in ['BASE', 'C-DECAY', 'C-BANK', 'C-ETA', 'C-ORACLE']:
            th = None if arm == 'BASE' else thr
            ost = int(0.6 * T) if arm == 'C-ORACLE' else None
            rec, uni = simulate(arm, seed, threshold=th, oracle_step=ost)
            results[arm]['rec'].append(rec); results[arm]['uni'].append(uni)
        for arm in ['PERIODIC-DECAY', 'PERIODIC-BANK']:
            rec, uni = simulate(arm, seed, periodic=period)
            results[arm]['rec'].append(rec); results[arm]['uni'].append(uni)

    with open(os.path.join(RUNS, 'controller.json'), 'w') as f:
        json.dump({a: {k: v for k, v in d.items()} for a, d in results.items()}, f, indent=2)

    base_rec = np.array(results['BASE']['rec'])
    print("[C] GATED BY G4 -- interpret only after detector calibration is resolved.")
    for arm in ['C-DECAY', 'C-BANK', 'C-ETA', 'C-ORACLE']:
        arm_rec = np.array(results[arm]['rec'])
        delta = 100 * (np.mean(arm_rec) - np.mean(base_rec)) / (abs(np.mean(base_rec)) + 1e-9)
        print(f"[C] {arm:14s} Recency delta vs BASE = {delta:+.1f}%")
    # PC1 timing: triggered vs periodic
    for trig, per in [('C-DECAY', 'PERIODIC-DECAY'), ('C-BANK', 'PERIODIC-BANK')]:
        w = wilcoxon_paired(results[trig]['rec'], results[per]['rec'], n_boot=2000)
        print(f"[C] PC1 {trig} vs {per}: median delta={w['median']:+.4f} p={w['p']:.3f}")


if __name__ == '__main__':
    main()
