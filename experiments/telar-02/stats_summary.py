"""Aggregate point estimates + bootstrap CIs and write CSVs for the return package."""
import os, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MECH = os.path.join(HERE, 'telar-02-mechanism', 'runs')
BETA = os.path.join(HERE, 'telar-02-beta', 'runs')
OUT = os.path.join(HERE, 'aggregates')
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def boot_ci(x, fn, n=10000):
    x = np.asarray(x, float)
    vals = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(fn(x)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load(p):
    with open(p) as f:
        return json.load(f)


summary = {}

# R1 / PB1
b1 = load(os.path.join(MECH, 'b1.json'))
rt025 = [r['RT'] for r in b1 if r['load'] == 0.25]
rt09 = [r['RT'] for r in b1 if r['load'] == 0.9]
ratios = np.array(rt09, float)[:, None] / (np.array(rt025, float)[None, :] + 1e-9)
summary['PB1_RT_ratio'] = dict(value=float(np.median(rt09) / np.median(rt025)))
# tau(r,f) flatness
loads = sorted(set(r['load'] for r in b1))
rmed = [np.median([x['r'] for x in b1 if x['load'] == L and np.isfinite(x['r'])]) for L in loads]
from scipy.stats import kendalltau
tau_rf, _ = kendalltau(loads, rmed)
summary['PB5_tau_r_load'] = dict(value=float(tau_rf))

# R4 / PB5 slope
b4 = [r for r in load(os.path.join(MECH, 'b4.json')) if 'pred' in r]
x = np.array([r['pred'] for r in b4]); y = np.array([r['measured'] for r in b4])
def slope_fn(idx=None):
    xx, yy = (x, y) if idx is None else (x[idx], y[idx])
    return np.polyfit(xx, yy, 1)[0]
sl = np.polyfit(x, y, 1)[0]
bs = [np.polyfit(x[i], y[i], 1)[0] for i in [rng.integers(0, len(x), len(x)) for _ in range(5000)]]
summary['PB5_slope'] = dict(value=float(sl), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])

# R3 / PB2
b2 = load(os.path.join(MECH, 'b2.json'))[0]
summary['PB2'] = dict(auroc_raw=b2['auroc_raw'], auroc_det=b2['auroc_det'], auroc_cv2=b2['auroc_cv2'])
summary['PB3_frac'] = {k: b2[k] for k in b2 if k.startswith('frac_')}

# R5 / PW
wsa = load(os.path.join(BETA, 'wsa_prime.json'))
betas = sorted(set(r['beta'] for r in wsa))
# PW2a
a_vals = [(r['Tc'] - ((np.ceil(r['d']/2)+1)/2)) * r['beta'] / r['d'] for r in wsa if 0.4 <= r['beta'] <= 1.0]
summary['PW2a'] = dict(value=float(np.median(a_vals)),
                       ci=list(boot_ci(a_vals, np.median)[1:]))
b_vals = [r['Tc'] / r['d'] for r in wsa if r['beta'] <= 0.1]
summary['PW2b'] = dict(value=float(np.median(b_vals)), ci=list(boot_ci(b_vals, np.median)[1:]))
# lambda by beta
lam_by = {}
for bb in betas:
    lv = [r['lam'] for r in wsa if r['beta'] == bb and r['lam'] is not None]
    lam_by[bb] = dict(median=float(np.median(lv)), n=len(lv))
summary['PW3_lambda_by_beta'] = lam_by
summary['PW3_valley_beta'] = float(min(lam_by, key=lambda k: lam_by[k]['median']))

# R6 / PW5
obs = load(os.path.join(MECH, 'obsolescence.json'))
b1o = [r['lam'] for r in obs if r['beta'] == 1.0 and r['lam'] is not None]
summary['PW5'] = dict(frac_pos=float(np.mean([v > 0 for v in b1o])),
                      median_lambda_b1=float(np.median(b1o)))

with open(os.path.join(OUT, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

# CSVs
def dump_csv(name, rows):
    if not rows:
        return
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

dump_csv('R1_b1.csv', b1)
dump_csv('R4_b4.csv', [r for r in load(os.path.join(MECH, 'b4.json')) if 'pred' in r])
dump_csv('R5_wsa_prime.csv', [{k: v for k, v in r.items()} for r in wsa])
dump_csv('R6_obsolescence.csv', obs)

print(json.dumps(summary, indent=2))
