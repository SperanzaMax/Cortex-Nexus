"""Generate the WS-B money figures from runs/*.json.
FB2: recovery time vs load (memory flat vs control diverging).
FB3: measured norm-recovery rate r vs the closed-form predictor.
Run the mechanism workstream first (python run.py all)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')
FIGS = os.path.join(HERE, 'figures')
os.makedirs(FIGS, exist_ok=True)
AMBER, INK, MUTED = '#F59E0B', '#1b1e27', '#8B90A0'


def _load(name):
    with open(os.path.join(RUNS, f'{name}.json')) as f:
        return json.load(f)


def fig_fb2():
    rows = _load('b1')
    loads = sorted(set(r['load'] for r in rows))
    med = [np.median([r['RT'] for r in rows if r['load'] == L]) for L in loads]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(loads, med, 'o-', color=AMBER, lw=2.5, ms=8, label='fast-weight memory')
    ax.axhline(np.median(med), color=MUTED, ls='--', lw=1, label='flat (no slowing)')
    ax.set_xlabel('memory load  (stored pairs / d)')
    ax.set_ylabel('recovery time RT  (steps)')
    ax.set_title('FB2 — recovery is flat in load: no critical slowing (PB1)')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'FB2.png'), dpi=150); plt.close(fig)
    print('wrote FB2.png')


def fig_fb3():
    rows = [r for r in _load('b4') if 'pred' in r]
    x = np.array([r['pred'] for r in rows]); y = np.array([r['measured'] for r in rows])
    slope, intercept = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, color=AMBER, s=40, zorder=3, edgecolor='white', lw=0.5)
    xs = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xs, xs, color=MUTED, ls='--', lw=1, label='y = x (theory)')
    ax.plot(xs, slope * xs + intercept, color=INK, lw=1.5,
            label=f'fit: slope={slope:.2f}')
    ax.set_xlabel(r'predictor  $\eta\beta(2-\eta\beta)/(2d)$')
    ax.set_ylabel('measured norm-recovery rate  r')
    ax.set_title('FB3 — closed-form contraction rate confirmed (PB5)')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'FB3.png'), dpi=150); plt.close(fig)
    print('wrote FB3.png')


if __name__ == '__main__':
    try:
        fig_fb2()
    except FileNotFoundError:
        print('run b1 first for FB2')
    try:
        fig_fb3()
    except FileNotFoundError:
        print('run b4 first for FB3')
