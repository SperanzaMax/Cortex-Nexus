"""Generate FB1, FB4 (mechanism) and PW-F1..PW-F5 (WS-A'/R6) from runs/*.json.
Run R1-R6 first. Outputs into telar-02-mechanism/figures and telar-02-beta/figures."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MECH = os.path.join(HERE, 'telar-02-mechanism')
BETA = os.path.join(HERE, 'telar-02-beta')
AMBER, INK, MUTED, BLUE = '#F59E0B', '#1b1e27', '#8B90A0', '#3B6EA5'
for p in (os.path.join(MECH, 'figures'), os.path.join(BETA, 'figures')):
    os.makedirs(p, exist_ok=True)


def load(path):
    with open(path) as f:
        return json.load(f)


# ---------- FB1: 4-indicator panel, memory vs control ----------
def fig_fb1():
    mem = load(os.path.join(MECH, 'runs', 'b2_traj.json'))
    ctl = load(os.path.join(MECH, 'runs', 'b3_traj.json'))
    keys = ['variance', 'ac1', 'reddening', 'skew']
    titles = ['variance', 'lag-1 autocorr', 'reddening', 'skewness']
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    x = np.linspace(0, 1, 100)
    for ax, k, ti in zip(axes, keys, titles):
        if k in ctl:
            yc = np.array(ctl[k]); yc = (yc - yc.min()) / (np.ptp(yc) + 1e-12)
            ax.plot(x, yc, color=BLUE, lw=2.2, label='control (fold)')
        if k in mem:
            ym = np.array(mem[k]); ym = (ym - ym.min()) / (np.ptp(ym) + 1e-12)
            ax.plot(x, ym, color=AMBER, lw=2.2, label='memory')
        ax.set_title(ti, fontsize=11)
        ax.set_xlabel('normalized time to transition')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('FB1 — detrended EWS indicators rise in the fold control but FALL (anti-CSD) in the memory (PB3)',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(MECH, 'figures', 'FB1.png'), dpi=150); plt.close(fig)
    print('wrote FB1.png')


# ---------- FB4: AUROC bars ----------
def fig_fb4():
    d = load(os.path.join(MECH, 'runs', 'b2.json'))[0]
    vals = [d['auroc_raw'], d['auroc_det'], d['auroc_cv2']]
    labels = ['raw\nvariance', 'detrended\nvariance', 'CV²']
    colors = [AMBER, MUTED, MUTED]
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.bar(labels, vals, color=colors, edgecolor='white')
    ax.axhline(0.8, color=AMBER, ls='--', lw=1, label='0.8 (warn)')
    ax.axhline(0.6, color=MUTED, ls='--', lw=1, label='0.6 (silent)')
    ax.axhline(0.5, color='#ccc', ls=':', lw=1)
    ax.set_ylabel('early-warning AUROC'); ax.set_ylim(0, 1)
    ax.set_title('FB4 — only mean-level (raw) variance warns (PB2)')
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(MECH, 'figures', 'FB4.png'), dpi=150); plt.close(fig)
    print('wrote FB4.png')


# ---------- WS-A' figures ----------
def _wsa():
    return load(os.path.join(BETA, 'runs', 'wsa_prime.json'))


def fig_pwf1():
    rows = _wsa()
    pts = {}
    for r in rows:
        if r['beta'] <= 1e-9 or r['r2'] < 0.8 or not np.isfinite(r['T_s']):
            continue
        pts.setdefault((r['d'], r['beta']), []).append(r['T_s'])
    x, y = [], []
    for (d, b), v in pts.items():
        x.append(r_pred(d, b)); y.append(np.median(v))
    x, y = np.array(x), np.array(y)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.scatter(x, y, color=AMBER, s=30, edgecolor='white', lw=0.4)
    if len(x) > 2:
        s, b = np.polyfit(x, y, 1)
        xs = np.linspace(0, x.max() * 1.05, 30)
        ax.plot(xs, s * xs + b, color=INK, lw=1.5, label=f'slope={s:.2f}')
        ax.legend(frameon=False)
    ax.set_xlabel(r'predictor  $d/(\eta\beta(2-\eta\beta))$')
    ax.set_ylabel('measured surprise timescale  $T_s$')
    ax.set_title('PW-F1 — surprise clock vs prediction (PW1)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(BETA, 'figures', 'PW-F1.png'), dpi=150); plt.close(fig)
    print('wrote PW-F1.png')


def r_pred(d, beta, eta=1.0):
    denom = eta * beta * (2 - eta * beta)
    return d / denom if denom > 1e-9 else np.nan


def fig_pwf2():
    rows = _wsa()
    betas = sorted(set(r['beta'] for r in rows))
    y = [np.median([r['Tc'] / r['d'] for r in rows if r['beta'] == b]) for b in betas]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(betas, y, 'o-', color=AMBER, lw=2, ms=6)
    ax.axvspan(0, 0.15, color=BLUE, alpha=0.08)
    ax.axvspan(0.35, 1.0, color=AMBER, alpha=0.06)
    ax.text(0.02, max(y) * 0.9, 'saturation-free\n$T_c/d\\in[2,4]$', fontsize=8, color=BLUE)
    ax.text(0.6, max(y) * 0.7, '$T_c\\,\\eta\\beta/d\\approx$const', fontsize=9, color='#b5790a')
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$T_c / d$')
    ax.set_title('PW-F2 — collapse clock: two regimes (PW2)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(BETA, 'figures', 'PW-F2.png'), dpi=150); plt.close(fig)
    print('wrote PW-F2.png')


def fig_pwf3():
    rows = _wsa()
    betas = sorted(set(r['beta'] for r in rows))
    lam = [np.median([r['lam'] for r in rows if r['beta'] == b and r['lam'] is not None]) for b in betas]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(betas, lam, 'o-', color=AMBER, lw=2, ms=6)
    bmin = betas[int(np.argmin(lam))]
    ax.axvline(bmin, color=MUTED, ls='--', lw=1, label=f'valley β≈{bmin:.2f}')
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'held-out lead  $\lambda=(T_c-T_a)/T_c$')
    ax.set_title('PW-F3 — lead is a valley, not a peak (PW3 refuted)')
    ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(BETA, 'figures', 'PW-F3.png'), dpi=150); plt.close(fig)
    print('wrote PW-F3.png')


def fig_pwf4():
    rows = _wsa()
    betas = sorted(set(r['beta'] for r in rows))
    iqr = []
    for b in betas:
        tas = [r['Ta'] for r in rows if r['beta'] == b and r['Ta'] is not None]
        tcs = [r['Tc'] for r in rows if r['beta'] == b]
        iqr.append((np.percentile(tas, 75) - np.percentile(tas, 25)) / (np.median(tcs) + 1e-9)
                   if len(tas) > 3 else np.nan)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(betas, iqr, 'o-', color=AMBER, lw=2, ms=6)
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'IQR($T_a$) / $T_c$')
    ax.set_title('PW-F4 — alarm-timing dispersion vs β (PW4)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(BETA, 'figures', 'PW-F4.png'), dpi=150); plt.close(fig)
    print('wrote PW-F4.png')


def fig_pwf5():
    tr = load(os.path.join(MECH, 'runs', 'obsolescence_trace.json'))
    s = np.array(tr['s']); r = np.array(tr['r'])
    t = np.arange(len(s))
    fig, ax1 = plt.subplots(figsize=(7, 3.8))
    ax1.plot(t, s, color=AMBER, lw=1.3, label='surprise')
    ax1.set_ylabel('surprise', color='#b5790a'); ax1.set_xlabel('step')
    ax2 = ax1.twinx()
    ax2.plot(t, r, color=INK, lw=1.6, label='recall')
    ax2.set_ylabel('recall'); ax2.axhline(0.5, color=MUTED, ls=':', lw=1)
    ax1.axvline(tr['Ta'], color=AMBER, lw=1.5, ls='-', label='alarm')
    ax1.axvline(tr['Tc'], color=INK, lw=1.2, ls='--', label='collapse')
    ax1.set_title(f"PW-F5 — obsolescence stream, β=1: alarm at {tr['Ta']} precedes collapse {tr['Tc']} (PW5)")
    ax1.spines[['top']].set_visible(False); ax2.spines[['top']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(MECH, 'figures', 'PW-F5.png'), dpi=150); plt.close(fig)
    print('wrote PW-F5.png')


if __name__ == '__main__':
    for fn in (fig_fb1, fig_fb4, fig_pwf1, fig_pwf2, fig_pwf3, fig_pwf4, fig_pwf5):
        try:
            fn()
        except FileNotFoundError as e:
            print('skip', fn.__name__, '-', e)
