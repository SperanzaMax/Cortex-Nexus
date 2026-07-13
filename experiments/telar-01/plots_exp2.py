"""Figuras del Experimento 2 (¿el fallo de softmax en sobrescritura es de la atención o de
NoPE?). Adaptado de plots.py. Identidad: fondo oscuro, ámbar #F59E0B = hallazgo clave.
Lee de results_exp2/. Eje Y siempre 0-100."""
import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BG, FG, GRID = '#0D1117', '#E6EDF3', '#21262D'
AMBER = '#F59E0B'
COLORS = {'softmax': '#9CA3AF', 'softmax_rope': AMBER, 'delta': '#60A5FA'}
NAMES = {'softmax': 'Atención softmax (NoPE, O(n²))',
         'softmax_rope': 'Atención softmax + RoPE',
         'delta': 'Regla delta (aprende a sobrescribir)'}
ORDER = ['softmax', 'softmax_rope', 'delta']
R = {k: json.load(open(f'results_exp2/{k}.json')) for k in ORDER}

def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(color=GRID, lw=0.6, alpha=0.7)

# ---- Fig: capacidad (entrenado con sobrescritura EN distribución) ----
fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
style(ax)
for k in ORDER:
    c = R[k]['capacity']; xs = sorted(int(i) for i in c)
    ls = '--' if k == 'softmax' else '-'
    ax.plot(xs, [c[str(i)] * 100 for i in xs], ls, color=COLORS[k], lw=2.4,
            marker='o', ms=5, label=NAMES[k])
ax.axvline(16, color=FG, ls=':', lw=1, alpha=0.5)
ax.text(16.5, 8, 'límite de\nentrenamiento', color=FG, fontsize=8, alpha=0.7)
ax.axvline(32, color=AMBER, ls=':', lw=1, alpha=0.5)
ax.text(32.5, 8, 'capacidad teórica\n(d_head = 32)', color=AMBER, fontsize=8, alpha=0.8)
ax.set_xlabel('Pares clave→valor a memorizar (carga)')
ax.set_ylabel('Exactitud de recuerdo (%)')
ax.set_title('Exp2 — Capacidad tras entrenar CON sobrescritura (MQAR, 117k params)')
ax.set_ylim(0, 104); ax.set_xticks([4, 8, 16, 24, 32, 48, 64])
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=8.5)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig_exp2_capacidad.png', dpi=150, facecolor=BG); plt.close()

# ---- Fig: sobrescritura EN distribución ----
fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=BG)
style(ax); ax.grid(axis='x', visible=False)
upd = [R[k]['overwrite']['updated'] * 100 for k in ORDER]
unt = [R[k]['overwrite']['untouched'] * 100 for k in ORDER]
xp = range(len(ORDER))
ax.bar([x - 0.2 for x in xp], upd, 0.38, color=[COLORS[k] for k in ORDER], label='claves actualizadas')
ax.bar([x + 0.2 for x in xp], unt, 0.38, color=GRID, edgecolor=FG, lw=0.5, label='claves intactas')
for x, v in zip(xp, upd):
    ax.text(x - 0.2, v + 1.5, f'{v:.0f}', ha='center', color=FG, fontsize=9)
ax.axhline(48.3, color='#EF4444', ls='--', lw=1.2, alpha=0.8)
ax.text(2.35, 50, 'softmax en Exp1\n(48.3%, OOD)', color='#EF4444', fontsize=7.5, ha='right', va='bottom')
ax.set_xticks(list(xp)); ax.set_xticklabels(['softmax\n(NoPE)', 'softmax\n+RoPE', 'delta'], color=FG)
ax.set_ylabel('Exactitud (%)'); ax.set_ylim(0, 108)
ax.set_title('Exp2 — Sobrescritura ya EN distribución: el 48.3% de Exp1 era artefacto')
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=8.5)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig_exp2_sobrescritura.png', dpi=150, facecolor=BG); plt.close()
print('figuras exp2 listas')
