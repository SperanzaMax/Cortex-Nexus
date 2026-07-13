"""Figuras del Experimento 3 (¿momento+olvido (titans) sirven con obsolescencia?).
Adaptado de plots.py. Identidad: fondo oscuro, ámbar #F59E0B = hallazgo clave.
Lee de results_exp3/. Eje Y siempre 0-100."""
import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BG, FG, GRID = '#0D1117', '#E6EDF3', '#21262D'
AMBER = '#F59E0B'
COLORS = {'linear': '#EF4444', 'delta': '#60A5FA', 'titans': AMBER}
NAMES = {'linear': 'Lineal / Hebbiana (acumula)',
         'delta': 'Regla delta (aprende a sobrescribir)',
         'titans': 'Titans-lite (sorpresa + momento + olvido)'}
ORDER = ['linear', 'delta', 'titans']
R = {k: json.load(open(f'results_exp3/{k}.json')) for k in ORDER}

def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(color=GRID, lw=0.6, alpha=0.7)

# ---- Fig: capacidad ----
fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
style(ax)
for k in ORDER:
    c = R[k]['capacity']; xs = sorted(int(i) for i in c)
    ax.plot(xs, [c[str(i)] * 100 for i in xs], '-', color=COLORS[k], lw=2.4,
            marker='o', ms=5, label=NAMES[k])
ax.axvline(16, color=FG, ls=':', lw=1, alpha=0.5)
ax.text(16.5, 8, 'límite de\nentrenamiento', color=FG, fontsize=8, alpha=0.7)
ax.axvline(32, color=AMBER, ls=':', lw=1, alpha=0.5)
ax.text(32.5, 8, 'capacidad teórica\n(d_head = 32)', color=AMBER, fontsize=8, alpha=0.8)
ax.set_xlabel('Pares clave→valor a memorizar (carga)')
ax.set_ylabel('Exactitud de recuerdo (%)')
ax.set_title('Exp3 — Capacidad (entrenado con sobrescritura, MQAR, 117k params)')
ax.set_ylim(0, 104); ax.set_xticks([4, 8, 16, 24, 32, 48, 64])
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=8.5)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig_exp3_capacidad.png', dpi=150, facecolor=BG); plt.close()

# ---- Fig: stream con obsolescencia (hallazgo central de Exp3) ----
fig, ax = plt.subplots(figsize=(7, 4.4), facecolor=BG)
style(ax); ax.grid(axis='x', visible=False)
vals = [R[k]['stream'] * 100 for k in ORDER]
xp = range(len(ORDER))
ax.bar(xp, vals, 0.5, color=[COLORS[k] for k in ORDER])
for x, v in zip(xp, vals):
    ax.text(x, v + 1.5, f'{v:.1f}', ha='center', color=FG, fontsize=10, fontweight='bold')
ax.set_xticks(list(xp)); ax.set_xticklabels(['lineal', 'delta', 'titans'], color=FG)
ax.set_ylabel('Exactitud en claves vigentes (%)'); ax.set_ylim(0, 104)
ax.set_title('Exp3 — Streaming con obsolescencia (A→B→A):\nel olvido adaptativo NO supera a delta', fontsize=11)
plt.tight_layout(); plt.savefig('fig_exp3_stream.png', dpi=150, facecolor=BG); plt.close()
print('figuras exp3 listas')
