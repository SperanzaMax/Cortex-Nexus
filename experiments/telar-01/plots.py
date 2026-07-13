"""Figuras del experimento Telar. Identidad: fondo oscuro, ámbar #F59E0B = hallazgo clave."""
import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BG, FG, GRID = '#0D1117', '#E6EDF3', '#21262D'
AMBER = '#F59E0B'
COLORS = {'softmax': '#9CA3AF', 'linear': '#EF4444', 'delta': '#60A5FA', 'titans': AMBER}
NAMES = {'softmax': 'Atención softmax (almacena todo, O(n²))',
         'linear': 'Lineal / Hebbiana (acumula)',
         'delta': 'Regla delta (aprende a sobrescribir)',
         'titans': 'Titans-lite (sorpresa + momento + olvido)'}
R = {k: json.load(open(f'results/{k}.json')) for k in COLORS}

def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(color=GRID, lw=0.6, alpha=0.7)

# ---- Fig 1: capacidad ----
fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
style(ax)
for k in ['softmax', 'linear', 'delta', 'titans']:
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
ax.set_title('¿Cuánto recuerda cada regla de escritura? — MQAR, 117k params, 1 CPU')
ax.set_ylim(0, 104); ax.set_xticks([4, 8, 16, 24, 32, 48, 64])
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=8.5)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig1_capacidad.png', dpi=150, facecolor=BG); plt.close()

# ---- Fig 2: sobrescritura ----
fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=BG)
style(ax); ax.grid(axis='x', visible=False)
ks = ['softmax', 'linear', 'delta', 'titans']
upd = [R[k]['overwrite']['updated'] * 100 for k in ks]
unt = [R[k]['overwrite']['untouched'] * 100 for k in ks]
xp = range(len(ks))
ax.bar([x - 0.2 for x in xp], upd, 0.38, color=[COLORS[k] for k in ks], label='claves actualizadas')
ax.bar([x + 0.2 for x in xp], unt, 0.38, color=GRID, edgecolor=FG, lw=0.5, label='claves intactas')
for x, v in zip(xp, upd):
    ax.text(x - 0.2, v + 1.5, f'{v:.0f}', ha='center', color=FG, fontsize=9)
ax.set_xticks(list(xp)); ax.set_xticklabels(['softmax\n(NoPE)', 'lineal', 'delta', 'titans'], color=FG)
ax.set_ylabel('Exactitud (%)'); ax.set_ylim(0, 108)
ax.set_title('Probe de sobrescritura (OOD): "la clave K ahora vale V₂"')
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=8.5)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig2_sobrescritura.png', dpi=150, facecolor=BG); plt.close()

# ---- Fig 3: sorpresa ----
fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=BG)
style(ax); ax.grid(axis='x', visible=False)
groups = ['primera', 'rep_igual', 'rep_nuevo']
glabels = ['primera vez', 'repetida\n(mismo valor)', 'repetida\n(valor nuevo)']
w = 0.26
for i, k in enumerate(['linear', 'delta', 'titans']):
    s = R[k]['surprise']
    ax.bar([x + (i - 1) * w for x in range(3)], [s[g] for g in groups], w,
           color=COLORS[k], label=k)
ax.set_xticks(range(3)); ax.set_xticklabels(glabels, color=FG)
ax.set_ylabel('‖v − S·k‖  (error de predicción al escribir)')
ax.set_title('La sorpresa como señal de escritura (última capa)')
leg = ax.legend(facecolor=BG, edgecolor=GRID, fontsize=9)
for t in leg.get_texts(): t.set_color(FG)
plt.tight_layout(); plt.savefig('fig3_sorpresa.png', dpi=150, facecolor=BG); plt.close()
print('figuras listas')
