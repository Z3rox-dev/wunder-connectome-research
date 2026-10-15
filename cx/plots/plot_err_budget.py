"""One chart: share of metric weight vs share of residual error per situation (t0, best single model BG6; numbers from err_budget.py)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
SURF, INK, INK2, GRID, BLUE, ORANGE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'
rows = [('Tick grande, book fermo da >50 righe,\nesito "guadagno" (UP)', 6.4, 21.2), ('Tick grande, book fermo da >50 righe,\nesito "perdita grande" (DOWN)', 11.1, 15.8),
        ('Tick grande, book fermo da >50 righe,\naltri esiti', 5.5, 1.8), ('Tick grande, subito dopo un cambio\ndi quotazione (≤10 righe)', 10.2, 8.9),
        ('Altri regimi, book fermo da >50 righe', 8.5, 7.6), ('Altri regimi, subito dopo un cambio\ndi quotazione (≤10 righe)', 31.2, 16.1)]
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11, 'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK, 'axes.edgecolor': GRID})
fig, a = plt.subplots(figsize=(12, 6.4)); y = np.arange(len(rows))[::-1]; h = 0.36
a.barh(y + h / 2, [r[1] for r in rows], h, color=BLUE, label='quota del punteggio in gioco (peso)')
a.barh(y - h / 2, [r[2] for r in rows], h, color=ORANGE, label='quota degli errori del modello')
for yy, r in zip(y, rows):
    a.text(r[1] + 0.4, yy + h / 2, f'{r[1]:.0f}%', va='center', fontsize=10); a.text(r[2] + 0.4, yy - h / 2, f'{r[2]:.0f}%', va='center', fontsize=10)
a.set_yticks(y); a.set_yticklabels([r[0] for r in rows]); a.tick_params(length=0); a.set_xlim(0, 36)
for s in ('top', 'right', 'left'): a.spines[s].set_visible(False)
a.xaxis.grid(True, color=GRID); a.set_axisbelow(True); a.set_xlabel('% (target t0, validazione completa, miglior modello singolo)')
a.legend(loc='center right', frameon=False)
fig.suptitle('Dove sbaglia il modello: arancione molto più lungo del blu = il modello fallisce lì', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.text(0.01, 0.905, 'Le righe "book fermo" sono situazioni in cui la quotazione di i0 non cambia da più di 50 righe. Righe tra 11 e 50 dal cambio escluse per leggibilità.', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('/workspace/cx/plots/dove_sbaglia.png', dpi=130)
