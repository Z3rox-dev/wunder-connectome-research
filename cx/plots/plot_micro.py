"""Bar chart of the linear-regression scores printed by test_micro.py (values copied from its output)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
rows = [('Modello attuale (GRU con memoria, validazione)', 0.687, '#52514e'), ('Tutte le 112 colonne insieme', 0.369, '#104281'),
        ('i0 · prezzi del book', 0.298, '#2a78d6'), ('i0 · volumi del book', 0.260, '#2a78d6'), ('i1 · prezzi del book', 0.227, '#2a78d6'),
        ('i1 · scambi', 0.155, '#2a78d6'), ('i0 · scambi', 0.140, '#2a78d6'), ('i1 · volumi del book', 0.129, '#2a78d6'), ('8 colonne extra (a0–a7)', 0.087, '#2a78d6')]
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2})
fig, a = plt.subplots(figsize=(11, 5.6))
y = range(len(rows))[::-1]
a.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
for yy, r in zip(y, rows): a.text(r[1] + 0.008, yy, f'{r[1]:.2f}'.replace('.', ','), va='center', fontsize=10.5)
a.set_yticks(list(y)); a.set_yticklabels([r[0] for r in rows]); a.set_xlim(0, 0.78); a.tick_params(length=0)
for s in ('top', 'right', 'left'): a.spines[s].set_visible(False)
a.xaxis.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
a.set_xlabel('punteggio della gara (Pearson pesata; 0 = nessuna informazione, 1 = previsione perfetta)')
a.axhline(len(rows) - 1.5, color=GRID, lw=1)
fig.suptitle('Quanta informazione sul movimento futuro c\'è in ogni gruppo di colonne', x=0.012, ha='left', fontsize=14, fontweight='bold')
fig.text(0.012, 0.9, 'Barre blu: semplice combinazione lineare delle colonne del solo istante corrente, stimata su 150 sequenze e provata su altre 150.', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('/workspace/cx/plots/microstruttura.png', dpi=130)
