"""Chart of ask_gru.py results (numbers copied from its output)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SURF, INK, INK2, GRID, BLUE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
P = [('i0 · volumi del book', .1111), ('i0 · prezzi del book', .0597), ('i0 · scambi', .0168), ('i1 · scambi', .0103), ('i1 · prezzi del book', .0050), ('a6 (segnale "quotazione cambiata")', .0035), ('i1 · volumi del book', .0009), ('altre 7 colonne extra (somma)', .0056)]
R = [('a6 segnala cambio di quotazione di i0', .338), ('cambiano i prezzi del book di i0', .295), ('scambio su i0', .270), ('riga media', .215), ('cambiano i prezzi del book di i1', .213), ('scambio su i1', .190)]
T = [('meno di 2 step', 44), ('2–10 step', 49), ('10–50 step', 20), ('50–200 step', 9), ('oltre 200 step', 6)]
fig, ax = plt.subplots(1, 3, figsize=(18, 5.4), gridspec_kw={'width_ratios': [1.15, 1.1, 0.8]})
def bars(a, rows, fmt, title, xlabel, hi=None):
    y = range(len(rows))[::-1]; a.barh(list(y), [r[1] for r in rows], color=[('#52514e' if r[0] == hi else BLUE) for r in rows], height=0.62)
    mx = max(r[1] for r in rows)
    for yy, r in zip(y, rows): a.text(r[1] + mx * 0.02, yy, fmt(r[1]), va='center', fontsize=10.5)
    a.set_yticks(list(y)); a.set_yticklabels([r[0] for r in rows]); a.set_xlim(0, mx * 1.2); a.tick_params(length=0)
    for s in ('top', 'right', 'left'): a.spines[s].set_visible(False)
    a.xaxis.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True); a.set_title(title); a.set_xlabel(xlabel)
bars(ax[0], P, lambda v: f'−{v:.3f}'.replace('.', ','), 'Cosa le serve vedere', 'punti persi se quel gruppo viene sostituito\ncon quello di un\'altra sequenza (base 0,672)')
bars(ax[1], R, lambda v: f'{v:.0%}', 'Quando riscrive la memoria', 'quota della memoria riscritta in quella riga', hi='riga media')
bars(ax[2], T, lambda v: f'{v}', 'Per quanto tiene le cose (tempo di dimezzamento)', 'celle di memoria (su 128)')
fig.suptitle('Cosa tiene la GRU: guarda soprattutto il book di i0, riscrive quando la quotazione cambia, ricorda per pochi step', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig('/workspace/cx/plots/cosa_tiene_la_gru.png', dpi=120)
