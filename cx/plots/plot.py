import sys, re
sys.path.insert(0, '/workspace/cx/plots')
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from parse import allruns

R = {r['name']: r for r in allruns()}
OUT = '/workspace/cx/plots/'
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.titlesize': 11,
                     'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})

def ema(y, a=0.15):
    o, s = [], y[0]
    for v in y: s = a * v + (1 - a) * s; o.append(s)
    return np.array(o)
def loss(n): L = R[n]['loss']; return np.array([x[0] for x in L]), np.array([x[2] for x in L])
def ev(n, k): E = R[n]['ev']; return np.array([e['b'] for e in E]), np.array([e[k] for e in E])
def endlabel(ax, x, y, s, dy=0): ax.annotate(s, (x, y), xytext=(5, dy), textcoords='offset points', va='center', fontsize=9, color=INK)

# ---------- Fig 1: main models ----------
main = [('Q1', 'GRU 1x128 + distillazione', BLUE, '-'), ('C3', 'TCN 9x128 + distillazione', ORANGE, '-'),
        ('V1_dist', 'GRU 1x128', BLUE, '--'), ('Y3_tcn', 'TCN 9x128', ORANGE, '--'), ('TF1', 'Transformer 6x256', AQUA, '--')]
fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))
for col, kd in ((0, True), (1, False)):
    a = ax[0, col]
    for n, lab, c, ls in main:
        if (ls == '-') != kd: continue
        x, y = loss(n)
        a.plot(x, y, color=c, lw=0.7, alpha=0.25)
        a.plot(x, ema(y), color=c, lw=2, ls=ls, label=lab)
    a.set_ylim(3.5, 4.4) if kd else a.set_ylim(3.55, 4.6)
    a.set_title('Loss di training, modelli distillati (8 epoche)' if kd else 'Loss di training, senza distillazione (4 epoche)')
    a.set_xlabel('step (batch da 32 finestre)'); a.set_ylabel('loss (media mobile; grezza in trasparenza)'); a.legend(loc='upper right')
for col, k, ttl in ((0, 'v1', 'Validazione V1 (metà di selezione)'), (1, 'v2', 'Validazione V2 (metà pulita)')):
    a = ax[1, col]
    for n, lab, c, ls in main:
        x, y = ev(n, k)
        a.plot(x, y, color=c, lw=2, ls=ls, marker='o', ms=3.5, label=lab)
        dy = {('v1','C3'): 6, ('v1','Q1'): -6, ('v1','Y3_tcn'): 16, ('v1','V1_dist'): 5, ('v1','TF1'): -7}.get((k, n), 0)
        endlabel(a, x[-1], y[-1], f'{y[-1]:.4f}' + (f' {lab.split()[0]}' if ls == '--' else ''), dy)
    a.set_ylim(0.668, 0.694); a.set_xlim(0, 2850)
    a.set_title(ttl); a.set_xlabel('step'); a.set_ylabel('Pearson pesata'); a.legend(loc='lower right', fontsize=9)
fig.suptitle('Training dei modelli principali', x=0.012, ha='left', fontsize=14, fontweight='bold')
fig.text(0.012, 0.945, 'Linea continua = con distillazione dal teacher, tratteggiata = senza. Le loss dei due pannelli in alto non sono confrontabili tra loro (termine KD in più).', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT + '1_modelli_principali.png', dpi=140); plt.close(fig)

# ---------- Fig 2: learning curve / overfitting ----------
lc = [('LC1250', '1250 sequenze', '#86b6ef'), ('LC2500', '2500', '#3987e5'), ('LC5000', '5000', '#1c5cab'), ('T1', '10207 (tutte)', '#0d366b')]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9))
for n, lab, c in lc:
    x, y = loss(n); ax[0].plot(x, ema(y), color=c, lw=2, label=lab); endlabel(ax[0], x[-1], ema(y)[-1], lab.split(' ')[0], {'T1': 6, 'LC5000': -6}.get(n, 0))
    for a, k in ((ax[1], 'v1'), (ax[2], 'v2')):
        x, y = ev(n, k); a.plot(x, y, color=c, lw=2, marker='o', ms=3, label=lab); endlabel(a, x[-1], y[-1], f"{lab.split(' ')[0]}: {y[-1]:.3f}")
ax[0].set_title('Loss di training'); ax[0].set_ylabel('loss (media mobile)'); ax[0].set_xlim(0, 1420); ax[0].legend(title='dati di training', loc='lower left')
ax[1].set_title('Validazione V1'); ax[2].set_title('Validazione V2')
for a in ax[1:]: a.set_ylabel('Pearson pesata'); a.set_xlim(0, 1560)
for a in ax: a.set_xlabel('step (stesso numero di step per tutte)')
fig.suptitle('Meno dati = overfitting: la loss scende, la validazione crolla', x=0.012, ha='left', fontsize=14, fontweight='bold')
fig.text(0.012, 0.90, 'GRU 1x128 senza distillazione, stesso budget di step; con meno sequenze ogni sequenza viene rivista più volte (fino a 32 epoche).', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.90)); fig.savefig(OUT + '2_curva_apprendimento.png', dpi=140); plt.close(fig)

# ---------- Fig 3: all clean runs ----------
skip = re.compile(r'^(L100|L400|S100|S100b|S20|S400|O_|LC|P16|P32|R66|g256$|H_ple)')   # leakage probes, tiny-data runs, aborted
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
fam = lambda r: 'valid' if re.search(r"addvalid='(all|v1)'", r['args']) else ('tcn' if "cell='tcn" in r['args'] else 'tf' if "cell='tf" in r['args'] else 'gru')
cnt = {}
for n, r in R.items():
    if skip.match(n) or len(r['ev']) < 3: continue
    f = fam(r)
    if f == 'valid': continue
    cnt[f] = cnt.get(f, 0) + 1
    c = {'gru': BLUE, 'tcn': ORANGE, 'tf': AQUA}[f]
    for a, k in ((ax[0], 'v1'), (ax[1], 'v2')):
        x, y = ev(n, k); a.plot(x, y, color=c, lw=1, alpha=0.45)
for a, k, t in ((ax[0], 'v1', 'V1 (selezione)'), (ax[1], 'v2', 'V2 (pulita)')):
    for n, c in (('Q1', BLUE), ('C3', ORANGE)):
        x, y = ev(n, k); a.plot(x, y, color=c, lw=2.6); endlabel(a, x[-1], y[-1], f'{n}  {y[-1]:.4f}', (6 if n == 'C3' else -6) if k == 'v1' else 0)
    a.set_ylim(0.655, 0.694); a.set_xlim(0, 2900); a.set_title(t); a.set_xlabel('step')
    for f, lab in (('gru', 'GRU'), ('tcn', 'TCN'), ('tf', 'Transformer')):
        a.plot([], [], color={'gru': BLUE, 'tcn': ORANGE, 'tf': AQUA}[f], lw=2, label=f'{lab} ({cnt.get(f, 0)} run)')
    a.legend(loc='lower right')
ax[0].set_ylabel('Pearson pesata')
fig.suptitle(f'Tutte le {sum(cnt.values())} run confrontabili: tutto converge nella stessa fascia 0.68–0.69', x=0.012, ha='left', fontsize=14, fontweight='bold')
fig.text(0.012, 0.905, 'Linee spesse = Q1 (GRU consegnata, A2) e C3 (miglior TCN). Escluse: run con validazione nel training, sonde con leakage, run interrotte.', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.90)); fig.savefig(OUT + '3_tutte_le_run.png', dpi=140); plt.close(fig)
print(cnt)
