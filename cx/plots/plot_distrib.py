"""One figure to 'see' the data: distribution of a few representative columns and of the target, split by tick regime."""
import sys, numpy as np, matplotlib
sys.path.insert(0, '/workspace/cx')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(UT[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
rng = np.random.default_rng(2); idx = np.sort(rng.choice(10607, 240, replace=False))
x = np.concatenate([np.asarray(X[g][99::25], dtype=np.float32) for g in idx]); y = np.concatenate([np.clip(np.asarray(Y[g][99::25]), -2, 2) for g in idx]); r = np.concatenate([np.full(len(range(99, 20000, 25)), reg[g]) for g in idx])
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'; C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; RN = ['tick piccolo (0,125)', 'tick 0,241', 'tick 0,469', 'tick grande (0,657)']
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
panels = [(4, 'i0_p4: colonna di prezzo (quasi a categorie, varia pochissimo)', (-0.6, 0.4)), (22, 'i0_v0: colonna di volume (continua, satura a +-2,33)', (-2.5, 2.5)),
          (44, 'i0_dp0: prezzo degli scambi', (-2.5, 2.5)), (110, 'a6: tempo dall ultimo cambio di quotazione (-5,2 = appena cambiata)', (-5.5, 3.5)), (None, 'target t0 (valori a gradini = multipli del tick)', (-2.1, 2.1))]
fig, ax = plt.subplots(len(panels), 1, figsize=(12, 15))
for a, (j, title, lim) in zip(ax, panels):
    v = y[:, 0] if j is None else x[:, j]; bins = np.linspace(lim[0], lim[1], 160)
    for k in range(4): a.hist(v[r == k], bins=bins, density=True, histtype='step', lw=1.6, color=C[k], label=RN[k])
    a.set_title(title); a.set_yscale('log'); a.set_xlim(*lim); a.set_ylabel('densita (scala log)')
ax[0].legend(loc='upper left', ncol=4, frameon=False, fontsize=9)
fig.suptitle('Come sono fatti i dati: distribuzioni per regime di tick', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig('/workspace/cx/plots/distribuzioni.png', dpi=110)
