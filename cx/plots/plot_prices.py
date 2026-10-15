"""Price-like features of one training sequence. usage: python plot_prices.py [seq_index] [zoom_start] [zoom_len]"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
g = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z0 = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
zl = int(sys.argv[3]) if len(sys.argv) > 3 else 600
D = '/workspace/cx/data/'
x = np.asarray(np.load(D + 'train_x.npy', mmap_mode='r')[g], dtype=np.float32)
y = np.asarray(np.load(D + 'train_y.npy', mmap_mode='r')[g])
seq = int(np.load(D + 'train_seq.npy')[g])
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 10,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': True, 'legend.facecolor': SURF, 'legend.edgecolor': GRID, 'legend.framealpha': 0.95})
fig, ax = plt.subplots(5, 2, figsize=(16, 15), sharex='col', gridspec_kw={'width_ratios': [1.5, 1]})
T = np.arange(len(x))
for col, sl in ((0, slice(0, len(x))), (1, slice(z0, z0 + zl))):
    t = T[sl]; ds = 'steps-post' if col else 'default'; lw = 1.1 if col else 0.6
    for row, (off, name) in enumerate(((0, 'i0'), (52, 'i1'))):
        a = ax[row, col]
        for j in range(22):
            a.plot(t, x[sl, off + j], color=C[j >= 11], lw=lw, alpha=0.75, drawstyle=ds,
                   label=('bid (p0–p10)', 'ask (p11–p21)')[j >= 11] if j in (0, 11) else None)
        a.set_title(f'{name}: 22 feature "price-like" del book' + (f' (zoom step {z0}–{z0 + zl})' if col else ' (sequenza intera)'))
        if not col: a.set_ylabel('valore normalizzato'); a.legend(loc='upper right', ncol=2, fontsize=9)
    for row, (off, name) in ((2, (44, 'i0')), (3, (96, 'i1'))):
        a = ax[row, col]
        for j in range(4): a.plot(t, x[sl, off + j], color=C[j], lw=lw, alpha=0.9, drawstyle=ds, label=f'{name}_dp{j}')
        a.set_title(f'{name}: prezzi degli scambi (dp0–dp3)')
        if not col: a.set_ylabel('valore normalizzato'); a.legend(loc='upper right', ncol=4, fontsize=9)
    a = ax[4, col]
    for j in range(2): a.plot(t, y[sl, j], color=C[j], lw=lw + 0.3, drawstyle=ds, label=f't{j}')
    a.set_title('Target t0, t1 (movimento futuro del prezzo di i0)'); a.set_xlabel('step nella sequenza')
    if not col: a.set_ylabel('target'); a.legend(loc='upper right', ncol=2, fontsize=9)
fig.suptitle(f'Feature di prezzo, sequenza di training #{g} (seq_ix {seq})', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.text(0.01, 0.955, 'I dati non contengono prezzi grezzi: le colonne "price-like" sono componenti anonimizzate e normalizzate del book (l\'indice non è il livello di profondità).', color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = f'/workspace/cx/plots/prezzi_seq{g}.png'; fig.savefig(out, dpi=120); print(out)
