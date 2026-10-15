"""Prediction vs reality over time: one small-tick and one large-tick stretch of validation (best single model BG6)."""
import sys, numpy as np, matplotlib
sys.path.insert(0, '/workspace/cx')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import D
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/v_BG6_tcn256.npy', mmap_mode='r')
def pick(unit, want_up, seed):
    rng = np.random.default_rng(seed); cand = np.flatnonzero(np.abs(UV - unit) < 0.03); best = None
    for g in rng.choice(cand, 60, replace=False):
        y = np.asarray(VY[g][:, 0]); m = np.asarray(VM[g])
        for s in range(1000, 19000, 300):
            sl = slice(s, s + 600); k = m[sl]
            if k.sum() < 40: continue
            yy = y[sl]; sc = k.sum() + (60 if want_up and (yy[k] > 0.6).sum() > 5 else 0) + 5 * len(np.unique(np.round(yy, 2)))
            if best is None or sc > best[0]: best = (sc, g, s)
    return best[1], best[2]
SURF, INK, INK2, GRID, BLUE, ORANGE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
fig, ax = plt.subplots(2, 1, figsize=(14, 9))
for a, (unit, up, title) in zip(ax, ((0.125, False, 'Regime a tick piccolo: il modello segue bene'), (0.657, True, 'Regime a tick grande: il modello vede la direzione ma manca i movimenti grandi'))):
    g, s = pick(unit, up, 3); t = np.arange(s, s + 600); y = np.clip(np.asarray(VY[g][s:s + 600, 0]), -2, 2); p = np.clip(np.asarray(P[g][s:s + 600, 0]).astype(np.float32), -2, 2); m = np.asarray(VM[g][s:s + 600])
    a.axhline(0, color=INK2, lw=0.8)
    a.plot(t, y, color=INK, lw=1.6, drawstyle='steps-post', label='come è andata davvero (t0)')
    a.plot(t, p, color=ORANGE, lw=1.6, label='previsione del modello')
    a.scatter(t[m], y[m], s=10, color=BLUE, zorder=3, label='righe che contano per il punteggio')
    a.set_title(f'{title}   (sequenza {g}, righe {s}–{s + 600})'); a.set_ylabel('t0'); a.set_ylim(-2.2, 2.2)
    c = np.corrcoef(y[m], p[m])[0, 1] if m.sum() > 2 else np.nan
    a.text(0.995, 0.04, f'correlazione su questo tratto: {c:.2f}', transform=a.transAxes, ha='right', fontsize=10, color=INK2)
ax[0].legend(loc='lower left', ncol=3, frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=10); ax[1].set_xlabel('step nella sequenza')
fig.suptitle('Previsione contro realtà, due tratti di 600 righe della validazione', x=0.01, ha='left', fontsize=14, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig('/workspace/cx/plots/previsione_vs_realta.png', dpi=125)
