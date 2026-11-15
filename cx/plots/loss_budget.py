"""Exact, non-negative budget of the MISSING global score (V2, routed proxy): for each target the pooled weighted Pearson is the cosine of the
weighted centred vectors, so 1 - corr = sum_i 0.5 w_i (dy_i/sqrt(Syy) - dp_i/sqrt(Spp))^2.  Each row's term is >= 0 and the terms add up exactly.
Chart: missing score per regime x rows-to-next-i0-quote-change, split into run labels (size >= 2 ticks) vs touch labels (<= 1 tick)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
exec(open('/workspace/cx/plots/cov_budget.py').read().split("C = np.zeros_like(Y)")[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Lr = np.zeros_like(Y)
for t in range(2):
    w = np.abs(Y[:, t]); ym = (w * Y[:, t]).sum() / w.sum(); pm = (w * P[:, t]).sum() / w.sum()
    dy, dp = Y[:, t] - ym, P[:, t] - pm; Syy, Spp = (w * dy * dy).sum(), (w * dp * dp).sum()
    Lr[:, t] = 0.5 * w * (dy / np.sqrt(Syy) - dp / np.sqrt(Spp)) ** 2
l = Lr.mean(1); size = np.abs(YT).max(1); tot = l.sum()
DB = [(1, 5), (6, 20), (21, 75), (76, 200), (201, 99999)]; DL = ['1-5', '6-20', '21-75', '76-200', '200+']
names = ['tick 0,125', 'tick 0,241', 'tick 0,469', 'large 0,657']
M = np.zeros((4, 5, 2))
for g in range(4):
    for k, (a, b) in enumerate(DB):
        s = (G == g) & (DD >= a) & (DD <= b); M[g, k] = l[s & (size >= 2)].sum(), l[s & (size <= 1)].sum()
print(f'missing score {tot:.4f}; share per regime', ' '.join(f'{names[g]} {M[g].sum() / tot:.2f}' for g in range(4)))
print('large tick, rows > 20 from the next change:', f'{M[3, 2:].sum() / tot:.2f} of all missing score')
fig, ax = plt.subplots(figsize=(11, 4.8), dpi=110); fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; xs = np.arange(5)
for g in range(4):
    xx = xs + (g - 1.5) * 0.2
    ax.bar(xx, 100 * M[g, :, 0] / tot, 0.18, color=cols[g], label=f'{names[g]} - corse (2+ tick)', edgecolor='#fcfcfb', lw=1)
    ax.bar(xx, 100 * M[g, :, 1] / tot, 0.18, bottom=100 * M[g, :, 0] / tot, color=cols[g], alpha=0.35, edgecolor='#fcfcfb', lw=1,
           label=f'{names[g]} - tocchi (1 tick)')
ax.set_xticks(xs, DL); ax.set_xlabel('righe al prossimo cambio di prezzo di i0'); ax.set_ylabel('% dei punti mancanti')
ax.set_title('Dove si nascondono i punti che ci mancano (100% = tutto il punteggio perso)'); ax.grid(alpha=.25, axis='y'); ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig('/workspace/cx/plots/png/loss_budget.png'); print('saved')
