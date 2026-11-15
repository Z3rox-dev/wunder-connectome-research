"""PCA map of sequences on interpretable descriptors; colored by group and period. Plus i0-vs-i1 activity scatter."""
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
O = '/workspace/cx/eda2/f3_sequenze/'
z = np.load(O + 'desc.npz'); F = z['F']; names = list(z['names']); g = np.load(O + 'grp.npz'); grp, sp = g['grp'], g['sp']
col = lambda n: F[:, names.index(n)]
FEAT = ['r_a6', 'r_i0vol', 'r_i0tr', 'r_i1any', 'r_i1px', 'r_i1tr', 'absy', 'a6_fano100', 'quiet200', 'i0vol_lvl', 'i1vol_lvl', 'i0vol_sd', 'i1vol_sd'] + [f'a{j}_mean' for j in range(8)] + ['a0_std', 'a5_std']
A = np.stack([col(n) for n in FEAT], 1); A = np.where(np.isfinite(A), A, 0)
for j, n in enumerate(FEAT):
    if n.startswith('r_') or n in ('a6_fano100',): A[:, j] = np.log(A[:, j] + 1e-3)
A = (A - A.mean(0)) / (A.std(0) + 1e-9)
pca = PCA(4).fit(A); Z = pca.transform(A); print('explained', pca.explained_variance_ratio_.round(3))
for k in range(2): print(f'PC{k+1} top loadings', sorted(zip(FEAT, pca.components_[k].round(2)), key=lambda t: -abs(t[1]))[:6])
GN = ['tick .125', 'tick .241', 'tick .469', 'grande c0', 'grande c1', 'grande c2']; CC = ['#1f77b4', '#2ca02c', '#9467bd', '#d62728', '#ff7f0e', '#8c564b']
fig, ax = plt.subplots(1, 2, figsize=(14, 6), dpi=110)
for k in range(6):
    m = grp == k; ax[0].scatter(Z[m, 0], Z[m, 1], s=3, alpha=.35, c=CC[k], label=GN[k])
ax[0].legend(markerscale=4, fontsize=9); ax[0].set_title('Mappa delle sequenze (PCA su 23 descrittori)\ncolore = regime / sotto-mercato'); ax[0].set_xlabel('PC1'); ax[0].set_ylabel('PC2')
for per, c, lab in ((0, '#bbbbbb', 'train'), (1, '#d62728', 'validazione')):
    m = sp == per; ax[1].scatter(Z[m, 0], Z[m, 1], s=3, alpha=.3 if per == 0 else .5, c=c, label=lab)
ax[1].legend(markerscale=4); ax[1].set_title('Stessa mappa: train (grigio) contro validazione (rosso)'); ax[1].set_xlabel('PC1')
plt.tight_layout(); plt.savefig(O + 'png/mappa_sequenze.png')
# activity scatter i0 vs i1
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), dpi=110)
for k in range(6):
    m = grp == k; ax[0].scatter(col('r_a6')[m], col('r_i1px')[m], s=3, alpha=.35, c=CC[k], label=GN[k])
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('quota di righe con cambio di quota migliore di i0 (a6)'); ax[0].set_ylabel('quota di righe con cambio di prezzo di i1'); ax[0].legend(markerscale=4, fontsize=8); ax[0].set_title('Attività di i0 contro i1 per sequenza')
pv = np.load(O + 'pred_valid.npy'); vi = sp == 1
for k in range(6):
    m = grp[vi] == k; ax[1].scatter(col('a2_mean')[vi][m], pv[m, 0], s=5, alpha=.5, c=CC[k], label=GN[k])
ax[1].set_xlabel('media di a2 nella sequenza'); ax[1].set_ylabel('punteggio della sequenza (ensemble 8 LE8T, solo-train)'); ax[1].set_title('Prevedibilità per sequenza (validazione)')
plt.tight_layout(); plt.savefig(O + 'png/attivita_prevedibilita.png'); print('ok')
