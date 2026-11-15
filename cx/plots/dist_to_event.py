"""Large tick: how far (rows) are scored rows from the NEXT i0 quote change, and how does the model do by that distance? B vs A+C. (Diagnostic: distance is future info.)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
R = {'B': [], 'AC': []}
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; nxt = np.full(L, 99999); 
    if len(ch): j = np.searchsorted(ch, np.arange(L), side='right'); ok = j < len(ch); nxt[ok] = ch[j[ok]] - np.arange(L)[ok]
    R['B' if lt[i] == 1 else 'AC'].append(np.c_[nxt[m], y[m], P[i][m]])
bins = [(1, 5), (6, 20), (21, 75), (76, 200), (201, 1000), (1001, 99999)]
out = {}
for c in R:
    A = np.concatenate(R[c]); d, y, p = A[:, 0], A[:, 1:3], A[:, 3:5]; w = np.abs(y).sum(1); fam = np.sign(y[:, 0] - y[:, 1]); tot = w.sum()
    print(f'{c}: scored rows {len(A)}')
    out[c] = []
    for lo, hi in bins:
        k = (d >= lo) & (d <= hi) & (fam != 0); share = w[(d >= lo) & (d <= hi)].sum() / tot
        auc = roc_auc_score(fam[k] > 0, (p[k, 0] - p[k, 1]), sample_weight=w[k]); out[c].append((share, auc))
        print(f'   next change in {lo:>4}-{hi:<5} rows: weight share {share:.3f}  direction AUC {auc:.3f}')
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=110); fig.patch.set_facecolor('#fcfcfb')
lbl = [f'{lo}-{hi if hi < 99999 else "+"}' for lo, hi in bins]; xs = np.arange(len(bins))
for k, (c, col) in enumerate((('AC', '#2a78d6'), ('B', '#eb6834'))):
    axs[0].bar(xs + (k - 0.5) * 0.38, [s for s, _ in out[c]], 0.36, color=col, label=f'sottogruppo {c}')
    axs[1].plot(xs, [a for _, a in out[c]], color=col, lw=2, marker='o', ms=7, label=f'sottogruppo {c}')
axs[0].set_title('Quanto peso sta a quale distanza dal prossimo movimento'); axs[0].set_xticks(xs, lbl); axs[0].set_xlabel('righe al prossimo cambio di prezzo'); axs[0].set_ylabel('quota del peso')
axs[1].set_title('Quanto indoviniamo la direzione a quella distanza'); axs[1].set_xticks(xs, lbl); axs[1].set_xlabel('righe al prossimo cambio di prezzo'); axs[1].set_ylabel('AUC direzione'); axs[1].axhline(0.5, color='#b0aea6', lw=0.8)
for a in axs: a.set_facecolor('#fcfcfb'); a.grid(alpha=0.25); a.legend(frameon=False)
fig.tight_layout(); fig.savefig('/workspace/cx/plots/png/dist_to_event.png'); print('saved')
