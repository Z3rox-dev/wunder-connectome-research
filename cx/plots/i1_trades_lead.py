"""Do i1 TRADES announce i0 moves in the small-tick regimes?  (V2, train-only T12H pair = out-of-sample model.)
For each i0 quote change (direction decoded by the feature-only event classifier), at lags 1..100 rows before it:
AUC (max(a, 1-a)) of the model direction p0-p1 and of raw trade columns: i1 trade price/volume cols (96-103) and i0 trade cols (44-51),
each as 'change summed over the last 10 rows', plus decoded i1 quote-change directions summed over the last 10 / 50 rows.
Saves plots/png/i1_trades_lead.png (one panel per small-tick regime)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
LAGS = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100])
def evdir(x, lo, ch):
    Fe = np.c_[x[ch, lo:lo + 44] - x[ch - 1, lo:lo + 44], x[ch, lo:lo + 44], x[ch - 1, lo:lo + 44]]; return np.sign(Fe @ Wc + bc)
def csum(v, w): c = np.r_[0, np.cumsum(v)]; i = np.arange(len(v)); return c[i + 1] - c[np.maximum(i + 1 - w, 0)]
NAMES = ['model p0-p1'] + [f'i1 trade col {c}' for c in range(96, 104)] + [f'i0 trade col {c}' for c in range(44, 52)] + ['i1 moves last 10 rows', 'i1 moves last 50 rows']
res = {}
for g in range(3):
    rec = {n: [] for n in NAMES}; lab = []
    for i in v2[reg[v2] == g][:150]:
        x = np.asarray(VX[i], np.float32)
        ch = np.where(x[:, 110] < -5)[0]; ch = ch[(ch >= 300) & (ch < L)]
        if len(ch) < 10: continue
        d = evdir(x, 0, ch); keep = d != 0; ch, d = ch[keep], d[keep]
        c1 = np.where(np.abs(np.diff(x[:, 52:74], axis=0)).max(1) > 1e-6)[0] + 1; e1 = evdir(x, 52, c1); m1 = np.zeros(L); m1[c1] = e1
        dx = np.r_[np.zeros((1, 112), np.float32), np.diff(x, axis=0)]
        sig = [P[i][:, 0] - P[i][:, 1]] + [csum(dx[:, c], 10) for c in range(96, 104)] + [csum(dx[:, c], 10) for c in range(44, 52)] + [csum(m1, 10), csum(m1, 50)]
        for n, v in zip(NAMES, sig): rec[n].append(v[ch[:, None] - LAGS[None]])
        lab.append(d > 0)
    lab = np.concatenate(lab); res[g] = {}
    for n in NAMES:
        M = np.concatenate(rec[n]); a = np.array([roc_auc_score(lab, M[:, j]) for j in range(len(LAGS))]); res[g][n] = np.maximum(a, 1 - a)
    print(f'regime {g}: events {len(lab)}')
    for n in NAMES: print(f'   {n:22s} ' + ' '.join(f'L{l}:{a:.3f}' for l, a in zip(LAGS, res[g][n])))
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), dpi=110, sharey=True); fig.patch.set_facecolor('#fcfcfb')
for g, ax in enumerate(axs):
    ax.set_facecolor('#fcfcfb'); ax.plot(-LAGS, res[g]['model p0-p1'], color='#0b0b0b', lw=3, label='modello')
    best1 = sorted([n for n in NAMES if n.startswith('i1 trade')], key=lambda n: -res[g][n][2])[:3]
    best0 = sorted([n for n in NAMES if n.startswith('i0 trade')], key=lambda n: -res[g][n][2])[:2]
    for n, c in zip(best1, ['#2a78d6', '#5a9be6', '#9cc2f0']): ax.plot(-LAGS, res[g][n], color=c, lw=1.8, label=n)
    for n, c in zip(best0, ['#eb6834', '#f2a07a']): ax.plot(-LAGS, res[g][n], color=c, lw=1.8, label=n)
    ax.plot(-LAGS, res[g]['i1 moves last 10 rows'], color='#1baf7a', lw=1.8, label='mosse di prezzo i1 (10 righe)')
    ax.axhline(0.5, color='#b0aea6', lw=.8); ax.set_title(['tick 0,125', 'tick 0,241', 'tick 0,469'][g]); ax.set_xlabel('righe prima del cambio di prezzo di i0'); ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=7.5)
axs[0].set_ylabel('AUC direzione (0,5 = moneta)'); fig.suptitle('Chi annuncia la direzione del prossimo cambio di prezzo di i0 nei tick piccoli?')
fig.tight_layout(); fig.savefig('/workspace/cx/plots/png/i1_trades_lead.png'); print('saved')
