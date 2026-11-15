"""Large tick: after a real price move (an episode of rows labelled UP: t0>=1 tick, or DOWN: t1>=1 tick), is the next move
a reversal (mean reverting) or a continuation?  And does the model already use it?"""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
TAG = sys.argv[1] if len(sys.argv) > 1 else 'valid'
X, Y = load(TAG); sp = splits()
if TAG == 'valid':
    ids0 = np.arange(1873); U = np.load(D + 'valid_unit.npy'); W = np.load(D + 'valid_m.npy', mmap_mode='r')
    E = np.load('/dev/shm/q_ENS_HIER3.npz')['v']; pos = {s: s for s in ids0}
else:
    ids0 = sp['hold']; U = np.load(D + 'train_unit.npy'); W = np.load(D + 'train_pm.npy', mmap_mode='r')
    E = np.load('/dev/shm/q_ENS_HIER3.npz')['h']; pos = {s: j for j, s in enumerate(ids0)}
ids = [s for s in ids0 if abs(U[s] - 0.657) < 0.03]
T = np.zeros((2, 2)); g = {1: [], -1: []}; gap = []
for i in ids:
    y = np.clip(np.asarray(Y[i], np.float32), -2, 2); p = np.clip(E[pos[i]].astype(np.float32), -2, 2); w = np.asarray(W[i], np.float32)
    c = np.where(y[:, 0] > 0.3, 1, np.where(y[:, 1] > 0.3, -1, 0))
    # episodes: maximal runs of the same non-zero class
    st = np.flatnonzero((c != 0) & np.concatenate([[True], c[1:] != c[:-1]])); en = []
    for s in st:
        e = s
        while e + 1 < L and c[e + 1] == c[s]: e += 1
        en.append(e)
    for a in range(1, len(st)):
        T[(c[st[a - 1]] + 1) // 2, (c[st[a]] + 1) // 2] += 1; gap.append(st[a] - en[a - 1])
    # rows after the end of an episode (until the end of the next one): group by direction of the last finished move
    for a in range(len(st) - 1):
        lo, hi = en[a] + 1, en[a + 1] + 1; sel = np.arange(lo, hi); sel = sel[(w[sel] > 0.05) & (sel >= 99)]
        if len(sel): g[c[st[a]]].append(np.c_[y[sel], p[sel], w[sel]])
print(f'== {TAG}, large tick ({len(ids)} sequenze)')
print(f'movimento successivo dopo un movimento SU:  su {T[1, 1] / T[1].sum():.3f}  giu {T[1, 0] / T[1].sum():.3f}  (n={int(T[1].sum())})')
print(f'movimento successivo dopo un movimento GIU: su {T[0, 1] / T[0].sum():.3f}  giu {T[0, 0] / T[0].sum():.3f}  (n={int(T[0].sum())})')
print(f'righe tra un movimento e il successivo: mediana {np.median(gap):.0f}, 75% {np.percentile(gap, 75):.0f}')
for d in (1, -1):
    a = np.concatenate(g[d]); w = a[:, 4]
    print(f'righe valutate dopo un movimento {"SU " if d > 0 else "GIU"}: reale t0 {np.average(a[:, 0], weights=w):+.3f} t1 {np.average(a[:, 1], weights=w):+.3f} | '
          f'previsto t0 {np.average(a[:, 2], weights=w):+.3f} t1 {np.average(a[:, 3], weights=w):+.3f}')
