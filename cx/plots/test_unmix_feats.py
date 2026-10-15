"""Do unmixed volume components (+ classic imbalance / order-flow features built on them) predict better than the raw columns?"""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
X, Y = load('train'); rng = np.random.default_rng(3); seqs = np.sort(rng.choice(len(X), 400, replace=False))
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))]).cuda()
HL = (5, 20, 100)
def emas(d): return [lfilter([1 - 0.5 ** (1 / h)], [1, -(0.5 ** (1 / h))], d, axis=0).astype(np.float32) for h in HL]
R, U, T, share = [], [], [], np.zeros((2, 11))
for i in range(0, len(seqs), 20):
    x = torch.from_numpy(np.asarray(X[seqs[i:i + 20]], dtype=np.float32)).cuda()
    with torch.no_grad(): o = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 2, 4, 11).cpu().numpy()      # [block][s, ds, onehot, onehot*dom][comp]
    xr = x[..., 22:44].cpu().numpy(); dr = np.diff(xr, axis=1, prepend=xr[:, :1])
    share += np.abs(o[:, :, :, 2]).sum((0, 1))
    for b in range(x.shape[0]):
        s = o[b, :, :, 0].reshape(-1, 22); ds = o[b, :, :, 1].reshape(-1, 22)
        R.append(np.concatenate([xr[b], dr[b]] + emas(dr[b]), 1)[400::10]); U.append(np.concatenate([s, ds] + emas(ds), 1)[400::10])
    T.append(np.clip(np.asarray(Y[seqs[i:i + 20]])[:, 400::10], -2, 2).reshape(-1, 2))
R, U, T = np.concatenate(R), np.concatenate(U), np.concatenate(T); share /= share.sum(1, keepdims=True)
print('quota di aggiornamenti per componente  bid:', share[0].round(3), ' ask:', share[1].round(3))
tb, ta = np.argsort(-share[0])[:2], np.argsort(-share[1])[:2]
def wp(p, y):
    w = np.abs(y); y = y - np.sum(w * y) / w.sum(); p = p - np.sum(w * p) / w.sum(); return np.sum(w * y * p) / np.sqrt(np.sum(w * y * y) * np.sum(w * p * p) + 1e-12)
sb, sa = U[:, :11], U[:, 11:22]; H = {}
H['squilibrio al 1o livello (comp. piu attiva bid - ask)'] = sb[:, tb[0]] - sa[:, ta[0]]
H['squilibrio ai primi 2 livelli'] = sb[:, tb].sum(1) - sa[:, ta].sum(1)
for j, h in enumerate(HL): H[f'order flow imbalance, media {h} step'] = U[:, 44 + 22 * j + tb[0]] - U[:, 44 + 22 * j + 11 + ta[0]]
print('\nfeature classiche costruite sulle componenti smescolate: Pearson pesata con t0 / t1')
for k, v in H.items(): print(f'  {k:55s} {wp(v, T[:, 0]):+.3f} {wp(v, T[:, 1]):+.3f}')
best = max(abs(wp(R[:, j], T[:, 0])) for j in range(22)); print(f'  (miglior singola colonna grezza dei volumi i0: {best:.3f})')
def lin(F):
    h = len(F) // 2; F = (F - F[:h].mean(0)) / (F[:h].std(0) + 1e-6); A = np.c_[F, np.ones(len(F))].astype(np.float64); out = []
    for t in (0, 1):
        w = (np.abs(T[:h, t]) + 0.1)[:, None]; b = np.linalg.solve((A[:h] * w).T @ A[:h] + 1e-2 * np.eye(A.shape[1]), (A[:h] * w).T @ T[:h, t]); out.append(wp(np.clip(A[h:] @ b, -2, 2), T[h:, t]))
    return np.mean(out)
Hm = np.stack(list(H.values()), 1)
print('\nregressione lineare (stima su 200 sequenze, prova su altre 200), solo volumi del book di i0:')
print(f'  colonne grezze + variazioni + medie mobili delle variazioni:        {lin(R):.4f}')
print(f'  componenti smescolate + variazioni + medie mobili:                  {lin(U):.4f}')
print(f'  componenti smescolate + feature classiche (squilibrio, order flow): {lin(np.c_[U, Hm]):.4f}')
print(f'  grezze + smescolate + classiche, tutto insieme:                     {lin(np.c_[R, U, Hm]):.4f}')
