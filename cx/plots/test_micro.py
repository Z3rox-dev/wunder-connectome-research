import numpy as np
D = '/workspace/cx/data/'
X = np.load(D + 'train_x.npy', mmap_mode='r'); Y = np.load(D + 'train_y.npy', mmap_mode='r')
rng = np.random.default_rng(1); seqs = np.sort(rng.choice(len(X), 300, replace=False))
names = [f'{i}_{g}{k}' for i in ('i0', 'i1') for g, n in (('p', 22), ('v', 22), ('dp', 4), ('dv', 4)) for k in range(n)] + [f'a{k}' for k in range(8)]
F = np.concatenate([np.asarray(X[g][99::5], dtype=np.float32) for g in seqs]); T = np.clip(np.concatenate([np.asarray(Y[g][99::5]) for g in seqs]), -2, 2)
def wp(p, y):                         # official metric: weighted Pearson, weights |y|, weighted-mean centred
    w = np.abs(y); y = y - np.sum(w * y) / w.sum(); p = p - np.sum(w * p) / w.sum()
    return np.sum(w * y * p) / np.sqrt(np.sum(w * y * y) * np.sum(w * p * p) + 1e-12)
print(len(F), 'righe')
S = {}
for off, n in ((0, 'i0'), (52, 'i1')):
    S[f'{n} squilibrio volumi (somma bid - somma ask)'] = F[:, off + 22:off + 33].sum(1) - F[:, off + 33:off + 44].sum(1)
    S[f'{n} squilibrio prezzi (somma bid + somma ask)'] = F[:, off:off + 22].sum(1)
    S[f'{n} somma volumi scambi (dv)'] = F[:, off + 48:off + 52].sum(1)
    S[f'{n} somma prezzi scambi (dp)'] = F[:, off + 44:off + 48].sum(1)
print('\n--- segnali aggregati: Pearson pesata con t0 / t1 ---')
for k, s in S.items(): s = s - s.mean(); print(f'{k:48s} {wp(s, T[:, 0]):+.3f}  {wp(s, T[:, 1]):+.3f}')
R = np.array([[wp(F[:, j] - F[:, j].mean(), T[:, t]) for t in (0, 1)] for j in range(112)])
print('\n--- le 15 singole colonne piu legate ai target (Pearson pesata t0, t1) ---')
for j in np.argsort(-np.abs(R).max(1))[:15]: print(f'{names[j]:8s} {R[j, 0]:+.3f}  {R[j, 1]:+.3f}')
grp = [('i0 prezzi book', 0, 22), ('i0 volumi book', 22, 44), ('i0 scambi', 44, 52), ('i1 prezzi book', 52, 74), ('i1 volumi book', 74, 96), ('i1 scambi', 96, 104), ('extra a0-a7', 104, 112), ('tutte le 112', 0, 112)]
print('\n--- regressione lineare sulla riga corrente, per gruppo (fit su meta sequenze, test sull altra meta) ---')
h = len(F) // 2
for n, a, b in grp:
    A = np.c_[F[:, a:b], np.ones(len(F))].astype(np.float64); out = []
    for t in (0, 1):
        w = np.abs(T[:h, t])[:, None]
        beta = np.linalg.solve((A[:h] * w).T @ A[:h] + 1e-3 * np.eye(A.shape[1]), (A[:h] * w).T @ T[:h, t])
        out.append(wp(A[h:] @ beta, T[h:, t]))
    print(f'{n:16s} t0 {out[0]:+.3f}  t1 {out[1]:+.3f}  media {np.mean(out):+.3f}')
np.save('/tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/R.npy', R)

print('\n--- t0 medio per decile dello squilibrio volumi di i0 ---')
s = S['i0 squilibrio volumi (somma bid - somma ask)']; q = np.quantile(s, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, s, side='right') - 1, 0, 9)
for i in range(10): m = b == i; print(f'{i + 1:2d}  t0 {T[m, 0].mean():+.3f}  t1 {T[m, 1].mean():+.3f}  |t0| {np.abs(T[m, 0]).mean():.3f}')
