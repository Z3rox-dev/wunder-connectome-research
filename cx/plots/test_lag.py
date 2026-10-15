import numpy as np
D = '/workspace/cx/data/'
X = np.load(D + 'train_x.npy', mmap_mode='r')
rng = np.random.default_rng(0); seqs = np.sort(rng.choice(len(X), 200, replace=False))
L = 30; lags = np.arange(-L, L + 1); cols = [0, 3, 9, 14, 16, 21]
cc = np.zeros((len(cols), len(lags))); n = 0; ch = np.zeros(4); lev = np.zeros(len(cols))
for g in seqs:
    x = np.asarray(X[g][:, :104], dtype=np.float32)
    d0 = np.diff(x[:, :22], axis=0); d1 = np.diff(x[:, 52:74], axis=0)
    c0 = (d0 != 0).any(1); c1 = (d1 != 0).any(1)
    ch += [np.mean(c0 & ~c1), np.mean(c1 & ~c0), np.mean(c0 & c1), np.mean(~c0 & ~c1)]
    for i, j in enumerate(cols):
        a, b = d0[:, j], d1[:, j]
        if a.std() < 1e-6 or b.std() < 1e-6: continue
        a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
        for k, l in enumerate(lags):      # l > 0: i1 change at t-l vs i0 change at t  -> i1 leads
            cc[i, k] += np.mean(a[l:] * b[:len(b) - l]) if l >= 0 else np.mean(a[:l] * b[-l:])
        lev[i] += np.corrcoef(x[:, j], x[:, 52 + j])[0, 1]
    n += 1
cc /= n; ch /= len(seqs); lev /= n
print('righe in cui cambia: solo i0 %.1f%%  solo i1 %.1f%%  entrambi %.1f%%  nessuno %.1f%%' % tuple(100 * ch))
print('correlazione dei LIVELLI stessa colonna i0 vs i1 (media):', np.round(lev, 3))
print('cross-correlazione delle VARIAZIONI, stessa colonna (lag>0 = i1 si muove prima di i0)')
print('lag    ' + '  '.join(f'p{j:<5d}' for j in cols) + '  media')
for k, l in enumerate(lags):
    if abs(l) <= 5 or l % 10 == 0: print(f'{l:+4d}  ' + '  '.join(f'{v:+.4f}' for v in cc[:, k]) + f'  {cc[:, k].mean():+.4f}')
m = cc.mean(0); print(f'\nsomma lag 1..{L} (i1 prima): {m[lags > 0].sum():+.4f}   somma lag -{L}..-1 (i0 prima): {m[lags < 0].sum():+.4f}   lag 0: {m[L]:+.4f}')
