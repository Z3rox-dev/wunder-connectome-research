"""Which feature blocks look like camouflaged mixtures? For each block: change frequency, how many columns change together,
effective rank of the increments, share of values at the +-2.33 clip, and quantile-normalisation signature (marginal ~N(0,1))."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
X, Y = load('train'); sp = splits(); x = np.asarray(X[sp['fit'][:120]]).astype(np.float32)          # 120 sequences x 20000 rows
B = [('i0 prezzi A', 0, 11), ('i0 prezzi B', 11, 22), ('i0 volumi bid', 22, 33), ('i0 volumi ask', 33, 44), ('i0 scambi', 44, 52),
     ('i1 prezzi A', 52, 63), ('i1 prezzi B', 63, 74), ('i1 volumi bid', 74, 85), ('i1 volumi ask', 85, 96), ('i1 scambi', 96, 104), ('extra a0-a7', 104, 112)]
print(f'{"blocco":15s} {"righe con cambio":>16s} {"colonne cambiate (mediana / 90%)":>33s} {"comp. per 90% var incrementi":>29s} {"valori al taglio 2.33":>22s} {"media / std / curtosi":>24s}')
for nm, a, b in B:
    z = x[..., a:b].reshape(-1, b - a); d = np.diff(x[..., a:b], axis=1).reshape(-1, b - a)
    ch = (d != 0); rows = ch.any(1); nch = ch.sum(1)[rows]
    dd = d[rows]; ev = np.linalg.eigvalsh(np.cov(dd.T))[::-1]; ev = ev / ev.sum(); k90 = int(np.searchsorted(np.cumsum(ev), 0.9) + 1)
    clip = (np.abs(z) >= 2.32).mean(); kurt = ((z - z.mean(0)) ** 4).mean(0) / (z.var(0) ** 2 + 1e-12)
    print(f'{nm:15s} {rows.mean():16.1%} {np.median(nch):17.0f} / {np.percentile(nch, 90):5.0f} {k90:22d} di {b - a:2d} {clip:21.2%}   {z.mean():+.2f} / {z.std():.2f} / {np.median(kurt):.1f}')
