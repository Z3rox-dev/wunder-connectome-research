"""Large-tick (r3) per-sequence audit on V2: per-sequence weighted corr of the E6+T4+R3 teacher, vs sequence-level descriptors. Which descriptor explains the spread (and the weak sequences)?"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
VX, _ = load('valid'); C = np.load(D + 'lt_cluster_valid.npy'); ld = lambda n: np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
names = [f'LE8F_s{s}' for s in (96, 197, 300, 400, 500, 600)] + [f'LE8TCN_s{s}' for s in (96, 197, 300, 400)] + [f'LE8LRU_s{s}' for s in (96, 197, 300)]
P = sum(ld(n) for n in names) / len(names); ids = v2[reg[v2] == 3]; R = np.arange(L)
rows = []
for i in ids:
    y = np.clip(np.asarray(VY[i], np.float32), -2, 2); p = np.clip(P[i], -2, 2); m = VM[i] * (R >= 99); k = m > 0
    if k.sum() < 50: continue
    x = np.asarray(VX[i], np.float32); ev = x[:, 110] < -5; rate = ev.mean(); last = np.maximum.accumulate(np.where(ev, R, 0)); rs = (R - last)[k]
    o = []
    for t in range(2):
        ww = np.abs(y[k, t]) * m[k]; s = ww.sum()
        if s < 1e-6: o.append(np.nan); continue
        my, mp = (ww * y[k, t]).sum() / s, (ww * p[k, t]).sum() / s; o.append((ww * (y[k, t] - my) * (p[k, t] - mp)).sum() / np.sqrt((ww * (y[k, t] - my) ** 2).sum() * (ww * (p[k, t] - mp) ** 2).sum() + 1e-12))
    ay = np.abs(y[k]); w3 = (ay > 2.0).mean(); i1 = (np.abs(np.diff(x[:, 96:104], axis=0)).sum(1) > 0).mean(); sat = (np.abs(x[:, 22:44]) > 2.3).mean()
    rows.append([i, np.nanmean(o), (ay * m[k, None]).sum(), rate, np.median(rs), (rs > 60).mean(), w3, ay.mean(), i1, sat, C[i]])
A = np.array(rows); sc, wt = A[:, 1], A[:, 2]
print('n seq', len(A), '| weighted mean corr %.4f | per-seq corr pct10/50/90 %s' % ((sc * wt).sum() / wt.sum(), np.percentile(sc, [10, 50, 90]).round(3)))
names2 = ['quote-change rate', 'median rows since change', 'share rows >60 since change', 'share |y|>=2 (3-tick)', 'mean |y|', 'i1 activity', 'book saturation', 'cluster']
for j, nm in enumerate(names2):
    f = A[:, 3 + j]; ok = np.isfinite(f) & np.isfinite(sc)
    print(f'{nm:30s} spearman with per-seq corr {np.corrcoef(np.argsort(np.argsort(f[ok])), np.argsort(np.argsort(sc[ok])))[0, 1]:+.3f}')
lo = sc <= np.percentile(sc, 25); hi = sc >= np.percentile(sc, 75)
print('bottom quartile: weight share %.1f%%, mean corr %.3f | top quartile: weight share %.1f%%, mean corr %.3f' % (100 * wt[lo].sum() / wt.sum(), sc[lo].mean(), 100 * wt[hi].sum() / wt.sum(), sc[hi].mean()))
for j, nm in enumerate(names2):
    print(f'{nm:30s} bottom-q mean {A[lo, 3 + j].mean():.3f} | top-q mean {A[hi, 3 + j].mean():.3f}')
for c in range(3):
    s = A[:, 10] == c; print(f'cluster {c}: n {s.sum()} mean per-seq corr {sc[s].mean():.3f} weight share {100 * wt[s].sum() / wt.sum():.0f}%')
