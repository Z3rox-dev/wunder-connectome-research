"""Where inside a sequence does a net's hold gain sit?  Within-sequence position analysis only (no use of other sequences):
scored rows of the r3 hold pieces are split by quiet-stretch status:
  young   = known age < 300 rows since the last quote event seen in the piece
  mid     = known age >= 300, stretch ends INSIDE the piece (another event follows)
  head    = rows before the first event of the piece (age unknown at the start of the sequence)
  tail    = rows of the last stretch of the piece (no further event before the end), age >= 300
usage: fx_quiet.py REG NAME [NAME ...]   (first name = reference)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj
reg = int(sys.argv[1]); names = sys.argv[2:]
y, w, cell = fx_hj.base(); HOLD = fx_hj.HOLD; RH = fx_hj.RH; L = 20000; WARM = 99
X = np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'); pos = np.arange(L)
Ps = [np.load(fx_hj.PH + n + '.npy', mmap_mode='r') for n in names]; K = len(names)
G = ['young', 'mid', 'head', 'tail']; jj = np.where(RH == reg)[0]
MOM = np.zeros((len(jj), 4, 2, K + 2, K + 2)); nrow = np.zeros(4); 
for a, j in enumerate(jj):
    s = HOLD[j]; ev = np.asarray(X[s, :, 110]).astype(np.float32) < -5
    last = np.maximum.accumulate(np.where(ev, pos, -1)); age = np.where(last >= 0, pos - last, -1)
    nxt = np.minimum.accumulate(np.where(ev, pos, L + 1)[::-1])[::-1]          # next event at or after the row
    grp = np.zeros(L, int)                                                     # young
    grp[(age >= 300) & (nxt <= L)] = 1
    grp[age < 0] = 2
    grp[(age >= 300) & (nxt > L)] = 3
    P = np.stack([np.clip(np.asarray(p[j]).astype(np.float64), -2, 2) for p in Ps], -1)
    for k in (0, 1):
        Xc = np.concatenate([P[:, k], y[j][:, k:k + 1].astype(np.float64), np.ones((L, 1))], 1); ww = np.abs(y[j][:, k]).astype(np.float64) * w[j]
        for g in range(4):
            q = (grp == g) & (ww > 0)
            if q.any(): MOM[a, g, k] = (Xc[q] * ww[q, None]).T @ Xc[q]
    for g in range(4): nrow[g] += int(((grp == g) & (w[j] > 0)).sum())
def corr(A, i):
    r = []
    for k in (0, 1):
        a = A[k]; s = a[K + 1, K + 1]
        if s <= 0: r.append(np.nan); continue
        cov = a[i, K] / s - a[i, K + 1] * a[K, K + 1] / s ** 2; vp = a[i, i] / s - (a[i, K + 1] / s) ** 2; vy = a[K, K] / s - (a[K, K + 1] / s) ** 2; r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.nanmean(r))
T = MOM.sum(0); wsh = np.array([T[g, :, K + 1, K + 1].sum() for g in range(4)]); wsh = wsh / wsh.sum()
print(f'r{reg} hold, {len(jj)} pieces | weight share ' + ' '.join(f'{G[g]} {wsh[g]:.3f}' for g in range(4)) + ' | scored rows ' + ' '.join(f'{G[g]} {int(nrow[g])}' for g in range(4)))
print(f'{"":22s}     all ' + ' '.join(f'{g:>8s}' for g in G) + '   all-but-head/tail')
for i, n in enumerate(names):
    print(f'{n:22s} {corr(T.sum(0), i):7.4f} ' + ' '.join(f'{corr(T[g], i):8.4f}' for g in range(4)) + f'   {corr(T[0] + T[1], i):7.4f}')
rs = np.random.RandomState(7); B = 1000
for i, n in enumerate(names[1:], 1):
    D = np.zeros((B, 6))
    for b in range(B):
        ii = rs.randint(0, len(jj), len(jj)); Tb = MOM[ii].sum(0)
        D[b] = [corr(Tb.sum(0), i) - corr(Tb.sum(0), 0)] + [corr(Tb[g], i) - corr(Tb[g], 0) for g in range(4)] + [corr(Tb[0] + Tb[1], i) - corr(Tb[0] + Tb[1], 0)]
    print(f'  {n} - {names[0]} (1e-4, sd): all {1e4 * D[:, 0].mean():+6.1f} ({1e4 * D[:, 0].std():.1f}) | ' + ' | '.join(f'{G[g]} {1e4 * np.nanmean(D[:, 1 + g]):+7.1f} ({1e4 * np.nanstd(D[:, 1 + g]):.1f})' for g in range(4)) + f' | young+mid only {1e4 * D[:, 5].mean():+6.1f} ({1e4 * D[:, 5].std():.1f})')
