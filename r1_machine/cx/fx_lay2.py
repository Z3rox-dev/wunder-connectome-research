"""Layouts with age-cell dependent mixes on the two clean judges (honest nets only).
usage: fx_lay.py hold|v2 REG ALIAS=FILE [ALIAS=FILE ...] -- LABEL=SPEC [LABEL=SPEC ...]
  SPEC = one cell spec for all 5 age cells (0-20, 20-100, 100-300, 300-1k, >=1k) or 5 specs separated by ';' ; cell spec = ALIAS:w+ALIAS:w...
prints the regime score of every layout and the paired bootstrap difference to the first one (1e-4)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
judge, reg = sys.argv[1], int(sys.argv[2]); rest = sys.argv[3:]; k = rest.index('--'); al = dict(a.split('=') for a in rest[:k]); lays = [a.split('=', 1) for a in rest[k + 1:]]
names = list(al.values()); ix = {a: i for i, a in enumerate(al)}; K = len(names)
if judge == 'hold':
    import fx_hj; MOM = fx_hj.moments(names)[fx_hj.RH == reg]; NC = 5
else:
    import fbm; MOM = fbm.moments(names)[fbm.sel(reg, split=(np.arange(1873) if judge == "va" else fbm.V2))]; NC = 5
def vec(spec):
    v = np.zeros(K)
    for t in spec.split('+'): a, w = t.split(':'); v[ix[a]] += float(w)
    return v
def red(spec):
    cs = spec.split(';'); cs = cs * NC if len(cs) == 1 else cs; assert len(cs) == NC, spec
    R = np.zeros((MOM.shape[0], 2, 3, 3))
    for c in range(NC):
        T = np.zeros((3, K + 2)); T[0, :K] = vec(cs[c]); T[1, K] = 1; T[2, K + 1] = 1
        R += np.einsum('ai,skij,bj->skab', T, MOM[:, c], T)
    return R
def corr(A):
    r = []
    for t in (0, 1):
        a = A[t]; s = a[2, 2]; cov = a[0, 1] / s - a[0, 2] * a[1, 2] / s ** 2; vp = a[0, 0] / s - (a[0, 2] / s) ** 2; vy = a[1, 1] / s - (a[1, 2] / s) ** 2; r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))
RS = [(lab, red(sp)) for lab, sp in lays]; n = MOM.shape[0]; rs = np.random.RandomState(7); B = 1000; D = np.zeros((B, len(RS)))
for b in range(B):
    ii = rs.randint(0, n, n); D[b] = [corr(R[ii].sum(0)) for _, R in RS]
print(f'[{judge} r{reg}, {n} pieces]')
for j, (lab, R) in enumerate(RS):
    d = D[:, j] - D[:, 0]; print(f'  {lab:14s} {corr(R.sum(0)):.5f}' + ('' if j == 0 else f'   {d.mean() * 1e4:+7.1f} ({d.std() * 1e4:4.1f}; {np.mean(d > 0):.2f})'))
