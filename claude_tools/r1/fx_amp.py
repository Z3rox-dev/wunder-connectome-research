"""Package-level composite of twins on one judge: per-regime layouts (fx_lay spec language), then the GLOBAL pooled score as a function of per-regime amplitude factors
and of per-target factors.  usage: fx_amp.py hold|v2 ALIAS=FILE ... -- R0SPEC R1SPEC R2SPEC R3SPEC"""
import numpy as np, sys, itertools
sys.path.insert(0, '/workspace/cx')
judge = sys.argv[1]; rest = sys.argv[2:]; k = rest.index('--'); al = dict(a.split('=') for a in rest[:k]); specs = rest[k + 1:]; assert len(specs) == 4
names = list(al.values()); ix = {a: i for i, a in enumerate(al)}; K = len(names); NC = 5
if judge == 'hold':
    import fx_hj; MOM = fx_hj.moments(names); REG = fx_hj.RH
else:
    import fbm; M0 = fbm.moments(names); inv = fbm.sel(None); MOM = M0[inv]; REG = fbm.RV[inv]
def vec(spec):
    v = np.zeros(K)
    for t in spec.split('+'): a, w = t.split(':'); v[ix[a]] += float(w)
    return v
n = MOM.shape[0]; R = np.zeros((n, 2, 3, 3))
for r in range(4):
    cs = specs[r].split(';'); cs = cs * NC if len(cs) == 1 else cs; m = REG == r
    for c in range(NC):
        T = np.zeros((3, K + 2)); T[0, :K] = vec(cs[c]); T[1, K] = 1; T[2, K + 1] = 1
        R[m] += np.einsum('ai,skij,bj->skab', T, MOM[m][:, c], T)
def corr(A):
    r = []
    for t in (0, 1):
        a = A[t]; s = a[2, 2]; cov = a[0, 1] / s - a[0, 2] * a[1, 2] / s ** 2; vp = a[0, 0] / s - (a[0, 2] / s) ** 2; vy = a[1, 1] / s - (a[1, 2] / s) ** 2; r.append(cov / np.sqrt(max(vp * vy, 1e-30)))
    return float(np.mean(r))
def scaled(sr, st=(1.0, 1.0)):
    out = np.zeros((n, 2, 3, 3))
    for r in range(4):
        m = REG == r
        for t in (0, 1):
            f = sr[r] * st[t]; D = np.diag([f, 1.0, 1.0]); out[m, t] = D @ R[m, t] @ D
    return out
base = corr(R.sum(0)); print(f'[{judge}] global composite {base:.5f}   per regime: ' + ' '.join(f'r{r} {corr(R[REG == r].sum(0)):.5f}' for r in range(4)))
rs = np.random.RandomState(3); BI = [rs.randint(0, n, n) for _ in range(300)]
def gain(sr, st=(1.0, 1.0)):
    S = scaled(sr, st); g = corr(S.sum(0)) - base; d = np.array([corr(S[ii].sum(0)) - corr(R[ii].sum(0)) for ii in BI]); return g * 1e4, d.std() * 1e4
print('one regime at a time (factor: gain 1e-4 (sd)):')
for r in range(4):
    line = f'  r{r}: '
    for f in (0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.25):
        sr = [1.0] * 4; sr[r] = f; g, sd = gain(sr); line += f'{f:.2f}: {g:+5.2f} ({sd:.2f})  '
    print(line)
best = None
for comb in itertools.product((0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2), repeat=3):
    sr = [1.0] + list(comb)      # r0 fixed (only ratios matter)
    S = scaled(sr); g = corr(S.sum(0)) - base
    if best is None or g > best[0]: best = (g, sr)
g, sd = gain(best[1]); print(f'best ratio grid (r0 = 1): {best[1]}  gain {g:+.2f} ({sd:.2f})')
print('per target: ' + '  '.join(f't0x{f:.2f}: {gain([1] * 4, (f, 1.0))[0]:+5.2f}' for f in (0.9, 0.95, 1.05, 1.1)))
if len(sys.argv) and '--apply' in rest[:0]: pass
import os
ap = os.environ.get('AMP_APPLY', '')
if ap:
    sr = [float(v) for v in ap.split(',')]; g, sd = gain(sr); print(f'applied {sr}: gain {g:+.2f} ({sd:.2f})')
