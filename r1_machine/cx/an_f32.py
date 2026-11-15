"""Honest effect of float32 inputs (site) vs float16-rounded inputs (training) on V2: per regime, per quiet cell, paired bootstrap over sequences."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
base = [n for n in ('STQU_s96', 'STQU_s197', 'STQU_s300', 'STW3T_s96', 'STW3T_s197', 'STW2C_s96') if os.path.exists(PRED + n + '_f32.npy')]
names = base + [n + '_f32' for n in base]; K = len(names); ix = {n: i for i, n in enumerate(names)}; MOM = moments(names, tag='f32_' + str(len(base)))
e = lambda n: np.eye(K)[ix[n]]
def boot(va, vb, s, cells=None, B=500, seed=0):
    idx = np.flatnonzero(s); rng = np.random.RandomState(seed); d = []
    for _ in range(B):
        ii = idx[rng.randint(0, len(idx), len(idx))]; A = agg(MOM, ii, cells); d.append(corr(A, va) - corr(A, vb))
    A = agg(MOM, idx, cells); return corr(A, va) - corr(A, vb), float(np.std(d))
def pc(A, a, b):
    r = []
    for k in (0, 1):
        M_ = A[k]; s = M_[K + 1, K + 1]; va = np.zeros(K + 2); vb = np.zeros(K + 2); va[:K] = a; vb[:K] = b; ma = va @ M_[:, K + 1] / s; mb = vb @ M_[:, K + 1] / s
        r.append((va @ M_ @ vb / s - ma * mb) / np.sqrt((va @ M_ @ va / s - ma * ma) * (vb @ M_ @ vb / s - mb * mb)))
    return float(np.mean(r))
print('float32-input minus float16-input, x1e4 [bootstrap sd]; pred corr = |y|-weighted correlation between the two prediction sets on evaluated rows')
for n in base:
    print(f'\n{n}')
    for r in range(4):
        s = sel(r); A = agg(MOM, s); d, sd = boot(e(n + '_f32'), e(n), s)
        print(f'  r{r}: {corr(A, e(n)):.4f} -> {corr(A, e(n + "_f32")):.4f}  {d * 1e4:+6.1f} [{sd * 1e4:4.1f}]  pred corr {pc(A, e(n), e(n + "_f32")):.4f} | cells ' + ' '.join(f'{(corr(agg(MOM, s, [c]), e(n + "_f32")) - corr(agg(MOM, s, [c]), e(n))) * 1e4:+7.1f}' for c in range(NC)))
# groups as deployed: r0 minGRU students, r1-r3 WL students
grp = lambda ns, suf: sum(e(x + suf) for x in ns) / len(ns)
A0 = [x for x in base if x.startswith('STQU')]; W = [x for x in base if x.startswith('STW')]
if A0 and W:
    f16 = [grp(A0, ''), grp(W, ''), grp(W, ''), grp(W, '')]; f32 = [grp(A0, '_f32'), grp(W, '_f32'), grp(W, '_f32'), grp(W, '_f32')]
    d, sd = boot_delta(MOM, f32, f16, n=1970); s16 = compose_score(MOM, f16); print(f'\nDEPLOYED LAYOUT (r0 minGRU x{len(A0)}, r1-r3 WL x{len(W)}) global V2: float16 inputs {s16:.4f} -> float32 inputs {s16 + d:.4f}  delta {d * 1e4:+5.1f}e-4 [sd on a 1970-sequence test {sd * 1e4:.1f}]')
    for qw, lab in (([1, 1, 1, 3, 5], 'quiet weights 1/3/5'), ([1, 1, 1, 10, 20], 'quiet weights 1/10/20')):
        print(f'   with {lab}: {compose_score(MOM, f16, cw=qw):.4f} -> {compose_score(MOM, f32, cw=qw):.4f}  delta {(compose_score(MOM, f32, cw=qw) - compose_score(MOM, f16, cw=qw)) * 1e4:+5.1f}e-4')
    for r in range(4):
        s = sel(r); A = agg(MOM, s); d, sd = boot(f32[r], f16[r], s); print(f'   r{r} group: {corr(A, f16[r]):.4f} -> {corr(A, f32[r]):.4f}  {d * 1e4:+6.1f} [{sd * 1e4:4.1f}] | cells ' + ' '.join(f'{(corr(agg(MOM, s, [c]), f32[r]) - corr(agg(MOM, s, [c]), f16[r])) * 1e4:+7.1f}' for c in range(NC)))
