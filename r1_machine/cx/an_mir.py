"""Honest verdict on the mirror in the distillation of the WorldLOB students (teacher TQU, train + V1x3, V2 never seen).
pairs: (STW3M_s96, STW3T_s96), (STW3M_s197, STW3T_s197), (STW2X_s96, STW2C_s96) -- whichever exist.  r1-r3 only (the WL students never serve r0)."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
have = lambda n: os.path.exists(PRED + n + '.npy')
pairs = [(m, t) for m, t in (('STW3M_s96', 'STW3T_s96cpu'), ('STW3M_s197', 'STW3T_s197'), ('STW2X_s96', 'STW2C_s96')) if have(m) and have(t)]
names = list(dict.fromkeys(['STQU_s96', 'STQU_s197', 'STQU_s300'] + [n for p in pairs for n in p])); K = len(names); ix = {n: i for i, n in enumerate(names)}
REGS = (1, 2, 3)
# predictions of CPU-inferred students are zero outside V2 x REGS: restrict every statistic to those sequences
MOM = moments(names, tag='mir_' + '_'.join(n for p in pairs for n in p)[:60])
def g(*ns):
    v = np.zeros(K)
    for n in ns: v[ix[n]] += 1.0 / len(ns)
    return v
def bsd(va, vb, s, B=400, seed=0, cw=None):      # bootstrap over the sequences of selection s of corr(va) - corr(vb)
    idx = np.flatnonzero(s); rng = np.random.RandomState(seed); d = []
    for _ in range(B):
        ii = idx[rng.randint(0, len(idx), len(idx))]; A = agg(MOM, ii, cw=cw); d.append(corr(A, va) - corr(A, vb))
    return float(np.std(d))
print('paired deltas (mirror - plain) x1e4 [bootstrap sd over sequences]:')
for m, t in pairs:
    print(f'\n{m} vs {t}')
    for r in REGS:
        s = sel(r); A = agg(MOM, s); d = corr(A, g(m)) - corr(A, g(t))
        line = f'  r{r}: {corr(A, g(t)):.4f} -> {corr(A, g(m)):.4f}  {d * 1e4:+6.1f} [{bsd(g(m), g(t), s) * 1e4:4.1f}]  cells ' + ' '.join(f'{(corr(agg(MOM, s, [c]), g(m)) - corr(agg(MOM, s, [c]), g(t))) * 1e4:+6.1f}' for c in range(NC))
        if r == 3:
            sn = sel(3, notclu=1); line += f' | r3 no c1 {(corr(agg(MOM, sn), g(m)) - corr(agg(MOM, sn), g(t))) * 1e4:+6.1f} [{bsd(g(m), g(t), sn) * 1e4:4.1f}]' + ''.join(f' c{c} {(corr(agg(MOM, sel(3, clu=c)), g(m)) - corr(agg(MOM, sel(3, clu=c)), g(t))) * 1e4:+6.1f}' for c in range(3))
        print(line)
# composite: r0 from the minGRU students (identical in both), r1-r3 from the WL student(s) with / without mirror
O = g('STQU_s96', 'STQU_s197', 'STQU_s300')
def comp(v): return [O, v, v, v]
ms = [m for m, t in pairs]; ts = [t for m, t in pairs]
if pairs:
    for lab, vm, vt in [('all available pairs averaged', g(*ms), g(*ts))] + [(f'{m} alone', g(m), g(t)) for m, t in pairs]:
        d, sd = boot_delta(MOM, comp(vm), comp(vt), n=1970); sn = compose_score(MOM, comp(vt)); print(f'\nGLOBAL V2, r1-r3 swapped ({lab}): {sn:.4f} -> {sn + d:.4f}  delta {d * 1e4:+5.1f}  [sd on a 1970-sequence test {sd * 1e4:4.1f}]')
        # same with r3 counted without c1 is not a global score; print the regime contributions instead
