"""Honest student-level lineage analysis on V2 through moments (fbm.py).  usage: python an3.py [extra NAME ...]"""
import numpy as np, os, sys, itertools
sys.path.insert(0, '/workspace/cx')
from fbm import *
np.set_printoptions(linewidth=220, precision=4, suppress=True)
if not os.path.exists(PRED + 'TQU.npy'): os.symlink('/dev/shm/tch/valid_tchTQU.npy', PRED + 'TQU.npy')
BASE = ['STQU_s96', 'STQU_s197', 'STQU_s300', 'STB_s96', 'STB_s197', 'STQ0_s96', 'STQ0_s197', 'STW2R_s96', 'STW2R_s197', 'STW2C_s96', 'TQU']
names = [n for n in BASE + sys.argv[1:] if os.path.exists(PRED + n + '.npy')]; K = len(names); ix = {n: i for i, n in enumerate(names)}
MOM = moments(names)
def g(*ns):
    v = np.zeros(K)
    for n in ns: v[ix[n]] += 1.0 / len(ns)
    return v
GR = {'OLDA': g('STQU_s96', 'STQU_s197', 'STQU_s300'), 'OLDA1': g('STQU_s96'), 'OLDB': g('STB_s96', 'STB_s197'), 'W2R': g('STW2R_s96', 'STW2R_s197'), 'W2R1': g('STW2R_s96'), 'W2C1': g('STW2C_s96'), 'TQU': g('TQU')}
for nm, ns in (('W3T', ['STW3T_s96', 'STW3T_s197']), ('W3T1', ['STW3T_s96']), ('W3Q1', ['STW3Q_s96']), ('W2C', ['STW2C_s96', 'STW2C_s197'])):
    ns = [n for n in ns if n in ix]
    if ns and (len(ns) > 1 or nm.endswith('1')): GR[nm] = g(*ns)
QW = [1, 1, 1, 3, 5]
def row(v):
    out = [compose_score(MOM, [v] * 4), compose_score(MOM, [v] * 4, cw=QW)] + [corr(agg(MOM, sel(r)), v) for r in range(4)]
    out += [corr(agg(MOM, sel(3, notclu=1)), v)] + [corr(agg(MOM, sel(3, clu=c)), v) for c in range(3)]
    return out
print('== groups on V2:        ALL      QW      r0      r1      r2      r3     r3n      c0      c1      c2')
for nm, v in GR.items(): print(f'{nm:18s}' + ''.join(f'{x:8.4f}' for x in row(v)))
for r in range(4):
    print(f'\n-- r{r} by age cell (weight share ' + ' '.join(f'{agg(MOM, sel(r), [c])[0, K + 1, K + 1] / agg(MOM, sel(r))[0, K + 1, K + 1]:.3f}' for c in range(NC)) + ')   ' + ' '.join(f'{c:>8s}' for c in CELLN))
    for nm, v in GR.items(): print(f'{nm:18s}' + ' ' * 40 + ''.join(f'{corr(agg(MOM, sel(r), [c]), v):9.4f}' for c in range(NC)))
def pc(A, a, b):      # weighted correlation between two mixes (mean over targets)
    r = []
    for k in (0, 1):
        M_ = A[k]; s = M_[K + 1, K + 1]; va = np.zeros(K + 2); vb = np.zeros(K + 2); va[:K] = a; vb[:K] = b
        ma = va @ M_[:, K + 1] / s; mb = vb @ M_[:, K + 1] / s
        r.append((va @ M_ @ vb / s - ma * mb) / np.sqrt((va @ M_ @ va / s - ma * ma) * (vb @ M_ @ vb / s - mb * mb)))
    return float(np.mean(r))
keys = [k for k in ('OLDA', 'OLDB', 'W2R', 'W2C1', 'W3T', 'W3T1', 'W3Q1') if k in GR]
for r in range(4):
    A = agg(MOM, sel(r)); print(f'\n-- r{r}: |y|-weighted correlation between lineage predictions', keys)
    print(np.array([[pc(A, GR[a], GR[b]) for b in keys] for a in keys]))
print('\n== pair mixes per regime: A, B, 50/50, best w (fit on half 1 -> scored on half 2 and swapped, mean)')
rng = np.random.RandomState(7); half = np.zeros(N, bool)
for r in range(4):
    ii = rng.permutation(np.flatnonzero(sel(r))); half[ii[: len(ii) // 2]] = True
ws = np.linspace(0, 1, 21)
for a, b in itertools.combinations(keys, 2):
    line = f'{a:6s}+{b:6s}'
    for r in range(4):
        A = agg(MOM, sel(r)); sa, sb, s5 = corr(A, GR[a]), corr(A, GR[b]), corr(A, .5 * GR[a] + .5 * GR[b]); cf = []
        for h in (True, False):
            Af = agg(MOM, sel(r) & (half == h)); At = agg(MOM, sel(r) & (half != h)); wb = max(ws, key=lambda w: corr(Af, w * GR[a] + (1 - w) * GR[b])); cf.append((corr(At, wb * GR[a] + (1 - wb) * GR[b]) - max(corr(At, GR[a]), corr(At, GR[b])), wb))
        line += f' | r{r} {sa:.4f} {sb:.4f} 50/50 {s5:.4f} ({(s5 - max(sa, sb)) * 1e4:+5.1f}) xfit {np.mean([c[0] for c in cf]) * 1e4:+5.1f} w {cf[0][1]:.2f}/{cf[1][1]:.2f}'
    print(line)
print('\n== student minus teacher TQU by cell (x1e4): same-teacher students only')
for r in range(4):
    for nm in [k for k in ('OLDA', 'OLDB', 'W2C1', 'W3T', 'W3T1', 'W3Q1') if k in GR]:
        print(f'r{r} {nm:6s} all {(corr(agg(MOM, sel(r)), GR[nm]) - corr(agg(MOM, sel(r)), GR["TQU"])) * 1e4:+6.1f} | ' + ' '.join(f'{(corr(agg(MOM, sel(r), [c]), GR[nm]) - corr(agg(MOM, sel(r), [c]), GR["TQU"])) * 1e4:+7.1f}' for c in range(NC)))
print('\n== bootstrap sd (x1e4) of paired global differences, test of n sequences drawn like V2')
O = GR['OLDA']
cases = [('seed vs seed: STQU_s96 vs STQU_s197 (all regimes)', [g('STQU_s96')] * 4, [g('STQU_s197')] * 4), ('r3 only: W2R vs OLDA', [O, O, O, GR['W2R']], [O] * 4), ('r3 only: OLDB vs OLDA', [O, O, O, GR['OLDB']], [O] * 4), ('r1+r2: W2R vs OLDA', [O, GR['W2R'], GR['W2R'], O], [O] * 4), ('r0 only: W2C1 vs OLDA', [GR['W2C1'], O, O, O], [O] * 4)]
for nm, a, b in cases:
    print(f'  {nm:52s}' + ' '.join(f'n={n}: {boot_delta(MOM, a, b, n)[0] * 1e4:+5.1f} sd {boot_delta(MOM, a, b, n)[1] * 1e4:4.1f} |' for n in (600, 1970)))
