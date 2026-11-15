"""Demonstrated-recoverable per segment: where another family (LRU, TCN; train-only) already beats minGRU at equal count, consistent on V1 and V2."""
import numpy as np; from lib import *
t = load(); reg = t['reg'].astype(int); clu = t['clu'].astype(int); seq = t['seq'].astype(int); row = t['row'].astype(int)
def get(names):
    return sum(np.load(f'/dev/shm/q_{n}.npz')['v'][seq, row].astype(np.float32) for n in names) / len(names)
G3 = get(['LE8T_s300', 'LE8T_s400', 'LE8T_s500']); L3 = get(['LE8LRUT_s96', 'LE8LRUT_s197', 'LE8LRUT_s300']); T1 = get(['LE8TCNT_s96']); G1 = get(['LE8T_s600'])
E8 = np.c_[t['p0'], t['p1']]; MIX = (8 * E8 + 3 * L3 + 2 * T1) / 13
for nm, P in (('G3', G3), ('L3', L3), ('T1', T1), ('G1', G1), ('MIX', MIX)):
    t[nm + '0'], t[nm + '1'] = P[:, 0], P[:, 1]
v1 = np.sort(np.random.RandomState(0).permutation(1873)[:936]); isv1 = np.isin(seq, v1)
print('globale: G3 %.4f L3 %.4f | G1 %.4f T1 %.4f | E8 %.4f MIX %.4f' % tuple(score(t, None, (n + '0', n + '1')) for n in ('G3', 'L3', 'G1', 'T1', 'p', 'MIX')) if False else '')
def sc(k, n): return score(t, k, (n + '0', n + '1')) if n != 'E8' else score(t, k)
print('globale: G3 %.4f L3 %.4f G1 %.4f T1 %.4f E8 %.4f MIX %.4f' % tuple(sc(np.ones(len(seq), bool), n) for n in ('G3', 'L3', 'G1', 'T1', 'E8', 'MIX')))
cell = np.where(reg < 3, reg, 3 + np.maximum(clu, 0)); CN = ['t.125', 't.241', 't.469', 'G c0', 'G c1', 'G c2']
ab = np.digitize(t['age'], [5, 20, 100, 500]); AN = ['0-4', '5-19', '20-99', '100-499', '500+']
nb = np.digitize(t['nxt'], [5, 20, 100]); NN = ['<5', '5-19', '20-99', '100+']
for title, segs, names in (('cella x eta', cell * 10 + ab, lambda i: f'{CN[i//10]} eta {AN[i%10]}'), ('cella x (futuro) prossimo cambio', cell * 10 + nb, lambda i: f'{CN[i//10]} prossimo {NN[i%10]}')):
    d = decomp(t, segs)
    print(f'\n== {title}: peso% | E8 | LRU3-GRU3 (V1, V2) | TCN1-GRU1 (V1, V2) | MIX-E8 (V1, V2) | sens(+.05)')
    for i in sorted(d, key=lambda i: -d[i][3]):
        if d[i][0] < .005: continue
        k = segs == i; o = []
        for a, b in (('L3', 'G3'), ('T1', 'G1'), ('MIX', 'E8')):
            o.append(' '.join(f'{sc(k & h, a) - sc(k & h, b):+.4f}' for h in (isv1, ~isv1)))
        print(f'  {names(i):28s} {100*d[i][0]:5.1f} | {sc(k, "E8"):.3f} | ' + ' | '.join(o) + f' | +{d[i][3]:.4f}')
