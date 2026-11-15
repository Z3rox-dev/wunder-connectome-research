"""Per-window (causal) routing vs per-sequence routing between minGRU members (LE8T, train-only) and LRU members (LE8LRUT, train-only)
on the large tick, all validation out of sample. Matched ensemble size 3 vs 3, plus 8-minGRU reference."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f4_prevedibilita'); from common_f4 import wp1
c = dict(np.load('rows_big.npz')); u = .657
seq = c['seqi']; row = c['row'].astype(int); st = c['st']; cl = c['cl']; half = c['half']
y0, y1 = c['y0'] * u, c['y1'] * u
def load(names):
    P = np.zeros((len(seq), 2), np.float64)
    for n in names:
        v = np.load(f'/dev/shm/q_{n}.npz')['v']
        P += v[seq, row].astype(np.float64)
    return P / len(names)
G3 = load(['LE8T_s300', 'LE8T_s400', 'LE8T_s500']); R3 = load(['LE8LRUT_s96', 'LE8LRUT_s197', 'LE8LRUT_s300']); G8 = np.c_[c['p0'], c['p1']].astype(np.float64)
def wp(P, m): return .5 * (wp1(y0[m], P[m, 0]) + wp1(y1[m], P[m, 1]))
cells = [('tutto', np.ones(len(seq), bool))] + [(f'st{s}', st == s) for s in (-1, 0, 1, 2)] + [(f'seq c{k}', cl == k) for k in range(3)]
def show(nm, P, ref=G3):
    print(f'{nm:34s} ' + '  '.join(f'{cn} {wp(P, m):.4f}({wp(P, m) - wp(ref, m):+.4f})' for cn, m in cells) + '  | V1/V2 ' + '/'.join(f'{wp(P, half == h) - wp(ref, half == h):+.4f}' for h in (0, 1)), flush=True)
show('minGRU x3 (rif)', G3); show('LRU x3', R3); show('minGRU x8', G8); show('media minGRU3+LRU3', (G3 + R3) / 2)
# routers
st1 = (st == 1)[:, None]; c1 = (cl == 1)[:, None]
show('router per sequenza: c1 -> LRU', np.where(c1, R3, G3))
show('router per finestra: stato1 -> LRU', np.where(st1, R3, G3))
show('per finestra: stato1 -> media', np.where(st1, (G3 + R3) / 2, G3))
show('per finestra: stato1 -> .25G+.75R', np.where(st1, .25 * G3 + .75 * R3, G3))
mix = (G3 + R3) / 2
show('media ovunque, stato1 -> LRU', np.where(st1, R3, mix), ref=mix)
