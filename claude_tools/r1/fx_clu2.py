"""Difference between two prediction specs on r3 by sub-market (c0 / c1 / c2), hold and V2, with bootstrap sd.   usage: fx_clu2.py REF_SPEC SPEC [SPEC ...]    SPEC = NAME or NAME:w+NAME:w"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
D = '/workspace/cx/data/'; CT = np.load(D + 'lt_cluster_train.npy'); CV = np.load(D + 'lt_cluster_valid.npy'); WARM = 99
def terms(spec): return [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
specs = sys.argv[1:]
def acc(p, yy, ww):
    S = np.zeros((2, 6))
    for k in (0, 1):
        w_ = ww[k]; pp = np.clip(p[:, k], -2, 2).astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] = [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
    return S
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
def pred(pref, spec, idx): return sum(w * np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float32) for n, w in terms(spec))
yb, wb, _ = fx_hj.base(); RES = {'hold': [], 'V2': []}; CL = {'hold': [], 'V2': []}
for j in np.where(fx_hj.RH == 3)[0]:
    ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]; RES['hold'].append([acc(pred('/workspace/pred_hold/T_', s, j), yb[j], ww) for s in specs]); CL['hold'].append(int(CT[int(fx_hj.HOLD[j])]))
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); mm = np.asarray(M[s]).astype(np.float64).copy(); mm[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * mm for k in (0, 1)]
    RES['V2'].append([acc(pred(fbm.PRED, sp_, s), yy, ww) for sp_ in specs]); CL['V2'].append(int(CV[s]))
rs = np.random.RandomState(3); print('reference:', specs[0])
for J in ('hold', 'V2'):
    cl = np.array(CL[J]); R = np.array(RES[J]); tot = R[:, 0, 0, 0].sum(); print(f'== {J} r3 ({len(cl)} sequences): differences to the reference in 1e-4 (bootstrap sd)')
    for gn, q in [('all', np.ones(len(cl), bool)), ('no c1', cl != 1)] + [(f'c{k}', cl == k) for k in range(3)]:
        ix = np.where(q)[0]; bi = ix[rs.randint(0, len(ix), (200, len(ix)))]; line = f'  {gn:6s} n={len(ix):3d} share {R[ix, 0, 0, 0].sum() / tot:.3f} level {fin(R[ix, 0].sum(0)):.4f} |'
        for a in range(1, len(specs)):
            v = fin(R[ix, a].sum(0)) - fin(R[ix, 0].sum(0)); sd = np.std([fin(R[b_, a].sum(0)) - fin(R[b_, 0].sum(0)) for b_ in bi]); line += f' {specs[a][:34]:>34s} {1e4 * v:+7.1f} ({1e4 * sd:5.1f})'
        print(line)
