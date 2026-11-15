"""Next-period judge of the r3 readout weight w15 for FIT-ONLY nets (all valid r3 sequences with predictions; prediction linear in w15 from the files at .4 and 1.0).
usage: fx_futro.py SPEC      SPEC = NAME or NAME:w+NAME:w  (needs NAME.npy and NAME_y10.npy with V1 rows filled)"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
import fbm
from common import splits
D = '/workspace/cx/data/'; CV = np.load(D + 'lt_cluster_valid.npy'); WARM = 99; spec = sys.argv[1]; sp = splits()
terms = [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
LO = {n: np.load(fbm.PRED + n + '.npy', mmap_mode='r') for n, _ in terms}; HI = {n: np.load(fbm.PRED + n + '_y10.npy', mmap_mode='r') for n, _ in terms}
which = os.environ.get('FUT_SPLIT', 'va'); ids = np.sort(np.concatenate([sp['v1'], sp['v2']])) if which == 'va' else np.sort(sp[which]); ids = ids[fbm.RV[ids] == 3]
ok = [int(s) for s in ids if all(float(np.abs(np.asarray(LO[n][s][5000:5200], np.float32)).sum()) > 0 and float(np.abs(np.asarray(HI[n][s][5000:5200], np.float32)).sum()) > 0 for n, _ in terms)]
WS = [0.0, 0.1, 0.25, 0.4, 0.55, 0.68, 0.85, 1.0]; print(f'{spec}: r3 valid sequences with both endpoint files {len(ok)} of {len(ids)} ({which})')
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
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); RES = []; CL = []
for s in ok:
    yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); mm = np.asarray(M[s]).astype(np.float64).copy(); mm[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * mm for k in (0, 1)]
    lo = sum(w * np.asarray(LO[n][s], np.float32) for n, w in terms); hi = sum(w * np.asarray(HI[n][s], np.float32) for n, w in terms); d = (hi - lo) / 0.6
    RES.append([acc(lo + (w - 0.4) * d, yy, ww) for w in WS]); CL.append(int(CV[s]))
RES = np.array(RES); cl = np.array(CL); rs = np.random.RandomState(3); ref = WS.index(0.68); print('differences to w15 = .68 in 1e-4 (bootstrap sd):   ' + '   '.join(f'w15 {w:.2f}' for w in WS))
for gn, q in [('all', np.ones(len(cl), bool)), ('no c1', cl != 1)] + [(f'c{k}', cl == k) for k in range(3)]:
    ix = np.where(q)[0]; bi = ix[rs.randint(0, len(ix), (300, len(ix)))]; line = f'  {gn:6s} n={len(ix):3d} level {fin(RES[ix, ref].sum(0)):.4f} |'
    for a in range(len(WS)):
        v = fin(RES[ix, a].sum(0)) - fin(RES[ix, ref].sum(0)); sd = np.std([fin(RES[b_, a].sum(0)) - fin(RES[b_, ref].sum(0)) for b_ in bi]); line += f' {1e4 * v:+6.1f} ({1e4 * sd:4.1f})'
    print(line)
