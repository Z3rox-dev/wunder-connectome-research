"""'Next period' judge for FIT-ONLY nets: every valid sequence (V1 + V2) is unseen.  Differences to a reference spec per regime (and per r3 sub-market), paired bootstrap over sequences.
usage: fx_fut.py REG REF_SPEC SPEC [SPEC ...]      SPEC = NAME or NAME:w+NAME:w   (files /dev/shm/pred/NAME.npy must hold V1 too: infer_w5_v1.py; sequences whose V1 rows are zero are dropped)
env FUT_SPLIT = va (default: V1 + V2) | v1 | v2"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
import fbm
from common import splits
D = '/workspace/cx/data/'; CV = np.load(D + 'lt_cluster_valid.npy'); WARM = 99; R = int(sys.argv[1]); specs = sys.argv[2:]; sp = splits()
def terms(spec): return [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
names = sorted({n for s in specs for n, _ in terms(s)}); F = {n: np.load(fbm.PRED + n + '.npy', mmap_mode='r') for n in names}
which = os.environ.get('FUT_SPLIT', 'va'); ids = np.sort(np.concatenate([sp['v1'], sp['v2']])) if which == 'va' else np.sort(sp[which]); ids = ids[fbm.RV[ids] == R]
ok = [int(s) for s in ids if all(float(np.abs(np.asarray(F[n][s][5000:5200], np.float32)).sum()) > 0 for n in names)]; print(f'r{R}: valid sequences {len(ids)}, with predictions from every net {len(ok)} ({which})')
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
    P = {n: np.asarray(F[n][s], np.float32) for n in names}; RES.append([acc(sum(w * P[n] for n, w in terms(sp_)), yy, ww) for sp_ in specs]); CL.append(int(CV[s]))
RES = np.array(RES); cl = np.array(CL); rs = np.random.RandomState(3); tot = RES[:, 0, 0, 0].sum(); print('reference:', specs[0], '| differences in 1e-4 on the regime (bootstrap sd)')
groups = [('all', np.ones(len(cl), bool))] + ([('no c1', cl != 1)] + [(f'c{k}', cl == k) for k in range(3)] if R == 3 else [])
for gn, q in groups:
    ix = np.where(q)[0]; bi = ix[rs.randint(0, len(ix), (300, len(ix)))]; line = f'  {gn:6s} n={len(ix):3d} share {RES[ix, 0, 0, 0].sum() / tot:.3f} level {fin(RES[ix, 0].sum(0)):.4f} |'
    for a in range(1, len(specs)):
        v = fin(RES[ix, a].sum(0)) - fin(RES[ix, 0].sum(0)); sd = np.std([fin(RES[b_, a].sum(0)) - fin(RES[b_, 0].sum(0)) for b_ in bi]); line += f' {specs[a][:30]:>30s} {1e4 * v:+7.1f} ({1e4 * sd:5.1f})'
    print(line)
