"""Are the extras a0..a7 (cols 104-111) really invariant under the bid/ask mirror?  Correlation of each extra (z as given) with SIGNED quantities: imbalance of the best volumes, mid echo e, signed dv, label difference y0 - y1; and with |e| as a symmetric reference.  CPU."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
torch.set_num_threads(2); VX, VY = load('valid'); MT = MirrorT(); ns = int(sys.argv[1]) if len(sys.argv) > 1 else 24
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); r_ = np.random.RandomState(2)
def cz(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))
for k in range(4):
    idx = np.sort(r_.choice(np.flatnonzero(rv == k), ns, replace=False)); xs = torch.from_numpy(np.asarray(VX[idx])[:, WARM:]).float(); y = np.asarray(VY[idx])[:, WARM:].astype(np.float32); S = {}
    for nm, lo in (('i0', 0), ('i1', 52)):
        bb = 0 if lo == 0 else 2; v = [((MT.dec(MT.wq[k], xs[..., lo + 22 + 11 * sd:lo + 33 + 11 * sd]) @ MT.VA[bb + sd])[..., MT.vidx[sd]] * MT.vsgn[sd]).numpy() for sd in (0, 1)]
        S[nm + ' imb1'] = np.log(np.abs(v[0][..., 1]).clip(.5)) - np.log(np.abs(v[1][..., 1]).clip(.5)); S[nm + ' imb5'] = np.log(np.abs(v[0][..., 1:6]).sum(-1).clip(.5)) - np.log(np.abs(v[1][..., 1:6]).sum(-1).clip(.5))
        u = MT.dec(MT.pq[k], xs[..., lo:lo + 22]) / MT.nw; mb = (u[..., :11] @ MT.pA0.T).numpy(); S[nm + ' e'] = mb[..., 0]; S[nm + ' |e|'] = np.abs(mb[..., 0])
        w = (MT.dec(MT.vG[k], xs[..., lo + 48:lo + 52]) @ MT.Qv).numpy(); S[nm + ' buy-sell'] = np.arcsinh(w[..., 0]) - np.arcsinh(w[..., 2]); S[nm + ' buy+sell'] = np.arcsinh(w[..., 0]) + np.arcsinh(w[..., 2])
    S['y0-y1'] = y[..., 0] - y[..., 1]; S['|y0|+|y1|'] = np.abs(y).sum(-1); ex = xs[..., 104:112].numpy(); n = ex.shape[0] * ex.shape[1]
    print(f'--- r{k}  ({ns} sequences, {n} rows; se of a zero correlation ~ {1 / np.sqrt(n):.4f}, larger with autocorrelation)'); print(' ' * 14 + ' '.join(f'    a{j}' for j in range(8)))
    for nm, q in S.items(): print(f'{nm:<14s}' + ' '.join(f'{cz(ex[..., j].ravel().astype(np.float64), q.ravel().astype(np.float64)):+6.3f}' for j in range(8)), flush=True)
