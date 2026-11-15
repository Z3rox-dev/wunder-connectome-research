"""Per-regime x target affine recalibration (p -> a_rt * p + b_rt) of a train-only ensemble, fitted on one half of valid (V1 or V2)
to maximise the pooled weighted Pearson, evaluated on the other half. Tests whether between-regime scale/offset is suboptimal."""
import numpy as np, sys
from scipy.optimize import minimize
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
fs = sys.argv[1].split(','); P = sum(np.load(f)['v'][:, 99:].astype(np.float32) for f in fs) / len(fs)
y = np.asarray(VY)[:, 99:].astype(np.float32); m = np.asarray(VM)[:, 99:].astype(np.float32)
sp = splits()
def flat(ids, t):
    sel = m[ids] > 0; yy = np.clip(y[ids][..., t][sel], -2, 2); pp = P[ids][..., t][sel]; ww = np.abs(yy) * m[ids][sel]
    rr = np.broadcast_to(reg[ids][:, None], m[ids].shape)[sel]; return yy, pp, ww, rr
def wpc(yy, pp, ww):
    s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def apply(th, pp, rr, off):
    a = np.exp(th[:4])[rr]; b = (th[4:][rr] if off else 0); return np.clip(a * pp + b, -2, 2)
for fit, ev in (('v1', 'v2'), ('v2', 'v1')):
    for off in (0, 1):
        res = []
        for t in range(2):
            yf, pf, wf, rf = flat(sp[fit], t); ye, pe, we, re = flat(sp[ev], t)
            th0 = np.zeros(8 if off else 4)
            o = minimize(lambda th: -wpc(yf, apply(th, pf, rf, off), wf), th0, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=1e-7))
            base = wpc(ye, np.clip(pe, -2, 2), we); new = wpc(ye, apply(o.x, pe, re, off), we)
            res.append((base, new, np.round(np.exp(o.x[:4]), 3), np.round(o.x[4:], 3) if off else ''))
        print(f'fit {fit} -> eval {ev} offset={off}: base {np.mean([r[0] for r in res]):.5f} new {np.mean([r[1] for r in res]):.5f} delta {np.mean([r[1]-r[0] for r in res]):+.5f} | scales t0 {res[0][2]} t1 {res[1][2]} off {res[0][3]} {res[1][3]}', flush=True)
