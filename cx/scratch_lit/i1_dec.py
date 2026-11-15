import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from path import reg, X
DW = np.load('/workspace/cx/eda2/f4_prevedibilita/dir_w.npy')
for g in range(4):
    out0, out1 = [], []
    for s in np.flatnonzero(reg == g)[:40]:
        x = np.asarray(X[s], np.float32)
        ev0 = np.flatnonzero(x[1:, 110] < -5) + 1
        d0 = np.c_[x[ev0, :22] - x[ev0 - 1, :22], np.ones(len(ev0))] @ DW[g, 1]; out0.append(d0)
        dx1 = x[1:, 52:74] - x[:-1, 52:74]; ch = np.flatnonzero(np.abs(dx1).sum(1) > 1e-3) + 1
        for gg in range(4):
            pass
        d1 = np.stack([np.c_[x[ch, 52:74] - x[ch - 1, 52:74], np.ones(len(ch))] @ DW[gg, 1] for gg in range(4)], 1); out1.append(d1)
    o0 = np.concatenate(out0); o1 = np.concatenate(out1)
    print(f'reg {g}: i0 events decoded dmid: |d|>.3 frac {(np.abs(o0)>.3).mean():.3f}, quantiles {np.quantile(o0,[.05,.25,.5,.75,.95]).round(2)}')
    for gg in range(4):
        v = o1[:, gg]; print(f'    i1 changes with DW[{gg}]: n {len(v)} quantiles {np.quantile(v,[.05,.25,.5,.75,.95]).round(2)} |d|>.3 {(np.abs(v)>.3).mean():.3f}')
