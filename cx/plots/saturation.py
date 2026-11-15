"""Large tick, scored valid rows: does score depend on i0 volume columns being saturated at the +-2.33 clip?"""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
P = np.load('/dev/shm/v_MG8_d192L2_e14.npy', mmap_mode='r'); big = np.flatnonzero(np.abs(UV - 0.657) < 0.03)
Y, Pp, S, Q, NS = [], [], [], [], []
for g in big:
    m = np.asarray(VM[g]).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[g], dtype=np.float32); ev = x[:, 110] < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6))
    sat = (np.abs(x[:, 22:44]) >= 2.32)                                   # i0 volume block
    Y.append(np.clip(np.asarray(VY[g])[m], -2, 2)); Pp.append(np.asarray(P[g])[m].astype(np.float32)); S.append((np.arange(L) - last)[m]); NS.append(sat.sum(1)[m])
Y, Pp, S, NS = map(np.concatenate, (Y, Pp, S, NS))
def wp(y, p):
    w = np.abs(y); my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum()
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum() + 1e-12)
sc = lambda k: np.mean([wp(Y[k, t], Pp[k, t]) for t in (0, 1)]); W = np.abs(Y).sum()
print(f'{"gruppo":40s} peso   score')
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 23)):
    k = (NS >= lo) & (NS < hi); print(f'colonne volume i0 sature {lo}-{hi - 1:2d}            {np.abs(Y[k]).sum() / W:6.1%}  {sc(k):.3f}')
for lo, hi in ((0, 51), (51, 201), (201, 10 ** 9)):
    k = (S >= lo) & (S < hi); print(f'righe dal cambio {lo}-{hi - 1 if hi < 10 ** 9 else "oltre":5}: quota con almeno 1 colonna satura {(NS[k] > 0).mean():.0%}, media colonne sature {NS[k].mean():.2f}')
