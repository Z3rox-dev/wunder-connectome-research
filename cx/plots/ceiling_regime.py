"""Information ceiling per regime: lookahead-5 model RB5_f0 (sees ALL columns 5 rows ahead; non-causal probe, out-of-sample on valid and holdout)
vs the causal ensemble ENS_UT3, valid vs holdout. If the lookahead model also loses its large-tick score in valid, the drop is intrinsic (less predictable outcomes)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); import common; from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']; yh = np.asarray(Y[idh]).astype(np.float32); wh = np.asarray(PM[idh]).astype(np.float32)
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')[idh]
ck = torch.load('runs/RB5_f0.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
common.LOOK[0] = 5; common.LOOK[1] = list(range(112))
pv = predict(m, VX, np.arange(len(VY)), bs=32); ph = predict(m, X, idh, bs=32); common.LOOK[0] = 0
E = np.load('/dev/shm/q_ENS_UT3.npz'); ev, eh = E['v'].astype(np.float32), E['h'].astype(np.float32)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
for tag, y, mm, U, pc, pl in (('valid', yv, VM, UV, ev, pv), ('holdout', yh, wh, UT, eh, ph)):
    print(f'== {tag}: all  causal {wp(y, pc, mm):.4f}  lookahead5 {wp(y, pl, mm):.4f}')
    for u in (0.125, 0.241, 0.469, 0.657):
        s = np.abs(U - u) < 0.03; c, l = wp(y[s], pc[s], mm[s]), wp(y[s], pl[s], mm[s])
        print(f'  unit {u}: causal {c:.4f}  lookahead5 {l:.4f}  gap {l - c:+.4f}', flush=True)
