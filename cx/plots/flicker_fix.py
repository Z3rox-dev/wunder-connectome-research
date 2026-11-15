"""Causal 'undo the transient row' test with existing train-only members (no retraining). For every completed i0 book flicker
x[t+2][:44] == x[t][:44] != x[t+1][:44], the book block of row t+1 is replaced by row t's (a-cols / trades kept). Predictions at the transient
rows themselves come from the ORIGINAL run (causal); rows >= t+2 from the modified run (= state recomputed after the flicker is seen)."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
names = sys.argv[1].split(','); NS = len(U); ids = np.arange(NS)
ms = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); ms.append(m)
P0 = np.zeros((NS, L, 2), np.float32); P1 = np.zeros_like(P0); TR = np.zeros((NS, L), bool); AF = np.zeros((NS, L), bool)
for i in range(0, NS, 32):
    x = np.asarray(VX[i:i + 32], np.float32); xm = x.copy()
    c = (np.abs(np.diff(x[:, :, :44], axis=1)) > 1e-4).any(-1)                          # (B,L-1) row t+1 != row t
    fl = c[:, :-1] & c[:, 1:] & (np.abs(x[:, 2:, :44] - x[:, :-2, :44]) < 1e-4).all(-1)   # (B,L-2) flicker with transient at t+1
    b, t = np.nonzero(fl); xm[b, t + 1, :44] = x[b, t, :44]
    tr = np.zeros(x.shape[:2], bool); tr[b, t + 1] = True; TR[i:i + 32] = tr
    af = np.zeros_like(tr)
    for lag in range(2, 7): af[b, np.minimum(t + lag, L - 1)] = True
    AF[i:i + 32] = af & ~tr
    for X_, out in ((x, P0), (xm, P1)):
        xt = torch.from_numpy(X_).cuda()
        for m in ms:
            st = None; ps = []
            with torch.no_grad():
                for a in range(0, L, 5000):
                    with torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(xt[:, a:a + 5000], st)
                    ps.append(o.float()[..., :2])
            out[i:i + 32] += torch.cat(ps, 1).cpu().numpy() / len(ms)
PF = np.where(TR[..., None], P0, P1)
y = np.clip(np.asarray(VY).astype(np.float32), -2, 2); mk = np.asarray(VM) > 0; mk[:, :99] = False
def wp(pr, sel):
    o = []
    for t in range(2):
        yy = y[..., t][sel]; pp = np.clip(pr[..., t][sel], -2, 2); ww = np.abs(yy); S = ww.sum(); my, mp = (ww * yy).sum() / S, (ww * pp).sum() / S
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
R = np.broadcast_to(reg[:, None], mk.shape)
print('transient rows share', TR[mk].mean().round(4), ' post-flicker rows share', AF[mk].mean().round(4))
for nm, sel in [('ALL', mk)] + [(f'r{g}', mk & (R == g)) for g in range(4)]:
    print(f'{nm}: orig {wp(P0, sel):.5f} fixed {wp(PF, sel):.5f} delta {wp(PF, sel) - wp(P0, sel):+.5f} | post-flicker rows orig {wp(P0, sel & AF):.4f} fixed {wp(PF, sel & AF):.4f}', flush=True)
