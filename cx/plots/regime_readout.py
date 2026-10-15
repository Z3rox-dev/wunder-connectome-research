"""Oracle test: categorical readout with per-regime bin values (m1/m0 computed on train per regime) instead of global ones."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
name = sys.argv[1]
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); US = np.array((0.125, 0.241, 0.469, 0.657)); reg = lambda U: np.argmin(np.abs(U[:, None] - US[None]), 1)
rt, rv = reg(UT), reg(UV); E = torch.tensor(EDGES)
m1 = np.zeros((4, 2, 15)); m0 = np.zeros((4, 2, 15))
for r in range(4):
    ii = np.flatnonzero(rt == r)[:300]; y = torch.from_numpy(np.clip(np.asarray(Y[ii][:, 99:]), -2, 2).reshape(-1, 2))
    for k in range(2):
        b = torch.bucketize(y[:, k].contiguous(), E); c = torch.bincount(b, minlength=15).double().clamp_min(1)
        m1[r, k] = (torch.bincount(b, weights=(y[:, k].abs() * y[:, k]).double(), minlength=15) / c).numpy(); m0[r, k] = (torch.bincount(b, weights=y[:, k].abs().double(), minlength=15) / c).numpy()
ck = torch.load(f'runs/{name}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda().eval(); m.load_state_dict(ck['sd'])
print('valori per fascia (t0), regime 0 vs 3:', np.round(m1[0, 0] / np.maximum(m0[0, 0], 1e-9), 2), np.round(m1[3, 0] / np.maximum(m0[3, 0], 1e-9), 2))
idx = sp['v2']; P0 = np.zeros((len(idx), L, 2), np.float32); P1 = np.zeros_like(P0)
with torch.no_grad():
    for i in range(0, len(idx), 16):
        x = torch.from_numpy(np.asarray(VX[idx[i:i + 16]], dtype=np.float32)).cuda(); st = None; outs = []
        for t in range(0, L, 5000): o, st = m(x[:, t:t + 5000], st); outs.append(o.float())
        o = torch.cat(outs, 1); P0[i:i + 16] = o[..., :2].cpu().numpy()
        pr = o[..., 2:].view(o.shape[0], L, 2, 15).softmax(-1).cpu().numpy(); rr = rv[idx[i:i + 16]]
        a1 = m1[rr][:, None]; a0 = m0[rr][:, None]; P1[i:i + 16] = (pr * a1).sum(-1) / ((pr * a0).sum(-1) + 1e-4)
y = np.asarray(VY[idx]); mm = np.asarray(VM[idx])
print(f'{name} V2: readout globale {score(y, P0, mm)[0]:.4f} | readout per regime (regime noto) {score(y, P1, mm)[0]:.4f}')
