"""Blend sweep: base model + partner at weight w, scored on V1/V2/holdout (global WP). usage: python plots/blend_sweep.py BASE PARTNER [PARTNER2 ...]"""
import numpy as np, sys
sys.path.insert(0, "/workspace/cx"); from common import *
VX, VY = load("valid"); VM = np.asarray(np.load(D + "valid_m.npy", mmap_mode="r")[:]); yv = np.asarray(VY[:]); sp = splits()
X, Y = load("train"); PM = np.load(D + "train_pm.npy", mmap_mode="r"); idh = sp["hold"]; yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = (np.abs(y) * m[..., None]); out = []
    for k in range(2):
        yk, pk, wk = y[..., k].ravel(), p[..., k].ravel(), w[..., k].ravel(); s = wk.sum(); my, mp = (wk*yk).sum()/s, (wk*pk).sum()/s
        out.append(((wk*(yk-my)*(pk-mp)).sum()) / np.sqrt((wk*(yk-my)**2).sum() * (wk*(pk-mp)**2).sum()))
    return float(np.mean(out))
A = np.load(f"/dev/shm/q_{sys.argv[1]}.npz"); Av, Ah = A["v"].astype(np.float32), A["h"].astype(np.float32)
for nm in sys.argv[2:]:
    Z = np.load(f"/dev/shm/q_{nm}.npz"); Zv, Zh = Z["v"].astype(np.float32), Z["h"].astype(np.float32)
    print(f"blend {sys.argv[1]} + {nm}")
    for w in (0.0, 0.1, 0.2, 0.3, 0.5):
        pv = (1 - w) * Av + w * Zv; ph = (1 - w) * Ah + w * Zh
        print(f"  w={w}: V1 {wp(yv[sp['v1']], pv[sp['v1']], VM[sp['v1']]):.5f} V2 {wp(yv[sp['v2']], pv[sp['v2']], VM[sp['v2']]):.5f} holdout {wp(yh, ph, wh):.5f}")
