"""Post-hoc 2x2 cross-target coupling of a model's two outputs: p0' = p0 + c*p1, p1' = p1 + c*p0 (sweep c), scored on V1/V2/holdout."""
import numpy as np, sys
sys.path.insert(0, "/workspace/cx"); from common import *
VX, VY = load("valid"); VM = np.asarray(np.load(D + "valid_m.npy", mmap_mode="r")[:]); yv = np.asarray(VY[:]); sp = splits()
X, Y = load("train"); PM = np.load(D + "train_pm.npy", mmap_mode="r"); idh = sp["hold"]; yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = (np.abs(y) * m[..., None]); out = []
    for k in range(2):
        yk, pk, wk = y[..., k].ravel(), p[..., k].ravel(), w[..., k].ravel(); s = wk.sum(); my, mp = (wk*yk).sum()/s, (wk*pk).sum()/s
        out.append(((wk*(yk-my)*(pk-mp)).sum()) / np.sqrt((wk*(yk-my)**2).sum() * (wk*(pk-mp)**2).sum()))
    return float(np.mean(out)), out
A = np.load(f"/dev/shm/q_{sys.argv[1]}.npz"); Av, Ah = A["v"].astype(np.float32), A["h"].astype(np.float32)
print("corr(p0,p1) scored valid:", np.corrcoef(Av[VM > 0][:, 0], Av[VM > 0][:, 1])[0, 1], " corr(t0,t1):", np.corrcoef(yv[VM > 0][:, 0], yv[VM > 0][:, 1])[0, 1])
for c in (-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15):
    def mix(P): Q = P.copy(); Q[..., 0] = P[..., 0] + c * P[..., 1]; Q[..., 1] = P[..., 1] + c * P[..., 0]; return Q
    a, at = wp(yv[sp['v1']], mix(Av)[sp['v1']], VM[sp['v1']]); b, bt = wp(yv[sp['v2']], mix(Av)[sp['v2']], VM[sp['v2']]); h, _ = wp(yh, mix(Ah), wh)
    print(f"c={c:+.2f}: V1 {a:.5f} V2 {b:.5f} (t0 {bt[0]:.4f} t1 {bt[1]:.4f}) holdout {h:.5f}")
