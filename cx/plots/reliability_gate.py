"""Offline check of a reliability-gated readout: shrink the 5-student ensemble mean where the students disagree. p' = pbar * g(sigma)."""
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
names = ["UT10_s96", "UT10_s197", "UT10_s300", "UT10_s400", "UT10_s500"]
Zs = [np.load(f"/dev/shm/q_{n}.npz") for n in names]
Pv = np.stack([z["v"].astype(np.float32) for z in Zs]); Ph = np.stack([z["h"].astype(np.float32) for z in Zs])
pv, ph = Pv.mean(0), Ph.mean(0); sv, sh = Pv.std(0), Ph.std(0)
print("disagreement std: median", np.median(sv[VM > 0]), "90%", np.percentile(sv[VM > 0], 90), "| mean |p|", np.abs(pv[VM > 0]).mean())
print(f"ensemble: V1 {wp(yv[sp['v1']], pv[sp['v1']], VM[sp['v1']]):.5f} V2 {wp(yv[sp['v2']], pv[sp['v2']], VM[sp['v2']]):.5f} holdout {wp(yh, ph, wh):.5f}")
s0 = np.median(sv[VM > 0])
for form in ("inv", "exp"):
    for k in (0.25, 0.5, 1.0, 2.0):
        g = (lambda s: 1.0 / (1.0 + k * (s / s0))) if form == "inv" else (lambda s: np.exp(-k * (s / s0) ** 2))
        qv, qh = pv * g(sv), ph * g(sh)
        print(f"{form} k={k}: V1 {wp(yv[sp['v1']], qv[sp['v1']], VM[sp['v1']]):.5f} V2 {wp(yv[sp['v2']], qv[sp['v2']], VM[sp['v2']]):.5f} holdout {wp(yh, qh, wh):.5f}")
# also: does disagreement predict |error|? (corr on scored rows)
e = np.abs(np.clip(yv, -2, 2) - np.clip(pv, -2, 2))[VM > 0]; print("corr(disagreement, |error|) t0", np.corrcoef(sv[VM > 0][:, 0], e[:, 0])[0, 1], "t1", np.corrcoef(sv[VM > 0][:, 1], e[:, 1])[0, 1])
