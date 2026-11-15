"""Large-tick map (V2, scored rows, routed proxy B = VAlx pair):
(1) how large-tick corr grows with next-move DIRECTION discrimination (AUC of p0-p1 for family sign(t0-t1)), via partial oracle mixing;
(2) direction AUC and weight share by situation (saturated i0 volumes, rows since last i0 quote change, sequence activity)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = v2[np.abs(U[v2] - 0.657) < 0.03]
P = (np.load('/dev/shm/q_VAlx_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_VAlx_s197.npz')['v'].astype(np.float32)) / 2
Y, Q, S, SAT, SINCE, ACT = [], [], [], [], [], []
for i in big:
    m = np.asarray(VM[i]).copy(); m[:99] = False
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2)
    ch = x[:, 110] < -5; idx = np.arange(L); last = np.maximum.accumulate(np.where(ch, idx, -1)); since = np.where(last >= 0, idx - last, 9999)
    sat = (np.abs(x[:, 22:44]) >= 2.32).any(1)
    Y.append(y[m]); Q.append(np.clip(P[i][m], -2, 2)); S.append(np.full(m.sum(), i)); SAT.append(sat[m]); SINCE.append(since[m]); ACT.append(np.full(m.sum(), ch[99:].mean()))
y, q, seq, sat, since, act = (np.concatenate(a) for a in (Y, Q, S, SAT, SINCE, ACT))
def wp(yy, pp):
    o = []
    for t in range(2):
        w = np.abs(yy[:, t]); s = w.sum(); my, mp = (w * yy[:, t]).sum() / s, (w * pp[:, t]).sum() / s
        o.append((w * (yy[:, t] - my) * (pp[:, t] - mp)).sum() / np.sqrt((w * (yy[:, t] - my) ** 2).sum() * (w * (pp[:, t] - mp) ** 2).sum()))
    return np.mean(o)
fam = np.sign(y[:, 0] - y[:, 1]); k = fam != 0; wfam = np.abs(y).sum(1)
def auc(sel, qq=q): return roc_auc_score(fam[sel & k] > 0, (qq[:, 0] - qq[:, 1])[sel & k], sample_weight=wfam[sel & k])
base = wp(y, q); print(f'large tick V2: corr {base:.4f}  weighted direction AUC {auc(np.ones(len(y), bool)):.4f}  rows {len(y)}')
print('\n(1) corr vs direction AUC (partial oracle: p0 += e*s, p1 -= e*s, s = true family sign)')
for e in (0.02, 0.05, 0.1, 0.2):
    qq = q.copy(); qq[:, 0] += e * fam; qq[:, 1] -= e * fam
    print(f'  e {e:.2f}: AUC {auc(np.ones(len(y), bool), qq):.4f}  corr {wp(y, qq):.4f}  ({wp(y, qq) - base:+.4f})')
print('\n(2) direction AUC by situation (weight share = share of |t0|+|t1|)')
tot = wfam.sum()
def row(nm, sel): print(f'  {nm:28s} share {wfam[sel].sum() / tot:.3f}  AUC {auc(sel):.4f}  corr {wp(y[sel], q[sel]):.4f}')
row('saturated i0 volume', sat); row('not saturated', ~sat)
for lo, hi in ((0, 0), (1, 3), (4, 15), (16, 60), (61, 300), (301, 9999)): row(f'rows since quote change {lo}-{hi}', (since >= lo) & (since <= hi))
qa = np.quantile(act, [0.25, 0.5, 0.75])
for j, (lo, hi) in enumerate(((0, qa[0]), (qa[0], qa[1]), (qa[1], qa[2]), (qa[2], 1))): row(f'activity quartile {j + 1}', (act >= lo) & (act < hi + (1e-9 if j == 3 else 0)))
print('\n(3) quiet x saturation')
for qn, qs in (('since<=15', since <= 15), ('since 16-60', (since > 15) & (since <= 60)), ('since>60', since > 60)):
    for sn, ss in (('sat', sat), ('unsat', ~sat)): row(f'{qn} {sn}', qs & ss)
print('\n(4) runs vs touches by quiet period (run = max(|t0|,|t1|) >= 1.5 units)')
run = np.abs(y).max(1) >= 1.5 * 0.657 / 0.657 * 1.0
U3 = 0.657
yt = np.round(y / U3); run = (np.abs(yt).max(1) >= 2)
for qn, qs in (('since<=15', since <= 15), ('since 16-60', (since > 15) & (since <= 60)), ('since>60', since > 60)):
    sel = qs & k; print(f'  {qn:12s} run share of rows {run[sel].mean():.3f}  run share of weight {wfam[sel & run].sum() / wfam[sel].sum():.3f}  AUC runs {auc(qs & run):.4f}  AUC touches {auc(qs & ~run):.4f}')
