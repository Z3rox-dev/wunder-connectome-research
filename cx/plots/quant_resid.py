"""Quant-hypothesis screening without training: does the current student's residual still depend on
 (A) long-memory signed trade flow (Lillo-Farmer / Bouchaud propagator; EMAs of trade-group A minus B at tau 64..4096 rows, beyond the ~200-row RNN memory),
 (B) hidden-liquidity / refill dynamics of the decoded best queues (large tick: unmix comp 4 = best bid, comp 10 = best ask; EMAs of refills and depletions)?
Weighted LS correction of the residual fit on V1 scored rows, scored on V2 (all regimes and large tick only)."""
import sys, numpy as np, torch
from scipy.signal import lfilter
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits()
UV = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/q_UT10_s96.npz')['v'].astype(np.float32); NS = len(VY)
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))]).cuda()
def ema(z, tau): a = 1.0 / tau; return lfilter([a], [1, -(1 - a)], z, axis=0).astype(np.float32)
TA = (64, 256, 1024, 4096); TB = (16, 64, 256)
FA = np.zeros((NS, L, 2 * len(TA)), np.float32); FB = np.zeros((NS, L, 4 * len(TB)), np.float32)
for i in range(NS):
    x = np.asarray(VX[i], np.float32); dx = np.vstack([np.zeros((1, 112), np.float32), np.diff(x, axis=0)])
    cA = (np.abs(dx[:, 44:48]).sum(1) > 0).astype(np.float32); cB = (np.abs(dx[:, 48:52]).sum(1) > 0).astype(np.float32)
    s = cA - cB; act = cA + cB
    for j, t in enumerate(TA):
        es, ea = ema(s, t), ema(act, t); FA[i, :, 2 * j] = es / (ea + 1e-3); FA[i, :, 2 * j + 1] = es * np.sqrt(t)
    with torch.no_grad():
        xt = torch.from_numpy(x).cuda()[None]; u = um(xt, xt[:, 0])[0].float().cpu().numpy()
    dqb, dqa = u[:, 11 + 4], u[:, 44 + 11 + 10]; qc = (x[:, 110] < -5).astype(np.float32)      # a6 sentinel = i0 quote change row
    nb = 1 - qc
    feats = [np.maximum(dqb, 0) * nb, np.maximum(-dqb, 0) * nb, np.maximum(dqa, 0) * nb, np.maximum(-dqa, 0) * nb]   # refills / depletions without quote change
    for j, t in enumerate(TB):
        for q, z in enumerate(feats): FB[i, :, 4 * j + q] = ema(z, t)
    if i % 300 == 0: print('seq', i, flush=True)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
v1, v2 = sp['v1'], sp['v2']; big = np.abs(UV - 0.657) < 0.03
def test(name, F, sel_big=False):
    i1 = v1[big[v1]] if sel_big else v1; i2 = v2[big[v2]] if sel_big else v2
    base = wp(yv[i2], P[i2], VM[i2]); P2 = P[i2].copy()
    X1 = np.concatenate([F[i1], np.ones(F[i1].shape[:2] + (1,), np.float32)], -1); X2 = np.concatenate([F[i2], np.ones(F[i2].shape[:2] + (1,), np.float32)], -1)
    for k in range(2):
        y1 = np.clip(yv[i1][..., k], -2, 2); e1 = (y1 - np.clip(P[i1][..., k], -2, 2)).ravel(); w1 = (np.abs(y1) * VM[i1]).ravel(); s = w1 > 0
        Fm = X1.reshape(-1, X1.shape[-1])[s]; Fw = Fm * w1[s, None]
        beta = np.linalg.solve(Fw.T @ Fm + 1e-2 * np.eye(Fm.shape[1]), Fw.T @ e1[s]); P2[..., k] += X2 @ beta
    print(f'{name:48s} {"large tick" if sel_big else "all":10s}: V2 base {base:.5f} -> {wp(yv[i2], P2, VM[i2]):.5f}  diff {wp(yv[i2], P2, VM[i2]) - base:+.5f}', flush=True)
test('(A) long-memory signed trade flow', FA); test('(A) long-memory signed trade flow', FA, True)
test('(B) best-queue refill / depletion EMAs', FB); test('(B) best-queue refill / depletion EMAs', FB, True)
test('(A+B)', np.concatenate([FA, FB], -1), True)
