"""Is the model over-confident while the i0 book is FROZEN (no change at all in i0 cols 0-51)?  V2 large tick + small ticks, routed proxy.
Bins of rows since the last change of ANY i0 column (causal, known at prediction time): weight share, corr, slope of y on p (|y| weighted).
Then a causal fix: p * s(bin) with s fit on V1 rows (per regime group), judged on V2 (global metric)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); S = splits()
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (ld('VAlx_s96') + ld('VAlx_s197')) / 2, (ld('VAkr_s96') + ld('VAkr_s197')) / 2)
BINS = [0, 1, 3, 10, 30, 100, 300, 1000, 10 ** 9]
def collect(ids):
    G, F, Y, PP = [], [], [], []
    for i in ids:
        x = np.asarray(VX[i], np.float32); m = np.asarray(VM[i]).copy(); m[:99] = False
        chg = np.r_[True, (np.abs(np.diff(x[:, 0:52], axis=0)) > 1e-6).any(1)]; last = np.maximum.accumulate(np.where(chg, np.arange(L), 0)); fz = np.arange(L) - last
        G.append(np.full(m.sum(), reg[i])); F.append(fz[m]); Y.append(np.clip(np.asarray(VY[i], np.float32)[m], -2, 2)); PP.append(np.clip(P[i][m], -2, 2))
    return map(np.concatenate, (G, F, Y, PP))
def wp(y, p):
    o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
def slope(y, p):     # weighted LS slope of y on (p - mean), both targets pooled
    out = []
    for t in range(2):
        w = np.abs(y[:, t]); pm = (w * p[:, t]).sum() / w.sum(); ym = (w * y[:, t]).sum() / w.sum()
        out.append((w * (p[:, t] - pm) * (y[:, t] - ym)).sum() / (w * (p[:, t] - pm) ** 2).sum())
    return np.mean(out)
G1, F1, Y1, P1 = collect(S['v1']); G2, F2, Y2, P2 = collect(S['v2'])
b1 = np.digitize(F1, BINS) - 1; b2 = np.digitize(F2, BINS) - 1
for g, nm in ((3, 'large'), (0, 'tick .125')):
    print(f'\n{nm}: rows since last change of ANY i0 column')
    for k in range(len(BINS) - 1):
        s1 = (G1 == g) & (b1 == k); s2 = (G2 == g) & (b2 == k)
        if s2.sum() < 500: continue
        print(f'  {BINS[k]:>5}-{BINS[k+1]:<10} V2 weight share {np.abs(Y2[s2]).sum() / np.abs(Y2[G2 == g]).sum():.3f}  corr {wp(Y2[s2], P2[s2]):.3f}  slope V1 {slope(Y1[s1], P1[s1]):.2f} V2 {slope(Y2[s2], P2[s2]):.2f}')
base = wp(Y2, P2); print(f'\nV2 global base {base:.5f}')
# causal fix: shrink/expand around the regime-group V1 weighted mean, scale fit per (regime, frozen bin) on V1 as slope / overall slope
Q = P2.copy()
for g in range(4):
    sg = slope(Y1[G1 == g], P1[G1 == g])
    for k in range(len(BINS) - 1):
        s1 = (G1 == g) & (b1 == k); s2 = (G2 == g) & (b2 == k)
        if s1.sum() < 2000 or s2.sum() == 0: continue
        f = np.clip(slope(Y1[s1], P1[s1]) / sg, 0.5, 1.5); w = np.abs(Y1[G1 == g]); c = (w * P1[G1 == g]).sum(0) / w.sum(0)
        Q[s2] = c + (P2[s2] - c) * f
print(f'V2 global with per-(regime, frozen-bin) scale fit on V1: {wp(Y2, Q):.5f}  ({wp(Y2, Q) - base:+.5f})')
