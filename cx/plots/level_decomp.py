"""How much of the per-sequence target level does the model capture, and how does that evolve along the sequence?
Weighted (|y|, scored rows) decomposition for UT10_s96 on valid: between-sequence vs within-sequence parts, per regime and per position."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.clip(np.asarray(VY[:]), -2, 2); UV = np.load(D + 'valid_unit.npy')
P = np.clip(np.load('/dev/shm/q_UT10_s96.npz')['v'].astype(np.float32), -2, 2)
reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
def wcorr(a, b, w):
    ma = (w * a).sum() / w.sum(); mb = (w * b).sum() / w.sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
for t in (0, 1):
    m = VM.astype(bool); w = np.abs(yv[..., t]) * m; y = yv[..., t]; p = P[..., t]
    W = w.sum(1) + 1e-9; ylev = (w * y).sum(1) / W; plev = (w * p).sum(1) / W        # per-sequence weighted means
    tot = wcorr(y[m], p[m], w[m])
    yw = y - ylev[:, None]; pw = p - plev[:, None]
    within = wcorr(yw[m], pw[m], w[m]); between = wcorr(ylev, plev, W)
    vb = (W * (ylev - (W * ylev).sum() / W.sum()) ** 2).sum() / ((w * (y - (w * y).sum() / w.sum()) ** 2).sum())
    print(f't{t}: total {tot:.4f} | within-seq corr {within:.4f} | between-seq (level) corr {between:.4f} | share of target variance that is level {vb:.3f}')
    for r in range(4):
        k = reg == r; print(f'    regime {r}: level corr {wcorr(ylev[k], plev[k], W[k]):.3f}  level share {(W[k] * (ylev[k] - (W[k] * ylev[k]).sum() / W[k].sum()) ** 2).sum() / ((w[k] * (y[k] - (w[k] * y[k]).sum() / w[k].sum()) ** 2).sum()):.3f}')
    # does the model's level estimate improve along the sequence? level of the first half vs second half
    h = L // 2
    for nm, sl in (('first half', slice(0, h)), ('second half', slice(h, L))):
        ws = w[:, sl]; Ws = ws.sum(1) + 1e-9; yl = (ws * y[:, sl]).sum(1) / Ws; pl = (ws * p[:, sl]).sum(1) / Ws
        print(f'    {nm}: level corr {wcorr(yl, pl, Ws):.3f}')
    yl1 = (w[:, :h] * y[:, :h]).sum(1) / (w[:, :h].sum(1) + 1e-9); yl2 = (w[:, h:] * y[:, h:]).sum(1) / (w[:, h:].sum(1) + 1e-9)
    print(f'    persistence of the TRUE level, first half -> second half: corr {wcorr(yl1, yl2, w[:, h:].sum(1) + 1e-9):.3f}')
