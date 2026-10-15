"""Where is the missing score? between-sequence level vs within-sequence dynamics; per-regime; oracle shifts/scales."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); UV = np.load(D + 'valid_unit.npy')
z = np.load('/dev/shm/q_Q1.npz'); P = z['v'].astype(np.float32); Y = np.clip(np.asarray(VY[:]), -2, 2); M = VM.copy(); M[:, :99] = False
reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
def wp(y, p, w): 
    s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s; return ((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))
for t in (0, 1):
    y = Y[..., t].astype(np.float64); p = np.clip(P[..., t], -2, 2).astype(np.float64); w = np.abs(y) * M
    W = w.sum(1); ok = W > 0; my = np.where(ok, (w * y).sum(1) / np.maximum(W, 1e-9), 0); mp = np.where(ok, (w * p).sum(1) / np.maximum(W, 1e-9), 0)
    gm = (w * y).sum() / w.sum(); tot = (w * (y - gm) ** 2).sum(); btw = (W * (my - gm) ** 2).sum()
    print(f'--- t{t}: score {wp(y, p, w):.4f} | varianza pesata del target: tra sequenze {btw / tot:.1%}, dentro le sequenze {1 - btw / tot:.1%}')
    print(f'    corr. pesata tra medie per sequenza (vero vs previsto): {wp(my, mp, W):.4f}')
    yc = y - my[:, None]; pc = p - mp[:, None]; print(f'    score solo sulla parte DENTRO la sequenza (medie tolte): {wp(yc, pc, w):.4f}')
    print(f'    oracolo: media per sequenza giusta, dinamica del modello: {wp(y, pc + my[:, None], w):.4f}')
    print(f'    oracolo: dinamica giusta, media per sequenza del modello:  {wp(y, yc + mp[:, None], w):.4f}')
    for r in range(4):
        k = reg == r; print(f'    regime {r}: peso {w[k].sum() / w.sum():.1%}  score {wp(y[k], p[k], w[k]):.4f}  tra-seq {((W[k] * (my[k] - (w[k]*y[k]).sum()/w[k].sum()) ** 2).sum() / (w[k] * (y[k] - (w[k]*y[k]).sum()/w[k].sum()) ** 2).sum()):.1%}  corr medie {wp(my[k], mp[k], W[k]):.3f}')
    # per-sequence within score distribution
    sc = np.array([wp(y[i], p[i], w[i]) if W[i] > 0 else np.nan for i in range(len(y))])
    for r in range(4): k = (reg == r) & ok; print(f'    regime {r}: score per sequenza quantili 10/50/90: {np.nanquantile(sc[k], [.1, .5, .9]).round(3)}')
