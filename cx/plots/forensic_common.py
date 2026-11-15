"""Shared helpers for forensic_* checks: baseline = mean of 8 train-only LE8T members (s300..s1000), metric wp."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
D = '/workspace/cx/data/'
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); REG = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
BF = '/workspace/cx/plots/forensic_base.npy'
def base():
    if not os.path.exists(BF):
        s = None
        for sd in range(300, 1001, 100):
            v = np.load(f'/dev/shm/q_LE8T_s{sd}.npz')['v'].astype(np.float32)
            s = v if s is None else s + v
        np.save(BF, (s / 8).astype(np.float16))
    return np.load(BF, mmap_mode='r')
def wp(y, p, w=None):
    """y,p 1-d arrays; w extra weights (e.g. mask)"""
    y = np.clip(np.asarray(y, np.float64), -2, 2); p = np.clip(np.asarray(p, np.float64), -2, 2)
    ww = np.abs(y) if w is None else np.abs(y) * w
    s = ww.sum(); my = (ww * y).sum() / s; mp = (ww * p).sum() / s
    return float((ww * (y - my) * (p - mp)).sum() / np.sqrt((ww * (y - my) ** 2).sum() * (ww * (p - mp) ** 2).sum()))
def score(Y, P, M):
    """Y,P (...,2) arrays, M bool same leading shape"""
    return np.mean([wp(Y[..., k][M], P[..., k][M]) for k in range(2)])
