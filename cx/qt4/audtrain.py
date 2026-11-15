"""Audit of the exact decodes on TRAIN (fp16) vs VALID (fp16, same precision): volumes runs/qtd_v4.pt, prices runs/qpx_v2.pt (integer + strictly increasing distances), trade dp runs/qdp.pt.
Per regime: share of rows within tolerance (.1 / .25 units) and per-sequence distribution (min, 5%, median) to spot a failing subset of sequences.  usage: audtrain.py NTRAIN NVALID"""
import numpy as np, sys, torch
KN = np.arange(100.0); NT = int(sys.argv[1]); NV = int(sys.argv[2])
from scipy.special import ndtr
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
dp = torch.load('/workspace/cx/runs/qdp.pt', weights_only=False); QD = np.asarray(dp['q']); QQ = np.asarray(dp['Q'])
def regimes(f): u = np.load(f); return np.argmin(np.abs(u[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
SETS = {'train': (np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/train_unit.npy'), NT), 'valid': (np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/valid_unit.npy'), NV)}
def dev(x): return np.abs(x - np.round(x)).max(1)
for nm, (X, rg, ns) in SETS.items():
    for r in range(4):
        idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, min(ns, len(idx))).astype(int)]
        per = {'vol': [], 'px': [], 'pxinc': [], 'dp': []}
        for s in idx:
            Z = np.asarray(X[s, ::2], np.float64); P = ndtr(Z) * 99
            dv = []
            for b, lo in enumerate((22, 33, 74, 85)):
                Pb = P[:, lo:lo + 11]; body = ((Pb >= 1) & (Pb <= 98)).all(1); dv.append(dev(np.interp(Pb[body], KN, QV[r]) @ AV[b]))
            dv = np.concatenate(dv); per['vol'].append([np.mean(dv < .1), np.mean(dv < .25), np.median(dv)])
            dpx = []; inc = []
            for lo, sd in ((0, 0), (11, 1), (52, 0), (63, 1)):
                m = (np.interp(P[:, lo:lo + 11], KN, QP[r]) / NW) @ AP[sd].T; dpx.append(dev(m)); mr = np.round(m); inc.append((np.diff(mr[:, 1:], axis=1) > 0).all(1))
            dpx = np.concatenate(dpx); inc = np.concatenate(inc); per['px'].append([np.mean(dpx < .1), np.mean(dpx < .25), np.median(dpx)]); per['pxinc'].append([inc.mean(), 0, 0])
            dd = np.concatenate([dev(np.interp(P[:, lo:lo + 4], KN, QD[r]) @ QQ) for lo in (44, 96)]); per['dp'].append([np.mean(dd < .1), np.mean(dd < .25), np.median(dd)])
        out = []
        for k, v in per.items():
            v = np.array(v); a = v[:, 0] if k != 'pxinc' else v[:, 0]
            out.append(f'{k}: mean share<.1 {a.mean():.4f} (seq min {a.min():.3f}, 5% {np.quantile(a, .05):.3f}, median {np.median(a):.3f})' + (f' <.25 {v[:, 1].mean():.4f} median dev {np.median(v[:, 2]):.3f}' if k != 'pxinc' else ''))
        print(f'{nm} r{r} ({len(idx)} seq): ' + ' || '.join(out), flush=True)
