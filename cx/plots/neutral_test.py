"""Numerai-style partial FEATURE NEUTRALISATION for the large tick, fitted on the TRAIN period, judged on the NEW period (all valid).
Models trained on train only (q_ caches with 'v' valid preds and 'h' train-holdout preds). Drifting features F = i0/i1 volume levels (22:44, 74:96),
slow activity a2/a3 (106,107), timers a5/a7 (109,111) + intercept. beta from least squares of p on F over holdout large-tick rows (|y|-free, all rows
after warm-up, subsampled); p' = p - alpha * (F beta - mean). Score large-tick WP on all valid for alpha in {0, .25, .5, 1}."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
X, Y = load('train'); VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
idh = splits()['hold']; UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy')
hb = idh[np.abs(UT[idh] - 0.657) < 0.03]; vb = np.where(np.abs(UV - 0.657) < 0.03)[0]; hpos = np.where(np.abs(UT[idh] - 0.657) < 0.03)[0]
COLS = list(range(22, 44)) + list(range(74, 96)) + [106, 107, 109, 111]
def feats(Xm, ids, step=7):
    return np.concatenate([np.asarray(Xm[i], np.float32)[99::step][:, COLS] for i in ids])
yv = np.clip(np.asarray(VY[vb]), -2, 2); mv = VM[vb] * (np.arange(L) >= 99)
Fh = feats(X, hb); Fh1 = np.c_[Fh, np.ones(len(Fh))]
for name in sys.argv[1:]:
    z = np.load(f'/dev/shm/q_{name}.npz'); h = z['h'].astype(np.float32)[hpos]; v = z['v'].astype(np.float32)[vb]
    ph = np.concatenate([hh[99::7] for hh in h])                       # (rows, 2)
    beta = np.linalg.lstsq(Fh1, ph, rcond=None)[0]                       # (F+1, 2)
    r2 = 1 - ((ph - Fh1 @ beta) ** 2).sum(0) / ((ph - ph.mean(0)) ** 2).sum(0)
    Fv = np.stack([np.c_[np.asarray(VX[i], np.float32)[:, COLS], np.ones(L)] for i in vb]) @ beta   # (nv, L, 2) linear exposure part
    Fv = Fv - Fh1.mean(0) @ beta
    out = []
    for a in (0.0, 0.25, 0.5, 1.0):
        out.append(f'a={a}: {score(yv, v - a * Fv, mv)[0]:.4f}')
    print(f'{name:12s} R2(p ~ drifting feats, train period) t0 {r2[0]:.3f} t1 {r2[1]:.3f} | new-period large WP ' + ' '.join(out), flush=True)
