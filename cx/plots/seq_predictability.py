"""Per-sequence predictability of the TRAIN sequences under a teacher file (early-stopped members barely memorise): weighted corr of teacher vs labels
on predicted-mask rows; distribution by regime and the share of metric weight in the least predictable decile (data-pruning candidates).
python plots/seq_predictability.py TEACHER_NAME"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
tn = sys.argv[1]
X, Y = load('train'); T = np.load(f'/dev/shm/train_tch{tn}.npy', mmap_mode='r'); PM = np.load(D + 'train_pm.npy', mmap_mode='r')
U = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
R = np.arange(L) >= 99; sc = np.zeros(len(U)); wt = np.zeros(len(U))
for i in range(len(U)):
    y = np.clip(np.asarray(Y[i], np.float32), -2, 2); p = np.asarray(T[i], np.float32); m = np.asarray(PM[i], np.float32) * R
    o = []
    for t in range(2):
        ww = np.abs(y[:, t]) * m; s = ww.sum()
        if s < 1e-6: o.append(np.nan); continue
        my, mp = (ww * y[:, t]).sum() / s, (ww * p[:, t]).sum() / s
        o.append((ww * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((ww * (y[:, t] - my) ** 2).sum() * (ww * (p[:, t] - mp) ** 2).sum() + 1e-12))
    sc[i] = np.nanmean(o); wt[i] = (np.abs(y) * m[:, None]).sum()
np.save(D + f'train_seqscore_{tn}.npy', sc); np.save(D + f'train_seqwt_{tn}.npy', wt)
for g in range(4):
    s = sc[reg == g]; w = wt[reg == g]; q = np.nanpercentile(s, [10, 25, 50, 75, 90])
    lo = s <= q[0]
    print(f'regime {g}: n {len(s)} corr pct10/25/50/75/90 {np.round(q, 3)} | bottom decile weight share {w[lo].sum() / w.sum():.1%}')
