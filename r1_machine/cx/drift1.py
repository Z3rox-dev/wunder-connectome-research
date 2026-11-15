"""r1: does the int8 kernel drift away from the PyTorch path in very long quiets?  kernel (HON1_k) against the PyTorch mix of the same honest students (HON1_t), all V2 rows >= 99,
by regime and by age (rows since the last i0 quote change), far tail included.  usage: drift1.py KERNEL_NAME TORCH_NAME"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
kn, tn = sys.argv[1], sys.argv[2]
K = np.load(PRED + kn + '.npy', mmap_mode='r'); T = np.load(PRED + tn + '.npy', mmap_mode='r'); AG = age_all(); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r')
ED = [20, 100, 300, 1000, 3000, 10000]; NM = ['0-20', '20-100', '100-300', '300-1k', '1k-3k', '3k-10k', '>=10k']; NB = len(NM)
for r in range(4):
    S = np.zeros((NB, 12))    # n, sum|d|, sum d2, sum t2, sum kt, sum k2, scored n, scored w, w*k*y, w*t*y, w*k2, w*t2 (+ w*y2 separately)
    WY = np.zeros(NB); mx = np.zeros(NB)
    for s in V2[RV[V2] == r]:
        k = np.clip(np.asarray(K[s], np.float32)[WARM:], -CLIP, CLIP); t = np.clip(np.asarray(T[s], np.float32)[WARM:], -CLIP, CLIP); a = np.digitize(np.asarray(AG[s])[WARM:], ED); y = np.clip(np.asarray(Y[s], np.float32)[WARM:], -CLIP, CLIP); m = np.asarray(M[s])[WARM:]
        d = np.abs(k - t)
        for b in np.unique(a):
            i = a == b; S[b, 0] += i.sum() * 2; S[b, 1] += d[i].sum(); S[b, 2] += (d[i] ** 2).sum(); S[b, 3] += (t[i] ** 2).sum(); S[b, 4] += (k[i] * t[i]).sum(); S[b, 5] += (k[i] ** 2).sum(); mx[b] = max(mx[b], d[i].max())
            j = i & m
            if j.any(): w = np.abs(y[j]); S[b, 6] += j.sum(); S[b, 7] += w.sum(); S[b, 8] += (w * k[j] * y[j]).sum(); S[b, 9] += (w * t[j] * y[j]).sum(); S[b, 10] += (w * k[j] ** 2).sum(); S[b, 11] += (w * t[j] ** 2).sum(); WY[b] += (w * y[j] ** 2).sum()
    print(f'== r{r}   age        rows   MAE(k-t)  rms(t)   rel.err   corr(k,t)   max|d|  | scored rows  weight share   score kernel   score torch (uncentred, per cell)')
    for b in range(NB):
        if S[b, 0] == 0: continue
        n = S[b, 0]; rel = np.sqrt(S[b, 2] / max(S[b, 3], 1e-12)); c = S[b, 4] / np.sqrt(max(S[b, 3] * S[b, 5], 1e-12))
        sk = S[b, 8] / np.sqrt(max(S[b, 10] * WY[b], 1e-12)); stt = S[b, 9] / np.sqrt(max(S[b, 11] * WY[b], 1e-12))
        print(f'   {NM[b]:>8s} {int(n / 2):10d}   {S[b, 1] / n:.5f}  {np.sqrt(S[b, 3] / n):.4f}   {rel:.4f}    {c:.6f}   {mx[b]:.3f}  | {int(S[b, 6]):9d}    {S[b, 7] / max(S[:, 7].sum(), 1e-12):.4f}       {sk:.4f}        {stt:.4f}')
