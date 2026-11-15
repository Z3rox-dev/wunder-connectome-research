"""Amplitude of production nets against their fit-only twins on the same rows (hold pieces, soft-mask weights): per regime rms ratio and least-squares slope.
usage: fx_ampcmp.py PROD=TWIN [PROD=TWIN ...]   (files /dev/shm/pred_hold/T_NAME.npy)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj
y, w, cell = fx_hj.base(); RH = fx_hj.RH; PH = '/dev/shm/pred_hold/'
for a in sys.argv[1:]:
    p, t = a.split('='); P = np.load(PH + 'T_' + p + '.npy', mmap_mode='r'); T = np.load(PH + 'T_' + t + '.npy', mmap_mode='r'); out = []
    for r in range(4):
        ii = np.flatnonzero(RH == r); sp = st = spt = sw = 0.0; syp = syt = 0.0
        for j in ii:
            x = np.clip(np.asarray(P[j], np.float64), -2, 2); z = np.clip(np.asarray(T[j], np.float64), -2, 2); ww = (np.abs(y[j]).astype(np.float64) * w[j][:, None])      # (L, 2) metric weights
            sp += (ww * x * x).sum(); st += (ww * z * z).sum(); spt += (ww * x * z).sum(); sw += ww.sum(); syp += (ww * x * y[j]).sum(); syt += (ww * z * y[j]).sum()
        out.append(f'r{r} rms {np.sqrt(sp / st):.3f} slope(twin|prod) {spt / sp:.3f} opt-scale prod {syp / sp:.3f} twin {syt / st:.3f}')
    print(f'{p:16s} vs {t:16s} ' + ' | '.join(out))
