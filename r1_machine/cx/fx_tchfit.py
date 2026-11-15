"""How in-sample are the teachers on TRAIN sequences?  Weighted correlation of the teacher values with the labels (soft mask) on fit r3 sequences and on the hold r3 pieces."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj
D = '/workspace/cx/data/'; Y = np.load(D + 'train_y.npy', mmap_mode='r'); PM = np.load(D + 'train_pm.npy', mmap_mode='r')
fit3 = np.load(D + 'fit_r3.npy')[:200]; hold3 = fx_hj.HOLD[fx_hj.RH == 3]
T = {'CT6': '/workspace/tch_oof/ct6/train_tchCT6.npy', 'CT2': '/dev/shm/tch/train_tchCT2.npy', 'W5': '/dev/shm/tch/train_w5.npy', 'TQU': '/dev/shm/tch/train_tchTQU.npy', 'CLN': '/dev/shm/cln/train_tchCLN.npy'}
def wc(ids, P):
    S = np.zeros((2, 6))
    for s in ids:
        y = np.clip(np.asarray(Y[s], np.float64), -2, 2); p = np.clip(np.asarray(P[s], np.float64), -2, 2); w0 = np.asarray(PM[s], np.float64).copy(); w0[:99] = 0
        for k in (0, 1):
            w = np.abs(y[:, k]) * w0; S[k] += [w.sum(), (w * p[:, k]).sum(), (w * y[:, k]).sum(), (w * p[:, k] ** 2).sum(), (w * y[:, k] ** 2).sum(), (w * p[:, k] * y[:, k]).sum()]
    r = []
    for k in (0, 1):
        s, sp, sy, spp, syy, spy = S[k]; r.append((spy / s - sp * sy / s ** 2) / np.sqrt(max((spp / s - (sp / s) ** 2) * (syy / s - (sy / s) ** 2), 1e-30)))
    return float(np.mean(r))
for n, f in T.items():
    P = np.load(f, mmap_mode='r'); a = wc(fit3, P); b = float('nan') if n == 'CLN' else wc(hold3, P)
    print('%-4s corr with the labels: fit r3 (200 seq) %.4f   hold r3 (%d seq) %.4f' % (n, a, len(hold3), b), flush=True)
