"""Summary statistics of the first 99 / 400 / 1000 / 3000 rows for one regime (train and valid), saved to /dev/shm/fx_period3_r{R}.npz (same layout as fx_period3.py).  usage: fx_period4.py R"""
import numpy as np, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '4')
R = int(sys.argv[1]); D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); NS = (99, 400, 1000, 3000)
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
def feats(f, idx):
    X = np.load(D + f, mmap_mode='r'); out = np.zeros((len(NS), len(idx), 448), np.float64)
    for a, s in enumerate(idx):
        xb = np.nan_to_num(np.asarray(X[s, :NS[-1]]).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0); dd = np.abs(xb[1:] - xb[:-1]); ch = dd > 1e-6
        for k, n in enumerate(NS):
            x = xb[:n]; m = x.mean(0); v = np.maximum((x * x).mean(0) - m * m, 0.0); out[k, a] = np.concatenate([m, np.sqrt(v), dd[:n - 1].sum(0) / (n - 1), ch[:n - 1].sum(0) / (n - 1)])
    return out
it = np.where(RT == R)[0]; iv = np.where(RV == R)[0]; FT = feats('train_x.npy', it); FV = feats('valid_x.npy', iv)
np.savez('/dev/shm/fx_period3_r%d.npz' % R, FT=FT, FV=FV, it=it, iv=iv, NS=np.array(NS)); print('saved r%d' % R, FT.shape, FV.shape)
