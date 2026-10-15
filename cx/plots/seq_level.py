"""Is the per-sequence weighted target level predictable from sequence-level aggregates of the features? (oracle gave +0.035)"""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from multiprocessing import Pool
X, Y = load('train'); VX, VY = load('valid'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
def agg(a):
    name, g, n = a; x = np.asarray((X if name == 't' else VX)[g][:n], dtype=np.float32); d = np.diff(x, axis=0)
    f = np.concatenate([x.mean(0), x.std(0), np.abs(d).mean(0), (d != 0).mean(0), (x[:, 109:112] < -5).mean(0), np.quantile(x[:, [0, 3, 22, 33, 104, 105, 106, 107, 108]], [0.1, 0.9], axis=0).ravel()])
    y = np.clip(np.asarray((Y if name == 't' else VY)[g]), -2, 2).astype(np.float64); m = np.asarray(PM[g] if name == 't' else VM[g]).astype(np.float64); m[:99] = 0
    w = np.abs(y) * m[:, None]; W = w.sum(0)
    return f, (w * y).sum(0) / np.maximum(W, 1e-9), W
if __name__ == '__main__':
    out = {}
    with Pool(28) as pool:
        for n in (20000, 5000, 1000):
            for name, N in (('t', 10607), ('v', 1873)):
                if name == 't' and n != 20000 and False: continue
                r = pool.map(agg, [(name, g, n) for g in range(N)], chunksize=16)
                out[f'{name}{n}'] = (np.stack([a[0] for a in r]), np.stack([a[1] for a in r]), np.stack([a[2] for a in r])); print(name, n, 'done', flush=True)
    np.savez('/dev/shm/seq_level.npz', **{k + '_' + s: v[i] for k, v in out.items() for i, s in enumerate('fmw')})
