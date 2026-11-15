"""Cost of the train.py data producer per batch (label recipe with addvalid + teacher + RB): memmap fancy reads, dtype casts, concat."""
import time, sys, numpy as np, torch, threading
sys.path.insert(0, '/workspace/cx'); from common import D
X = np.load(D + 'train_x.npy', mmap_mode='r'); Y = np.load(D + 'train_y.npy', mmap_mode='r'); W = np.load(D + 'train_pm.npy', mmap_mode='r')
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
T = np.load(sys.argv[1], mmap_mode='r') if len(sys.argv) > 1 else None
r = np.random.RandomState(0); nb = 40
def one(pin):
    ti = np.sort(r.choice(10607, 13, replace=False)); vi = np.sort(r.choice(936, 3, replace=False))
    t = {}; t0 = time.perf_counter()
    xs = np.concatenate([np.asarray(X[ti]), np.asarray(VX[vi])]); t['x'] = time.perf_counter() - t0; t0 = time.perf_counter()
    ys = np.concatenate([np.asarray(Y[ti]), np.asarray(VY[vi])]); ws = np.concatenate([np.asarray(W[ti]).astype(np.float32), np.asarray(VM[vi]).astype(np.float32)]); t['yw'] = time.perf_counter() - t0; t0 = time.perf_counter()
    if T is not None: ts = np.asarray(T[ti]); t['tch'] = time.perf_counter() - t0; t0 = time.perf_counter()
    it = [torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(ws)]
    if pin: it = [v.pin_memory() for v in it]
    t['torch'] = time.perf_counter() - t0
    return t
for pin in (0, 1):
    acc = {}
    for i in range(nb):
        for k, v in one(pin).items(): acc[k] = acc.get(k, 0) + v
    print('pin', pin, {k: round(v / nb * 1000, 1) for k, v in acc.items()}, 'ms per batch')
