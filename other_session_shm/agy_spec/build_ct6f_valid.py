import os
import numpy as np

T = '/dev/shm/agy_spec/tch/'
D = '/workspace/cx/data/'
UN = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)
W3 = np.array([0.65, 0.65, 0.55, 0.45, 0.35], dtype=np.float32)
w6 = 0.85

R = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
a = np.load(T + 'valid_tchCT2F.npy', mmap_mode='r')
b = np.load('/dev/shm/agy_ct4/valid_tchCT4F.npy', mmap_mode='r')
c = np.load(T + 'valid_cell.npy', mmap_mode='r')
assert a.shape == b.shape == (1873, 20000, 2) and c.shape == (1873, 20000)

out_p = T + 'valid_tchCT6F.npy'
out = np.lib.format.open_memmap(out_p, mode='w+', dtype=np.float16, shape=a.shape)
ch = 0.0
nr = 0
for i in range(0, 1873, 256):
    sl = slice(i, min(1873, i + 256))
    A = np.asarray(a[sl], np.float32)
    B = np.asarray(b[sl], np.float32)
    k = (w6 / W3)[np.asarray(c[sl]).astype(np.int64)]
    r3 = (R[sl] == 3)[:, None, None]
    X = np.where(r3, A + k[..., None] * (B - A), B)
    assert np.isfinite(X).all()
    out[sl] = np.clip(X, -4.0, 4.0).astype(np.float16)
    if r3.any():
        ch += float(np.abs(X - B)[r3[:, 0, 0]].mean()) * int(r3.sum())
        nr += int(r3.sum())
out.flush()
del out
tr_link = T + 'train_tchCT6F.npy'
if os.path.lexists(tr_link):
    os.unlink(tr_link)
os.symlink(T + 'train_tchCT6.npy', tr_link)

fit_r1 = np.load(T + 'fit_r1.npy')
fit_r2 = np.load(T + 'fit_r2.npy')
fit_r12 = np.union1d(fit_r1, fit_r2)
np.save(T + 'fit_r12.npy', fit_r12)
print(f'Built valid_tchCT6F.npy: r3 seqs={nr}, mean|CT6F-CT4F| on r3={ch/max(nr,1):.4f}; fit_r12={len(fit_r12)}', flush=True)
