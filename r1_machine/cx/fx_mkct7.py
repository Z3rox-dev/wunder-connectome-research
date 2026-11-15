"""CT7 = agy's CT4 with a higher share of the labels-only WL5 members on r0 FRESH rows (quiet cells stay at 0 = pure CT2):
 CT4 = CT2 + w (W5 - CT2), w = W_CT4[r0] = [.55, .55, .45, 0, 0] by age cell  ->  CT7 = CT2 + (w7 / w)(CT4 - CT2) on r0 rows of the cells with w > 0; identical to CT4 elsewhere.
usage: fx_mkct7.py W7_0 W7_1 W7_2   -> /workspace/tch_oof/ct7/{train,valid}_tchCT7.npy"""
import numpy as np, sys, os
w7 = np.array([float(v) for v in sys.argv[1:4]] + [0.0, 0.0], np.float32); O = '/workspace/tch_oof/ct7/'; os.makedirs(O, exist_ok=True)
UN = np.array([.125, .241, .469, .657]); W0 = np.array([.55, .55, .45, 1.0, 1.0], np.float32)      # last two: dummy divisors (k = 0 there)
K = np.where(np.array([1, 1, 1, 0, 0], bool), w7 / W0, 1.0).astype(np.float32)      # quiet cells: CT4 == CT2 there, any k gives CT2
for tag, n in (('valid', 1873), ('train', 10607)):
    R = np.argmin(np.abs(np.load(f'/workspace/cx/data/{tag}_unit.npy')[:, None] - UN[None]), 1)
    a = np.load(f'/dev/shm/tch/{tag}_tchCT2.npy', mmap_mode='r'); b = np.load(f'/workspace/tch_oof/ct4/{tag}_tchCT4.npy', mmap_mode='r'); c = np.load(f'/dev/shm/tch/{tag}_cell.npy', mmap_mode='r')
    out = np.lib.format.open_memmap(O + f'{tag}_tchCT7.npy', mode='w+', dtype=np.float16, shape=a.shape); ch = 0.0; nr = 0
    for i in range(0, n, 256):
        sl = slice(i, min(n, i + 256)); A = np.asarray(a[sl], np.float32); B = np.asarray(b[sl], np.float32); k = K[np.asarray(c[sl]).astype(np.int64)]
        r0 = (R[sl] == 0)[:, None, None]; X = np.where(r0, A + k[..., None] * (B - A), B)
        assert np.isfinite(X).all(); out[sl] = np.clip(X, -4, 4).astype(np.float16)
        if r0.any(): ch += float(np.abs(X - B)[r0[:, 0, 0]].mean()) * int(r0.sum()); nr += int(r0.sum())
    out.flush(); del out; print(tag, 'r0 sequences', nr, 'mean |CT7 - CT4| on r0 rows', round(ch / max(nr, 1), 4), flush=True)
print('CT7_READY shares', w7.tolist(), flush=True)
