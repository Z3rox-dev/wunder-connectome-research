"""CT6 = agy's CT4 with a higher share of the labels-only WL5 members (RG + GLA, 2 views) on r3:  CT4 = CT2 + w (W5 - CT2), w = W_CT4[r, cell]  ->  CT6 = CT2 + (w6 / w) (CT4 - CT2) on r3 rows, CT4 elsewhere.
usage: fx_mkct6.py W6      (share on every age cell of r3, e.g. 0.85)   -> /workspace/tch_oof/ct6/{train,valid}_tchCT6.npy (+ F links)"""
import numpy as np, sys, os
w6 = float(sys.argv[1]); O = '/workspace/tch_oof/ct6/'; os.makedirs(O, exist_ok=True)
UN = np.array([.125, .241, .469, .657]); W3 = np.array([.65, .65, .55, .45, .35], np.float32)
for tag, n in (('valid', 1873), ('train', 10607)):
    R = np.argmin(np.abs(np.load(f'/workspace/cx/data/{tag}_unit.npy')[:, None] - UN[None]), 1)
    a = np.load(f'/dev/shm/tch/{tag}_tchCT2.npy', mmap_mode='r'); b = np.load(f'/workspace/tch_oof/ct4/{tag}_tchCT4.npy', mmap_mode='r'); c = np.load(f'/dev/shm/tch/{tag}_cell.npy', mmap_mode='r')
    assert a.shape == b.shape == (n, 20000, 2) and c.shape == (n, 20000)
    out = np.lib.format.open_memmap(O + f'{tag}_tchCT6.npy', mode='w+', dtype=np.float16, shape=a.shape); ch = 0.0; nr = 0
    for i in range(0, n, 256):
        sl = slice(i, min(n, i + 256)); A = np.asarray(a[sl], np.float32); B = np.asarray(b[sl], np.float32); k = (w6 / W3)[np.asarray(c[sl]).astype(np.int64)]      # (m, L)
        r3 = (R[sl] == 3)[:, None, None]; X = np.where(r3, A + k[..., None] * (B - A), B)
        assert np.isfinite(X).all(); out[sl] = np.clip(X, -4, 4).astype(np.float16)
        if r3.any(): ch += float(np.abs(X - B)[r3[:, 0, 0]].mean()) * int(r3.sum()); nr += int(r3.sum())
    out.flush(); del out; print(tag, 'r3 sequences', nr, 'mean |CT6 - CT4| on r3 rows', round(ch / max(nr, 1), 4), flush=True)
print('CT6_READY share', w6, flush=True)
