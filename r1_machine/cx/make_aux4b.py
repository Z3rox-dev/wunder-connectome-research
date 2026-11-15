"""Aux targets on the i0 quote-change clock (training only), v2: directions (+1/-1, 0 = none) of the next 4 i0 quote changes, decoded from the
FEATURES at each change with the per-regime linear mid-change decoder data/dir_w.npy (eda2/f4: sign acc 100/95/93/83% for tick .657/.469/.241/.125).
Saves data/{train,valid}_aux4.npy int8 (N, L, 4) for train.py --aux4."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
DW = np.load(D + 'dir_w.npy')[:, 1]      # (4 regimes, 23) dmid weights on [22 price diffs, 1]
for tag in sys.argv[1:] or ('valid', 'train'):
    X, _ = load(tag); U = np.load(D + f'{tag}_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
    out = np.lib.format.open_memmap(D + f'{tag}_aux4.npy', mode='w+', dtype=np.int8, shape=(X.shape[0], L, 4))
    for i in range(X.shape[0]):
        x = np.asarray(X[i], np.float32); ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]; a = np.zeros((L, 4), np.int8)
        if len(ch):
            ed = np.sign(np.c_[x[ch, 0:22] - x[ch - 1, 0:22], np.ones(len(ch))] @ DW[reg[i]]).astype(np.int8)
            j = np.searchsorted(ch, np.arange(L), side='right')        # next change strictly after row t
            for k in range(4):
                jk = j + k; ok = jk < len(ch); a[ok, k] = ed[jk[ok]]
        out[i] = a
        if i % 2000 == 0: print(tag, i, flush=True)
    out.flush()
print('DONE')
