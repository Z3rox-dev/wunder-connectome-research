"""Auxiliary multi-horizon targets on the i0 price-change clock (training only): for every row, the directions (+1/-1, 0 = none) of the next
4 i0 quote changes, decoded from the FEATURES at each change (plots/png/event_dir_coef.npy, 99.4% accurate on clean events).
Saves data/{train,valid}_aux4.npy int8 (N, L, 4)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
for tag in ('valid', 'train'):
    X, _ = load(tag); out = np.lib.format.open_memmap(D + f'{tag}_aux4.npy', mode='w+', dtype=np.int8, shape=(X.shape[0], L, 4))
    for i in range(X.shape[0]):
        x = np.asarray(X[i], np.float32); ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]; a = np.zeros((L, 4), np.int8)
        if len(ch):
            ed = np.sign(np.c_[x[ch, 0:44] - x[ch - 1, 0:44], x[ch, 0:44], x[ch - 1, 0:44]] @ Wc + bc).astype(np.int8)
            j = np.searchsorted(ch, np.arange(L), side='right')        # index of the next change strictly after row t (the change AT row t is past)
            for k in range(4):
                jk = j + k; ok = jk < len(ch); a[ok, k] = ed[jk[ok]]
        out[i] = a
        if i % 2000 == 0: print(tag, i, flush=True)
    out.flush()
print('DONE')
