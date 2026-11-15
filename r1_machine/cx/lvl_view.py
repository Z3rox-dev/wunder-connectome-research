import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx'); torch.set_num_threads(4)
from mirror import Mirror
D = '/workspace/cx/data/'; L = 20000
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:])
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load('/dev/shm/pred/TQU.npy', mmap_mode='r'); MR = Mirror()
REG = int(sys.argv[1]); s = int([q for q in V2 if RV[q] == REG][int(sys.argv[2])]); a0 = int(sys.argv[3]); n = int(sys.argv[4]); AUTO = len(sys.argv) > 5
x = np.asarray(X[s]).astype(np.float64); u = U[s]; y = np.asarray(Y[s]).astype(np.float64) / u; m = np.asarray(M[s]); p = np.asarray(P[s]).astype(np.float64) / u
mb, ma = MR.dec_px(x[:, :22], REG); e = np.round(mb[:, 0]).astype(int); e[0] = 0; db = np.round(-mb[:, 1]).astype(int); da = np.round(-ma[:, 1]).astype(int)
dbid2 = np.zeros(L, int); dask2 = np.zeros(L, int); dbid2[1:] = e[1:] - (db[1:] - db[:-1]); dask2[1:] = e[1:] + (da[1:] - da[:-1]); bid = np.cumsum(dbid2 // 2); ask = (db[0] + da[0]) // 2 + np.cumsum(dask2 // 2)
vb = MR.dec_vol(x[:, 22:33], REG, 0); va = MR.dec_vol(x[:, 33:44], REG, 1); tv = MR.dec_dv(x[:, 48:52], REG)
i1b, i1a = MR.dec_px(x[:, 52:74], REG); e1 = np.round(i1b[:, 0]).astype(int)
if AUTO: a0 = int(np.flatnonzero(m & (np.arange(L) >= a0))[int(sys.argv[5])]) - 12
print(f'seq {s} regime {REG} unit {u:.3f}; scored rows {int(m.sum())}; quote changes {int((x[:, 110] < -5).sum())}; i1 mid-change rows {int((e1 != 0).sum())}')
print(' row a6 |  bid ask | vbid1 vbid2 | vask1 vask2 | trade(4 src)           | i1e |   y0   y1 | sc |   p0    p1')
for t in range(a0, a0 + n):
    print(f'{t:5d} {"*" if x[t, 110] < -5 else " "}  | {bid[t]:4d} {ask[t]:3d} | {vb[t, 1]:5.0f} {vb[t, 2]:5.0f} | {va[t, 1]:5.0f} {va[t, 2]:5.0f} | ' + ' '.join(f'{v:5.0f}' for v in tv[t]) + f' | {e1[t]:3d} | {y[t, 0]:+5.1f} {y[t, 1]:+5.1f} | {"S" if m[t] else "."}  | {p[t, 0]:+5.2f} {p[t, 1]:+5.2f}')
