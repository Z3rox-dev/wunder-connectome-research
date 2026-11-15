"""Large-tick score by position for several models (does the slow-EMA cold start cost the sx models?). V2 (+ all valid for train-only models)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
ids = v2[reg[v2] == 3]
names = sys.argv[1:]; Ps = {n: np.load(f'/dev/shm/q_{n}.npz')['v'] for n in names}
bins = [(99, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 20000)]
def sc(y, p):
    o = []
    for t in range(2):
        yy, qq = y[:, t], p[:, t]; w = np.abs(yy); sw = w.sum(); my, mq = (w * yy).sum() / sw, (w * qq).sum() / sw
        o.append((w * (yy - my) * (qq - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (qq - mq) ** 2).sum()))
    return np.mean(o)
print('large tick V2, %d seqs' % len(ids)); print('model'.ljust(16) + ''.join(f'{a}-{b}'.rjust(12) for a, b in bins))
for n in names:
    row = n.ljust(16)
    for a, b in bins:
        Y, Q = [], []
        for i in ids:
            k = (VM[i] * (np.arange(L) >= 99)) > 0; k[:a] = False; k[b:] = False
            Y.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); Q.append(np.clip(Ps[n][i][k].astype(np.float32), -2, 2))
        row += f'{sc(np.concatenate(Y), np.concatenate(Q)):12.4f}'
    print(row)
