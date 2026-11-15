"""Period-adaptive input normalisation (transductive, label-free): map VALID inputs onto TRAIN input statistics per column
(robust affine: median/IQR) - globally or per tick regime - and score TRAIN-ONLY models on all valid (pseudo-future).
At test time the stats would come from running stats over all test sequences seen so far. python plots/tta_norm.py MODEL [MODEL..]"""
import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
X = np.load(D + 'train_x.npy', mmap_mode='r'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); US = np.array([.125, .241, .469, .657])
rt = np.argmin(np.abs(UT[:, None] - US[None]), 1); rv = np.argmin(np.abs(UV[:, None] - US[None]), 1)
r = np.random.RandomState(0)
def stats(A, ids):
    s = np.concatenate([np.asarray(A[i, 99::7]) for i in ids]).astype(np.float32)
    q = np.percentile(s, [25, 50, 75], axis=0); return q[1], np.maximum(q[2] - q[0], 1e-3), s
nu = None
class Mapped:      # valid inputs mapped on the fly: x * A[regime] + B[regime] (no full copy in memory)
    def __init__(self, A, B): self.A, self.B = A, B
    def __getitem__(self, ids):
        x = np.asarray(VX[ids]).astype(np.float32); g = rv[ids]
        return (x * self.A[g][:, None, :] + self.B[g][:, None, :]).astype(np.float32)
def build(mode):
    A = np.ones((4, VX.shape[2]), np.float32); B = np.zeros((4, VX.shape[2]), np.float32)
    groups = [list(range(4))] if mode == 'global' else [[g] for g in range(4)]
    for g in groups:
        it = r.choice(np.where(np.isin(rt, g))[0], 120, replace=False); iv = r.choice(np.where(np.isin(rv, g))[0], min(120, np.isin(rv, g).sum()), replace=False)
        mt, st, s = stats(X, it); mv, sv, _ = stats(VX, iv)
        cont = np.array([len(np.unique(s[:20000, j])) > 1000 for j in range(s.shape[1])])
        a = np.where(cont, st / sv, 1.0); b = np.where(cont, mt - mv * a, 0.0)
        A[g] = a; B[g] = b
    return Mapped(A, B)
yv = np.asarray(VY[:]); mv = np.asarray(VM[:]); ids = np.arange(len(UV))
Vs = {'raw': None, 'global': build('global'), 'regime': build('regime')}
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd'])
    for k, V in Vs.items():
        p = predict(m, VX if V is None else V, ids, bs=32)
        pr = ' '.join('%.4f' % score(yv[rv == g], p[rv == g], mv[rv == g])[0] for g in range(4))
        print(f'{n:16s} {k:7s} valid {score(yv, p, mv)[0]:.4f}  regimes [{pr}]', flush=True)
