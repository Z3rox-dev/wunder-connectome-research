"""Out-of-fold teacher: each train sequence is predicted only by models that did not train on it.
usage: python teacher_oof.py <suffix> <K> <name-prefix,...>   (models runs/<prefix>_f<k>.pt for k in 0..K-1)"""
import sys, numpy as np, torch
from common import *
suf = sys.argv[1]; K = int(sys.argv[2]); pref = sys.argv[3].split(',')
X, Y = load('train'); VX, VY = load('valid'); fo = np.random.RandomState(123).permutation(10607) % K; hold = set(splits()['hold'].tolist())
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); return m
M = {k: [ld(f'{p}_f{k}') for p in pref] for k in range(K)}; allm = sum(M.values(), [])
out = np.lib.format.open_memmap(D + f'valid_tch{suf}.npy', mode='w+', dtype=np.float16, shape=(len(VX), L, 2))
for i in range(0, len(VX), 128):
    idx = np.arange(i, min(i + 128, len(VX))); out[idx] = (sum(predict(m, VX, idx, bs=128) for m in allm) / len(allm)).astype(np.float16)
out.flush(); print('valid done', flush=True)
out = np.lib.format.open_memmap(D + f'train_tch{suf}.npy', mode='w+', dtype=np.float16, shape=(len(X), L, 2))
ish = np.array([g in hold for g in range(len(X))])
for k in list(range(K)) + [-1]:
    idx_all = np.flatnonzero(ish) if k < 0 else np.flatnonzero((fo == k) & ~ish); ms = allm if k < 0 else M[k]
    for i in range(0, len(idx_all), 128):
        idx = idx_all[i:i + 128]; out[idx] = (sum(predict(m, X, idx, bs=128) for m in ms) / len(ms)).astype(np.float16)
    print('fold', k, len(idx_all), flush=True)
out.flush(); print('DONE')
