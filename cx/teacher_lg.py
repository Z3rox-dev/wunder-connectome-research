"""Large-tick gen-2 teacher: train rows of LARGE-TICK sequences = .5 teacher12 + .5 mean(given models); other train rows = teacher12, valid rows = vsrc (unchanged)."""
import sys, os, numpy as np, torch
from common import *
suf = sys.argv[1]; vsrc = sys.argv[2]; names = sys.argv[3:]      # vsrc: teacher file copied unchanged for the valid rows
X, _ = load('train'); U = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
REGS = [int(r) for r in os.environ.get('TLG_REGS', '3').split(',')]      # regimes whose train rows get the blended targets (default large tick only)
big = np.where(np.isin(reg, REGS))[0]; print('blended train seqs', len(big), 'regimes', REGS, flush=True)
T = np.load('/dev/shm/train_tch12.npy', mmap_mode='r'); VT = np.load(vsrc, mmap_mode='r')
out = np.lib.format.open_memmap(f'/dev/shm/train_tch{suf}.npy', mode='w+', dtype=np.float16, shape=T.shape)
for i in range(0, len(T), 512): out[i:i + 512] = T[i:i + 512]
np.save(f'/dev/shm/valid_tch{suf}.npy', np.asarray(VT))
models = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); models.append(m)
for i in range(0, len(big), 128):
    idx = big[i:i + 128]; acc = 0
    for m in models: acc = acc + predict(m, X, idx, bs=16)
    out[idx] = (0.5 * np.asarray(T[idx], np.float32) + 0.5 * acc / len(models)).astype(np.float16)
    if i % 1280 == 0: print('train', i, flush=True)
out.flush(); print('DONE')
