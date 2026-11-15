"""fresh3 (a): extract scored-row table of the 8 train-only LE8T members (all valid = new period) + causal row features.
Saves /tmp scratch table used by fresh3_b.py.  CPU only."""
import numpy as np, sys
D = '/workspace/cx/data/'
OUT = sys.argv[1]
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); VX = np.load(D + 'valid_x.npy', mmap_mode='r')
C = np.load(D + 'lt_cluster_valid.npy'); U = np.load(D + 'valid_unit.npy')
reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
N = len(U)
m = np.asarray(VM)[:, 99:]
si, ri = np.nonzero(m)            # scored rows (seq, row-99)
print('scored rows', len(si), flush=True)
y = np.asarray(VY)[:, 99:][si, ri].astype(np.float32)
mem = []
for s in range(300, 1001, 100):
    v = np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v']
    mem.append(v[:, 99:][si, ri].astype(np.float32)); print('mem', s, flush=True)
mem = np.stack(mem, 0)            # (8, n, 2)
# causal features at scored rows: a6 sentinel age (rows since last i0 quote change), a0 (time-like), current a0..a7
a = np.asarray(VX[:, :, 104:112]).astype(np.float32)   # (N, 20000, 8)
ev = (a[:, :, 6] != np.float32(-5.199)) if False else None
# rows since last i0 quote change: a6 == sentinel means no change on that row? use |a6+5.199|>1e-2 as change flag
chg = np.abs(a[:, :, 6] + 5.199) > 1e-2
idx = np.where(chg, np.arange(20000)[None], -1)
last = np.maximum.accumulate(idx, axis=1)
age = (np.arange(20000)[None] - last).astype(np.float32); age[last < 0] = 20000
age = age[:, 99:][si, ri]
np.savez(OUT, si=si, ri=ri, y=y, mem=mem.astype(np.float16), age=age, a=a[:, 99:][si, ri], reg=reg, C=C)
print('saved', OUT)
