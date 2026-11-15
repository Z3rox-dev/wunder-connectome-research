"""Label-free diversity check: weighted correlation between members' predictions (large tick and small ticks, scored rows, weights = predicted mask)
on a set of valid sequences. corr(mean, y) = rbar / sqrt((1 + (M-1) cbar) / M): ensemble gain depends only on member correlation cbar.
usage: python plots/member_corr.py v2|all A,B [C,D ...]   (pairs of cached q_ names)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); U = np.load(D + 'valid_unit.npy')
reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1); C = np.load(D + 'lt_cluster_valid.npy')
ids = splits()['v2'] if sys.argv[1] == 'v2' else np.arange(len(U))
groups = {'small': ids[reg[ids] < 3], 'large': ids[reg[ids] == 3], 'large-noc1': ids[(reg[ids] == 3) & (C[ids] != 1)]}
def wc(a, b, w):
    w = w / w.sum(); ma, mb = (w * a).sum(), (w * b).sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
for pair in sys.argv[2:]:
    a, b = pair.split(','); A = np.load(f'/dev/shm/q_{a}.npz')['v']; B = np.load(f'/dev/shm/q_{b}.npz')['v']; out = []
    for g, gi in groups.items():
        m = VM[gi] * (np.arange(L) >= 99); k = m > 0
        out.append(f'{g} ' + ' '.join(f'{wc(A[gi][..., t][k].astype(np.float64), B[gi][..., t][k].astype(np.float64), m[k]):.4f}' for t in range(2)))
    print(f'{pair:28s} ' + ' | '.join(out), flush=True)
