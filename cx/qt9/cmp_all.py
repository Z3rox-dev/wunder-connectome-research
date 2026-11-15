"""Compare saved scored-row predictions of several packages vs RT85 on the same 200 sequences: overall, per regime, V1/V2 rows, r3 by cluster c0/c1/c2."""
import numpy as np, sys, os, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); from common import splits, wcorr_np
base = np.load('chk/rt85.npz'); g = base['groups']; Y = base['Y']; R = base['R']; v1 = set(np.asarray(splits()['v1']).tolist()); CL = np.load('/workspace/cx/data/lt_cluster_valid.npy')
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); T = []; C = []
for s in g:
    m = pf.read_row_group(int(s), columns=['is_scored', 'need_prediction']); n = int((m['is_scored'].to_numpy().astype(bool) & m['need_prediction'].to_numpy().astype(bool)).sum()); T.append(np.full(n, 1 if int(s) in v1 else 2)); C.append(np.full(n, CL[s]))
T = np.concatenate(T); C = np.concatenate(C); assert len(T) == len(Y)
def sc(P, m): return np.mean([wcorr_np(Y[m, k], P[m, k]) for k in (0, 1)])
cells = [('ALL', np.ones(len(Y), bool))] + [(f'r{r}', R == r) for r in range(4)] + [(f'r3 c{c}', (R == 3) & (C == c)) for c in (0, 1, 2)] + [(f'V2 r{r}', (T == 2) & (R == r)) for r in range(4)]
print('cell'.ljust(9) + 'RT85'.rjust(8) + ''.join(n[:12].rjust(13) for n in sys.argv[1:]))
for nm, m in cells:
    b = sc(base['P'], m); row = f'{nm:9s}{b:8.4f}'
    for n in sys.argv[1:]:
        p = np.load(f'chk/{n}.npz'); assert (p['groups'] == g).all(); row += f'{sc(p["P"], m) - b:+13.4f}'
    print(row + f'   (rows {m.sum()})')
for n in sys.argv[1:]: print(n, open(f'chk/{n}.log').read().strip().split('|')[-1])
print('RT85', open('chk/rt85.log').read().strip().split('|')[-1])
