"""(1)(2) Adjacency effect on V2: groups = V2 sequences with a link to/from V1, linked only to V2, no link.  Per regime (and r3 c1): pooled metric of in-period mean (6 QDF/QDFM),
train-only ens8 (LE8T), QDF mean (3) and QDFM mean (3); gaps in-period - train-only and QDFM - QDF."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits, wcorr_np
sp = splits(); V1 = set(np.asarray(sp['v1']).tolist()); V2 = np.asarray(sp['v2']); NT = 10607
Lk = np.load('/workspace/cx/qt9/links.npy'); grp = {}
nb = {int(s): set() for s in V2}
for a, b, r in Lk:
    for x, y in ((a, b), (b, a)):
        if x >= NT and (x - NT) in nb and y >= NT: nb[x - NT].add('V1' if (y - NT) in V1 else 'V2')
for s, v in nb.items(): grp[s] = 'withV1' if 'V1' in v else ('onlyV2' if v else 'nolink')
QD = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'; A = {}
for f in ('QDF', 'QDFM'):
    A[f] = sum(np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) for sd in (96, 197, 300)) / 3
E8 = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); CL = np.load('/workspace/cx/data/lt_cluster_valid.npy')
def sc(y, p): return np.mean([wcorr_np(y[:, t], p[:, t]) for t in (0, 1)])
import collections; print('V2 groups:', collections.Counter(grp.values()))
for r, cl in ((0, None), (1, None), (2, None), (3, None), (3, 1)):
    out = []
    for g in ('withV1', 'onlyV2', 'nolink'):
        ks = [k for k, s in enumerate(V2) if rv[s] == r and grp[int(s)] == g and (cl is None or CL[s] == cl)]
        if len(ks) < 5: out.append(f'{g}: n {len(ks)}'); continue
        yy = []; pq_ = []; pm = []; ee = []
        for k in ks:
            m = np.asarray(M[V2[k]]).astype(bool); m[:99] = False; yy.append(np.asarray(Y[V2[k]], np.float64)[m]); pq_.append(A['QDF'][k][m]); pm.append(A['QDFM'][k][m]); ee.append(np.asarray(E8[V2[k]], np.float32)[m])
        yy, pq_, pm, ee = map(np.concatenate, (yy, pq_, pm, ee)); ip = (pq_ + pm) / 2
        out.append(f'{g} (n {len(ks)}): in-period - train-only {sc(yy, ip) - sc(yy, ee):+.4f} | QDFM - QDF {sc(yy, pm) - sc(yy, pq_):+.4f}')
    print(f'r{r}{"" if cl is None else " c" + str(cl)}: ' + ' || '.join(out), flush=True)
