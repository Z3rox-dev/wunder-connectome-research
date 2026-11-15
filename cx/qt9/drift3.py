"""Gap in-period (6 QDF/QDFM members, never on V2) minus train-only (8 LE8T members) on the SAME V2 rows, by terciles of the distance from train (log2 volume L1-3, spread, activity a3)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits, wcorr_np
S = np.load('/workspace/cx/qt9/seqstats.npz'); V2 = np.asarray(splits()['v2'])
QD = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'; p = np.zeros((len(V2), 20000, 2), np.float32)
for f in ('QDF', 'QDFM'):
    for sd in (96, 197, 300): p += np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) / 6
E8 = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); names = ['log2 vol L1-3', 'spread', 'activity a3']
for r in range(4):
    T = S['tr'][S['tr_r'] == r]; mu = T.mean(0); sd = T.std(0) + 1e-9; ks = np.flatnonzero(S['va_r'][V2] == r); Z = (S['va'][V2[ks]] - mu) / sd; print(f'=== r{r}')
    for j, n in enumerate(names):
        q = np.quantile(Z[:, j], [1 / 3, 2 / 3]); out = []
        for lo, hi, lab in ((-1e9, q[0], 'low'), (q[0], q[1], 'mid'), (q[1], 1e9, 'high')):
            sel = ks[(Z[:, j] >= lo) & (Z[:, j] < hi)]; yy = []; pp = []; ee = []
            for k in sel:
                m = np.asarray(M[V2[k]]).astype(bool); m[:99] = False; yy.append(np.asarray(Y[V2[k]], np.float64)[m]); pp.append(p[k][m]); ee.append(np.asarray(E8[V2[k]], np.float32)[m])
            yy = np.concatenate(yy); pp = np.concatenate(pp); ee = np.concatenate(ee); a = np.mean([wcorr_np(yy[:, t], pp[:, t]) for t in (0, 1)]); b = np.mean([wcorr_np(yy[:, t], ee[:, t]) for t in (0, 1)])
            out.append(f'{lab} (z {Z[(Z[:, j] >= lo) & (Z[:, j] < hi), j].mean():+.2f}): in-period {a:.4f} train-only {b:.4f} gap {a - b:+.4f}')
        print(f'   {n:14s} ' + ' | '.join(out), flush=True)
