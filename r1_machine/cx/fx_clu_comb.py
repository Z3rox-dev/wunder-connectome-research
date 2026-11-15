"""Cluster-routed r3 prediction files: every r3 piece takes the prediction of its sub-market's specialist (c0, c1, c2); other pieces keep the base file.
usage: fx_clu_comb.py OUT BASE C0 C1 C2      (names without T_ prefix; writes hold T_OUT and V2 OUT)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
out, base, cs = sys.argv[1], sys.argv[2], sys.argv[3:6]
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657])
p_ = np.random.RandomState(0).permutation(10607); HOLD = np.sort(p_[:400]); ch = np.load(D + 'lt_cluster_train.npy')[HOLD]; cv = np.load(D + 'lt_cluster_valid.npy')
for pre, dr, clu in (('T_', '/dev/shm/pred_hold/', ch), ('', '/dev/shm/pred/', cv)):
    a = np.load(dr + pre + base + '.npy').copy()
    for k, c in enumerate(cs):
        b = np.load(dr + pre + c + '.npy', mmap_mode='r'); ii = np.flatnonzero(clu == k); a[ii] = b[ii]
    np.save(dr + pre + out + '.npy', a); print('COMB', pre + out, [int((clu == k).sum()) for k in range(3)])
