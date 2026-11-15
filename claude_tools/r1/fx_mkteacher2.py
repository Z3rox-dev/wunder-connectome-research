"""honest analog teachers on the fit pieces: NAME WQ MEMBER:w [MEMBER:w ...]
 teacher[piece] = WQ * TQU + sum_m w_m * member_m   on the fit pieces (members predicted in sample, like the labels-only members of a production teacher); other pieces keep TQU.
 writes /workspace/tch_oof/train_tchNAME.npy and a valid_ twin (link to TQU: unused when training without valid)."""
import sys, os, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import splits
name = sys.argv[1]; wq = float(sys.argv[2]); mem = [(a.split(':')[0], float(a.split(':')[1])) for a in sys.argv[3:]]; D = '/workspace/tch_oof/'
assert abs(wq + sum(w for _, w in mem) - 1.0) < 1e-6
TQ = np.load('/dev/shm/tch/train_tchTQU.npy', mmap_mode='r'); N = TQ.shape[0]; fit = np.sort(splits()['fit']); hold = np.sort(splits()['hold'])
out = np.lib.format.open_memmap(D + 'train_tch' + name + '.npy', mode='w+', dtype=np.float16, shape=(N, 20000, 2))
for j in range(0, N, 400): out[j:j + 400] = TQ[j:j + 400]
Ps = []
for mn, w in mem:
    idx = np.load(D + mn + '_idx.npy'); P = np.load(D + mn + '_p.npy', mmap_mode='r'); pos = np.searchsorted(idx, fit); assert (idx[pos] == fit).all(), mn; Ps.append((P, pos, w))
for j in range(0, len(fit), 400):
    f = fit[j:j + 400]; acc = wq * np.asarray(TQ[f]).astype(np.float32)
    for P, pos, w in Ps: acc += w * np.asarray(P[pos[j:j + 400]]).astype(np.float32)
    out[f] = acc.astype(np.float16)
out.flush(); del out
v = D + 'valid_tch' + name + '.npy'
if not os.path.lexists(v): os.symlink('/dev/shm/tch/valid_tchTQU.npy', v)
print('TEACHER2_DONE', name, 'wq', wq, mem, flush=True)
