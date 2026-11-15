"""cross-fitted teacher on the train pieces: NAME WQ MEMBER [MEMBER ...]
 teacher[piece] = WQ * TQU + (1 - WQ) * mean of the members that predicted that piece (members trained on the OTHER half, so out-of-sample); pieces nobody predicted keep TQU.
 writes /workspace/tch_oof/train_tchNAME.npy (10607, 20000, 2) float16 and a valid_ twin (link to TQU: unused when training without valid)."""
import sys, os, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import splits
name = sys.argv[1]; wq = float(sys.argv[2]); mem = sys.argv[3:]; D = '/workspace/tch_oof/'
TQ = np.load('/dev/shm/tch/train_tchTQU.npy', mmap_mode='r'); N = TQ.shape[0]
S = np.zeros((N, 20000, 2), np.float32); C = np.zeros(N, np.float32); hold = np.sort(splits()['hold']); fit = splits()['fit']
for mn in mem:
    idx = np.load(D + mn + '_idx.npy'); P = np.load(D + mn + '_p.npy', mmap_mode='r'); keep = ~np.isin(idx, hold)
    for j in range(0, len(idx), 400):
        k = keep[j:j + 400]
        if k.any(): S[idx[j:j + 400][k]] += np.asarray(P[j:j + 400])[k].astype(np.float32)
    C[idx[keep]] += 1
print('pieces predicted by k members:', {int(k): int((C[fit] == k).sum()) for k in np.unique(C[fit])}, flush=True)
assert (C[fit] > 0).all()
out = np.lib.format.open_memmap(D + 'train_tch' + name + '.npy', mode='w+', dtype=np.float16, shape=(N, 20000, 2))
for j in range(0, N, 400):
    sl = slice(j, j + 400); c = C[sl][:, None, None]; t = np.asarray(TQ[sl]).astype(np.float32)
    out[sl] = np.where(c > 0, wq * t + (1.0 - wq) * S[sl] / np.maximum(c, 1.0), t).astype(np.float16)
out.flush(); del out
v = D + 'valid_tch' + name + '.npy'
if not os.path.lexists(v): os.symlink('/dev/shm/tch/valid_tchTQU.npy', v)
print('TEACHER_DONE', name, 'wq', wq, mem, flush=True)
