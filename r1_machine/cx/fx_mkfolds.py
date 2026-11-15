"""two random halves of the fit pieces (hold stays out of both) -> data/fold_a.npy, data/fold_b.npy"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from common import splits
fit = splits()['fit']; r = np.random.RandomState(1); p = r.permutation(len(fit)); h = len(fit) // 2
a = np.sort(fit[p[:h]]); b = np.sort(fit[p[h:]]); hold = splits()['hold']
assert len(np.intersect1d(a, b)) == 0 and len(np.intersect1d(np.concatenate([a, b]), hold)) == 0
np.save('/workspace/cx/data/fold_a.npy', a); np.save('/workspace/cx/data/fold_b.npy', b); print('FOLDS', len(a), len(b), flush=True)
