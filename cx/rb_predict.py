"""Cross-fitted Rao-Blackwellised targets: each train sequence gets the prediction of the lookahead-k model that did NOT train on it
(fold = RandomState(123).permutation(10607) % K, as train.py --fold). usage: python rb_predict.py <out_suffix> <k_look> <model_fold0> <model_fold1>"""
import sys, numpy as np, torch
import common
from common import *
suf, k = sys.argv[1], int(sys.argv[2]); names = sys.argv[3:]; K = len(names)
X, Y = load('train'); fold = np.random.RandomState(123).permutation(10607) % K
common.LOOK[0] = k; common.LOOK[1] = list(range(112))
out = np.lib.format.open_memmap(D + f'train_rb{suf}.npy', mode='w+', dtype=np.float16, shape=(len(Y), L, 2))
for f, n in enumerate(names):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd'])
    idx = np.flatnonzero(fold == f)
    for i in range(0, len(idx), 256):
        out[idx[i:i + 256]] = predict(m, X, idx[i:i + 256], bs=32).astype(np.float16)
    print('fold', f, 'done', len(idx), flush=True)
out.flush(); print('DONE')
