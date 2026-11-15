"""Rao-Blackwellised targets for the VALID sequences: mean prediction of the lookahead-k models (trained on train folds only, so every
valid sequence is out-of-sample for all of them). usage: python rb_predict_valid.py <out_suffix> <k_look> <model1> [<model2> ...]
-> data/valid_rb<suffix>.npy (1873, L, 2) float16, used by train.py --rblab when valid sequences are in the training pool."""
import sys, numpy as np, torch
import common
from common import *
suf, k = sys.argv[1], int(sys.argv[2]); names = sys.argv[3:]
X, Y = load('valid'); common.LOOK[0] = k; common.LOOK[1] = list(range(112))
acc = np.zeros((len(Y), L, 2), np.float32)
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd'])
    for i in range(0, len(Y), 256):
        idx = np.arange(i, min(i + 256, len(Y))); acc[idx] += predict(m, X, idx, bs=32)
    print('model', n, 'done', flush=True)
np.save(D + f'valid_rb{suf}.npy', (acc / len(names)).astype(np.float16)); print('DONE')
