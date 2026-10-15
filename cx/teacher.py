"""Average predictions of an ensemble on all train sequences (and valid) -> distillation targets."""
import sys, numpy as np, torch
from common import *
suf = sys.argv[1]; names = sys.argv[2:]
X, Y = load('train'); VX, VY = load('valid')
models = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); models.append(m)
for tag, XX in (('valid', VX), ('train', X)):
    out = np.lib.format.open_memmap(D + f'{tag}_tch{suf}.npy', mode='w+', dtype=np.float16, shape=(len(XX), L, 2))
    for i in range(0, len(XX), 128):
        idx = np.arange(i, min(i + 128, len(XX))); acc = 0
        for m in models: acc = acc + predict(m, XX, idx, bs=16)
        out[idx] = (acc / len(models)).astype(np.float16)
        if i % 1280 == 0: print(tag, i, flush=True)
    out.flush()
print('DONE')
