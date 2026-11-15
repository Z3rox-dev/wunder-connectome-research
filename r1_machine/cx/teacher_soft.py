"""Average the members' categorical (2 x nb bin) distributions on all train and valid sequences -> soft distillation targets.
usage: python teacher_soft.py <suffix> <member> [<member> ...]   writes data/{train,valid}_tsoft<suffix>.npy  (N, L, 2, nb) float16"""
import sys, numpy as np, torch
from common import *
suf = sys.argv[1]; names = sys.argv[2:]
X, Y = load('train'); VX, VY = load('valid')
models = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda().eval(); m.load_state_dict(ck['sd']); models.append(m)
nb = models[0].m1.shape[1]
for tag, XX in (('valid', VX), ('train', X)):
    out = np.lib.format.open_memmap(D + f'{tag}_tsoft{suf}.npy', mode='w+', dtype=np.float16, shape=(len(XX), L, 2, nb))
    for i in range(0, len(XX), 16):
        idx = np.arange(i, min(i + 16, len(XX))); x = torch.from_numpy(np.asarray(XX[idx])).cuda().float(); acc = 0
        with torch.no_grad():
            for m in models:
                st = None; ps = []
                for t in range(0, L, 5000):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        o, st = m(x[:, t:t + 5000], st)
                    ps.append(o.float()[..., 2:2 + 2 * nb].reshape(len(idx), -1, 2, nb).softmax(-1))
                acc = acc + torch.cat(ps, 1)
        out[idx] = (acc / len(models)).cpu().numpy().astype(np.float16)
        if i % 1280 == 0: print(tag, i, flush=True)
    out.flush()
print('DONE')
