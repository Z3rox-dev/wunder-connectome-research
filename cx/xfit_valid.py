"""Valid-only predictions of an ensemble (mean of members) -> /dev/shm/xv_<name>.npy (1873, L, 2) float16. Used to build recency-aware
cross-fitted valid targets (members trained on train + one valid half predict the other half). usage: python xfit_valid.py NAME m1 m2 ..."""
import sys, numpy as np, torch
from common import *
name = sys.argv[1]; names = sys.argv[2:]; VX, VY = load('valid')
models = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); models.append(m)
out = np.zeros((len(VY), L, 2), np.float32)
for i in range(0, len(VY), 128):
    idx = np.arange(i, min(i + 128, len(VY)))
    out[idx] = sum(predict(m, VX, idx, bs=64) for m in models) / len(models)
np.save(f'/dev/shm/xv_{name}.npy', out.astype(np.float16)); print('DONE')
