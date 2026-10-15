"""CPU fallback: valid predictions for one model into the ens_stack cache (/dev/shm/v_<name>.npy)."""
import sys, numpy as np, torch
from common import *
torch.set_num_threads(28); n = sys.argv[1]
VX, VY = load('valid'); ck = torch.load(f'runs/{n}.pt', weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval()
out = np.zeros((1873, L, 2), np.float16)
with torch.no_grad():
    for i in range(0, 1873, 16):
        x = torch.from_numpy(np.asarray(VX[i:i + 16], dtype=np.float32)); st = None; o = []
        for s in range(0, L, 5000): r, st = m(x[:, s:s + 5000], st); o.append(r[..., :2])
        out[i:i + 16] = torch.cat(o, 1).numpy().astype(np.float16)
        if i % 320 == 0: print(i, flush=True)
np.save(f'/dev/shm/v_{n}.npy', out); print('DONE')
