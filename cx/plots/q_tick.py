"""q cache for --tick models: predict all valid with per-sequence regime index; saves /dev/shm/q_<name>.npz (v only). usage: q_tick.py RUN..."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); U = np.load(D + 'valid_unit.npy'); R = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda()
    nb = ck['sd']['m1r'].shape[-1]; m.register_buffer('m1r', torch.zeros(4, 2, nb, device='cuda')); m.register_buffer('m0r', torch.ones(4, 2, nb, device='cuda'))
    m.load_state_dict(ck['sd']); v = predict(m, VX, np.arange(len(U)), bs=32, ridx=R)
    np.savez(f'/dev/shm/q_{n.replace("_last", "")}.npz', v=v.astype(np.float16)); print('saved', n, flush=True)
