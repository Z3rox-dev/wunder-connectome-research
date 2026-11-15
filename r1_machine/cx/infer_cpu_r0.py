"""CPU predictions (no GPU contention) of minGRU production students on the r0 sequences of valid -> /dev/shm/pred/NAME.npy (zeros elsewhere)."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import common
from common import *
torch.set_num_threads(int(os.environ.get('NT', '10')))
VX, VY = load('valid'); N = len(VX); rv = common._ridx(N); regs = [int(r) for r in os.environ.get('REGS', '0').split(',')]; idx = np.flatnonzero(np.isin(rv, regs))
for a in sys.argv[1:]:
    n, p = a.split('=')
    if os.path.exists(f'/dev/shm/pred/{n}.npy'): print('skip', n); continue
    ck = torch.load(p, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch', None)
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
    m = Net(ck['dscale'], **{**cfg, 'qtd': q}); m.load_state_dict(ck['sd']); m.eval(); t = time.time()
    P = predict(m, VX, idx, bs=32, dev='cpu', chunk=5000, amp=False)
    out = np.zeros((N, L, 2), np.float16); out[idx] = P.astype(np.float16); np.save(f'/dev/shm/pred/{n}.npy', out); print(n, f'{time.time() - t:.0f}s', flush=True)
