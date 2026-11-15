"""CPU predictions (no GPU contention with graph-mode trainings) of WorldLOB2/3 students on selected regimes of valid -> /dev/shm/pred/NAME.npy (zeros elsewhere).
env REGS=1,2,3 (default), SPLIT=v2|all (default v2), NT threads."""
import sys, os, time, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
torch.set_num_threads(int(os.environ.get('NT', '10')))
VX, VY = load('valid'); N = len(VX); rv = common._ridx(N); regs = [int(r) for r in os.environ.get('REGS', '1,2,3').split(',')]
base = splits()['v2'] if os.environ.get('SPLIT', 'v2') == 'v2' else np.arange(N); idx = base[np.isin(rv[base], regs)]
for a in sys.argv[1:]:
    n, p = a.split('=')
    if os.path.exists(f'/dev/shm/pred/{n}.npy'): print('skip', n); continue
    ck = torch.load(p, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch'); t = time.time()
    m = (WorldLOB3Net if arch == 'wlob3' else WorldLOB2Net)(ck['dscale'], **cfg); m.load_state_dict(ck['sd']); m.eval()
    P = (predict_wlob3 if arch == 'wlob3' else predict_wlob2)(m, VX, idx, bs=16, dev='cpu', chunk=2500, amp=False)
    out = np.zeros((N, L, 2), np.float16); out[idx] = P.astype(np.float16); np.save(f'/dev/shm/pred/{n}.npy', out); print(n, len(idx), f'{time.time() - t:.0f}s', flush=True)
