"""Does feeding float32 inputs (the site) instead of the float16-rounded inputs of training change the HONEST score of the students?
Step 1: build /dev/shm/v2x32.npy = float32 features of the V2 sequences from valid.parquet (937 x 20000 x 112).
Step 2: predictions of honest students on V2 with float32 inputs -> /dev/shm/pred/NAME_f32.npy (full-size array, zeros outside V2); the float16-input predictions already exist as NAME.npy."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
FASTSCAN[0] = True
v2 = np.sort(splits()['v2']); F = '/dev/shm/v2x32.npy'
if not os.path.exists(F):
    import pyarrow.parquet as pq
    from utils import FEATURE_COLUMNS
    from concurrent.futures import ProcessPoolExecutor
    out = np.lib.format.open_memmap(F + '.tmp.npy', mode='w+', dtype=np.float32, shape=(len(v2), L, 112)); del out
    def work(a):
        lo, hi = a; pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); o = np.lib.format.open_memmap(F + '.tmp.npy', mode='r+')
        for k in range(lo, hi):
            t = pf.read_row_group(int(v2[k]), use_threads=False); o[k] = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        return hi
    b = np.linspace(0, len(v2), 33).astype(int)
    with ProcessPoolExecutor(8) as ex: list(ex.map(work, [(b[i], b[i + 1]) for i in range(32)]))
    os.rename(F + '.tmp.npy', F); print('built', F, flush=True)
X32 = np.load(F, mmap_mode='r'); VX, VY = load('valid'); N = len(VX)
d = np.abs(np.asarray(X32[:3]) - np.asarray(VX[v2[:3]]).astype(np.float32)).max(); print('max |float32 - float16| on 3 sequences:', float(d), flush=True)
class Sub:      # presents the V2 float32 rows under the valid indexing (so that the per-sequence regime lookup by array length 1873 keeps working)
    def __init__(s): s.shape = (N, L, 112); s.pos = {int(g): k for k, g in enumerate(v2)}
    def __len__(s): return N
    def __getitem__(s, idx): return np.stack([np.asarray(X32[s.pos[int(i)]]) for i in np.atleast_1d(idx)])
XS = Sub()
for a in sys.argv[1:]:
    n, p = a.split('=')
    if os.path.exists(f'/dev/shm/pred/{n}_f32.npy'): print('skip', n); continue
    ck = torch.load(p, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); arch = cfg.pop('arch', 'std'); t = time.time()
    if arch == 'wlob3': m = WorldLOB3Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); P = predict_wlob3(m, XS, v2, bs=16, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob2': m = WorldLOB2Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); P = predict_wlob2(m, XS, v2, bs=16, dev='cuda', chunk=2500, amp=True)
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1); m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda(); m.load_state_dict(ck['sd']); m.eval(); P = predict(m, XS, v2, bs=16, chunk=5000)
    out = np.zeros((N, L, 2), np.float16); out[v2] = P.astype(np.float16); np.save(f'/dev/shm/pred/{n}_f32.npy', out); del m; torch.cuda.empty_cache(); print(n, f'{time.time() - t:.0f}s', flush=True)
print('F32_DONE', flush=True)
