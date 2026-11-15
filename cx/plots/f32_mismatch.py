"""TRAIN/TEST PRECISION MISMATCH: models are trained (and judged locally) on float16-rounded inputs, the site feeds float32.
Same proxy models (VAkr_s96 small set, VAlx_s96 large set, routed by regime), same V2 sequences, inputs = float16 copy vs exact float32
from valid.parquet.  Prints the V2 score for both, overall and per regime."""
import numpy as np, sys, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2'][::2]
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
f = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); names = f.schema_arrow.names
fc = [n for n in names if n not in ('seq_ix', 'step_in_seq', 'need_prediction', 'is_scored', 't0', 't1')]; assert len(fc) == 112
X32 = np.stack([f.read_row_group(int(i), columns=fc).to_pandas().to_numpy(np.float32) for i in v2])
X16 = np.asarray(VX[v2]).astype(np.float32)
print('seqs', len(v2), '| max |f32 - f16| %.5f, rows differing %.3f' % (np.abs(X32 - X16).max(), (np.abs(X32 - X16).max(2) > 0).mean()), flush=True)
def model(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); return m
mA, mB = model('VAkr_s96'), model('VAlx_s96'); idx = np.arange(len(v2)); big = reg[v2] == 3
out = {}
for tag, X in (('float16 (as trained)', X16), ('float32 (as on site)', X32)):
    pa = predict(mA, X, idx, bs=16); pb = predict(mB, X, idx, bs=16); out[tag] = np.where(big[:, None, None], pb, pa)
y = np.asarray(VY[v2]); m = np.asarray(VM[v2]).astype(np.float32); m[:, :99] = 0
for tag, P in out.items():
    r = [score(y[reg[v2] == g], P[reg[v2] == g], m[reg[v2] == g])[0] for g in range(4)]
    print(f'{tag:22s} all {score(y, P, m)[0]:.5f} | r0 {r[0]:.4f} r1 {r[1]:.4f} r2 {r[2]:.4f} r3 {r[3]:.4f}', flush=True)
d = np.abs(out['float32 (as on site)'] - out['float16 (as trained)']); print('prediction change: mean %.4f  p99 %.4f  max %.3f' % (d.mean(), np.quantile(d, .99), d.max()))
