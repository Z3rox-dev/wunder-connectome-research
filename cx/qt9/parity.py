"""Package vs torch parity (CPU), same float32 inputs: A side = blend of the two students with the regime weights (r0 .65/.35, r1 .5/.5, r2 .4/.6); r3 = RT86a vs RT85 bitwise (B side unchanged).
Reports corr and rms diff (rows >= 99) of package vs torch blend, for RT86a (MA15MF_s96, MA25MF_s197) and RT85 (MA15QF_s96, MA25QF_s197)."""
import sys, os, importlib.util, numpy as np, torch, pyarrow.parquet as pq
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '4'
torch.set_num_threads(4)
sys.path.insert(0, '/workspace/cx'); from common import Net, predict
SP = '/workspace/wnn_connectome_starterpack'; sys.path.insert(0, SP); import utils
from utils import DataPoint, FEATURE_COLUMNS
pf = pq.ParquetFile(SP + '/datasets/valid.parquet'); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
class FP32:
    def __len__(self): return 1873
    def __getitem__(self, idx): return np.stack([np.column_stack([pf.read_row_group(int(i))[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32) for i in np.atleast_1d(idx)])
X = FP32(); W = {0: (.65, .35), 1: (.5, .5), 2: (.4, .6)}
seqs = {r: [int(s) for s in range(4, 1800, 9) if rv[s] == r][:2] for r in range(4)}
def torch_pred(name, idx):
    ck = torch.load(f'/workspace/cx/runs/{name}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); return predict(m, X, np.array(idx), bs=2, dev='cpu', amp=False)
def pkg_pred(sub, s):
    spec = importlib.util.spec_from_file_location('sol_' + os.path.basename(sub) + str(s), os.path.join(sub, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); m = mod.PredictionModel()
    t = pf.read_row_group(s); f = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); out = np.zeros((20000, 2), np.float32)
    for st in range(20000):
        v = m.predict(DataPoint(s, st, st >= 99, f[st]))
        if v is not None: out[st] = v
    return out
pk = {}
for tag, sub in (('RT86a', '/workspace/sub_RT86a_mirrorA_int8'), ('RT85', '/workspace/sub_RT85_qtdA_int8')):
    for r in range(4):
        for s in seqs[r]: pk[(tag, s)] = pkg_pred(sub, s)
for r in range(4):
    for s in seqs[r]:
        if r == 3: print(f'r3 seq {s}: RT86a vs RT85 package outputs identical: {np.array_equal(pk[("RT86a", s)], pk[("RT85", s)])} (max |diff| {np.abs(pk[("RT86a", s)] - pk[("RT85", s)]).max():.2e})', flush=True)
for tag, (n15, n25) in (('RT86a', ('MA15MF_s96', 'MA25MF_s197')), ('RT85', ('MA15QF_s96', 'MA25QF_s197'))):
    idx = [s for r in (0, 1, 2) for s in seqs[r]]; a = torch_pred(n15, idx); b = torch_pred(n25, idx)
    for j, s in enumerate(idx):
        r = rv[s]; tb = W[r][0] * a[j] + W[r][1] * b[j]; p = pk[(tag, s)][99:]; tt = tb[99:]
        c = np.mean([np.corrcoef(p[:, k], tt[:, k])[0, 1] for k in (0, 1)]); d = np.sqrt(np.mean((p - tt) ** 2)); sc = np.sqrt(np.mean(tt ** 2))
        c15 = np.mean([np.corrcoef(p[:, k], a[j][99:, k])[0, 1] for k in (0, 1)])
        print(f'{tag} r{r} seq {s}: package vs torch blend corr {c:.6f}, rms diff {d:.4f} (rms pred {sc:.3f}) | corr with TK15 student alone {c15:.4f}', flush=True)
