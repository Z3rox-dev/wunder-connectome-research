"""Verifier for a WorldLOB3 package on r1 (session Fable), after agy's verify_rt97_s2.py:
 1 zip size  2 prebuilt library + self-test, and gcc fallback  3 reset determinism / finiteness
 4 parity of the C package (float32 parquet rows, as on the site) against the PyTorch students on the training numerics (GPU bf16), per regime, overall and in quiet cells
 5 time per row, back to back with a reference package on the same core.
usage: vfy_fb.py ZIP REFZIP 'r0:ck:w,ck:w' 'r12:ck:w,ck:w' 'r3:ck:w,ck:w'"""
import os, sys, time, zipfile, tempfile, importlib.util, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS
import common
from common import load, D, Net, predict, FASTSCAN, splits
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
FASTSCAN[0] = True
ZIP, REF = sys.argv[1], sys.argv[2]; SPEC = {}
for a in sys.argv[3:]:
    k, rest = a.split(':', 1); SPEC[k] = [(p.split(':')[0], float(p.split(':')[1])) for p in rest.split(',')]
class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(s, a, b, c, d): s.seq_ix, s.step_in_seq, s.need_prediction, s.state = a, b, c, d
def load_pm(zpath, force_gcc=False):
    td = tempfile.mkdtemp(prefix='vfy_')
    with zipfile.ZipFile(zpath) as zf: zf.extractall(td)
    if force_gcc:
        for f in os.listdir(td):
            if f.endswith('.so'): os.remove(os.path.join(td, f))
    spec = importlib.util.spec_from_file_location('sol_%d' % (abs(hash((zpath, force_gcc))) % 10 ** 8), os.path.join(td, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.PredictionModel(), td
PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
def seq32(g):
    t = PF.read_row_group(int(g), use_threads=False); x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    return x.astype(np.float16).astype(np.float32) if os.environ.get('FP16IN') == '1' else x      # FP16IN=1: feed the package the float16-rounded rows the students were trained on
def run_pm(pm, ids):
    out = np.zeros((len(ids), 20000, 2), np.float32); t0 = 0.0
    for si, g in enumerate(ids):
        x = seq32(g); t1 = time.perf_counter()
        for t in range(20000):
            y = pm.predict(DP(int(g) + 1000, t, t >= 99, x[t]))
            if y is not None: out[si, t] = y
        t0 += time.perf_counter() - t1
    return out, t0
@torch.no_grad()
def pt(path, VX, idx):
    ck = torch.load(path, map_location='cpu', weights_only=False); cfg = dict(ck['cfg']); arch = cfg.pop('arch', 'std')
    if arch == 'wlob3': m = WorldLOB3Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); o = predict_wlob3(m, VX, idx, bs=12, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob2': m = WorldLOB2Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); o = predict_wlob2(m, VX, idx, bs=12, dev='cuda', chunk=2500, amp=True)
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1); m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda(); m.load_state_dict(ck['sd']); m.eval(); o = predict(m, VX, idx, bs=12, chunk=5000)
    del m; torch.cuda.empty_cache(); return o.astype(np.float32)
sz = os.path.getsize(ZIP) / 2 ** 20; print(f'1) zip {sz:.2f} MB (< 20: {sz < 20})', flush=True); assert sz < 20
pm, td = load_pm(ZIP); print('2) prebuilt library loaded, kernel =', getattr(pm, 'kernel', '?'), flush=True)
pmg, tdg = load_pm(ZIP, force_gcc=True); print('   gcc fallback loaded, kernel =', getattr(pmg, 'kernel', '?'), flush=True)
VX, VY = load('valid'); N = len(VX); rv = common._ridx(N); cel = np.load('/dev/shm/tch/valid_cell.npy', mmap_mode='r'); v2 = splits()['v2']
# sequences: per regime the 3 richest in quiet rows (cell >= 3) + 3 ordinary ones
ids = {}
for r in range(4):
    cand = np.flatnonzero(rv == r); q = np.array([(np.asarray(cel[i]) >= 3).mean() for i in cand]); o = np.argsort(-q); ids[r] = np.concatenate([cand[o[:3]], cand[o[len(o) // 2: len(o) // 2 + 3]]])
allids = np.concatenate([ids[r] for r in range(4)])
a1, _ = run_pm(pm, allids[:2]); a2, _ = run_pm(pm, allids[:2]); b1, _ = run_pm(pmg, allids[:2])
print(f'3) reset determinism max diff {np.abs(a1 - a2).max():.2e}; finite {bool(np.isfinite(a1).all())}; prebuilt vs gcc fallback max diff {np.abs(a1 - b1).max():.2e}', flush=True)
print('4) C package (float32 rows) vs PyTorch students (GPU, bf16 training path):', flush=True)
key = {0: 'r0', 1: 'r12', 2: 'r12', 3: 'r3'}; ok = True
for r in range(4):
    ii = ids[r]; C_, _ = run_pm(pm, ii); T_ = sum(w * pt(p, VX, ii) for p, w in SPEC[key[r]]) / sum(w for p, w in SPEC[key[r]]); c = np.stack([np.asarray(cel[i]) for i in ii])
    line = f'   r{r}: all corr {np.corrcoef(C_[:, 99:].ravel(), T_[:, 99:].ravel())[0, 1]:.6f} rmse {np.sqrt(((C_[:, 99:] - T_[:, 99:]) ** 2).mean()):.5f}'
    for lab, m in (('age>=300', c >= 3), ('age>=1000', c >= 4)):
        m = m.copy(); m[:, :99] = False
        if m.sum() > 100: cc = np.corrcoef(C_[m].ravel(), T_[m].ravel())[0, 1]; line += f' | {lab} corr {cc:.6f} (n={int(m.sum())})'; ok &= cc > 0.999
    line += ' | per-seq corr ' + ' '.join(f'{np.corrcoef(C_[k, 99:].ravel(), T_[k, 99:].ravel())[0, 1]:.4f}' for k in range(len(ii)))
    y = np.clip(np.asarray(VY[ii]), -2, 2); line += f' | score on these seqs (all rows): C {common.score(y, C_)[0]:.4f} torch {common.score(y, T_)[0]:.4f}'; print(line, flush=True)
print('   parity ok (quiet cells corr > .999):', ok, flush=True)
if os.environ.get('SKIP_TIME') == '1': print('VERIFY_DONE (no timing)', flush=True); sys.exit(0)
print('5) time per row, same core, back to back (this box is NOT quiet: use only the ratio):', flush=True)
ref, _ = load_pm(REF); tim = np.concatenate([ids[r][3:5] for r in range(4)])
for rep in range(2):
    for nm, m in (('reference', ref), ('candidate', pm)):
        _, dt = run_pm(m, tim); print(f'   rep {rep} {nm}: {dt / (len(tim) * 20000) * 1e6:.1f} us/row', flush=True)
print('VERIFY_DONE', flush=True)
