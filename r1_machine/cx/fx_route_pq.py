"""Regime routing of a built package on FLOAT32 parquet rows (as on the site): the package's own router on the first 99 rows against the true tick-unit regime.
usage: fx_route_pq.py PKGDIR PARQUET UNIT.npy [NSEQ]"""
import numpy as np, sys, os, importlib.util, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
import pyarrow.parquet as pq
from utils import FEATURE_COLUMNS as FC
pkg, pqf, unitf = sys.argv[1], sys.argv[2], sys.argv[3]; nseq = int(sys.argv[4]) if len(sys.argv) > 4 else 0
spec = importlib.util.spec_from_file_location('sol', os.path.join(pkg, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol); pm = sol.PredictionModel()
UN = np.array([.125, .241, .469, .657]); R = np.argmin(np.abs(np.load(unitf)[:, None] - UN[None]), 1); PF = pq.ParquetFile(pqf); assert PF.num_row_groups == len(R), (PF.num_row_groups, len(R))
ii = np.arange(len(R)) if not nseq else np.sort(np.random.RandomState(1).choice(len(R), nseq, replace=False)); dec = np.zeros(len(ii), int); dec16 = np.zeros(len(ii), int); t0 = time.time()
def reg_of(x99):
    pm._start(); pm._wbuf[:99] = x99; pm.n = 99
    return int(pm._decide_fn(pm._wbufp, pm.n, pm._mup, pm._sdp, pm._cwp, pm._cbp, pm._rt_wqp, pm._rt_VAp))
for k, g in enumerate(ii):
    t = PF.read_row_group(int(g), columns=list(FC), use_threads=False).slice(0, 99); x = np.column_stack([t[c].to_numpy() for c in FC]).astype(np.float32)
    dec[k] = reg_of(x); dec16[k] = reg_of(x.astype(np.float16).astype(np.float32))
    if k % 500 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
for nm, d in (('float32 rows (site)', dec), ('rows rounded to fp16', dec16)):
    ok = d == R[ii]; print(f'{nm}: {len(ii)} sequences, routed to the true regime {int(ok.sum())} ({ok.mean() * 100:.3f} %), wrong: ' + str([(int(ii[j]), int(R[ii[j]]), int(d[j])) for j in np.flatnonzero(~ok)][:30]), flush=True)
