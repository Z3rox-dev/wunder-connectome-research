"""Run a built package (directory with solution.py) on valid sequences exactly as the site does: float32 parquet rows, one predict() call per row.
usage: run_pkg_v2.py PKGDIR OUTNAME [v2|all] [NPROC]  -> /dev/shm/pred/OUTNAME.npy (float16, zeros on sequences not run)"""
import os, sys, time, importlib.util, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
PKG, OUT = sys.argv[1], sys.argv[2]; WHICH = sys.argv[3] if len(sys.argv) > 3 else 'v2'; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(s, a, b, c, d): s.seq_ix, s.step_in_seq, s.need_prediction, s.state = a, b, c, d
PM = None; PF = None; FC = None
def work(g):
    global PM, PF, FC
    if PM is None:
        import pyarrow.parquet as pq
        from utils import FEATURE_COLUMNS
        spec = importlib.util.spec_from_file_location('sol_%d' % os.getpid(), os.path.join(PKG, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); PM = mod.PredictionModel()
        PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); FC = FEATURE_COLUMNS
    t = PF.read_row_group(int(g), use_threads=False); x = np.column_stack([t[c].to_numpy() for c in FC]).astype(np.float32); out = np.zeros((20000, 2), np.float32)
    if os.environ.get("PKG_FP16") == "1": x = x.astype(np.float16).astype(np.float32)      # inputs rounded to the training precision
    for i in range(20000):
        y = PM.predict(DP(int(g) + 5000, i, i >= 99, x[i]))
        if y is not None: out[i] = y
    return g, out.astype(np.float16)
if __name__ == '__main__':
    from multiprocessing import Pool
    r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); ids = np.sort(vp[936:]) if WHICH == 'v2' else np.arange(1873)
    res = np.zeros((1873, 20000, 2), np.float16); t0 = time.time()
    with Pool(NP) as p:
        for k, (g, o) in enumerate(p.imap_unordered(work, [int(i) for i in ids], chunksize=4)):
            res[g] = o
            if k % 200 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
    np.save('/dev/shm/pred/' + OUT + '.npy', res); print('RUN_DONE', OUT, len(ids), f'{time.time() - t0:.0f}s', flush=True)
