"""End-to-end run of the honest gated package /workspace/cx/audit_r0/HONQ (r0: minGRU pair + WorldLOB5 student by quote age) like the site:
float32 parquet rows, one predict() per row, int8 kernel; r0 sequences of V2.   usage: runq2.py TAG W0 W300 W1000 T0 [NPROC]"""
import os, sys, time, shutil, importlib.util, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "/workspace/wnn_connectome_starterpack"); sys.path.insert(0, "/workspace/cx")
TAG = sys.argv[1]; QM = [float(v) for v in sys.argv[2:6]]; NP = int(sys.argv[6]) if len(sys.argv) > 6 else 8
A = "/workspace/cx/audit_r0/"; PKG = A + "HONQ_" + TAG
if not os.path.exists(PKG):
    shutil.copytree(A + "HONQ", PKG); z = dict(np.load(PKG + "/weights.npz")); q = z["a_qmix"].copy(); q[0] = QM; z["a_qmix"] = q.astype(np.float32); np.savez(PKG + "/weights.npz", **z); print("a_qmix", z["a_qmix"].tolist(), flush=True)
class DP:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")
    def __init__(s, a, b, c, d): s.seq_ix, s.step_in_seq, s.need_prediction, s.state = a, b, c, d
PM = None; PF = None; FC = None
def work(g):
    global PM, PF, FC
    if PM is None:
        import pyarrow.parquet as pq
        from utils import FEATURE_COLUMNS
        spec = importlib.util.spec_from_file_location("sol_%d" % os.getpid(), os.path.join(PKG, "solution.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); PM = mod.PredictionModel()
        PF = pq.ParquetFile("/workspace/wnn_connectome_starterpack/datasets/valid.parquet"); FC = FEATURE_COLUMNS
    t = PF.read_row_group(int(g), use_threads=False); x = np.column_stack([t[c].to_numpy() for c in FC]).astype(np.float32); out = np.zeros((20000, 2), np.float32); t0 = time.time()
    for i in range(20000):
        y = PM.predict(DP(int(g) + 5000, i, i >= 99, x[i]))
        if y is not None: out[i] = y
    return g, out.astype(np.float16), time.time() - t0
if __name__ == "__main__":
    from multiprocessing import Pool
    from fbm import RV, V2
    ids = np.intersect1d(np.flatnonzero(RV == 0), V2); res = np.zeros((len(ids), 20000, 2), np.float16); t0 = time.time(); tt = []
    with Pool(NP) as p:
        for k, (g, o, dt) in enumerate(p.imap_unordered(work, [int(i) for i in ids], chunksize=2)):
            res[np.searchsorted(ids, g)] = o; tt.append(dt)
    np.save(A + "Q_%s.npy" % TAG, res); print("RUN_DONE %s: %d r0 sequences in %.0fs; time per row %.1f us" % (TAG, len(ids), time.time() - t0, 1e6 * np.mean(tt) / 20000), flush=True)
