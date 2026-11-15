"""Run a built package on the 400 held-out TRAIN pieces (splits()['hold'], never seen by the honest students), one predict() call per row.
Inputs come from train_x.npy (fp16 -> float32).  usage: run_pkg_hold.py PKGDIR OUTNAME [NPROC] -> /dev/shm/pred_hold/OUTNAME.npy (400, 20000, 2) float16"""
import os, sys, time, importlib.util, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
PKG, OUT = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 14
D = '/workspace/cx/data/'
class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(s, a, b, c, d): s.seq_ix, s.step_in_seq, s.need_prediction, s.state = a, b, c, d
PM = None; X = None
def work(a):
    global PM, X
    j, g = a
    if PM is None:
        spec = importlib.util.spec_from_file_location('sol_%d' % os.getpid(), os.path.join(PKG, 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); PM = mod.PredictionModel()
        X = np.load(D + 'train_x.npy', mmap_mode='r')
    x = np.asarray(X[g]).astype(np.float32); out = np.zeros((20000, 2), np.float32)
    for i in range(20000):
        y = PM.predict(DP(int(g) + 100000, i, i >= 99, x[i]))
        if y is not None: out[i] = y
    return j, out.astype(np.float16)
if __name__ == '__main__':
    from multiprocessing import Pool
    r_ = np.random.RandomState(0); p = r_.permutation(10607); hold = np.sort(p[:400])
    os.makedirs('/dev/shm/pred_hold', exist_ok=True); res = np.zeros((400, 20000, 2), np.float16); t0 = time.time()
    with Pool(NP) as pool:
        for k, (j, o) in enumerate(pool.imap_unordered(work, list(enumerate(hold.tolist())), chunksize=2)): res[j] = o
    np.save('/dev/shm/pred_hold/' + OUT + '.npy', res); print('RUN_DONE', OUT, f'{time.time() - t0:.0f}s', flush=True)
