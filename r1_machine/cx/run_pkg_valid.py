"""Run a built package (dir with solution.py) row by row on valid sequences, in parallel worker processes, exactly like the site callback;
save predictions (N, L, 2) float32 to OUT.npy. python run_pkg_valid.py PKG_DIR OUT.npy [v2|all] [NPROC]"""
import sys, os, numpy as np, importlib.util, multiprocessing as mp
from dataclasses import dataclass
sys.path.insert(0, '/workspace/cx')
L, WARM = 20000, 99


@dataclass
class DP:
    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    state: np.ndarray


def work(args):
    pkg, ids, out = args
    spec = importlib.util.spec_from_file_location('solution', os.path.join(pkg, 'solution.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    model = m.PredictionModel(); X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); O = np.load(out, mmap_mode='r+')
    for i in ids:
        x = np.asarray(X[i], np.float32); o = np.zeros((L, 2), np.float32)
        for t in range(L):
            r = model.predict(DP(int(i), t, t >= WARM, x[t]))
            if r is not None: o[t] = r
        O[i] = o
    O.flush(); return len(ids)


if __name__ == '__main__':
    pkg, out = sys.argv[1], sys.argv[2]; which = sys.argv[3] if len(sys.argv) > 3 else 'v2'; npr = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    from common import splits
    ids = splits()['v2'] if which == 'v2' else np.arange(1873)
    np.lib.format.open_memmap(out, 'w+', np.float32, (1873, L, 2)).flush()
    chunks = [(pkg, ids[k::npr], out) for k in range(npr)]
    with mp.get_context('spawn').Pool(npr) as p: print('done seqs', sum(p.map(work, chunks)), flush=True)
