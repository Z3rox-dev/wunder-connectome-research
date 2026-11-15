"""Premise check: train/inference INPUT PRECISION mismatch. Models are trained (and judged locally) on float16-rounded features
(data/*_x.npy), but the site feeds the original float32 values. Run a built package row by row (exactly like the site callback)
on the same valid sequences twice: (a) fp16-rounded inputs (= local judge), (b) float32 inputs from valid.parquet (= site).
Report how often rounding hides changes, prediction agreement, and the official metric under both inputs.
python plots/fresh2_fp32.py PKG_DIR NSEQ NPROC"""
import sys, os, numpy as np, importlib.util, multiprocessing as mp
from dataclasses import dataclass
sys.path.insert(0, '/workspace/cx')
L, WARM = 20000, 99
PQ = '/workspace/wnn_connectome_starterpack/datasets/valid.parquet'


@dataclass
class DP:
    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    state: np.ndarray


def read32(g):
    import pyarrow.parquet as pq
    sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
    t = pq.ParquetFile(PQ).read_row_group(int(g), columns=FEATURE_COLUMNS, use_threads=False)
    return np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)


def run(model, x, sid):
    o = np.zeros((L, 2), np.float32)
    for t in range(L):
        r = model.predict(DP(int(sid), t, t >= WARM, x[t]))
        if r is not None: o[t] = r
    return o


def work(args):
    pkg, ids = args
    spec = importlib.util.spec_from_file_location('solution', os.path.join(pkg, 'solution.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    model = m.PredictionModel(); X16 = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); res = []
    for i in ids:
        x32 = read32(i); x16 = np.asarray(X16[i], np.float32)
        assert np.abs(x32.astype(np.float16).astype(np.float32) - x16).max() == 0, 'row-group / npy mismatch'
        d32 = np.diff(x32, axis=0) != 0; d16 = np.diff(x16, axis=0) != 0
        hid = (d32 & ~d16).sum(0); ch32 = d32.sum(0)
        p16 = run(model, x16, 10 ** 6 + i); p32 = run(model, x32, 2 * 10 ** 6 + i)
        res.append((i, p16, p32, hid, ch32))
    return res


if __name__ == '__main__':
    pkg = sys.argv[1]; n = int(sys.argv[2]); npr = int(sys.argv[3])
    from common import splits, score
    VY = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); VM = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); U = np.load('/workspace/cx/data/valid_unit.npy')
    reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
    ids = np.sort(np.random.RandomState(1).permutation(splits()['v2'])[:n])      # V2 = never in the label members' training
    chunks = [(pkg, ids[k::npr]) for k in range(npr)]
    with mp.get_context('spawn').Pool(npr) as p: out = sum(p.map(work, chunks), [])
    out.sort(key=lambda r: r[0]); ids = np.array([r[0] for r in out])
    P16 = np.stack([r[1] for r in out]); P32 = np.stack([r[2] for r in out]); HID = np.stack([r[3] for r in out]); CH = np.stack([r[4] for r in out])
    Y = np.asarray(VY[ids]); M = np.asarray(VM[ids]); rg = reg[ids]
    print(f'package {pkg}  sequences {len(ids)} (V2)  regimes {np.bincount(rg, minlength=4)}')
    names = [('i0 bid px', 0, 11), ('i0 ask px', 11, 22), ('i0 bid vol', 22, 33), ('i0 ask vol', 33, 44), ('i0 trade', 44, 52), ('i1 px', 52, 74), ('i1 vol', 74, 96), ('i1 trade', 96, 104), ('extras a0-a7', 104, 112)]
    print('changes invisible after fp16 rounding (share of float32 changes), by column group and regime:')
    for nm, a, b in names:
        print(f'  {nm:13s}', ' '.join(f'r{g} {HID[rg == g][:, a:b].sum() / max(CH[rg == g][:, a:b].sum(), 1):.4f}' for g in range(4)))
    sc = M[:, WARM:]
    for g in list(range(4)) + ['all']:
        k = (rg == g) if g != 'all' else np.ones(len(ids), bool)
        if k.sum() == 0: continue
        s16 = score(Y[k], P16[k], M[k])[0]; s32 = score(Y[k], P32[k], M[k])[0]
        a, b = P16[k][:, WARM:][sc[k]], P32[k][:, WARM:][sc[k]]
        c = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(2)]
        print(f'regime {g}: n {k.sum():4d}  WP fp16-inputs {s16:.5f}  float32-inputs {s32:.5f}  diff {s32 - s16:+.5f}  corr(p16,p32) scored rows {c[0]:.5f}/{c[1]:.5f}  max|dp| {np.abs(a - b).max():.4f}')
