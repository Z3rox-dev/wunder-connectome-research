"""Evaluate compiled submission packages across all 937 full-length V2 sequences (valid_x.npy).

Usage:
  eval_pkg_v2.py [--np 10] NAME=PKGDIR [NAME2=PKGDIR2 ...]
"""
import argparse
import importlib.util
import os
import sys
import time
from multiprocessing import Pool
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

sys.path.insert(0, '/workspace/cx')
from common import D, L, WARM, splits, score

UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)

_PM = None
_VX = None
_PKG = None


class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')

    def __init__(self, a, b, c, d):
        self.seq_ix = a
        self.step_in_seq = b
        self.need_prediction = c
        self.state = d


def _init_worker(pkg_dir):
    global _PM, _VX, _PKG
    _PKG = pkg_dir
    spec = importlib.util.spec_from_file_location(f'sol_v2_{os.getpid()}', os.path.join(pkg_dir, 'solution.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _PM = mod.PredictionModel()
    _VX = np.load(D + 'valid_x.npy', mmap_mode='r')


def _work(item):
    j, g = item
    x = np.asarray(_VX[g], dtype=np.float32)
    out = np.zeros((L, 2), dtype=np.float32)
    pm = _PM
    for t in range(L):
        y = pm.predict(DP(int(g) + 200000, t, t >= WARM, x[t]))
        if y is not None:
            out[t] = y
    return j, out


def eval_package(name, pkg_dir, v2_idx, vy_v2, vm_v2, vr_v2, nproc):
    t0 = time.time()
    preds = np.zeros((len(v2_idx), L, 2), dtype=np.float32)
    with Pool(nproc, initializer=_init_worker, initargs=(pkg_dir,)) as pool:
        for j, out in pool.imap_unordered(_work, list(enumerate(v2_idx.tolist())), chunksize=4):
            preds[j] = out
    dt = time.time() - t0
    finite = bool(np.isfinite(preds).all())
    max_abs = float(np.nanmax(np.abs(preds)))
    s_m, s_t = score(vy_v2, preds, vm_v2)
    s_all, _ = score(vy_v2, preds)
    reg_s = []
    for r in range(4):
        q = (vr_v2 == r)
        sr, _ = score(vy_v2[q], preds[q], vm_v2[q])
        reg_s.append(sr)
    print(
        f'{name:10s} | finite={finite} max|p|={max_abs:.4f} | '
        f'V2={s_m:.5f} (t0={s_t[0]:.5f}, t1={s_t[1]:.5f}) V2_all={s_all:.5f} | '
        f'r=[{", ".join(f"{x:.5f}" for x in reg_s)}] | {dt:.1f}s',
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--np', type=int, default=10)
    ap.add_argument('specs', nargs='+')
    args = ap.parse_args()

    sp = splits()
    v2_idx = np.sort(sp['v2'])
    vy = np.load(D + 'valid_y.npy', mmap_mode='r')
    vm = np.load(D + 'valid_m.npy', mmap_mode='r')
    vu = np.load(D + 'valid_unit.npy')
    vr_all = np.argmin(np.abs(vu[:, None] - UNITS[None, :]), axis=1)

    vy_v2 = np.asarray(vy[v2_idx], dtype=np.float32)
    vm_v2 = np.asarray(vm[v2_idx], dtype=bool)
    vr_v2 = vr_all[v2_idx]

    print(f'Evaluating {len(args.specs)} package(s) on V2 ({len(v2_idx)} seqs, nproc={args.np})', flush=True)
    for spec_s in args.specs:
        name, pkg_dir = spec_s.split('=', 1)
        eval_package(name, pkg_dir, v2_idx, vy_v2, vm_v2, vr_v2, args.np)


if __name__ == '__main__':
    main()
