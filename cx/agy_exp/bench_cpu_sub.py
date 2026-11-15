"""Calibrated single-core CPU benchmark comparing RT91ab (site-measured 36m47s) against candidate RT93 layouts."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import numpy as np

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"


class DP:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")
    def __init__(self, seq_ix, step_in_seq, need_prediction, state):
        self.seq_ix = seq_ix
        self.step_in_seq = step_in_seq
        self.need_prediction = need_prediction
        self.state = state


def bench_zip(zip_path, X_sub, regs_sub, label):
    tmp = tempfile.mkdtemp(prefix="bench_")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        mod_name = f"sol_{abs(hash(tmp))}"
        spec = importlib.util.spec_from_file_location(mod_name, os.path.join(tmp, "solution.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pm = mod.PredictionModel()

        # Warmup JIT / Q8 quantization cache across all 4 regimes (1 seq each)
        for r in range(4):
            si = int(np.flatnonzero(regs_sub == r)[0])
            arr = X_sub[si]
            for t in range(300):
                pm.predict(DP(9000 + r, t, t >= 99, arr[t]))

        reg_times = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        reg_rows = {0: 0, 1: 0, 2: 0, 3: 0}
        for i in range(len(X_sub)):
            arr = X_sub[i]
            r = int(regs_sub[i])
            t0 = time.perf_counter()
            for t in range(arr.shape[0]):
                pm.predict(DP(i, t, t >= 99, arr[t]))
            dt = time.perf_counter() - t0
            reg_times[r] += dt
            reg_rows[r] += arr.shape[0]

        us_r = [1e6 * reg_times[r] / max(1, reg_rows[r]) for r in range(4)]
        w_val = [0.2125, 0.1853, 0.2301, 0.3721]
        w_trn = [0.1230, 0.1185, 0.3288, 0.4296]
        us_val = sum(w * u for w, u in zip(w_val, us_r))
        us_trn = sum(w * u for w, u in zip(w_trn, us_r))
        return us_r, us_val, us_trn
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    X = np.load("/workspace/cx/data/valid_x.npy", mmap_mode="r")
    U = np.load("/workspace/cx/data/valid_unit.npy")
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    vreg = np.argmin(np.abs(U[:, None] - UNITS[None]), 1)

    # 20 sequences x 20,000 rows = 400,000 rows (5 per regime -> exact per-regime timing)
    sel = []
    for r in range(4):
        sel.extend(np.flatnonzero(vreg == r)[:5].tolist())
    X_sub = np.ascontiguousarray(X[sel], dtype=np.float32)
    regs_sub = vreg[sel]

    base_zip = "/workspace/submission_RT91ab_teachAB_F2_int8.zip"
    us_r0, us_val0, us_trn0 = bench_zip(base_zip, X_sub, regs_sub, "RT91ab")
    print(f"{'LAYOUT':<26s} {'r0_us':>7s} {'r1_us':>7s} {'r2_us':>7s} {'r3_us':>7s} | {'val_us':>7s} {'trn_us':>7s} | {'Site_val':>9s} {'Site_trn':>9s}", flush=True)
    print(f"{'RT91ab (actual 36.78m)':<26s} {us_r0[0]:7.2f} {us_r0[1]:7.2f} {us_r0[2]:7.2f} {us_r0[3]:7.2f} | {us_val0:7.2f} {us_trn0:7.2f} | {'36.8m':>9s} {'36.8m':>9s}", flush=True)

    c1 = "/workspace/cx/agy_exp/runs/STW2R_s197.pt"
    c2 = "/workspace/cx/agy_exp/runs/STW2R_s96.pt"
    c3 = "/workspace/cx/agy_exp/runs/WLOB2R_e9_s300.pt"

    configs = [
        ("A:[0,1,2,2] pureB", [f"{c1}:0,1.0,0.5,0.5", f"{c2}:0,0.0,0.5,0.5"], "0.0,0.65,1.0", "1.0", "all"),
        ("B:[0,1,2,3] pureB", [f"{c1}:0,1.0,0.5,0.3334", f"{c2}:0,0.0,0.5,0.3333", f"{c3}:0,0.0,0.0,0.3333"], "0.0,0.65,1.0", "1.0", "all"),
        ("B2:[0,2,2,3] pure123", [f"{c1}:0,0.5,0.5,0.3334", f"{c2}:0,0.5,0.5,0.3333", f"{c3}:0,0.0,0.0,0.3333"], "0.0,1.0,1.0", "1.0", "all"),
        ("H:[0,1,2,2]+15%LX", [f"{c1}:0,1.0,0.5,0.5", f"{c2}:0,0.0,0.5,0.5"], "0.0,0.65,1.0", "0.85", "2"),
    ]

    for name, wspecs, ma, mb, bkeep in configs:
        td = tempfile.mkdtemp(prefix="bsub_")
        zp = os.path.join(td, "sub.zip")
        try:
            cmd = [
                "/venv/main/bin/python3", "/workspace/cx/agy_exp/build_wlob2_sub.py",
                td, zp, "--W", *wspecs, "--mix_a", ma, "--mix_b", mb, "--mg_b_keep", bkeep
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            ur, uv, ut = bench_zip(zp, X_sub, regs_sub, name)
            sv = 36.78 * (uv / us_val0)
            st = 36.78 * (ut / us_trn0)
            print(f"{name:<26s} {ur[0]:7.2f} {ur[1]:7.2f} {ur[2]:7.2f} {ur[3]:7.2f} | {uv:7.2f} {ut:7.2f} | {sv:8.1f}m {st:8.1f}m", flush=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
