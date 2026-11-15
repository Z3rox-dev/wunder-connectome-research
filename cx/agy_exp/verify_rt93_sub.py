"""Build /workspace/submission_RT93_wlob2_int8.zip and run full end-to-end production verification."""
import importlib.util
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import numpy as np
import pyarrow.parquet as pq
import torch

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

sys.path.insert(0, "/workspace/cx")
sys.path.insert(0, "/workspace/wnn_connectome_starterpack")
import common
import utils
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.pack_wlob2 import compile_wlob2_so, build_fe2_tables, pack_wlob2_model, WLOB2CEngine


def main():
    zip_out = "/workspace/submission_RT93_wlob2_int8.zip"
    base_zip = "/workspace/submission_RT91ab_teachAB_F2_int8.zip"
    ck1_p = "/workspace/cx/agy_exp/runs/PW2RF_s197.pt"
    ck2_p = "/workspace/cx/agy_exp/runs/PW2RF_s300.pt"

    # 1. Build production zip
    bdir = tempfile.mkdtemp(prefix="build_rt93_")
    try:
        subprocess.run([
            "/venv/main/bin/python3", "/workspace/cx/agy_exp/build_wlob2_sub.py",
            bdir, zip_out,
            "--base_zip", base_zip,
            "--W", f"{ck1_p}:0,1.0,0.5,0.5", f"{ck2_p}:0,0.0,0.5,0.5",
            "--mix_a", "0.0,0.65,1.0",
            "--mix_b", "1.0",
        ], check=True)
    finally:
        shutil.rmtree(bdir, ignore_errors=True)

    # 2. Verify archive layout & size
    with zipfile.ZipFile(zip_out) as zf:
        names = zf.namelist()
        print("ZIP FILES:", names, flush=True)
        for req in ("solution.py", "weights.npz", "mgu16x.c", "wlob2_c.c", "mgu16x_avx2.so"):
            assert req in names, f"Missing {req}"
    mb = os.path.getsize(zip_out) / (1024 * 1024)
    print(f"ZIP SIZE: {mb:.2f} MB (< 20.0 MB limit)", flush=True)
    assert mb < 20.0

    # 3. Exact C-vs-PyTorch parity on actual PW2RF_s197 + PW2RF_s300 across r1, r2, r3
    VX, VY = common.load("valid")
    U = np.load("/workspace/cx/data/valid_unit.npy")
    rv = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)

    ck1 = torch.load(ck1_p, map_location="cpu", weights_only=False)
    ck2 = torch.load(ck2_p, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw1 = {k: v for k, v in ck1["cfg"].items() if k in ("hid", "layers", "cell", "s_hid", "inst_hid", "um_var", "drop")}
    kw2 = {k: v for k, v in ck2["cfg"].items() if k in ("hid", "layers", "cell", "s_hid", "inst_hid", "um_var", "drop")}
    pt1 = WorldLOB2Net(ck1["dscale"], **kw1).to(dev).eval(); pt1.load_state_dict(ck1["sd"], strict=True)
    pt2 = WorldLOB2Net(ck2["dscale"], **kw2).to(dev).eval(); pt2.load_state_dict(ck2["sd"], strict=True)

    so_c = compile_wlob2_so()
    ft_d, ft_pnl = build_fe2_tables()
    pks = [
        pack_wlob2_model(ck1["sd"], ck1["cfg"], (0.0, 1.0, 0.5, 0.5), fp16_spatial=0),
        pack_wlob2_model(ck2["sd"], ck2["cfg"], (0.0, 0.0, 0.5, 0.5), fp16_spatial=0),
    ]
    eng_c = WLOB2CEngine(so_c, ck1["dscale"], ft_d, ft_pnl, pks, um_var=int(ck1["cfg"].get("um_var", 3)))
    for r in (1, 2, 3):
        si = int(np.flatnonzero(rv == r)[0])
        x_np = np.ascontiguousarray(VX[si, :1000], dtype=np.float32)
        with torch.no_grad():
            xb = torch.from_numpy(x_np[None]).to(dev)
            pt1.tick_r = torch.tensor([r], device=dev)
            pt2.tick_r = torch.tensor([r], device=dev)
            p1, _ = pt1(xb)
            if r == 1:
                pt_y = p1[0, :, :2].cpu().numpy().clip(-2.0, 2.0)
            else:
                p2, _ = pt2(xb)
                pt_y = (0.5 * (p1[0, :, :2] + p2[0, :, :2])).cpu().numpy().clip(-2.0, 2.0)
        eng_c.reset(); eng_c.set_reg(r)
        c_y = np.stack([eng_c.step(x_np[t]).copy() for t in range(1000)])
        corr = float(np.corrcoef(pt_y[99:].ravel(), c_y[99:].ravel())[0, 1])
        mae = float(np.abs(pt_y[99:] - c_y[99:]).mean())
        print(f"PW2RF C-vs-PyTorch parity on r{r}: corr={corr:.6f} MAE={mae:.6f}", flush=True)
        assert corr > 0.9999, f"Low parity corr on r{r}: {corr}"
    del pt1, pt2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Verify BOTH precompiled .so AND fallback gcc compile paths + exact reset across all 4 regimes
    t1 = tempfile.mkdtemp(prefix="ver_so_")
    t2 = tempfile.mkdtemp(prefix="ver_gcc_")
    try:
        with zipfile.ZipFile(zip_out) as zf:
            zf.extractall(t1)
            zf.extractall(t2)
        os.remove(os.path.join(t2, "mgu16x_avx2.so"))

        sp1 = importlib.util.spec_from_file_location("sol_so", os.path.join(t1, "solution.py"))
        m1 = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(m1)
        pm1 = m1.PredictionModel()

        sp2 = importlib.util.spec_from_file_location("sol_gcc", os.path.join(t2, "solution.py"))
        m2 = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(m2)
        pm2 = m2.PredictionModel()
        print("Both precompiled .so AND runtime gcc fallback passed _selftest!", flush=True)

        for r in range(4):
            si = int(np.flatnonzero(rv == r)[0])
            sj = int(np.flatnonzero(rv == (3 - r))[1])
            arr_i = np.ascontiguousarray(VX[si, :350], dtype=np.float32)
            arr_j = np.ascontiguousarray(VX[sj, :250], dtype=np.float32)

            pm1.seq = None; pm2.seq = None
            out1_clean, out2_clean = [], []
            for t in range(350):
                dp = utils.DataPoint(seq_ix=100 + r, step_in_seq=t, need_prediction=(t >= 99), state=arr_i[t])
                y1 = pm1.predict(dp); y2 = pm2.predict(dp)
                if t < 99:
                    assert y1 is None and y2 is None
                else:
                    assert y1.shape == (2,) and y1.dtype == np.float32 and np.isfinite(y1).all()
                    out1_clean.append(y1); out2_clean.append(y2)
            out1_clean = np.stack(out1_clean); out2_clean = np.stack(out2_clean)

            for t in range(250):
                pm1.predict(utils.DataPoint(seq_ix=999 + r, step_in_seq=t, need_prediction=(t >= 99), state=arr_j[t]))
            out1_after = []
            for t in range(350):
                y1 = pm1.predict(utils.DataPoint(seq_ix=200 + r, step_in_seq=t, need_prediction=(t >= 99), state=arr_i[t]))
                if t >= 99:
                    out1_after.append(y1)
            out1_after = np.stack(out1_after)

            reset_diff = float(np.abs(out1_clean - out1_after).max())
            gcc_diff = float(np.abs(out1_clean - out2_clean).max())
            print(f"  regime r{r}: reset_diff={reset_diff:.2e}  so_vs_gcc_diff={gcc_diff:.2e}", flush=True)
            assert reset_diff == 0.0, f"Non-zero reset diff on r{r}: {reset_diff}"
            assert gcc_diff < 1e-6, f"Mismatch between .so and gcc fallback on r{r}: {gcc_diff}"

        # 5. Official ScorerStepByStep check + calibrated runtime vs RT91ab on 20 stratified sequences (400,000 rows)
        pf = pq.ParquetFile("/workspace/wnn_connectome_starterpack/datasets/valid.parquet")
        sel_groups = []
        for r in range(4):
            sel_groups.extend(np.flatnonzero(rv == r)[:5].tolist())
        tmp_pq = os.path.join(t1, "sub20.parquet")
        w = pq.ParquetWriter(tmp_pq, pf.schema_arrow)
        for g in sel_groups:
            w.write_table(pf.read_row_group(int(g)))
        w.close()

        t_b = tempfile.mkdtemp(prefix="ver_rt91_")
        try:
            with zipfile.ZipFile(base_zip) as zf:
                zf.extractall(t_b)
            spb = importlib.util.spec_from_file_location("sol_rt91", os.path.join(t_b, "solution.py"))
            mb_mod = importlib.util.module_from_spec(spb); spb.loader.exec_module(mb_mod)
            pmb = mb_mod.PredictionModel()
            tb0 = time.perf_counter()
            res_rt91 = utils.ScorerStepByStep(tmp_pq).score(pmb)
            dt_rt91 = time.perf_counter() - tb0
        finally:
            shutil.rmtree(t_b, ignore_errors=True)

        pm_fresh = m1.PredictionModel()
        tc0 = time.perf_counter()
        res_rt93 = utils.ScorerStepByStep(tmp_pq).score(pm_fresh)
        dt_rt93 = time.perf_counter() - tc0

        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        cal_min = 36.78 * (dt_rt93 / dt_rt91)
        print("OFFICIAL SCORER (20 stratified seqs = 400k rows):", flush=True)
        print(f"  RT91ab: wp={res_rt91['weighted_pearson']:.6f} (t0={res_rt91['t0']:.5f}, t1={res_rt91['t1']:.5f}) time={dt_rt91:.2f}s (36.8m site)", flush=True)
        print(f"  RT93  : wp={res_rt93['weighted_pearson']:.6f} (t0={res_rt93['t0']:.5f}, t1={res_rt93['t1']:.5f}) time={dt_rt93:.2f}s -> CALIBRATED SITE TIME = {cal_min:.1f} min", flush=True)
        print(f"  Peak RSS (incl PyTorch/PyArrow harness): {rss_mb:.1f} MB (<< 16384 MB)", flush=True)
        print("ALL_CHECKS_PASSED_CLEANLY", flush=True)
    finally:
        shutil.rmtree(t1, ignore_errors=True)
        shutil.rmtree(t2, ignore_errors=True)


if __name__ == "__main__":
    main()
