import importlib.util
import io
import os
import shutil
import subprocess
import sys
import zipfile
import numpy as np
import torch

sys.path.insert(0, "/workspace/cx")
from agy_exp.pack_wlob5 import pack_wlob5_any_model

RT190_ZIP = "/workspace/submission_RT190f_rt183_r3statereadout_fastk_int8.zip"
REPACK_V6 = "/workspace/cx/agy_exp/repack_fast_wlob5_v6.py"
PY = "/venv/main/bin/python"


def pack_spec_list(specs, is_b):
    pks = []
    for ck_path, w_val, w15_ovr in specs:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        cfg.pop("arch", None)
        mw = (0.0, 0.0, 0.0, float(w_val)) if is_b else (0.0, 0.0, float(w_val), 0.0)
        hdr, wf, wh = pack_wlob5_any_model(ck["sd"], cfg, mw_by_reg=mw, fp16_spatial=0)
        if w15_ovr is not None:
            reg_i = 3 if is_b else 2
            wf[4 + reg_i] = float(w15_ovr)
        pks.append((hdr, wf, wh))
    return pks


def recompute_refs(work_dir, z):
    so_path = f"/tmp/_raw_probe_{os.getpid()}.so"
    try:
        subprocess.run(
            ["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC",
             "-o", so_path, os.path.join(work_dir, "mgu16x.c"), os.path.join(work_dir, "wlob5_c.c"), "-lm"],
            check=True,
        )
        import ctypes as C
        spec = importlib.util.spec_from_file_location("raw_sol", os.path.join(work_dir, "solution.py"))
        sol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sol)
        lib = C.CDLL(so_path)
        sol._init_lib(lib)
        for tag in sol._active_tags(z):
            e = sol._SideEng(lib, z, tag)
            e.set_reg(sol._selftest_reg(e, tag))
            e.reset()
            z["ref_" + tag] = np.stack([e.step(x).copy() for x in z["ref_x"]]).astype(np.float32)
            if hasattr(lib, "mg_q8_reset"):
                lib.mg_q8_reset()
            if hasattr(lib, "wlob5_q8_reset"):
                lib.wlob5_q8_reset()
    finally:
        if os.path.exists(so_path):
            os.remove(so_path)


def build_probe(out_v6_zip, add_r2=False):
    work = f"/dev/shm/agy_day/tmp/raw_probe_{os.getpid()}_{int(add_r2)}"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    raw_zip = f"/dev/shm/agy_day/tmp/raw_probe_{int(add_r2)}.zip"
    try:
        with zipfile.ZipFile(RT190_ZIP) as zf:
            zf.extractall(work)
        z = dict(np.load(os.path.join(work, "weights.npz"), allow_pickle=False))

        # Swap b to 3 real r3 models
        for k in [k for k in list(z.keys()) if k.startswith(("b_wf", "b_wh"))]:
            z.pop(k, None)
        b_pks = pack_spec_list([
            ("/dev/shm/agy_v5/prod_runs/PROD_SPC6_hz_r3_soup3.pt", 0.35, None),
            ("/dev/shm/agy_v5/prod_runs/PROD_G2_GLA_r3_soup3.pt", 0.45, None),
            ("/dev/shm/agy_v5/prod_runs/PROD_SPC6_hz_r3_soup3.pt", 0.20, None),
        ], is_b=True)
        z["b_wdims"] = np.stack([p[0] for p in b_pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(b_pks):
            z[f"b_wf{i}"] = wf
            z[f"b_wh{i}"] = wh

        if add_r2:
            # Make r2 2 models: scale existing a_wf3[2] -> 0.60, append PROD_C4u_r2_soup3 -> 0.40
            wf3 = z["a_wf3"].copy()
            wf3[2] = 0.60
            z["a_wf3"] = wf3
            a_pks = pack_spec_list([
                ("/dev/shm/agy_v5/prod_runs/PROD_C4u_r2_soup3.pt", 0.40, 0.15),
            ], is_b=False)
            idx_new = len(z["a_wdims"])
            z["a_wdims"] = np.concatenate([z["a_wdims"], np.stack([p[0] for p in a_pks]).astype(np.int32)], axis=0)
            z[f"a_wf{idx_new}"] = a_pks[0][1]
            z[f"a_wh{idx_new}"] = a_pks[0][2]

        recompute_refs(work, z)
        np.savez_compressed(os.path.join(work, "weights.npz"), **z)
        with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zout.write(os.path.join(work, fn), arcname=fn)
        subprocess.run([PY, "-u", REPACK_V6, "--in_zip", raw_zip, "--out_zip", out_v6_zip], check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.exists(raw_zip):
            os.remove(raw_zip)


if __name__ == "__main__":
    build_probe("/dev/shm/agy_day/sub/probe_1213_v6.zip", add_r2=False)
    build_probe("/dev/shm/agy_day/sub/probe_1223_v6.zip", add_r2=True)
