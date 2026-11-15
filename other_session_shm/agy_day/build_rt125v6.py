"""Build RT125v6: two-route r3 dynamic routing over four 3-seed soup r3 nets."""
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import ctypes
import importlib.util
import numpy as np
import torch

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, "/workspace/cx")
sys.path.insert(0, "/dev/shm/agy_day")
os.chdir("/workspace/cx")

from agy_exp.pack_wlob5 import pack_wlob5_any_model
from agy_exp import repack_fast_wlob5_v6 as rf
import build_gen7_subs as b7
import study_dynamic_readout as sdr

PY = "/venv/main/bin/python"
REPACK_V6 = "/workspace/cx/agy_exp/repack_fast_wlob5_v6.py"
BASE_ZIP = b7.BASE_ZIP
RT122_ZIP = "/workspace/submission_RT122v6_ct7xf_k1000_r13pair_soup3_fastkv6_int8.zip"
PROD_DIR = Path("/dev/shm/agy_v5/prod_runs")
TR_PAIR_ZIP = Path("/dev/shm/agy_day/tmp/tr_pair_v6.zip")
STAGE_125 = Path("/dev/shm/agy_day/tmp/stage_125")
OUT_ZIP = Path("/workspace/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip")
MAX_ZIP_BYTES = 15 * 1024 * 1024

TR_SPECS = [
    ("PROD_SPC6_hz_r3_soup3.pt", 3, 0.45, (0.35, 0.0, 0.18, 0.68)),
    ("PROD_SPG6_hz_r3_soup3.pt", 3, 0.55, (0.32, 0.0, 0.18, 0.72)),
]


def build_tr_pair():
    print(f"\n=== Step 1a: Build {TR_PAIR_ZIP} ===", flush=True)
    work = Path(f"/dev/shm/agy_day/tmp/raw_trpair_{os.getpid()}")
    raw_zip = Path("/dev/shm/agy_day/tmp/raw_trpair.zip")
    shutil.rmtree(work, ignore_errors=True)
    if raw_zip.exists():
        raw_zip.unlink()
    work.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(BASE_ZIP, "r") as zf:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zf.extract(fn, work)
        z = dict(np.load(work / "weights.npz", allow_pickle=False))
        for k in [k for k in list(z.keys()) if k.startswith(("b_wf", "b_wh", "pr_"))]:
            z.pop(k, None)

        b_pks = []
        for ck_name, reg_i, w_val, w15_exp in TR_SPECS:
            ck_path = PROD_DIR / ck_name
            assert ck_path.exists(), f"Missing checkpoint: {ck_path}"
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            dscale_diff = float(np.max(np.abs(ck["dscale"].astype(np.float32) - z["b_wdscale"])))
            assert dscale_diff == 0.0, f"{ck_name} dscale mismatch: {dscale_diff}"
            cfg = dict(ck["cfg"])
            cfg.pop("arch", None)
            mw = [0.0, 0.0, 0.0, 0.0]
            mw[reg_i] = float(w_val)
            hdr, wf, wh = pack_wlob5_any_model(
                ck["sd"], cfg, mw_by_reg=tuple(mw), fp16_spatial=0, w15_override=w15_exp
            )
            assert np.allclose(wf[:4], mw, atol=1e-7), f"{ck_name} mw={wf[:4]}"
            assert np.allclose(wf[4:8], w15_exp, atol=1e-7), f"{ck_name} w15={wf[4:8]}"
            print(f"Packed {ck_name}: mw={wf[:4].tolist()} w15={wf[4:8].tolist()} dscale_diff={dscale_diff}", flush=True)
            b_pks.append((hdr, wf, wh))

        z["b_wdims"] = np.stack([p[0] for p in b_pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(b_pks):
            z[f"b_wf{i}"] = wf
            z[f"b_wh{i}"] = wh

        b7.recompute_refs(work, z)
        np.savez_compressed(work / "weights.npz", **z)
        with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zout.write(work / fn, arcname=fn)
        subprocess.run([PY, "-u", REPACK_V6, "--in_zip", str(raw_zip), "--out_zip", str(TR_PAIR_ZIP)], check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if raw_zip.exists():
            raw_zip.unlink()
    assert TR_PAIR_ZIP.exists(), "Failed to build tr_pair_v6.zip"
    print(f"Built {TR_PAIR_ZIP} ({TR_PAIR_ZIP.stat().st_size:,} B)", flush=True)


def fit_all_rule():
    print("\n=== Step 1b: Fit all-data balanced C=0.02 pr rule ===", flush=True)
    Z, fit_r3, hold_r3, v1_r3, v2_r3, _, _, _, _ = sdr.get_r3_splits_and_feats()
    assert len(fit_r3) + len(hold_r3) == 4557
    assert len(v1_r3) + len(v2_r3) == 697
    Z_all = {
        "ns_union": Z["ns_union"],
        "f_fit": np.concatenate([Z["f_fit"], Z["f_hold"]], axis=0),
        "f_v1": np.concatenate([Z["f_v1"], Z["f_v2"]], axis=0),
    }
    pr_n = [99, 400, 1000, 3000]
    rule_all, cv_stats = sdr.fit_pr_rule(
        Z_all, pr_n, C=0.02, mode="balanced", n_fit_all=4557, n_v_all=697
    )
    ns_u = list(Z["ns_union"])
    sel_h = sdr.compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule_all, thr=0.5, temp=0.0)
    sel_v = sdr.compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule_all, thr=0.5, temp=0.0)
    print(f"rule_all CV (n=4557 vs 697): {cv_stats}", flush=True)
    print(f"rule_all b: {np.round(rule_all['b'], 6).tolist()}", flush=True)
    for t in pr_n:
        print(
            f"  t={t:4d}: hold_r3 sel=1 {np.mean(sel_h[:, t] > 0.5):.4f} | V2_r3 sel=1 {np.mean(sel_v[:, t] > 0.5):.4f}",
            flush=True,
        )
    return rule_all


def recompute_ref_b(stage_dir: Path, z: dict, so_tmp: Path):
    shutil.copy2(stage_dir / "mgu16x_avx2.so", so_tmp)
    spec = importlib.util.spec_from_file_location("rt125_stage_sol", str(stage_dir / "solution.py"))
    sol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sol)
    lib = ctypes.CDLL(str(so_tmp))
    sol._init_lib(lib)
    if hasattr(lib, "mg_q8_reset"):
        lib.mg_q8_reset()
    if hasattr(lib, "wlob5_q8_reset"):
        lib.wlob5_q8_reset()
    eb = sol._SideEng(lib, z, "b")
    eb.set_reg(3)
    eb.reset()
    z["ref_b"] = np.stack([eb.step(x).copy() for x in z["ref_x"]]).astype(np.float32)
    diff_a = None
    ea = sol._SideEng(lib, z, "a")
    ea.set_reg(sol._selftest_reg(ea, "a"))
    ea.reset()
    ref_a_chk = np.stack([ea.step(x).copy() for x in z["ref_x"]]).astype(np.float32)
    diff_a = float(np.max(np.abs(ref_a_chk - z["ref_a"])))
    assert diff_a == 0.0, f"ref_a changed unexpectedly: {diff_a}"
    if hasattr(lib, "mg_q8_reset"):
        lib.mg_q8_reset()
    if hasattr(lib, "wlob5_q8_reset"):
        lib.wlob5_q8_reset()
    print(f"Recomputed ref_b (shape={z['ref_b'].shape}), ref_a diff={diff_a:.1e}", flush=True)


def build_rt125v6(rule_all: dict):
    print(f"\n=== Step 1c: Splice into {STAGE_125} & audit ===", flush=True)
    shutil.rmtree(STAGE_125, ignore_errors=True)
    STAGE_125.mkdir(parents=True, exist_ok=True)
    so_tmp = Path(f"/tmp/_rt125_so_{os.getpid()}.so")
    pm_dir = Path(f"/tmp/_pm_rt125_{os.getpid()}")

    try:
        with zipfile.ZipFile(RT122_ZIP, "r") as zf:
            assert set(zf.namelist()) == {"solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c", "mgu16x_avx2.so"}
            zf.extractall(STAGE_125)
        z = dict(np.load(STAGE_125 / "weights.npz", allow_pickle=False))
        with zipfile.ZipFile(TR_PAIR_ZIP, "r") as ztrf:
            with ztrf.open("weights.npz") as f:
                ztr = dict(np.load(f, allow_pickle=False))

        assert not any(k.startswith("pr_") for k in z), "RT122v6 unexpectedly had pr_* keys"
        assert np.array_equal(z["b_wdscale"], ztr["b_wdscale"])
        assert int(z["b_wumvar"]) == int(ztr["b_wumvar"]) == 3
        assert np.array_equal(z["b_mix"], ztr["b_mix"])
        assert z["b_wdims"].shape == (2, 16) and ztr["b_wdims"].shape == (2, 16)
        assert abs(float(z["b_wf0"][3]) - 0.65) < 1e-6 and abs(float(z["b_wf1"][3]) - 0.35) < 1e-6
        assert abs(float(z["b_wf0"][7]) - 0.40) < 1e-6 and abs(float(z["b_wf1"][7]) - 0.40) < 1e-6
        assert abs(float(ztr["b_wf0"][3]) - 0.45) < 1e-6 and abs(float(ztr["b_wf1"][3]) - 0.55) < 1e-6
        assert abs(float(ztr["b_wf0"][7]) - 0.68) < 1e-6 and abs(float(ztr["b_wf1"][7]) - 0.72) < 1e-6

        z["b_wdims"] = np.concatenate([z["b_wdims"], ztr["b_wdims"]], axis=0).astype(np.int32)
        z["b_wf2"] = ztr["b_wf0"].copy()
        z["b_wf2"][3] = np.float32(1e-6)
        z["b_wf3"] = ztr["b_wf1"].copy()
        z["b_wf3"][3] = np.float32(1e-6)
        for s in ("n", "q8", "sc"):
            z[f"b_wh2_{s}"] = ztr[f"b_wh0_{s}"]
            z[f"b_wh3_{s}"] = ztr[f"b_wh1_{s}"]

        z["pr_n"] = np.array(rule_all["n"], dtype=np.int32)
        z["pr_mu"] = np.asarray(rule_all["mu"], dtype=np.float64)
        z["pr_sd"] = np.asarray(rule_all["sd"], dtype=np.float64)
        z["pr_w"] = np.asarray(rule_all["w"], dtype=np.float64)
        z["pr_b"] = np.asarray(rule_all["b"], dtype=np.float64)
        z["pr_ro"] = np.array([[0.40, 0.40], [0.40, 0.40], [0.68, 0.68], [0.72, 0.72]], dtype=np.float64)
        z["pr_mw"] = np.array([[0.0, 0.0, 0.45, 0.55], [0.65, 0.35, 0.0, 0.0]], dtype=np.float64)
        z["pr_nk"] = np.array([4], dtype=np.int32)
        z["pr_eps"] = np.array([1e-6], dtype=np.float64)
        z["pr_thr"] = np.array([0.5], dtype=np.float64)

        recompute_ref_b(STAGE_125, z, so_tmp)
        np.savez_compressed(STAGE_125 / "weights.npz", **z)

        audit_py = STAGE_125 / "_audit.py"
        audit_py.write_text(rf._AUDIT_SUBPROC)

        print("--- Audit selftest (native VNNI) ---", flush=True)
        rf.run_subproc([PY, str(audit_py), str(STAGE_125), "selftest"], env_extra={"OVERRIDE_SO": str(so_tmp)})
        print("--- Audit selftest (WLOB_NO_VNNI=1 AVX2) ---", flush=True)
        rf.run_subproc(
            [PY, str(audit_py), str(STAGE_125), "selftest"],
            env_extra={"WLOB_NO_VNNI": "1", "OVERRIDE_SO": str(so_tmp)},
        )

        pm_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c", "mgu16x_avx2.so"):
            shutil.copy2(STAGE_125 / fn, pm_dir / fn)
        print("--- Audit pm_e2e (with .so) ---", flush=True)
        rf.run_subproc([PY, str(audit_py), str(pm_dir), "pm_e2e"])
        (pm_dir / "mgu16x_avx2.so").unlink()
        print("--- Audit pm_e2e (gcc fallback without .so) ---", flush=True)
        rf.run_subproc([PY, str(audit_py), str(pm_dir), "pm_e2e"])

        audit_py.unlink()

        out_tmp = OUT_ZIP.with_suffix(".zip.tmp")
        with zipfile.ZipFile(out_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c", "mgu16x_avx2.so"):
                zout.write(STAGE_125 / fn, arcname=fn)
        os.replace(out_tmp, OUT_ZIP)
    finally:
        if so_tmp.exists():
            so_tmp.unlink()
        shutil.rmtree(pm_dir, ignore_errors=True)

    sz = OUT_ZIP.stat().st_size
    assert sz < MAX_ZIP_BYTES, f"Zip too large: {sz} >= {MAX_ZIP_BYTES}"
    md5 = hashlib.md5(OUT_ZIP.read_bytes()).hexdigest()
    free_mb = b7.check_root_free_mb(500)
    print(f"\nBUILT {OUT_ZIP}", flush=True)
    print(f"size={sz:,} B ({sz / (1024*1024):.3f} MiB) < {MAX_ZIP_BYTES:,} B", flush=True)
    print(f"md5={md5} | root_free={free_mb:.1f} MB", flush=True)


def main():
    free_mb = b7.check_root_free_mb(500)
    print(f"Initial root_free={free_mb:.1f} MB", flush=True)
    build_tr_pair()
    rule_all = fit_all_rule()
    build_rt125v6(rule_all)


if __name__ == "__main__":
    main()
