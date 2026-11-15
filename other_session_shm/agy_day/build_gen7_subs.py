"""Build and repack the 3 Gen-7 fastkv6_int8 submissions sequentially into /workspace/."""
import argparse
import ctypes as C
import hashlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/workspace/cx")
from agy_exp.pack_wlob5 import pack_wlob5_any_model

BASE_ZIP = "/workspace/submission_RT174f_ct46f_regspec_r13pair_mgct4_r0gateU85_fastk_int8.zip"
REPACK_V6 = "/workspace/cx/agy_exp/repack_fast_wlob5_v6.py"
PY = "/venv/main/bin/python"
PROD_DIR = Path("/dev/shm/agy_day/prod7")
W15_OVERRIDE = np.array([0.35, 0.00, 0.15, 0.40], dtype=np.float32)
MAX_ZIP_BYTES = 15728640

PORTFOLIOS = [
    (
        "RT121v6",
        "/workspace/submission_RT121v6_rt174_r3ct7xf_k1000_soup_fastkv6_int8.zip",
        None,
        [
            ("PROD7_RG6_r3_soup3_early.pt", 3, 0.65),
            ("PROD7_GLA4_r3_soup2_early.pt", 3, 0.35),
        ],
    ),
    (
        "RT122v6",
        "/workspace/submission_RT122v6_ct7xf_k1000_r13pair_soup3_fastkv6_int8.zip",
        [
            ("PROD7_C6_r0_soup3.pt", 0, 1.00),
            ("PROD7_MC4_r1_soup3.pt", 1, 0.50),
            ("PROD7_C4_r1_soup3.pt", 1, 0.50),
            ("PROD7_MC6_r2_soup3.pt", 2, 1.00),
        ],
        [
            ("PROD7_RG6_r3_soup3.pt", 3, 0.65),
            ("PROD7_GLA6_r3_soup3.pt", 3, 0.35),
        ],
    ),
    (
        "RT123v6",
        "/workspace/submission_RT123v6_ct7xf_k1000_r3triad_soup3_fastkv6_int8.zip",
        [
            ("PROD7_C6_r0_soup3.pt", 0, 1.00),
            ("PROD7_MC4_r1_soup3.pt", 1, 1.00),
            ("PROD7_MC6_r2_soup3.pt", 2, 1.00),
        ],
        [
            ("PROD7_RG6_r3_soup3.pt", 3, 0.50),
            ("PROD7_GLA4_r3_soup3.pt", 3, 0.30),
            ("PROD7_RGM6_r3_soup3.pt", 3, 0.20),
        ],
    ),
    (
        "RT124v6",
        "/workspace/submission_RT124v6_fast_ct7xf_k1000_r3rg_soup3_fastkv6_int8.zip",
        [
            ("PROD7_C6_r0_soup3.pt", 0, 1.00),
            ("PROD7_MC4_r1_soup3.pt", 1, 0.50),
            ("PROD7_C4_r1_soup3.pt", 1, 0.50),
            ("PROD7_MC6_r2_soup3.pt", 2, 1.00),
        ],
        [
            ("PROD7_RG6_r3_soup3.pt", 3, 1.00),
        ],
    ),
]


def check_root_free_mb(min_mb=500):
    st = os.statvfs("/")
    free_mb = (st.f_bavail * st.f_frsize) / (1024 * 1024)
    assert free_mb >= min_mb, f"Root free space too low: {free_mb:.1f} MB < {min_mb} MB"
    return free_mb


def pack_models(specs, wdscale_ref):
    pks = []
    for ck_name, reg_i, w_val in specs:
        ck_path = PROD_DIR / ck_name
        assert ck_path.exists(), f"Missing checkpoint: {ck_path}"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        dscale_diff = float(np.max(np.abs(ck["dscale"].astype(np.float32) - wdscale_ref)))
        assert dscale_diff == 0.0, f"{ck_name} dscale mismatch vs RT174f: {dscale_diff}"
        cfg = dict(ck["cfg"])
        cfg.pop("arch", None)
        mw = [0.0, 0.0, 0.0, 0.0]
        mw[reg_i] = float(w_val)
        hdr, wf, wh = pack_wlob5_any_model(
            ck["sd"], cfg, mw_by_reg=tuple(mw), fp16_spatial=0, w15_override=W15_OVERRIDE
        )
        assert np.allclose(wf[:4], mw, atol=1e-7), f"{ck_name} mw mismatch: {wf[:4]} vs {mw}"
        assert np.allclose(wf[4:8], W15_OVERRIDE, atol=1e-7), f"{ck_name} w15 mismatch: {wf[4:8]}"
        pks.append((hdr, wf, wh))
    return pks


def recompute_refs(work_dir: Path, z: dict):
    so_path = f"/tmp/_raw_gen7_{os.getpid()}.so"
    try:
        subprocess.run(
            [
                "gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC",
                "-o", so_path, str(work_dir / "mgu16x.c"), str(work_dir / "wlob5_c.c"), "-lm",
            ],
            check=True,
        )
        mod_name = f"raw_gen7_sol_{os.getpid()}"
        spec = importlib.util.spec_from_file_location(mod_name, str(work_dir / "solution.py"))
        sol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sol)
        lib = C.CDLL(so_path)
        sol._init_lib(lib)
        for tag in sol._active_tags(z):
            e = sol._SideEng(lib, z, tag)
            e.set_reg(sol._selftest_reg(e, tag))
            e.reset()
            z["ref_" + tag] = np.stack([e.step(x).copy() for x in z["ref_x"]]).astype(np.float32)
            assert np.isfinite(z["ref_" + tag]).all(), f"Non-finite ref_{tag}"
            if hasattr(lib, "mg_q8_reset"):
                lib.mg_q8_reset()
            if hasattr(lib, "wlob5_q8_reset"):
                lib.wlob5_q8_reset()
    finally:
        if os.path.exists(so_path):
            os.remove(so_path)


def verify_final_zip(out_zip: str):
    p = Path(out_zip)
    sz = p.stat().st_size
    assert sz < MAX_ZIP_BYTES, f"{out_zip} size {sz} >= {MAX_ZIP_BYTES}"
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    with zipfile.ZipFile(p, "r") as zf:
        names = sorted(zf.namelist())
        with zf.open("weights.npz") as f:
            zf_w = np.load(io.BytesIO(f.read()), allow_pickle=False)
            pr_keys = [k for k in zf_w.files if k.startswith("pr_")]
            assert not pr_keys, f"{out_zip} contains forbidden pr_* keys: {pr_keys}"
            a_wdims = zf_w["a_wdims"].shape
            b_wdims = zf_w["b_wdims"].shape
            for tag in ("a", "b"):
                for i in range(zf_w[f"{tag}_wdims"].shape[0]):
                    wf = zf_w[f"{tag}_wf{i}"]
                    for r in range(4):
                        if abs(float(wf[r])) > 1e-8:
                            assert abs(float(wf[4 + r]) - float(W15_OVERRIDE[r])) < 1e-6, (
                                f"{out_zip} {tag}_wf{i} reg={r} mw={wf[r]} w15={wf[4+r]}"
                            )
    free_mb = check_root_free_mb()
    print(f"FINAL_ZIP_OK {p.name} bytes={sz} ({sz/1048576:.2f} MiB) md5={md5} a={a_wdims} b={b_wdims} files={names} root_free_mb={free_mb:.1f}", flush=True)


def build_one(stem, out_zip, a_specs, b_specs):
    free_mb = check_root_free_mb()
    print(f"\n=== Building {stem} -> {out_zip} (root free={free_mb:.1f} MB) ===", flush=True)
    work = Path(f"/dev/shm/agy_day/tmp/raw_{stem}_{os.getpid()}")
    raw_zip = Path(f"/dev/shm/agy_day/tmp/raw_{stem}_{os.getpid()}.zip")
    shutil.rmtree(work, ignore_errors=True)
    if raw_zip.exists():
        raw_zip.unlink()
    work.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(BASE_ZIP, "r") as zf:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zf.extract(fn, work)
        z = dict(np.load(work / "weights.npz", allow_pickle=False))
        drop_prefixes = ("b_wf", "b_wh", "pr_") if a_specs is None else ("a_wf", "a_wh", "b_wf", "b_wh", "pr_")
        for k in [k for k in list(z.keys()) if k.startswith(drop_prefixes)]:
            z.pop(k, None)
        assert not any(k.startswith("pr_") for k in z)

        if a_specs is not None:
            a_pks = pack_models(a_specs, z["a_wdscale"])
            z["a_wdims"] = np.stack([p[0] for p in a_pks]).astype(np.int32)
            for i, (_, wf, wh) in enumerate(a_pks):
                z[f"a_wf{i}"] = wf
                z[f"a_wh{i}"] = wh
        b_pks = pack_models(b_specs, z["b_wdscale"])
        z["b_wdims"] = np.stack([p[0] for p in b_pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(b_pks):
            z[f"b_wf{i}"] = wf
            z[f"b_wh{i}"] = wh

        recompute_refs(work, z)
        np.savez_compressed(work / "weights.npz", **z)
        with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for fn in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zout.write(work / fn, arcname=fn)
        subprocess.run([PY, "-u", REPACK_V6, "--in_zip", str(raw_zip), "--out_zip", out_zip], check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if raw_zip.exists():
            raw_zip.unlink()
    verify_final_zip(out_zip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated stems to build (e.g. RT122v6)")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for stem, out_zip, a_specs, b_specs in PORTFOLIOS:
        if only is not None and stem not in only:
            continue
        for ck_name, _, _ in (a_specs or []) + b_specs:
            p = PROD_DIR / ck_name
            assert p.exists(), f"Missing required checkpoint upfront: {p}"
        build_one(stem, out_zip, a_specs, b_specs)


if __name__ == "__main__":
    main()
