"""Gate 3 verifier for Gen-7 fastkv6_int8 zips:
- Inspects weights.npz (zero pr_*, exact w15=[0.35, 0.00, 0.15, 0.40])
- Runs N=3500 step-by-step PredictionModel checks across r0..r3 + hold_r3 + mid-seq seq_ix switch
- Verifies Native VNNI vs gcc fallback (max_diff == 0.0) and vs forced AVX2 WLOB_NO_VNNI=1 (< 2e-3)
- Runs eval_pkg_v2.py --np 10 on all 937 V2 sequences (staging weights.npz in /dev/shm with /tmp symlink)
- Cleans staging immediately per zip and enforces df -m / >= 500 MB.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np

PY = "/venv/main/bin/python"
EVAL_V2 = "/workspace/cx/agy_exp/eval_pkg_v2.py"
W15_EXPECTED = np.array([0.35, 0.00, 0.15, 0.40], dtype=np.float32)

PACKAGES = [
    ("RT121v6", "/workspace/submission_RT121v6_rt174_r3ct7xf_k1000_soup_fastkv6_int8.zip"),
    ("RT122v6", "/workspace/submission_RT122v6_ct7xf_k1000_r13pair_soup3_fastkv6_int8.zip"),
    ("RT123v6", "/workspace/submission_RT123v6_ct7xf_k1000_r3triad_soup3_fastkv6_int8.zip"),
    ("RT124v6", "/workspace/submission_RT124v6_fast_ct7xf_k1000_r3rg_soup3_fastkv6_int8.zip"),
]

CHILD_WORKER = r'''
import importlib.util, os, sys
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
sys.path.insert(0, "/workspace/cx")
os.chdir("/workspace/cx")
from common import load, splits, D

UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)

class DP:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")
    def __init__(self, a, b, c, d):
        self.seq_ix = a
        self.step_in_seq = b
        self.need_prediction = c
        self.state = d

pkg_dir = sys.argv[1]
out_npy = sys.argv[2]
N = int(sys.argv[3])

spec = importlib.util.spec_from_file_location("sol_g3", os.path.join(pkg_dir, "solution.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
pm = mod.PredictionModel()
assert pm._pr is None, "Forbidden _pr active"

TX, _ = load("train")
VX, _ = load("valid")
sp = splits()
v2 = np.sort(sp["v2"])
hold = np.sort(sp["hold"])
rv = np.argmin(np.abs(np.load(D + "valid_unit.npy")[:, None] - UNITS[None]), 1)
rt = np.argmin(np.abs(np.load(D + "train_unit.npy")[:, None] - UNITS[None]), 1)

seqs = []
for r in range(4):
    i = int(v2[rv[v2] == r][0])
    seqs.append((f"v2_r{r}", VX[i]))
hr3 = int(hold[rt[hold] == 3][0])
seqs.append(("hold_r3", TX[hr3]))

preds = {}
for sid, (lbl, x) in enumerate(seqs):
    out = []
    for t in range(N):
        y = pm.predict(DP(sid + 1000, t, t >= 99, x[t]))
        if t < 99:
            assert y is None
        else:
            assert y is not None and y.shape == (2,) and y.dtype == np.float32
            assert np.isfinite(y).all() and (-2.0 <= y).all() and (y <= 2.0).all(), f"Out of range {lbl} t={t}: {y}"
            out.append(y.copy())
    preds[lbl] = np.asarray(out, dtype=np.float32)

# Mid-sequence switch test: partially run r0 seq to t=777, then switch seq_ix cleanly to hold_r3 and check exact match vs fresh
x_r0 = seqs[0][1]
x_r3 = seqs[4][1]
for t in range(778):
    _ = pm.predict(DP(9001, t, t >= 99, x_r0[t]))
sw_out = []
for t in range(1500):
    y = pm.predict(DP(9002, t, t >= 99, x_r3[t]))
    if t >= 99:
        sw_out.append(y.copy())
sw_arr = np.asarray(sw_out, dtype=np.float32)
sw_diff = float(np.abs(sw_arr - preds["hold_r3"][:len(sw_arr)]).max())
assert sw_diff == 0.0, f"Mid-sequence switch state leak! max_diff={sw_diff}"
preds["sw_diff"] = np.array([sw_diff], dtype=np.float32)
np.savez(out_npy, **preds)
print(f"CHILD_OK env_no_vnni={os.environ.get('WLOB_NO_VNNI', '0')} pkg={pkg_dir} sw_diff={sw_diff}", flush=True)
'''


def check_root_free_mb(min_mb=500):
    st = os.statvfs("/")
    free_mb = (st.f_bavail * st.f_frsize) / (1024 * 1024)
    assert free_mb >= min_mb, f"Root free space too low: {free_mb:.1f} MB < {min_mb} MB"
    return free_mb


def cleanup_temp(dirs, files):
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
    for f in files:
        if os.path.exists(f):
            os.remove(f)
    for p in glob.glob("/tmp/wlob5_*"):
        shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)


def stage_pkg(zip_path: str, tmp_dir: Path, shm_dir: Path, include_so: bool):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shm_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for fn in zf.namelist():
            if fn == "weights.npz":
                zf.extract(fn, shm_dir)
            elif fn == "mgu16x_avx2.so" and not include_so:
                continue
            else:
                zf.extract(fn, tmp_dir)
    link_p = tmp_dir / "weights.npz"
    if os.path.lexists(link_p):
        link_p.unlink()
    os.symlink(shm_dir / "weights.npz", link_p)


def verify_one(stem: str, zip_path: str, run_v2: bool, n_steps: int):
    print(f"\n=== Gate 3 Verifying {stem}: {zip_path} (root free={check_root_free_mb():.1f} MB) ===", flush=True)
    assert os.path.exists(zip_path), f"Missing zip: {zip_path}"

    pid = os.getpid()
    tmp_vnni = Path(f"/tmp/agy_eval_pkgs/{stem}")
    shm_pkg = Path(f"/dev/shm/agy_day/tmp/eval_pkgs/{stem}")
    tmp_gcc = Path(f"/tmp/agy_eval_gcc_{stem}_{pid}")
    worker_py = Path(f"/dev/shm/agy_day/tmp/_g3_worker_{pid}.py")
    p_vnni = Path(f"/dev/shm/agy_day/tmp/p_vnni_{stem}_{pid}.npz")
    p_gcc = Path(f"/dev/shm/agy_day/tmp/p_gcc_{stem}_{pid}.npz")
    p_avx2 = Path(f"/dev/shm/agy_day/tmp/p_avx2_{stem}_{pid}.npz")

    cleanup_temp([tmp_vnni, shm_pkg, tmp_gcc], [p_vnni, p_gcc, p_avx2])
    worker_py.parent.mkdir(parents=True, exist_ok=True)
    worker_py.write_text(CHILD_WORKER)

    try:
        stage_pkg(zip_path, tmp_vnni, shm_pkg, include_so=True)
        stage_pkg(zip_path, tmp_gcc, shm_pkg, include_so=False)

        z = np.load(shm_pkg / "weights.npz", allow_pickle=False)
        pr_keys = [k for k in z.files if k.startswith("pr_")]
        assert not pr_keys, f"{stem} has pr_* keys: {pr_keys}"
        for tag in ("a", "b"):
            for i in range(z[f"{tag}_wdims"].shape[0]):
                wf = z[f"{tag}_wf{i}"]
                for r in range(4):
                    if abs(float(wf[r])) > 1e-8:
                        assert abs(float(wf[4 + r]) - float(W15_EXPECTED[r])) < 1e-6, (
                            f"{stem} {tag}_wf{i} reg={r} mw={wf[r]} w15={wf[4+r]}"
                        )
        z.close()

        env_base = os.environ.copy()
        env_base.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})

        subprocess.run([PY, "-u", str(worker_py), str(tmp_vnni), str(p_vnni), str(n_steps)], env=env_base, check=True)
        subprocess.run([PY, "-u", str(worker_py), str(tmp_gcc), str(p_gcc), str(n_steps)], env=env_base, check=True)

        env_avx2 = dict(env_base)
        env_avx2["WLOB_NO_VNNI"] = "1"
        subprocess.run([PY, "-u", str(worker_py), str(tmp_vnni), str(p_avx2), str(n_steps)], env=env_avx2, check=True)

        dv = np.load(p_vnni)
        dg = np.load(p_gcc)
        da = np.load(p_avx2)
        for k in ("v2_r0", "v2_r1", "v2_r2", "v2_r3", "hold_r3"):
            diff_gcc = float(np.abs(dv[k] - dg[k]).max())
            diff_avx2 = float(np.abs(dv[k] - da[k]).max())
            print(f"  [{stem}] {k:8s} N={n_steps} | VNNI_vs_gcc={diff_gcc:.6e} | VNNI_vs_AVX2={diff_avx2:.6e} | min={dv[k].min():.4f} max={dv[k].max():.4f}", flush=True)
            assert diff_gcc == 0.0, f"{stem} {k} VNNI vs gcc mismatch: {diff_gcc}"
            assert diff_avx2 < 2e-3, f"{stem} {k} VNNI vs AVX2 mismatch: {diff_avx2}"

        if run_v2:
            subprocess.run([PY, "-u", EVAL_V2, "--np", "10", f"{stem}={tmp_vnni}"], env=env_base, check=True)
    finally:
        cleanup_temp([tmp_vnni, shm_pkg, tmp_gcc], [p_vnni, p_gcc, p_avx2, worker_py])
        free_mb = check_root_free_mb()
        print(f"CLEANED {stem} (root free={free_mb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=3500)
    ap.add_argument("--skip_v2", action="store_true")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for stem, zp in PACKAGES:
        if only is not None and stem not in only:
            continue
        verify_one(stem, zp, run_v2=not args.skip_v2, n_steps=args.n)


if __name__ == "__main__":
    main()
