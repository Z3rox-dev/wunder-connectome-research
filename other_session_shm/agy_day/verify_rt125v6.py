"""Gate 2 & Gate 3 Local Verification for RT125v6."""
import ctypes
import glob
import hashlib
import importlib.util
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, "/workspace/cx")
sys.path.insert(0, "/dev/shm/agy_day")
os.chdir("/workspace/cx")

from common import splits, D
import study_dynamic_readout as sdr

PY = "/venv/main/bin/python"
HJ = "/workspace/cx/agy_exp/fx_hj.py"
EVAL_PKG_V2 = "/workspace/cx/agy_exp/eval_pkg_v2.py"
RT125_ZIP = Path("/workspace/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip")
RT122_ZIP = Path("/workspace/submission_RT122v6_ct7xf_k1000_r13pair_soup3_fastkv6_int8.zip")
TR_PAIR_ZIP = Path("/dev/shm/agy_day/tmp/tr_pair_v6.zip")
MAX_ZIP_BYTES = 15 * 1024 * 1024
UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)


class _DP:
    __slots__ = ("seq_ix", "step_in_seq", "state", "need_prediction")

    def __init__(self, s, k, x, np_):
        self.seq_ix = s
        self.step_in_seq = k
        self.state = x
        self.need_prediction = np_


def check_root_free_mb(min_mb=500):
    st = os.statvfs("/")
    free_mb = (st.f_bavail * st.f_frsize) / (1024.0 * 1024.0)
    assert free_mb >= min_mb, f"Root disk low: {free_mb:.1f} MB < {min_mb} MB"
    return free_mb


def load_pkg_module(pkg_dir: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(pkg_dir / "solution.py"))
    mod = importlib.util.module_from_spec(spec)
    old_cwd = os.getcwd()
    try:
        os.chdir(str(pkg_dir))
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old_cwd)
    return mod


def load_pm(pkg_dir: Path, mod_name: str):
    sol = load_pkg_module(pkg_dir, mod_name)
    old_cwd = os.getcwd()
    try:
        os.chdir(str(pkg_dir))
        pm = sol.PredictionModel()
    finally:
        os.chdir(old_cwd)
    return sol, pm


def run_seq(pm, x_f32: np.ndarray, seq_ix: int, n_steps: int, track_pr: bool = False):
    if track_pr and pm._pr is not None:
        pm._pr_log = []
        pm._pr_mw_log = []
    out = np.zeros((n_steps, 2), dtype=np.float32)
    for t in range(n_steps):
        y = pm.predict(_DP(seq_ix, t, x_f32[t], t >= 99))
        if t >= 99:
            out[t] = y
    reg = pm.eng.reg if pm.eng is not None else -1
    pr_log = list(pm._pr_log) if (track_pr and pm._pr_log is not None) else []
    pr_mw = list(pm._pr_mw_log) if (track_pr and pm._pr_mw_log is not None) else []
    return out, reg, pr_log, pr_mw


def gate2_pkg_and_solo(v125: Path, hold_r3: np.ndarray):
    print("\n=== Gate 2: Package metadata & solo b0..b3 check ===", flush=True)
    sz = RT125_ZIP.stat().st_size
    assert sz < MAX_ZIP_BYTES, f"Zip too large: {sz} >= {MAX_ZIP_BYTES}"
    md5 = hashlib.md5(RT125_ZIP.read_bytes()).hexdigest()
    with zipfile.ZipFile(RT125_ZIP, "r") as zf:
        names = set(zf.namelist())
        expected = {"solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c", "mgu16x_avx2.so"}
        assert names == expected, f"Bad namelist: {sorted(names)}"
    free_mb = check_root_free_mb(500)
    print(f"ZIP OK: {RT125_ZIP.name} size={sz:,} B ({sz/(1024*1024):.3f} MiB) md5={md5} root_free={free_mb:.1f} MB", flush=True)

    sol = load_pkg_module(v125, "vfy_solo_sol")
    z = dict(np.load(v125 / "weights.npz", allow_pickle=False))
    assert z["b_wdims"].shape == (4, 16)
    assert z["pr_ro"].tolist() == [[0.4, 0.4], [0.4, 0.4], [0.68, 0.68], [0.72, 0.72]]
    assert z["pr_mw"].tolist() == [[0.0, 0.0, 0.45, 0.55], [0.65, 0.35, 0.0, 0.0]]
    assert z["pr_n"].tolist() == [99, 400, 1000, 3000]
    assert int(z["pr_nk"][0]) == 4
    lib = ctypes.CDLL(str(v125 / "mgu16x_avx2.so"))
    sol._init_lib(lib)
    if hasattr(lib, "mg_q8_reset"):
        lib.mg_q8_reset()
    if hasattr(lib, "wlob5_q8_reset"):
        lib.wlob5_q8_reset()
    eb = sol._SideEng(lib, z, "b")
    TX = np.load(D + "train_x.npy", mmap_mode="r")
    seqs = [np.asarray(TX[int(s), :2000], dtype=np.float32) for s in hold_r3[:3]]
    saved_mw = [float(W[3]) for W in eb.wl.Wf]
    preds = []
    for i in range(4):
        for j, W in enumerate(eb.wl.Wf):
            W[3] = 1.0 if j == i else 0.0
        ps = []
        for x in seqs:
            eb.set_reg(3)
            eb.reset()
            ps.append(np.stack([eb.step(r).copy() for r in x]))
        arr = np.stack(ps)  # (3, 2000, 2)
        rms_all = float(np.sqrt(np.mean(arr ** 2)))
        rms_post = float(np.sqrt(np.mean(arr[:, 99:] ** 2)))
        assert np.isfinite(arr).all(), f"b{i} non-finite"
        assert 0.65 <= rms_all <= 1.05 and 0.65 <= rms_post <= 1.05, f"b{i} rms out of range: {rms_all}, {rms_post}"
        preds.append(arr[:, 99:].ravel())
        print(f"  solo b{i}: w15={float(eb.wl.Wf[i][7]):.2f} rms_0..2k={rms_all:.5f} rms_99..2k={rms_post:.5f}", flush=True)
    for W, w0 in zip(eb.wl.Wf, saved_mw):
        W[3] = w0
    for i in range(4):
        for j in range(i + 1, 4):
            c = float(np.corrcoef(preds[i], preds[j])[0, 1])
            assert c > 0.90, f"Low solo corr b{i}-b{j}: {c}"
            print(f"  solo corr(b{i}, b{j}) = {c:.5f}", flush=True)


def _parity_worker(pkg_dir_str: str, split_name: str, seq_ix: int, n_steps: int, env_extra: dict):
    out_npz = f"/dev/shm/agy_day/tmp/_par_out_{os.getpid()}.npz"
    cmd = f"""
import os, sys, numpy as np
sys.path.insert(0, {repr(pkg_dir_str)})
os.chdir({repr(pkg_dir_str)})
import solution as sol
D = '/workspace/cx/data/'
X = np.load(D + '{split_name}_x.npy', mmap_mode='r')
x = np.asarray(X[{seq_ix}, :{n_steps}], dtype=np.float32)
pm = sol.PredictionModel()
pm._pr_log = []
pm._pr_mw_log = []
class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'state', 'need_prediction')
    def __init__(self, s, k, x, n): self.seq_ix=s; self.step_in_seq=k; self.state=x; self.need_prediction=n
out = np.zeros(({n_steps}, 2), dtype=np.float32)
for t in range({n_steps}):
    y = pm.predict(DP({seq_ix}, t, x[t], t >= 99))
    if t >= 99: out[t] = y
np.savez({repr(out_npz)}, out=out, reg=np.array([pm.eng.reg]),
         pr_lg=np.array([r[2] for r in pm._pr_log], dtype=np.float64),
         pr_mw=np.array([r[3] for r in pm._pr_mw_log], dtype=np.float64))
"""
    env = os.environ.copy()
    env.update(env_extra)
    subprocess.run([PY, "-c", cmd], env=env, check=True)
    z = dict(np.load(out_npz, allow_pickle=False))
    os.remove(out_npz)
    return z


def _switch_worker(pkg_dir_str: str, h_ix: int, v3_ix: int, v0_ix: int, env_extra: dict):
    cmd = f"""
import os, sys, numpy as np
sys.path.insert(0, {repr(pkg_dir_str)})
os.chdir({repr(pkg_dir_str)})
import solution as sol
D = '/workspace/cx/data/'
TX = np.load(D + 'train_x.npy', mmap_mode='r')
VX = np.load(D + 'valid_x.npy', mmap_mode='r')
xh = np.asarray(TX[{h_ix}, :1500], dtype=np.float32)
xv3 = np.asarray(VX[{v3_ix}, :1500], dtype=np.float32)
xv0 = np.asarray(VX[{v0_ix}, :778], dtype=np.float32)
class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'state', 'need_prediction')
    def __init__(self, s, k, x, n): self.seq_ix=s; self.step_in_seq=k; self.state=x; self.need_prediction=n

def fresh(x, n, sid):
    pm = sol.PredictionModel()
    out = np.zeros((n, 2), dtype=np.float32)
    for t in range(n):
        y = pm.predict(DP(sid, t, x[t], t >= 99))
        if t >= 99: out[t] = y
    return out, pm.eng.reg

fh, rh = fresh(xh, 1500, 1001)
fv3, rv3 = fresh(xv3, 1500, 1002)
fv0, rv0 = fresh(xv0, 778, 1003)
assert rh == 3 and rv3 == 3 and rv0 == 0, (rh, rv3, rv0)

pm_sw = sol.PredictionModel()
pm_sw._pr_log = []
swh = np.zeros((1500, 2), dtype=np.float32)
for t in range(1500):
    y = pm_sw.predict(DP(90001, t, xh[t], t >= 99))
    if t >= 99: swh[t] = y
assert pm_sw.eng.reg == 3
swv3 = np.zeros((1500, 2), dtype=np.float32)
for t in range(1500):
    y = pm_sw.predict(DP(90002, t, xv3[t], t >= 99))
    if t >= 99: swv3[t] = y
assert pm_sw.eng.reg == 3
swv0 = np.zeros((778, 2), dtype=np.float32)
for t in range(778):
    y = pm_sw.predict(DP(90003, t, xv0[t], t >= 99))
    if t >= 99: swv0[t] = y
assert pm_sw.eng.reg == 0
swh2 = np.zeros((1500, 2), dtype=np.float32)
for t in range(1500):
    y = pm_sw.predict(DP(90004, t, xh[t], t >= 99))
    if t >= 99: swh2[t] = y
assert pm_sw.eng.reg == 3

d_h = float(np.max(np.abs(swh - fh)))
d_v3 = float(np.max(np.abs(swv3 - fv3)))
d_v0 = float(np.max(np.abs(swv0 - fv0)))
d_h2 = float(np.max(np.abs(swh2 - fh)))
sw_diff = max(d_h, d_v3, d_v0, d_h2)
assert sw_diff == 0.0, f'Switch state leak: {{d_h}}, {{d_v3}}, {{d_v0}}, {{d_h2}}'
print(f"  SWITCH_OK env_no_vnni={{os.environ.get('WLOB_NO_VNNI','0')}} sw_diff={{sw_diff:.1e}} lgs={{[round(r[2],4) for r in pm_sw._pr_log]}}", flush=True)
"""
    env = os.environ.copy()
    env.update(env_extra)
    subprocess.run([PY, "-c", cmd], env=env, check=True)


def gate3_parity_3500(v125: Path, shm125: Path, h_ix: int, v_ix: int, v0_ix: int):
    print("\n=== Gate 3a: N=3500 parity (.so vs gcc == 0.0, native vs NO_VNNI < 2e-3, sw_diff == 0.0) ===", flush=True)
    gcc_dir = Path(f"/tmp/_vfy_gcc_{os.getpid()}")
    try:
        gcc_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("solution.py", "mgu16x.c", "wlob5_c.c"):
            shutil.copy2(v125 / fn, gcc_dir / fn)
        os.symlink(shm125 / "weights.npz", gcc_dir / "weights.npz")
        check_root_free_mb(500)
        for tag, split_n, ix, exp_reg in [
            ("hold_r3", "train", int(h_ix), 3),
            ("V2_r3", "valid", int(v_ix), 3),
            ("V2_r0", "valid", int(v0_ix), 0),
        ]:
            nat = _parity_worker(str(v125), split_n, ix, 3500, {"WLOB_NO_VNNI": "0"})
            avx = _parity_worker(str(v125), split_n, ix, 3500, {"WLOB_NO_VNNI": "1"})
            gcc = _parity_worker(str(gcc_dir), split_n, ix, 3500, {"WLOB_NO_VNNI": "0"})
            assert int(nat["reg"][0]) == exp_reg and int(avx["reg"][0]) == exp_reg and int(gcc["reg"][0]) == exp_reg
            assert np.isfinite(nat["out"]).all() and float(np.abs(nat["out"]).max()) <= 2.0
            assert np.isfinite(avx["out"]).all() and float(np.abs(avx["out"]).max()) <= 2.0
            so_vs_gcc = float(np.max(np.abs(nat["out"] - gcc["out"])))
            vnni_vs_avx = float(np.max(np.abs(nat["out"] - avx["out"])))
            sw_diff = float(np.max(np.abs(nat["pr_lg"] - avx["pr_lg"]))) if len(nat["pr_lg"]) else 0.0
            mw_diff = float(np.max(np.abs(nat["pr_mw"] - avx["pr_mw"]))) if len(nat["pr_mw"]) else 0.0
            print(
                f"  {tag} seq={ix} (reg={exp_reg}): so_vs_gcc={so_vs_gcc:.1e} nat_vs_noVNNI={vnni_vs_avx:.6e} "
                f"pr_lg_diff={sw_diff:.1e} mw_diff={mw_diff:.1e} pr_lg={np.round(nat['pr_lg'], 4).tolist()}",
                flush=True,
            )
            assert so_vs_gcc == 0.0, f"{tag} so_vs_gcc={so_vs_gcc}"
            assert vnni_vs_avx < 2e-3, f"{tag} nat_vs_noVNNI={vnni_vs_avx}"
            assert sw_diff == 0.0 and mw_diff == 0.0
        _switch_worker(str(v125), int(h_ix), int(v_ix), int(v0_ix), {"WLOB_NO_VNNI": "0"})
        _switch_worker(str(v125), int(h_ix), int(v_ix), int(v0_ix), {"WLOB_NO_VNNI": "1"})
    finally:
        shutil.rmtree(gcc_dir, ignore_errors=True)


def _eq_worker(args):
    pkg125, pkg122, pkgtr, split_n, seq_indices = args
    sol125, pm125 = load_pm(Path(pkg125), f"s125_{os.getpid()}")
    sol122, pm122 = load_pm(Path(pkg122), f"s122_{os.getpid()}")
    soltr, pmtr = load_pm(Path(pkgtr), f"str_{os.getpid()}")
    X = np.load(D + f"{split_n}_x.npy", mmap_mode="r")
    res = []
    segs = [(99, 400), (400, 1000), (1000, 3000)]
    for s in seq_indices:
        x = np.asarray(X[int(s)], dtype=np.float32)
        y125, r125, log125, _ = run_seq(pm125, x, int(s), 20000, track_pr=True)
        y122, r122, _, _ = run_seq(pm122, x, int(s), 20000, track_pr=False)
        ytr, rtr, _, _ = run_seq(pmtr, x, int(s), 20000, track_pr=False)
        assert r125 == 3 and r122 == 3 and rtr == 3, f"Unexpected reg: {r125},{r122},{rtr}"
        assert len(log125) == 4
        sels = [1 if row[2] >= 0.0 else 0 for row in log125]  # lthr = 0.0 for thr=0.5
        pre_diffs = []
        for k, (a, b) in enumerate(segs):
            ref = y122 if sels[k] == 1 else ytr
            pre_diffs.append(float(np.max(np.abs(y125[a:b] - ref[a:b]))))
        ref_post = y122 if sels[3] == 1 else ytr
        post_diff = float(np.max(np.abs(y125[3000:] - ref_post[3000:])))
        res.append((int(s), sels, max(pre_diffs), post_diff))
    return res


def gate3_branch_equiv(v125: Path, v122: Path, vtr: Path, hold_r3: np.ndarray, v2_r3: np.ndarray, rule_all):
    print("\n=== Gate 3b: Full-20k branch equivalence (20 hold_r3 + 20 V2_r3) ===", flush=True)
    Z, _, _, _, _, _, _, _, _ = sdr.get_r3_splits_and_feats()
    ns_u = list(Z["ns_union"])
    sel_h = sdr.compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule_all, thr=0.5, temp=0.0)[:, 3000] > 0.5
    sel_v = sdr.compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule_all, thr=0.5, temp=0.0)[:, 3000] > 0.5
    h_pick = np.concatenate([hold_r3[sel_h][:10], hold_r3[~sel_h][:max(0, 20 - min(10, int(sel_h.sum())))]])[:20]
    v_pick = np.concatenate([v2_r3[~sel_v][:10], v2_r3[sel_v][:max(0, 20 - min(10, int((~sel_v).sum())))]])[:20]

    for label, split_n, picks in [("hold_r3(20)", "train", h_pick), ("V2_r3(20)", "valid", v_pick)]:
        chunks = [c for c in np.array_split(picks, 10) if len(c)]
        with mp.Pool(len(chunks)) as pool:
            rows = [r for sub in pool.map(_eq_worker, [(str(v125), str(v122), str(vtr), split_n, c) for c in chunks]) for r in sub]
        max_pre = max(r[2] for r in rows)
        max_post = max(r[3] for r in rows)
        n_sel1 = sum(r[1][3] == 1 for r in rows)
        n_sel0 = sum(r[1][3] == 0 for r in rows)
        n_flip = sum(len(set(r[1])) > 1 for r in rows)
        print(
            f"  {label}: n={len(rows)} (final sel=1:{n_sel1}, sel=0:{n_sel0}, flips={n_flip}) "
            f"| max_diff[99..2999]={max_pre:.6e} (<1e-4) | max_diff[3000..19999]={max_post:.6e} (==0.0)",
            flush=True,
        )
        assert max_pre < 1e-4, f"{label} max_pre={max_pre}"
        assert max_post == 0.0, f"{label} max_post={max_post}"


def _eval_hold_r3_worker(args):
    pkg_dir_str, split_n, seq_indices, n_steps, track_pr = args
    _, pm = load_pm(Path(pkg_dir_str), f"ev_{os.getpid()}")
    X = np.load(D + f"{split_n}_x.npy", mmap_mode="r")
    res = []
    for s in seq_indices:
        x = np.asarray(X[int(s), :n_steps], dtype=np.float32)
        y, reg, pr_log, _ = run_seq(pm, x, int(s), n_steps, track_pr=track_pr)
        res.append((int(s), y.astype(np.float16), reg, pr_log))
    return res


def gate3_full_evals(v125: Path, v122: Path, hold_r3: np.ndarray, hold_r3_pos: np.ndarray, v2_r3: np.ndarray):
    print("\n=== Gate 3c: Full V2 (937 seqs), Full hold_r3 (191 seqs), & Full routing rates ===", flush=True)
    # 1. Exact PM routing rates on ALL 346 V2_r3 seqs (up to step 3005)
    t0 = time.time()
    v2_chunks = [c for c in np.array_split(v2_r3, 10) if len(c)]
    with mp.Pool(len(v2_chunks)) as pool:
        v2_rows = [r for sub in pool.map(_eval_hold_r3_worker, [(str(v125), "valid", c, 3005, True) for c in v2_chunks]) for r in sub]
    v2_sels = np.array([[1 if row[2] >= 0.0 else 0 for row in r[3]] for r in v2_rows], dtype=np.int32)
    assert all(r[2] == 3 for r in v2_rows) and v2_sels.shape == (len(v2_r3), 4)
    print(f"  ALL V2_r3 PM routing (n={len(v2_r3)}, {time.time()-t0:.1f}s): sel=1 @ (99,400,1000,3000) = {np.round(v2_sels.mean(axis=0), 4).tolist()}", flush=True)

    # 2. Full 20k hold_r3 for RT122v6 and RT125v6 + exact PM routing rates on ALL 191 hold_r3 seqs
    h_chunks = [c for c in np.array_split(hold_r3, 10) if len(c)]
    t0 = time.time()
    with mp.Pool(len(h_chunks)) as pool:
        h125_rows = [r for sub in pool.map(_eval_hold_r3_worker, [(str(v125), "train", c, 20000, True) for c in h_chunks]) for r in sub]
    with mp.Pool(len(h_chunks)) as pool:
        h122_rows = [r for sub in pool.map(_eval_hold_r3_worker, [(str(v122), "train", c, 20000, False) for c in h_chunks]) for r in sub]
    h_sels = np.array([[1 if row[2] >= 0.0 else 0 for row in r[3]] for r in h125_rows], dtype=np.int32)
    assert all(r[2] == 3 for r in h125_rows) and all(r[2] == 3 for r in h122_rows)
    print(f"  ALL hold_r3 PM routing (n={len(hold_r3)}, {time.time()-t0:.1f}s): sel=1 @ (99,400,1000,3000) = {np.round(h_sels.mean(axis=0), 4).tolist()}", flush=True)

    # Score full 400 hold via fx_hj.py (using common baseline on r0..r2)
    base_h = np.array(np.load("/dev/shm/pred_hold/T_OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float16)
    h122 = base_h.copy()
    h125 = base_h.copy()
    map122 = {r[0]: r[1] for r in h122_rows}
    map125 = {r[0]: r[1] for r in h125_rows}
    for pos, seq_ix in zip(hold_r3_pos, hold_r3):
        h122[pos] = map122[int(seq_ix)]
        h125[pos] = map125[int(seq_ix)]
    t122 = f"_vfy_RT122_{os.getpid()}"
    t125 = f"_vfy_RT125_{os.getpid()}"
    np.save(f"/dev/shm/pred_hold/{t122}.npy", h122)
    np.save(f"/dev/shm/pred_hold/{t125}.npy", h125)
    try:
        print("\n--- fx_hj.py (hold_r3 exact pkg comparison) ---", flush=True)
        subprocess.run([PY, "-u", HJ, t122, t125], check=True)
    finally:
        for fn in (f"/dev/shm/pred_hold/{t122}.npy", f"/dev/shm/pred_hold/{t125}.npy"):
            if os.path.exists(fn):
                os.remove(fn)

    print("\n--- eval_pkg_v2.py --np 10 (all 937 V2 seqs) ---", flush=True)
    subprocess.run([PY, "-u", EVAL_PKG_V2, "--np", "10", f"RT122={v122}", f"RT125={v125}"], check=True)


def stage_pkg(zip_path: Path, tmp_dir: Path, shm_dir: Path):
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(shm_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shm_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for fn in zf.namelist():
            if fn == "weights.npz":
                zf.extract(fn, shm_dir)
            else:
                zf.extract(fn, tmp_dir)
    link_p = tmp_dir / "weights.npz"
    if os.path.lexists(link_p):
        link_p.unlink()
    os.symlink(shm_dir / "weights.npz", link_p)


def main():
    free0 = check_root_free_mb(500)
    print(f"Start Gate 2 & 3 verify (root_free={free0:.1f} MB)", flush=True)
    Z, fit_r3, hold_r3, v1_r3, v2_r3, hold_r3_pos, v2_r3_pos, _, rv_all = sdr.get_r3_splits_and_feats()
    sp = splits()
    v2_all = np.sort(sp["v2"])
    v0_ix = int(v2_all[rv_all == 0][0])

    Z_all = {
        "ns_union": Z["ns_union"],
        "f_fit": np.concatenate([Z["f_fit"], Z["f_hold"]], axis=0),
        "f_v1": np.concatenate([Z["f_v1"], Z["f_v2"]], axis=0),
    }
    rule_all, _ = sdr.fit_pr_rule(Z_all, [99, 400, 1000, 3000], C=0.02, mode="balanced", n_fit_all=4557, n_v_all=697)
    ns_u = list(Z["ns_union"])
    sel_h1k = sdr.compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule_all, thr=0.5, temp=0.0)[:, 1000] > 0.5
    sel_v1k = sdr.compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule_all, thr=0.5, temp=0.0)[:, 1000] > 0.5
    h_sw_ix = int(hold_r3[~sel_h1k][0])
    v_sw_ix = int(v2_r3[sel_v1k][0])

    pid = os.getpid()
    v125 = Path(f"/tmp/_vfy_125_{pid}")
    v122 = Path(f"/tmp/_vfy_122_{pid}")
    vtr = Path(f"/tmp/_vfy_tr_{pid}")
    shm125 = Path(f"/dev/shm/agy_day/tmp/_vfy_shm_125_{pid}")
    shm122 = Path(f"/dev/shm/agy_day/tmp/_vfy_shm_122_{pid}")
    shmtr = Path(f"/dev/shm/agy_day/tmp/_vfy_shm_tr_{pid}")
    try:
        stage_pkg(RT125_ZIP, v125, shm125)
        stage_pkg(RT122_ZIP, v122, shm122)
        stage_pkg(TR_PAIR_ZIP, vtr, shmtr)
        check_root_free_mb(500)

        gate2_pkg_and_solo(v125, hold_r3)
        gate3_parity_3500(v125, shm125, h_sw_ix, v_sw_ix, v0_ix)
        gate3_branch_equiv(v125, v122, vtr, hold_r3, v2_r3, rule_all)
        gate3_full_evals(v125, v122, hold_r3, hold_r3_pos, v2_r3)
    finally:
        for d in (v125, v122, vtr, shm125, shm122, shmtr):
            shutil.rmtree(d, ignore_errors=True)
        for p in glob.glob("/tmp/wlob5_*"):
            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
    print(f"\nALL GATE 2 & 3 CHECKS PASSED (root_free={check_root_free_mb(500):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
