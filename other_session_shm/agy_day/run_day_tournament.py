"""Step 4: Clean OOS Multi-Family Tournament on tr_hold (400) + V2 (937, all & noc1).
Scores 2-model vs 3-model r3 combinations (both fixed w15=0.68 and with clean fit_r3/v1_r3 pr_*),
plus r1/r2 Fast-Reserve vs 2-model options, against OOS_RT118_6s and clean 2-model OOS_RT190 baselines.
"""
import argparse
import glob
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import subprocess
import sys
import numpy as np

sys.path.insert(0, "/workspace/cx")
os.chdir("/workspace/cx")
from common import splits, D

PY = "/venv/main/bin/python"
HJ = "/workspace/cx/agy_exp/fx_hj.py"
V2J = "/workspace/cx/agy_exp/eval_v2_agy.py"
PH = "/dev/shm/pred_hold/"
PV = "/dev/shm/pred_v2/"
UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)

# Clean base components (match RT174f/RT190f OOS regime weights before r3/pr upgrades)
R0_S = "AGY_SPC4_s197_r0_w55_soup3"
R1_2M = [("AGY_SPC4M_r1_w0_soup3", 0.50), ("AGY_SPC4_s197_r1_w0_soup3", 0.50)]
R1_1M = [("AGY_SPC4M_r1_w0_soup3", 1.00)]
R2_1M = [("AGY_SPC4M_r2_w35_soup3", 1.00)]
R2_2M = [("AGY_SPC4M_r2_w35_soup3", 0.60), ("AGY_SPC4_s197_r2_w35_soup3", 0.40)]


def get_reg_masks():
    sp = splits()
    tu = np.load(D + "train_unit.npy")[np.sort(sp["hold"])]
    vu = np.load(D + "valid_unit.npy")[np.sort(sp["v2"])]
    return np.argmin(np.abs(tu[:, None] - UNITS[None]), 1), np.argmin(np.abs(vu[:, None] - UNITS[None]), 1)


def mix_reg(dir_path, pfx, spec, mask):
    acc = None
    for nm, wt in spec:
        arr = np.asarray(np.load(f"{dir_path}{pfx}{nm}.npy", mmap_mode="r")[mask], dtype=np.float32)
        acc = wt * arr if acc is None else (acc + wt * arr)
    return acc


def has_all(specs):
    for nm, _ in specs:
        if not (os.path.exists(f"{PH}T_{nm}.npy") and os.path.exists(f"{PV}{nm}.npy")):
            return False, nm
    return True, ""


def eval_group(ref_name, cands, rh, rv, base_h, base_v):
    uid = f"T{os.getpid()}"
    before_moms = set(glob.glob(f"{PV}_mom_*.npy"))
    made = []
    name_map = {}
    try:
        for cname, r1_sp, r2_sp, r3_arr_h, r3_arr_v in cands:
            ok1, m1 = has_all(r1_sp)
            ok2, m2 = has_all(r2_sp)
            if not (ok1 and ok2):
                print(f"SKIP {cname}: missing {m1 or m2}", flush=True)
                continue
            tag = f"{uid}_{cname}"
            name_map[cname] = tag
            mh1, mh2, mh3 = (rh == 1), (rh == 2), (rh == 3)
            mv1, mv2, mv3 = (rv == 1), (rv == 2), (rv == 3)

            oh = base_h.copy()
            oh[mh1] = np.clip(mix_reg(PH, "T_", r1_sp, mh1), -2.0, 2.0)
            oh[mh2] = np.clip(mix_reg(PH, "T_", r2_sp, mh2), -2.0, 2.0)
            oh[mh3] = np.clip(r3_arr_h, -2.0, 2.0)
            np.save(f"{PH}T_{tag}.npy", oh.astype(np.float16))

            ov = base_v.copy()
            ov[mv1] = np.clip(mix_reg(PV, "", r1_sp, mv1), -2.0, 2.0)
            ov[mv2] = np.clip(mix_reg(PV, "", r2_sp, mv2), -2.0, 2.0)
            ov[mv3] = np.clip(r3_arr_v, -2.0, 2.0)
            np.save(f"{PV}{tag}.npy", ov.astype(np.float16))
            made.append(tag)

        ref_tag = name_map[ref_name]
        other_tags = [t for t in made if t != ref_tag]
        if other_tags:
            print(f"\n=== TR_HOLD ({ref_tag}) ===", flush=True)
            subprocess.run([PY, "-u", HJ, f"T_{ref_tag}"] + [f"T_{t}" for t in other_tags], check=True)
            print(f"\n=== V2 ({ref_tag}) ===", flush=True)
            subprocess.run([PY, "-u", V2J, ref_tag] + other_tags, check=True)
    finally:
        for tag in made:
            for fp in (f"{PH}T_{tag}.npy", f"{PV}{tag}.npy"):
                if os.path.exists(fp):
                    os.remove(fp)
        for fp in set(glob.glob(f"{PV}_mom_*.npy")) - before_moms:
            if os.path.exists(fp):
                os.remove(fp)


def build_r3_fixed(r3_spec, rh, rv):
    ok, miss = has_all(r3_spec)
    if not ok:
        return None, None, miss
    return mix_reg(PH, "T_", r3_spec, rh == 3), mix_reg(PV, "", r3_spec, rv == 3), ""


def simulate_pr_mw(pool, mw_def, mw_s0, mw_s1, sel_arr, pr_n, pr_nk, ro0, ro1, L=20000):
    """Exact simulator of v6 _pr_update + _pr_setmw + w15 linear readout on an r3 pool.
    pool: list of (p0, p68) each shape (N_seq, L) float32
    """
    N_seq = sel_arr.shape[0]
    acc = np.zeros_like(pool[0][0])
    # Rows [0, pr_n[0]): default mw_def & w15=0.68
    n0 = pr_n[0]
    for i, wt in enumerate(mw_def):
        if wt != 0.0:
            acc[:, :n0] += wt * pool[i][1][:, :n0]
    for k, n_start in enumerate(pr_n):
        n_end = pr_n[k + 1] if (k + 1 < len(pr_n)) else L
        sel_k = sel_arr[:, n_start]  # (N_seq,) in [0, 1]
        sel_mw = sel_arr[:, pr_n[min(k, pr_nk - 1)]]  # locked at pr_nk - 1 once k >= pr_nk
        w_k = (ro0 + (ro1 - ro0) * sel_k)[:, None, None]
        a_k = w_k / 0.68
        for i in range(len(pool)):
            wt = (mw_s0[i] + (mw_s1[i] - mw_s0[i]) * sel_mw)[:, None, None]
            if np.any(wt != 0.0):
                p0_s = pool[i][0][:, n_start:n_end]
                p68_s = pool[i][1][:, n_start:n_end]
                acc[:, n_start:n_end] += wt * (p0_s + a_k * (p68_s - p0_s))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with_pr", action="store_true", help="Also score candidates with clean fit_r3/v1_r3 dynamic readout & state-routing")
    ap.add_argument("--skip_fixed", action="store_true", help="Skip fixed-0.68 block when running --with_pr")
    ap.add_argument("--pr_C", type=float, default=0.03)
    ap.add_argument("--pr_mode", default="balanced")
    ap.add_argument("--pr_ro", default="1.0,0.4")
    ap.add_argument("--pr_temp", type=float, default=0.0)
    args = ap.parse_args()

    rh, rv = get_reg_masks()
    base_h = np.array(np.load(f"{PH}T_OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)
    base_v = np.array(np.load(f"{PV}OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)

    r3_configs = [
        # 2-model baselines
        ("2M_SP6_SPG6_s2", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.45), ("OOS_SPG6_r3_kd15_soup2", 0.55)]),
        ("2M_SP6_G4kd10", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.45), ("OOS_G4_hz_kd10_r3_s197", 0.55)]),
        ("2M_SP6_G4kd7", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.45), ("OOS_G4_hz_kd7_r3_s300", 0.55)]),
        ("2M_MC6_G4kd10", R1_2M, R2_1M, [("OOS_MC6_hz_kd12_r3_s96", 0.45), ("OOS_G4_hz_kd10_r3_s197", 0.55)]),
        ("2M_MC6_G4kd7", R1_2M, R2_1M, [("OOS_MC6_hz_kd12_r3_s96", 0.45), ("OOS_G4_hz_kd7_r3_s300", 0.55)]),
        ("2M_MC6_SPG6", R1_2M, R2_1M, [("OOS_MC6_hz_kd12_r3_s96", 0.45), ("OOS_SPG6_r3_kd15_soup2", 0.55)]),
        ("2M_SP6v6_G4kd10", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96_v6", 0.45), ("OOS_G4_hz_kd10_r3_s197", 0.55)]),
        ("2M_SP6v6_SPG4kd22", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96_v6", 0.45), ("OOS_SPG4_r3_kd22_hz_s197_v6", 0.55)]),

        # 3-model: Unmirrored-RG + GLA + Mirrored-RG (MC6 or MC4 or SPC4M)
        ("3M_SP6_SPG6_MC6_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]),
        ("3M_SP6_SPG6_MC6_30_45_25", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.30), ("OOS_SPG6_r3_kd15_soup2", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.25)]),
        ("3M_SP6_SPG6_MC4_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.45), ("OOS_MC4_hz_kd12_r3_s96", 0.20)]),
        ("3M_SP6_SPG6_SPC4M_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.45), ("OOS_SPC4M_r3_kd15_s96", 0.20)]),

        ("3M_SP6_G4kd10_MC6_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]),
        ("3M_SP6_G4kd10_MC6_35_40_25", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.40), ("OOS_MC6_hz_kd12_r3_s96", 0.25)]),
        ("3M_SP6_G4kd10_MC4_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.45), ("OOS_MC4_hz_kd12_r3_s96", 0.20)]),
        ("3M_SP6_G4kd7_MC6_35_45_20", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd7_r3_s300", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]),

        # 3-model: Dual GLA or 1113 / 1222 / Fast ablations
        ("3M_SP6_SPG6_G4kd10_35_35_30", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.30)]),
        ("3M_SP6_SPG6_G4kd7_35_35_30", R1_2M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.35), ("OOS_G4_hz_kd7_r3_s300", 0.30)]),
        ("3M_MC6_SPG6_G4kd10_35_35_30", R1_2M, R2_1M, [("OOS_MC6_hz_kd12_r3_s96", 0.35), ("OOS_SPG6_r3_kd15_soup2", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.30)]),
        ("3M_1113_SP6_G4kd10_MC6", R1_1M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]),
        ("3M_1113_SP6_G4kd7_MC6", R1_1M, R2_1M, [("OOS_SPC6_r3_kd12_hz_s96", 0.35), ("OOS_G4_hz_kd7_r3_s300", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]),
        ("2M_r2pair_MC6_G4kd10", R1_2M, R2_2M, [("OOS_MC6_hz_kd12_r3_s96", 0.45), ("OOS_G4_hz_kd10_r3_s197", 0.55)]),
        ("FAST_1112_MC6_G4kd10", R1_1M, R2_1M, [("OOS_MC6_hz_kd12_r3_s96", 0.45), ("OOS_G4_hz_kd10_r3_s197", 0.55)]),
    ]

    if not args.skip_fixed:
        cands = []
        for cname, r1_sp, r2_sp, r3_sp in r3_configs:
            ah, av, miss = build_r3_fixed(r3_sp, rh, rv)
            if ah is None:
                print(f"SKIP {cname}: missing {miss}", flush=True)
                continue
            cands.append((cname, r1_sp, r2_sp, ah, av))
        eval_group("2M_SP6_SPG6_s2", cands, rh, rv, base_h, base_v)

    if args.with_pr:
        import study_dynamic_readout as sdr
        Z, fit_r3, hold_r3, v1_r3, v2_r3, hold_r3_pos, v2_r3_pos, _, _ = sdr.get_r3_splits_and_feats()
        ns_u = list(Z["ns_union"])
        pr_n = [99, 400, 1000, 3000]
        rule, _ = sdr.fit_pr_rule(Z, pr_n, C=args.pr_C, mode=args.pr_mode)
        r0, r1 = [float(v) for v in args.pr_ro.split(",")]
        sel_h = sdr.compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule, thr=0.5, temp=args.pr_temp)
        sel_v = sdr.compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule, thr=0.5, temp=args.pr_temp)

        # Preload pool of r3 models that have CALIB0 + wref=0.68
        pool_names = [
            "OOS_SPC6_r3_kd12_hz_s96_v6",
            "OOS_SPG4_r3_kd22_hz_s197_v6",
            "OOS_MC6_hz_kd12_r3_s96",
            "OOS_MC4_hz_kd12_r3_s96",
            "OOS_G4_hz_kd10_r3_s197",
            "OOS_G4_hz_kd7_r3_s300",
        ]
        avail_names = []
        for nm in pool_names:
            ok, _ = has_all([(f"CALIB0_{nm}", 1.0), (nm, 1.0)])
            if ok:
                avail_names.append(nm)
        print("\nPR+MW pool available:", avail_names, flush=True)
        pool_h = {
            nm: (
                np.asarray(np.load(f"{PH}T_CALIB0_{nm}.npy", mmap_mode="r")[hold_r3_pos], dtype=np.float32),
                np.asarray(np.load(f"{PH}T_{nm}.npy", mmap_mode="r")[hold_r3_pos], dtype=np.float32),
            )
            for nm in avail_names
        }
        pool_v = {
            nm: (
                np.asarray(np.load(f"{PV}CALIB0_{nm}.npy", mmap_mode="r")[v2_r3_pos], dtype=np.float32),
                np.asarray(np.load(f"{PV}{nm}.npy", mmap_mode="r")[v2_r3_pos], dtype=np.float32),
            )
            for nm in avail_names
        }

        # Each entry: (cname, r1_sp, r2_sp, nets, mw_def, mw_s0, mw_s1, pr_nk)
        # Note state s=0 -> logit < 0 (train-like), state s=1 -> logit >= 0 (valid-like)
        mw_specs = [
            ("PR_2M_OOS_RT190", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),
            ("PR_2M_SP6_G4kd10", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd10_r3_s197"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),
            ("PR_2M_MC6_G4kd10", R1_2M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd10_r3_s197"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),
            ("PR_2M_MC6_SPG4kd22", R1_2M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),

            # State-routed 2-of-3 (<= 46.2m AVX2) & 2-of-4 (<= 47.4m AVX2)
            ("PR_2of3_SP6_G7_G22_n3", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.55], [0.45, 0.55, 0.0], [0.45, 0.0, 0.55], 3),
            ("PR_2of3_SP6_G7_G22_n4", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.55], [0.45, 0.55, 0.0], [0.45, 0.0, 0.55], 4),
            ("PR_2of3_MC6_G7_G22_n4", R1_2M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd7_r3_s300", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.55], [0.45, 0.55, 0.0], [0.45, 0.0, 0.55], 4),
            ("PR_2of3_MC6_G10_G22_n4", R1_2M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd10_r3_s197", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.55], [0.45, 0.55, 0.0], [0.45, 0.0, 0.55], 4),
            ("PR_2of4_SP6_G7_MC6_G22_n3", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_MC6_hz_kd12_r3_s96", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.0, 0.55], [0.45, 0.55, 0.0, 0.0], [0.0, 0.0, 0.45, 0.55], 3),
            ("PR_2of4_SP6_G7_MC6_G22_n4", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_MC6_hz_kd12_r3_s96", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.0, 0.55], [0.45, 0.55, 0.0, 0.0], [0.0, 0.0, 0.45, 0.55], 4),
            ("PR_2of4_SP6_G10_MC6_G22_n3", R1_2M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd10_r3_s197", "OOS_MC6_hz_kd12_r3_s96", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.0, 0.55], [0.45, 0.55, 0.0, 0.0], [0.0, 0.0, 0.45, 0.55], 3),

            # Aggressive (<= 50.5m AVX2): [1,1,1,3], [1,1,1,3-of-4], [1,2,2,2], and r2=2M+2-of-3
            ("PR_1113_SP6_G10_MC6", R1_1M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd10_r3_s197", "OOS_MC6_hz_kd12_r3_s96"],
             [0.35, 0.45, 0.20], [0.35, 0.45, 0.20], [0.35, 0.45, 0.20], 4),
            ("PR_1113_SP6_G7_MC6", R1_1M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_MC6_hz_kd12_r3_s96"],
             [0.35, 0.45, 0.20], [0.35, 0.45, 0.20], [0.35, 0.45, 0.20], 4),
            ("PR_111_3of4_SP6_G7_G22_MC6_n3", R1_1M, R2_1M,
             ["OOS_SPC6_r3_kd12_hz_s96_v6", "OOS_G4_hz_kd7_r3_s300", "OOS_MC6_hz_kd12_r3_s96", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.35, 0.0, 0.20, 0.45], [0.35, 0.45, 0.20, 0.0], [0.35, 0.0, 0.20, 0.45], 3),
            ("PR_1222_MC6_G10", R1_2M, R2_2M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd10_r3_s197"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),

            # Fast Reserve candidates (<= 38.5m 1-of-2 vs <= 41.5m 1112)
            ("PR_FAST_121_1of2_G7_G22", R1_2M, R2_1M,
             ["OOS_G4_hz_kd7_r3_s300", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], 4),
            ("PR_FAST_1112_MC6_G10", R1_1M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd10_r3_s197"],
             [0.45, 0.55], [0.45, 0.55], [0.45, 0.55], 4),
            ("PR_FAST_111_2of3_MC6_G7_G22_n3", R1_1M, R2_1M,
             ["OOS_MC6_hz_kd12_r3_s96", "OOS_G4_hz_kd7_r3_s300", "OOS_SPG4_r3_kd22_hz_s197_v6"],
             [0.45, 0.0, 0.55], [0.45, 0.55, 0.0], [0.45, 0.0, 0.55], 3),
        ]
        pr_cands = []
        # Include fixed-0.68 OOS_RT183_ref in the --with_pr judge table
        if "OOS_SPC6_r3_kd12_hz_s96_v6" in pool_h and "OOS_SPG4_r3_kd22_hz_s197_v6" in pool_h:
            ah183, av183, _ = build_r3_fixed([("OOS_SPC6_r3_kd12_hz_s96_v6", 0.45), ("OOS_SPG4_r3_kd22_hz_s197_v6", 0.55)], rh, rv)
            pr_cands.append(("OOS_RT183_ref", R1_2M, R2_1M, ah183, av183))
        else:
            ah183, av183, m183 = build_r3_fixed([("OOS_SPC6_r3_kd12_hz_s96", 0.45), ("OOS_SPG6_r3_kd15_soup2", 0.55)], rh, rv)
            if ah183 is not None:
                pr_cands.append(("OOS_RT183_ref", R1_2M, R2_1M, ah183, av183))
        for cname, r1_sp, r2_sp, nets, mw_def, mw_s0, mw_s1, pr_nk in mw_specs:
            if not all(nm in pool_h for nm in nets):
                miss = [nm for nm in nets if nm not in pool_h]
                print(f"SKIP {cname}: missing {miss}", flush=True)
                continue
            ah = simulate_pr_mw([pool_h[nm] for nm in nets], mw_def, mw_s0, mw_s1, sel_h, pr_n, pr_nk, r0, r1)
            av = simulate_pr_mw([pool_v[nm] for nm in nets], mw_def, mw_s0, mw_s1, sel_v, pr_n, pr_nk, r0, r1)
            pr_cands.append((cname, r1_sp, r2_sp, ah, av))
        if pr_cands:
            ref_nm = "PR_2M_OOS_RT190" if any(c[0] == "PR_2M_OOS_RT190" for c in pr_cands) else pr_cands[0][0]
            eval_group(ref_nm, pr_cands, rh, rv, base_h, base_v)


if __name__ == "__main__":
    main()
