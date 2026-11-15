"""Clean Gate 1 OOS Dual-Judge verification (V2 + tr_hold) for Gen-7 high-kd candidates
against OOS_RT174_ref, OOS_RT183_ref, and PR_2M_OOS_RT190.
Zero leakage: uses only /dev/shm/pred_hold and /dev/shm/pred_v2 and deletes temporary files in finally:.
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
sys.path.insert(0, "/dev/shm/agy_spec")
sys.path.insert(0, "/dev/shm/agy_day")
os.chdir("/workspace/cx")

from common import splits, D, L, score
import agy_exp.eval_v2_agy as v2j
import agy_exp.fx_hj as hj
import study_dynamic_readout as sdr
from assemble_oos import load_gate_r0

PY = "/venv/main/bin/python"
HJ = "/workspace/cx/agy_exp/fx_hj.py"
V2J = "/workspace/cx/agy_exp/eval_v2_agy.py"
PH = "/dev/shm/pred_hold/"
PV = "/dev/shm/pred_v2/"
UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)


def has_all(names):
    return all(os.path.exists(f"{PH}T_{nm}.npy") and os.path.exists(f"{PV}{nm}.npy") for nm in names)


def build_base_and_refs(rh, rv):
    base_h = np.array(np.load(PH + "T_OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)
    base_v = np.array(np.load(PV + "OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)

    def make_r0_gated(wl0_name):
        if not has_all([wl0_name, "OOS_RT146_c", "OOS_RT150_c"]):
            return None, None
        _, q0_h, g_h = load_gate_r0("hold")
        _, q0_v, g_v = load_gate_r0("v2")
        r146h = np.load(PH + "T_OOS_RT146_c.npy", mmap_mode="r")
        r150h = np.load(PH + "T_OOS_RT150_c.npy", mmap_mode="r")
        mgh = (0.85 * np.asarray(r146h[q0_h], np.float32) - 0.50 * np.asarray(r150h[q0_h], np.float32)) / 0.35
        w0h = np.asarray(np.load(f"{PH}T_{wl0_name}.npy", mmap_mode="r")[q0_h], np.float32)
        oh0 = np.clip(np.where(g_h, 0.85 * w0h + 0.15 * mgh, mgh), -2.0, 2.0)

        r146v = np.load(PV + "OOS_RT146_c.npy", mmap_mode="r")
        r150v = np.load(PV + "OOS_RT150_c.npy", mmap_mode="r")
        mgv = (0.85 * np.asarray(r146v[q0_v], np.float32) - 0.50 * np.asarray(r150v[q0_v], np.float32)) / 0.35
        w0v = np.asarray(np.load(f"{PV}{wl0_name}.npy", mmap_mode="r")[q0_v], np.float32)
        ov0 = np.clip(np.where(g_v, 0.85 * w0v + 0.15 * mgv, mgv), -2.0, 2.0)
        return (q0_h, oh0), (q0_v, ov0)

    def build_full(r1_sp, r2_sp, r3_sp, r0_pair=None):
        oh, ov = base_h.copy(), base_v.copy()
        if r0_pair is not None:
            (q0_h, oh0), (q0_v, ov0) = r0_pair
            oh[q0_h] = oh0
            ov[q0_v] = ov0
        for r, sp_l in ((1, r1_sp), (2, r2_sp), (3, r3_sp)):
            mh, mv = (rh == r), (rv == r)
            ah = sum(w * np.asarray(np.load(f"{PH}T_{nm}.npy", mmap_mode="r")[mh], np.float32) for nm, w in sp_l)
            av = sum(w * np.asarray(np.load(f"{PV}{nm}.npy", mmap_mode="r")[mv], np.float32) for nm, w in sp_l)
            oh[mh] = np.clip(ah, -2.0, 2.0)
            ov[mv] = np.clip(av, -2.0, 2.0)
        return oh, ov

    r174 = build_full(
        [("R1_SPC4M_r1", 0.50), ("R1_SPC4_r1", 0.50)],
        [("R1_SPC4M_r2", 1.00)],
        [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)],
    )
    r183 = build_full(
        [("AGY_SPC4M_r1_w0_soup3", 0.50), ("AGY_SPC4_s197_r1_w0_soup3", 0.50)],
        [("AGY_SPC4M_r2_w35_soup3", 1.00)],
        [("OOS_SPC6_r3_kd12_hz_s96_v6", 0.45), ("OOS_SPG4_r3_kd22_hz_s197_v6", 0.55)],
    )

    Z, _, _, _, _, hold_r3_pos, v2_r3_pos, _, _ = sdr.get_r3_splits_and_feats()
    ns_u = list(Z["ns_union"])
    rule, _ = sdr.fit_pr_rule(Z, [99, 400, 1000, 3000], C=0.03, mode="balanced")
    sel_h = sdr.compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule, thr=0.5, temp=0.0)
    sel_v = sdr.compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule, thr=0.5, temp=0.0)
    r190_h, r190_v = r183[0].copy(), r183[1].copy()
    acc_h = np.zeros((len(hold_r3_pos), L, 2), np.float32)
    acc_v = np.zeros((len(v2_r3_pos), L, 2), np.float32)
    for nm, wt in [("OOS_SPC6_r3_kd12_hz_s96_v6", 0.45), ("OOS_SPG4_r3_kd22_hz_s197_v6", 0.55)]:
        p0h = np.asarray(np.load(f"{PH}T_CALIB0_{nm}.npy", mmap_mode="r")[hold_r3_pos], np.float32)
        p68h = np.asarray(np.load(f"{PH}T_{nm}.npy", mmap_mode="r")[hold_r3_pos], np.float32)
        wh = np.where(np.isnan(sel_h), 0.68, 1.00 + (0.40 - 1.00) * sel_h)[:, :, None]
        acc_h += wt * (p0h + (wh / 0.68) * (p68h - p0h))
        p0v = np.asarray(np.load(f"{PV}CALIB0_{nm}.npy", mmap_mode="r")[v2_r3_pos], np.float32)
        p68v = np.asarray(np.load(f"{PV}{nm}.npy", mmap_mode="r")[v2_r3_pos], np.float32)
        wv = np.where(np.isnan(sel_v), 0.68, 1.00 + (0.40 - 1.00) * sel_v)[:, :, None]
        acc_v += wt * (p0v + (wv / 0.68) * (p68v - p0v))
    r190_h[hold_r3_pos] = np.clip(acc_h, -2.0, 2.0)
    r190_v[v2_r3_pos] = np.clip(acc_v, -2.0, 2.0)

    r0_new = make_r0_gated("OOS7_C6_k120_r0_soup2")
    r0_500 = make_r0_gated("OOS7_C6_k500_r0_soup2")
    r0_e12 = make_r0_gated("OOS7_C6_k500e12_r0_soup2")
    return build_full, {"OOS_RT174_ref": r174, "OOS_RT183_ref": r183, "PR_2M_OOS_RT190": (r190_h, r190_v)}, r0_new, r0_500, r0_e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot_names", default="", help="Comma-separated candidate names to run full paired bootstrap")
    args = ap.parse_args()

    sp = splits()
    rh = np.argmin(np.abs(np.load(D + "train_unit.npy")[np.sort(sp["hold"])][:, None] - UNITS[None]), 1)
    rv = np.argmin(np.abs(np.load(D + "valid_unit.npy")[np.sort(sp["v2"])][:, None] - UNITS[None]), 1)
    VY = np.asarray(np.load(D + "valid_y.npy", mmap_mode="r")[np.sort(sp["v2"])], np.float32)
    VM = np.asarray(np.load(D + "valid_m.npy", mmap_mode="r")[np.sort(sp["v2"])], bool)
    VM_eval = VM.copy()
    VM_eval[:, :99] = False
    CLU2 = np.load(D + "lt_cluster_valid.npy")[np.sort(sp["v2"])]
    AG2 = np.asarray(v2j.age_v2())
    yh, wh, ch = hj.base()

    def metrics(ph, pv):
        v_g = score(VY, pv, VM_eval)[0]
        v_gnc = score(VY[CLU2 != 1], pv[CLU2 != 1], VM_eval[CLU2 != 1])[0]
        rs = [score(VY[rv == r], pv[rv == r], VM_eval[rv == r])[0] for r in range(4)]
        q3nc = (rv == 3) & (CLU2 != 1)
        v_r3nc = score(VY[q3nc], pv[q3nc], VM_eval[q3nc])[0]
        q3old = VM_eval[rv == 3] & (AG2[rv == 3] >= 300)
        v_r3old = score(VY[rv == 3], pv[rv == 3], q3old)[0]
        h_g = score(yh, ph, wh)[0]
        h_r3 = score(yh[rh == 3], ph[rh == 3], wh[rh == 3])[0]
        qw = wh[rh == 3] * np.array([1.0, 1.0, 1.0, 3.0, 5.0], np.float32)[ch[rh == 3]]
        h_qw = score(yh[rh == 3], ph[rh == 3], qw)[0]
        return v_g, v_gnc, rs[3], v_r3nc, v_r3old, rs[0], rs[1], rs[2], h_g, h_r3, h_qw

    build_full, refs, r0_new, r0_500, r0_e12 = build_base_and_refs(rh, rv)

    R1_OLD = [("R1_SPC4M_r1", 0.50), ("R1_SPC4_r1", 0.50)]
    R1_NEW2 = [("OOS7_MC4_k60_r1_soup2", 0.50), ("OOS7_C4_k60_r1_soup2", 0.50)]
    R1_NEW1 = [("OOS7_MC4_k60_r1_soup2", 1.00)]
    R1_500_2 = [("OOS7_MC4_k500_r1_soup2", 0.50), ("OOS7_C4_k500_r1_soup2", 0.50)]
    R1_500_1 = [("OOS7_MC4_k500_r1_soup2", 1.00)]
    R2_OLD = [("R1_SPC4M_r2", 1.00)]
    R2_NEW = [("OOS7_MC4_k60_r2_soup2", 1.00)]
    R2_500 = [("OOS7_MC4_k500_r2_soup2", 1.00)]

    specs = [
        # Regime ablations vs RT174f (isolate each regime cleanly on top of OOS_RT174_ref)
        ("ABL_r0_k120_only", r0_new, R1_OLD, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r0_k500_only", r0_500, R1_OLD, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_2M_k60_only", None, R1_NEW2, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_2M_k500_only", None, R1_500_2, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_1M_k60_only", None, R1_NEW1, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_1M_k500_only", None, R1_500_1, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r2_k60_only", None, R1_OLD, R2_NEW, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r2_k500_only", None, R1_OLD, R2_500, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r3_2M_k120_ro68", None, R1_OLD, R2_OLD, [("OOS7_RG_k120_r3_soup2", 0.45), ("OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("ABL_r3_2M_k120_ro40", None, R1_OLD, R2_OLD, [("RO40_OOS7_RG_k120_r3_soup2", 0.45), ("RO40_OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("ABL_r3_2M_k500_ro40", None, R1_OLD, R2_OLD, [("OOS7_RG_k500_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("ABL_r3_2M_k500_ro68", None, R1_OLD, R2_OLD, [("RO68_OOS7_RG_k500_r3_soup2", 0.45), ("RO68_OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("ABL_r3_3M_k120_ro40", None, R1_OLD, R2_OLD, [("RO40_OOS7_RG_k120_r3_soup2", 0.35), ("RO40_OOS7_GLA_k120_r3_soup2", 0.45), ("RO40_OOS7_RGM_k120_r3_soup2", 0.20)]),
        ("ABL_r3_3M_k500_ro40", None, R1_OLD, R2_OLD, [("OOS7_RG_k500_r3_soup2", 0.35), ("OOS7_GLA_k500_r3_soup2", 0.45), ("OOS7_RGM_k500_r3_soup2", 0.20)]),

        # 122v6 [1,2,1,2] candidates (Balanced)
        ("C122_k45_2M_r0o", None, R1_NEW2, R2_NEW, [("OOS7_RG_k45_r3_soup2", 0.45), ("OOS7_GLA_k45_r3_soup2", 0.55)]),
        ("C122_k45_ro40_r0n", r0_new, R1_NEW2, R2_NEW, [("RO40_OOS7_RG_k45_r3_soup2", 0.45), ("RO40_OOS7_GLA_k45_r3_soup2", 0.55)]),
        ("C122_k120_ro68_r0n", r0_new, R1_NEW2, R2_NEW, [("OOS7_RG_k120_r3_soup2", 0.45), ("OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("C122_k120_ro40_r0n", r0_new, R1_NEW2, R2_NEW, [("RO40_OOS7_RG_k120_r3_soup2", 0.45), ("RO40_OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("C122_k500_ro40_all", r0_500, R1_500_2, R2_500, [("OOS7_RG_k500_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("C122_k500_ro68_all", r0_500, R1_500_2, R2_500, [("RO68_OOS7_RG_k500_r3_soup2", 0.45), ("RO68_OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("C122_k500_mix012_k60r2", r0_500, R1_500_2, R2_NEW, [("OOS7_RG_k500_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("C122_k500_RG_G120_mix", r0_500, R1_500_2, R2_500, [("OOS7_RG_k500_r3_soup2", 0.45), ("RO40_OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("C122_RG120_G500_mix", r0_500, R1_500_2, R2_500, [("RO40_OOS7_RG_k120_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),

        # 123v6 [1,1,1,3] candidates (3-Family Triad: Unmirrored RG + GLA + Mirrored RG)
        ("C123_k120_ro40_r0n", r0_new, R1_NEW1, R2_NEW, [("RO40_OOS7_RG_k120_r3_soup2", 0.35), ("RO40_OOS7_GLA_k120_r3_soup2", 0.45), ("RO40_OOS7_RGM_k120_r3_soup2", 0.20)]),
        ("C123_k120_30_45_25_ro40", r0_new, R1_NEW1, R2_NEW, [("RO40_OOS7_RG_k120_r3_soup2", 0.30), ("RO40_OOS7_GLA_k120_r3_soup2", 0.45), ("RO40_OOS7_RGM_k120_r3_soup2", 0.25)]),
        ("C123_k500_35_45_20_ro40", r0_500, R1_500_1, R2_500, [("OOS7_RG_k500_r3_soup2", 0.35), ("OOS7_GLA_k500_r3_soup2", 0.45), ("OOS7_RGM_k500_r3_soup2", 0.20)]),
        ("C123_k500_30_45_25_ro40", r0_500, R1_500_1, R2_500, [("OOS7_RG_k500_r3_soup2", 0.30), ("OOS7_GLA_k500_r3_soup2", 0.45), ("OOS7_RGM_k500_r3_soup2", 0.25)]),
        ("C123_k500_ro68_all", r0_500, R1_500_1, R2_500, [("RO68_OOS7_RG_k500_r3_soup2", 0.35), ("RO68_OOS7_GLA_k500_r3_soup2", 0.45), ("RO68_OOS7_RGM_k500_r3_soup2", 0.20)]),
        ("C123_mix_RG500_G120_M500", r0_500, R1_500_1, R2_500, [("OOS7_RG_k500_r3_soup2", 0.35), ("RO40_OOS7_GLA_k120_r3_soup2", 0.45), ("OOS7_RGM_k500_r3_soup2", 0.20)]),

        # 124v6 [1,1,1,2] Fast Reserve candidates
        ("C124_k120_RG_GLA_ro40", r0_new, R1_NEW1, R2_NEW, [("RO40_OOS7_RG_k120_r3_soup2", 0.45), ("RO40_OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("C124_k120_RGM_GLA_ro40", r0_new, R1_NEW1, R2_NEW, [("RO40_OOS7_RGM_k120_r3_soup2", 0.45), ("RO40_OOS7_GLA_k120_r3_soup2", 0.55)]),
        ("C124_k500_RG_GLA_ro40", r0_500, R1_500_1, R2_500, [("OOS7_RG_k500_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("C124_k500_RGM_GLA_ro40", r0_500, R1_500_1, R2_500, [("OOS7_RGM_k500_r3_soup2", 0.45), ("OOS7_GLA_k500_r3_soup2", 0.55)]),
        ("C124_k500_RG_GLA_ro68", r0_500, R1_500_1, R2_500, [("RO68_OOS7_RG_k500_r3_soup2", 0.45), ("RO68_OOS7_GLA_k500_r3_soup2", 0.55)]),

        # Stage-2C Cyclical Warm-Continuation single-regime ablations + FINAL candidates
        ("ABL_r0_e12_only", r0_e12, R1_OLD, R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_2M_e10_only", None, [("OOS7_MC4_k500e10_r1_s96", 0.50), ("OOS7_C4_k500e10_r1_s197", 0.50)], R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r1_1M_e10_only", None, [("OOS7_MC4_k500e10_r1_s96", 1.00)], R2_OLD, [("R1_SPC6_r3b", 0.45), ("R1_SPG4_r3b", 0.55)]),
        ("ABL_r3_2M_e11_65_35", None, R1_OLD, R2_OLD, [("OOS7_RG_k500e11_r3_soup2", 0.65), ("OOS7_GLA_k500e11_r3_s197", 0.35)]),
        ("ABL_r3_3M_e11_triad", None, R1_OLD, R2_OLD, [("OOS7_RG_k500e11_r3_soup2", 0.50), ("OOS7_GLA_k500e11_r3_s197", 0.30), ("OOS7_RGM_k500e10_r3_s96", 0.20)]),
        ("ABL_r3_1M_RG_e11", None, R1_OLD, R2_OLD, [("OOS7_RG_k500e11_r3_soup2", 1.00)]),
        ("C122_FINAL", r0_e12, [("OOS7_MC4_k500e10_r1_s96", 0.50), ("OOS7_C4_k500e10_r1_s197", 0.50)], R2_NEW, [("OOS7_RG_k500e11_r3_soup2", 0.65), ("OOS7_GLA_k500e11_r3_s197", 0.35)]),
        ("C123_FINAL", r0_e12, [("OOS7_MC4_k500e10_r1_s96", 1.00)], R2_NEW, [("OOS7_RG_k500e11_r3_soup2", 0.50), ("OOS7_GLA_k500e11_r3_s197", 0.30), ("OOS7_RGM_k500e10_r3_s96", 0.20)]),
        ("C124_FINAL", r0_e12, [("OOS7_MC4_k500e10_r1_s96", 0.50), ("OOS7_C4_k500e10_r1_s197", 0.50)], R2_NEW, [("OOS7_RG_k500e11_r3_soup2", 1.00)]),
    ]

    built = dict(refs)
    print(f"{'NAME':24s} | {'V2_glob':>8s} {'V2_gnoc1':>8s} {'V2_r3':>8s} {'r3noc1':>8s} {'r3>=300':>8s} | {'V2_r0':>7s} {'V2_r1':>7s} {'V2_r2':>7s} | {'H_glob':>8s} {'H_r3':>8s} {'H_r3QW':>8s}", flush=True)
    print("-" * 126, flush=True)

    for nm in ("OOS_RT174_ref", "OOS_RT183_ref", "PR_2M_OOS_RT190"):
        m = metrics(*built[nm])
        print(f"{nm:24s} | {m[0]:8.5f} {m[1]:8.5f} {m[2]:8.5f} {m[3]:8.5f} {m[4]:8.5f} | {m[5]:7.5f} {m[6]:7.5f} {m[7]:7.5f} | {m[8]:8.5f} {m[9]:8.5f} {m[10]:8.5f}", flush=True)

    for nm, r0p, r1s, r2s, r3s in specs:
        all_n = [n for n, _ in r1s + r2s + r3s]
        if not has_all(all_n) or (r0p is not None and r0p[0] is None):
            print(f"SKIP {nm}", flush=True)
            continue
        ph, pv = build_full(r1s, r2s, r3s, r0_pair=r0p)
        built[nm] = (ph, pv)
        m = metrics(ph, pv)
        print(f"{nm:24s} | {m[0]:8.5f} {m[1]:8.5f} {m[2]:8.5f} {m[3]:8.5f} {m[4]:8.5f} | {m[5]:7.5f} {m[6]:7.5f} {m[7]:7.5f} | {m[8]:8.5f} {m[9]:8.5f} {m[10]:8.5f}", flush=True)

    boot_list = [s.strip() for s in args.boot_names.split(",") if s.strip()]
    if boot_list:
        uid = f"G7B_{os.getpid()}"
        before_moms = set(glob.glob(f"{PV}_mom_*.npy"))
        tags = []
        run_names = ["OOS_RT174_ref", "OOS_RT183_ref", "PR_2M_OOS_RT190"] + [n for n in boot_list if n in built]
        try:
            for nm in run_names:
                tg = f"{uid}_{nm}"
                np.save(f"{PH}T_{tg}.npy", built[nm][0].astype(np.float16))
                np.save(f"{PV}{tg}.npy", built[nm][1].astype(np.float16))
                tags.append(tg)
            ref_tg = tags[0]
            print(f"\n=== GATE 1 PAIRED BOOTSTRAP TR_HOLD (base={ref_tg}) ===", flush=True)
            subprocess.run([PY, "-u", HJ, f"T_{ref_tg}"] + [f"T_{t}" for t in tags[1:]], check=True)
            print(f"\n=== GATE 1 PAIRED BOOTSTRAP V2 (base={ref_tg}) ===", flush=True)
            subprocess.run([PY, "-u", V2J, ref_tg] + tags[1:], check=True)
        finally:
            for tg in tags:
                for fp in (f"{PH}T_{tg}.npy", f"{PV}{tg}.npy"):
                    if os.path.exists(fp):
                        os.remove(fp)
            for fp in set(glob.glob(f"{PV}_mom_*.npy")) - before_moms:
                if os.path.exists(fp):
                    os.remove(fp)


if __name__ == "__main__":
    main()
