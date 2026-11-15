"""Step 3: Strict OOS Study of Dynamic State-Readout (pr_*) on fit_r3 vs v1_r3 (ZERO hold/v2 leak!),
scored on tr_hold (400) + V2 (937, all & noc1) with paired bootstrap (RandomState(5), Bn=1000).
"""
import argparse
import glob
import io
import math
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import subprocess
import sys
import zipfile
import numpy as np

sys.path.insert(0, "/workspace/cx")
os.chdir("/workspace/cx")
from common import load, splits, D

PY = "/venv/main/bin/python"
INF = "/dev/shm/agy_spec/infer_oos_spec.py"
HJ = "/workspace/cx/agy_exp/fx_hj.py"
V2J = "/workspace/cx/agy_exp/eval_v2_agy.py"
PH = "/dev/shm/pred_hold/"
PV = "/dev/shm/pred_v2/"
UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)

FEAT_CACHE = "/dev/shm/agy_day/tmp/pr_feats_oos.npz"


def prefix_feats(X_arr, indices, ns):
    out = np.empty((len(indices), len(ns), 448), dtype=np.float64)
    nmax = max(ns)
    for row_i, seq_idx in enumerate(indices):
        xb = np.nan_to_num(
            np.asarray(X_arr[seq_idx, :nmax], dtype=np.float16).astype(np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        for k, n in enumerate(ns):
            s = xb[:n]
            m = s.mean(axis=0)
            v = np.maximum((s * s).mean(axis=0) - m * m, 0.0)
            dd = np.abs(s[1:] - s[:-1])
            out[row_i, k] = np.concatenate([m, np.sqrt(v), dd.sum(axis=0) / (n - 1), (dd > 1e-6).sum(axis=0) / (n - 1)])
    return out


def get_r3_splits_and_feats():
    os.makedirs("/dev/shm/agy_day/tmp", exist_ok=True)
    sp = splits()
    tu = np.load(D + "train_unit.npy")
    vu = np.load(D + "valid_unit.npy")
    rt = np.argmin(np.abs(tu[:, None] - UNITS[None]), 1)
    rv = np.argmin(np.abs(vu[:, None] - UNITS[None]), 1)

    fit_r3 = np.sort(sp["fit"][rt[sp["fit"]] == 3])
    hold_r3 = np.sort(sp["hold"][rt[sp["hold"]] == 3])
    v1_r3 = np.sort(sp["v1"][rv[sp["v1"]] == 3])
    v2_r3 = np.sort(sp["v2"][rv[sp["v2"]] == 3])

    hold_all = np.sort(sp["hold"])
    v2_all = np.sort(sp["v2"])
    hold_r3_pos = np.flatnonzero(rt[hold_all] == 3)
    v2_r3_pos = np.flatnonzero(rv[v2_all] == 3)

    ns_union = [99, 250, 400, 600, 1000, 1500, 3000, 3500]
    if os.path.exists(FEAT_CACHE):
        Z = np.load(FEAT_CACHE)
        if list(Z["ns_union"]) == ns_union:
            return (dict(Z), fit_r3, hold_r3, v1_r3, v2_r3, hold_r3_pos, v2_r3_pos, rt[hold_all], rv[v2_all])

    TX, _ = load("train")
    VX, _ = load("valid")
    f_fit = prefix_feats(TX, fit_r3, ns_union)
    f_hold = prefix_feats(TX, hold_r3, ns_union)
    f_v1 = prefix_feats(VX, v1_r3, ns_union)
    f_v2 = prefix_feats(VX, v2_r3, ns_union)
    np.savez(
        FEAT_CACHE,
        ns_union=np.array(ns_union, dtype=np.int32),
        f_fit=f_fit, f_hold=f_hold, f_v1=f_v1, f_v2=f_v2,
    )
    Z = {"ns_union": np.array(ns_union, dtype=np.int32), "f_fit": f_fit, "f_hold": f_hold, "f_v1": f_v1, "f_v2": f_v2}
    return (Z, fit_r3, hold_r3, v1_r3, v2_r3, hold_r3_pos, v2_r3_pos, rt[hold_all], rv[v2_all])


def fit_pr_rule(Z, ns, C=0.05, mode="unweighted", n_fit_all=1, n_v_all=1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, log_loss

    ns_u = list(Z["ns_union"])
    cols = [ns_u.index(n) for n in ns]
    Xf = Z["f_fit"][:, cols, :]
    Xv = Z["f_v1"][:, cols, :]
    X = np.concatenate([Xf, Xv], axis=0)
    y = np.concatenate([np.zeros(len(Xf), dtype=np.int32), np.ones(len(Xv), dtype=np.int32)])

    if mode == "prior":
        # Reweight v1 to match valid/train prior if needed
        w0 = np.ones(len(Xf), dtype=np.float64)
        w1 = np.full(len(Xv), (n_v_all / max(len(Xv), 1)) * (len(Xf) / max(n_fit_all, 1)), dtype=np.float64)
        sw = np.concatenate([w0, w1])
    elif mode == "balanced":
        w0 = np.full(len(Xf), 0.5 * len(y) / len(Xf), dtype=np.float64)
        w1 = np.full(len(Xv), 0.5 * len(y) / len(Xv), dtype=np.float64)
        sw = np.concatenate([w0, w1])
    else:
        sw = np.ones(len(y), dtype=np.float64)

    K = len(ns)
    mu = np.zeros((K, 448), dtype=np.float64)
    sd = np.ones((K, 448), dtype=np.float64)
    w = np.zeros((K, 448), dtype=np.float64)
    b = np.zeros((K,), dtype=np.float64)
    cv_stats = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)
    for k in range(K):
        Xk = X[:, k, :]
        oof_p = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in skf.split(Xk, y):
            m = Xk[tr_i].mean(axis=0)
            s = np.maximum(Xk[tr_i].std(axis=0), 1e-6)
            clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
            clf.fit((Xk[tr_i] - m) / s, y[tr_i], sample_weight=sw[tr_i])
            oof_p[va_i] = clf.predict_proba((Xk[va_i] - m) / s)[:, 1]
        auc = roc_auc_score(y, oof_p)
        ll = log_loss(y, oof_p, sample_weight=sw)
        cv_stats.append((ns[k], round(auc, 4), round(ll, 4)))

        m_f = Xk.mean(axis=0)
        s_f = np.maximum(Xk.std(axis=0), 1e-6)
        clf_f = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
        clf_f.fit((Xk - m_f) / s_f, y, sample_weight=sw)
        mu[k] = m_f
        sd[k] = s_f
        w[k] = clf_f.coef_[0]
        b[k] = clf_f.intercept_[0]

    return {"n": list(ns), "mu": mu, "sd": sd, "w": w, "b": b}, cv_stats


def compute_dynamic_w15_matrix(feats, ns_u, rule, thr, temp, L=20000):
    """Exact replica of RT190f/v6 PredictionModel._pr_update step timing:
    [0, 99) -> 0.68 default, [n[k], n[k+1]) -> sel from n[k].
    Returns shape (N_seq, L) float32 of sel in [0, 1] (where w15 = ro0 + (ro1 - ro0)*sel).
    """
    ns = rule["n"]
    cols = [ns_u.index(n) for n in ns]
    F = feats[:, cols, :]
    N_seq = F.shape[0]
    lthr = math.log(thr / (1.0 - thr))
    sel_mat = np.full((N_seq, L), np.nan, dtype=np.float32)  # sentinel nan for <99 -> use 0.68
    for k, n_start in enumerate(ns):
        n_end = ns[k + 1] if (k + 1 < len(ns)) else L
        lg = ((F[:, k, :] - rule["mu"][k]) / rule["sd"][k]) @ rule["w"][k] + rule["b"][k]
        if temp <= 0.0:
            sel = (lg >= lthr).astype(np.float32)
        else:
            s = np.clip((lg - lthr) / temp, -40.0, 40.0)
            sel = (1.0 / (1.0 + np.exp(-s))).astype(np.float32)
        sel_mat[:, n_start:n_end] = sel[:, None]
    return sel_mat


def ensure_calib0(names_and_ckpts):
    to_run = []
    for nm, ck in names_and_ckpts:
        c0 = f"CALIB0_{nm}"
        if not (os.path.exists(f"{PH}T_{c0}.npy") and os.path.exists(f"{PV}{c0}.npy")):
            to_run.append(f"{c0}={ck}")
    if to_run:
        print("Running infer_oos_spec CALIB0 for:", to_run, flush=True)
        subprocess.run([PY, "-u", INF, "--w15", "0.0,0.0,0.0,0.0"] + to_run, check=True)


def run_judges(ref_name, cand_names):
    print("\n=== TR_HOLD JUDGE ===", flush=True)
    subprocess.run([PY, "-u", HJ, f"T_{ref_name}"] + [f"T_{c}" for c in cand_names], check=True)
    print("\n=== V2 JUDGE ===", flush=True)
    subprocess.run([PY, "-u", V2J, ref_name] + cand_names, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect_only", action="store_true")
    args = ap.parse_args()

    Z, fit_r3, hold_r3, v1_r3, v2_r3, hold_r3_pos, v2_r3_pos, r_hold, r_v2 = get_r3_splits_and_feats()
    ns_u = list(Z["ns_union"])
    print(f"Clean split counts r3: fit={len(fit_r3)} v1={len(v1_r3)} | hold={len(hold_r3)} v2={len(v2_r3)}", flush=True)

    # 1. Inspect RT190f shipped pr_* intercepts/CV behavior vs clean fit_r3/v1_r3 fits
    with zipfile.ZipFile("/workspace/submission_RT190f_rt183_r3statereadout_fastk_int8.zip") as zf:
        z190 = np.load(io.BytesIO(zf.read("weights.npz")))
        print("RT190f pr_n:", z190["pr_n"].tolist(), "pr_b:", np.round(z190["pr_b"], 4).tolist(), "pr_ro:", z190["pr_ro"].tolist(), "pr_thr:", z190["pr_thr"].tolist())

    for C in (0.02, 0.05, 0.2, 1.0):
        for mode in ("unweighted", "prior", "balanced"):
            rule, cvs = fit_pr_rule(Z, [99, 400, 1000, 3000], C=C, mode=mode, n_fit_all=len(fit_r3) + len(hold_r3), n_v_all=len(v1_r3) + len(v2_r3))
            # Check rate flagged >= 0.5 on hold_r3 and v2_r3
            s_h = compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule, thr=0.5, temp=0.0)
            s_v = compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule, thr=0.5, temp=0.0)
            rates_h = [round(float(np.mean(s_h[:, n] >= 0.5)), 3) for n in rule["n"]]
            rates_v = [round(float(np.mean(s_v[:, n] >= 0.5)), 3) for n in rule["n"]]
            print(f"fit4k C={C:<4} mode={mode:<10} b={np.round(rule['b'],3).tolist()} cv={cvs} | vflag hold={rates_h} v2={rates_v}")

    for C in (0.02, 0.05, 0.2):
        rule5, cvs5 = fit_pr_rule(Z, [99, 250, 600, 1500, 3500], C=C, mode="unweighted")
        s_h5 = compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule5, thr=0.5, temp=0.0)
        s_v5 = compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule5, thr=0.5, temp=0.0)
        print(f"fit5k C={C:<4} unw b={np.round(rule5['b'],3).tolist()} cv={cvs5} | hold={[round(float(np.mean(s_h5[:,n]>=0.5)),3) for n in rule5['n']]} v2={[round(float(np.mean(s_v5[:,n]>=0.5)),3) for n in rule5['n']]}")

    if args.inspect_only:
        return

    # 2. Load available clean OOS r3 checkpoints with CALIB0 + wref=0.68
    candidates = [
        ("OOS_MC6_hz_kd12_r3_s96", "/dev/shm/agy_day/runs/OOS_MC6_hz_kd12_r3_s96.pt"),
        ("OOS_MC4_hz_kd12_r3_s96", "/dev/shm/agy_day/runs/OOS_MC4_hz_kd12_r3_s96.pt"),
        ("OOS_G4_hz_kd10_r3_s197", "/dev/shm/agy_day/runs/OOS_G4_hz_kd10_r3_s197.pt"),
        ("OOS_G4_hz_kd7_r3_s300", "/dev/shm/agy_day/runs/OOS_G4_hz_kd7_r3_s300.pt"),
    ]
    if os.path.exists("/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96_v6.pt"):
        candidates.append(("OOS_SPC6_r3_kd12_hz_s96_v6", "/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96_v6.pt"))
    elif os.path.exists("/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96.pt"):
        candidates.append(("OOS_SPC6_r3_kd12_hz_s96_v6", "/dev/shm/agy_day/runs/OOS_SPC6_r3_kd12_hz_s96.pt"))
    if os.path.exists("/dev/shm/agy_day/runs/OOS_SPG4_r3_kd22_hz_s197_v6.pt"):
        candidates.append(("OOS_SPG4_r3_kd22_hz_s197_v6", "/dev/shm/agy_day/runs/OOS_SPG4_r3_kd22_hz_s197_v6.pt"))

    avail = [(nm, ck) for nm, ck in candidates if os.path.exists(ck) and os.path.exists(f"{PH}T_{nm}.npy") and os.path.exists(f"{PV}{nm}.npy")]
    assert len(avail) >= 2, f"Need >= 2 completed OOS checkpoints, found {avail}"
    ensure_calib0(avail)

    # Pick clean r3 testbed: DRY_LEGS env override, else if OOS_SPC6_r3_kd12_hz_s96_v6 available use (0.35 SPC6 + 0.45 G4_kd10 + 0.20 MC6), else (0.50 MC6 + 0.50 G4_kd10)
    avail_map = dict(avail)
    dry_legs_env = os.environ.get("DRY_LEGS", "").strip()
    if dry_legs_env:
        legs = []
        for item in dry_legs_env.split(","):
            nm_i, w_i = item.split(":")
            assert nm_i in avail_map, f"DRY_LEGS item {nm_i} missing from {list(avail_map)}"
            legs.append((nm_i, float(w_i)))
    elif "OOS_SPC6_r3_kd12_hz_s96_v6" in avail_map and "OOS_G4_hz_kd10_r3_s197" in avail_map:
        legs = [("OOS_SPC6_r3_kd12_hz_s96_v6", 0.35), ("OOS_G4_hz_kd10_r3_s197", 0.45), ("OOS_MC6_hz_kd12_r3_s96", 0.20)]
    elif "OOS_G4_hz_kd10_r3_s197" in avail_map:
        legs = [("OOS_MC6_hz_kd12_r3_s96", 0.50), ("OOS_G4_hz_kd10_r3_s197", 0.50)]
    else:
        legs = [(nm, 1.0 / len(avail)) for nm, _ in avail[:2]]
    print("\nUsing r3 legs for dynamic readout study:", legs, flush=True)

    # Preload r3 arrays (p0, p68) on hold and v2
    base_h = np.array(np.load(f"{PH}T_OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)
    base_v = np.array(np.load(f"{PV}OOS_RT118_6s.npy", mmap_mode="r"), dtype=np.float32)

    leg_h0 = [np.array(np.load(f"{PH}T_CALIB0_{nm}.npy", mmap_mode="r")[hold_r3_pos], dtype=np.float32) for nm, _ in legs]
    leg_h68 = [np.array(np.load(f"{PH}T_{nm}.npy", mmap_mode="r")[hold_r3_pos], dtype=np.float32) for nm, _ in legs]
    leg_v0 = [np.array(np.load(f"{PV}CALIB0_{nm}.npy", mmap_mode="r")[v2_r3_pos], dtype=np.float32) for nm, _ in legs]
    leg_v68 = [np.array(np.load(f"{PV}{nm}.npy", mmap_mode="r")[v2_r3_pos], dtype=np.float32) for nm, _ in legs]

    rule_4k_001, _ = fit_pr_rule(Z, [99, 400, 1000, 3000], C=0.01, mode="balanced")
    rule_4k_003, _ = fit_pr_rule(Z, [99, 400, 1000, 3000], C=0.03, mode="balanced")
    rule_4k_005, _ = fit_pr_rule(Z, [99, 400, 1000, 3000], C=0.05, mode="balanced")
    rule_4k_pri, _ = fit_pr_rule(Z, [99, 400, 1000, 3000], C=0.03, mode="prior", n_fit_all=len(fit_r3) + len(hold_r3), n_v_all=len(v1_r3) + len(v2_r3))
    rule_5k_003, _ = fit_pr_rule(Z, [99, 250, 600, 1500, 3500], C=0.03, mode="balanced")

    uid = f"D{os.getpid()}_"
    configs = [
        ("DRY_FIX068", rule_4k_003, 0.5, 0.0, [(0.68, 0.68)] * len(legs)),
        ("DRY_BAL_003_t0", rule_4k_003, 0.5, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_BAL_001_t0", rule_4k_001, 0.5, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_BAL_005_t0", rule_4k_005, 0.5, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_PRI_003_t0", rule_4k_pri, 0.5, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_5K_BAL003", rule_5k_003, 0.5, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_SM_075", rule_4k_003, 0.5, 0.75, [(1.00, 0.40)] * len(legs)),
        ("DRY_SM_150", rule_4k_003, 0.5, 1.50, [(1.00, 0.40)] * len(legs)),
        ("DRY_RO_100_035", rule_4k_003, 0.5, 0.0, [(1.00, 0.35)] * len(legs)),
        ("DRY_RO_105_035", rule_4k_003, 0.5, 0.0, [(1.05, 0.35)] * len(legs)),
        ("DRY_RO_110_030", rule_4k_003, 0.5, 0.0, [(1.10, 0.30)] * len(legs)),
        ("DRY_RO_115_025", rule_4k_003, 0.5, 0.0, [(1.15, 0.25)] * len(legs)),
        ("DRY_RO_100_030", rule_4k_003, 0.5, 0.0, [(1.00, 0.30)] * len(legs)),
        ("DRY_THR_060", rule_4k_003, 0.6, 0.0, [(1.00, 0.40)] * len(legs)),
        ("DRY_THR_040", rule_4k_003, 0.4, 0.0, [(1.00, 0.40)] * len(legs)),
    ]
    if len(legs) >= 2:
        # Heterogeneous RG ([1.0, 0.40]) + GLA ([1.10, 0.30]) vs reverse
        ro_het1 = [(1.10, 0.30) if "G4" in nm else (1.00, 0.40) for nm, _ in legs]
        ro_het2 = [(0.90, 0.45) if "G4" in nm else (1.05, 0.35) for nm, _ in legs]
        configs.append(("DRY_HET_GLAspike", rule_4k_003, 0.5, 0.0, ro_het1))
        configs.append(("DRY_HET_RGspike", rule_4k_003, 0.5, 0.0, ro_het2))

    before_mom = set(glob.glob(f"{PV}_mom_*.npy"))
    made = []
    try:
        for raw_name, rule, thr, temp, ro_list in configs:
            cname = f"{uid}{raw_name}"
            sel_h = compute_dynamic_w15_matrix(Z["f_hold"], ns_u, rule, thr, temp)
            sel_v = compute_dynamic_w15_matrix(Z["f_v2"], ns_u, rule, thr, temp)

            acc_h = np.zeros_like(leg_h0[0])
            acc_v = np.zeros_like(leg_v0[0])
            for idx, ((_, wt), (r0, r1)) in enumerate(zip(legs, ro_list)):
                w_h = np.where(np.isnan(sel_h), 0.68, r0 + (r1 - r0) * sel_h)[:, :, None]
                a_h = w_h / 0.68
                acc_h += wt * (leg_h0[idx] + a_h * (leg_h68[idx] - leg_h0[idx]))

                w_v = np.where(np.isnan(sel_v), 0.68, r0 + (r1 - r0) * sel_v)[:, :, None]
                a_v = w_v / 0.68
                acc_v += wt * (leg_v0[idx] + a_v * (leg_v68[idx] - leg_v0[idx]))

            out_h = base_h.copy()
            out_h[hold_r3_pos] = np.clip(acc_h, -2.0, 2.0)
            np.save(f"{PH}T_{cname}.npy", out_h.astype(np.float16))

            out_v = base_v.copy()
            out_v[v2_r3_pos] = np.clip(acc_v, -2.0, 2.0)
            np.save(f"{PV}{cname}.npy", out_v.astype(np.float16))
            made.append(cname)

        base_name = f"{uid}DRY_BAL_003_t0"
        run_judges(base_name, [c for c in made if c != base_name])
    finally:
        for cname in made:
            for fp in (f"{PH}T_{cname}.npy", f"{PV}{cname}.npy"):
                if os.path.exists(fp):
                    os.remove(fp)
        for fp in set(glob.glob(f"{PV}_mom_*.npy")) - before_mom:
            if os.path.exists(fp):
                os.remove(fp)


if __name__ == "__main__":
    main()
