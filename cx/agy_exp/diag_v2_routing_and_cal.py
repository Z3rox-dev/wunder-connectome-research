"""V2 Routing, r0 Age-Gated qmix, Multi-Family Convex Blends, and Per-Regime Scale Calibration (V2_even <-> V2_odd CV)."""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, splits, score, Net, predict, FASTSCAN
from agy_exp.eval_wlob4_gate import compute_quote_age_gpu
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4
from agy_exp.models_v5 import WorldLOB5Net
from agy_exp.train_wlob5 import predict_wlob5
from agy_exp.models_v6 import WorldLOB6Net
from agy_exp.train_wlob6 import predict_wlob6
from agy_exp.models_v7 import WorldLOB7Net
from agy_exp.train_wlob7 import predict_wlob7

FASTSCAN[0] = True
SEARCH_DIRS = [
    '/dev/shm/agy_runs',
    '/workspace/cx/agy_exp/runs',
    '/workspace/cx/runs',
    '/dev/shm/agy_w5',
]


def find_ckpt(name):
    for d in SEARCH_DIRS:
        p = os.path.join(d, f'{name}.pt')
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def has_ckpt(name):
    return any(os.path.exists(os.path.join(d, f'{name}.pt')) for d in SEARCH_DIRS)


def pred_model(name, VX, idx, bs=8):
    path = find_ckpt(name)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.pop('arch', 'std')
    if arch == 'wlob7':
        m = WorldLOB7Net(ck['dscale'], **cfg).cuda().eval()
        m.load_state_dict(ck['sd'], strict=True)
        p = predict_wlob7(m, VX, idx, bs=bs, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob6':
        m = WorldLOB6Net(ck['dscale'], **cfg).cuda().eval()
        m.load_state_dict(ck['sd'], strict=True)
        p = predict_wlob6(m, VX, idx, bs=bs, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob5':
        m = WorldLOB5Net(ck['dscale'], **cfg).cuda().eval()
        m.load_state_dict(ck['sd'], strict=True)
        p = predict_wlob5(m, VX, idx, bs=bs, dev='cuda', chunk=2500, amp=True)
    elif arch == 'wlob4':
        m = WorldLOB4Net(ck['dscale'], **cfg).cuda().eval()
        m.load_state_dict(ck['sd'], strict=True)
        p = predict_wlob4(m, VX, idx, bs=bs, dev='cuda', chunk=2500, amp=True)
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda().eval()
        m.load_state_dict(ck['sd'], strict=True)
        p = predict(m, VX, idx, bs=bs * 2, chunk=5000)
    del m
    torch.cuda.empty_cache()
    return p


def wcorr_fast(y, p, m):
    """Exact replica of common.score(y, p, m)[0] on (N, L, 2) tensors."""
    return float(score(y, np.ascontiguousarray(p, dtype=np.float32), m)[0])


def fit_simplex_weights(P_list, y, m, reg_mask, grid_iters=40):
    """Coordinate ascent on non-negative simplex sum(w)=1 for pooled wcorr."""
    k = len(P_list)
    ym = y[reg_mask]
    mm = m[reg_mask]
    Ps = [P[reg_mask] for P in P_list]
    # Start from best single + uniform
    scores_1 = [wcorr_fast(ym, p, mm) for p in Ps]
    best_i = int(np.argmax(scores_1))
    w = np.zeros(k, dtype=np.float64)
    w[best_i] = 1.0
    p_cur = Ps[best_i].copy()
    best_s = scores_1[best_i]
    # Also try uniform start
    w_u = np.ones(k) / k
    p_u = sum(w_u[i] * Ps[i] for i in range(k))
    s_u = wcorr_fast(ym, p_u, mm)
    if s_u > best_s:
        w, p_cur, best_s = w_u, p_u, s_u

    for step in (0.20, 0.10, 0.05, 0.025):
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(k):
                    if i == j or w[j] < step - 1e-9:
                        continue
                    w_try = w.copy()
                    w_try[i] += step
                    w_try[j] = max(0.0, w_try[j] - step)
                    w_try /= w_try.sum()
                    p_try = sum(w_try[q] * Ps[q] for q in range(k))
                    s_try = wcorr_fast(ym, p_try, mm)
                    if s_try > best_s + 1e-7:
                        best_s = s_try
                        w = w_try
                        improved = True
    return w, best_s


def main():
    t0 = time.time()
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], dtype=np.float32)
    VUNIT = np.load(D + 'valid_unit.npy')
    UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
    reg_all = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
    idx = splits()['v2']

    vx = VX[idx]
    vy = np.asarray(VY[idx], dtype=np.float32)
    vm = VM[idx]
    reg = reg_all[idx]

    ages = compute_quote_age_gpu(vx, reg)
    qw = np.where(ages >= 1000, 5.0, np.where(ages >= 300, 3.0, 1.0)).astype(np.float32)
    vm_qw = vm * qw

    # Predict models
    preds = {}
    if all(has_ckpt(f'STQU_s{s}') for s in (96, 197, 300)):
        print('Predicting STQU_3s...', flush=True)
        preds['STQU_3s'] = (
            pred_model('STQU_s96', VX, idx, bs=16)
            + pred_model('STQU_s197', VX, idx, bs=16)
            + pred_model('STQU_s300', VX, idx, bs=16)
        ) / 3.0
    for nm in ['STW7R0_s96', 'STW5T_s96', 'STW6T_s96', 'STW7T_s96', 'STW5GT_s96', 'STW4T_s96']:
        if has_ckpt(nm):
            print(f'Predicting {nm}...', flush=True)
            preds[nm] = pred_model(nm, VX, idx, bs=8)

    names = list(preds.keys())
    P_list = [preds[n] for n in names]
    print(f'Loaded {len(names)} models in {time.time() - t0:.1f}s: {names}\n', flush=True)

    # Single-model summary
    print('=== 1. SINGLE-MODEL V2 SUMMARY (ALL, r0..r3) Unweighted / QuietW ===', flush=True)
    for n in names:
        p = preds[n]
        u_all = wcorr_fast(vy, p, vm)
        q_all = wcorr_fast(vy, p, vm_qw)
        u_r = [wcorr_fast(vy[reg == r], p[reg == r], vm[reg == r]) for r in range(4)]
        q_r = [wcorr_fast(vy[reg == r], p[reg == r], vm_qw[reg == r]) for r in range(4)]
        print(f'{n:12s} | Unw {u_all:.5f} { [round(v,5) for v in u_r] } | QW {q_all:.5f} { [round(v,5) for v in q_r] }', flush=True)

    # Split per-regime into even / odd folds
    ev_mask = np.zeros(len(idx), dtype=bool)
    od_mask = np.zeros(len(idx), dtype=bool)
    for r in range(4):
        ri = np.where(reg == r)[0]
        ev_mask[ri[0::2]] = True
        od_mask[ri[1::2]] = True

    # 2. Honest V2_even <-> V2_odd Per-Regime Convex Blend
    print('\n=== 2. PER-REGIME SIMPLEX BLEND (V2_even <-> V2_odd CV) ===', flush=True)
    P_cv_unw = np.zeros_like(vy)
    P_cv_qw = np.zeros_like(vy)
    for r in range(4):
        rm_ev = (reg == r) & ev_mask
        rm_od = (reg == r) & od_mask
        w_ev, _ = fit_simplex_weights(P_list, vy, vm, rm_ev)
        w_od, _ = fit_simplex_weights(P_list, vy, vm, rm_od)
        P_cv_unw[rm_ev] = sum(w_od[i] * P_list[i][rm_ev] for i in range(len(names)))
        P_cv_unw[rm_od] = sum(w_ev[i] * P_list[i][rm_od] for i in range(len(names)))
        s_cv = wcorr_fast(vy[reg == r], P_cv_unw[reg == r], vm[reg == r])

        wq_ev, _ = fit_simplex_weights(P_list, vy, vm_qw, rm_ev)
        wq_od, _ = fit_simplex_weights(P_list, vy, vm_qw, rm_od)
        P_cv_qw[rm_ev] = sum(wq_od[i] * P_list[i][rm_ev] for i in range(len(names)))
        P_cv_qw[rm_od] = sum(wq_ev[i] * P_list[i][rm_od] for i in range(len(names)))
        sq_cv = wcorr_fast(vy[reg == r], P_cv_qw[reg == r], vm_qw[reg == r])

        w_avg = 0.5 * (w_ev + w_od)
        wq_avg = 0.5 * (wq_ev + wq_od)
        u_str = ', '.join(f'{names[i]}:{w_avg[i]:.2f}' for i in range(len(names)) if w_avg[i] > 0.01)
        q_str = ', '.join(f'{names[i]}:{wq_avg[i]:.2f}' for i in range(len(names)) if wq_avg[i] > 0.01)
        print(f'  r{r}: Unw_CV={s_cv:.5f} [{u_str}] | QW_CV={sq_cv:.5f} [{q_str}]', flush=True)

    print(f'  ==> Combined Per-Regime CV ALL: Unw={wcorr_fast(vy, P_cv_unw, vm):.5f} | QW(from QW weights)={wcorr_fast(vy, P_cv_qw, vm_qw):.5f} | Unw(from QW weights)={wcorr_fast(vy, P_cv_qw, vm):.5f}', flush=True)

    # 3. r0 Age-Gated qmix CV (even <-> odd)
    print('\n=== 3. r0 AGE-GATED qmix CV (V2_even <-> V2_odd) ===', flush=True)
    r0_m = (reg == 0)
    r0_ev = r0_m & ev_mask
    r0_od = r0_m & od_mask
    pairs = []
    if 'STQU_3s' in preds and 'STW5T_s96' in preds:
        pairs.append(('STQU_3s -> STW5T_s96', preds['STQU_3s'], preds['STW5T_s96']))
    if 'STW7R0_s96' in preds and 'STW5T_s96' in preds:
        pairs.append(('STW7R0_s96 -> STW5T_s96', preds['STW7R0_s96'], preds['STW5T_s96']))
    if 'STQU_3s' in preds and 'STW7R0_s96' in preds:
        pairs.append(('STQU_3s -> STW7R0_s96', preds['STQU_3s'], preds['STW7R0_s96']))
        if 'STW5T_s96' in preds:
            p_fast = 0.5 * preds['STQU_3s'] + 0.5 * preds['STW7R0_s96']
            pairs.append(('50QU+50R0 -> STW5T_s96', p_fast, preds['STW5T_s96']))
            p_slow = 0.5 * preds['STW5T_s96'] + 0.5 * preds['STW6T_s96'] if 'STW6T_s96' in preds else preds['STW5T_s96']
            pairs.append(('50QU+50R0 -> 50W5+50W6', p_fast, p_slow))

    a0 = ages[:, :, None]
    for label, pf, ps in pairs:
        def eval_gate(mask, metric_m, lo, hi, wmax):
            g = np.clip((a0[mask] - lo) / max(1.0, hi - lo), 0.0, 1.0) * wmax
            pb = (1.0 - g) * pf[mask] + g * ps[mask]
            return wcorr_fast(vy[mask], pb, metric_m[mask])

        best_ev, best_od = (-1, None), (-1, None)
        for lo in (50, 100, 150, 200, 300):
            for hi in (250, 400, 600, 800, 1000):
                if hi <= lo:
                    continue
                for wmax in (0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0):
                    sev = eval_gate(r0_ev, vm_qw, lo, hi, wmax)
                    if sev > best_ev[0]:
                        best_ev = (sev, (lo, hi, wmax))
                    sod = eval_gate(r0_od, vm_qw, lo, hi, wmax)
                    if sod > best_od[0]:
                        best_od = (sod, (lo, hi, wmax))
        p_gcv = np.zeros_like(vy)
        lo_o, hi_o, w_o = best_od[1]
        g_ev = np.clip((a0[r0_ev] - lo_o) / max(1.0, hi_o - lo_o), 0.0, 1.0) * w_o
        p_gcv[r0_ev] = (1.0 - g_ev) * pf[r0_ev] + g_ev * ps[r0_ev]
        lo_e, hi_e, w_e = best_ev[1]
        g_od = np.clip((a0[r0_od] - hi_e * 0 - lo_e) / max(1.0, hi_e - lo_e), 0.0, 1.0) * w_e
        p_gcv[r0_od] = (1.0 - g_od) * pf[r0_od] + g_od * ps[r0_od]
        su = wcorr_fast(vy[r0_m], p_gcv[r0_m], vm[r0_m])
        sq = wcorr_fast(vy[r0_m], p_gcv[r0_m], vm_qw[r0_m])
        # Also constant best blend on r0
        w_const_ev = max(np.linspace(0, 1, 21), key=lambda w: wcorr_fast(vy[r0_ev], (1-w)*pf[r0_ev]+w*ps[r0_ev], vm_qw[r0_ev]))
        w_const_od = max(np.linspace(0, 1, 21), key=lambda w: wcorr_fast(vy[r0_od], (1-w)*pf[r0_od]+w*ps[r0_od], vm_qw[r0_od]))
        p_ccv = np.zeros_like(vy)
        p_ccv[r0_ev] = (1 - w_const_od) * pf[r0_ev] + w_const_od * ps[r0_ev]
        p_ccv[r0_od] = (1 - w_const_ev) * pf[r0_od] + w_const_ev * ps[r0_od]
        cu = wcorr_fast(vy[r0_m], p_ccv[r0_m], vm[r0_m])
        cq = wcorr_fast(vy[r0_m], p_ccv[r0_m], vm_qw[r0_m])
        print(f'  {label:26s} | Const_CV: Unw={cu:.5f} QW={cq:.5f} (w={w_const_ev:.2f}/{w_const_od:.2f}) | Gate_CV: Unw={su:.5f} QW={sq:.5f} (ev={best_ev[1]}, od={best_od[1]})', flush=True)

    # 4. Per-regime Amplitude Scaling Calibration alpha_r (V2_even <-> V2_odd CV)
    print('\n=== 4. PER-REGIME SCALE CALIBRATION alpha_r (V2_even <-> V2_odd CV) ===', flush=True)
    for base_name, P_base in [('STW5T_s96', preds.get('STW5T_s96')), ('PerReg_CV_Unw', P_cv_unw)]:
        if P_base is None:
            continue
        def opt_alphas(fold_mask, metric_m):
            y_ = vy[fold_mask, WARM:].clip(-CLIP, CLIP)
            m_ = metric_m[fold_mask, WARM:]
            p_ = P_base[fold_mask, WARM:].clip(-CLIP, CLIP)
            rg_ = reg[fold_mask]
            # Per-regime covariance and variance
            # Exact Bayes slope alpha_r = cov_r / var_r normalized so mean(alpha)=1
            al = np.ones(4, dtype=np.float64)
            # Coordinate ascent over alpha_1, alpha_2, alpha_3 with alpha_0 = 1.0
            def eval_al(a_vec):
                sc_vec = a_vec[rg_][:, None, None]
                return float(common.wcorr_np((y_, y_), (p_ * sc_vec, p_ * sc_vec), m_)[0])
            #Wait: compute directly with common.score format (N, L, 2)
            def eval_al_sc(a_vec):
                P_s = P_base[fold_mask].copy()
                P_s *= a_vec[rg_][:, None, None]
                return wcorr_fast(vy[fold_mask], P_s, metric_m[fold_mask])
            best_sc = eval_al_sc(al)
            for step in (0.15, 0.08, 0.04, 0.02, 0.01):
                for _ in range(6):
                    chg = False
                    for r in (0, 1, 2, 3):
                        for dlt in (-step, step):
                            at = al.copy()
                            at[r] = np.clip(at[r] + dlt, 0.5, 1.5)
                            at /= at[0]
                            s_ = eval_al_sc(at)
                            if s_ > best_sc + 1e-7:
                                best_sc = s_
                                al = at
                                chg = True
                    if not chg:
                        break
            return al, best_sc

        al_ev, _ = opt_alphas(ev_mask, vm)
        al_od, _ = opt_alphas(od_mask, vm)
        P_cal = np.zeros_like(P_base)
        P_cal[ev_mask] = P_base[ev_mask] * al_od[reg[ev_mask]][:, None, None]
        P_cal[od_mask] = P_base[od_mask] * al_ev[reg[od_mask]][:, None, None]
        s_raw = wcorr_fast(vy, P_base, vm)
        s_cal = wcorr_fast(vy, P_cal, vm)
        sq_raw = wcorr_fast(vy, P_base, vm_qw)
        sq_cal = wcorr_fast(vy, P_cal, vm_qw)
        # Also print empirical slopes cov_r / var_r relative to r0
        slopes = []
        for r in range(4):
            yr = vy[reg == r, WARM:].clip(-CLIP, CLIP)
            pr = P_base[reg == r, WARM:].clip(-CLIP, CLIP)
            mr = vm[reg == r, WARM:]
            ym_w = (mr * yr).sum() / mr.sum()
            pm_w = (mr * pr).sum() / mr.sum()
            cov = (mr * (yr - ym_w) * (pr - pm_w)).sum()
            varp = (mr * (pr - pm_w) ** 2).sum()
            slopes.append(float(cov / (varp + 1e-12)))
        slopes_rel = [round(v / slopes[0], 4) for v in slopes]
        print(f'  {base_name:14s}: Unw {s_raw:.5f} -> Cal_CV {s_cal:.5f} ({s_cal-s_raw:+.5f}) | '
              f'QW {sq_raw:.5f} -> Cal_CV {sq_cal:.5f} | '
              f'slopes/r0={slopes_rel} | alphas_ev={[round(float(v),3) for v in al_ev]} od={[round(float(v),3) for v in al_od]}', flush=True)


if __name__ == '__main__':
    main()
