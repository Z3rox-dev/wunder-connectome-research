#!/usr/bin/env python3
"""Complete sealed-vault V1->V2 verification of Undecayed Quote-Episode Physics:
1. Fable's Binary Direction (verso: y0 > y1) Log-Loss Judge (overall & age>150 & r3 NO-c1).
2. Exact L1 Mass-Conservation candidates (q_ret0_ep, pas_imb0_ep, q_ret1_ep) vs [tr_imb0_ep, cum_e1_ep].
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, WARM, CLIP, load, splits, FASTSCAN
from agy_exp.eval_w4m_and_ep_v2 import fast_wpc, boot_diff_wpc, infer_1v_v2

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


@torch.no_grad()
def decode_ep6_gpu(VX, vreg, dev='cuda'):
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location=dev, weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location=dev, weights_only=False)
    L_sl = torch.exp(dv['L'].double())
    cum = torch.cat([torch.zeros(4, 1, device=dev, dtype=torch.float64), torch.cumsum(L_sl, 1)], 1)[:, :-1].contiguous()
    pq = dq['q'].double()
    pA0 = (dq['A0'][0] / dq['nw']).double()
    vA = dv['A'].double()
    c0 = torch.as_tensor(dv['c0'], device=dev).double()
    tG = dq['dvG'].double()
    tQ = dq['dvQ'].double()

    N, T, _ = VX.shape
    e1 = np.zeros((N, T), dtype=np.float32)
    vb0_l1 = np.zeros((N, T), dtype=np.float32)
    va0_l1 = np.zeros((N, T), dtype=np.float32)
    vb1_l1 = np.zeros((N, T), dtype=np.float32)
    va1_l1 = np.zeros((N, T), dtype=np.float32)
    buy0 = np.zeros((N, T), dtype=np.float32)
    sell0 = np.zeros((N, T), dtype=np.float32)
    buy1 = np.zeros((N, T), dtype=np.float32)
    sell1 = np.zeros((N, T), dtype=np.float32)
    evq = np.zeros((N, T), dtype=np.float32)

    for i in range(0, N, 64):
        xb = torch.from_numpy(np.asarray(VX[i:i + 64], dtype=np.float32)).to(dev)
        B = len(xb)
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        evq[i:i + B] = (xc[..., 110] < -5.0).float().cpu().numpy()
        rr = torch.from_numpy(vreg[i:i + B]).long().to(dev)
        xd = xc.double()
        pt = pq[rr][:, None, :].expand(-1, T, -1)
        pc1 = torch.special.ndtr(xd[..., 52:63]) * 99.0
        j1 = pc1.floor().clamp(0, 98).long()
        g0 = torch.gather(pt, 2, j1)
        mb1 = ((g0 + (pc1 - j1) * (torch.gather(pt, 2, j1 + 1) - g0)) @ pA0).round()
        mb1[:, 0] = 0.0
        e1[i:i + B] = mb1.float().cpu().numpy()

        vs = L_sl[rr][:, None, :].expand(-1, T, -1)
        vc = cum[rr][:, None, :].expand(-1, T, -1)
        cc = c0[rr][:, None, None]
        for sd_idx, lo, out_arr in [(0, 22, vb0_l1), (1, 33, va0_l1), (2, 74, vb1_l1), (3, 85, va1_l1)]:
            pcv = torch.special.ndtr(xd[..., lo:lo + 11]) * 99.0
            jv = pcv.floor().clamp(0, 98).long()
            gqv = torch.gather(vc, 2, jv) + (pcv - jv) * torch.gather(vs, 2, jv) + cc
            vv = (gqv @ vA[sd_idx, :, 1]).clamp_min(0.0)
            out_arr[i:i + B] = vv.float().cpu().numpy()

        tt = tG[rr][:, None, :].expand(-1, T, -1)
        for lo_t, b_arr, s_arr in [(48, buy0, sell0), (100, buy1, sell1)]:
            pct = torch.special.ndtr(xd[..., lo_t:lo_t + 4]) * 99.0
            jt = pct.floor().clamp(0, 98).long()
            gt0 = torch.gather(tt, 2, jt)
            dv_r = (gt0 + (pct - jt) * (torch.gather(tt, 2, jt + 1) - gt0)) @ tQ
            b_arr[i:i + B] = dv_r[..., 0].clamp_min(0.0).float().cpu().numpy()
            s_arr[i:i + B] = dv_r[..., 2].clamp_min(0.0).float().cpu().numpy()

    # 6 antisymmetric episode features:
    # 0: tr_imb0_ep  = asinh(cum_b0/init_a0) - asinh(cum_s0/init_b0)
    # 1: cum_e1_ep   = asinh(cum_e1 / 2)
    # 2: tr_imb1_ep  = asinh(cum_b1/init_a1) - asinh(cum_s1/init_b1)
    # 3: q_ret0_ep   = (log2(vb0/init_b0) - log2(va0/init_a0)) / 3
    # 4: pas_imb0_ep = asinh((vb0 - init_b0 + cum_s0)/(init_b0+init_a0)) - asinh((va0 - init_a0 + cum_b0)/(init_b0+init_a0))
    # 5: q_ret1_ep   = (log2(vb1/init_b1) - log2(va1/init_a1)) / 3
    F = np.zeros((N, T - WARM, 6), dtype=np.float32)
    age_c = np.zeros((N, T - WARM), dtype=np.float32)
    cur_age = np.zeros(N, dtype=np.float32)
    init_b0 = vb0_l1[:, 0].copy() + 1.0
    init_a0 = va0_l1[:, 0].copy() + 1.0
    init_b1 = vb1_l1[:, 0].copy() + 1.0
    init_a1 = va1_l1[:, 0].copy() + 1.0
    cum_b0 = np.zeros(N, dtype=np.float32)
    cum_s0 = np.zeros(N, dtype=np.float32)
    cum_b1 = np.zeros(N, dtype=np.float32)
    cum_s1 = np.zeros(N, dtype=np.float32)
    cum_e1 = np.zeros(N, dtype=np.float32)

    for t in range(T):
        rst = (evq[:, t] > 0.5) if t > 0 else np.ones(N, dtype=bool)
        cur_age = np.where(rst, 0.0, cur_age + 1.0)
        vb0 = vb0_l1[:, t] + 1.0
        va0 = va0_l1[:, t] + 1.0
        vb1 = vb1_l1[:, t] + 1.0
        va1 = va1_l1[:, t] + 1.0
        init_b0 = np.where(rst, vb0, init_b0)
        init_a0 = np.where(rst, va0, init_a0)
        init_b1 = np.where(rst, vb1, init_b1)
        init_a1 = np.where(rst, va1, init_a1)
        cum_b0 = np.where(rst, buy0[:, t], cum_b0 + buy0[:, t])
        cum_s0 = np.where(rst, sell0[:, t], cum_s0 + sell0[:, t])
        cum_b1 = np.where(rst, buy1[:, t], cum_b1 + buy1[:, t])
        cum_s1 = np.where(rst, sell1[:, t], cum_s1 + sell1[:, t])
        cum_e1 = np.where(rst, 0.0, cum_e1 + e1[:, t])
        if t >= WARM:
            k = t - WARM
            age_c[:, k] = cur_age
            F[:, k, 0] = np.clip(np.arcsinh(cum_b0 / init_a0) - np.arcsinh(cum_s0 / init_b0), -4.0, 4.0)
            F[:, k, 1] = np.clip(np.arcsinh(cum_e1 / 2.0), -4.0, 4.0)
            F[:, k, 2] = np.clip(np.arcsinh(cum_b1 / init_a1) - np.arcsinh(cum_s1 / init_b1), -4.0, 4.0)
            F[:, k, 3] = np.clip((np.log2(vb0 / init_b0) - np.log2(va0 / init_a0)) / 3.0, -4.0, 4.0)
            tot0 = init_b0 + init_a0
            F[:, k, 4] = np.clip(
                np.arcsinh((vb0 - init_b0 + cum_s0) / tot0) - np.arcsinh((va0 - init_a0 + cum_b0) / tot0),
                -4.0, 4.0
            )
            F[:, k, 5] = np.clip((np.log2(vb1 / init_b1) - np.log2(va1 / init_a1)) / 3.0, -4.0, 4.0)
    return F, age_c


def fit_logreg_newton(X, y, l2=10.0, n_iter=12):
    w = np.zeros(X.shape[1], dtype=np.float64)
    for _ in range(n_iter):
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + l2 * w
        g[0] -= l2 * w[0]
        wt = p * (1.0 - p) + 1e-6
        H = (X * wt[:, None]).T @ X + l2 * np.eye(X.shape[1])
        H[0, 0] -= l2
        w -= np.linalg.solve(H, g)
    return w


def boot_seq_logloss(seq_ids, n_seqs, ll_base, ll_new, n_boot=500, seed=42):
    cnt = np.bincount(seq_ids, minlength=n_seqs).astype(np.float64)
    sb = np.bincount(seq_ids, weights=ll_base, minlength=n_seqs)
    sn = np.bincount(seq_ids, weights=ll_new, minlength=n_seqs)
    pt = (sn.sum() - sb.sum()) / max(cnt.sum(), 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seqs, size=(n_boot, n_seqs))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ib = idx[b]
        c_ = cnt[ib].sum()
        diffs[b] = (sn[ib].sum() - sb[ib].sum()) / max(c_, 1.0)
    return float(pt), float(diffs.mean()), float(diffs.std())


def main():
    VX, VY_raw = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:, WARM:], dtype=np.float32)
    VY = np.clip(np.asarray(VY_raw[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    vclust = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1_idx, v2_idx = sp['v1'], sp['v2']

    F6, age_c = decode_ep6_gpu(VX, vreg, dev='cuda')
    w_age = np.clip((age_c - 150.0) / 300.0, 0.0, 1.0)
    F6_g = F6 * w_age[..., None]

    TQU = np.clip(np.asarray(np.load('/dev/shm/valid_tchTQU.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    print('\n=== 1. FABLE BINARY DIRECTION (verso: y0 > y1) LOG-LOSS JUDGE (FIT V1 -> ZERO-SHOT V2, TQU BASE) ===', flush=True)
    for r_target, r_name in [(3, 'r3 ALL'), (0, 'r0 ALL'), (1, 'r1 ALL'), (2, 'r2 ALL')]:
        for age_min, age_lbl in [(0, 'ALL rows'), (150, 'age > 150')]:
            v1_r = v1_idx[vreg[v1_idx] == r_target]
            m1 = (VM[v1_r] > 0.5) & (np.abs(VY[v1_r, :, 0] - VY[v1_r, :, 1]) > 1e-4) & ((age_c[v1_r] > age_min) if age_min > 0 else True)
            p1_d = (TQU[v1_r, :, 0] - TQU[v1_r, :, 1])[m1].astype(np.float64)
            p1_s = (TQU[v1_r, :, 0] + TQU[v1_r, :, 1])[m1].astype(np.float64)
            wa1 = w_age[v1_r][m1].astype(np.float64)
            y1_bin = (VY[v1_r, :, 0][m1] > VY[v1_r, :, 1][m1]).astype(np.float64)
            f1 = F6_g[v1_r][m1].astype(np.float64)

            Xb1 = np.column_stack([np.ones_like(p1_d), p1_d, p1_d * wa1, p1_s])
            wb = fit_logreg_newton(Xb1, y1_bin, l2=20.0)

            subs = [(r_name, v2_idx[vreg[v2_idx] == r_target])]
            if r_target == 3:
                subs.append(('r3 NO-c1', v2_idx[(vreg[v2_idx] == 3) & (vclust[v2_idx] != 1)]))
            for sub_name, v2_sub in subs:
                m2 = (VM[v2_sub] > 0.5) & (np.abs(VY[v2_sub, :, 0] - VY[v2_sub, :, 1]) > 1e-4) & ((age_c[v2_sub] > age_min) if age_min > 0 else True)
                if m2.sum() < 200:
                    continue
                seq_local = np.broadcast_to(np.arange(len(v2_sub))[:, None], m2.shape)[m2]
                p2_d = (TQU[v2_sub, :, 0] - TQU[v2_sub, :, 1])[m2].astype(np.float64)
                p2_s = (TQU[v2_sub, :, 0] + TQU[v2_sub, :, 1])[m2].astype(np.float64)
                wa2 = w_age[v2_sub][m2].astype(np.float64)
                y2_bin = (VY[v2_sub, :, 0][m2] > VY[v2_sub, :, 1][m2]).astype(np.float64)
                f2 = F6_g[v2_sub][m2].astype(np.float64)

                Xb2 = np.column_stack([np.ones_like(p2_d), p2_d, p2_d * wa2, p2_s])
                zb = np.clip(Xb2 @ wb, -20.0, 20.0)
                llb = np.logaddexp(0.0, zb) - y2_bin * zb

                for cols, cname in [([0, 1], 'tr0+e1'), ([0, 1, 3], 'tr0+e1+qret0'), ([0, 1, 4], 'tr0+e1+pas0'), ([0, 1, 2, 3, 4, 5], 'all6')]:
                    Xn1 = np.column_stack([Xb1, f1[:, cols]])
                    wn = fit_logreg_newton(Xn1, y1_bin, l2=50.0)
                    Xn2 = np.column_stack([Xb2, f2[:, cols]])
                    zn = np.clip(Xn2 @ wn, -20.0, 20.0)
                    lln = np.logaddexp(0.0, zn) - y2_bin * zn
                    pt, bm, bs = boot_seq_logloss(seq_local, len(v2_sub), llb, lln)
                    if cols == [0, 1] or (r_target == 3 and age_min == 150):
                        print(f'  {sub_name:<10} {age_lbl:<9} [{cname:<12}] n={len(y2_bin):6d} | base_LL={llb.mean():.5f} | dLL={pt:+.5f} (boot {bm:+.5f}+-{bs:.5f}, z={bm/max(bs,1e-9):+.2f})', flush=True)

    print('\n=== 2. SEALED-VAULT V2 STUDENT WCORR COMPARISON OF FEATURE SUBSETS ===', flush=True)
    p_r0 = infer_1v_v2(VX, v2_idx, vreg, ['STQU_s96'], [1.0])
    p_r12 = infer_1v_v2(VX, v2_idx, vreg, ['STW4M_s96', 'STW4MT_s96'], [0.60, 0.40])
    p_r3 = infer_1v_v2(VX, v2_idx, vreg, ['STW4T_s96', 'STW2C_s96'], [0.55, 0.45])
    P_stu = np.zeros_like(p_r0)
    r_v2 = vreg[v2_idx]
    P_stu[r_v2 == 0] = p_r0[r_v2 == 0]
    P_stu[(r_v2 == 1) | (r_v2 == 2)] = p_r12[(r_v2 == 1) | (r_v2 == 2)]
    P_stu[r_v2 == 3] = p_r3[r_v2 == 3]

    qw = np.where(age_c >= 1000, 5.0, np.where(age_c >= 300, 3.0, 1.0)).astype(np.float32)
    tw_mult = qw * np.where(vreg[:, None] == 3, 1.4, 1.0).astype(np.float32)
    VM_tw = VM * tw_mult

    y1, m1_s, p1 = VY[v1_idx], VM[v1_idx], TQU[v1_idx]
    for cols, cname in [
        ([0, 1], 'tr0+e1'),
        ([0, 1, 3], 'tr0+e1+qret0'),
        ([0, 1, 4], 'tr0+e1+pas0'),
        ([0, 1, 3, 5], 'tr0+e1+qret01'),
        ([0, 1, 2, 3, 4, 5], 'all6'),
    ]:
        P_new = P_stu.copy()
        for r in [0, 1, 3]:
            mr = (vreg[v1_idx] == r)
            F1_r = F6_g[v1_idx][mr][..., cols]
            res_tr = (y1[mr] - p1[mr]).reshape(-1)
            w_tr = (m1_s[mr, :, None] * np.abs(y1[mr])).reshape(-1)
            keep = w_tr > 1e-6
            wk = w_tr[keep].astype(np.float64)
            f_ = F1_r.reshape(-1, len(cols))
            X_ = np.stack([f_, -f_], axis=1).reshape(-1, len(cols))[keep].astype(np.float64)
            A = (X_ * wk[:, None]).T @ X_ + 500.0 * np.eye(len(cols))
            b = (X_ * wk[:, None]).T @ res_tr[keep].astype(np.float64)
            beta = np.linalg.solve(A, b)

            mr2 = (r_v2 == r)
            F2_r = F6_g[v2_idx][mr2][..., cols]
            d = (F2_r @ beta.astype(np.float32))
            P_new[mr2, :, 0] = np.clip(P_new[mr2, :, 0] + d, -CLIP, CLIP)
            P_new[mr2, :, 1] = np.clip(P_new[mr2, :, 1] - d, -CLIP, CLIP)

        du = fast_wpc(VY[v2_idx], P_new, VM[v2_idx]) - fast_wpc(VY[v2_idx], P_stu, VM[v2_idx])
        dt = fast_wpc(VY[v2_idx], P_new, VM_tw[v2_idx]) - fast_wpc(VY[v2_idx], P_stu, VM_tw[v2_idx])
        mr3_nc1 = (r_v2 == 3) & (vclust[v2_idx] != 1)
        dnc1_u = fast_wpc(VY[v2_idx][mr3_nc1], P_new[mr3_nc1], VM[v2_idx][mr3_nc1]) - fast_wpc(VY[v2_idx][mr3_nc1], P_stu[mr3_nc1], VM[v2_idx][mr3_nc1])
        dnc1_t = fast_wpc(VY[v2_idx][mr3_nc1], P_new[mr3_nc1], VM_tw[v2_idx][mr3_nc1]) - fast_wpc(VY[v2_idx][mr3_nc1], P_stu[mr3_nc1], VM_tw[v2_idx][mr3_nc1])
        b_tw, s_tw = boot_diff_wpc(VY[v2_idx], P_new, P_stu, VM_tw[v2_idx], n_boot=400)
        print(f'  [{cname:<15}] ALL_Unw:{du:+.5f} | ALL_TW:{dt:+.5f} (boot {b_tw:+.5f}+-{s_tw:.5f}) | r3noc1_Unw:{dnc1_u:+.5f} r3noc1_TW:{dnc1_t:+.5f}', flush=True)


if __name__ == '__main__':
    main()
