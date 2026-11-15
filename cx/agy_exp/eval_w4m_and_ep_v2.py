"""1. Out-of-fold audit of WL4MXF (WL4MV1<->WL4MV2) vs W3XF and CTF per regime & quote-age cell.
2. Sealed-Vault Unseen-V2 Student Test: fits 2 scalar episode betas (tr_imb0_ep, cum_e1_evq)
   STRICTLY on V1 (CTF V1-fold), then applies ZERO-SHOT to unseen-V2 student predictions
   (STQU_s96 on r0, 0.60 STW4M_s96 + 0.40 STW4MT_s96 on r1/r2, 0.55 STW4T_s96 + 0.45 STW2C_s96 on r3)
   with sequence-level bootstrap standard error!
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, WARM, CLIP, load, splits, FASTSCAN
from agy_exp.mix_super_v4 import load_member, forward_one

FASTSCAN[0] = True
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)


def fast_wpc(y, p, m):
    total = 0.0
    for k in range(2):
        yk = y[..., k]
        pk = p[..., k]
        wk = m * np.abs(yk)
        sw = wk.sum(dtype=np.float64)
        if sw <= 0:
            continue
        my = (wk * yk).sum(dtype=np.float64) / sw
        mp = (wk * pk).sum(dtype=np.float64) / sw
        dy = yk - my
        dp = pk - mp
        cov = (wk * dy * dp).sum(dtype=np.float64)
        vy = (wk * dy * dy).sum(dtype=np.float64)
        vp = (wk * dp * dp).sum(dtype=np.float64)
        total += cov / np.sqrt(vy * vp + 1e-30)
    return 0.5 * total


def boot_diff_wpc(y, p_new, p_base, m, n_boot=400, seed=42):
    """Fast sequence-level bootstrap via sufficient statistics per sequence."""
    N = y.shape[0]
    rng = np.random.default_rng(seed)
    # Precompute per-seq sums for k=0,1: sw, wy, wp, wy2, wp2, wyp for both base and new
    def seq_stats(p):
        st = np.zeros((2, N, 6), dtype=np.float64)
        for k in range(2):
            yk = y[..., k].astype(np.float64)
            pk = p[..., k].astype(np.float64)
            wk = (m * np.abs(yk)).astype(np.float64)
            st[k, :, 0] = wk.sum(axis=1)
            st[k, :, 1] = (wk * yk).sum(axis=1)
            st[k, :, 2] = (wk * pk).sum(axis=1)
            st[k, :, 3] = (wk * yk * yk).sum(axis=1)
            st[k, :, 4] = (wk * pk * pk).sum(axis=1)
            st[k, :, 5] = (wk * yk * pk).sum(axis=1)
        return st

    sb = seq_stats(p_base)
    sn = seq_stats(p_new)

    def corr_from_agg(agg):
        tot = 0.0
        for k in range(2):
            sw, wy, wp, wy2, wp2, wyp = agg[k]
            my = wy / sw
            mp = wp / sw
            cov = wyp - sw * my * mp
            vy = wy2 - sw * my * my
            vp = wp2 - sw * mp * mp
            tot += cov / np.sqrt(max(vy * vp, 1e-30))
        return 0.5 * tot

    idx = rng.integers(0, N, size=(n_boot, N))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ib = idx[b]
        diffs[b] = corr_from_agg(sn[:, ib, :].sum(axis=1)) - corr_from_agg(sb[:, ib, :].sum(axis=1))
    return float(diffs.mean()), float(diffs.std())


@torch.no_grad()
def decode_ep_gpu(VX, vreg, dev='cuda'):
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

    F = np.zeros((N, T - WARM, 3), dtype=np.float32)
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
        init_b0 = np.where(rst, vb0_l1[:, t] + 1.0, init_b0)
        init_a0 = np.where(rst, va0_l1[:, t] + 1.0, init_a0)
        init_b1 = np.where(rst, vb1_l1[:, t] + 1.0, init_b1)
        init_a1 = np.where(rst, va1_l1[:, t] + 1.0, init_a1)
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
    return F, age_c


@torch.no_grad()
def infer_1v_v2(VX, v2_idx, vreg, names, weights):
    mods = [load_member(n) for n in names]
    out = np.zeros((len(v2_idx), L - WARM, 2), dtype=np.float32)
    for i in range(0, len(v2_idx), 24):
        sub = v2_idx[i:i + 24]
        x = torch.from_numpy(np.asarray(VX[sub], dtype=np.float32)).cuda()
        r_t = torch.from_numpy(vreg[sub]).long().cuda()
        p = torch.zeros(len(sub), L, 2, device='cuda', dtype=torch.float32)
        for (arch, m), w in zip(mods, weights):
            p = p + w * forward_one(arch, m, x, r_t)
        out[i:i + len(sub)] = p[:, WARM:].cpu().numpy()
    del mods
    torch.cuda.empty_cache()
    return np.clip(out, -CLIP, CLIP)


def main():
    t0 = time.time()
    VX, VY = load('valid')
    VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:, WARM:], dtype=np.float32)
    Y = np.clip(np.asarray(VY[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
    vcl = np.load(D + 'lt_cluster_valid.npy')
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']

    F, age = decode_ep_gpu(VX, vreg)
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    rw = np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)
    MW = VM * qw * rw
    print(f'GPU decode done in {time.time()-t0:.1f}s', flush=True)

    CTF = np.clip(np.asarray(np.load('/dev/shm/cl_r/valid_tchCTF.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    w_gate = np.clip((age - 150.0) / 300.0, 0.0, 1.0).astype(np.float32)
    Fg = F * w_gate[:, :, None]

    # 1. Cluster check (c0, c1, c2, r3noc1) on OOF V1<->V2 CTF!
    print('\n=== 1. CLUSTER CHECK (r3noc1, c0, c1, c2) ON OOF CTF (V1 <-> V2) ===', flush=True)
    P_ctf_ep = CTF.copy()
    for src, dst in [(v1, v2), (v2, v1)]:
        for r in [0, 1, 3]:
            ir_s = src[vreg[src] == r]
            y_tr = Y[ir_s]
            p_tr = CTF[ir_s]
            res_tr = (y_tr - p_tr).reshape(-1)
            w_tr = (VM[ir_s, :, None] * np.abs(y_tr)).reshape(-1)
            keep = w_tr > 1e-6
            wk = w_tr[keep].astype(np.float64)
            rk = res_tr[keep].astype(np.float64)
            X_tr = np.stack([
                np.stack([Fg[ir_s, :, 0], -Fg[ir_s, :, 0]], axis=-1).reshape(-1)[keep],
                np.stack([Fg[ir_s, :, 1], -Fg[ir_s, :, 1]], axis=-1).reshape(-1)[keep],
            ], axis=1).astype(np.float64)
            beta = np.linalg.solve((X_tr.T * wk) @ X_tr + np.diag([400.0, 400.0]), (X_tr.T * wk) @ rk)
            ir_d = dst[vreg[dst] == r]
            dlt = beta[0] * np.stack([Fg[ir_d, :, 0], -Fg[ir_d, :, 0]], axis=-1) + beta[1] * np.stack([Fg[ir_d, :, 1], -Fg[ir_d, :, 1]], axis=-1)
            P_ctf_ep[ir_d] = np.clip(CTF[ir_d] + dlt, -CLIP, CLIP).astype(np.float32)

    for sl_nm, mask_seq in [
        ('ALL valid', np.ones(len(VX), dtype=bool)),
        ('r3 ALL', vreg == 3),
        ('r3 NO-c1 (c0+c2)', (vreg == 3) & (vcl != 1)),
        ('r3 c0', (vreg == 3) & (vcl == 0)),
        ('r3 c1', (vreg == 3) & (vcl == 1)),
        ('r3 c2', (vreg == 3) & (vcl == 2)),
    ]:
        u0 = fast_wpc(Y[mask_seq], CTF[mask_seq], VM[mask_seq])
        u1 = fast_wpc(Y[mask_seq], P_ctf_ep[mask_seq], VM[mask_seq])
        q0 = fast_wpc(Y[mask_seq], CTF[mask_seq], MW[mask_seq])
        q1 = fast_wpc(Y[mask_seq], P_ctf_ep[mask_seq], MW[mask_seq])
        bm_u, bsd_u = boot_diff_wpc(Y[mask_seq], P_ctf_ep[mask_seq], CTF[mask_seq], VM[mask_seq])
        bm_q, bsd_q = boot_diff_wpc(Y[mask_seq], P_ctf_ep[mask_seq], CTF[mask_seq], MW[mask_seq])
        print(f'  {sl_nm:18s} | Unw: {u0:.5f}->{u1:.5f} ({u1-u0:+.5f}, boot {bm_u:+.5f}+-{bsd_u:.5f}) | TW: {q0:.5f}->{q1:.5f} ({q1-q0:+.5f}, boot {bm_q:+.5f}+-{bsd_q:.5f})', flush=True)

    # 2. Sealed-Vault Unseen-V2 Student Evaluation!
    print('\n=== 2. SEALED-VAULT UNSEEN-V2 STUDENT TEST (V1-fit ONLY -> ZERO-SHOT ON V2!) ===', flush=True)
    P_stu_v2 = np.zeros((len(v2), L - WARM, 2), dtype=np.float32)
    m0 = vreg[v2] == 0
    m12 = np.isin(vreg[v2], [1, 2])
    m3 = vreg[v2] == 3
    P_stu_v2[m0] = infer_1v_v2(VX, v2[m0], vreg, ['STQU_s96'], [1.0])
    P_stu_v2[m12] = infer_1v_v2(VX, v2[m12], vreg, ['STW4M_s96', 'STW4MT_s96'], [0.60, 0.40])
    P_stu_v2[m3] = infer_1v_v2(VX, v2[m3], vreg, ['STW4T_s96', 'STW2C_s96'], [0.55, 0.45])

    Y_v2 = Y[v2]
    M_v2 = VM[v2]
    MW_v2 = MW[v2]
    age_v2 = age[v2]
    r_v2 = vreg[v2]
    cl_v2 = vcl[v2]
    m3_noc1 = (r_v2 == 3) & (cl_v2 != 1)
    m3_c0 = (r_v2 == 3) & (cl_v2 == 0)
    m3_c2 = (r_v2 == 3) & (cl_v2 == 2)

    print(f'  Base Stu V2: ALL_Unw={fast_wpc(Y_v2, P_stu_v2, M_v2):.5f} ALL_TW={fast_wpc(Y_v2, P_stu_v2, MW_v2):.5f} r3={fast_wpc(Y_v2[m3], P_stu_v2[m3], M_v2[m3]):.5f} r3noc1={fast_wpc(Y_v2[m3_noc1], P_stu_v2[m3_noc1], M_v2[m3_noc1]):.5f}', flush=True)

    # Fit PURE ADDITIVE RESIDUAL (beta_p = 1.0 fixed!) STRICTLY on V1 using CTF[v1] vs Y[v1]!
    for cfg_nm, feat_idx, reg_apply, l2_pen in [
        ('PURE-RES tr0+e1 (r3, l2=400)', [0, 1], [3], 400.0),
        ('PURE-RES tr0+e1+tr1 (r3, l2=500)', [0, 1, 2], [3], 500.0),
        ('PURE-RES tr0+e1 (r0+r1+r3, l2=500)', [0, 1], [0, 1, 3], 500.0),
    ]:
        P_new_v2 = P_stu_v2.copy()
        beta_log = []
        for r in reg_apply:
            ir_v1 = v1[vreg[v1] == r]
            y_tr = Y[ir_v1]
            res_tr = (y_tr - CTF[ir_v1]).reshape(-1)
            w_tr = (VM[ir_v1, :, None] * np.abs(y_tr)).reshape(-1)
            keep = w_tr > 1e-6
            w_k = w_tr[keep].astype(np.float64)
            r_k = res_tr[keep].astype(np.float64)
            cols = [np.stack([Fg[ir_v1, :, j], -Fg[ir_v1, :, j]], axis=-1).reshape(-1)[keep].astype(np.float64) for j in feat_idx]
            X_tr = np.stack(cols, axis=1)
            beta = np.linalg.solve((X_tr.T * w_k) @ X_tr + np.diag([l2_pen] * len(feat_idx)), (X_tr.T * w_k) @ r_k)
            beta_log.append(f'r{r}:' + ','.join(f'{b:+.4f}' for b in beta))

            sel_v2 = (r_v2 == r)
            ir_v2 = v2[sel_v2]
            out_v2 = P_stu_v2[sel_v2].astype(np.float64)
            for k, j in enumerate(feat_idx):
                fj0 = Fg[ir_v2, :, j]
                out_v2 = out_v2 + beta[k] * np.stack([fj0, -fj0], axis=-1)
            P_new_v2[sel_v2] = np.clip(out_v2, -CLIP, CLIP).astype(np.float32)

        du_all = fast_wpc(Y_v2, P_new_v2, M_v2) - fast_wpc(Y_v2, P_stu_v2, M_v2)
        dq_all = fast_wpc(Y_v2, P_new_v2, MW_v2) - fast_wpc(Y_v2, P_stu_v2, MW_v2)
        du_r3 = fast_wpc(Y_v2[m3], P_new_v2[m3], M_v2[m3]) - fast_wpc(Y_v2[m3], P_stu_v2[m3], M_v2[m3])
        dq_r3 = fast_wpc(Y_v2[m3], P_new_v2[m3], MW_v2[m3]) - fast_wpc(Y_v2[m3], P_stu_v2[m3], MW_v2[m3])
        du_nc1 = fast_wpc(Y_v2[m3_noc1], P_new_v2[m3_noc1], M_v2[m3_noc1]) - fast_wpc(Y_v2[m3_noc1], P_stu_v2[m3_noc1], M_v2[m3_noc1])
        dq_nc1 = fast_wpc(Y_v2[m3_noc1], P_new_v2[m3_noc1], MW_v2[m3_noc1]) - fast_wpc(Y_v2[m3_noc1], P_stu_v2[m3_noc1], MW_v2[m3_noc1])
        du_c0 = fast_wpc(Y_v2[m3_c0], P_new_v2[m3_c0], M_v2[m3_c0]) - fast_wpc(Y_v2[m3_c0], P_stu_v2[m3_c0], M_v2[m3_c0])
        du_c2 = fast_wpc(Y_v2[m3_c2], P_new_v2[m3_c2], M_v2[m3_c2]) - fast_wpc(Y_v2[m3_c2], P_stu_v2[m3_c2], M_v2[m3_c2])
        bm_u, bsd_u = boot_diff_wpc(Y_v2, P_new_v2, P_stu_v2, M_v2)
        bm_q, bsd_q = boot_diff_wpc(Y_v2, P_new_v2, P_stu_v2, MW_v2)
        bm_nc1, bsd_nc1 = boot_diff_wpc(Y_v2[m3_noc1], P_new_v2[m3_noc1], P_stu_v2[m3_noc1], MW_v2[m3_noc1])

        mc0 = M_v2[m3] * (age_v2[m3] < 300)
        mc1 = M_v2[m3] * ((age_v2[m3] >= 300) & (age_v2[m3] < 1000))
        mc2 = M_v2[m3] * (age_v2[m3] >= 1000)
        dc0 = fast_wpc(Y_v2[m3], P_new_v2[m3], mc0) - fast_wpc(Y_v2[m3], P_stu_v2[m3], mc0)
        dc1 = fast_wpc(Y_v2[m3], P_new_v2[m3], mc1) - fast_wpc(Y_v2[m3], P_stu_v2[m3], mc1)
        dc2 = fast_wpc(Y_v2[m3], P_new_v2[m3], mc2) - fast_wpc(Y_v2[m3], P_stu_v2[m3], mc2)
        print(f'  [{cfg_nm:34s}]', flush=True)
        print(f'    ALL_Unw: {du_all:+.5f} (boot {bm_u:+.5f}+-{bsd_u:.5f}) | ALL_TW: {dq_all:+.5f} (boot {bm_q:+.5f}+-{bsd_q:.5f})', flush=True)
        print(f'    r3_Unw : {du_r3:+.5f} | r3_TW: {dq_r3:+.5f} | r3noc1_Unw:{du_nc1:+.5f} r3noc1_TW:{dq_nc1:+.5f} (boot {bm_nc1:+.5f}+-{bsd_nc1:.5f}) | c0:{du_c0:+.5f} c2:{du_c2:+.5f}', flush=True)
        print(f'    r3 age : <300:{dc0:+.5f} 300-1k:{dc1:+.5f} >=1000:{dc2:+.5f} | V1 betas: {" | ".join(beta_log)}', flush=True)


if __name__ == '__main__':
    main()
