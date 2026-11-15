"""Exact feature-by-feature & fold-by-fold (V1->V2 and V2->V1) ablation of causal microstructural residuals
on top of Super-Teacher CT (and per quote-age cell <300, 300-1000, >=1000).
"""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from common import splits, wcorr_np, WARM, CLIP


def wpc_pair(Y_s, P_s, M_s):
    return 0.5 * sum(wcorr_np(Y_s[..., k].ravel(), P_s[..., k].ravel(), M_s.ravel()) for k in range(2))


def decode_fast(VX, vreg):
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)

    L = torch.exp(dv['L'].double())
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(L, 1)], 1)[:, :-1].contiguous()
    pq = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    vA = dv['A'].double()
    c0 = torch.as_tensor(dv['c0']).double()
    tG = dq['dvG'].double()
    tQ = dq['dvQ'].double()

    N, T, _ = VX.shape
    e0_out = np.zeros((N, T), dtype=np.float32)
    e1_out = np.zeros((N, T), dtype=np.float32)
    vb0_out = np.zeros((N, T, 2), dtype=np.float32)
    va0_out = np.zeros((N, T, 2), dtype=np.float32)
    buy_out = np.zeros((N, T), dtype=np.float32)
    sell_out = np.zeros((N, T), dtype=np.float32)
    evq_out = np.zeros((N, T), dtype=np.float32)

    for i in range(0, N, 64):
        xb = torch.from_numpy(np.asarray(VX[i:i + 64], dtype=np.float32))
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        evq_out[i:i + len(xb)] = (xc[..., 110] < -5.0).float().numpy()
        rr = torch.from_numpy(vreg[i:i + len(xb)]).long()
        xd = xc.double()

        pt = pq[rr][:, None, :].expand(-1, T, -1)
        for lo, out_e in [(0, e0_out), (52, e1_out)]:
            pc = torch.special.ndtr(xd[..., lo:lo + 11]) * 99.0
            j = pc.floor().clamp(0, 98).long()
            g0 = torch.gather(pt, 2, j)
            gk_b = g0 + (pc - j) * (torch.gather(pt, 2, j + 1) - g0)
            mb = (gk_b @ pA0[0]).round()
            mb[:, 0] = 0.0
            out_e[i:i + len(xb)] = mb.float().numpy()

        vs = L[rr][:, None, :].expand(-1, T, -1)
        vc = cum[rr][:, None, :].expand(-1, T, -1)
        cc = c0[rr][:, None, None]
        for sd, lo, out_arr in [(0, 22, vb0_out), (1, 33, va0_out)]:
            pcv = torch.special.ndtr(xd[..., lo:lo + 11]) * 99.0
            jv = pcv.floor().clamp(0, 98).long()
            gqv = torch.gather(vc, 2, jv) + (pcv - jv) * torch.gather(vs, 2, jv) + cc
            vv = (gqv @ vA[sd, :, 1:3]).clamp_min(0.0)
            out_arr[i:i + len(xb)] = vv.float().numpy()

        tt = tG[rr][:, None, :].expand(-1, T, -1)
        pct = torch.special.ndtr(xd[..., 48:52]) * 99.0
        jt = pct.floor().clamp(0, 98).long()
        gt0 = torch.gather(tt, 2, jt)
        gkt = gt0 + (pct - jt) * (torch.gather(tt, 2, jt + 1) - gt0)
        dv_r = gkt @ tQ
        buy_out[i:i + len(xb)] = dv_r[..., 0].clamp_min(0.0).float().numpy()
        sell_out[i:i + len(xb)] = dv_r[..., 2].clamp_min(0.0).float().numpy()

    return e0_out, e1_out, vb0_out, va0_out, buy_out, sell_out, evq_out


def build_features(e0, e1, vb, va, buy, sell, evq, age_post):
    N, T = e0.shape
    # 15 candidate causal features (7 sym amplitude modulators, 8 antisym directional)
    F_sym = np.zeros((N, T - WARM, 7), dtype=np.float32)
    F_dir = np.zeros((N, T - WARM, 8), dtype=np.float32)

    prev_dir = np.zeros(N, dtype=np.float32)
    streak = np.zeros(N, dtype=np.float32)
    eta8 = np.full(N, 0.5, dtype=np.float32)
    eta32 = np.full(N, 0.5, dtype=np.float32)
    eta128 = np.full(N, 0.5, dtype=np.float32)
    jmp16 = np.full(N, 2.0, dtype=np.float32)
    age_true = np.zeros(N, dtype=np.float32)
    age_mid = np.zeros(N, dtype=np.float32)

    init_b0 = vb[:, 0, 0].copy() + 1.0
    init_a0 = va[:, 0, 0].copy() + 1.0
    cum_buy = np.zeros(N, dtype=np.float32)
    cum_sell = np.zeros(N, dtype=np.float32)
    cum_e1 = np.zeros(N, dtype=np.float32)
    e0_2048 = np.zeros(N, dtype=np.float32)
    tr_2048 = np.zeros(N, dtype=np.float32)

    for t in range(T):
        de = e0[:, t]
        mv = np.abs(de) > 0.5
        sgn = np.sign(de)
        age_mid = np.where(mv, 0.0, age_mid + 1.0)
        if np.any(mv):
            has_prev = mv & (np.abs(prev_dir) > 0.5)
            is_cont = (sgn * prev_dir) > 0.0
            c_val = is_cont.astype(np.float32)
            eta8 = np.where(has_prev, 0.875 * eta8 + 0.125 * c_val, eta8)
            eta32 = np.where(has_prev, (31.0 / 32.0) * eta32 + (1.0 / 32.0) * c_val, eta32)
            eta128 = np.where(has_prev, (127.0 / 128.0) * eta128 + (1.0 / 128.0) * c_val, eta128)
            jmp16 = np.where(mv, (15.0 / 16.0) * jmp16 + (1.0 / 16.0) * np.abs(de), jmp16)
            streak = np.where(mv, np.where(is_cont, streak + sgn, sgn), streak)
            prev_dir = np.where(mv, sgn, prev_dir)

        rst = evq[:, t] > 0.5
        age_true = np.where(rst, 0.0, age_true + 1.0)
        init_b0 = np.where(rst, vb[:, t, 0] + 1.0, init_b0)
        init_a0 = np.where(rst, va[:, t, 0] + 1.0, init_a0)
        cum_buy = np.where(rst, buy[:, t], cum_buy + buy[:, t])
        cum_sell = np.where(rst, sell[:, t], cum_sell + sell[:, t])
        cum_e1 = np.where(mv, 0.0, cum_e1 + e1[:, t])  # unabsorbed i1 move since last i0 mid move!

        e0_2048 = (2047.0 / 2048.0) * e0_2048 + de
        tr_2048 = (2047.0 / 2048.0) * tr_2048 + np.arcsinh((buy[:, t] - sell[:, t]) * 0.5)

        if t >= WARM:
            k = t - WARM
            F_sym[:, k, 0] = (eta8 - 0.5) * 2.0
            F_sym[:, k, 1] = (eta32 - 0.5) * 2.0
            F_sym[:, k, 2] = (eta128 - 0.5) * 2.0
            F_sym[:, k, 3] = np.tanh((np.abs(streak) - 1.0) / 2.0)
            F_sym[:, k, 4] = np.clip(np.log2(jmp16 / 2.0), -1.0, 2.0)
            F_sym[:, k, 5] = (np.log2(1.0 + age_true) - 5.0) / 4.0       # true uncapped log2(age) beyond 100!
            F_sym[:, k, 6] = (np.log2(1.0 + age_mid) - 6.0) / 4.0        # true uncapped mid-price freeze age!

            F_dir[:, k, 0] = np.tanh(streak / 3.0)
            F_dir[:, k, 1] = np.clip(np.arcsinh(cum_buy / init_a0) - np.arcsinh(cum_sell / init_b0), -4.0, 4.0)
            F_dir[:, k, 2] = np.clip(np.log2((init_a0 / (va[:, t, 0] + 1.0)) / (init_b0 / (vb[:, t, 0] + 1.0))) / 3.0, -4.0, 4.0)
            F_dir[:, k, 3] = np.clip(np.log2((vb[:, t, 0] + vb[:, t, 1] + 1.0) / (va[:, t, 0] + va[:, t, 1] + 1.0)) / 3.0, -4.0, 4.0)
            F_dir[:, k, 4] = np.clip(np.log2(((vb[:, t, 1] + 1.0) / (vb[:, t, 0] + 1.0)) / ((va[:, t, 1] + 1.0) / (va[:, t, 0] + 1.0))) / 3.0, -4.0, 4.0)
            F_dir[:, k, 5] = np.clip(np.arcsinh(cum_e1 / 2.0), -4.0, 4.0)
            F_dir[:, k, 6] = np.clip(np.arcsinh(e0_2048 / 45.0), -4.0, 4.0)
            F_dir[:, k, 7] = np.clip(np.arcsinh(tr_2048 / 45.0), -4.0, 4.0)

    return F_sym, F_dir


def eval_subset(CT, Y, M, MW, age, vreg, v1, v2, F_sym, F_dir, s_idx, d_idx, l2_pen=500.0):
    P_xf = CT.copy()
    betas_by_fold = {}
    for r in range(4):
        for fnm, tr_i, te_i in [('V1->V2', v1, v2), ('V2->V1', v2, v1)]:
            ir_tr = tr_i[vreg[tr_i] == r]
            ir_te = te_i[vreg[te_i] == r]
            p_tr = CT[ir_tr]
            y_tr = Y[ir_tr]
            w_tr = (M[ir_tr, :, None] * np.abs(y_tr)).reshape(-1)
            keep = w_tr > 1e-6
            w_k = w_tr[keep].astype(np.float64)
            y_k = y_tr.reshape(-1)[keep].astype(np.float64)
            p_k = p_tr.reshape(-1)[keep].astype(np.float64)

            cols_tr = [p_k]
            for j in s_idx:
                fj = np.repeat(F_sym[ir_tr, :, j][:, :, None], 2, axis=2).reshape(-1)[keep].astype(np.float64)
                cols_tr.append(p_k * fj)
            for j in d_idx:
                fj0 = F_dir[ir_tr, :, j]
                cols_tr.append(np.stack([fj0, -fj0], axis=-1).reshape(-1)[keep].astype(np.float64))
            X_tr = np.stack(cols_tr, axis=1)
            XtWX = (X_tr.T * w_k) @ X_tr + np.diag([1e-3] + [l2_pen] * (X_tr.shape[1] - 1))
            beta = np.linalg.solve(XtWX, (X_tr.T * w_k) @ y_k)
            betas_by_fold[(r, fnm)] = beta

            p_te = CT[ir_te].astype(np.float64)
            out_te = beta[0] * p_te
            for k, j in enumerate(s_idx):
                out_te += beta[1 + k] * p_te * F_sym[ir_te, :, j][:, :, None]
            for k, j in enumerate(d_idx):
                fj0 = F_dir[ir_te, :, j]
                out_te += beta[1 + len(s_idx) + k] * np.stack([fj0, -fj0], axis=-1)
            P_xf[ir_te] = np.clip(out_te, -CLIP, CLIP).astype(np.float32)

    r3 = (vreg == 3)
    r3_v2 = v2[vreg[v2] == 3]
    r3_v1 = v1[vreg[v1] == 3]
    d_all_tw = wpc_pair(Y, P_xf, MW) - wpc_pair(Y, CT, MW)
    d_r3_unw = wpc_pair(Y[r3], P_xf[r3], M[r3]) - wpc_pair(Y[r3], CT[r3], M[r3])
    d_r3_tw = wpc_pair(Y[r3], P_xf[r3], MW[r3]) - wpc_pair(Y[r3], CT[r3], MW[r3])
    d_r3_tw_v2 = wpc_pair(Y[r3_v2], P_xf[r3_v2], MW[r3_v2]) - wpc_pair(Y[r3_v2], CT[r3_v2], MW[r3_v2])
    d_r3_tw_v1 = wpc_pair(Y[r3_v1], P_xf[r3_v1], MW[r3_v1]) - wpc_pair(Y[r3_v1], CT[r3_v1], MW[r3_v1])
    # Per age cell on r3
    m_lt3 = M[r3] * (age[r3] < 300)
    m_3_1k = M[r3] * ((age[r3] >= 300) & (age[r3] < 1000))
    m_ge1k = M[r3] * (age[r3] >= 1000)
    d_c0 = wpc_pair(Y[r3], P_xf[r3], m_lt3) - wpc_pair(Y[r3], CT[r3], m_lt3)
    d_c1 = wpc_pair(Y[r3], P_xf[r3], m_3_1k) - wpc_pair(Y[r3], CT[r3], m_3_1k)
    d_c2 = wpc_pair(Y[r3], P_xf[r3], m_ge1k) - wpc_pair(Y[r3], CT[r3], m_ge1k)
    return dict(
        d_all_tw=d_all_tw, d_r3_unw=d_r3_unw, d_r3_tw=d_r3_tw,
        d_r3_tw_v2=d_r3_tw_v2, d_r3_tw_v1=d_r3_tw_v1,
        d_c0=d_c0, d_c1=d_c1, d_c2=d_c2, betas=betas_by_fold
    )


def main():
    t0 = time.time()
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')
    VY = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r')
    VM = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    VU = np.load('/workspace/cx/data/valid_unit.npy')
    vreg = np.argmin(np.abs(VU[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']

    age = np.asarray(np.load('/dev/shm/cl_r/valid_age.npy', mmap_mode='r')[:, WARM:], dtype=np.float32)
    CT = np.clip(np.asarray(np.load('/dev/shm/cl_r/valid_tchCT.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    Y = np.clip(np.asarray(VY[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    M = np.asarray(VM[:, WARM:], dtype=np.float32)
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    rw = np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)
    MW = M * qw * rw

    e0, e1, vb, va, buy, sell, evq = decode_fast(VX, vreg)
    F_sym, F_dir = build_features(e0, e1, vb, va, buy, sell, evq, age)
    s_names = ['eta8*P', 'eta32*P', 'eta128*P', 'streak_abs*P', 'jmp16*P', 'log_age_evq*P', 'log_age_mid*P']
    d_names = ['streak_sgn', 'tr_imb_ep', 'net_dep_ep', 'l12_imb', 'l2_to_l1', 'cum_e1_mid', 'e0_2048', 'tr_2048']
    print(f'Decoded & built 15 features in {time.time()-t0:.1f}s\n', flush=True)

    print(f'{"Feature":18s} | {"ALL_TW":>8s} | {"r3_Unw":>8s} | {"r3_TW":>8s} | {"V1->V2":>8s} | {"V2->V1":>8s} | {"<300":>8s} | {"300-1k":>8s} | {">=1000":>8s} | {"b(V1)/b(V2) on r3"}', flush=True)
    print('-' * 126, flush=True)
    for j, nm in enumerate(s_names):
        res = eval_subset(CT, Y, M, MW, age, vreg, v1, v2, F_sym, F_dir, [j], [])
        b1 = res['betas'][(3, 'V1->V2')][1]
        b2 = res['betas'][(3, 'V2->V1')][1]
        print(f'{nm:18s} | {res["d_all_tw"]:+8.5f} | {res["d_r3_unw"]:+8.5f} | {res["d_r3_tw"]:+8.5f} | {res["d_r3_tw_v2"]:+8.5f} | {res["d_r3_tw_v1"]:+8.5f} | {res["d_c0"]:+8.5f} | {res["d_c1"]:+8.5f} | {res["d_c2"]:+8.5f} | {b1:+.4f} / {b2:+.4f}', flush=True)
    for j, nm in enumerate(d_names):
        res = eval_subset(CT, Y, M, MW, age, vreg, v1, v2, F_sym, F_dir, [], [j])
        b1 = res['betas'][(3, 'V1->V2')][1]
        b2 = res['betas'][(3, 'V2->V1')][1]
        print(f'{nm:18s} | {res["d_all_tw"]:+8.5f} | {res["d_r3_unw"]:+8.5f} | {res["d_r3_tw"]:+8.5f} | {res["d_r3_tw_v2"]:+8.5f} | {res["d_r3_tw_v1"]:+8.5f} | {res["d_c0"]:+8.5f} | {res["d_c1"]:+8.5f} | {res["d_c2"]:+8.5f} | {b1:+.4f} / {b2:+.4f}', flush=True)

    print('-' * 126, flush=True)
    # Test clean consistent subsets:
    for lbl, s_i, d_i in [
        ('AGE_AMPS (5,6)', [5, 6], []),
        ('JUMP+AGE (4,5,6)', [4, 5, 6], []),
        ('EPISODE_ALL', [4, 5, 6], [0, 1, 2, 5, 6, 7]),
        ('ALL_15', list(range(7)), list(range(8))),
    ]:
        res = eval_subset(CT, Y, M, MW, age, vreg, v1, v2, F_sym, F_dir, s_i, d_i)
        print(f'{lbl:18s} | {res["d_all_tw"]:+8.5f} | {res["d_r3_unw"]:+8.5f} | {res["d_r3_tw"]:+8.5f} | {res["d_r3_tw_v2"]:+8.5f} | {res["d_r3_tw_v1"]:+8.5f} | {res["d_c0"]:+8.5f} | {res["d_c1"]:+8.5f} | {res["d_c2"]:+8.5f} | subset', flush=True)


if __name__ == '__main__':
    main()
