"""True Out-of-Fold Residual Test on valid_tchCTF.npy (cross-fitted teacher, ALL=0.6998, r3=0.4504).
Tests exact linear-scan-compatible episode features (init_b0/a0, cum_buy/sell, cum_ofi0, cum_e1, flow_2048),
both raw and gated by w_age = clip((age - 150)/300, 0, 1) (where 0.99-decay stale memory has died).
Vectorized WPC evaluation (~25s total runtime).
"""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from common import splits, WARM, CLIP


def fast_wpc(y, p, m):
    """Fast float64 weighted Pearson correlation over (N, T, 2) with mask m (N, T)."""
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


def decode_and_scan(VX, vreg):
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
    e0 = np.zeros((N, T), dtype=np.float32)
    e1 = np.zeros((N, T), dtype=np.float32)
    vb0 = np.zeros((N, T, 2), dtype=np.float32)
    va0 = np.zeros((N, T, 2), dtype=np.float32)
    buy0 = np.zeros((N, T), dtype=np.float32)
    sell0 = np.zeros((N, T), dtype=np.float32)
    buy1 = np.zeros((N, T), dtype=np.float32)
    sell1 = np.zeros((N, T), dtype=np.float32)
    evq = np.zeros((N, T), dtype=np.float32)

    for i in range(0, N, 64):
        xb = torch.from_numpy(np.asarray(VX[i:i + 64], dtype=np.float32))
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        evq[i:i + len(xb)] = (xc[..., 110] < -5.0).float().numpy()
        rr = torch.from_numpy(vreg[i:i + len(xb)]).long()
        xd = xc.double()

        pt = pq[rr][:, None, :].expand(-1, T, -1)
        for lo, out_e in [(0, e0), (52, e1)]:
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
        for sd, lo, out_arr in [(0, 22, vb0), (1, 33, va0)]:
            pcv = torch.special.ndtr(xd[..., lo:lo + 11]) * 99.0
            jv = pcv.floor().clamp(0, 98).long()
            gqv = torch.gather(vc, 2, jv) + (pcv - jv) * torch.gather(vs, 2, jv) + cc
            vv = (gqv @ vA[sd, :, 1:3]).clamp_min(0.0)
            out_arr[i:i + len(xb)] = vv.float().numpy()

        tt = tG[rr][:, None, :].expand(-1, T, -1)
        for lo_t, b_arr, s_arr in [(48, buy0, sell0), (100, buy1, sell1)]:
            pct = torch.special.ndtr(xd[..., lo_t:lo_t + 4]) * 99.0
            jt = pct.floor().clamp(0, 98).long()
            gt0 = torch.gather(tt, 2, jt)
            gkt = gt0 + (pct - jt) * (torch.gather(tt, 2, jt + 1) - gt0)
            dv_r = gkt @ tQ
            b_arr[i:i + len(xb)] = dv_r[..., 0].clamp_min(0.0).float().numpy()
            s_arr[i:i + len(xb)] = dv_r[..., 2].clamp_min(0.0).float().numpy()

    # Build 8 antisymmetric causal features (both raw and age-gated w_age)
    F = np.zeros((N, T - WARM, 8), dtype=np.float32)
    init_b0 = vb0[:, 0, 0].copy() + 1.0
    init_a0 = va0[:, 0, 0].copy() + 1.0
    cum_b0 = np.zeros(N, dtype=np.float32)
    cum_s0 = np.zeros(N, dtype=np.float32)
    cum_b1 = np.zeros(N, dtype=np.float32)
    cum_s1 = np.zeros(N, dtype=np.float32)
    cum_e1_evq = np.zeros(N, dtype=np.float32)
    cum_e1_mid = np.zeros(N, dtype=np.float32)
    e0_2048 = np.zeros(N, dtype=np.float32)
    e1_2048 = np.zeros(N, dtype=np.float32)

    for t in range(T):
        de0 = e0[:, t]
        mv = np.abs(de0) > 0.5
        rst = evq[:, t] > 0.5

        init_b0 = np.where(rst, vb0[:, t, 0] + 1.0, init_b0)
        init_a0 = np.where(rst, va0[:, t, 0] + 1.0, init_a0)
        cum_b0 = np.where(rst, buy0[:, t], cum_b0 + buy0[:, t])
        cum_s0 = np.where(rst, sell0[:, t], cum_s0 + sell0[:, t])
        cum_b1 = np.where(rst, buy1[:, t], cum_b1 + buy1[:, t])
        cum_s1 = np.where(rst, sell1[:, t], cum_s1 + sell1[:, t])
        cum_e1_evq = np.where(rst, 0.0, cum_e1_evq + e1[:, t])
        cum_e1_mid = np.where(mv, 0.0, cum_e1_mid + e1[:, t])
        e0_2048 = (2047.0 / 2048.0) * e0_2048 + de0
        e1_2048 = (2047.0 / 2048.0) * e1_2048 + e1[:, t]

        if t >= WARM:
            k = t - WARM
            F[:, k, 0] = np.clip(np.arcsinh(cum_b0 / init_a0) - np.arcsinh(cum_s0 / init_b0), -4.0, 4.0)
            F[:, k, 1] = np.clip(np.log2((init_a0 / (va0[:, t, 0] + 1.0)) / (init_b0 / (vb0[:, t, 0] + 1.0))) / 3.0, -4.0, 4.0)
            F[:, k, 2] = np.clip(np.arcsinh(cum_e1_evq / 2.0), -4.0, 4.0)
            F[:, k, 3] = np.clip(np.arcsinh(cum_e1_mid / 2.0), -4.0, 4.0)
            F[:, k, 4] = np.clip(np.arcsinh((cum_b1 - cum_s1) / (init_a0 + init_b0)), -4.0, 4.0)
            F[:, k, 5] = np.clip(np.log2((vb0[:, t, 0] + vb0[:, t, 1] + 1.0) / (va0[:, t, 0] + va0[:, t, 1] + 1.0)) / 3.0, -4.0, 4.0)
            F[:, k, 6] = np.clip(np.arcsinh(e0_2048 / 45.0), -4.0, 4.0)
            F[:, k, 7] = np.clip(np.arcsinh(e1_2048 / 45.0), -4.0, 4.0)

    return F


def test_teacher(name, TCH, Y, M, MW, age, vreg, v1, v2, F):
    print(f'\n==================== TEACHER: {name} ====================', flush=True)
    b_all_u = fast_wpc(Y, TCH, M)
    b_all_q = fast_wpc(Y, TCH, MW)
    r3 = (vreg == 3)
    b_r3_u = fast_wpc(Y[r3], TCH[r3], M[r3])
    b_r3_q = fast_wpc(Y[r3], TCH[r3], MW[r3])
    print(f'Baseline {name}: ALL_Unw={b_all_u:.5f} ALL_TW={b_all_q:.5f} | r3_Unw={b_r3_u:.5f} r3_TW={b_r3_q:.5f}', flush=True)

    fnames = ['tr_imb0_ep', 'net_dep0_ep', 'cum_e1_evq', 'cum_e1_mid', 'tr_imb1_ep', 'l12_imb', 'e0_2048', 'e1_2048']
    w_gate = np.clip((age - 150.0) / 300.0, 0.0, 1.0).astype(np.float32)

    r3_v2 = v2[vreg[v2] == 3]
    r3_v1 = v1[vreg[v1] == 3]
    m_c0 = M[r3] * (age[r3] < 300)
    m_c1 = M[r3] * ((age[r3] >= 300) & (age[r3] < 1000))
    m_c2 = M[r3] * (age[r3] >= 1000)
    b_c0 = fast_wpc(Y[r3], TCH[r3], m_c0)
    b_c1 = fast_wpc(Y[r3], TCH[r3], m_c1)
    b_c2 = fast_wpc(Y[r3], TCH[r3], m_c2)
    b_v2 = fast_wpc(Y[r3_v2], TCH[r3_v2], MW[r3_v2])
    b_v1 = fast_wpc(Y[r3_v1], TCH[r3_v1], MW[r3_v1])

    for gate_nm, G in [('RAW (all age)', None), ('GATED (age>150)', w_gate)]:
        print(f'\n--- {gate_nm} ---', flush=True)
        print(f'{"Feature":18s} | {"ALL_Unw":>8s} | {"ALL_TW":>8s} | {"r3_Unw":>8s} | {"r3_TW":>8s} | {"V1->V2":>8s} | {"V2->V1":>8s} | {"<300":>8s} | {"300-1k":>8s} | {">=1000":>8s} | {"b1 / b2 (r3)"}', flush=True)
        Fg = F if G is None else (F * G[:, :, None])

        configs = [(nm, [j]) for j, nm in enumerate(fnames)] + [
            ('TOP2 (tr0+e1m)', [0, 3]),
            ('TOP3 (+dep0)', [0, 1, 3]),
            ('TOP4 (+tr1)', [0, 1, 3, 4]),
            ('TOP5 (+l12)', [0, 1, 3, 4, 5]),
        ]
        for lbl, idx in configs:
            P_xf = TCH.copy()
            b_r3 = []
            for r in range(4):
                for tr_i, te_i in [(v1, v2), (v2, v1)]:
                    ir_tr = tr_i[vreg[tr_i] == r]
                    ir_te = te_i[vreg[te_i] == r]
                    p_tr = TCH[ir_tr]
                    y_tr = Y[ir_tr]
                    w_tr = (M[ir_tr, :, None] * np.abs(y_tr)).reshape(-1)
                    keep = w_tr > 1e-6
                    w_k = w_tr[keep].astype(np.float64)
                    y_k = y_tr.reshape(-1)[keep].astype(np.float64)
                    p_k = p_tr.reshape(-1)[keep].astype(np.float64)
                    cols = [p_k]
                    for j in idx:
                        fj0 = Fg[ir_tr, :, j]
                        cols.append(np.stack([fj0, -fj0], axis=-1).reshape(-1)[keep].astype(np.float64))
                    X_tr = np.stack(cols, axis=1)
                    XtWX = (X_tr.T * w_k) @ X_tr + np.diag([1e-3] + [200.0] * len(idx))
                    beta = np.linalg.solve(XtWX, (X_tr.T * w_k) @ y_k)
                    if r == 3:
                        b_r3.append(beta[1])
                    out_te = beta[0] * TCH[ir_te].astype(np.float64)
                    for k, j in enumerate(idx):
                        fj0 = Fg[ir_te, :, j]
                        out_te += beta[1 + k] * np.stack([fj0, -fj0], axis=-1)
                    P_xf[ir_te] = np.clip(out_te, -CLIP, CLIP).astype(np.float32)

            du_all = fast_wpc(Y, P_xf, M) - b_all_u
            dq_all = fast_wpc(Y, P_xf, MW) - b_all_q
            du_r3 = fast_wpc(Y[r3], P_xf[r3], M[r3]) - b_r3_u
            dq_r3 = fast_wpc(Y[r3], P_xf[r3], MW[r3]) - b_r3_q
            dv2 = fast_wpc(Y[r3_v2], P_xf[r3_v2], MW[r3_v2]) - b_v2
            dv1 = fast_wpc(Y[r3_v1], P_xf[r3_v1], MW[r3_v1]) - b_v1
            dc0 = fast_wpc(Y[r3], P_xf[r3], m_c0) - b_c0
            dc1 = fast_wpc(Y[r3], P_xf[r3], m_c1) - b_c1
            dc2 = fast_wpc(Y[r3], P_xf[r3], m_c2) - b_c2
            b_str = f'{b_r3[0]:+.4f}/{b_r3[1]:+.4f}' if len(idx) == 1 else 'subset'
            print(f'{lbl:18s} | {du_all:+8.5f} | {dq_all:+8.5f} | {du_r3:+8.5f} | {dq_r3:+8.5f} | {dv2:+8.5f} | {dv1:+8.5f} | {dc0:+8.5f} | {dc1:+8.5f} | {dc2:+8.5f} | {b_str}', flush=True)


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
    CTF = np.clip(np.asarray(np.load('/dev/shm/cl_r/valid_tchCTF.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    W3XF = np.clip(np.asarray(np.load('/dev/shm/cl_r/ct/valid_w3xf.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    Y = np.clip(np.asarray(VY[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    M = np.asarray(VM[:, WARM:], dtype=np.float32)
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    rw = np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)
    MW = M * qw * rw

    F = decode_and_scan(VX, vreg)
    print(f'Decoded & scanned in {time.time()-t0:.1f}s', flush=True)
    test_teacher('CTF (True OOF Super-Teacher)', CTF, Y, M, MW, age, vreg, v1, v2, F)
    test_teacher('W3XF (True OOF WL3HZ+WL2)', W3XF, Y, M, MW, age, vreg, v1, v2, F)


if __name__ == '__main__':
    main()
