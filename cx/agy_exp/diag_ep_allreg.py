"""Verify causal exactness of age + test complete Undecayed Quote-Episode Basis across ALL 4 regimes (r0..r3)
out-of-fold (V1 <-> V2) on valid_tchCTF.npy.
Includes:
  0: tr_imb0_ep  = asinh(cum_buy0 / init_a0) - asinh(cum_sell0 / init_b0)
  1: cum_e1_evq  = asinh(cum_e1 / 2.0)
  2: ofi0_ep     = asinh(cum_ofi0 / 4.0)      (undecayed L1..L10 weighted OFI of i0 since ev_q0!)
  3: ofi1_ep     = asinh(cum_ofi1 / 4.0)      (undecayed L1..L10 weighted OFI of i1 since ev_q0!)
  4: tr_imb1_ep  = asinh((cum_buy1 - cum_sell1) / (init_a1 + init_b1))
  5: canc0_ep    = net_l1_depletion - tr_imb0_ep (pure passive cancel depletion imbalance on i0 L1!)
"""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from common import splits, WARM, CLIP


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


def decode_full_ep(VX, vreg):
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)

    L = torch.exp(dv['L'].double())
    cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(L, 1)], 1)[:, :-1].contiguous()
    pq = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    pA1 = (dq['A1'] / dq['nw']).double()
    vA = dv['A'].double()
    c0 = torch.as_tensor(dv['c0']).double()
    tG = dq['dvG'].double()
    tQ = dq['dvQ'].double()

    N, T, _ = VX.shape
    e0 = np.zeros((N, T), dtype=np.float32)
    e1 = np.zeros((N, T), dtype=np.float32)
    ofi0 = np.zeros((N, T), dtype=np.float32)
    ofi1 = np.zeros((N, T), dtype=np.float32)
    vb0_l1 = np.zeros((N, T), dtype=np.float32)
    va0_l1 = np.zeros((N, T), dtype=np.float32)
    vb1_l1 = np.zeros((N, T), dtype=np.float32)
    va1_l1 = np.zeros((N, T), dtype=np.float32)
    buy0 = np.zeros((N, T), dtype=np.float32)
    sell0 = np.zeros((N, T), dtype=np.float32)
    buy1 = np.zeros((N, T), dtype=np.float32)
    sell1 = np.zeros((N, T), dtype=np.float32)
    evq = np.zeros((N, T), dtype=np.float32)

    is_first = (torch.arange(T)[None, :] == 0)

    for i in range(0, N, 64):
        xb = torch.from_numpy(np.asarray(VX[i:i + 64], dtype=np.float32))
        B = len(xb)
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        xp = torch.cat([xc[:, :1, :], xc[:, :-1, :]], dim=1)
        evq[i:i + B] = (xc[..., 110] < -5.0).float().numpy()
        rr = torch.from_numpy(vreg[i:i + B]).long()
        xd = xc.double()
        xpd = xp.double()
        pt = pq[rr][:, None, :].expand(-1, T, -1)
        vs = L[rr][:, None, :].expand(-1, T, -1)
        vc = cum[rr][:, None, :].expand(-1, T, -1)
        cc = c0[rr][:, None, None]
        tt = tG[rr][:, None, :].expand(-1, T, -1)
        isf = is_first.expand(B, T)

        def gk(z, tab):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            g0 = torch.gather(tab, 2, j)
            return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)

        def gq(z):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            return torch.gather(vc, 2, j) + (pc - j) * torch.gather(vs, 2, j)

        for ik, lo in enumerate((0, 52)):
            mb = gk(xd[..., lo:lo + 11], pt) @ pA0.T
            ma = gk(xd[..., lo + 11:lo + 22], pt) @ pA1.T
            mb_p = gk(xpd[..., lo:lo + 11], pt) @ pA0.T
            ma_p = gk(xpd[..., lo + 11:lo + 22], pt) @ pA1.T
            e = torch.where(isf, torch.zeros_like(mb[..., 0]), mb[..., 0].round())
            db = (-mb[..., 1:]).round().clamp(1.0, 256.0)
            da = (-ma[..., 1:]).round().clamp(1.0, 256.0)
            db_p = (-mb_p[..., 1:]).round().clamp(1.0, 256.0)
            da_p = (-ma_p[..., 1:]).round().clamp(1.0, 256.0)

            vb = ((gq(xd[..., lo + 22:lo + 33]) + cc) @ vA[2 * ik, :, 1:]).clamp_min(0.0)
            va = ((gq(xd[..., lo + 33:lo + 44]) + cc) @ vA[2 * ik + 1, :, 1:]).clamp_min(0.0)
            vb_p = ((gq(xpd[..., lo + 22:lo + 33]) + cc) @ vA[2 * ik, :, 1:]).clamp_min(0.0)
            va_p = ((gq(xpd[..., lo + 33:lo + 44]) + cc) @ vA[2 * ik + 1, :, 1:]).clamp_min(0.0)

            db_sh = db_p + e[..., None]
            da_sh = da_p - e[..., None]
            mb_mat = (db[..., :, None] == db_sh[..., None, :])
            ma_mat = (da[..., :, None] == da_sh[..., None, :])
            vb_m = (mb_mat.double() * vb_p[..., None, :]).sum(-1)
            va_m = (ma_mat.double() * va_p[..., None, :]).sum(-1)
            by_b = (db > db_sh[..., -1:]) | isf[..., None]
            by_a = (da > da_sh[..., -1:]) | isf[..., None]
            hb_any = mb_mat.any(-1)
            ha_any = ma_mat.any(-1)
            vb_prev = torch.where(by_b & (~hb_any), vb, vb_m)
            va_prev = torch.where(by_a & (~ha_any), va, va_m)

            wb = torch.exp(-0.25 * (db - 1.0))
            wa = torch.exp(-0.25 * (da - 1.0))
            dvb = vb - vb_prev
            dva = va - va_prev
            ofi_w = torch.asinh(((wb * dvb).sum(-1) - (wa * dva).sum(-1)) / ((wb * vb + wa * va).sum(-1) + 4.0)).clamp(-5.0, 5.0).float().numpy()

            dv_r = gk(xd[..., lo + 48:lo + 52], tt) @ tQ
            xbuy = dv_r[..., 0].clamp_min(0.0).float().numpy()
            xsell = dv_r[..., 2].clamp_min(0.0).float().numpy()

            if ik == 0:
                e0[i:i + B] = e.float().numpy()
                ofi0[i:i + B] = ofi_w
                vb0_l1[i:i + B] = vb[..., 0].float().numpy()
                va0_l1[i:i + B] = va[..., 0].float().numpy()
                buy0[i:i + B] = xbuy
                sell0[i:i + B] = xsell
            else:
                e1[i:i + B] = e.float().numpy()
                ofi1[i:i + B] = ofi_w
                vb1_l1[i:i + B] = vb[..., 0].float().numpy()
                va1_l1[i:i + B] = va[..., 0].float().numpy()
                buy1[i:i + B] = xbuy
                sell1[i:i + B] = xsell

    # Causal linear scan over T
    F = np.zeros((N, T - WARM, 6), dtype=np.float32)
    age_causal = np.zeros((N, T), dtype=np.float32)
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
    cum_ofi0 = np.zeros(N, dtype=np.float32)
    cum_ofi1 = np.zeros(N, dtype=np.float32)

    for t in range(T):
        rst = evq[:, t] > 0.5 if t > 0 else np.ones(N, dtype=bool)
        cur_age = np.where(rst, 0.0, cur_age + 1.0)
        age_causal[:, t] = cur_age
        init_b0 = np.where(rst, vb0_l1[:, t] + 1.0, init_b0)
        init_a0 = np.where(rst, va0_l1[:, t] + 1.0, init_a0)
        init_b1 = np.where(rst, vb1_l1[:, t] + 1.0, init_b1)
        init_a1 = np.where(rst, va1_l1[:, t] + 1.0, init_a1)
        cum_b0 = np.where(rst, buy0[:, t], cum_b0 + buy0[:, t])
        cum_s0 = np.where(rst, sell0[:, t], cum_s0 + sell0[:, t])
        cum_b1 = np.where(rst, buy1[:, t], cum_b1 + buy1[:, t])
        cum_s1 = np.where(rst, sell1[:, t], cum_s1 + sell1[:, t])
        cum_e1 = np.where(rst, 0.0, cum_e1 + e1[:, t])
        cum_ofi0 = np.where(rst, 0.0, cum_ofi0 + ofi0[:, t])
        cum_ofi1 = np.where(rst, 0.0, cum_ofi1 + ofi1[:, t])

        if t >= WARM:
            k = t - WARM
            tr0 = np.arcsinh(cum_b0 / init_a0) - np.arcsinh(cum_s0 / init_b0)
            dep0 = np.log2((init_a0 / (va0_l1[:, t] + 1.0)) / (init_b0 / (vb0_l1[:, t] + 1.0))) / 3.0
            F[:, k, 0] = np.clip(tr0, -4.0, 4.0)
            F[:, k, 1] = np.clip(np.arcsinh(cum_e1 / 2.0), -4.0, 4.0)
            F[:, k, 2] = np.clip(np.arcsinh(cum_ofi0 / 3.0), -4.0, 4.0)
            F[:, k, 3] = np.clip(np.arcsinh(cum_ofi1 / 3.0), -4.0, 4.0)
            F[:, k, 4] = np.clip(np.arcsinh(cum_b1 / init_a1) - np.arcsinh(cum_s1 / init_b1), -4.0, 4.0)
            F[:, k, 5] = np.clip(dep0 - 0.5 * tr0, -4.0, 4.0)

    return F, age_causal[:, WARM:]


def main():
    t0 = time.time()
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')
    VY = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r')
    VM = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    VU = np.load('/workspace/cx/data/valid_unit.npy')
    vreg = np.argmin(np.abs(VU[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
    sp = splits()
    v1, v2 = sp['v1'], sp['v2']

    age_disk = np.asarray(np.load('/dev/shm/cl_r/valid_age.npy', mmap_mode='r')[:, WARM:], dtype=np.float32)
    CTF = np.clip(np.asarray(np.load('/dev/shm/cl_r/valid_tchCTF.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    Y = np.clip(np.asarray(VY[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    M = np.asarray(VM[:, WARM:], dtype=np.float32)

    F, age = decode_full_ep(VX, vreg)
    print(f'Decoded in {time.time()-t0:.1f}s | max|age_disk - age_causal| = {np.max(np.abs(age_disk - age)):.1f}', flush=True)

    # Use strictly OUR causal age (not disk) for everything!
    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    rw = np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)
    MW = M * qw * rw

    # Natural physics gate: forgotten fraction of 0.99-decay accumulator = (1 - 0.99^age)^2!
    g_forgot = ((1.0 - np.power(0.99, age)) ** 2).astype(np.float32)
    g_150 = np.clip((age - 150.0) / 300.0, 0.0, 1.0).astype(np.float32)

    fnames = ['tr_imb0_ep', 'cum_e1_evq', 'ofi0_ep', 'ofi1_ep', 'tr_imb1_ep', 'canc0_ep']
    b_all_u = fast_wpc(Y, CTF, M)
    b_all_q = fast_wpc(Y, CTF, MW)
    b_reg_u = [fast_wpc(Y[vreg == r], CTF[vreg == r], M[vreg == r]) for r in range(4)]
    b_reg_q = [fast_wpc(Y[vreg == r], CTF[vreg == r], MW[vreg == r]) for r in range(4)]

    for g_nm, G in [('FORGOT (1-0.99^age)^2', g_forgot), ('GATE_150', g_150)]:
        print(f'\n=== {g_nm} (100% Causal Age, Out-of-Fold V1<->V2 on CTF) ===', flush=True)
        print(f'{"Config":20s} | {"ALL_Unw":>8s} | {"ALL_TW":>8s} | {"r0_TW":>8s} | {"r1_TW":>8s} | {"r2_TW":>8s} | {"r3_Unw":>8s} | {"r3_TW":>8s}', flush=True)
        Fg = F * G[:, :, None]
        configs = [(nm, [j]) for j, nm in enumerate(fnames)] + [
            ('tr0+e1', [0, 1]),
            ('tr0+e1+ofi0', [0, 1, 2]),
            ('tr0+e1+ofi0+ofi1', [0, 1, 2, 3]),
            ('tr0+e1+ofi0+1+tr1', [0, 1, 2, 3, 4]),
            ('ALL_6_EP', [0, 1, 2, 3, 4, 5]),
        ]
        for lbl, idx in configs:
            P_xf = CTF.copy()
            for r in range(4):
                for tr_i, te_i in [(v1, v2), (v2, v1)]:
                    ir_tr = tr_i[vreg[tr_i] == r]
                    ir_te = te_i[vreg[te_i] == r]
                    p_tr = CTF[ir_tr]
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
                    XtWX = (X_tr.T * w_k) @ X_tr + np.diag([1e-3] + [250.0] * len(idx))
                    beta = np.linalg.solve(XtWX, (X_tr.T * w_k) @ y_k)
                    out_te = beta[0] * CTF[ir_te].astype(np.float64)
                    for k, j in enumerate(idx):
                        fj0 = Fg[ir_te, :, j]
                        out_te += beta[1 + k] * np.stack([fj0, -fj0], axis=-1)
                    P_xf[ir_te] = np.clip(out_te, -CLIP, CLIP).astype(np.float64).astype(np.float32)

            du_all = fast_wpc(Y, P_xf, M) - b_all_u
            dq_all = fast_wpc(Y, P_xf, MW) - b_all_q
            dq_r = [fast_wpc(Y[vreg == r], P_xf[vreg == r], MW[vreg == r]) - b_reg_q[r] for r in range(4)]
            du_r3 = fast_wpc(Y[vreg == 3], P_xf[vreg == 3], M[vreg == 3]) - b_reg_u[3]
            print(f'{lbl:20s} | {du_all:+8.5f} | {dq_all:+8.5f} | {dq_r[0]:+8.5f} | {dq_r[1]:+8.5f} | {dq_r[2]:+8.5f} | {du_r3:+8.5f} | {dq_r[3]:+8.5f}', flush=True)


if __name__ == '__main__':
    main()
