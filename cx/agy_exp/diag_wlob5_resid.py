"""Fast Out-of-Fold (V1 <-> V2) Residual & Calibration Probe on top of Super-Teacher CT.
Tests:
  1. Exact Bayes-optimal WPC slope calibration per regime and per (regime, quote-age cell) on CT & TQU.
  2. Causal microstructural features NOT in WorldLOB4:
     - Dayri-Rosenbaum continuation ratio eta_t = N_cont / (N_cont + N_alt) at N_ev in {8, 32, 128}
     - Ongoing directional quote run-streak R_t (signed & unsigned)
     - Realized jump size per quote change |e0| at N_ev in {8, 32}
     - Multiplicative modulation P * (1 + beta * z_feat) + additive ridge on V1 <-> V2 (both standard & test-like weights).
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from common import splits, wcorr_np, WARM, CLIP


def wpc_pair(Y_s, P_s, M_s):
    return 0.5 * sum(wcorr_np(Y_s[..., k].ravel(), P_s[..., k].ravel(), M_s.ravel()) for k in range(2))


def decode_e0_and_l12_fast(VX, vreg):
    """Decodes exact i0 mid move e0 (in half-ticks), spread, and L1/L2 volumes on GPU/CPU in chunks."""
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
    dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
    dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)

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
    e0_out = np.zeros((N, T), dtype=np.float32)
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

        # Price block i0: cols 0..11
        pt = pq[rr][:, None, :].expand(-1, T, -1)
        pc = torch.special.ndtr(xd[..., 0:11]) * 99.0
        j = pc.floor().clamp(0, 98).long()
        g0 = torch.gather(pt, 2, j)
        gk_b = g0 + (pc - j) * (torch.gather(pt, 2, j + 1) - g0)
        mb0 = (gk_b @ pA0[0]).round()
        mb0[:, 0] = 0.0
        e0_out[i:i + len(xb)] = mb0.float().numpy()

        # Volume block i0: cols 22..44 (only first 2 ranks needed: cols [1, 2] of vA)
        vs = L[rr][:, None, :].expand(-1, T, -1)
        vc = cum[rr][:, None, :].expand(-1, T, -1)
        cc = c0[rr][:, None, None]
        for sd, lo, out_arr in [(0, 22, vb0_out), (1, 33, va0_out)]:
            pcv = torch.special.ndtr(xd[..., lo:lo + 11]) * 99.0
            jv = pcv.floor().clamp(0, 98).long()
            gqv = torch.gather(vc, 2, jv) + (pcv - jv) * torch.gather(vs, 2, jv) + cc
            vv = (gqv @ vA[sd, :, 1:3]).clamp_min(0.0)
            out_arr[i:i + len(xb)] = vv.float().numpy()

        # Trade volume i0: cols 48..52
        tt = tG[rr][:, None, :].expand(-1, T, -1)
        pct = torch.special.ndtr(xd[..., 48:52]) * 99.0
        jt = pct.floor().clamp(0, 98).long()
        gt0 = torch.gather(tt, 2, jt)
        gkt = gt0 + (pct - jt) * (torch.gather(tt, 2, jt + 1) - gt0)
        dv_r = gkt @ tQ
        buy_out[i:i + len(xb)] = dv_r[..., 0].clamp_min(0.0).float().numpy()
        sell_out[i:i + len(xb)] = dv_r[..., 2].clamp_min(0.0).float().numpy()

    return e0_out, vb0_out, va0_out, buy_out, sell_out, evq_out


def build_causal_micro_features(e0, vb, va, buy, sell, evq):
    """Vectorized across N sequences, causal loop over T=10000 (~1.5s in numpy)."""
    N, T = e0.shape
    F_out = np.zeros((N, T - WARM, 10), dtype=np.float32)

    prev_dir = np.zeros(N, dtype=np.float32)
    streak = np.zeros(N, dtype=np.float32)
    eta8 = np.full(N, 0.5, dtype=np.float32)
    eta32 = np.full(N, 0.5, dtype=np.float32)
    eta128 = np.full(N, 0.5, dtype=np.float32)
    jmp16 = np.full(N, 2.0, dtype=np.float32)

    # Quote-episode L1 trade vs cancel accumulators
    init_b0 = vb[:, 0, 0].copy() + 1.0
    init_a0 = va[:, 0, 0].copy() + 1.0
    cum_buy = np.zeros(N, dtype=np.float32)
    cum_sell = np.zeros(N, dtype=np.float32)

    for t in range(T):
        de = e0[:, t]
        mv = np.abs(de) > 0.5
        sgn = np.sign(de)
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
        init_b0 = np.where(rst, vb[:, t, 0] + 1.0, init_b0)
        init_a0 = np.where(rst, va[:, t, 0] + 1.0, init_a0)
        cum_buy = np.where(rst, buy[:, t], cum_buy + buy[:, t])
        cum_sell = np.where(rst, sell[:, t], cum_sell + sell[:, t])

        if t >= WARM:
            k = t - WARM
            # Centered causal features:
            F_out[:, k, 0] = (eta8 - 0.5) * 2.0                          # fast continuation excess
            F_out[:, k, 1] = (eta32 - 0.5) * 2.0                         # medium continuation excess
            F_out[:, k, 2] = (eta128 - 0.5) * 2.0                        # slow sequence continuation excess
            F_out[:, k, 3] = np.tanh(streak / 3.0)                       # signed ongoing run streak
            F_out[:, k, 4] = np.tanh((np.abs(streak) - 1.0) / 2.0)       # unsigned run length
            F_out[:, k, 5] = np.clip(np.log2(jmp16 / 2.0), -1.0, 2.0)    # multi-tick jump size excess
            # Trade-driven L1 depletion imbalance vs net L1 depletion since ev_q0:
            tr_imb_ep = np.arcsinh(cum_buy / init_a0) - np.arcsinh(cum_sell / init_b0)
            net_dep_ep = np.log2((init_a0 / (va[:, t, 0] + 1.0)) / (init_b0 / (vb[:, t, 0] + 1.0)))
            F_out[:, k, 6] = np.clip(tr_imb_ep, -4.0, 4.0)
            F_out[:, k, 7] = np.clip(net_dep_ep / 3.0, -4.0, 4.0)
            # L2 thin-wall support behind L1:
            l12_imb = np.log2((vb[:, t, 0] + vb[:, t, 1] + 1.0) / (va[:, t, 0] + va[:, t, 1] + 1.0)) / 3.0
            l2_to_l1 = np.log2(((vb[:, t, 1] + 1.0) / (vb[:, t, 0] + 1.0)) / ((va[:, t, 1] + 1.0) / (va[:, t, 0] + 1.0))) / 3.0
            F_out[:, k, 8] = np.clip(l12_imb, -4.0, 4.0)
            F_out[:, k, 9] = np.clip(l2_to_l1, -4.0, 4.0)

    return F_out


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
    cell = np.asarray(np.load('/dev/shm/cl_r/valid_cell.npy', mmap_mode='r')[:, WARM:], dtype=np.int32)
    CT = np.clip(np.asarray(np.load('/dev/shm/cl_r/valid_tchCT.npy', mmap_mode='r')[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    Y = np.clip(np.asarray(VY[:, WARM:], dtype=np.float32), -CLIP, CLIP)
    M = np.asarray(VM[:, WARM:], dtype=np.float32)

    qw = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
    rw = np.where(vreg == 3, 1.4, 1.0)[:, None].astype(np.float32)
    MW = M * qw * rw

    # 1. Fast vectorized bincount calibration check on CT
    print('=== 1. VECTORIZED CALIBRATION CHECK ON SUPER-TEACHER CT ===', flush=True)
    rc_idx = (vreg[:, None] * 5 + cell).ravel()
    for fold_nm, idx_f in [('V1', v1), ('V2', v2)]:
        sel = np.zeros(len(VU), dtype=bool); sel[idx_f] = True
        m_s = (M[sel, :, None] * np.abs(Y[sel]))
        for r in range(4):
            sr = idx_f[vreg[idx_f] == r]
            wr = M[sr, :, None] * np.abs(Y[sr])
            sl = (wr * Y[sr] * CT[sr]).sum(dtype=np.float64) / ((wr * CT[sr]**2).sum(dtype=np.float64) + 1e-12)
            print(f'  {fold_nm} r{r}: slope={sl:.4f}', end='')
        print(flush=True)

    for mode in ['raw', 'reg_slope', 'reg_cell_slope']:
        P_cal = CT.copy()
        for tr_i, te_i in [(v1, v2), (v2, v1)]:
            rc_tr = (vreg[tr_i, None] * 5 + cell[tr_i])[:, :, None]
            rc_flat = np.broadcast_to(rc_tr, Y[tr_i].shape).ravel()
            w_flat = np.broadcast_to(M[tr_i, :, None], Y[tr_i].shape).ravel() * np.abs(Y[tr_i].ravel())
            num_rc = np.bincount(rc_flat, weights=w_flat * Y[tr_i].ravel() * CT[tr_i].ravel(), minlength=20)
            den_rc = np.bincount(rc_flat, weights=w_flat * (CT[tr_i].ravel() ** 2), minlength=20)
            if mode == 'reg_slope':
                slopes = np.ones(20, dtype=np.float32)
                for r in range(4):
                    s = num_rc[r*5:(r+1)*5].sum() / (den_rc[r*5:(r+1)*5].sum() + 1e-6)
                    slopes[r*5:(r+1)*5] = s
                P_cal[te_i] = np.clip(P_cal[te_i] * slopes[(vreg[te_i, None] * 5 + cell[te_i])][:, :, None], -CLIP, CLIP)
            elif mode == 'reg_cell_slope':
                slopes = np.ones(20, dtype=np.float32)
                for r in range(4):
                    base_s = num_rc[r*5:(r+1)*5].sum() / (den_rc[r*5:(r+1)*5].sum() + 1e-6)
                    for cb in range(5):
                        k = r * 5 + cb
                        slopes[k] = (num_rc[k] + 100.0 * base_s) / (den_rc[k] + 100.0)
                P_cal[te_i] = np.clip(P_cal[te_i] * slopes[(vreg[te_i, None] * 5 + cell[te_i])][:, :, None], -CLIP, CLIP)
        s_std = wpc_pair(Y, P_cal, M)
        s_tw = wpc_pair(Y, P_cal, MW)
        s_r3 = wpc_pair(Y[vreg == 3], P_cal[vreg == 3], M[vreg == 3])
        print(f'  [{mode:16s}] ALL_XF={s_std:.6f} | TEST_LIKE_XF={s_tw:.6f} | r3_XF={s_r3:.6f}', flush=True)

    # 2. Decode & build causal microstructural features
    print(f'\n=== 2. CAUSAL MICROSTRUCTURAL RESIDUAL PROBE (t={time.time()-t0:.1f}s) ===', flush=True)
    e0, vb, va, buy, sell, evq = decode_e0_and_l12_fast(VX, vreg)
    F = build_causal_micro_features(e0, vb, va, buy, sell, evq)
    fnames = ['eta8', 'eta32', 'eta128', 'streak_sgn', 'streak_abs', 'jmp16', 'tr_imb_ep', 'net_dep_ep', 'l12_imb', 'l2_to_l1']

    # Check both: (a) multiplicative amplitude modulation P * (1 + b * f_sym) for symmetric features [0,1,2,4,5],
    #             (b) directional additive residual + b * f_dir for antisymmetric features [3,6,7,8,9] (flipped sign for t1!).
    sym_idx = [0, 1, 2, 4, 5]
    dir_idx = [3, 6, 7, 8, 9]

    P_xf = CT.copy()
    for r in range(4):
        for tr_i, te_i in [(v1, v2), (v2, v1)]:
            ir_tr = tr_i[vreg[tr_i] == r]
            ir_te = te_i[vreg[te_i] == r]
            # Build design matrix Z of shape (N_rows * 2, 1 + len(sym) + len(dir))
            p_tr = CT[ir_tr]  # (n, T', 2)
            y_tr = Y[ir_tr]
            w_tr = (M[ir_tr, :, None] * np.abs(y_tr)).reshape(-1)
            keep = w_tr > 1e-6
            w_k = w_tr[keep].astype(np.float64)
            y_k = y_tr.reshape(-1)[keep].astype(np.float64)
            p_k = p_tr.reshape(-1)[keep].astype(np.float64)

            cols_tr = [p_k]
            for j in sym_idx:
                fj = np.repeat(F[ir_tr, :, j][:, :, None], 2, axis=2).reshape(-1)[keep].astype(np.float64)
                cols_tr.append(p_k * fj)
            for j in dir_idx:
                fj0 = F[ir_tr, :, j]
                # t0 = P_exit - ask (+ when mid goes up), t1 = bid - P_exit (- when mid goes up)
                fj_pair = np.stack([fj0, -fj0], axis=-1).reshape(-1)[keep].astype(np.float64)
                cols_tr.append(fj_pair)
            X_tr = np.stack(cols_tr, axis=1)
            XtWX = (X_tr.T * w_k) @ X_tr + np.diag([1e-3] + [500.0] * (X_tr.shape[1] - 1))
            XtWy = (X_tr.T * w_k) @ y_k
            beta = np.linalg.solve(XtWX, XtWy)
            if np.array_equal(tr_i, v1):
                top_s = ' '.join(f'{fnames[sym_idx[k]]}*P:{beta[1+k]:+.4f}' for k in range(len(sym_idx)))
                top_d = ' '.join(f'{fnames[dir_idx[k]]}:{beta[1+len(sym_idx)+k]:+.4f}' for k in range(len(dir_idx)))
                print(f'  r{r} V1-fit betas: p={beta[0]:.3f} | {top_s} | {top_d}', flush=True)

            # Predict on te_i
            p_te = CT[ir_te].astype(np.float64)
            out_te = beta[0] * p_te
            for k, j in enumerate(sym_idx):
                out_te += beta[1 + k] * p_te * F[ir_te, :, j][:, :, None]
            for k, j in enumerate(dir_idx):
                fj0 = F[ir_te, :, j]
                out_te += beta[1 + len(sym_idx) + k] * np.stack([fj0, -fj0], axis=-1)
            P_xf[ir_te] = np.clip(out_te, -CLIP, CLIP).astype(np.float32)

    print('\n=== OUT-OF-FOLD V1<->V2 GAIN OVER SUPER-TEACHER CT ===', flush=True)
    for r_nm, sel in [('ALL', slice(None)), ('r0', vreg == 0), ('r1', vreg == 1), ('r2', vreg == 2), ('r3', vreg == 3)]:
        b_s = wpc_pair(Y[sel], CT[sel], M[sel])
        n_s = wpc_pair(Y[sel], P_xf[sel], M[sel])
        b_q = wpc_pair(Y[sel], CT[sel], MW[sel])
        n_q = wpc_pair(Y[sel], P_xf[sel], MW[sel])
        print(f'  {r_nm:4s}: Unw {b_s:.6f} -> {n_s:.6f} ({n_s - b_s:+.6f}) | TestLike {b_q:.6f} -> {n_q:.6f} ({n_q - b_q:+.6f})', flush=True)


if __name__ == '__main__':
    main()
