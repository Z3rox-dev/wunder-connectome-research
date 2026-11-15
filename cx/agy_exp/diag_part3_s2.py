"""Part 3A (Bayes Moment Fusion vs Linear Blend on unseen V2) +
Part 3B (Dual-Gate Physical Candidates: OOP TRAIN->VALID + V1->V2 Binary verso/corsa/hazard on STW4T_s96).
"""
import os, sys, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, splits, wcorr_np, score, FASTSCAN
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import predict_wlob4

FASTSCAN[0] = True
dev = 'cuda'
t0_all = time.time()

def roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = y_sorted.sum()
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    _, inv, cnt = np.unique(y_score[order], return_inverse=True, return_counts=True)
    avg_ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    return float((avg_ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def bce_np(y_true, p_pred):
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

def fit_eval_logreg_gpu(X_tr, y_tr, X_te, y_te, l2=20.0):
    xt = torch.from_numpy(np.asarray(X_tr, np.float32)).to(dev)
    yt = torch.from_numpy(np.asarray(y_tr, np.float32)).to(dev)
    xe = torch.from_numpy(np.asarray(X_te, np.float32)).to(dev)
    mu = xt.mean(0, keepdim=True)
    sd = xt.std(0, keepdim=True).clamp_min(1e-5)
    xt_n = (xt - mu) / sd
    xe_n = (xe - mu) / sd
    w = nn.Parameter(torch.zeros(xt.shape[1], device=dev))
    b = nn.Parameter(torch.zeros(1, device=dev))
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn='strong_wolfe')
    n = float(len(yt))
    def closure():
        opt.zero_grad()
        lg = xt_n @ w + b
        loss = F.binary_cross_entropy_with_logits(lg, yt) + (0.5 * l2 / n) * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        pe = torch.sigmoid(xe_n @ w + b).cpu().numpy()
    return bce_np(y_te, pe), roc_auc_np(y_te, pe), (w.detach() / sd.squeeze(0)).cpu().numpy()

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
VUNIT = np.load(D + 'valid_unit.npy')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
vr = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
sp = splits()
v1_idx, v2_idx = sp['v1'], sp['v2']
vy_v2 = np.asarray(VY[v2_idx], dtype=np.float32)
vm_v2 = np.asarray(VM[v2_idx], dtype=bool)
vr_v2 = vr[v2_idx]

def load_w4_ckpt(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    m = WorldLOB4Net(
        ck['dscale'], hid=cfg['hid'], layers=cfg['layers'], cell=cfg['cell'],
        s_hid=cfg.get('s_hid', 48), inst_hid=cfg.get('inst_hid', 128),
        um_var=cfg.get('um_var', 3), odrop=0.0, hz=cfg.get('hz', 5)
    ).to(dev).eval()
    m.load_state_dict(ck['sd'], strict=True)
    return m

def load_w2_ckpt(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    m = WorldLOB2Net(
        ck['dscale'], hid=cfg['hid'], layers=cfg['layers'], cell=cfg['cell'],
        s_hid=cfg.get('s_hid', 48), inst_hid=cfg.get('inst_hid', 128),
        um_var=cfg.get('um_var', 3), odrop=0.0
    ).to(dev).eval()
    m.load_state_dict(ck['sd'], strict=True)
    return m

@torch.no_grad()
def eval_moments_w4(m, seq_idx):
    """Returns (P_std, N_tot, D_tot, P_bayes_internal, gl_out) on seq_idx."""
    Ns = len(seq_idx)
    P_std = np.zeros((Ns, L, 2), dtype=np.float32)
    N_tot = np.zeros((Ns, L, 2), dtype=np.float32)
    D_tot = np.zeros((Ns, L, 2), dtype=np.float32)
    P_bi  = np.zeros((Ns, L, 2), dtype=np.float32)
    gl_o  = np.zeros((Ns, L, 5), dtype=np.float32) if getattr(m, 'hz', 0) > 0 else None
    bs = 16
    for i0 in range(0, Ns, bs):
        sl = slice(i0, min(i0 + bs, Ns))
        bi = seq_idx[sl]
        B_ = len(bi)
        xb_full = torch.from_numpy(np.array(VX[bi], dtype=np.float32)).to(dev)
        rb = torch.from_numpy(vr[bi]).long().to(dev)
        m.tick_r = rb
        st = None
        for c in range(20):
            xc = xb_full[:, c * 1000:(c + 1) * 1000]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rnn_h, feat_st = st if st is not None else (None, None)
                if hasattr(m, 'hz'):
                    side_feats, pairs, glob_feat, spr_i0, new_feat_st = m.wfe(xc, rb, feat_st)
                    f_sp = m.spatial(side_feats, pairs, glob_feat, rb)
                    o, new_rnn_h = m.rnn(f_sp, rb, rnn_h) if m.is_rglru else m.rnn(f_sp, rnn_h)
                else:
                    side_feats, pairs, glob_feat, spr_i0, new_feat_st = m.wfe(xc, rb, feat_st)
                    f_sp = m.spatial(side_feats, pairs, glob_feat)
                    o, new_rnn_h = m.rnn(f_sp, rnn_h)
                st = (new_rnn_h, new_feat_st)
            hn = m.head_norm(o.float())
            if hasattr(m, 'r_hd_g'):
                hn = hn * m.r_hd_g[rb][:, None, :].float() + m.r_hd_b[rb][:, None, :].float()
            raw = F.linear(hn, m.head.weight.float(), m.head.bias.float())
            if getattr(m, 'hz', 0) > 0:
                H_ = m.hz
                lgc = raw[..., :H_ * 94].view(B_, 1000, H_, 2, 47)
                gl = raw[..., H_ * 94:]
                gp = gl.softmax(-1)[..., None, None]
                pr_y = (gp * lgc[..., :15].softmax(-1)).sum(2)
                pr_z = (gp * lgc[..., 15:].softmax(-1)).sum(2)
                gl_o[sl, c * 1000:(c + 1) * 1000] = gl.cpu().numpy()
            else:
                lgm = raw.view(B_, 1000, 2, 47)
                pr_y = lgm[..., :15].softmax(-1)
                pr_z = lgm[..., 15:].softmax(-1)
            m1_ = m.m1r[rb][:, None]
            m0_ = m.m0r[rb][:, None]
            Ny = (pr_y * m1_).sum(-1)
            Dy = (pr_y * m0_).sum(-1)
            py = Ny / (Dy + 1e-4)
            u_ = m.z_units[rb][:, None, None, None]
            yk_ = (u_ * (m.z_grid[None, None, None, :] - spr_i0[..., None, None].float())).clamp(-CLIP, CLIP)
            Nz = (pr_z * (yk_.abs() * yk_)).sum(-1)
            Dz = (pr_z * yk_.abs()).sum(-1)
            pz = Nz / (Dz + 1e-4)
            w15_ = m.w15[rb][:, None, None]
            p_s = w15_ * py + (1.0 - w15_) * pz
            N_c = w15_ * Ny + (1.0 - w15_) * Nz
            D_c = w15_ * Dy + (1.0 - w15_) * Dz
            p_b = N_c / (D_c + 1e-4)
            P_std[sl, c * 1000:(c + 1) * 1000] = p_s.cpu().numpy()
            N_tot[sl, c * 1000:(c + 1) * 1000] = N_c.cpu().numpy()
            D_tot[sl, c * 1000:(c + 1) * 1000] = D_c.cpu().numpy()
            P_bi[sl, c * 1000:(c + 1) * 1000]  = p_b.cpu().numpy()
    return P_std, N_tot, D_tot, P_bi, gl_o

print("=== PART 3A: BAYES MOMENT FUSION (N1+N2)/(D1+D2) VS LINEAR BLEND ON UNSEEN V2 ===", flush=True)
m_w4t = load_w4_ckpt('/dev/shm/agy_w4/STW4T_s96.pt')
m_w4m = load_w4_ckpt('/dev/shm/agy_w4/STW4MT_s96.pt')
m_w2c = load_w2_ckpt('/dev/shm/cl_r/STW2C_s96.pt')

pw4t, nw4t, dw4t, pbi_w4t, gl_v2 = eval_moments_w4(m_w4t, v2_idx)
pw4m, nw4m, dw4m, pbi_w4m, _     = eval_moments_w4(m_w4m, v2_idx)
pw2c, nw2c, dw2c, pbi_w2c, _     = eval_moments_w4(m_w2c, v2_idx)

for nm, P in [
    ('STW4T std (w15*py + w32*pz)', pw4t),
    ('STW4T internal Bayes (Ny+Nz)/(Dy+Dz)', pbi_w4t),
    ('0.55 W4T + 0.45 W2C LINEAR', 0.55 * pw4t + 0.45 * pw2c),
    ('0.55 W4T + 0.45 W2C BAYES (N/D)', (0.55 * nw4t + 0.45 * nw2c) / (0.55 * dw4t + 0.45 * dw2c + 1e-4)),
    ('0.55 W4T + 0.45 W4M LINEAR', 0.55 * pw4t + 0.45 * pw4m),
    ('0.55 W4T + 0.45 W4M BAYES (N/D)', (0.55 * nw4t + 0.45 * nw4m) / (0.55 * dw4t + 0.45 * dw4m + 1e-4)),
]:
    rs = [score(vy_v2[vr_v2 == r], P[vr_v2 == r], vm_v2[vr_v2 == r])[0] for r in range(4)]
    print(f"  {nm:38s} | ALL={score(vy_v2, P, vm_v2)[0]:.5f} | r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f} r3={rs[3]:.5f}", flush=True)

print("\n=== PART 3B: DUAL-GATE PHYSICAL CANDIDATES (EXACT dt_log_knots + OOP TRAIN->VALID + V1->V2 VERSO/HAZARD) ===", flush=True)
dv_tab = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
dq_tab = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
dt_tab = torch.load('/workspace/cx/agy_exp/dt_log_knots.pt', map_location='cpu', weights_only=False)['log_dt'].double().numpy()

v_sl_np = np.exp(dv_tab['L'].double().numpy())
v_cum_np = np.concatenate([np.zeros((4, 1)), np.cumsum(v_sl_np, 1)[:, :-1]], 1)
vA_np = dv_tab['A'].double().numpy()
c0_np = np.asarray(dv_tab['c0'], dtype=np.float64)
pq_np = dq_tab['q'].double().numpy()
pA0_np = (dq_tab['A0'] / dq_tab['nw']).double().numpy()
pA1_np = (dq_tab['A1'] / dq_tab['nw']).double().numpy()

@torch.no_grad()
def extract_phys_features_gpu(X_mm, seq_idx, r_arr):
    v_sl_t = torch.tensor(v_sl_np, device=dev, dtype=torch.float64)
    v_cum_t = torch.tensor(v_cum_np, device=dev, dtype=torch.float64)
    vA_t = torch.tensor(vA_np, device=dev, dtype=torch.float64)
    c0_t = torch.tensor(c0_np, device=dev, dtype=torch.float64)
    pq_t = torch.tensor(pq_np, device=dev, dtype=torch.float64)
    pA0_t = torch.tensor(pA0_np, device=dev, dtype=torch.float64)
    pA1_t = torch.tensor(pA1_np, device=dev, dtype=torch.float64)
    dtk_t = torch.tensor(dt_tab, device=dev, dtype=torch.float64)

    N_s = len(seq_idx)
    out_f = np.zeros((N_s, L, 10), dtype=np.float32)
    bs = 32
    for i0 in range(0, N_s, bs):
        sl = slice(i0, min(i0 + bs, N_s))
        bi = seq_idx[sl]
        B_ = len(bi)
        xb = torch.from_numpy(np.array(X_mm[bi], dtype=np.float32)).to(dev)
        xc = torch.where(torch.isfinite(xb), xb, torch.zeros_like(xb))
        rb = torch.from_numpy(r_arr[bi]).long().to(dev)
        xd = xc.double()

        def gq(z):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            vs = v_sl_t[rb][:, None, :].expand(-1, L, -1)
            vc = v_cum_t[rb][:, None, :].expand(-1, L, -1)
            return torch.gather(vc, 2, j) + (pc - j) * torch.gather(vs, 2, j)

        def gk(z, tab):
            pc = torch.special.ndtr(z) * 99.0
            j = pc.floor().clamp(0, 98).long()
            tb = tab[rb][:, None, :].expand(-1, L, -1)
            g0 = torch.gather(tb, 2, j)
            return g0 + (pc - j) * (torch.gather(tb, 2, j + 1) - g0)

        c0b = c0_t[rb][:, None, None]
        nb0 = ((gq(xd[..., 22:33]) + c0b) @ vA_t[0])[..., 1].clamp_min(0.0).float()
        na0 = ((gq(xd[..., 33:44]) + c0b) @ vA_t[1])[..., 1].clamp_min(0.0).float()
        nb1 = ((gq(xd[..., 74:85]) + c0b) @ vA_t[2])[..., 1].clamp_min(0.0).float()
        na1 = ((gq(xd[..., 85:96]) + c0b) @ vA_t[3])[..., 1].clamp_min(0.0).float()

        mb0 = gk(xd[..., 0:11], pq_t) @ pA0_t.T
        ma0 = gk(xd[..., 11:22], pq_t) @ pA1_t.T
        mb1 = gk(xd[..., 52:63], pq_t) @ pA0_t.T
        ma1 = gk(xd[..., 63:74], pq_t) @ pA1_t.T
        e0 = (0.5 * (mb0[..., 0].round() + ma0[..., 0].round())).float()
        e0[:, 0] = 0.0
        e1 = (0.5 * (mb1[..., 0].round() + ma1[..., 0].round())).float()
        e1[:, 0] = 0.0
        spr0 = (0.5 * ((-mb0[..., 1]).round() + (-ma0[..., 1]).round())).clamp(1.0, 16.0).float()
        spr1 = (0.5 * ((-mb1[..., 1]).round() + (-ma1[..., 1]).round())).clamp(1.0, 16.0).float()

        micro0 = ((nb0 - na0) / (nb0 + na0 + 1.0)) * torch.log2(spr0 + 1.0)
        micro1 = ((nb1 - na1) / (nb1 + na1 + 1.0)) * torch.log2(spr1 + 1.0)
        l1imb0 = torch.log2((nb0 + 1.0) / (na0 + 1.0)).clamp(-8.0, 8.0) / 4.0
        l1imb1 = torch.log2((nb1 + 1.0) / (na1 + 1.0)).clamp(-8.0, 8.0) / 4.0

        d_nb0 = nb0 - torch.cat([nb0[:, :1], nb0[:, :-1]], 1)
        d_na0 = na0 - torch.cat([na0[:, :1], na0[:, :-1]], 1)
        ev_q0 = (xc[..., 110] < -5.0)
        ofi0 = torch.where(ev_q0, e0.clamp(-2.0, 2.0), torch.asinh((d_nb0 - d_na0) / (nb0 + na0 + 2.0)).clamp(-4.0, 4.0))
        d_nb1 = nb1 - torch.cat([nb1[:, :1], nb1[:, :-1]], 1)
        d_na1 = na1 - torch.cat([na1[:, :1], na1[:, :-1]], 1)
        ev_q1 = (e1.abs() > 0.5)
        ofi1 = torch.where(ev_q1, e1.clamp(-2.0, 2.0), torch.asinh((d_nb1 - d_na1) / (nb1 + na1 + 2.0)).clamp(-4.0, 4.0))

        log_dt = gk(xd[..., 104:105], dtk_t).squeeze(-1).float()
        dt_us = torch.exp(log_dt).clamp(1.0, 500000.0)
        is_burst = (dt_us <= 4.0).float()

        lb0 = torch.log2(nb0 + 1.0)
        la0 = torch.log2(na0 + 1.0)
        init_b = lb0[:, 0].clone()
        init_a = la0[:, 0].clone()
        max_b = lb0[:, 0].clone()
        max_a = la0[:, 0].clone()
        burst_acc = torch.zeros(B_, device=dev)
        p_ofi0 = torch.zeros(B_, device=dev)
        r_ofi0 = torch.zeros(B_, device=dev)
        p_ofi1 = torch.zeros(B_, device=dev)
        r_ofi1 = torch.zeros(B_, device=dev)

        f_tens = torch.empty((B_, L, 10), device=dev, dtype=torch.float32)
        a_p0 = torch.exp(-dt_us / 1000.0)
        a_p1 = torch.exp(-dt_us / 5000.0)

        for t in range(L):
            ev = ev_q0[:, t]
            lb_t = lb0[:, t]
            la_t = la0[:, t]
            init_b = torch.where(ev, lb_t, init_b)
            init_a = torch.where(ev, la_t, init_a)
            max_b = torch.where(ev, lb_t, torch.maximum(max_b, lb_t))
            max_a = torch.where(ev, la_t, torch.maximum(max_a, la_t))

            ib = is_burst[:, t]
            burst_acc = ib * burst_acc + ofi0[:, t]
            p_ofi0 = a_p0[:, t] * p_ofi0 + ofi0[:, t]
            r_ofi0 = (7.0 / 8.0) * r_ofi0 + ofi0[:, t]
            p_ofi1 = a_p1[:, t] * p_ofi1 + ofi1[:, t]
            r_ofi1 = (31.0 / 32.0) * r_ofi1 + ofi1[:, t]

            f_tens[:, t, 0] = (lb_t - init_b) - (la_t - init_a)
            f_tens[:, t, 1] = (lb_t - max_b) - (la_t - max_a)
            f_tens[:, t, 2] = -0.5 * ((lb_t - max_b) + (la_t - max_a))
            f_tens[:, t, 3] = torch.asinh(burst_acc)
            f_tens[:, t, 4] = torch.asinh(p_ofi0 / 2.5) - torch.asinh(r_ofi0 / 2.5)
            f_tens[:, t, 5] = torch.asinh(p_ofi1 / 4.0) - torch.asinh(r_ofi1 / 4.0)

        f_tens[:, :, 6] = micro1 - micro0
        f_tens[:, :, 7] = l1imb1 - l1imb0
        f_tens[:, :, 8] = (log_dt - 5.0) / 3.0
        f_tens[:, :, 9] = xc[..., 111]
        out_f[sl] = f_tens.cpu().numpy()
    return out_f

TX, TY = load('train')
TW = np.load(D + 'train_pm.npy', mmap_mode='r')
TUNIT = np.load(D + 'train_unit.npy')
tr_r = np.argmin(np.abs(TUNIT[:, None] - UNITS[None]), 1)
TQ0_T = np.load('/dev/shm/train_tchTQ0.npy', mmap_mode='r')
TQ0_V = np.load('/dev/shm/valid_tchTQ0.npy', mmap_mode='r')

rng = np.random.RandomState(42)
tr_sub = np.concatenate([rng.choice(np.flatnonzero(tr_r == r), 300, replace=False) for r in range(4)])
tr_sub.sort()

F_tr = extract_phys_features_gpu(TX, tr_sub, tr_r)
F_va = extract_phys_features_gpu(VX, np.arange(1873), vr)

f_names = ['q_draw_init', 'q_draw_max', 'burst_ofi0', 'phys_m_row_ofi0', 'phys_m_row_ofi1', 'micro1_m_0', 'l1imb1_m_0']
f_cols = [0, 1, 3, 4, 5, 6, 7]
print("\n--- Gate A: Cross-Period Antisymmetric Feature Betas (TRAIN vs VALID-V1) on TQ0 Residual ---", flush=True)
for fi, fnm in zip(f_cols, f_names):
    b_tr, b_v1, d_oop = [], [], []
    for r in range(4):
        ms_t = (tr_r[tr_sub] == r)
        yt = np.clip(np.asarray(TY[tr_sub[ms_t], WARM:], np.float64), -CLIP, CLIP)
        pt = np.clip(np.asarray(TQ0_T[tr_sub[ms_t], WARM:], np.float64), -CLIP, CLIP)
        wt = np.asarray(TW[tr_sub[ms_t], WARM:], np.float64)
        xt = F_tr[ms_t, WARM:, fi].astype(np.float64)
        w0, w1 = np.abs(yt[..., 0]) * wt, np.abs(yt[..., 1]) * wt
        bt = np.sum(w0 * xt * (yt[..., 0] - pt[..., 0]) - w1 * xt * (yt[..., 1] - pt[..., 1])) / (np.sum((w0 + w1) * xt * xt) + 1e4)

        v1_r = v1_idx[vr[v1_idx] == r]
        yv1 = np.clip(np.asarray(VY[v1_r, WARM:], np.float64), -CLIP, CLIP)
        pv1 = np.clip(np.asarray(TQ0_V[v1_r, WARM:], np.float64), -CLIP, CLIP)
        mv1 = np.asarray(VM[v1_r, WARM:], bool)
        xv1 = F_va[v1_r, WARM:, fi][mv1].astype(np.float64)
        yv1m, pv1m = yv1[mv1], pv1[mv1]
        wv0, wv1 = np.abs(yv1m[:, 0]), np.abs(yv1m[:, 1])
        bv = np.sum(wv0 * xv1 * (yv1m[:, 0] - pv1m[:, 0]) - wv1 * xv1 * (yv1m[:, 1] - pv1m[:, 1])) / (np.sum((wv0 + wv1) * xv1 * xv1) + 1e4)

        va_r = np.flatnonzero(vr == r)
        yva = np.asarray(VY[va_r], np.float32)
        pva = np.array(TQ0_V[va_r], dtype=np.float32)
        mva = np.asarray(VM[va_r], bool)
        pva_new = pva.copy()
        pva_new[:, WARM:, 0] += bt * F_va[va_r, WARM:, fi]
        pva_new[:, WARM:, 1] -= bt * F_va[va_r, WARM:, fi]
        d_r = score(yva, pva_new, mva)[0] - score(yva, pva, mva)[0]
        b_tr.append(round(bt, 5))
        b_v1.append(round(bv, 5))
        d_oop.append(round(d_r, 5))
    print(f"  {fnm:18s} | b_TRAIN={b_tr} | b_V1={b_v1} | OOP_dWcorr_r0..3={d_oop}", flush=True)

print("\n--- Gate B1: Binary VERSO (y0 > y1) Log-Loss on Unseen V2 on top of STW4T_s96 (V1 fit -> V2 eval) ---", flush=True)
p_w4t_v1 = predict_wlob4(m_w4t, VX, v1_idx, bs=24, dev=dev, amp=True)
for r in range(4):
    s1 = v1_idx[vr[v1_idx] == r]
    s2_ = np.flatnonzero(vr_v2 == r)
    s2_glob = v2_idx[s2_]

    y1_ = np.asarray(VY[s1, WARM:], np.float32)
    m1_ = np.asarray(VM[s1, WARM:], bool) & (np.abs(y1_[..., 0] - y1_[..., 1]) > 1e-4)
    b1_ = (p_w4t_v1[vr[v1_idx] == r, WARM:, 0] - p_w4t_v1[vr[v1_idx] == r, WARM:, 1])[m1_][:, None]
    t1_ = (y1_[..., 0] > y1_[..., 1])[m1_].astype(np.float32)
    f1_ = F_va[s1, WARM:][m1_][:, f_cols]

    y2_ = vy_v2[s2_, WARM:]
    m2_ = vm_v2[s2_, WARM:] & (np.abs(y2_[..., 0] - y2_[..., 1]) > 1e-4)
    b2_ = (p_w4t_v2[s2_, WARM:, 0] - p_w4t_v2[s2_, WARM:, 1])[m2_][:, None] if 'p_w4t_v2' in globals() else (pw4t[s2_, WARM:, 0] - pw4t[s2_, WARM:, 1])[m2_][:, None]
    t2_ = (y2_[..., 0] > y2_[..., 1])[m2_].astype(np.float32)
    f2_ = F_va[s2_glob, WARM:][m2_][:, f_cols]

    ll0, auc0, _ = fit_eval_logreg_gpu(b1_, t1_, b2_, t2_, l2=1.0)
    ll1, auc1, w_all = fit_eval_logreg_gpu(np.hstack([b1_, f1_]), t1_, np.hstack([b2_, f2_]), t2_, l2=50.0)
    print(f"  r{r} VERSO on STW4T | base_LL={ll0:.5f} (AUC={auc0:.4f}) -> +phys7_LL={ll1:.5f} (AUC={auc1:.4f}, dLL={ll1 - ll0:+.5f})", flush=True)

# Compute true horizon buckets on V2 for Gate B2
def compute_true_h(X_sub):
    N, L_, _ = X_sub.shape
    ev = np.asarray(X_sub[:, :, 110], dtype=np.float32) < -5.0
    h_out = np.full((N, L_), 99999, dtype=np.int32)
    kn_out = np.zeros((N, L_), dtype=bool)
    for i in range(N):
        nxt = 99999
        kn = False
        e_row = ev[i]
        ho = h_out[i]
        ko = kn_out[i]
        for t in range(L_ - 1, -1, -1):
            ho[t] = nxt
            ko[t] = kn
            if e_row[t]:
                nxt = 1
                kn = True
            elif kn:
                nxt += 1
    return h_out, kn_out

h_v2, kn_v2 = compute_true_h(VX[v2_idx])
hb_v2 = np.digitize(h_v2, np.array([4, 16, 64, 256], dtype=np.int32))

print("\n--- Gate B2: Causal Hazard (h < 16) Log-Loss & AUC on Unseen V2 on top of STW4T_s96 gl ---", flush=True)
for r in range(4):
    s2_ = np.flatnonzero(vr_v2 == r)
    ev_s = s2_[::2]
    od_s = s2_[1::2]
    def get_hz_xy(sub_i):
        g_sub = v2_idx[sub_i]
        m_ = vm_v2[sub_i, WARM:] & kn_v2[sub_i, WARM:]
        gl_b = gl_v2[sub_i, WARM:][m_]
        f_b = F_va[g_sub, WARM:][m_]
        # Also include raw a0..a7 from VX!
        x_ex = np.asarray(VX[g_sub, WARM:, 104:112], dtype=np.float32)[m_]
        f_sym = np.column_stack([f_b[:, 2], f_b[:, 8], f_b[:, 9], np.abs(f_b[:, 1]), np.abs(f_b[:, 3]), x_ex])
        y_b = (hb_v2[sub_i, WARM:][m_] < 2).astype(np.float32)
        return gl_b, f_sym, y_b
    g_tr, fs_tr, y_tr = get_hz_xy(ev_s)
    g_te, fs_te, y_te = get_hz_xy(od_s)
    ll0, auc0, _ = fit_eval_logreg_gpu(g_tr, y_tr, g_te, y_te, l2=1.0)
    ll1, auc1, _ = fit_eval_logreg_gpu(np.hstack([g_tr, fs_tr]), y_tr, np.hstack([g_te, fs_te]), y_te, l2=20.0)
    print(f"  r{r} HAZARD(h<16) on STW4T gl | LL: {ll0:.5f} -> {ll1:.5f} (dLL={ll1 - ll0:+.5f}) | AUC: {auc0:.4f} -> {auc1:.4f}", flush=True)

print(f"\nDONE in {time.time() - t0_all:.1f}s", flush=True)
