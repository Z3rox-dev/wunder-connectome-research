"""Fast GPU-vectorized Part 3B (no Python row loops -> ~25s total):
  - Gate A: Cross-period TRAIN -> VALID OOP check on antisymmetric physical candidates
  - Gate B1: V1 -> V2 binary VERSO (y0 > y1) log-loss & AUC on top of STW4T_s96
  - Gate B2: V1 -> V2 & OOP causal HAZARD (h <= 4 and h <= 16) log-loss & AUC on top of STW4T_s96's gl_
"""
import os, sys, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/workspace/cx')
import common
from common import D, L, WARM, CLIP, load, splits, score, FASTSCAN
import linscan
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.train_wlob4 import calc_horizon_buckets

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

def fit_eval_logreg_gpu(X_tr, y_tr, X_te, y_te, l2=25.0):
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
    return bce_np(y_te, pe), roc_auc_np(y_te, pe)

VX, VY = load('valid')
VM = np.load(D + 'valid_m.npy', mmap_mode='r')
VUNIT = np.load(D + 'valid_unit.npy')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
vr = np.argmin(np.abs(VUNIT[:, None] - UNITS[None]), 1)
sp = splits()
v1_idx, v2_idx = sp['v1'], sp['v2']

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
tG_np = dq_tab['dvG'].double().numpy()
tQ_np = dq_tab['dvQ'].double().numpy()

@torch.no_grad()
def extract_phys_fast_gpu(X_mm, seq_idx, r_arr):
    """100% vectorized via linscan.linrec + cummax:
    Antisymmetric cols (0..8):
      0: q_draw_init       (lb0 - init_lb0) - (la0 - init_la0)
      1: ep_tr_wipe_change on quote-change row: asinh(buy0/(va0_prev+1)) - asinh(sell0/(vb0_prev+1)), held w/ 0.96 decay
      2: ep_tr_cum_dec     since quote change (incl change row): cum (buy0/(init_a0+1) - sell0/(init_b0+1)) w/ 0.992 decay
      3: ep_tr_cum_raw     undecayed episode version of col 2
      4: burst_ofi0        atomic packet (dt_us <= 4us) OFI accumulator
      5: phys_m_row_ofi0   physical clock (tau=1ms) minus row-EMA (tau=8) OFI0
      6: phys_m_row_ofi1   physical clock (tau=5ms) minus row-EMA (tau=32) OFI1
      7: micro1_m_0        micro1 - micro0
      8: l1imb1_m_0        l1imb1 - l1imb0
    Symmetric Hazard cols (9..16):
      9: log_dt_norm       (log_dt - 5.0) / 3.0
     10: dt_ema_fast       physical inter-arrival EMA (tau=8 rows) of log_dt_norm
     11: thin_l1           -min(lb0, la0) / 3.0  (queue thinness -> touch hazard!)
     12: max_q_depl        max(init_lb0 - lb0, init_la0 - la0) / 3.0 (worst-side L1 queue depletion!)
     13: ep_tr_tot_dec     log1p(cum (buy0/(init_a0+1) + sell0/(init_b0+1)) w/ 0.99 decay)
     14: spr0_l            log2(spr0) - 1.0
     15: hawk_act          asinh(EMA_8(ev_q0 + has_tr0 + i1_chg))
    """
    v_sl_t = torch.tensor(v_sl_np, device=dev, dtype=torch.float64)
    v_cum_t = torch.tensor(v_cum_np, device=dev, dtype=torch.float64)
    vA_t = torch.tensor(vA_np, device=dev, dtype=torch.float64)
    c0_t = torch.tensor(c0_np, device=dev, dtype=torch.float64)
    pq_t = torch.tensor(pq_np, device=dev, dtype=torch.float64)
    pA0_t = torch.tensor(pA0_np, device=dev, dtype=torch.float64)
    pA1_t = torch.tensor(pA1_np, device=dev, dtype=torch.float64)
    tG_t = torch.tensor(tG_np, device=dev, dtype=torch.float64)
    tQ_t = torch.tensor(tQ_np, device=dev, dtype=torch.float64)
    dtk_t = torch.tensor(dt_tab, device=dev, dtype=torch.float64)

    N_s = len(seq_idx)
    out_f = np.zeros((N_s, L, 16), dtype=np.float32)
    bs = 32
    t_idx = torch.arange(L, device=dev)[None, :]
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

        nb0_prev = torch.cat([nb0[:, :1], nb0[:, :-1]], 1)
        na0_prev = torch.cat([na0[:, :1], na0[:, :-1]], 1)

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

        dv0 = gk(xd[..., 48:52], tG_t) @ tQ_t
        buy0 = dv0[..., 0].clamp_min(0.0).float()
        sell0 = dv0[..., 2].clamp_min(0.0).float()

        ev_bool = (xc[..., 110] < -5.0)
        ev_bool[:, 0] = True
        ev_f = ev_bool.float()
        one_m_ev = 1.0 - ev_f

        # Vectorized episode start gather via cummax of event indices!
        last_ev_idx = torch.cummax(torch.where(ev_bool, t_idx.expand(B_, L), torch.zeros_like(t_idx).expand(B_, L)), dim=1)[0]
        init_nb0 = torch.gather(nb0, 1, last_ev_idx)
        init_na0 = torch.gather(na0, 1, last_ev_idx)
        lb0 = torch.log2(nb0 + 1.0)
        la0 = torch.log2(na0 + 1.0)
        init_lb0 = torch.gather(lb0, 1, last_ev_idx)
        init_la0 = torch.gather(la0, 1, last_ev_idx)

        # On quote-change row itself, trade wiped out PREVIOUS queue (na0_prev / nb0_prev); after, depletes init_na0 / init_nb0!
        ref_a0 = torch.where(ev_bool, na0_prev, init_na0)
        ref_b0 = torch.where(ev_bool, nb0_prev, init_nb0)
        tr_rel_buy = (buy0 / (ref_a0 + 1.0)).clamp(0.0, 8.0)
        tr_rel_sell = (sell0 / (ref_b0 + 1.0)).clamp(0.0, 8.0)
        tr_rel_diff = tr_rel_buy - tr_rel_sell
        tr_rel_sum = tr_rel_buy + tr_rel_sell
        wipe_ev = ev_f * (torch.asinh(buy0 / (na0_prev + 1.0)) - torch.asinh(sell0 / (nb0_prev + 1.0))).clamp(-4.0, 4.0)

        micro0 = ((nb0 - na0) / (nb0 + na0 + 1.0)) * torch.log2(spr0 + 1.0)
        micro1 = ((nb1 - na1) / (nb1 + na1 + 1.0)) * torch.log2(spr1 + 1.0)
        l1imb0 = (lb0 - la0).clamp(-8.0, 8.0) / 4.0
        l1imb1 = (torch.log2(nb1 + 1.0) - torch.log2(na1 + 1.0)).clamp(-8.0, 8.0) / 4.0

        d_nb0 = nb0 - nb0_prev
        d_na0 = na0 - na0_prev
        ofi0 = torch.where(ev_bool, e0.clamp(-2.0, 2.0), torch.asinh((d_nb0 - d_na0) / (nb0 + na0 + 2.0)).clamp(-4.0, 4.0))
        nb1_prev = torch.cat([nb1[:, :1], nb1[:, :-1]], 1)
        na1_prev = torch.cat([na1[:, :1], na1[:, :-1]], 1)
        ofi1 = torch.where(e1.abs() > 0.5, e1.clamp(-2.0, 2.0), torch.asinh(((nb1 - nb1_prev) - (na1 - na1_prev)) / (nb1 + na1 + 2.0)).clamp(-4.0, 4.0))

        log_dt = gk(xd[..., 104:105], dtk_t).squeeze(-1).float()
        dt_us = torch.exp(log_dt).clamp(1.0, 500000.0)
        is_burst = (dt_us <= 4.0).float()
        log_dt_n = (log_dt - 5.0) / 3.0
        act_tot = (ev_f + ((buy0 + sell0) > 0.5).float() + (e1.abs() > 0.5).float())

        # Single fused Triton linscan over 10 channels!
        a_scan = torch.stack([
            one_m_ev * 0.96,                 # 0: wipe_ev held w/ 0.96 decay
            one_m_ev * 0.992,                # 1: ep_tr_cum_dec (resets BEFORE adding current row!)
            one_m_ev,                        # 2: ep_tr_cum_raw
            is_burst,                        # 3: burst_ofi0
            torch.exp(-dt_us / 1000.0),      # 4: p_ofi0
            torch.full_like(dt_us, 7.0/8.0), # 5: r_ofi0
            torch.exp(-dt_us / 5000.0),      # 6: p_ofi1
            torch.full_like(dt_us, 31.0/32.0), # 7: r_ofi1
            torch.full_like(dt_us, 7.0/8.0), # 8: dt_ema_fast
            one_m_ev * 0.99,                 # 9: ep_tr_tot_dec
            torch.full_like(dt_us, 7.0/8.0), # 10: hawk_act
        ], dim=-1).contiguous()
        b_scan = torch.stack([
            wipe_ev,
            tr_rel_diff,
            tr_rel_diff,
            ofi0,
            ofi0,
            ofi0,
            ofi1,
            ofi1,
            log_dt_n / 8.0,
            tr_rel_sum,
            act_tot / 8.0,
        ], dim=-1).contiguous()
        h0_scan = torch.zeros((B_, 11), device=dev, dtype=torch.float32)
        sc = linscan.linrec(a_scan, b_scan, h0_scan)

        f = torch.empty((B_, L, 16), device=dev, dtype=torch.float32)
        f[..., 0] = ((lb0 - init_lb0) - (la0 - init_la0)).clamp(-6.0, 6.0) / 3.0
        f[..., 1] = sc[..., 0]
        f[..., 2] = torch.asinh(sc[..., 1]).clamp(-4.0, 4.0)
        f[..., 3] = torch.asinh(sc[..., 2]).clamp(-4.0, 4.0)
        f[..., 4] = torch.asinh(sc[..., 3]).clamp(-4.0, 4.0)
        f[..., 5] = torch.asinh(sc[..., 4] / 2.5) - torch.asinh(sc[..., 5] / 2.5)
        f[..., 6] = torch.asinh(sc[..., 6] / 4.0) - torch.asinh(sc[..., 7] / 4.0)
        f[..., 7] = micro1 - micro0
        f[..., 8] = l1imb1 - l1imb0
        f[..., 9] = log_dt_n
        f[..., 10] = sc[..., 8]
        f[..., 11] = -torch.minimum(lb0, la0) / 3.0
        f[..., 12] = torch.maximum(init_lb0 - lb0, init_la0 - la0).clamp(0.0, 9.0) / 3.0
        f[..., 13] = torch.log1p(sc[..., 9].clamp_min(0.0)).clamp(0.0, 4.0)
        f[..., 14] = torch.log2(spr0) - 1.0
        f[..., 15] = torch.asinh(sc[..., 10] * 4.0)
        out_f[sl] = f.cpu().numpy()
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

F_tr = extract_phys_fast_gpu(TX, tr_sub, tr_r)
F_va = extract_phys_fast_gpu(VX, np.arange(1873), vr)
print(f"[Extracted physical features on 1200 train + 1873 valid seqs in {time.time()-t0_all:.1f}s]", flush=True)

asym_names = [
    'q_draw_init', 'ep_tr_wipe_chg', 'ep_tr_cum_dec', 'ep_tr_cum_raw',
    'burst_ofi0', 'phys_m_row_ofi0', 'phys_m_row_ofi1', 'micro1_m_0', 'l1imb1_m_0'
]
print("\n--- Gate A: Cross-Period Antisymmetric Betas (TRAIN vs VALID-V1) & OOP dWcorr on TQ0 ---", flush=True)
for fi, fnm in enumerate(asym_names):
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
    print(f"  {fnm:16s} | b_TRAIN={b_tr} | b_V1={b_v1} | OOP_dWcorr_r0..3={d_oop}", flush=True)

# Evaluate STW4T_s96 predictions + hazard logits gl on ALL valid (V1 + V2) in one fast GPU pass
ck = torch.load('/dev/shm/agy_w4/STW4T_s96.pt', map_location='cpu', weights_only=False)
cfg = ck['cfg']
m_w4t = WorldLOB4Net(
    ck['dscale'], hid=cfg['hid'], layers=cfg['layers'], cell=cfg['cell'],
    s_hid=cfg['s_hid'], inst_hid=cfg['inst_hid'], um_var=cfg['um_var'], odrop=0.0, hz=cfg['hz']
).to(dev).eval()
m_w4t.load_state_dict(ck['sd'], strict=True)

P_w4_all = np.zeros((1873, L, 2), dtype=np.float32)
GL_w4_all = np.zeros((1873, L, 5), dtype=np.float32)
HB_all = np.zeros((1873, L), dtype=np.int64)
KN_all = np.zeros((1873, L), dtype=bool)

with torch.no_grad():
    for i0 in range(0, 1873, 24):
        sl = slice(i0, min(i0 + 24, 1873))
        xb = torch.from_numpy(np.array(VX[sl], dtype=np.float32)).to(dev)
        rb = torch.from_numpy(vr[sl]).long().to(dev)
        hb_b, kn_b = calc_horizon_buckets(xb, [4, 16, 64, 256])
        HB_all[sl] = hb_b.cpu().numpy()
        KN_all[sl] = (kn_b > 0.5).cpu().numpy()
        m_w4t.tick_r = rb
        st = None
        for c in range(8):
            xc = xb[:, c * 2500:(c + 1) * 2500]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o, st = m_w4t(xc, st)
            of = o.float()
            P_w4_all[sl, c * 2500:(c + 1) * 2500] = of[..., :2].cpu().numpy()
            GL_w4_all[sl, c * 2500:(c + 1) * 2500] = of[..., -5:].cpu().numpy()

print("\n--- Gate B1: Binary VERSO (y0 > y1) Log-Loss on Unseen V2 on top of STW4T_s96 ---", flush=True)
for r in range(4):
    s1 = v1_idx[vr[v1_idx] == r]
    s2 = v2_idx[vr[v2_idx] == r]
    y1 = np.asarray(VY[s1, WARM:], np.float32)
    m1 = np.asarray(VM[s1, WARM:], bool) & (np.abs(y1[..., 0] - y1[..., 1]) > 1e-4)
    b1 = np.stack([
        P_w4_all[s1, WARM:, 0][m1] - P_w4_all[s1, WARM:, 1][m1],
        P_w4_all[s1, WARM:, 0][m1] + P_w4_all[s1, WARM:, 1][m1],
    ], axis=1)
    t1 = (y1[..., 0] > y1[..., 1])[m1].astype(np.float32)
    f1 = F_va[s1, WARM:, :9][m1]

    y2 = np.asarray(VY[s2, WARM:], np.float32)
    m2 = np.asarray(VM[s2, WARM:], bool) & (np.abs(y2[..., 0] - y2[..., 1]) > 1e-4)
    b2 = np.stack([
        P_w4_all[s2, WARM:, 0][m2] - P_w4_all[s2, WARM:, 1][m2],
        P_w4_all[s2, WARM:, 0][m2] + P_w4_all[s2, WARM:, 1][m2],
    ], axis=1)
    t2 = (y2[..., 0] > y2[..., 1])[m2].astype(np.float32)
    f2 = F_va[s2, WARM:, :9][m2]

    ll0, auc0 = fit_eval_logreg_gpu(b1, t1, b2, t2, l2=5.0)
    ll_tr, auc_tr = fit_eval_logreg_gpu(np.hstack([b1, f1[:, 0:3]]), t1, np.hstack([b2, f2[:, 0:3]]), t2, l2=30.0)
    ll_all, auc_all = fit_eval_logreg_gpu(np.hstack([b1, f1]), t1, np.hstack([b2, f2]), t2, l2=50.0)
    print(f"  r{r} VERSO | base={ll0:.5f} ({auc0:.4f}) | +TR_ep(0..2) dLL={ll_tr-ll0:+.5f} ({auc_tr:.4f}) | +all9 dLL={ll_all-ll0:+.5f} ({auc_all:.4f})", flush=True)

print("\n--- Gate B2: Causal HAZARD (h <= 4 & h <= 16) Log-Loss & AUC on Unseen V2 on top of STW4T_s96 gl_ ---", flush=True)
for h_max_bk, h_lbl in [(0, 'h<=4'), (1, 'h<=16'), (2, 'h<=64')]:
    for r in range(4):
        s1 = v1_idx[vr[v1_idx] == r]
        s2 = v2_idx[vr[v2_idx] == r]
        m1 = np.asarray(VM[s1, WARM:], bool) & KN_all[s1, WARM:]
        m2 = np.asarray(VM[s2, WARM:], bool) & KN_all[s2, WARM:]
        gl1 = GL_w4_all[s1, WARM:][m1]
        gl2 = GL_w4_all[s2, WARM:][m2]
        t1 = (HB_all[s1, WARM:][m1] <= h_max_bk).astype(np.float32)
        t2 = (HB_all[s2, WARM:][m2] <= h_max_bk).astype(np.float32)
        fh1 = np.hstack([F_va[s1, WARM:, 9:16][m1], np.abs(F_va[s1, WARM:, 0:5][m1]), np.asarray(VX[s1, WARM:, 104:112], np.float32)[m1]])
        fh2 = np.hstack([F_va[s2, WARM:, 9:16][m2], np.abs(F_va[s2, WARM:, 0:5][m2]), np.asarray(VX[s2, WARM:, 104:112], np.float32)[m2]])
        ll0, auc0 = fit_eval_logreg_gpu(gl1, t1, gl2, t2, l2=5.0)
        ll1, auc1 = fit_eval_logreg_gpu(np.hstack([gl1, fh1]), t1, np.hstack([gl2, fh2]), t2, l2=50.0)
        print(f"  {h_lbl:6s} r{r} | STW4T_gl LL={ll0:.5f} (AUC={auc0:.4f}) -> +phys_hz LL={ll1:.5f} (AUC={auc1:.4f}, dLL={ll1-ll0:+.5f}, dAUC={auc1-auc0:+.4f})", flush=True)

print(f"\nDONE in {time.time() - t0_all:.1f}s", flush=True)
