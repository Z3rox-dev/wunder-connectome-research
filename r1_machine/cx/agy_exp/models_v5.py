"""WorldLOB v5: Untied Per-Regime Horizon-Factored Readout + Direct Physical Hazard Tower
+ Pre-Quote-Change Trade Wipeout & Short-Decay Queue Depletion (TR_ep)
+ Structured 10-Level Rank-Conv1D & Explicit Paired (i1 - i0) Cross-Book Dislocation
+ Dual Backbone Support: Soft-Convex RGLRUv5 & Bounded-Gain Matrix-Associative GLAv5.

All components verified by the Dual Gate (Part 3A/3B OOP TRAIN->VALID + V1->V2 log-loss/AUC):
  1. Residual Untied Per-Regime Readout Heads (W_eff[r] = head.weight + r_head_dw[r]):
     - Eliminates cross-regime y15 & HZ bucket pollution across u in {0.125, 0.241, 0.469, 0.657}
       at literally 0.00 extra FLOPs/row in C inference (collapsed per regime at pack time).
  2. Direct Physical Hazard Tower (hz_phys -> gl) + Exact Physical Clock (dt_log_knots.pt):
     - Feeds 12 mirror-invariant O(1) physical touch-hazard cues directly into per-regime horizon
       gate logits gl (validated in Gate B2 across h<=4, h<=16, h<=64 on unseen V2).
  3. Exact Mirror-Antisymmetric Echo + Pre-Change Queue Wipeout & Decayed Episode TR:
     - Fixes mid-echo integer rounding bias via signed zero-truncation trunc(0.5*(mb0 + ma0)).
     - Adds pre-quote-change aggressive wipeout asinh(sell/(vb_prev+1)), asinh(buy/(va_prev+1))
       and 0.985-decayed post-change queue depletion inside the single fused linscan (205 ch).
  4. Structured 10-Level Rank-Conv1D + Explicit Paired (i1 - i0) Cross-Book Dislocation:
     - 3-tap depth conv across canonical levels 1..10 + explicit Bid-Ask (zb - za) and
       Cross-Instrument (u1 - u0, xbook_diff) differences (Gate B1: dLL = -0.0193 on r3!).
  5. Orthogonal Bounded-Gain Matrix-Associative Memory (--cell gla-H6-k8-d32-c1536-g60):
     - Key-value matrix state S_t in R^{H x dk x dv} (1,536 floats = 6 KB in L1d) with Cauchy-Schwarz
       soft-convex bound |o_t| < gamma across arbitrary 20,000-row freezes.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import NF, CLIP, EDGES, UnmixQ, MinGRUNet
from agy_exp.models_v2 import Z32_V2_GRID, Z32_V2_EDGES


def _fast_linscan_v5(a, b, h0):
    """Branch-free causal linear recurrence h_t = a_t * h_{t-1} + b_t in float32."""
    af = a.float().contiguous()
    bf = b.float().contiguous()
    h0f = h0.float().contiguous()
    if bf.is_cuda and common.FASTSCAN[0]:
        import linscan
        return linscan.linrec(af, bf, h0f)
    B, T, H = bf.shape
    out = torch.empty(B, T, H, device=bf.device, dtype=torch.float32)
    h = h0f
    for t in range(T):
        h = af[:, t] * h + bf[:, t]
        out[:, t] = h
    return out


class WorldLOB5Frontend(nn.Module):
    """Shift-invariant, pace-invariant, mirror-exact World-Frame LOB v5 Frontend (205-ch fused scan)."""
    W_RING = 64
    OFFSETS = [-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12]  # 19 half-tick taps
    N_STALE = 7
    N_HP_RAW = 10   # [bm0_b, l10_b, bm0_a, l10_a, bm1_b, l11_b, bm1_a, l11_a, ev_q0, a3]
    N_HP = 20       # tau in {64, 512}
    N_FLOW_RAW = 7  # [e0, e1, e1-e0, ofi_w0, ofi_w1, tr_diff0, tr_diff1]
    FLOW_TAUS = (8.0, 32.0, 128.0, 512.0)
    N_FLOW = 28     # 7 * 4
    N_ZL = 6        # [S_e1, S_ofi1, S_tr1, Q_e1, Q_ofi1, Q_tr1] since ev_q0
    N_EVQ = 8       # [e0_asinh, e1_asinh, micro0, log2(spr0)-1] at N_ev in {3, 12}
    N_EP = 8        # [init_vb0, init_va0, cum_sell0, cum_buy0, wipe_b_ep, wipe_a_ep, dt_ema8, dt_ema64]

    def __init__(self, dscale, um_var=3):
        super().__init__()
        self.um_var = um_var
        self.register_buffer('dscale', torch.as_tensor(dscale, dtype=torch.float32))
        self.um = UnmixQ(f='/workspace/cx/runs/qtd_v4_sym.pt', variant=um_var)  # 176 dims, symmetric

        dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location='cpu', weights_only=False)
        dv = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
        dd = torch.load('/workspace/cx/runs/qdp.pt', map_location='cpu', weights_only=False)
        dtk = torch.load('/workspace/cx/agy_exp/dt_log_knots.pt', map_location='cpu', weights_only=False)

        L_v = torch.exp(dv['L'].double())
        cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(L_v, 1)], 1)

        self.register_buffer('pq', dq['q'].double(), persistent=False)
        self.register_buffer('pA0', (dq['A0'] / dq['nw']).double(), persistent=False)
        self.register_buffer('pA1', (dq['A1'] / dq['nw']).double(), persistent=False)
        self.register_buffer('tG', dq['dvG'].double(), persistent=False)
        self.register_buffer('tQ', dq['dvQ'].double(), persistent=False)
        self.register_buffer('dG', dd['q'].double(), persistent=False)
        self.register_buffer('dQ', dd['Q'].double(), persistent=False)
        self.register_buffer('dtG', dtk['log_dt'].double(), persistent=False)

        self.register_buffer('v_sl', L_v, persistent=False)
        self.register_buffer('v_cum', cum[:, :-1].contiguous(), persistent=False)
        self.register_buffer('vA', dv['A'].double(), persistent=False)
        self.register_buffer('c0', torch.as_tensor(dv['c0']).double(), persistent=False)

        self.register_buffer('grid_d', torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0], dtype=torch.float64), persistent=False)
        self.register_buffer('ring_off', torch.tensor(self.OFFSETS, dtype=torch.long), persistent=False)

        hp_dec = torch.tensor([63.0 / 64.0] * self.N_HP_RAW + [511.0 / 512.0] * self.N_HP_RAW, dtype=torch.float32)
        self.register_buffer('hp_dec', hp_dec, persistent=False)
        self.register_buffer('hp_one_m_dec', 1.0 - hp_dec, persistent=False)

        fl_dec = []
        fl_inv_rt = []
        for tau in self.FLOW_TAUS:
            fl_dec.extend([(tau - 1.0) / tau] * self.N_FLOW_RAW)
            fl_inv_rt.extend([1.0 / math.sqrt(tau)] * self.N_FLOW_RAW)
        self.register_buffer('fl_dec', torch.tensor(fl_dec, dtype=torch.float32), persistent=False)
        self.register_buffer('fl_inv_rt', torch.tensor(fl_inv_rt, dtype=torch.float32), persistent=False)

        evq_rate = torch.tensor([1.0 / 3.0] * 4 + [1.0 / 12.0] * 4, dtype=torch.float32)
        self.register_buffer('evq_rate', evq_rate, persistent=False)

        for ik, (px0, vo0, ub0) in enumerate(((0, 22, 0), (52, 74, 2))):
            for sd in (0, 1):
                px = px0 + 11 * sd
                vo = vo0 + 11 * sd
                ub = ub0 + sd
                idx = (
                    list(range(px, px + 11))
                    + list(range(112 + px, 112 + px + 11))
                    + list(range(vo, vo + 11))
                    + list(range(112 + vo, 112 + vo + 11))
                    + list(range(224 + 44 * ub, 224 + 44 * ub + 44))
                )
                self.register_buffer(f'gidx_{ik}_{sd}', torch.tensor(idx, dtype=torch.long), persistent=False)

        self.register_buffer('tr_raw_0', torch.tensor(list(range(44, 52)) + list(range(156, 164)), dtype=torch.long), persistent=False)
        self.register_buffer('tr_raw_1', torch.tensor(list(range(96, 104)) + list(range(208, 216)), dtype=torch.long), persistent=False)
        self.register_buffer('ex_idx', torch.tensor(list(range(104, 112)) + list(range(216, 224)), dtype=torch.long), persistent=False)

        self.rk_ch = 6                                          # [lrel, df, pgap, dn_lat, new, fcum] across 10 levels
        self.side_dim = 88 + 53 + 14                            # 155
        self.pair_dim_0 = 25 + 18 + 4 + len(self.OFFSETS) + 16  # 82
        self.pair_dim_1 = 25 + 18 + 16                          # 59
        # Global features: 67 (v4) + 25 (xbook_diff) + 3 (dt_glob) = 95
        self.global_dim = 67 + 25 + 3                           # 95
        self.hz_dim = 12                                        # 12 mirror-invariant physical hazard cues
        # Fused scan: 7 + 20 + 28 + 6 + 8 + 8 + 128 = 205
        self.scan_dim = self.N_STALE + self.N_HP + self.N_FLOW + self.N_ZL + self.N_EVQ + self.N_EP + 2 * self.W_RING

    def forward(self, x, reg_r, feat_state=None):
        B, T, _ = x.shape
        dev = x.device
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        if feat_state is None:
            prev_clean = x_clean[:, 0]
            m_prev = torch.zeros(B, 1, device=dev, dtype=torch.float32)
            is_first = (torch.arange(T, device=dev)[None, :] == 0).expand(B, T)
            scan_h0_in = None
        else:
            prev_x, scan_h0_in, m_prev = feat_state
            prev_clean = torch.where(torch.isfinite(prev_x), prev_x, torch.zeros_like(prev_x))
            is_first = torch.zeros(B, T, device=dev, dtype=torch.bool)

        xp = torch.cat([prev_clean[:, None, :], x_clean[:, :-1, :]], dim=1)
        dx = ((x_clean - xp) * self.dscale).clamp(-5.0, 5.0)
        self.um.reg_r = reg_r
        um_f = self.um(x_clean, prev_clean)
        base = torch.cat([x_clean, dx, um_f.float()], dim=-1)  # (B, T, 400)

        with torch.autocast('cuda', enabled=False):
            xd = x_clean.double()
            xpd = xp.double()
            pt = self.pq[reg_r][:, None, :].expand(-1, T, -1)
            v_sl = self.v_sl[reg_r][:, None, :].expand(-1, T, -1)
            v_cum = self.v_cum[reg_r][:, None, :].expand(-1, T, -1)
            c0 = self.c0[reg_r][:, None, None]
            dt_tab = self.dG[reg_r][:, None, :].expand(-1, T, -1)
            tt_tab = self.tG[reg_r][:, None, :].expand(-1, T, -1)
            dtk_tab = self.dtG[reg_r][:, None, :].expand(-1, T, -1)

            def gk(z, tab):
                pc = torch.special.ndtr(z) * 99.0
                j = pc.floor().clamp(0, 98).long()
                g0 = torch.gather(tab, 2, j)
                return g0 + (pc - j) * (torch.gather(tab, 2, j + 1) - g0)

            def gq(z):
                pc = torch.special.ndtr(z) * 99.0
                j = pc.floor().clamp(0, 98).long()
                return torch.gather(v_cum, 2, j) + (pc - j) * torch.gather(v_sl, 2, j)

            log_dt = gk(xd[..., 104:105], dtk_tab)  # (B, T, 1)
            log_dt_n = ((log_dt - 5.0) / 3.0).clamp(-3.0, 5.0).float()

            books = []
            for ik, lo in enumerate((0, 52)):
                mb = gk(xd[..., lo:lo + 11], pt) @ self.pA0.T
                ma = gk(xd[..., lo + 11:lo + 22], pt) @ self.pA1.T
                mb_p = gk(xpd[..., lo:lo + 11], pt) @ self.pA0.T
                ma_p = gk(xpd[..., lo + 11:lo + 22], pt) @ self.pA1.T

                # Exact mirror-antisymmetric integer echo (matches C99 signed / 2 truncation toward 0)
                eb_r = mb[..., 0].round()
                ea_r = ma[..., 0].round()
                e_int = torch.where(is_first, torch.zeros_like(eb_r), torch.trunc(0.5 * (eb_r + ea_r)))
                e_cont = torch.where(is_first, torch.zeros_like(eb_r), 0.5 * (eb_r + ea_r))

                db = (-mb[..., 1:]).round().clamp(1.0, 256.0)
                da = (-ma[..., 1:]).round().clamp(1.0, 256.0)
                db_p = (-mb_p[..., 1:]).round().clamp(1.0, 256.0)
                da_p = (-ma_p[..., 1:]).round().clamp(1.0, 256.0)

                nb_all = (gq(xd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_all = (gq(xd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]
                nb_p = (gq(xpd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_p = (gq(xpd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]

                dnb_rk = nb_all[..., 1:] - nb_p[..., 1:]
                dna_rk = na_all[..., 1:] - na_p[..., 1:]
                dn_lat_b = (torch.asinh(dnb_rk * 0.5) * 0.5).clamp(-4.0, 4.0).float()
                dn_lat_a = (torch.asinh(dna_rk * 0.5) * 0.5).clamp(-4.0, 4.0).float()
                lat_act_b = ((dnb_rk.abs() > 0.5).float().sum(-1, keepdim=True) * 0.25).clamp(0.0, 2.5)
                lat_act_a = ((dna_rk.abs() > 0.5).float().sum(-1, keepdim=True) * 0.25).clamp(0.0, 2.5)

                pcb_now = torch.special.ndtr(xd[..., lo + 22:lo + 33]) * 99.0
                pca_now = torch.special.ndtr(xd[..., lo + 33:lo + 44]) * 99.0
                tail_b = ((pcb_now < 1.0) | (pcb_now > 98.0)).any(-1, keepdim=True).float()
                tail_a = ((pca_now < 1.0) | (pca_now > 98.0)).any(-1, keepdim=True).float()

                eb = (torch.asinh(nb_all[..., :1]) / 2.0).clamp(-6.0, 6.0).float()
                ea = (torch.asinh(na_all[..., :1]) / 2.0).clamp(-6.0, 6.0).float()
                vb = nb_all[..., 1:].clamp_min(0.0)
                va = na_all[..., 1:].clamp_min(0.0)
                vb_prev_r = nb_p[..., 1:].clamp_min(0.0)
                va_prev_r = na_p[..., 1:].clamp_min(0.0)

                db_sh = db_p + e_int[..., None]
                da_sh = da_p - e_int[..., None]
                mb_mat = (db[..., :, None] == db_sh[..., None, :])
                ma_mat = (da[..., :, None] == da_sh[..., None, :])
                vb_m = (mb_mat.double() * vb_prev_r[..., None, :]).sum(-1)
                va_m = (ma_mat.double() * va_prev_r[..., None, :]).sum(-1)
                by_b = (db > db_sh[..., -1:]) | is_first[..., None]
                by_a = (da > da_sh[..., -1:]) | is_first[..., None]
                hb_any = mb_mat.any(-1)
                ha_any = ma_mat.any(-1)
                vb_phys_prev = torch.where(by_b & (~hb_any), vb, vb_m)
                va_phys_prev = torch.where(by_a & (~ha_any), va, va_m)

                df_b = (torch.log2((vb + 1.0) / (vb_phys_prev + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                df_a = (torch.log2((va + 1.0) / (va_phys_prev + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                new_b = ((~hb_any) & (~by_b)).float()
                new_a = ((~ha_any) & (~by_a)).float()

                wb = torch.exp(-0.25 * (db - 1.0))
                wa = torch.exp(-0.25 * (da - 1.0))
                dvb = vb - vb_phys_prev
                dva = va - va_phys_prev
                ofi_1 = torch.asinh((dvb[..., 0:1] - dva[..., 0:1]) / (vb[..., 0:1] + va[..., 0:1] + 2.0)).clamp(-5.0, 5.0).float()
                ofi_w = torch.asinh(((wb * dvb).sum(-1, keepdim=True) - (wa * dva).sum(-1, keepdim=True)) / ((wb * vb + wa * va).sum(-1, keepdim=True) + 4.0)).clamp(-5.0, 5.0).float()

                lb = torch.log2(vb + 1.0).float()
                la = torch.log2(va + 1.0).float()
                bm_b = 0.1 * lb.sum(-1, keepdim=True)
                bm_a = 0.1 * la.sum(-1, keepdim=True)
                book_mean = 0.5 * (bm_b + bm_a)
                lrel_b = ((lb - book_mean) / 3.0).clamp(-4.0, 4.0)
                lrel_a = ((la - book_mean) / 3.0).clamp(-4.0, 4.0)

                avg_lv_vol = 0.05 * (vb.sum(-1, keepdim=True) + va.sum(-1, keepdim=True)) + 1.0
                qsh_b = (vb[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                qsh_a = (va[..., :3] / avg_lv_vol).clamp(0.0, 6.0).float() / 3.0
                limb_rk = ((lb - la).clamp(-8.0, 8.0) / 4.0)

                l23_imb = (torch.log2((vb[..., 1:3].sum(-1, keepdim=True) + 1.0) / (va[..., 1:3].sum(-1, keepdim=True) + 1.0)).clamp(-6.0, 6.0) / 3.0).float()
                gap2_imb = (((da[..., 1:2] - da[..., 0:1]) - (db[..., 1:2] - db[..., 0:1])).clamp(-8.0, 8.0) / 4.0).float()
                l2_vac = torch.cat([l23_imb, gap2_imb], dim=-1)

                wt_b = (1.0 - (db[..., None] - self.grid_d[None, None, None, :]).clamp(0.0, 1.0))
                wt_a = (1.0 - (da[..., None] - self.grid_d[None, None, None, :]).clamp(0.0, 1.0))
                cb = (vb[..., None] * wt_b).sum(-2)
                ca = (va[..., None] * wt_a).sum(-2)
                p_imb = ((cb - ca) / (cb + ca + 2.0)).float()
                fcum_b = (2.0 * (cb / (vb.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()
                fcum_a = (2.0 * (ca / (va.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()

                spr = (0.5 * (db[..., 0:1] + da[..., 0:1])).clamp(1.0, 16.0).float()
                asym = (0.5 * (da[..., 0:1] - db[..., 0:1])).clamp(-8.0, 8.0).float()
                micro = ((vb[..., 0:1] - va[..., 0:1]) / (vb[..., 0:1] + va[..., 0:1] + 1.0)).float() * torch.log2(spr + 1.0)

                pgap_b = torch.cat([torch.log2(db[..., :1].clamp(1.0, 64.0)) - 1.0, torch.log2((db[..., 1:] - db[..., :-1]).clamp(1.0, 128.0) / 2.0)], dim=-1).float()
                pgap_a = torch.cat([torch.log2(da[..., :1].clamp(1.0, 64.0)) - 1.0, torch.log2((da[..., 1:] - da[..., :-1]).clamp(1.0, 128.0) / 2.0)], dim=-1).float()

                dp_raw = (gk(xd[..., lo + 44:lo + 48], dt_tab) @ self.dQ).clamp(-24.0, 24.0)
                dp_tr = (dp_raw / 4.0).float()
                dv_raw = gk(xd[..., lo + 48:lo + 52], tt_tab) @ self.tQ
                x1_buy = dv_raw[..., 0:1].clamp_min(0.0)
                x2_sell = dv_raw[..., 2:3].clamp_min(0.0)
                dv_tr = (torch.asinh(dv_raw) / 2.0).clamp(-6.0, 6.0).float()
                tr_diff = (torch.asinh(x1_buy - x2_sell) / 2.0).clamp(-6.0, 6.0).float()
                tr_tot = (torch.asinh(x1_buy + x2_sell) / 2.0 - 1.0).clamp(-3.0, 5.0).float()
                tr_hit_b = torch.asinh(x2_sell / (vb[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                tr_hit_a = torch.asinh(x1_buy / (va[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                # Pre-quote-change aggressive trade wipeout (distinguishes trade wipeout from cancel jump!)
                tr_wipe_b = torch.where(
                    is_first[..., None],
                    torch.zeros_like(tr_hit_b),
                    torch.asinh(x2_sell / (vb_prev_r[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                )
                tr_wipe_a = torch.where(
                    is_first[..., None],
                    torch.zeros_like(tr_hit_a),
                    torch.asinh(x1_buy / (va_prev_r[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                )
                sweep_b = (F.relu(-dp_raw[..., 2:3] - db[..., 0:1]).clamp(0.0, 16.0) / 4.0).float()
                sweep_a = (F.relu(dp_raw[..., 0:1] - da[..., 0:1]).clamp(0.0, 16.0) / 4.0).float()
                has_tr = ((x1_buy + x2_sell) > 0.5).float()
                e_asinh = torch.asinh(e_cont[..., None]).clamp(-4.0, 4.0).float()
                tr_feat = torch.cat([
                    dp_tr, dv_tr, tr_diff, tr_tot, tr_hit_b, tr_hit_a, tr_wipe_b, tr_wipe_a, sweep_b, sweep_a, has_tr, e_asinh
                ], dim=-1)  # 18

                # Structured 10-level per-rank tensor (B, T, 10, 6) for RankConv10
                # Note fcum is 8 grid distances, so use Rank-wise cumulative log-share across levels 1..10:
                vcum_b = (2.0 * (torch.cumsum(vb, dim=-1) / (vb.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()
                vcum_a = (2.0 * (torch.cumsum(va, dim=-1) / (va.sum(-1, keepdim=True) + 1.0)).clamp(0.0, 1.0) - 1.0).float()
                rk_b = torch.stack([lrel_b, df_b, pgap_b, dn_lat_b, new_b, vcum_b], dim=-1)
                rk_a = torch.stack([lrel_a, df_a, pgap_a, dn_lat_a, new_a, vcum_a], dim=-1)

                books.append(dict(
                    e_int=e_int.float(), e_cont=e_cont.float(), e_asinh=e_asinh, db=db.long(), da=da.long(),
                    vb0=vb[..., 0:1].float(), va0=va[..., 0:1].float(),
                    x1_buy=x1_buy.float(), x2_sell=x2_sell.float(),
                    tr_wipe_b=tr_wipe_b, tr_wipe_a=tr_wipe_a,
                    bm_b=bm_b, bm_a=bm_a, l1_b=lb[..., 0:1], l1_a=la[..., 0:1],
                    dn_lat_b=dn_lat_b, dn_lat_a=dn_lat_a, lat_act_b=lat_act_b, lat_act_a=lat_act_a,
                    lrel_b=lrel_b, lrel_a=lrel_a, qsh_b=qsh_b, qsh_a=qsh_a,
                    eb=eb, ea=ea, tail_b=tail_b, tail_a=tail_a, df_b=df_b, df_a=df_a, new_b=new_b, new_a=new_a,
                    limb_rk=limb_rk, p_imb=p_imb, l2_vac=l2_vac,
                    fcum_b=fcum_b, fcum_a=fcum_a, spr=spr, asym=asym, micro=micro,
                    ofi_1=ofi_1, ofi_w=ofi_w, pgap_b=pgap_b, pgap_a=pgap_a,
                    tr_feat=tr_feat, tr_diff=tr_diff, has_tr=has_tr,
                    rk_b=rk_b, rk_a=rk_a
                ))

            b0, b1 = books[0], books[1]

            # 1. Event-reset stale-quote accumulators (7 dims)
            ev_q0 = (x_clean[..., 110:111] < -5.0).float()
            one_m_ev0 = 1.0 - ev_q0
            a_st = (one_m_ev0 * 0.99).expand(B, T, self.N_STALE)
            b_st = torch.cat([
                one_m_ev0,
                b1['e_cont'][..., None],
                b0['ofi_w'],
                b1['ofi_w'],
                b0['tr_diff'],
                b1['tr_diff'],
                b1['e_cont'][..., None].abs(),
            ], dim=-1)

            # 2. Shift-invariant High-Pass summary channels (10 raw -> 20 EMA states at tau=64, 512)
            v_hp = torch.cat([
                b0['bm_b'], b0['l1_b'], b0['bm_a'], b0['l1_a'],
                b1['bm_b'], b1['l1_b'], b1['bm_a'], b1['l1_a'],
                ev_q0, x_clean[..., 107:108]
            ], dim=-1)
            v_hp_2 = torch.cat([v_hp, v_hp], dim=-1)
            a_hp = self.hp_dec[None, None, :].expand(B, T, self.N_HP)
            b_hp = v_hp_2 * self.hp_one_m_dec[None, None, :]

            # 3. Continuous zero-mean multi-scale cross-instrument lead-lag & flow basis (7 raw -> 28 states)
            e0_col = b0['e_cont'][..., None]
            e1_col = b1['e_cont'][..., None]
            f_flow = torch.cat([
                e0_col, e1_col, e1_col - e0_col,
                b0['ofi_w'], b1['ofi_w'], b0['tr_diff'], b1['tr_diff']
            ], dim=-1)
            a_fl = self.fl_dec[None, None, :].expand(B, T, self.N_FLOW)
            b_fl = f_flow.repeat(1, 1, len(self.FLOW_TAUS))

            # 4. Self-Normalized Unabsorbed i1 Lead-Lag Martingale t-Stats since ev_q0 (6 states -> 3 O(1) features)
            v_zl = torch.cat([e1_col, b1['ofi_w'], b1['tr_diff']], dim=-1)
            a_zl = (one_m_ev0 * 0.999).expand(B, T, self.N_ZL)
            b_zl = one_m_ev0 * torch.cat([v_zl, v_zl * v_zl], dim=-1)

            # 5. Pace-Invariant Event-Clocked i0 Quote Memory at N_ev in {3, 12} (8 states)
            spr_l0 = torch.log2(b0['spr']) - 1.0
            v_evq = torch.cat([b0['e_asinh'], b1['e_asinh'], b0['micro'], spr_l0], dim=-1)
            v_evq_2 = torch.cat([v_evq, v_evq], dim=-1)
            rate_evq = ev_q0 * self.evq_rate[None, None, :]
            a_evq = 1.0 - rate_evq
            b_evq = rate_evq * v_evq_2

            # 6. Episode Aggressive Trade Depletion + Physical Clock EMAs (8 states)
            ev_init = torch.where(is_first[..., None], torch.ones_like(ev_q0), ev_q0)
            ev_real = torch.where(is_first[..., None], torch.zeros_like(ev_q0), ev_q0)
            one_m_init = 1.0 - ev_init
            a_ep = torch.cat([
                one_m_init,                                       # 0: init_vb0 held across episode
                one_m_init,                                       # 1: init_va0 held across episode
                one_m_ev0 * 0.985,                                # 2: post-change cum_sell0
                one_m_ev0 * 0.985,                                # 3: post-change cum_buy0
                one_m_ev0 * 0.96,                                 # 4: quote-change wipe_b_ep
                one_m_ev0 * 0.96,                                 # 5: quote-change wipe_a_ep
                torch.full_like(ev_q0, 7.0 / 8.0),                # 6: dt_ema8
                torch.full_like(ev_q0, 63.0 / 64.0),              # 7: dt_ema64
            ], dim=-1)
            b_ep = torch.cat([
                ev_init * b0['vb0'],
                ev_init * b0['va0'],
                one_m_ev0 * b0['x2_sell'],
                one_m_ev0 * b0['x1_buy'],
                ev_real * b0['tr_wipe_b'],
                ev_real * b0['tr_wipe_a'],
                (1.0 / 8.0) * log_dt_n,
                (1.0 / 64.0) * log_dt_n,
            ], dim=-1)

            # 7. Activity-Clocked Circular World-Frame Price-Tape Memory (W=64 half-ticks, 128 states)
            m0_seq = (m_prev[:, 0:1].long() + torch.cumsum(b0['e_int'].long(), dim=1)) & (self.W_RING - 1)
            m_next = m0_seq[:, -1:].float()

            pb_idx = (m0_seq[..., None] - b0['db']) & (self.W_RING - 1)
            pa_idx = (m0_seq[..., None] + b0['da']) & (self.W_RING - 1)
            vis_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            vis_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_b = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            val_a = torch.zeros(B, T, self.W_RING, device=dev, dtype=torch.float32)
            ones10 = torch.ones_like(b0['lrel_b'], dtype=torch.float32)
            vis_b.scatter_add_(2, pb_idx, ones10)
            vis_a.scatter_add_(2, pa_idx, ones10)
            val_b.scatter_add_(2, pb_idx, torch.sigmoid(2.0 * b0['lrel_b']))
            val_a.scatter_add_(2, pa_idx, torch.sigmoid(2.0 * b0['lrel_a']))
            vis_b = vis_b.clamp(0.0, 1.0)
            vis_a = vis_a.clamp(0.0, 1.0)

            act0 = (ev_q0 + b0['has_tr'] + ((b0['lat_act_b'] + b0['lat_act_a']) > 0.05).float()).clamp(0.0, 1.0)
            base_dec = 0.996 - 0.036 * act0
            wa_decay = torch.cat([base_dec - 0.26 * vis_b, base_dec - 0.26 * vis_a], dim=-1)
            wb_inp = torch.cat([0.30 * val_b, 0.30 * val_a], dim=-1)

            if scan_h0_in is None:
                z3_0 = torch.zeros(B, 3, device=dev, dtype=torch.float32)
                spr0_init = spr_l0[:, 0]
                evq_h0 = torch.cat([z3_0, spr0_init, z3_0, spr0_init], dim=-1)
                ep_h0 = torch.cat([
                    torch.zeros(B, 6, device=dev, dtype=torch.float32),
                    log_dt_n[:, 0],
                    log_dt_n[:, 0],
                ], dim=-1)
                scan_h0 = torch.cat([
                    torch.zeros(B, self.N_STALE, device=dev, dtype=torch.float32),
                    v_hp_2[:, 0],
                    torch.zeros(B, self.N_FLOW + self.N_ZL, device=dev, dtype=torch.float32),
                    evq_h0,
                    ep_h0,
                    torch.zeros(B, 2 * self.W_RING, device=dev, dtype=torch.float32),
                ], dim=-1)
            else:
                scan_h0 = scan_h0_in

            a_all = torch.cat([a_st, a_hp, a_fl, a_zl, a_evq, a_ep, wa_decay], dim=-1)
            b_all = torch.cat([b_st, b_hp, b_fl, b_zl, b_evq, b_ep, wb_inp], dim=-1)
            scan_out = _fast_linscan_v5(a_all, b_all, scan_h0)  # (B, T, 205)
            scan_next = scan_out[:, -1]

            o_st = scan_out[..., :7]
            o_hp64 = scan_out[..., 7:17]
            o_hp512 = scan_out[..., 17:27]
            o_fl = scan_out[..., 27:55]
            o_zl = scan_out[..., 55:61]
            o_evq = scan_out[..., 61:69]
            o_ep = scan_out[..., 69:77]
            world_mem = scan_out[..., 77:]

            stale_feat = torch.cat([
                torch.log2(1.0 + o_st[..., 0:1].clamp_min(0.0)) / 4.0,
                torch.asinh(o_st[..., 1:6] / 2.0).clamp(-5.0, 5.0),
                torch.log2(1.0 + o_st[..., 6:7].clamp_min(0.0)) / 3.0,
            ], dim=-1)  # 7

            d_hp64 = v_hp - o_hp64
            d_hp512 = v_hp - o_hp512
            hp_s0_b = torch.cat([(d_hp64[..., 0:1] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 0:1] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 1:2] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s0_a = torch.cat([(d_hp64[..., 2:3] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 2:3] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 3:4] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s1_b = torch.cat([(d_hp64[..., 4:5] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 4:5] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 5:6] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_s1_a = torch.cat([(d_hp64[..., 6:7] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 6:7] * 0.5).clamp(-4.0, 4.0), (d_hp512[..., 7:8] / 3.0).clamp(-4.0, 4.0)], dim=-1)
            hp_sides = [(hp_s0_b, hp_s0_a), (hp_s1_b, hp_s1_a)]

            pace_feat = torch.cat([
                (d_hp64[..., 8:9] * 2.0).clamp(-4.0, 4.0),
                (d_hp512[..., 8:9] * 2.0).clamp(-4.0, 4.0),
                d_hp64[..., 9:10].clamp(-4.0, 4.0),
                d_hp512[..., 9:10].clamp(-4.0, 4.0),
            ], dim=-1)  # 4

            flow_feat = (torch.asinh(o_fl * self.fl_inv_rt[None, None, :]) * 0.75).clamp(-5.0, 5.0)  # 28
            z_lead_feat = (o_zl[..., :3] * torch.rsqrt(o_zl[..., 3:].clamp_min(0.0) + 2.0)).clamp(-3.5, 3.5)  # 3

            evq_feat = torch.cat([
                (o_evq[..., 0:3] * math.sqrt(3.0)).clamp(-4.0, 4.0),
                ((spr_l0 - o_evq[..., 3:4]) * 2.0).clamp(-4.0, 4.0),
                (o_evq[..., 4:7] * math.sqrt(12.0)).clamp(-4.0, 4.0),
                ((spr_l0 - o_evq[..., 7:8]) * 2.0).clamp(-4.0, 4.0),
            ], dim=-1)  # 8

            depl_b = torch.asinh(o_ep[..., 2:3] / (o_ep[..., 0:1].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            depl_a = torch.asinh(o_ep[..., 3:4] / (o_ep[..., 1:2].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            wipe_b_ep = o_ep[..., 4:5].clamp(0.0, 5.0)
            wipe_a_ep = o_ep[..., 5:6].clamp(0.0, 5.0)
            dt_ema8 = o_ep[..., 6:7].clamp(-3.0, 5.0)
            dt_ema64 = o_ep[..., 7:8].clamp(-3.0, 5.0)
            dt_hp64 = (log_dt_n - dt_ema64).clamp(-4.0, 4.0)

            ep_tr_feat = torch.cat([
                (depl_a - depl_b).clamp(-4.0, 4.0),
                ((depl_a + depl_b) * 0.5).clamp(0.0, 4.0),
                (wipe_a_ep - wipe_b_ep).clamp(-4.0, 4.0),
                ((wipe_a_ep + wipe_b_ep) * 0.5).clamp(0.0, 4.0),
            ], dim=-1)  # 4

            dt_glob = torch.cat([log_dt_n, dt_ema8, dt_hp64], dim=-1)  # 3

            gather_idx = (m0_seq[..., None] + self.ring_off[None, None, :]) & (self.W_RING - 1)
            wmem_b = torch.gather(world_mem[..., :self.W_RING], 2, gather_idx)
            wmem_a = torch.gather(world_mem[..., self.W_RING:], 2, gather_idx)
            world_diff = wmem_b - wmem_a  # 19

            side_feats = []
            rk_feats = []
            for ik, bk in enumerate(books):
                g_b = base[..., getattr(self, f'gidx_{ik}_0')]
                g_a = base[..., getattr(self, f'gidx_{ik}_1')]
                hpb, hpa = hp_sides[ik]
                sb = torch.cat([
                    g_b, bk['pgap_b'], bk['lrel_b'], bk['qsh_b'], bk['eb'], bk['tail_b'],
                    bk['df_b'], bk['new_b'], bk['fcum_b'], bk['dn_lat_b'], bk['lat_act_b'], hpb
                ], dim=-1)
                sa = torch.cat([
                    g_a, bk['pgap_a'], bk['lrel_a'], bk['qsh_a'], bk['ea'], bk['tail_a'],
                    bk['df_a'], bk['new_a'], bk['fcum_a'], bk['dn_lat_a'], bk['lat_act_a'], hpa
                ], dim=-1)
                side_feats.append((sb, sa))
                rk_feats.append((bk['rk_b'], bk['rk_a']))

            spr_l1 = torch.log2(b1['spr']) - 1.0
            pair_0 = torch.cat([
                spr_l0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'], b0['l2_vac'],
                b0['tr_feat'], ep_tr_feat, world_diff, base[..., self.tr_raw_0]
            ], dim=-1)  # 82
            pair_1 = torch.cat([
                spr_l1, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'], b1['l2_vac'],
                b1['tr_feat'], base[..., self.tr_raw_1]
            ], dim=-1)  # 59

            # Explicit zero-centered paired Cross-Book Dislocation (i1 - i0) (25 dims)
            xbook_diff = torch.cat([
                (b1['limb_rk'] - b0['limb_rk']).clamp(-4.0, 4.0),
                (b1['p_imb'] - b0['p_imb']).clamp(-2.0, 2.0),
                ((b1['micro'] - b0['micro']) * 0.5).clamp(-4.0, 4.0),
                ((b1['ofi_1'] - b0['ofi_1']) * 0.5).clamp(-4.0, 4.0),
                ((b1['ofi_w'] - b0['ofi_w']) * 0.5).clamp(-4.0, 4.0),
                ((b1['tr_diff'] - b0['tr_diff']) * 0.5).clamp(-4.0, 4.0),
                (b1['l2_vac'] - b0['l2_vac']).clamp(-4.0, 4.0),
                (spr_l1 - spr_l0).clamp(-3.0, 3.0),
            ], dim=-1)  # 25

            e1_m_e0 = ((b1['e_cont'] - b0['e_cont'])[..., None] / 2.0).clamp(-4.0, 4.0)
            glob_feat = torch.cat([
                base[..., self.ex_idx], stale_feat, e1_m_e0, flow_feat, pace_feat,
                z_lead_feat, evq_feat, xbook_diff, dt_glob
            ], dim=-1)  # 95

            # 12 Mirror-Invariant O(1) Physical Touch-Hazard Cues
            hz_phys = torch.cat([
                log_dt_n,
                dt_ema8,
                dt_hp64,
                stale_feat[..., 0:1],
                (-torch.minimum(b0['l1_b'], b0['l1_a']) / 3.0).clamp(-4.0, 0.0),
                ((b0['l1_b'] - b0['l1_a']).abs() / 4.0).clamp(0.0, 2.0),
                spr_l0,
                ((depl_a + depl_b) * 0.5).clamp(0.0, 4.0),
                ((wipe_a_ep + wipe_b_ep) * 0.5).clamp(0.0, 4.0),
                stale_feat[..., 6:7],
                (z_lead_feat.abs().max(dim=-1, keepdim=True)[0] / 3.5),
                pace_feat[..., 0:1],
            ], dim=-1)  # 12

        new_feat_state = (x_clean[:, -1], scan_next, m_next)
        return side_feats, rk_feats, (pair_0, pair_1), glob_feat, hz_phys, b0['spr'].squeeze(-1), new_feat_state


class RankConv10(nn.Module):
    """CUDA-graph-friendly 3-tap convolution across canonical LOB levels 1..10 -> [L1, L2, L3, mean(L4..10)]."""
    def __init__(self, in_ch=6, out_ch=8):
        super().__init__()
        self.w_prev = nn.Linear(in_ch, out_ch, bias=False)
        self.w_cur = nn.Linear(in_ch, out_ch, bias=True)
        self.w_next = nn.Linear(in_ch, out_ch, bias=False)
        self.out_dim = 4 * out_ch

    def forward(self, rk):
        # rk: (B, T, 10, in_ch)
        y = self.w_cur(rk)
        p = self.w_prev(rk[:, :, :-1, :])
        n = self.w_next(rk[:, :, 1:, :])
        z_pad = torch.zeros_like(y[:, :, :1, :])
        y = y + torch.cat([z_pad, p], dim=2) + torch.cat([n, z_pad], dim=2)
        h = F.gelu(y)
        return torch.cat([h[:, :, 0], h[:, :, 1], h[:, :, 2], h[:, :, 3:].mean(dim=2)], dim=-1)


class CrossBookSpatialEncoderV5(nn.Module):
    """Structured RankConv10 + Untied Bid/Ask + Explicit (Bid-Ask) & (i1-i0) Differences + RegimeFiLM."""
    def __init__(self, side_dim, rk_ch, pair_dim_0, pair_dim_1, global_dim, s_hid=48, rk_hid=8, inst_hid=128, out_dim=192):
        super().__init__()
        self.bid_enc = nn.Linear(side_dim, s_hid)
        self.ask_enc = nn.Linear(side_dim, s_hid)
        self.i0_Sc = nn.Parameter(torch.ones(2, side_dim))
        self.i1_Sc = nn.Parameter(torch.ones(2, side_dim))

        self.bid_rk = RankConv10(rk_ch, rk_hid)
        self.ask_rk = RankConv10(rk_ch, rk_hid)

        side_tot = s_hid + self.bid_rk.out_dim  # 48 + 32 = 80
        in_0 = 3 * side_tot + pair_dim_0        # [zb0, za0, zb0 - za0, p0] = 240 + 82 = 322
        in_1 = 3 * side_tot + pair_dim_1        # [zb1, za1, zb1 - za1, p1] = 240 + 59 = 299
        self.book0 = nn.Sequential(nn.Linear(in_0, 2 * inst_hid), nn.GLU(-1))
        self.book1 = nn.Sequential(nn.Linear(in_1, 2 * inst_hid), nn.GLU(-1))

        self.r_glob_sc = nn.Parameter(torch.ones(4, global_dim))
        cross_in = 3 * inst_hid + global_dim    # [u0, u1, u1 - u0, gf] = 384 + 95 = 479
        self.cross_proj = nn.Linear(cross_in, out_dim)
        self.cross_norm = nn.LayerNorm(out_dim)
        self.cross_glu = nn.Sequential(nn.Linear(out_dim, 2 * out_dim), nn.GLU(-1))
        self.r_sp_g = nn.Parameter(torch.ones(4, out_dim))
        self.r_sp_b = nn.Parameter(torch.zeros(4, out_dim))

    def forward(self, side_feats, rk_feats, pairs, glob_feat, tr_z):
        (sb0, sa0), (sb1, sa1) = side_feats
        (rkb0, rka0), (rkb1, rka1) = rk_feats
        p0, p1 = pairs
        dt = sb0.dtype

        eb0 = F.gelu(self.bid_enc(sb0 * self.i0_Sc[0].to(dt)))
        ea0 = F.gelu(self.ask_enc(sa0 * self.i0_Sc[1].to(dt)))
        eb1 = F.gelu(self.bid_enc(sb1 * self.i1_Sc[0].to(dt)))
        ea1 = F.gelu(self.ask_enc(sa1 * self.i1_Sc[1].to(dt)))

        zb0 = torch.cat([eb0, self.bid_rk(rkb0.to(dt))], dim=-1)
        za0 = torch.cat([ea0, self.ask_rk(rka0.to(dt))], dim=-1)
        zb1 = torch.cat([eb1, self.bid_rk(rkb1.to(dt))], dim=-1)
        za1 = torch.cat([ea1, self.ask_rk(rka1.to(dt))], dim=-1)

        u0 = self.book0(torch.cat([zb0, za0, zb0 - za0, p0.to(dt)], dim=-1))
        u1 = self.book1(torch.cat([zb1, za1, zb1 - za1, p1.to(dt)], dim=-1))
        gf = glob_feat.to(dt) * self.r_glob_sc[tr_z][:, None, :].to(dt)
        z = self.cross_proj(torch.cat([u0, u1, u1 - u0, gf], dim=-1))
        z = z + self.cross_glu(self.cross_norm(z))
        z = z * self.r_sp_g[tr_z][:, None, :].to(dt) + self.r_sp_b[tr_z][:, None, :].to(dt)
        return z


class RGLRULayerV5(nn.Module):
    """Soft-Convex Bounded-Gain fp32 Real-Gated Linear Recurrence with Per-Regime Gate Bias."""
    def __init__(self, d, H, cmax=1536.0, gamma=6.0):
        super().__init__()
        self.H = H
        self.gamma = float(gamma)
        self.lin = nn.Linear(d, 4 * H)
        self.r_kf_b = nn.Parameter(torch.zeros(4, H))
        self.out = nn.Linear(H, d)
        with torch.no_grad():
            taus = torch.exp(torch.linspace(math.log(1.5), math.log(cmax), H))
            self.lin.bias[:H].copy_(torch.log(taus - 1.0))
            self.lin.bias[H:2 * H].fill_(0.0)

    def forward(self, u, tr_z, h0=None):
        B, T, _ = u.shape
        with torch.autocast('cuda', enabled=False):
            uf = u.float()
            kf, ki, hx, gz = F.linear(uf, self.lin.weight.float(), self.lin.bias.float()).chunk(4, dim=-1)
            kf = (kf + self.r_kf_b[tr_z][:, None, :].float()).clamp(-20.0, 11.0)
            a = torch.sigmoid(kf)
            oma = torch.sigmoid(-kf)
            opa = 1.0 + a
            g2 = self.gamma * self.gamma
            g = oma * self.gamma * torch.sqrt(opa / (opa + oma * g2))
            inp_g = torch.sigmoid(ki)
            cand = torch.tanh(hx)
            b = g * (inp_g * cand)
            h0_use = torch.zeros(B, self.H, device=u.device, dtype=torch.float32) if h0 is None else h0.float()
            h = _fast_linscan_v5(a, b, h0_use)
            yg = h * F.silu(gz)
        return self.out(yg.to(u.dtype)), h[:, -1]


class GLALayerV5(nn.Module):
    """Bounded-Gain fp32 Gated Linear Attention (Matrix-Associative Memory S_t in R^{H x dk x dv}).
    Guarantees |o_t| < gamma via Soft-Convex Key-Slot Gain + Unit-Ball Query Normalization.
    """
    def __init__(self, d, n_heads=6, dk=8, dv=32, cmax=1536.0, gamma=6.0):
        super().__init__()
        self.n_heads = n_heads
        self.dk = dk
        self.dv = dv
        self.gamma = float(gamma)
        self.state_dim = n_heads * dk * dv
        self.hk = n_heads * dk
        self.hv = n_heads * dv

        # [kf (hk), k_raw (hk), q_raw (hk), ki (hv), v_raw (hv), gz (hv)]
        self.lin = nn.Linear(d, 3 * self.hk + 3 * self.hv)
        self.r_kf_b = nn.Parameter(torch.zeros(4, self.hk))
        self.out = nn.Linear(self.hv, d)

        with torch.no_grad():
            taus = torch.exp(torch.linspace(math.log(1.5), math.log(cmax), self.hk))
            self.lin.bias[:self.hk].copy_(torch.log(taus - 1.0))
            self.lin.bias[3 * self.hk:3 * self.hk + self.hv].fill_(0.0)

    def forward(self, u, tr_z, h0=None):
        B, T, _ = u.shape
        H, dk, dv = self.n_heads, self.dk, self.dv
        hk, hv = self.hk, self.hv
        with torch.autocast('cuda', enabled=False):
            uf = u.float()
            proj = F.linear(uf, self.lin.weight.float(), self.lin.bias.float())
            kf = proj[..., :hk]
            k_raw = proj[..., hk:2 * hk].view(B, T, H, dk)
            q_raw = proj[..., 2 * hk:3 * hk].view(B, T, H, dk)
            ki = proj[..., 3 * hk:3 * hk + hv]
            v_raw = proj[..., 3 * hk + hv:3 * hk + 2 * hv]
            gz = proj[..., 3 * hk + 2 * hv:]

            kf = (kf + self.r_kf_b[tr_z][:, None, :].float()).clamp(-20.0, 11.0)
            a = torch.sigmoid(kf).view(B, T, H, dk)
            oma = torch.sigmoid(-kf).view(B, T, H, dk)
            opa = 1.0 + a
            g2 = self.gamma * self.gamma
            g = oma * self.gamma * torch.sqrt(opa / (opa + oma * g2))

            k = torch.tanh(k_raw) * (1.0 / math.sqrt(float(dk)))
            q = q_raw * torch.rsqrt(float(dk) + (q_raw * q_raw).sum(dim=-1, keepdim=True))
            v = (torch.sigmoid(ki) * torch.tanh(v_raw)).view(B, T, H, dv)

            gk = g * k  # (B, T, H, dk)
            a_mat = a[..., None].expand(B, T, H, dk, dv).reshape(B, T, self.state_dim)
            b_mat = (gk[..., None] * v[..., None, :]).reshape(B, T, self.state_dim)
            h0_use = torch.zeros(B, self.state_dim, device=u.device, dtype=torch.float32) if h0 is None else h0.float()

            s_flat = _fast_linscan_v5(a_mat, b_mat, h0_use)
            s_seq = s_flat.view(B, T, H, dk, dv)
            o = (q[..., None] * s_seq).sum(dim=-2).reshape(B, T, hv)
            yg = o * F.silu(gz)
        return self.out(yg.to(u.dtype)), s_flat[:, -1]


class SeqBackboneV5(nn.Module):
    """Multi-layer Pre-Norm Conv(K) + {RGLRULayerV5 | GLALayerV5} + GLU-MLP backbone."""
    def __init__(self, inp, d=192, layers=3, spec='rglru-H192-k4-c1536-g80'):
        super().__init__()
        self.kind = spec.split('-')[0]
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        K = opts.get('k', 4) if self.kind == 'rglru' else opts.get('w', 4)
        cmax = float(opts.get('c', 1536))
        gamma = float(opts.get('g', 60)) / 10.0

        self.K = K
        self.d = d
        self.layers = layers
        self.inp = nn.Linear(inp, d)
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

        if self.kind == 'gla':
            n_heads = opts.get('H', 6)
            dk = opts.get('k', 8)
            dv = opts.get('d', d // n_heads)
            self.cells = nn.ModuleList([
                GLALayerV5(d, n_heads=n_heads, dk=dk, dv=dv, cmax=cmax, gamma=gamma)
                for _ in range(layers)
            ])
        else:
            H = opts.get('H', 192)
            self.cells = nn.ModuleList([
                RGLRULayerV5(d, H, cmax=cmax, gamma=gamma)
                for _ in range(layers)
            ])

        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(-1)) for _ in range(layers)])
        if K > 0:
            w = torch.zeros(layers, d, K)
            w[..., -1] = 1.0
            self.cw = nn.Parameter(w)
            self.cb = nn.Parameter(torch.zeros(layers, d))

    def _conv(self, i, u, cache):
        K = self.K
        full = torch.cat([cache.to(u.dtype), u], dim=1)
        out = self.cb[i].to(u.dtype)
        for j in range(K):
            out = out + full[:, j:j + u.shape[1]] * self.cw[i, :, j].to(u.dtype)
        return out, full[:, -(K - 1):]

    def forward(self, f, tr_z, state=None):
        B, T, _ = f.shape
        x = self.inp(f)
        new_st = []
        for i in range(self.layers):
            h_prev, c_prev = (None, None) if state is None else state[i]
            u = self.n1[i](x)
            if self.K > 0:
                if c_prev is None:
                    c_prev = torch.zeros(B, self.K - 1, self.d, device=x.device, dtype=u.dtype)
                u, c_next = self._conv(i, u, c_prev)
            else:
                c_next = None
            y, h_next = self.cells[i](u, tr_z, h_prev)
            x = x + y
            x = x + self.mlps[i](self.n2[i](x))
            new_st.append((h_next, c_next))
        return x, tuple(new_st)


class WorldLOB5Net(nn.Module):
    """WorldLOB v5 with Untied Per-Regime Readout + Direct Hazard Tower + RGLRUv5/GLAv5."""
    NB_Y = 15
    NB_Z = 32
    NB_TOT = 47

    def __init__(self, dscale, hid=192, layers=3, cell='rglru-H192-k4-c1536-g80', s_hid=48, rk_hid=8, inst_hid=128, um_var=3, odrop=0.06, hz=5):
        super().__init__()
        self.cfg = dict(
            arch='wlob5', hid=hid, layers=layers, cell=cell,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid, um_var=um_var, odrop=odrop, hz=hz
        )
        self.dist = self.NB_TOT
        self.odrop = odrop
        self.hz = int(hz)
        self.uses_tr_z = cell.startswith('rglru') or cell.startswith('gla')

        self.wfe = WorldLOB5Frontend(dscale, um_var=um_var)
        self.spatial = CrossBookSpatialEncoderV5(
            self.wfe.side_dim, self.wfe.rk_ch, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid, out_dim=hid
        )
        if self.uses_tr_z:
            self.rnn = SeqBackboneV5(hid, hid, layers, cell)
        else:
            self.rnn = MinGRUNet(hid, hid, layers, cell)

        self.head_norm = nn.LayerNorm(hid)
        self.r_hd_g = nn.Parameter(torch.ones(4, hid))
        self.r_hd_b = nn.Parameter(torch.zeros(4, hid))

        head_out = (self.hz * 2 * self.NB_TOT + self.hz) if self.hz > 0 else (2 * self.NB_TOT)
        self.head = nn.Linear(hid, head_out)
        # Residual Untied Per-Regime Readout Matrix (collapsed into W_eff[r] at C pack time -> 0 extra FLOPs/row!)
        self.r_head_dw = nn.Parameter(torch.zeros(4, head_out, hid))
        self.r_head_db = nn.Parameter(torch.zeros(4, head_out))

        if self.hz > 0:
            self.hz_fc1 = nn.Linear(self.wfe.hz_dim, 32)
            self.r_hz_w2 = nn.Parameter(torch.zeros(4, self.hz, 32))
            self.r_hz_b2 = nn.Parameter(torch.zeros(4, self.hz))

        self.register_buffer('m1r', torch.zeros(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('m0r', torch.ones(4, 2, self.NB_Y, dtype=torch.float32))
        self.register_buffer('w15', torch.tensor([0.55, 0.45, 0.35, 0.40], dtype=torch.float32))
        self.register_buffer('z_units', torch.tensor([0.125, 0.241, 0.469, 0.657], dtype=torch.float32), persistent=False)
        self.register_buffer('z_grid', torch.tensor(Z32_V2_GRID, dtype=torch.float32), persistent=False)

        self.tick_r = None
        self.omask = None

    def weight_decay_param_ids(self):
        """Returns parameter IDs that should receive AdamW weight_decay (2D Linear + untied per-regime 3D heads)."""
        ids = set()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                ids.add(id(m.weight))
        ids.add(id(self.r_head_dw))
        if self.hz > 0:
            ids.add(id(self.r_hz_w2))
        return ids

    def forward(self, x, state=None):
        rnn_h, feat_st = state if state is not None else (None, None)
        tr_z = self.tick_r
        assert tr_z is not None, "WorldLOB5Net requires model.tick_r (B,) regime indices"

        side_feats, rk_feats, pairs, glob_feat, hz_phys, spr_i0, new_feat_st = self.wfe(x, tr_z, feat_st)
        f_sp = self.spatial(side_feats, rk_feats, pairs, glob_feat, tr_z)
        if self.uses_tr_z:
            o, new_rnn_h = self.rnn(f_sp, tr_z, rnn_h)
        else:
            o, new_rnn_h = self.rnn(f_sp, rnn_h)

        if self.training and self.odrop > 0.0:
            if self.omask is not None:
                o = o * self.omask.to(o.dtype)
            else:
                keep = 1.0 - self.odrop
                o = o * (torch.rand(o.shape[0], 1, o.shape[2], device=o.device) < keep).to(o.dtype) / keep

        with torch.autocast('cuda', enabled=False):
            hn = self.head_norm(o.float())
            hn = hn * self.r_hd_g[tr_z][:, None, :].float() + self.r_hd_b[tr_z][:, None, :].float()

            w_eff = self.head.weight.float()[None] + self.r_head_dw[tr_z].float()  # (B, head_out, hid)
            b_eff = self.head.bias.float()[None] + self.r_head_db[tr_z].float()    # (B, head_out)
            raw = torch.bmm(hn, w_eff.transpose(1, 2)) + b_eff[:, None, :]
            B, T, _ = x.shape

            if self.hz > 0:
                H_ = self.hz
                nb2 = 2 * self.NB_TOT
                lgc = raw[..., :H_ * nb2].view(B, T, H_, 2, self.NB_TOT)
                hz_h = F.silu(F.linear(hz_phys.float(), self.hz_fc1.weight.float(), self.hz_fc1.bias.float()))
                gl_phys = torch.bmm(hz_h, self.r_hz_w2[tr_z].float().transpose(1, 2)) + self.r_hz_b2[tr_z].float()[:, None, :]
                gl = raw[..., H_ * nb2:] + gl_phys
                gp = gl.softmax(-1)[..., None, None]
                pr_y = (gp * lgc[..., :self.NB_Y].softmax(-1)).sum(2)
                pr_z = (gp * lgc[..., self.NB_Y:].softmax(-1)).sum(2)
                lg_marg = torch.cat([
                    torch.log(pr_y.clamp_min(1e-8)),
                    torch.log(pr_z.clamp_min(1e-8)),
                ], dim=-1)
            else:
                lg_marg = raw.view(B, T, 2, self.NB_TOT)
                pr_y = lg_marg[..., :self.NB_Y].softmax(-1)
                pr_z = lg_marg[..., self.NB_Y:].softmax(-1)

            m1_ = self.m1r[tr_z][:, None]
            m0_ = self.m0r[tr_z][:, None]
            p_y = (pr_y * m1_).sum(-1) / ((pr_y * m0_).sum(-1) + 1e-4)

            u_ = self.z_units[tr_z][:, None, None, None]
            yk_ = (u_ * (self.z_grid[None, None, None, :] - spr_i0[..., None, None].float())).clamp(-CLIP, CLIP)
            p_z = (pr_z * (yk_.abs() * yk_)).sum(-1) / ((pr_z * yk_.abs()).sum(-1) + 1e-4)

            w15_ = self.w15[tr_z][:, None, None]
            p = w15_ * p_y + (1.0 - w15_) * p_z

            if self.hz > 0:
                out = torch.cat([p, lg_marg.flatten(2), lgc.flatten(2), gl], dim=-1)
            else:
                out = torch.cat([p, lg_marg.flatten(2)], dim=-1)

        return out, (new_rnn_h, new_feat_st)
