"""WorldLOB v6: Multi-Clock Exact-Hold RGLRUv6 + Pace-Invariant Causal EventRingAttnV6 (M=16)
+ Bounded Settled Episode-Anchor Delta (N_ANC=20) inside single 225-ch fused linscan.

Built strictly atop WorldLOB v5 (preserving RankConv10, CrossBookSpatialEncoderV5, Untied
Per-Regime Readout Heads, and Direct Physical Hazard Tower) while fixing the three root causes
identified in forensic Wave-5 analysis:
  1. Multi-Clock Exact-Hold RGLRUv6 (96 row-clocked, 48 book/trade-activity-clocked, 48 quote-event-clocked):
     Zero-drift exact hold (a=1.0, b=0.0) across silent timer-only rows and quiet inter-quote waits,
     forming a true 3-layer pace-invariant Event-RNN across quote transitions.
  2. EventRingAttnV6 (M=16 quote-transition snapshots, H=4 heads, dk=16, dv=16):
     Static-shape CUDA-graph-safe causal scatter/gather ring attention over the last 16 quote-change
     events (i0 or i1) with relative event-lag and log row-age biases.
  3. Bounded Settled Episode-Anchor Delta (q_clean - q_anchor clamped to [-4, 4]):
     Exact non-decaying intra-wait book and cross-instrument changes across 10,000+ quiet rows.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import CLIP, MinGRUNet
from agy_exp.models_v2 import Z32_V2_GRID, Z32_V2_EDGES
from agy_exp.models_v5 import (
    _fast_linscan_v5,
    WorldLOB5Frontend,
    CrossBookSpatialEncoderV5,
)


class WorldLOB6Frontend(WorldLOB5Frontend):
    """WorldLOB v6 Frontend: 225-ch single fused linscan (+20 Bounded Settled Episode Anchors)
    plus exact causal activity flags (chg_act, ev_q01) for Multi-Clock Exact-Hold and EventRingAttn.
    """
    N_ANC = 20

    def __init__(self, dscale, um_var=3):
        super().__init__(dscale, um_var=um_var)
        self.side_dim = 155 + 2      # 157 (+ [dq_l1, dq_bm] per side)
        self.pair_dim_0 = 82 + 8     # 90  (+ dq_pair_0)
        self.pair_dim_1 = 59 + 8     # 67  (+ dq_pair_1)
        self.global_dim = 95 + 8     # 103 (+ (dq_pair_1 - dq_pair_0))
        self.hz_dim = 12 + 2         # 14  (+ [i0 L1 cancel erosion, |dmicro_1|] since episode start)
        self.scan_dim = (
            self.N_STALE + self.N_HP + self.N_FLOW + self.N_ZL
            + self.N_EVQ + self.N_EP + 2 * self.W_RING + self.N_ANC
        )  # 225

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

            log_dt = gk(xd[..., 104:105], dtk_tab)
            log_dt_n = ((log_dt - 5.0) / 3.0).clamp(-3.0, 5.0).float()

            books = []
            b1_ev_bool = None
            for ik, lo in enumerate((0, 52)):
                mb = gk(xd[..., lo:lo + 11], pt) @ self.pA0.T
                ma = gk(xd[..., lo + 11:lo + 22], pt) @ self.pA1.T
                mb_p = gk(xpd[..., lo:lo + 11], pt) @ self.pA0.T
                ma_p = gk(xpd[..., lo + 11:lo + 22], pt) @ self.pA1.T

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
                if ik == 1:
                    db_i = db[..., 0:1].long()
                    da_i = da[..., 0:1].long()
                    db_sh_i = db_sh[..., 0:1].round().long()
                    da_sh_i = da_sh[..., 0:1].round().long()
                    b1_ev_bool = (db_i != db_sh_i) | (da_i != da_sh_i)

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

            # 4. Self-Normalized Unabsorbed i1 Lead-Lag Martingale t-Stats since ev_q0 (6 states)
            v_zl = torch.cat([e1_col, b1['ofi_w'], b1['tr_diff']], dim=-1)
            a_zl = (one_m_ev0 * 0.999).expand(B, T, self.N_ZL)
            b_zl = one_m_ev0 * torch.cat([v_zl, v_zl * v_zl], dim=-1)

            # 5. Pace-Invariant Event-Clocked i0 Quote Memory at N_ev in {3, 12} (8 states)
            spr_l0 = torch.log2(b0['spr']) - 1.0
            spr_l1 = torch.log2(b1['spr']) - 1.0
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
                one_m_init,
                one_m_init,
                one_m_ev0 * 0.985,
                one_m_ev0 * 0.985,
                one_m_ev0 * 0.96,
                one_m_ev0 * 0.96,
                torch.full_like(ev_q0, 7.0 / 8.0),
                torch.full_like(ev_q0, 63.0 / 64.0),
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

            # 8. Bounded Settled Episode-Anchor Summary (20 states latched at ev_init)
            q_list = []
            for bk, spl in ((b0, spr_l0), (b1, spr_l1)):
                q_list.append(torch.cat([
                    bk['l1_b'] / 3.0, bk['l1_a'] / 3.0,
                    bk['bm_b'] / 2.0, bk['bm_a'] / 2.0,
                    bk['p_imb'][..., 0:1], bk['p_imb'][..., 2:3], bk['p_imb'][..., 4:5], bk['p_imb'][..., 7:8],
                    bk['micro'] * 0.5,
                    spl,
                ], dim=-1))
            q_all = torch.cat(q_list, dim=-1)  # (B, T, 20)
            a_anc = one_m_init.expand(B, T, self.N_ANC)
            b_anc = ev_init * q_all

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
                    q_all[:, 0],
                ], dim=-1)
            else:
                scan_h0 = scan_h0_in

            a_all = torch.cat([a_st, a_hp, a_fl, a_zl, a_evq, a_ep, wa_decay, a_anc], dim=-1)
            b_all = torch.cat([b_st, b_hp, b_fl, b_zl, b_evq, b_ep, wb_inp, b_anc], dim=-1)
            scan_out = _fast_linscan_v5(a_all, b_all, scan_h0)  # (B, T, 225)
            scan_next = scan_out[:, -1]

            o_st = scan_out[..., :7]
            o_hp64 = scan_out[..., 7:17]
            o_hp512 = scan_out[..., 17:27]
            o_fl = scan_out[..., 27:55]
            o_zl = scan_out[..., 55:61]
            o_evq = scan_out[..., 61:69]
            o_ep = scan_out[..., 69:77]
            world_mem = scan_out[..., 77:205]
            o_anc = scan_out[..., 205:]

            # Non-decaying bounded intra-episode deltas
            dq_all = (q_all - o_anc).clamp(-4.0, 4.0)
            dq_sides = [dq_all[..., :10], dq_all[..., 10:]]
            dq_pairs = [
                torch.cat([
                    dq_k[..., 0:1] - dq_k[..., 1:2],
                    dq_k[..., 2:3] - dq_k[..., 3:4],
                    dq_k[..., 4:10],
                ], dim=-1).clamp(-4.0, 4.0)
                for dq_k in dq_sides
            ]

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
                dq_k = dq_sides[ik]
                dq_b = torch.cat([dq_k[..., 0:1], dq_k[..., 2:3]], dim=-1)
                dq_a = torch.cat([dq_k[..., 1:2], dq_k[..., 3:4]], dim=-1)
                sb = torch.cat([
                    g_b, bk['pgap_b'], bk['lrel_b'], bk['qsh_b'], bk['eb'], bk['tail_b'],
                    bk['df_b'], bk['new_b'], bk['fcum_b'], bk['dn_lat_b'], bk['lat_act_b'], hpb, dq_b
                ], dim=-1)  # 157
                sa = torch.cat([
                    g_a, bk['pgap_a'], bk['lrel_a'], bk['qsh_a'], bk['ea'], bk['tail_a'],
                    bk['df_a'], bk['new_a'], bk['fcum_a'], bk['dn_lat_a'], bk['lat_act_a'], hpa, dq_a
                ], dim=-1)  # 157
                side_feats.append((sb, sa))
                rk_feats.append((bk['rk_b'], bk['rk_a']))

            pair_0 = torch.cat([
                spr_l0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'], b0['l2_vac'],
                b0['tr_feat'], ep_tr_feat, world_diff, base[..., self.tr_raw_0], dq_pairs[0]
            ], dim=-1)  # 90
            pair_1 = torch.cat([
                spr_l1, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'], b1['l2_vac'],
                b1['tr_feat'], base[..., self.tr_raw_1], dq_pairs[1]
            ], dim=-1)  # 67

            xbook_diff = torch.cat([
                (b1['limb_rk'] - b0['limb_rk']).clamp(-4.0, 4.0),
                (b1['p_imb'] - b0['p_imb']).clamp(-2.0, 2.0),
                ((b1['micro'] - b0['micro']) * 0.5).clamp(-4.0, 4.0),
                ((b1['ofi_1'] - b0['ofi_1']) * 0.5).clamp(-4.0, 4.0),
                ((b1['ofi_w'] - b0['ofi_w']) * 0.5).clamp(-4.0, 4.0),
                ((b1['tr_diff'] - b0['tr_diff']) * 0.5).clamp(-4.0, 4.0),
                (b1['l2_vac'] - b0['l2_vac']).clamp(-4.0, 4.0),
                (spr_l1 - spr_l0).clamp(-3.0, 3.0),
                (dq_pairs[1] - dq_pairs[0]).clamp(-4.0, 4.0),
            ], dim=-1)  # 33

            e1_m_e0 = ((b1['e_cont'] - b0['e_cont'])[..., None] / 2.0).clamp(-4.0, 4.0)
            glob_feat = torch.cat([
                base[..., self.ex_idx], stale_feat, e1_m_e0, flow_feat, pace_feat,
                z_lead_feat, evq_feat, xbook_diff, dt_glob
            ], dim=-1)  # 103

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
                (-torch.minimum(dq_sides[0][..., 0:1], dq_sides[0][..., 1:2])).clamp(0.0, 4.0),
                dq_pairs[1][..., 6:7].abs(),
            ], dim=-1)  # 14

            # Exact multi-clock indicators
            is_first_f = is_first[..., None].float()
            chg_raw = ((x_clean[..., :104] - xp[..., :104]).abs().amax(dim=-1, keepdim=True) > 1e-6).float()
            chg_act = torch.maximum(is_first_f, chg_raw)
            ev_q01 = torch.where(is_first[..., None], torch.ones_like(ev_q0), ((ev_q0 > 0.5) | b1_ev_bool).float())

        new_feat_state = (x_clean[:, -1], scan_next, m_next)
        return (
            side_feats, rk_feats, (pair_0, pair_1), glob_feat, hz_phys,
            b0['spr'].squeeze(-1), (chg_act, ev_q01), new_feat_state
        )


class RGLRULayerV6(nn.Module):
    """Multi-Clock Exact-Hold Bounded-Gain fp32 Real-Gated Linear Recurrence.
    Channels:
      - 0..n_row-1 (96): row-clocked
      - n_row..n_row+n_act-1 (48): book/trade-activity-clocked (chg_act -> exact hold a=1, b=0 on dead timer rows)
      - n_row+n_act..H-1 (48): quote-transition-clocked (ev_q01 -> exact hold a=1, b=0 between quote events)
    """
    def __init__(self, d, H=192, cmax=1536.0, gamma=4.0, n_row=96, n_act=48, n_ev=48):
        super().__init__()
        assert n_row + n_act + n_ev == H, (n_row, n_act, n_ev, H)
        self.H = H
        self.n_row = n_row
        self.n_act = n_act
        self.n_ev = n_ev
        self.gamma = float(gamma)
        self.lin = nn.Linear(d, 4 * H)
        self.r_kf_b = nn.Parameter(torch.zeros(4, H))
        self.out = nn.Linear(H, d)
        with torch.no_grad():
            taus_row = torch.exp(torch.linspace(math.log(1.5), math.log(cmax), n_row))
            taus_act = torch.exp(torch.linspace(math.log(1.5), math.log(256.0), n_act))
            taus_ev = torch.exp(torch.linspace(math.log(1.5), math.log(64.0), n_ev))
            taus = torch.cat([taus_row, taus_act, taus_ev], dim=0)
            self.lin.bias[:H].copy_(torch.log(taus - 1.0))
            self.lin.bias[H:2 * H].fill_(0.0)

    def forward(self, u, tr_z, chg_act, ev_q01, h0=None):
        B, T, _ = u.shape
        with torch.autocast('cuda', enabled=False):
            uf = u.float()
            kf, ki, hx, gz = F.linear(uf, self.lin.weight.float(), self.lin.bias.float()).chunk(4, dim=-1)
            kf = (kf + self.r_kf_b[tr_z][:, None, :].float()).clamp(-20.0, 11.0)
            a_raw = torch.sigmoid(kf)
            oma_raw = torch.sigmoid(-kf)
            opa = 1.0 + a_raw
            g2 = self.gamma * self.gamma
            g_raw = oma_raw * self.gamma * torch.sqrt(opa / (opa + oma_raw * g2))

            clk = torch.cat([
                torch.ones(B, T, self.n_row, device=uf.device, dtype=torch.float32),
                chg_act.float().expand(B, T, self.n_act),
                ev_q01.float().expand(B, T, self.n_ev),
            ], dim=-1)
            a = 1.0 - clk * oma_raw
            g = clk * g_raw
            b = g * (torch.sigmoid(ki) * torch.tanh(hx))
            h0_use = torch.zeros(B, self.H, device=u.device, dtype=torch.float32) if h0 is None else h0.float()
            h = _fast_linscan_v5(a, b, h0_use)
            yg = h * F.silu(gz)
        return self.out(yg.to(u.dtype)), h[:, -1]


class EventRingAttnV6(nn.Module):
    """Pace-Invariant Causal Attention over the last M quote-transition snapshots (ev_q01 == 1).
    Uses static-shape scatter + gather for 100% CUDA-graph compatibility and exact chunk-invariance.
    """
    def __init__(self, d=192, n_slots=16, n_heads=4, dk=16, dv=16):
        super().__init__()
        self.d = d
        self.M = int(n_slots)
        self.H = int(n_heads)
        self.dk = int(dk)
        self.dv = int(dv)

        self.norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, self.H * self.dk)
        self.kv_proj = nn.Linear(d, self.H * (self.dk + self.dv))
        self.g_proj = nn.Linear(d, self.H * self.dv)
        self.out_proj = nn.Linear(self.H * self.dv, d)
        self.q_ln = nn.LayerNorm(self.dk)
        self.k_ln = nn.LayerNorm(self.dk)

        self.r_pos_b = nn.Parameter(
            torch.linspace(0.0, -1.5, self.M)[None, None, :].expand(4, self.H, self.M).clone()
        )
        self.r_age_w = nn.Parameter(
            torch.tensor([-0.05, -0.15, -0.30, -0.60], dtype=torch.float32)[None, :].expand(4, self.H).clone()
        )

    def forward(self, x, ev_q01, tr_z, ring_state=None):
        B, T, _ = x.shape
        M, H, dk, dv = self.M, self.H, self.dk, self.dv
        dev = x.device
        with torch.autocast('cuda', enabled=False):
            if ring_state is None:
                K_ring = torch.zeros(B, M, H, dk, device=dev, dtype=torch.float32)
                V_ring = torch.zeros(B, M, H, dv, device=dev, dtype=torch.float32)
                age_ring = torch.zeros(B, M, device=dev, dtype=torch.float32)
                valid_ring = torch.zeros(B, M, device=dev, dtype=torch.float32)
            else:
                K_ring, V_ring, age_ring, valid_ring = ring_state

            uf = F.layer_norm(x.float(), (self.d,), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
            q_raw = F.linear(uf, self.q_proj.weight.float(), self.q_proj.bias.float()).view(B, T, H, dk)
            q = F.layer_norm(q_raw, (dk,), self.q_ln.weight.float(), self.q_ln.bias.float(), self.q_ln.eps) * (1.0 / math.sqrt(float(dk)))
            kv = F.linear(uf, self.kv_proj.weight.float(), self.kv_proj.bias.float())
            k_raw = kv[..., :H * dk].view(B, T, H, dk)
            k_cur = F.layer_norm(k_raw, (dk,), self.k_ln.weight.float(), self.k_ln.bias.float(), self.k_ln.eps)
            v_cur = kv[..., H * dk:].view(B, T, H, dv)
            gz = F.linear(uf, self.g_proj.weight.float(), self.g_proj.bias.float())

            is_ev_cur = (ev_q01.squeeze(-1) > 0.5)  # (B, T), always True at sequence t=0
            is_ev_ext = torch.cat([valid_ring > 0.5, is_ev_cur], dim=1)  # (B, M + T)
            is_ev_f = is_ev_ext.float()

            K_ext = torch.cat([K_ring.float(), k_cur], dim=1) * is_ev_f[:, :, None, None]
            V_ext = torch.cat([V_ring.float(), v_cur], dim=1) * is_ev_f[:, :, None, None]
            t_cur = torch.arange(T, device=dev, dtype=torch.float32)[None, :].expand(B, T)
            t_ext = torch.cat([-1.0 - age_ring.float(), t_cur], dim=1) * is_ev_f

            cnt = is_ev_ext.long().cumsum(dim=1)        # (B, M + T)
            w_idx = cnt * is_ev_ext.long()             # unique 1..N_tot for active events, 0 otherwise
            S = M + T + 1
            K_tab = torch.zeros(B, S, H, dk, device=dev, dtype=torch.float32).scatter(
                1, w_idx[:, :, None, None].expand(B, M + T, H, dk), K_ext
            )
            V_tab = torch.zeros(B, S, H, dv, device=dev, dtype=torch.float32).scatter(
                1, w_idx[:, :, None, None].expand(B, M + T, H, dv), V_ext
            )
            t_tab = torch.zeros(B, S, device=dev, dtype=torch.float32).scatter(1, w_idx, t_ext)

            N_cur = cnt[:, M:]  # (B, T)
            lags = torch.arange(M, device=dev, dtype=torch.long)  # 0 = newest .. M-1 = oldest
            g_idx = (N_cur[:, :, None] - lags[None, None, :]).clamp_min(0)
            val_cur = (N_cur[:, :, None] > lags[None, None, :])
            val_f = val_cur.float()
            g_flat = g_idx.reshape(B, T * M)

            K_gat = torch.gather(
                K_tab, 1, g_flat[:, :, None, None].expand(B, T * M, H, dk)
            ).view(B, T, M, H, dk) * val_f[:, :, :, None, None]
            V_gat = torch.gather(
                V_tab, 1, g_flat[:, :, None, None].expand(B, T * M, H, dv)
            ).view(B, T, M, H, dv) * val_f[:, :, :, None, None]
            t_gat = torch.gather(t_tab, 1, g_flat).view(B, T, M)

            age_m = (t_cur[:, :, None] - t_gat).clamp_min(0.0) * val_f
            log_age = torch.log2(1.0 + age_m) * 0.25

            dots = torch.einsum('bthd,btmhd->bthm', q, K_gat)
            scores = (
                dots
                + self.r_pos_b[tr_z][:, None, :, :].float()
                + self.r_age_w[tr_z][:, None, :, None].float() * log_age[:, :, None, :]
            )
            scores = scores.masked_fill(~val_cur[:, :, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1)
            o_attn = torch.einsum('bthm,btmhd->bthd', attn, V_gat).reshape(B, T, H * dv)
            og = o_attn * F.silu(gz)
            y = F.linear(og, self.out_proj.weight.float(), self.out_proj.bias.float())

            # Chronological carried ring state at end of chunk (0 = oldest .. M-1 = newest)
            N_end = N_cur[:, -1:]
            lags_chr = torch.arange(M - 1, -1, -1, device=dev, dtype=torch.long)
            idx_nx = (N_end - lags_chr[None, :]).clamp_min(0)
            val_nx = (N_end > lags_chr[None, :]).float()
            K_nx = torch.gather(K_tab, 1, idx_nx[:, :, None, None].expand(B, M, H, dk)) * val_nx[:, :, None, None]
            V_nx = torch.gather(V_tab, 1, idx_nx[:, :, None, None].expand(B, M, H, dv)) * val_nx[:, :, None, None]
            t_nx = torch.gather(t_tab, 1, idx_nx)
            age_nx = (float(T - 1) - t_nx).clamp_min(0.0) * val_nx

        return x + y.to(x.dtype), (K_nx, V_nx, age_nx, val_nx)


class SeqBackboneV6(nn.Module):
    """Multi-layer Pre-Norm Conv(K) + Multi-Clock RGLRUv6 + EventRingAttnV6 (after Layer 0) + GLU-MLP."""
    def __init__(self, inp, d=192, layers=3, spec='rglru-H192-k4-c1536-g40', ev_slots=16):
        super().__init__()
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        K = opts.get('k', 4)
        cmax = float(opts.get('c', 1536))
        gamma = float(opts.get('g', 40)) / 10.0
        H = opts.get('H', 192)
        n_act = H // 4
        n_ev = H // 4
        n_row = H - n_act - n_ev

        self.K = K
        self.d = d
        self.layers = layers
        self.ev_slots = int(ev_slots)
        self.inp = nn.Linear(inp, d)
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([
            RGLRULayerV6(d, H=H, cmax=cmax, gamma=gamma, n_row=n_row, n_act=n_act, n_ev=n_ev)
            for _ in range(layers)
        ])
        self.ev_ring = EventRingAttnV6(d=d, n_slots=self.ev_slots, n_heads=4, dk=16, dv=16) if self.ev_slots > 0 else None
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

    def forward(self, f, tr_z, chg_act, ev_q01, state=None):
        B, T, _ = f.shape
        x = self.inp(f)
        layer_st, ring_prev = (None, None) if state is None else state
        new_st = []
        ring_next = None
        for i in range(self.layers):
            h_prev, c_prev = (None, None) if layer_st is None else layer_st[i]
            u = self.n1[i](x)
            if self.K > 0:
                if c_prev is None:
                    c_prev = torch.zeros(B, self.K - 1, self.d, device=x.device, dtype=u.dtype)
                u, c_next = self._conv(i, u, c_prev)
            else:
                c_next = None
            y, h_next = self.cells[i](u, tr_z, chg_act, ev_q01, h_prev)
            x = x + y
            x = x + self.mlps[i](self.n2[i](x))
            if i == 0 and self.ev_ring is not None:
                x, ring_next = self.ev_ring(x, ev_q01, tr_z, ring_prev)
            new_st.append((h_next, c_next))
        return x, (tuple(new_st), ring_next)


class WorldLOB6Net(nn.Module):
    """WorldLOB v6 with Multi-Clock Exact-Hold RGLRUv6 + EventRingAttnV6 + Bounded Episode Anchors."""
    NB_Y = 15
    NB_Z = 32
    NB_TOT = 47

    def __init__(
        self, dscale, hid=192, layers=3, cell='rglru-H192-k4-c1536-g40',
        s_hid=48, rk_hid=8, inst_hid=128, um_var=3, odrop=0.06, hz=5, ev_slots=16
    ):
        super().__init__()
        self.cfg = dict(
            arch='wlob6', hid=hid, layers=layers, cell=cell,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid,
            um_var=um_var, odrop=odrop, hz=hz, ev_slots=ev_slots
        )
        self.dist = self.NB_TOT
        self.odrop = odrop
        self.hz = int(hz)

        self.wfe = WorldLOB6Frontend(dscale, um_var=um_var)
        self.spatial = CrossBookSpatialEncoderV5(
            self.wfe.side_dim, self.wfe.rk_ch, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid, out_dim=hid
        )
        self.rnn = SeqBackboneV6(hid, hid, layers, cell, ev_slots=ev_slots)

        self.head_norm = nn.LayerNorm(hid)
        self.r_hd_g = nn.Parameter(torch.ones(4, hid))
        self.r_hd_b = nn.Parameter(torch.zeros(4, hid))

        head_out = (self.hz * 2 * self.NB_TOT + self.hz) if self.hz > 0 else (2 * self.NB_TOT)
        self.head = nn.Linear(hid, head_out)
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
        """Returns parameter IDs receiving AdamW weight_decay (2D Linear + untied 3D readout matrices)."""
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
        assert tr_z is not None, "WorldLOB6Net requires model.tick_r (B,) regime indices"

        side_feats, rk_feats, pairs, glob_feat, hz_phys, spr_i0, (chg_act, ev_q01), new_feat_st = self.wfe(x, tr_z, feat_st)
        f_sp = self.spatial(side_feats, rk_feats, pairs, glob_feat, tr_z)
        o, new_rnn_h = self.rnn(f_sp, tr_z, chg_act, ev_q01, rnn_h)

        if self.training and self.odrop > 0.0:
            if self.omask is not None:
                o = o * self.omask.to(o.dtype)
            else:
                keep = 1.0 - self.odrop
                o = o * (torch.rand(o.shape[0], 1, o.shape[2], device=o.device) < keep).to(o.dtype) / keep

        with torch.autocast('cuda', enabled=False):
            hn = self.head_norm(o.float())
            hn = hn * self.r_hd_g[tr_z][:, None, :].float() + self.r_hd_b[tr_z][:, None, :].float()

            w_eff = self.head.weight.float()[None] + self.r_head_dw[tr_z].float()
            b_eff = self.head.bias.float()[None] + self.r_head_db[tr_z].float()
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
