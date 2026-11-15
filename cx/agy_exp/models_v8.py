"""WorldLOB v8: Forensic-Hardened Spatial+Temporal Model (lean WorldLOB5 backbone + fixed fp32-aligned Frontend).

Upgrades over WorldLOB5 (verified via valid.parquet float32 vs fp16 forensics):
  1. Col-0 Masked UnmixQ (`oh` masks out col 0 1-row best-vol echo, keeping col 0 in lev/d/ol).
  2. WorldLOB8Frontend (227-ch single fused linscan):
     - Per-regime mirror-symmetric dscale[4, 112] (cuts r0 saturation 4x, lowers fp16-fp32 diff).
     - Drift-free pre-round averaged echo e_avg = 0.5*(mb0+ma0), gated by a6<-5 & t>0 on i0 and |e|>=0.25 on i1.
     - 2-msg burst trade reconstruction (23 dims) with >=0.5 lot fp16 deadzone (NO blind a5 gating).
     - Dual-horizon bounded episode depletion (tau=25 & tau=400, N_EP=10) + Settled episode-anchor deltas (N_ANC=20).
     - Mirror-invariant 16-dim hz_phys + i0 world ring ONLY (no noisy i1 ring, no SwingRingAttn, no multi-clock hold).
  3. Diverse orthogonal backbones in SeqBackboneV8:
     - rglru (RGLRULayerV5)
     - gdelta (GatedDeltaLayerV8, C_DN=25 WY parallel chunk scan + exact step-by-step parity)
     - gla (GLALayerV5) / mingru (MinGRUNet)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import CLIP, MinGRUNet
from agy_exp.models_v2 import Z32_V2_GRID
from agy_exp.models_v5 import (
    _fast_linscan_v5,
    WorldLOB5Frontend,
    CrossBookSpatialEncoderV5,
    RGLRULayerV5,
    GLALayerV5,
)


class WorldLOB8Frontend(WorldLOB5Frontend):
    """227-ch forensic-hardened World-Frame LOB v8 Frontend."""
    N_EP = 10
    N_ANC = 20

    def __init__(self, dscale, um_var=3):
        super().__init__(dscale, um_var=um_var)
        self.side_dim = 155 + 2                           # 157 (+ [dq_l1, dq_bm])
        self.pair_dim_0 = 25 + 23 + 6 + len(self.OFFSETS) + 16 + 8  # 97
        self.pair_dim_1 = 25 + 23 + 16 + 8                          # 72
        # global: 16(ex) + 7(stale) + 1(e1-e0) + 28(flow) + 4(pace) + 3(zl) + 8(evq) + 33(xbook_diff) + 3(dt) + 2(ev) = 105
        self.global_dim = 67 + 33 + 3 + 2                 # 105
        self.hz_dim = 16
        # Fused scan: 7 + 20 + 28 + 6 + 8 + 10 + 128 + 20 = 227
        self.scan_dim = (
            self.N_STALE + self.N_HP + self.N_FLOW + self.N_ZL
            + self.N_EVQ + self.N_EP + 2 * self.W_RING + self.N_ANC
        )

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
        ds = self.dscale[reg_r][:, None, :] if self.dscale.ndim == 2 else self.dscale
        dx = ((x_clean - xp) * ds).clamp(-5.0, 5.0)
        self.um.reg_r = reg_r
        um_f = self.um(x_clean, prev_clean).float().clone()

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

            ev_q0_bool = (xd[..., 110] < -5.0) & (~is_first)
            books = []
            for ik, lo in enumerate((0, 52)):
                mb = gk(xd[..., lo:lo + 11], pt) @ self.pA0.T
                ma = gk(xd[..., lo + 11:lo + 22], pt) @ self.pA1.T
                mb_p = gk(xpd[..., lo:lo + 11], pt) @ self.pA0.T
                ma_p = gk(xpd[..., lo + 11:lo + 22], pt) @ self.pA1.T

                # Pre-round average + torch.round (exact mirror-antisymmetric; i0 gated by a6<-5 to eliminate ring drift)
                e_avg = 0.5 * (mb[..., 0] + ma[..., 0])
                if ik == 0:
                    e_int = torch.where(ev_q0_bool, torch.round(e_avg), torch.zeros_like(e_avg))
                    e_cont = torch.where(ev_q0_bool, e_avg, torch.zeros_like(e_avg))
                else:
                    e_int = torch.where(is_first, torch.zeros_like(e_avg), torch.round(e_avg))
                    e_cont = torch.where(is_first | (e_avg.abs() < 0.25), torch.zeros_like(e_avg), e_avg)

                db = (-mb[..., 1:]).round().clamp(1.0, 256.0)
                da = (-ma[..., 1:]).round().clamp(1.0, 256.0)
                db_p = (-mb_p[..., 1:]).round().clamp(1.0, 256.0)
                da_p = (-ma_p[..., 1:]).round().clamp(1.0, 256.0)

                nb_all = (gq(xd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_all = (gq(xd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]
                nb_p = (gq(xpd[..., lo + 22:lo + 33]) + c0) @ self.vA[2 * ik]
                na_p = (gq(xpd[..., lo + 33:lo + 44]) + c0) @ self.vA[2 * ik + 1]

                # Mask col 0 (1-row best-vol echo) out of UnmixQ oh slots (variant=3 preserves lev/asinh(d)/ol)
                # Mask col 0 (1-row best-vol echo) out of UnmixQ oh slots + filter sub-0.5-lot fp16 jitter
                for sub_bi, (n_cur, n_prv) in enumerate(((nb_all, nb_p), (na_all, na_p))):
                    bi = 2 * ik + sub_bi
                    d_blk = (n_cur - n_prv) / self.um.dsc[reg_r, bi][:, None, :].double()
                    raw_d = n_cur - n_prv
                    raw_d = torch.where(raw_d.abs() >= 0.5, raw_d, torch.zeros_like(raw_d))
                    d_blk = raw_d / self.um.dsc[reg_r, bi][:, None, :].double()
                    d_blk[..., 0] = 0.0
                    eblk = d_blk.abs()
                    mx, am = eblk.max(-1, keepdim=True)
                    oh_lat = torch.zeros_like(d_blk).scatter_(-1, am, 1.0) * (eblk >= mx) * (mx > 1e-3) * torch.sign(d_blk)
                    um_f[..., 44 * bi + 22:44 * bi + 33] = oh_lat.float()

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

                # 2-message trade reconstruction with 0.5-lot deadzone (eliminates (0,0.5) fp16 noise without hard a5 gating)
                dp_raw = (gk(xd[..., lo + 44:lo + 48], dt_tab) @ self.dQ).clamp(-24.0, 24.0)
                dp_tr = (dp_raw / 4.0).float()
                dv_raw = gk(xd[..., lo + 48:lo + 52], tt_tab) @ self.tQ
                dv_clean = torch.where(dv_raw >= 0.5, dv_raw, torch.zeros_like(dv_raw))
                b1_lot = dv_clean[..., 0:1]
                b2_lot = dv_clean[..., 1:2]
                s1_lot = dv_clean[..., 2:3]
                s2_lot = dv_clean[..., 3:4]
                x1_buy = b1_lot + b2_lot
                x2_sell = s1_lot + s2_lot

                dv_tr = (torch.asinh(dv_clean) / 2.0).clamp(-6.0, 6.0).float()
                tr_diff = (torch.asinh(x1_buy - x2_sell) / 2.0).clamp(-6.0, 6.0).float()
                tr_tot = (torch.asinh(x1_buy + x2_sell) / 2.0 - 1.0).clamp(-3.0, 5.0).float()
                tr_hit_b = torch.asinh(s1_lot / (vb[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                tr_hit_a = torch.asinh(b1_lot / (va[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                burst_hit_b = torch.asinh(x2_sell / (vb[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                burst_hit_a = torch.asinh(x1_buy / (va[..., 0:1] + 1.0)).clamp(0.0, 5.0).float()
                odd_tr = ((b2_lot + s2_lot) >= 0.5).float()
                dp_gap_a = (torch.asinh((dp_raw[..., 0:1] - dp_raw[..., 1:2]) * 0.5) / 2.0).clamp(-3.0, 3.0).float()
                dp_gap_b = (torch.asinh((-dp_raw[..., 2:3] + dp_raw[..., 3:4]) * 0.5) / 2.0).clamp(-3.0, 3.0).float()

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
                has_tr = ((x1_buy + x2_sell) >= 0.5).float()
                e_asinh = torch.asinh(e_cont[..., None]).clamp(-4.0, 4.0).float()
                tr_feat = torch.cat([
                    dp_tr, dv_tr, tr_diff, tr_tot, tr_hit_b, tr_hit_a, tr_wipe_b, tr_wipe_a,
                    sweep_b, sweep_a, has_tr, e_asinh,
                    burst_hit_b, burst_hit_a, odd_tr, dp_gap_b, dp_gap_a,
                ], dim=-1)  # 23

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

            base = torch.cat([x_clean, dx, um_f], dim=-1)
            b0, b1 = books[0], books[1]

            ev_tr_0 = (x_clean[..., 109:110] < -5.0).float()
            ev_q0 = (x_clean[..., 110:111] < -5.0).float()
            ev_iso_0 = (x_clean[..., 111:112] < -5.0).float()
            one_m_ev0 = 1.0 - ev_q0

            # 1. Stale accumulators (7)
            a_st = (one_m_ev0 * 0.99).expand(B, T, self.N_STALE)
            b_st = torch.cat([
                one_m_ev0, b1['e_cont'][..., None], b0['ofi_w'], b1['ofi_w'],
                b0['tr_diff'], b1['tr_diff'], b1['e_cont'][..., None].abs(),
            ], dim=-1)

            # 2. High-Pass EMAs (20)
            v_hp = torch.cat([
                b0['bm_b'], b0['l1_b'], b0['bm_a'], b0['l1_a'],
                b1['bm_b'], b1['l1_b'], b1['bm_a'], b1['l1_a'],
                ev_q0, x_clean[..., 107:108],
            ], dim=-1)
            v_hp_2 = torch.cat([v_hp, v_hp], dim=-1)
            a_hp = self.hp_dec[None, None, :].expand(B, T, self.N_HP)
            b_hp = v_hp_2 * self.hp_one_m_dec[None, None, :]

            # 3. Continuous multi-scale flow (28)
            e0_col = b0['e_cont'][..., None]
            e1_col = b1['e_cont'][..., None]
            f_flow = torch.cat([
                e0_col, e1_col, e1_col - e0_col, b0['ofi_w'], b1['ofi_w'], b0['tr_diff'], b1['tr_diff'],
            ], dim=-1)
            a_fl = self.fl_dec[None, None, :].expand(B, T, self.N_FLOW)
            b_fl = f_flow.repeat(1, 1, len(self.FLOW_TAUS))

            # 4. Self-normalized i1 lead-lag t-stats (6)
            v_zl = torch.cat([e1_col, b1['ofi_w'], b1['tr_diff']], dim=-1)
            a_zl = (one_m_ev0 * 0.999).expand(B, T, self.N_ZL)
            b_zl = one_m_ev0 * torch.cat([v_zl, v_zl * v_zl], dim=-1)

            # 5. Pace-invariant quote memory (8)
            spr_l0 = torch.log2(b0['spr']) - 1.0
            spr_l1 = torch.log2(b1['spr']) - 1.0
            v_evq = torch.cat([b0['e_asinh'], b1['e_asinh'], b0['micro'], spr_l0], dim=-1)
            v_evq_2 = torch.cat([v_evq, v_evq], dim=-1)
            rate_evq = ev_q0 * self.evq_rate[None, None, :]
            a_evq = 1.0 - rate_evq
            b_evq = rate_evq * v_evq_2

            # 6. Dual-horizon episode trade depletion (tau=25 & tau=400) + wipe + physical clocks (10)
            ev_init = torch.where(is_first[..., None], torch.ones_like(ev_q0), ev_q0)
            ev_real = torch.where(is_first[..., None], torch.zeros_like(ev_q0), ev_q0)
            one_m_init = 1.0 - ev_init
            a_ep = torch.cat([
                one_m_init, one_m_init,
                one_m_ev0 * 0.96, one_m_ev0 * 0.96,
                one_m_ev0 * 0.9975, one_m_ev0 * 0.9975,
                one_m_ev0 * 0.96, one_m_ev0 * 0.96,
                torch.full_like(ev_q0, 7.0 / 8.0), torch.full_like(ev_q0, 63.0 / 64.0),
            ], dim=-1)
            b_ep = torch.cat([
                ev_init * b0['vb0'], ev_init * b0['va0'],
                one_m_ev0 * b0['x2_sell'], one_m_ev0 * b0['x1_buy'],
                one_m_ev0 * b0['x2_sell'], one_m_ev0 * b0['x1_buy'],
                ev_real * b0['tr_wipe_b'], ev_real * b0['tr_wipe_a'],
                (1.0 / 8.0) * log_dt_n, (1.0 / 64.0) * log_dt_n,
            ], dim=-1)

            # 7. i0 Circular World-Frame Price-Tape Memory ONLY (W=64 half-ticks, 128 states)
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

            act0 = (ev_q0 + ev_tr_0 + b0['has_tr'] + ((b0['lat_act_b'] + b0['lat_act_a']) > 0.05).float()).clamp(0.0, 1.0)
            base_dec = 0.996 - 0.036 * act0
            wa_decay = torch.cat([base_dec - 0.26 * vis_b, base_dec - 0.26 * vis_a], dim=-1)
            wb_inp = torch.cat([0.30 * val_b, 0.30 * val_a], dim=-1)

            # 8. Settled Episode-Anchor Summary (20 states latched at ev_init)
            q_list = []
            for bk, spl in ((b0, spr_l0), (b1, spr_l1)):
                q_list.append(torch.cat([
                    bk['l1_b'] / 3.0, bk['l1_a'] / 3.0,
                    bk['bm_b'] / 2.0, bk['bm_a'] / 2.0,
                    bk['p_imb'][..., 0:1], bk['p_imb'][..., 2:3], bk['p_imb'][..., 4:5], bk['p_imb'][..., 7:8],
                    bk['micro'] * 0.5,
                    spl,
                ], dim=-1))
            q_all = torch.cat(q_list, dim=-1)
            a_anc = one_m_init.expand(B, T, self.N_ANC)
            b_anc = ev_init * q_all

            if scan_h0_in is None:
                z3_0 = torch.zeros(B, 3, device=dev, dtype=torch.float32)
                spr0_init = spr_l0[:, 0]
                evq_h0 = torch.cat([z3_0, spr0_init, z3_0, spr0_init], dim=-1)
                ep_h0 = torch.cat([
                    torch.zeros(B, 8, device=dev, dtype=torch.float32),
                    log_dt_n[:, 0], log_dt_n[:, 0],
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
            scan_out = _fast_linscan_v5(a_all, b_all, scan_h0)  # (B, T, 227)
            scan_next = scan_out[:, -1]

            o = 0
            o_st = scan_out[..., o:o + 7]; o += 7
            o_hp64 = scan_out[..., o:o + 10]; o += 10
            o_hp512 = scan_out[..., o:o + 10]; o += 10
            o_fl = scan_out[..., o:o + 28]; o += 28
            o_zl = scan_out[..., o:o + 6]; o += 6
            o_evq = scan_out[..., o:o + 8]; o += 8
            o_ep = scan_out[..., o:o + 10]; o += 10
            world_mem = scan_out[..., o:o + 128]; o += 128
            o_anc = scan_out[..., o:o + 20]; o += 20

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
            ], dim=-1)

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
            ], dim=-1)

            flow_feat = (torch.asinh(o_fl * self.fl_inv_rt[None, None, :]) * 0.75).clamp(-5.0, 5.0)
            z_lead_feat = (o_zl[..., :3] * torch.rsqrt(o_zl[..., 3:].clamp_min(0.0) + 2.0)).clamp(-3.5, 3.5)

            evq_feat = torch.cat([
                (o_evq[..., 0:3] * math.sqrt(3.0)).clamp(-4.0, 4.0),
                ((spr_l0 - o_evq[..., 3:4]) * 2.0).clamp(-4.0, 4.0),
                (o_evq[..., 4:7] * math.sqrt(12.0)).clamp(-4.0, 4.0),
                ((spr_l0 - o_evq[..., 7:8]) * 2.0).clamp(-4.0, 4.0),
            ], dim=-1)

            depl_fb = torch.asinh(o_ep[..., 2:3] / (o_ep[..., 0:1].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            depl_fa = torch.asinh(o_ep[..., 3:4] / (o_ep[..., 1:2].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            depl_sb = torch.asinh(o_ep[..., 4:5] / (o_ep[..., 0:1].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            depl_sa = torch.asinh(o_ep[..., 5:6] / (o_ep[..., 1:2].clamp_min(0.0) + 1.0)).clamp(0.0, 5.0)
            wipe_b_ep = o_ep[..., 6:7].clamp(0.0, 5.0)
            wipe_a_ep = o_ep[..., 7:8].clamp(0.0, 5.0)
            dt_ema8 = o_ep[..., 8:9].clamp(-3.0, 5.0)
            dt_ema64 = o_ep[..., 9:10].clamp(-3.0, 5.0)
            dt_hp64 = (log_dt_n - dt_ema64).clamp(-4.0, 4.0)

            ep_tr_feat = torch.cat([
                (depl_fa - depl_fb).clamp(-4.0, 4.0),
                ((depl_fa + depl_fb) * 0.5).clamp(0.0, 4.0),
                (depl_sa - depl_sb).clamp(-4.0, 4.0),
                ((depl_sa + depl_sb) * 0.5).clamp(0.0, 4.0),
                (wipe_a_ep - wipe_b_ep).clamp(-4.0, 4.0),
                ((wipe_a_ep + wipe_b_ep) * 0.5).clamp(0.0, 4.0),
            ], dim=-1)  # 6

            dt_glob = torch.cat([log_dt_n, dt_ema8, dt_hp64], dim=-1)

            gather_idx = (m0_seq[..., None] + self.ring_off[None, None, :]) & (self.W_RING - 1)
            world_diff = torch.gather(world_mem[..., :self.W_RING], 2, gather_idx) - torch.gather(world_mem[..., self.W_RING:], 2, gather_idx)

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
                ], dim=-1)
                sa = torch.cat([
                    g_a, bk['pgap_a'], bk['lrel_a'], bk['qsh_a'], bk['ea'], bk['tail_a'],
                    bk['df_a'], bk['new_a'], bk['fcum_a'], bk['dn_lat_a'], bk['lat_act_a'], hpa, dq_a
                ], dim=-1)
                side_feats.append((sb, sa))
                rk_feats.append((bk['rk_b'], bk['rk_a']))

            pair_0 = torch.cat([
                spr_l0, b0['asym'] / 4.0,
                b0['limb_rk'], b0['p_imb'], b0['ofi_1'], b0['ofi_w'], b0['micro'], b0['l2_vac'],
                b0['tr_feat'], ep_tr_feat, world_diff, base[..., self.tr_raw_0], dq_pairs[0]
            ], dim=-1)  # 97
            pair_1 = torch.cat([
                spr_l1, b1['asym'] / 4.0,
                b1['limb_rk'], b1['p_imb'], b1['ofi_1'], b1['ofi_w'], b1['micro'], b1['l2_vac'],
                b1['tr_feat'], base[..., self.tr_raw_1], dq_pairs[1]
            ], dim=-1)  # 72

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
                z_lead_feat, evq_feat, xbook_diff, dt_glob, ev_tr_0, ev_iso_0,
            ], dim=-1)  # 105

            # 16 Mirror-Invariant Physical Touch-Hazard Cues
            hz_phys = torch.cat([
                log_dt_n,
                dt_ema8,
                dt_hp64,
                stale_feat[..., 0:1],
                (-torch.minimum(b0['l1_b'], b0['l1_a']) / 3.0).clamp(-4.0, 0.0),
                ((b0['l1_b'] - b0['l1_a']).abs() / 4.0).clamp(0.0, 2.0),
                spr_l0,
                ((depl_fa + depl_fb) * 0.5).clamp(0.0, 4.0),
                ((depl_sa + depl_sb) * 0.5).clamp(0.0, 4.0),
                ((wipe_a_ep + wipe_b_ep) * 0.5).clamp(0.0, 4.0),
                stale_feat[..., 6:7],
                (z_lead_feat.abs().max(dim=-1, keepdim=True)[0] / 3.5),
                pace_feat[..., 0:1],
                (-torch.minimum(dq_sides[0][..., 0:1], dq_sides[0][..., 1:2])).clamp(0.0, 4.0),
                ev_tr_0,
                ev_iso_0,
            ], dim=-1)  # 16

        new_feat_state = (x_clean[:, -1], scan_next, m_next)
        return side_feats, rk_feats, (pair_0, pair_1), glob_feat, hz_phys, b0['spr'].squeeze(-1), new_feat_state


class GatedDeltaLayerV8(nn.Module):
    """Chunkwise-parallel (WY, C_DN=25) Bounded-Gain Gated Delta Network with exact 3-arg API (u, tr_z, h0)."""
    C_DN = 25

    def __init__(self, d, n_heads=6, dk=8, dv=32, cmax=1536.0, gamma=4.0):
        super().__init__()
        self.H = int(n_heads)
        self.dk = int(dk)
        self.dv = int(dv)
        self.gamma = float(gamma)
        self.hk = self.H * self.dk
        self.hv = self.H * self.dv
        self.state_dim = self.H * self.dk * self.dv

        self.lin = nn.Linear(d, 2 * self.H + 2 * self.hk + 3 * self.hv)
        self.r_kf_b = nn.Parameter(torch.zeros(4, self.H))
        self.out = nn.Linear(self.hv, d)

        with torch.no_grad():
            taus = torch.exp(torch.linspace(math.log(1.5), math.log(cmax), self.H))
            self.lin.bias[:self.H].copy_(torch.log(taus - 1.0))
            self.lin.bias[self.H:2 * self.H].fill_(-1.0)
            o_ki = 2 * self.H + 2 * self.hk
            self.lin.bias[o_ki:o_ki + self.hv].fill_(0.0)

    def forward(self, u, tr_z, h0=None):
        B, T, _ = u.shape
        H, dk, dv = self.H, self.dk, self.dv
        hk, hv = self.hk, self.hv
        with torch.autocast('cuda', enabled=False):
            uf = u.float()
            proj = F.linear(uf, self.lin.weight.float(), self.lin.bias.float())
            o = 0
            kf = proj[..., o:o + H]; o += H
            beta_raw = proj[..., o:o + H]; o += H
            k_raw = proj[..., o:o + hk].view(B, T, H, dk); o += hk
            q_raw = proj[..., o:o + hk].view(B, T, H, dk); o += hk
            ki = proj[..., o:o + hv]; o += hv
            v_raw = proj[..., o:o + hv]; o += hv
            gz = proj[..., o:]

            kf = (kf + self.r_kf_b[tr_z][:, None, :].float()).clamp(-15.0, 11.0)
            alpha = torch.sigmoid(kf)
            log_alpha = F.logsigmoid(kf)
            oma = torch.sigmoid(-kf)
            g = oma * self.gamma
            beta = torch.sigmoid(beta_raw)

            k = k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)
            q = q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)
            v = (torch.sigmoid(ki) * torch.tanh(v_raw)).view(B, T, H, dv)
            u_rhs = g[..., None] * v

            S = torch.zeros(B, H, dk, dv, device=uf.device, dtype=torch.float32) if h0 is None else h0.float().view(B, H, dk, dv)

            C = self.C_DN
            if T % C == 0:
                M_c = T // C
                N = B * M_c * H
                kc = k.view(B, M_c, C, H, dk).permute(0, 1, 3, 2, 4).reshape(N, C, dk)
                qc = q.view(B, M_c, C, H, dk).permute(0, 1, 3, 2, 4).reshape(N, C, dk)
                uc = u_rhs.view(B, M_c, C, H, dv).permute(0, 1, 3, 2, 4).reshape(N, C, dv)
                ac = alpha.view(B, M_c, C, H).permute(0, 1, 3, 2).reshape(N, C)
                bc = beta.view(B, M_c, C, H).permute(0, 1, 3, 2).reshape(N, C)
                lac = log_alpha.view(B, M_c, C, H).permute(0, 1, 3, 2).reshape(N, C)

                G = torch.cumsum(lac, dim=-1)
                G_prev = G - lac
                ab = ac * bc

                tril_strict = torch.ones(C, C, device=uf.device, dtype=torch.bool).tril(-1)
                tril_incl = torch.ones(C, C, device=uf.device, dtype=torch.bool).tril(0)
                D_prev = torch.exp((G_prev[:, :, None] - G[:, None, :]).masked_fill(~tril_strict[None], -30.0)) * tril_strict[None].float()
                D_incl = torch.exp((G[:, :, None] - G[:, None, :]).masked_fill(~tril_incl[None], -30.0)) * tril_incl[None].float()

                kk = torch.bmm(kc, kc.transpose(1, 2))
                L = (ab[:, :, None] * D_prev) * kk

                I_c = torch.eye(C, device=uf.device, dtype=torch.float32)[None]
                L2 = torch.bmm(L, L)
                L4 = torch.bmm(L2, L2)
                L8 = torch.bmm(L4, L4)
                L16 = torch.bmm(L8, L8)
                T_wy = torch.bmm(
                    torch.bmm(I_c - L, I_c + L2),
                    torch.bmm(I_c + L4, I_c + L8),
                )
                T_wy = T_wy + torch.bmm(T_wy, L16)  # Exact (I+L)^{-1} since L^25 == 0

                p_rhs = (ab * torch.exp(G_prev))[:, :, None] * kc
                P_til = torch.bmm(T_wy, p_rhs)
                U_til = torch.bmm(T_wy, uc)

                G_end = G[:, -1:]
                dec_end = torch.exp(G_end - G)
                k_dec = kc * dec_end[:, :, None]
                I_dk = torch.eye(dk, device=uf.device, dtype=torch.float32)[None]
                M_chunk = (torch.exp(G_end)[:, :, None] * I_dk - torch.bmm(k_dec.transpose(1, 2), P_til)).view(B, M_c, H, dk, dk)
                B_chunk = torch.bmm(k_dec.transpose(1, 2), U_til).view(B, M_c, H, dk, dv)

                S_prev_list = []
                for mc in range(M_c):
                    S_prev_list.append(S)
                    S = torch.einsum('bhij,bhjd->bhid', M_chunk[:, mc], S) + B_chunk[:, mc]
                S_prev_all = torch.stack(S_prev_list, dim=1).reshape(N, dk, dv)

                W = U_til - torch.bmm(P_til, S_prev_all)
                A_attn = torch.bmm(qc, kc.transpose(1, 2)) * D_incl
                q_dec = qc * torch.exp(G)[:, :, None]
                o_chunk = torch.bmm(A_attn, W) + torch.bmm(q_dec, S_prev_all)
                out_seq = o_chunk.view(B, M_c, H, C, dv).permute(0, 1, 3, 2, 4).reshape(B, T, hv)
            else:
                out_steps = []
                for t in range(T):
                    kt = k[:, t]
                    qt = q[:, t]
                    ut = u_rhs[:, t]
                    at = alpha[:, t]
                    bt = beta[:, t]
                    sk = torch.einsum('bhkd,bhk->bhd', S, kt)
                    wt = ut - (at * bt)[..., None] * sk
                    S = at[..., None, None] * S + torch.einsum('bhk,bhd->bhkd', kt, wt)
                    out_steps.append(torch.einsum('bhkd,bhk->bhd', S, qt))
                out_seq = torch.stack(out_steps, dim=1).reshape(B, T, hv)

            yg = out_seq * F.silu(gz)
            s_flat = S.reshape(B, self.state_dim)
        return self.out(yg.to(u.dtype)), s_flat


class SeqBackboneV8(nn.Module):
    """Multi-layer Pre-Norm Conv(K) + {RGLRULayerV5 | GLALayerV5 | GatedDeltaLayerV8} + GLU-MLP."""
    def __init__(self, inp, d=192, layers=3, spec='rglru-H192-k4-c1536-g80'):
        super().__init__()
        self.kind = spec.split('-')[0]
        opts = {s[0]: int(s[1:]) for s in spec.split('-')[1:] if len(s) >= 2 and s[1:].isdigit()}
        K = opts.get('k', 4) if self.kind in ('rglru', 'gdelta') else opts.get('w', 4)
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
        elif self.kind == 'gdelta':
            n_heads = opts.get('H', 6)
            dk = opts.get('K', opts.get('k', 8))
            dv = opts.get('d', d // n_heads)
            self.cells = nn.ModuleList([
                GatedDeltaLayerV8(d, n_heads=n_heads, dk=dk, dv=dv, cmax=cmax, gamma=gamma)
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


class WorldLOB8Net(nn.Module):
    """WorldLOB v8: Lean Spatial V5 + Forensic-Hardened Frontend V8 + {RGLRUv5 | GatedDeltaV8 | GLAv5 | MinGRU}."""
    NB_Y = 15
    NB_Z = 32
    NB_TOT = 47

    def __init__(self, dscale, hid=192, layers=3, cell='rglru-H192-k4-c1536-g80', s_hid=48, rk_hid=8, inst_hid=128, um_var=3, odrop=0.04, hz=5, fe_ver=8):
        super().__init__()
        self.fe_ver = int(fe_ver)
        self.cfg = dict(
            arch='wlob8', fe_ver=self.fe_ver, hid=hid, layers=layers, cell=cell,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid, um_var=um_var, odrop=odrop, hz=hz
        )
        self.dist = self.NB_TOT
        self.odrop = odrop
        self.hz = int(hz)
        self.uses_tr_z = cell.startswith('rglru') or cell.startswith('gla') or cell.startswith('gdelta')

        if self.fe_ver == 5:
            self.wfe = WorldLOB5Frontend(dscale, um_var=um_var)
        elif self.fe_ver == 8:
            self.wfe = WorldLOB8Frontend(dscale, um_var=um_var)
        else:
            raise ValueError(f'Unsupported fe_ver={self.fe_ver}')
        self.spatial = CrossBookSpatialEncoderV5(
            self.wfe.side_dim, self.wfe.rk_ch, self.wfe.pair_dim_0, self.wfe.pair_dim_1, self.wfe.global_dim,
            s_hid=s_hid, rk_hid=rk_hid, inst_hid=inst_hid, out_dim=hid
        )
        if self.uses_tr_z:
            self.rnn = SeqBackboneV8(hid, hid, layers, cell)
        else:
            self.rnn = MinGRUNet(hid, hid, layers, cell)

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
        assert tr_z is not None, "WorldLOB8Net requires model.tick_r (B,) regime indices"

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
